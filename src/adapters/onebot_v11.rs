//! Production QQ NapCat OneBot v11 Adapter (`AdapterSeam` + auto-reconnecting WebSocket ingress).
//! Supports OneBot v11 array-segment messages & CQ-code fallback, recall/poke/member_join notices,
//! group/private HTTP action APIs, and rustls-backed WebSocket connections (zero OpenSSL).

use crate::config::{ContentLimits, HARD_CAP_FORWARD_MAX_ITEMS};
use crate::core::seams::{AdapterSeam, AsrInput, AsrSeam, SeamError};
use crate::core::types::{
    ActiveScope, AttachmentKind, AttachmentRef, BotIdentityStore, ForwardContext, ForwardedItem,
    GroupAnnouncement, GroupRosterMember, InboundEvent, InboundEventKind, OutboundAction,
    ReplyContext, TrustTier,
};
use crate::harness::firewall::compact_snippet;
use crate::memory::store::ReplyLookup;
use crate::persona::PersonaRegistry;
use crate::runtime::RuntimeHandle;
use crate::skills::asr::OpenAiAudioTranscribeAsr;
use crate::skills::cron::is_valid_mention_actor_id;
use crate::skills::web_read::{
    MAX_AUDIO_BYTES, MAX_IMAGE_BYTES, SttConfig, decode_base64, encode_base64, sniff_image_mime,
};
use crate::stickers::hash::read_confined_sticker_bytes;
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_util::sync::CancellationToken;

const WS_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WS_READ_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(90);
const MAX_ONEBOT_ACTION_RESPONSE_BYTES: usize = 16 * 1024 * 1024; // Covers <=10 MiB base64 audio while preventing OOM
const MAX_CONCURRENT_HYDRATIONS: usize = 12;
const PER_SCOPE_HYDRATION_QUEUE: usize = 32;
const SCOPE_HYDRATOR_IDLE_TTL: Duration = Duration::from_secs(60);
const BOT_GROUP_CARD_TTL: Duration = Duration::from_secs(600);
const MAX_OWN_SENT_MSG_IDS: usize = 256;
const MAX_FORWARD_CACHE_ENTRIES: usize = 64;
const FORWARD_CACHE_TTL: Duration = Duration::from_secs(900);
const MAX_REPLY_MSG_CACHE_ENTRIES: usize = 64;
const REPLY_MSG_CACHE_TTL: Duration = Duration::from_secs(600);

type ForwardLimitsSig = (usize, usize, usize, usize);
type ReplyLimitsSig = (usize, usize, usize, usize, usize, usize);

fn forward_limits_sig(limits: &ContentLimits) -> ForwardLimitsSig {
    (
        limits.forward_max_depth,
        limits.forward_max_items,
        limits.forward_max_node_chars,
        limits.forward_max_total_chars,
    )
}

fn reply_limits_sig(limits: &ContentLimits) -> ReplyLimitsSig {
    (
        limits.forward_max_depth,
        limits.forward_max_items,
        limits.forward_max_node_chars,
        limits.forward_max_total_chars,
        limits.reply_forward_snippet_max_chars,
        limits.vision_max_images,
    )
}

fn apply_forward_item_limits(
    items: &mut Vec<ForwardedItem>,
    truncated: &mut bool,
    limits: &ContentLimits,
) {
    let mut kept = Vec::with_capacity(items.len().min(limits.forward_max_items));
    let mut total_chars = 0_usize;
    for mut item in items.drain(..) {
        if kept.len() >= limits.forward_max_items || total_chars >= limits.forward_max_total_chars {
            *truncated = true;
            break;
        }
        let remaining = limits.forward_max_total_chars.saturating_sub(total_chars);
        if let Some(ref t) = item.text {
            let cap = remaining.min(limits.forward_max_node_chars);
            if t.chars().count() > cap {
                *truncated = true;
            }
            let clipped = compact_snippet(t, cap);
            total_chars += clipped.chars().count();
            item.text = Some(clipped);
        }
        total_chars += item.author_name.chars().count() + 8;
        kept.push(item);
    }
    *items = kept;
}

#[derive(Clone)]
struct CachedForward {
    items: Vec<ForwardedItem>,
    truncated: bool,
    cached_at: Instant,
}

#[derive(Clone)]
struct CachedReplyMsg {
    reply_context: ReplyContext,
    is_bot_author: bool,
    limits_sig: ReplyLimitsSig,
    cached_at: Instant,
}

#[derive(Clone)]
pub struct OneBotV11Config {
    pub http_base: String,
    pub ws_url: Option<String>,
    pub access_token: Option<String>,
    pub self_id: String,
    pub aliases: Vec<String>,
    pub default_group_member_tier: TrustTier,
    pub stt: Option<SttConfig>,
    pub asr: Option<Arc<dyn AsrSeam>>,
    pub stickers_root: PathBuf,
    pub content_limits: ContentLimits,
}

impl std::fmt::Debug for OneBotV11Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneBotV11Config")
            .field("http_base", &self.http_base)
            .field("ws_url", &self.ws_url)
            .field("self_id", &self.self_id)
            .field("aliases", &self.aliases)
            .field("default_group_member_tier", &self.default_group_member_tier)
            .field("asr", &self.asr.as_ref().map(|a| a.provider_id()))
            .field("content_limits", &self.content_limits)
            .finish()
    }
}

impl OneBotV11Config {
    pub fn new(http_base: String, self_id: String) -> Self {
        Self {
            http_base,
            ws_url: None,
            access_token: None,
            self_id,
            aliases: vec!["martin".to_string(), "马丁".to_string()],
            default_group_member_tier: TrustTier::Member,
            stt: None,
            asr: None,
            stickers_root: PathBuf::from("data/stickers"),
            content_limits: ContentLimits::default(),
        }
    }

    pub fn effective_asr(&self) -> Option<Arc<dyn AsrSeam>> {
        if let Some(asr) = &self.asr {
            return Some(Arc::clone(asr));
        }
        self.stt
            .as_ref()
            .map(|s| Arc::new(OpenAiAudioTranscribeAsr::from_stt_config(s)) as Arc<dyn AsrSeam>)
    }
}

pub struct OneBotV11Adapter {
    client: reqwest::Client,
    cfg: OneBotV11Config,
    /// Outbound channel for sending OneBot v11 JSON action frames over the live WebSocket
    /// when `cfg.http_base` is empty (supports WS-only NapCat deployments with zero HTTP server).
    ws_tx: Mutex<Option<mpsc::Sender<String>>>,
    /// Pending OneBot v11 WS action responses keyed by unique `echo` token.
    ws_pending: Mutex<HashMap<String, oneshot::Sender<serde_json::Value>>>,
    /// Shared bot self-identity store (`self_id`, QQ `nickname`, per-group `card` with TTL).
    bot_identity: Arc<BotIdentityStore>,
    /// Optional hot-reloading persona registry used to resolve per-scope `ContentLimits` overrides.
    persona: Option<Arc<PersonaRegistry>>,
    /// Deduplicates concurrent `get_group_member_info` refreshes per `scope_key`.
    refreshing_group_cards: Mutex<HashSet<String>>,
    /// Bounded ring of `just-martin`'s own sent `message_id`s so sibling-bot `message_sent`
    /// events (e.g. Karta link previews when NapCat `reportSelfMessage` is enabled) can be
    /// passively recorded without duplicating `just-martin`'s own replies.
    own_sent_msg_ids: Mutex<VecDeque<String>>,
    /// Bounded TTL cache for expanded `get_forward_msg` payloads keyed by `(forward_id, limits_sig)`.
    forward_cache: Mutex<VecDeque<((String, ForwardLimitsSig), CachedForward)>>,
    /// Bounded TTL cache for `get_msg` reply hydration keyed strictly by `(scope_key, target_event_id)`.
    /// Always gated behind SQLite `lookup_reply_target` tombstone checks AND evicted on recall notices.
    reply_msg_cache: Mutex<VecDeque<((String, String), CachedReplyMsg)>>,
}

struct InFlightRefreshGuard<'a> {
    set: &'a Mutex<HashSet<String>>,
    key: String,
}

impl Drop for InFlightRefreshGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.set.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.key);
    }
}

impl OneBotV11Adapter {
    pub fn new(cfg: OneBotV11Config) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let bot_identity = Arc::new(BotIdentityStore::new());
        if !cfg.self_id.trim().is_empty() {
            bot_identity.set_platform_identity("qq", Some(&cfg.self_id), None, None);
        }
        Self {
            client,
            cfg,
            ws_tx: Mutex::new(None),
            ws_pending: Mutex::new(HashMap::new()),
            bot_identity,
            persona: None,
            refreshing_group_cards: Mutex::new(HashSet::new()),
            own_sent_msg_ids: Mutex::new(VecDeque::new()),
            forward_cache: Mutex::new(VecDeque::new()),
            reply_msg_cache: Mutex::new(VecDeque::new()),
        }
    }

    pub fn with_persona(mut self, persona: Arc<PersonaRegistry>) -> Self {
        self.persona = Some(persona);
        self
    }

    fn effective_limits_for_scope(&self, scope: &ActiveScope) -> ContentLimits {
        match self.persona.as_ref() {
            Some(persona) => persona.effective_content_limits(scope, &self.cfg.content_limits),
            None => self.cfg.content_limits.sanitized(),
        }
    }

    fn get_cached_forward(
        &self,
        forward_id: &str,
        limits: &ContentLimits,
    ) -> Option<(Vec<ForwardedItem>, bool)> {
        let sig = forward_limits_sig(limits);
        let now = Instant::now();
        let mut cache = self.forward_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(_, entry)| now.duration_since(entry.cached_at) < FORWARD_CACHE_TTL);
        cache
            .iter()
            .find(|((k, s), _)| k == forward_id && *s == sig)
            .map(|(_, entry)| (entry.items.clone(), entry.truncated))
    }

    fn put_cached_forward(
        &self,
        forward_id: &str,
        limits: &ContentLimits,
        items: &[ForwardedItem],
        truncated: bool,
    ) {
        if forward_id.trim().is_empty() || items.is_empty() {
            return;
        }
        let sig = forward_limits_sig(limits);
        let now = Instant::now();
        let mut cache = self.forward_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|((k, s), entry)| {
            !(k == forward_id && *s == sig)
                && now.duration_since(entry.cached_at) < FORWARD_CACHE_TTL
        });
        while cache.len() >= MAX_FORWARD_CACHE_ENTRIES {
            cache.pop_front();
        }
        cache.push_back((
            (forward_id.to_string(), sig),
            CachedForward {
                items: items.to_vec(),
                truncated,
                cached_at: now,
            },
        ));
    }

    fn get_cached_reply_msg(
        &self,
        scope_key: &str,
        target_event_id: &str,
        limits: &ContentLimits,
    ) -> Option<(ReplyContext, bool)> {
        let sig = reply_limits_sig(limits);
        let now = Instant::now();
        let mut cache = self
            .reply_msg_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.retain(|(_, entry)| now.duration_since(entry.cached_at) < REPLY_MSG_CACHE_TTL);
        cache
            .iter()
            .find(|((sc, eid), entry)| {
                sc == scope_key && eid == target_event_id && entry.limits_sig == sig
            })
            .map(|(_, entry)| (entry.reply_context.clone(), entry.is_bot_author))
    }

    fn put_cached_reply_msg(
        &self,
        scope_key: &str,
        target_event_id: &str,
        limits: &ContentLimits,
        rc: &ReplyContext,
        is_bot_author: bool,
    ) {
        if scope_key.is_empty() || target_event_id.is_empty() || rc.unavailable_or_recalled {
            return;
        }
        let sig = reply_limits_sig(limits);
        let now = Instant::now();
        let mut cache = self
            .reply_msg_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.retain(|((sc, eid), entry)| {
            !(sc == scope_key && eid == target_event_id)
                && now.duration_since(entry.cached_at) < REPLY_MSG_CACHE_TTL
        });
        while cache.len() >= MAX_REPLY_MSG_CACHE_ENTRIES {
            cache.pop_front();
        }
        cache.push_back((
            (scope_key.to_string(), target_event_id.to_string()),
            CachedReplyMsg {
                reply_context: rc.clone(),
                is_bot_author,
                limits_sig: sig,
                cached_at: now,
            },
        ));
    }

    fn evict_cached_reply_msg(&self, scope_key: &str, target_event_id: &str) {
        let mut cache = self
            .reply_msg_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.retain(|((sc, eid), _)| !(sc == scope_key && eid == target_event_id));
    }

    fn remember_own_sent_msg_id(&self, msg_id: Option<&str>) {
        let Some(id) = msg_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let mut ring = self
            .own_sent_msg_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if ring.iter().any(|existing| existing == id) {
            return;
        }
        if ring.len() >= MAX_OWN_SENT_MSG_IDS {
            ring.pop_front();
        }
        ring.push_back(id.to_string());
    }

    fn is_own_sent_msg_id(&self, msg_id: &str) -> bool {
        let ring = self
            .own_sent_msg_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ring.iter().any(|existing| existing == msg_id)
    }

    pub fn with_bot_identity(mut self, store: Arc<BotIdentityStore>) -> Self {
        if !self.cfg.self_id.trim().is_empty() {
            store.set_platform_identity("qq", Some(&self.cfg.self_id), None, None);
        }
        self.bot_identity = store;
        self
    }

    pub fn bot_identity(&self) -> Arc<BotIdentityStore> {
        Arc::clone(&self.bot_identity)
    }

    fn effective_self_id(&self) -> String {
        self.bot_identity
            .platform_self_id("qq")
            .unwrap_or_else(|| self.cfg.self_id.clone())
    }

    fn effective_aliases_for_scope(&self, scope: &ActiveScope) -> Vec<String> {
        let mut out = self.cfg.aliases.clone();
        for dyn_alias in self.bot_identity.dynamic_aliases_for_scope(scope) {
            if !out
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&dyn_alias))
            {
                out.push(dyn_alias);
            }
        }
        out
    }

    /// Queries OneBot v11 `get_login_info` and caches the bot's own QQ ID & global nickname.
    pub async fn refresh_login_info(&self, cancel: &CancellationToken) {
        match self
            .call_action_bounded(
                "get_login_info",
                serde_json::json!({}),
                Duration::from_secs(5),
                cancel,
            )
            .await
        {
            Ok(resp) => {
                let data = &resp["data"];
                let uid = json_id_to_string(&data["user_id"]);
                let nick = data["nickname"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if uid.is_some() || nick.is_some() {
                    self.bot_identity
                        .set_platform_identity("qq", uid.as_deref(), None, nick);
                    tracing::info!(
                        self_id = %uid.as_deref().unwrap_or(&self.cfg.self_id),
                        nickname = ?nick,
                        "resolved OneBot v11 bot login identity"
                    );
                }
            }
            Err(e) => {
                tracing::debug!(error = %e, "OneBot v11 get_login_info failed");
            }
        }
    }

    /// Queries OneBot v11 `get_group_member_info` for the bot itself in `group_id`, caching its
    /// per-group card (and updating global nickname if present). Deduplicated per scope.
    pub async fn refresh_group_card(
        &self,
        scope: &ActiveScope,
        group_id: &str,
        cancel: &CancellationToken,
    ) {
        let self_id = self.effective_self_id();
        if self_id.is_empty() {
            return;
        }
        let scope_key = scope.to_key();
        {
            let mut inflight = self
                .refreshing_group_cards
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !inflight.insert(scope_key.clone()) {
                return;
            }
        }
        let _guard = InFlightRefreshGuard {
            set: &self.refreshing_group_cards,
            key: scope_key,
        };

        let params = serde_json::json!({
            "group_id": parse_qq_id(group_id),
            "user_id": parse_qq_id(&self_id),
            "no_cache": false,
        });
        match self
            .call_action_bounded(
                "get_group_member_info",
                params,
                Duration::from_secs(5),
                cancel,
            )
            .await
        {
            Ok(resp) => {
                let data = &resp["data"];
                let card = data["card"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let nick = data["nickname"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                self.bot_identity.set_scope_card(scope, card);
                if nick.is_some() {
                    self.bot_identity
                        .set_platform_identity("qq", Some(&self_id), None, nick);
                }
                tracing::info!(
                    scope = %scope,
                    self_id = %self_id,
                    nickname = ?nick,
                    group_card = ?card,
                    "resolved OneBot v11 bot group card"
                );
            }
            Err(e) => {
                tracing::debug!(
                    scope = %scope,
                    error = %e,
                    "OneBot v11 get_group_member_info failed for bot self"
                );
            }
        }
    }

    async fn call_action_ws(
        &self,
        action: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, SeamError> {
        let tx = {
            let guard = self.ws_tx.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        }
        .ok_or_else(|| SeamError::Adapter("OneBot v11 WebSocket is not connected".to_string()))?;

        let echo = format!("jm-{}", uuid::Uuid::new_v4().simple());
        let payload = serde_json::json!({
            "action": action.trim_start_matches('/'),
            "params": body,
            "echo": echo,
        })
        .to_string();

        let (resp_tx, resp_rx) = oneshot::channel();
        {
            let mut pending = self.ws_pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.insert(echo.clone(), resp_tx);
        }

        if let Err(e) = tx.send(payload).await {
            let mut pending = self.ws_pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.remove(&echo);
            return Err(SeamError::Adapter(format!(
                "OneBot v11 WS send failed for `{action}`: {e}"
            )));
        }

        let res = tokio::time::timeout(Duration::from_secs(15), resp_rx).await;
        match res {
            Ok(Ok(json)) => {
                validate_onebot_action_response(action, &json)?;
                Ok(json)
            }
            Ok(Err(_)) => Err(SeamError::Adapter(format!(
                "OneBot v11 WS disconnected while awaiting `{action}`"
            ))),
            Err(_) => {
                let mut pending = self.ws_pending.lock().unwrap_or_else(|e| e.into_inner());
                pending.remove(&echo);
                Err(SeamError::Timeout(15_000))
            }
        }
    }

    async fn call_action(
        &self,
        action: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, SeamError> {
        if self.cfg.http_base.trim().is_empty() {
            return self.call_action_ws(action, body).await;
        }
        let url = format!(
            "{}/{}",
            self.cfg.http_base.trim_end_matches('/'),
            action.trim_start_matches('/')
        );
        let mut req = self.client.post(&url).json(&body);
        if let Some(tok) = self.cfg.access_token.as_deref().filter(|t| !t.is_empty()) {
            req = req.bearer_auth(tok);
        }
        let mut resp = req
            .send()
            .await
            .map_err(|e| SeamError::Adapter(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(SeamError::Adapter(format!(
                "OneBot v11 `{action}` HTTP {}",
                resp.status()
            )));
        }
        let mut buf = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| SeamError::Adapter(e.to_string()))?
        {
            if buf.len().saturating_add(chunk.len()) > MAX_ONEBOT_ACTION_RESPONSE_BYTES {
                return Err(SeamError::Adapter(format!(
                    "OneBot v11 `{action}` response exceeded {MAX_ONEBOT_ACTION_RESPONSE_BYTES}-byte cap"
                )));
            }
            buf.extend_from_slice(&chunk);
        }
        let json: serde_json::Value =
            serde_json::from_slice(&buf).map_err(|e| SeamError::Adapter(e.to_string()))?;
        validate_onebot_action_response(action, &json)?;
        Ok(json)
    }

    async fn call_action_bounded(
        &self,
        action: &str,
        body: serde_json::Value,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<serde_json::Value, SeamError> {
        tokio::select! {
            _ = cancel.cancelled() => Err(SeamError::Cancelled),
            res = tokio::time::timeout(timeout, self.call_action(action, body)) => match res {
                Ok(inner) => inner,
                Err(_) => Err(SeamError::Timeout(timeout.as_millis() as u64)),
            }
        }
    }

    /// Hydrates reply context (via local SQLite first, `get_msg` fallback on cache miss),
    /// bounded recursive `get_forward_msg` expansion, `get_image` base64 fallback, and optional
    /// `get_record` voice STT — strictly gated to `>= Member` to prevent low-trust DoS.
    pub async fn hydrate_inbound_event(
        &self,
        ev: &mut InboundEvent,
        handle: &RuntimeHandle,
        cancel: &CancellationToken,
    ) {
        if ev.kind != InboundEventKind::Message {
            return;
        }
        let eff_tier = handle.resolve_effective_tier(ev);

        // 1. Reply target lookup: ALWAYS check local SQLite first (0 RPCs + recall tombstone enforcement!).
        if let Some(rid) = ev.reply_to_event_id.clone()
            && ev.reply_context.is_none()
        {
            match handle
                .lookup_reply_target(ev.scope.clone(), rid.clone())
                .await
            {
                Some(ReplyLookup::Recalled) => {
                    ev.reply_context = Some(ReplyContext {
                        target_event_id: rid,
                        unavailable_or_recalled: true,
                        ..Default::default()
                    });
                }
                Some(ReplyLookup::Found {
                    actor_id,
                    text_content,
                    attachments,
                    forward_context,
                    ..
                }) => {
                    // Mark quote-reply to bot BEFORE `ChannelScheduler` so QQ quote-replies without `@bot`
                    // can also trigger safe barge-in cleanly (even when attaching a merged forward bundle!).
                    if actor_id == "just-martin"
                        && !ev.is_single_message_forward()
                        && !ev.is_automatic_forward()
                    {
                        ev.mentions_bot = true;
                    }
                    // Upgrade legacy/unexpanded merged-forward stubs stored in SQLite (e.g. Karta
                    // `com.tencent.multimsg` cards saved before `get_forward_msg` expansion existed
                    // or whose initial expansion timed out) by re-hydrating via `get_msg` + `get_forward_msg`.
                    let is_unexpanded_forward_stub = text_content.is_none()
                        && forward_context
                            .as_ref()
                            .is_none_or(|fc| fc.items.is_empty())
                        && (attachments.iter().any(ForwardContext::is_preview_stub)
                            || forward_context
                                .as_ref()
                                .is_some_and(|fc| fc.origin_kind == "merged_forward"));
                    if eff_tier >= TrustTier::Member && is_unexpanded_forward_stub {
                        self.hydrate_missing_reply_via_get_msg(ev, &rid, false, cancel)
                            .await;
                    }
                }
                Some(ReplyLookup::NotFound) | None => {
                    if eff_tier >= TrustTier::Member {
                        self.hydrate_missing_reply_via_get_msg(ev, &rid, true, cancel)
                            .await;
                    }
                }
            }
        }

        if eff_tier < TrustTier::Member {
            return;
        }
        let limits = self.effective_limits_for_scope(&ev.scope);

        // 2. Merged forward expansion (`get_forward_msg`) with configurable depth/count/char/cycle caps.
        if let Some(fc) = ev.forward_context.as_mut()
            && fc.origin_kind == "merged_forward"
        {
            if !fc.items.is_empty() {
                apply_forward_item_limits(&mut fc.items, &mut fc.truncated, &limits);
                fc.origin_label = format!("合并转发({}条)", fc.items.len());
            } else if let Some(fid) = fc.forward_id.clone() {
                let (items, truncated) =
                    if let Some(cached) = self.get_cached_forward(&fid, &limits) {
                        cached
                    } else {
                        let mut visited = HashSet::new();
                        let mut total_chars = 0_usize;
                        let mut items = Vec::new();
                        let mut truncated = false;
                        self.expand_forward_chain(
                            &fid,
                            0,
                            &limits,
                            &mut visited,
                            &mut items,
                            &mut total_chars,
                            &mut truncated,
                            cancel,
                        )
                        .await;
                        if !items.is_empty() {
                            self.put_cached_forward(&fid, &limits, &items, truncated);
                        }
                        (items, truncated)
                    };
                if !items.is_empty() {
                    fc.origin_label = format!("合并转发({}条)", items.len());
                    fc.items = items;
                    fc.truncated = truncated;
                    // Drop redundant truncated `com.tencent.multimsg` preview stub once full items are expanded
                    ev.attachments
                        .retain(|a| !ForwardContext::is_preview_stub(a));
                } else {
                    fc.truncated = true;
                }
            }
        }

        // 3. `get_image` base64 fallback for URL-less local QQ images (bounded by `vision_max_images`)
        // + optional `get_record` STT (always runs even when `vision_max_images == 0`).
        let mut hydrated_visual = 0_usize;
        let mut hydrated_voice = 0_usize;
        for att in &mut ev.attachments {
            let is_visual = matches!(att.kind, AttachmentKind::Image | AttachmentKind::Sticker);
            let is_voice = att.kind == AttachmentKind::Voice;
            if is_visual {
                if hydrated_visual >= limits.vision_max_images {
                    continue;
                }
                // L0 Zero-Download cache check before calling NapCat `get_image`!
                if let Some(uid) = att
                    .file_unique_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && let Some(hint) = handle
                        .lookup_l0_media_hint(ev.scope.clone(), uid.to_string())
                        .await
                {
                    att.summary = Some(hint.summary_text);
                    if hint.is_known_active_sticker {
                        att.kind = AttachmentKind::Sticker;
                    }
                    if !hint.is_complex_detail {
                        continue;
                    }
                }
                hydrated_visual += 1;
            } else if is_voice {
                if hydrated_voice >= 2 {
                    continue;
                }
                hydrated_voice += 1;
            } else {
                continue;
            }
            self.hydrate_onebot_attachment(att, limits.vision_max_image_bytes, cancel)
                .await;
        }
        if let Some(fc) = ev.forward_context.as_mut() {
            let mut fwd_visual = 0_usize;
            let mut fwd_voice = 0_usize;
            for item in &mut fc.items {
                for att in &mut item.attachments {
                    let is_visual =
                        matches!(att.kind, AttachmentKind::Image | AttachmentKind::Sticker);
                    let is_voice = att.kind == AttachmentKind::Voice;
                    if is_visual {
                        if fwd_visual >= limits.vision_max_images {
                            continue;
                        }
                        fwd_visual += 1;
                    } else if is_voice {
                        if fwd_voice >= 2 {
                            continue;
                        }
                        fwd_voice += 1;
                    } else {
                        continue;
                    }
                    self.hydrate_onebot_attachment(att, limits.vision_max_image_bytes, cancel)
                        .await;
                }
                if fwd_visual >= limits.vision_max_images && fwd_voice >= 2 {
                    break;
                }
            }
        }
        if let Some(rc) = ev.reply_context.as_mut()
            && !rc.unavailable_or_recalled
        {
            let mut reply_visual = 0_usize;
            let mut reply_voice = 0_usize;
            for att in &mut rc.media {
                let is_visual = matches!(att.kind, AttachmentKind::Image | AttachmentKind::Sticker);
                let is_voice = att.kind == AttachmentKind::Voice;
                if is_visual {
                    if reply_visual >= limits.vision_max_images {
                        continue;
                    }
                    reply_visual += 1;
                } else if is_voice {
                    if reply_voice >= 2 {
                        continue;
                    }
                    reply_voice += 1;
                } else {
                    continue;
                }
                self.hydrate_onebot_attachment(att, limits.vision_max_image_bytes, cancel)
                    .await;
            }
        }
    }

    async fn hydrate_missing_reply_via_get_msg(
        &self,
        ev: &mut InboundEvent,
        rid: &str,
        fail_soft_unavailable: bool,
        cancel: &CancellationToken,
    ) {
        let limits = self.effective_limits_for_scope(&ev.scope);
        let scope_key = ev.scope.to_key();
        if let Some((cached_rc, is_bot_author)) =
            self.get_cached_reply_msg(&scope_key, rid, &limits)
        {
            if is_bot_author && !ev.is_single_message_forward() && !ev.is_automatic_forward() {
                ev.mentions_bot = true;
            }
            ev.reply_context = Some(cached_rc);
            return;
        }
        let res = self
            .call_action_bounded(
                "get_msg",
                serde_json::json!({ "message_id": parse_qq_id(rid) }),
                Duration::from_secs(4),
                cancel,
            )
            .await;
        match res {
            Ok(json) => {
                let data = &json["data"];
                let sender = &data["sender"];
                let author_id = json_id_to_string(&sender["user_id"])
                    .or_else(|| json_id_to_string(&data["user_id"]));
                let self_id = self.effective_self_id();
                let is_bot_author =
                    !self_id.is_empty() && author_id.as_deref() == Some(self_id.as_str());
                if is_bot_author && !ev.is_single_message_forward() && !ev.is_automatic_forward() {
                    ev.mentions_bot = true;
                }
                let author_name = sender["card"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| sender["nickname"].as_str().filter(|s| !s.trim().is_empty()))
                    .map(str::to_string)
                    .or_else(|| author_id.clone());
                let aliases = self.effective_aliases_for_scope(&ev.scope);
                let parsed = parse_onebot_message_body(
                    &data["message"],
                    data["raw_message"].as_str(),
                    &self_id,
                    &aliases,
                );
                let mut media = parsed.attachments;
                let mut snippet = if parsed.text.is_empty() {
                    None
                } else {
                    Some(compact_snippet(&parsed.text, 240))
                };

                // Expand quoted merged forward messages (both `"forward"` segments and NapCat
                // `com.tencent.multimsg` JSON cards carrying `meta.detail.resid`) via `get_forward_msg`
                // so full post text + real image attachments are visible to Zone 3 and Vision.
                if let Some(mut fc) = parsed.forward_context
                    && fc.origin_kind == "merged_forward"
                {
                    if !fc.items.is_empty() {
                        apply_forward_item_limits(&mut fc.items, &mut fc.truncated, &limits);
                    } else if let Some(fid) = fc.forward_id.clone() {
                        let (items, truncated) =
                            if let Some(cached) = self.get_cached_forward(&fid, &limits) {
                                cached
                            } else {
                                let mut visited = HashSet::new();
                                let mut total_chars = 0_usize;
                                let mut items = Vec::new();
                                let mut truncated = false;
                                self.expand_forward_chain(
                                    &fid,
                                    0,
                                    &limits,
                                    &mut visited,
                                    &mut items,
                                    &mut total_chars,
                                    &mut truncated,
                                    cancel,
                                )
                                .await;
                                if !items.is_empty() {
                                    self.put_cached_forward(&fid, &limits, &items, truncated);
                                }
                                (items, truncated)
                            };
                        if !items.is_empty() {
                            fc.items = items;
                            fc.truncated = truncated;
                        }
                    }
                    if !fc.items.is_empty() {
                        let (forward_snippet, forward_media) = fc.extract_reply_summary_and_media(
                            limits.reply_forward_snippet_max_chars,
                            limits.vision_max_images,
                        );
                        if let Some(fs) = forward_snippet {
                            snippet = Some(match snippet {
                                Some(existing) if !existing.trim().is_empty() => compact_snippet(
                                    &format!("{existing} {fs}"),
                                    limits.reply_forward_snippet_max_chars,
                                ),
                                _ => fs,
                            });
                        }
                        if !forward_media.is_empty() || snippet.is_some() {
                            media.retain(|a| !ForwardContext::is_preview_stub(a));
                            media.extend(forward_media);
                        }
                    }
                }

                let rc = ReplyContext {
                    target_event_id: rid.to_string(),
                    author_id,
                    author_name,
                    author_tier: None,
                    quote_text: None,
                    snippet,
                    is_external: false,
                    unavailable_or_recalled: false,
                    media,
                };
                self.put_cached_reply_msg(&scope_key, rid, &limits, &rc, is_bot_author);
                ev.reply_context = Some(rc);
            }
            Err(_) => {
                // Target recalled or evicted from NTQQ cache -> fail soft to unavailable marker
                // (skipped when upgrading a legacy SQLite row that already exists locally).
                if fail_soft_unavailable {
                    ev.reply_context = Some(ReplyContext {
                        target_event_id: rid.to_string(),
                        unavailable_or_recalled: true,
                        ..Default::default()
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_forward_chain<'a>(
        &'a self,
        forward_id: &'a str,
        depth: usize,
        limits: &'a ContentLimits,
        visited: &'a mut HashSet<String>,
        items: &'a mut Vec<ForwardedItem>,
        total_chars: &'a mut usize,
        truncated: &'a mut bool,
        cancel: &'a CancellationToken,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            if depth >= limits.forward_max_depth
                || items.len() >= limits.forward_max_items
                || *total_chars >= limits.forward_max_total_chars
                || !visited.insert(forward_id.to_string())
            {
                *truncated = true;
                return;
            }
            let Ok(json) = self
                .call_action_bounded(
                    "get_forward_msg",
                    serde_json::json!({
                        "message_id": forward_id,
                        "id": forward_id,
                    }),
                    Duration::from_secs(5),
                    cancel,
                )
                .await
            else {
                *truncated = true;
                return;
            };
            let nodes = json["data"]["messages"]
                .as_array()
                .or_else(|| json["data"]["message"].as_array());
            let Some(nodes) = nodes else {
                *truncated = true;
                return;
            };
            for node in nodes {
                if items.len() >= limits.forward_max_items
                    || *total_chars >= limits.forward_max_total_chars
                {
                    *truncated = true;
                    break;
                }
                let self_id = self.effective_self_id();
                let (item, nested_ids) = parse_forward_node(node, &self_id, &self.cfg.aliases);
                if let Some(mut item) = item {
                    let remaining = limits.forward_max_total_chars.saturating_sub(*total_chars);
                    if let Some(ref t) = item.text {
                        let clipped =
                            compact_snippet(t, remaining.min(limits.forward_max_node_chars));
                        *total_chars += clipped.chars().count();
                        item.text = Some(clipped);
                    }
                    *total_chars += item.author_name.chars().count() + 8;
                    items.push(item);
                }
                for nid in nested_ids {
                    self.expand_forward_chain(
                        &nid,
                        depth + 1,
                        limits,
                        visited,
                        items,
                        total_chars,
                        truncated,
                        cancel,
                    )
                    .await;
                }
            }
        })
    }

    async fn hydrate_onebot_attachment(
        &self,
        att: &mut AttachmentRef,
        max_image_bytes: usize,
        cancel: &CancellationToken,
    ) {
        // 1. Image/Sticker with missing URL -> try NapCat `get_image` (prefers `data.base64` with magic-byte check!)
        if att.url.is_none()
            && matches!(att.kind, AttachmentKind::Image | AttachmentKind::Sticker)
            && let Some(file) = att
                .local_path
                .as_deref()
                .filter(|f| is_safe_onebot_file_id(f))
            && let Ok(json) = self
                .call_action_bounded(
                    "get_image",
                    serde_json::json!({ "file": file }),
                    Duration::from_secs(5),
                    cancel,
                )
                .await
        {
            if let Some(b64) = json["data"]["base64"].as_str()
                && let Some(bytes) = decode_base64(b64)
                && !bytes.is_empty()
                && bytes.len() <= max_image_bytes
                && let Some(mime) = sniff_image_mime(&bytes)
            {
                att.mime_type = Some(mime.to_string());
                att.url = Some(format!("data:{mime};base64,{}", encode_base64(&bytes)));
                return;
            }
            if let Some(url) = json["data"]["url"]
                .as_str()
                .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
            {
                att.url = Some(url.to_string());
            }
        }

        // 2. Voice (`record`) -> optional pluggable `AsrSeam` via NapCat `get_record(out_format="mp3")`
        if let Some(asr) = self.cfg.effective_asr()
            && att.kind == AttachmentKind::Voice
            && att.summary.is_none()
            && att.file_size.is_none_or(|s| s as usize <= MAX_AUDIO_BYTES)
            && let Some(file) = att
                .local_path
                .as_deref()
                .filter(|f| is_safe_onebot_file_id(f))
            && let Ok(json) = self
                .call_action_bounded(
                    "get_record",
                    serde_json::json!({ "file": file, "out_format": "mp3" }),
                    Duration::from_secs(8),
                    cancel,
                )
                .await
            && let Some(b64) = json["data"]["base64"].as_str()
            && let Some(bytes) = decode_base64(b64)
            && !bytes.is_empty()
            && bytes.len() <= MAX_AUDIO_BYTES
        {
            match asr
                .transcribe(AsrInput {
                    bytes,
                    filename: "qq_voice.mp3".to_string(),
                    mime_type: "audio/mpeg".to_string(),
                    language_hint: None,
                    prompt_hint: None,
                    cancel: cancel.clone(),
                })
                .await
            {
                Ok(out) => att.summary = Some(out.render_summary()),
                Err(err) => {
                    tracing::debug!(error = %err, "OneBot voice ASR failed; keeping placeholder");
                }
            }
        }
    }

    /// Runs an auto-reconnecting forward WebSocket client against NapCat OneBot v11 (`ws://` or `wss://`),
    /// parsing inbound events and forwarding them into `handle`.
    pub async fn run_ws_loop(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) -> Result<(), SeamError> {
        let ws_url = self.cfg.ws_url.clone().ok_or_else(|| {
            SeamError::Adapter("ONEBOT_WS_URL is required for WebSocket mode".to_string())
        })?;
        let mut backoff_secs: u64 = 1;

        tracing::info!(ws_url = %ws_url, self_id = %self.cfg.self_id, "starting OneBot v11 WS adapter");

        loop {
            if shutdown.is_cancelled() {
                break;
            }

            let mut request = ws_url
                .as_str()
                .into_client_request()
                .map_err(|e| SeamError::Adapter(format!("invalid WS URL: {e}")))?;
            if let Some(tok) = self.cfg.access_token.as_deref().filter(|t| !t.is_empty())
                && let Ok(val) = HeaderValue::from_str(&format!("Bearer {tok}"))
            {
                request.headers_mut().insert("Authorization", val);
            }

            let connect_res = tokio::select! {
                _ = shutdown.cancelled() => break,
                r = tokio::time::timeout(WS_CONNECT_TIMEOUT, tokio_tungstenite::connect_async(request)) => r,
            };

            match connect_res {
                Ok(Ok((ws_stream, _))) => {
                    tracing::info!("connected to OneBot v11 WebSocket");
                    backoff_secs = 1;
                    let (mut ws_write, mut ws_read) = ws_stream.split();
                    let (out_tx, mut out_rx) = mpsc::channel::<String>(64);
                    {
                        let mut guard = self.ws_tx.lock().unwrap_or_else(|e| e.into_inner());
                        *guard = Some(out_tx);
                    }
                    let writer_shutdown = shutdown.clone();
                    let writer_handle = tokio::spawn(async move {
                        loop {
                            tokio::select! {
                                _ = writer_shutdown.cancelled() => break,
                                msg = out_rx.recv() => match msg {
                                    Some(payload) => {
                                        if ws_write.send(WsMessage::Text(payload.into())).await.is_err() {
                                            break;
                                        }
                                    }
                                    None => break,
                                }
                            }
                        }
                    });
                    // Best-effort non-blocking lookup of the bot's own QQ ID & global nickname.
                    {
                        let adapter_login = Arc::clone(&self);
                        let cancel_login = shutdown.clone();
                        tokio::spawn(async move {
                            adapter_login.refresh_login_info(&cancel_login).await;
                        });
                    }
                    // Per-scope bounded FIFO hydrators keep WS reading completely non-blocking so slow
                    // ASR / `get_forward_msg` RPCs never freeze pings, stall other chats, or delay urgent `Recall`!
                    let hydrator_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_HYDRATIONS));
                    let mut scope_hydrators: HashMap<String, mpsc::Sender<InboundEvent>> =
                        HashMap::new();
                    loop {
                        let next_msg = tokio::select! {
                            _ = shutdown.cancelled() => break,
                            m = tokio::time::timeout(WS_READ_WATCHDOG_TIMEOUT, ws_read.next()) => m,
                        };
                        match next_msg {
                            Err(_) => {
                                tracing::warn!(
                                    "OneBot v11 WS heartbeat watchdog timed out; reconnecting"
                                );
                                break;
                            }
                            Ok(Some(Ok(msg))) if msg.is_text() => {
                                let Ok(txt) = msg.to_text() else {
                                    continue;
                                };
                                if txt.len() > MAX_ONEBOT_ACTION_RESPONSE_BYTES {
                                    tracing::warn!(
                                        bytes = txt.len(),
                                        "dropping oversized OneBot v11 WS text frame"
                                    );
                                    continue;
                                }
                                let Ok(json) = serde_json::from_str::<serde_json::Value>(txt)
                                else {
                                    continue;
                                };
                                // Deliver correlated WS action responses (`echo`) before inbound event parsing!
                                if json.get("post_type").is_none()
                                    && let Some(echo_id) = json.get("echo").and_then(|e| e.as_str())
                                {
                                    let tx_opt = {
                                        let mut pending = self
                                            .ws_pending
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        pending.remove(echo_id)
                                    };
                                    if let Some(resp_tx) = tx_opt {
                                        let _ = resp_tx.send(json);
                                    }
                                    continue;
                                }
                                if json["post_type"].as_str() == Some("meta_event") {
                                    continue;
                                }
                                // Passive read-only capture of sibling-bot `message_sent` events
                                // (e.g. Karta link previews on the same QQ account when NapCat
                                // `reportSelfMessage: true` is enabled). Never enters `scheduler`.
                                if json["post_type"].as_str() == Some("message_sent") {
                                    if let Some(msg_id) = json_id_to_string(&json["message_id"])
                                        && !self.is_own_sent_msg_id(&msg_id)
                                    {
                                        let msg_type =
                                            json["message_type"].as_str().unwrap_or("private");
                                        let target = if msg_type == "group" {
                                            json_id_to_string(&json["group_id"]).and_then(|gid| {
                                                ActiveScope::group("qq", &gid)
                                                    .ok()
                                                    .map(|sc| (sc, gid))
                                            })
                                        } else {
                                            json_id_to_string(&json["target_id"])
                                                .or_else(|| json_id_to_string(&json["user_id"]))
                                                .and_then(|uid| {
                                                    ActiveScope::private("qq", &uid)
                                                        .ok()
                                                        .map(|sc| (sc, uid))
                                                })
                                        };
                                        if let Some((scope, channel_id)) = target {
                                            let self_id = self.effective_self_id();
                                            let parsed = parse_onebot_message_body(
                                                &json["message"],
                                                json["raw_message"].as_str(),
                                                &self_id,
                                                &[],
                                            );
                                            let mut pieces = Vec::new();
                                            if !parsed.text.trim().is_empty() {
                                                pieces.push(parsed.text.trim().to_string());
                                            }
                                            for att in &parsed.attachments {
                                                pieces.push(att.render_placeholder());
                                            }
                                            let summary = pieces.join(" ");
                                            if !summary.is_empty() {
                                                let raw_ts = json["time"]
                                                    .as_i64()
                                                    .unwrap_or(0)
                                                    .saturating_mul(1_000);
                                                let ts = if raw_ts > 0 { raw_ts } else { now_ms() };
                                                handle.record_external_self_message(
                                                    scope,
                                                    channel_id,
                                                    msg_id,
                                                    format!(
                                                        "[同号模块输出] {}",
                                                        compact_snippet(&summary, 600)
                                                    ),
                                                    ts,
                                                );
                                            }
                                        }
                                    }
                                    continue;
                                }
                                // Live group card changes: update bot's own card immediately or
                                // passively record other group members' new card aliases.
                                if json["post_type"].as_str() == Some("notice")
                                    && json["notice_type"].as_str() == Some("group_card")
                                    && let (Some(gid), Some(uid)) = (
                                        json_id_to_string(&json["group_id"]),
                                        json_id_to_string(&json["user_id"]),
                                    )
                                    && let Ok(scope) = ActiveScope::group("qq", &gid)
                                {
                                    let card_new = json["card_new"]
                                        .as_str()
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty());
                                    let self_id = self.effective_self_id();
                                    if !self_id.is_empty() && uid == self_id {
                                        self.bot_identity.set_scope_card(&scope, card_new);
                                        tracing::info!(
                                            scope = %scope,
                                            card_new = ?card_new,
                                            "updated OneBot v11 bot group card from notice"
                                        );
                                    } else if let Some(new_name) = card_new {
                                        let ts = json["time"]
                                            .as_i64()
                                            .unwrap_or(0)
                                            .saturating_mul(1_000);
                                        handle.record_actor_alias(
                                            scope,
                                            uid,
                                            new_name.to_string(),
                                            if ts > 0 { ts } else { now_ms() },
                                        );
                                    }
                                    continue;
                                }
                                let secondary_alias = extract_onebot_secondary_alias(&json);
                                match self.parse_inbound(json) {
                                    Ok(ev) => {
                                        if ev.scope.is_group()
                                            && self.bot_identity.needs_scope_card_refresh(
                                                &ev.scope,
                                                BOT_GROUP_CARD_TTL,
                                            )
                                        {
                                            let adapter_card = Arc::clone(&self);
                                            let scope_card = ev.scope.clone();
                                            let gid_card = ev.channel_id.clone();
                                            let cancel_card = shutdown.clone();
                                            tokio::spawn(async move {
                                                adapter_card
                                                    .refresh_group_card(
                                                        &scope_card,
                                                        &gid_card,
                                                        &cancel_card,
                                                    )
                                                    .await;
                                            });
                                        }
                                        if ev.kind == InboundEventKind::Message
                                            && let Some(alias) = secondary_alias
                                        {
                                            handle.record_actor_alias(
                                                ev.scope.clone(),
                                                ev.actor_id.clone(),
                                                alias,
                                                ev.ts.saturating_sub(1),
                                            );
                                        }
                                        // Non-message events (`Recall`, `Edit`, `Poke`, `Reaction`) and
                                        // plain text messages bypass hydration and ingest at 0ms!
                                        if ev.kind != InboundEventKind::Message
                                            || !needs_onebot_hydration(&ev)
                                        {
                                            handle.ingest(ev);
                                            continue;
                                        }
                                        scope_hydrators.retain(|_, tx| !tx.is_closed());
                                        let scope_key = ev.scope.to_key();
                                        let tx = scope_hydrators
                                            .entry(scope_key)
                                            .or_insert_with(|| {
                                                let (tx, mut rx) =
                                                    mpsc::channel::<InboundEvent>(PER_SCOPE_HYDRATION_QUEUE);
                                                let adapter_c = Arc::clone(&self);
                                                let handle_c = handle.clone();
                                                let sem_c = Arc::clone(&hydrator_sem);
                                                let cancel_c = shutdown.clone();
                                                tokio::spawn(async move {
                                                    loop {
                                                        let next_ev = tokio::select! {
                                                            _ = cancel_c.cancelled() => break,
                                                            res = tokio::time::timeout(SCOPE_HYDRATOR_IDLE_TTL, rx.recv()) => match res {
                                                                Ok(Some(e)) => e,
                                                                _ => break,
                                                            }
                                                        };
                                                        let mut ev = next_ev;
                                                        if let Ok(_permit) = sem_c.acquire().await {
                                                            adapter_c
                                                                .hydrate_inbound_event(
                                                                    &mut ev, &handle_c, &cancel_c,
                                                                )
                                                                .await;
                                                        }
                                                        if !cancel_c.is_cancelled() {
                                                            handle_c.ingest(ev);
                                                        }
                                                    }
                                                });
                                                tx
                                            });
                                        if let Err(err) = tx.try_send(ev) {
                                            // Backpressure fallback: ingest unhydrated rather than blocking WS!
                                            handle.ingest(err.into_inner());
                                        }
                                    }
                                    Err(e) => {
                                        tracing::debug!(error = %e, "ignoring OneBot event");
                                    }
                                }
                            }
                            Ok(Some(Ok(msg))) if msg.is_close() => {
                                tracing::warn!("OneBot v11 WS closed by peer; reconnecting");
                                break;
                            }
                            Ok(Some(Ok(_))) => {}
                            Ok(Some(Err(e))) => {
                                tracing::warn!(error = %e, "OneBot v11 WS read error; reconnecting");
                                break;
                            }
                            Ok(None) => {
                                tracing::warn!("OneBot v11 WS stream ended; reconnecting");
                                break;
                            }
                        }
                    }
                    {
                        let mut guard = self.ws_tx.lock().unwrap_or_else(|e| e.into_inner());
                        *guard = None;
                    }
                    {
                        let mut pending = self.ws_pending.lock().unwrap_or_else(|e| e.into_inner());
                        pending.clear();
                    }
                    writer_handle.abort();
                }
                Ok(Err(e)) => {
                    tracing::warn!(error = %e, backoff_secs, "OneBot v11 WS connect failed");
                }
                Err(_) => {
                    tracing::warn!(backoff_secs, "OneBot v11 WS connect timed out");
                }
            }

            if shutdown.is_cancelled() {
                break;
            }
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
            }
            backoff_secs = (backoff_secs * 2).min(30);
        }

        Ok(())
    }
}

#[async_trait]
impl AdapterSeam for OneBotV11Adapter {
    fn platform(&self) -> &str {
        "qq"
    }

    fn supports_reaction(&self, emoji: &str) -> bool {
        qq_face_for_emoji(emoji).is_some()
    }

    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        match action {
            OutboundAction::Text {
                scope,
                channel_id,
                text,
                reply_to_event_id,
                mentions,
                ..
            } => {
                let mut segments = Vec::new();
                if let Some(rid) = reply_to_event_id.as_deref().map(str::trim)
                    && is_valid_onebot_reply_id(rid)
                {
                    segments.push(serde_json::json!({
                        "type": "reply",
                        "data": { "id": rid }
                    }));
                }
                let mut emitted_at = false;
                if scope.is_group() {
                    let mut seen_uids = HashSet::new();
                    for m in &mentions {
                        let uid = m.actor_id.trim();
                        // Strictly allow pure ASCII digits — NEVER emit `"all"` or non-numeric strings!
                        if is_valid_mention_actor_id("qq", uid) && seen_uids.insert(uid.to_string())
                        {
                            if emitted_at {
                                segments.push(serde_json::json!({
                                    "type": "text",
                                    "data": { "text": " " }
                                }));
                            }
                            segments.push(serde_json::json!({
                                "type": "at",
                                "data": { "qq": uid }
                            }));
                            emitted_at = true;
                        }
                    }
                }
                let body_text = if emitted_at && !text.starts_with(char::is_whitespace) {
                    format!(" {text}")
                } else {
                    text
                };
                segments.push(serde_json::json!({
                    "type": "text",
                    "data": { "text": body_text }
                }));

                let (endpoint, body) = match scope {
                    ActiveScope::Group { .. } => (
                        "send_group_msg",
                        serde_json::json!({
                            "group_id": parse_qq_id(&channel_id),
                            "message": segments,
                        }),
                    ),
                    ActiveScope::Private { .. } => (
                        "send_private_msg",
                        serde_json::json!({
                            "user_id": parse_qq_id(&channel_id),
                            "message": segments,
                        }),
                    ),
                };
                let resp = self.call_action(endpoint, body).await?;
                let msg_id = resp["data"]["message_id"]
                    .as_i64()
                    .map(|i| i.to_string())
                    .or_else(|| resp["data"]["message_id"].as_str().map(str::to_string));
                self.remember_own_sent_msg_id(msg_id.as_deref());
                Ok(msg_id)
            }
            OutboundAction::Reaction {
                target_event_id,
                emoji,
                ..
            } => {
                let emoji_id = map_emoji_to_qq_face(&emoji);
                let _ = self
                    .call_action(
                        "set_msg_emoji_like",
                        serde_json::json!({
                            "message_id": parse_qq_id(&target_event_id),
                            "emoji_id": emoji_id,
                        }),
                    )
                    .await?;
                Ok(None)
            }
            OutboundAction::Sticker {
                scope,
                channel_id,
                sticker_scope,
                file_path,
                reply_to_event_id,
                ..
            } => {
                if !sticker_scope.starts_with("pack/") && sticker_scope != scope.to_key() {
                    return Err(SeamError::Adapter(
                        "sticker scope isolation violation".to_string(),
                    ));
                }
                if !scope.is_group() && !sticker_scope.starts_with("pack/") {
                    return Err(SeamError::Adapter(
                        "group stickers are restricted to group scopes".to_string(),
                    ));
                }
                let fp_owned = PathBuf::from(&file_path);
                let root_owned = self.cfg.stickers_root.clone();
                let (bytes, _mime) = tokio::task::spawn_blocking(move || {
                    read_confined_sticker_bytes(&fp_owned, &root_owned, MAX_IMAGE_BYTES)
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("sticker read join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let b64_uri = format!("base64://{}", encode_base64(&bytes));
                let mut segments = Vec::with_capacity(2);
                if let Some(rid) = reply_to_event_id.as_deref().map(str::trim)
                    && is_valid_onebot_reply_id(rid)
                {
                    segments.push(serde_json::json!({
                        "type": "reply",
                        "data": { "id": rid }
                    }));
                }
                segments.push(serde_json::json!({
                    "type": "image",
                    "data": {
                        "file": b64_uri,
                        "sub_type": 1,
                        "summary": "[动画表情]",
                    }
                }));
                let (action, params) = if scope.is_group() {
                    (
                        "send_group_msg",
                        serde_json::json!({
                            "group_id": parse_qq_id(&channel_id),
                            "message": segments,
                        }),
                    )
                } else {
                    (
                        "send_private_msg",
                        serde_json::json!({
                            "user_id": parse_qq_id(&channel_id),
                            "message": segments,
                        }),
                    )
                };
                let resp = self.call_action(action, params).await?;
                let msg_id = resp["data"]["message_id"]
                    .as_i64()
                    .map(|i| i.to_string())
                    .or_else(|| resp["data"]["message_id"].as_str().map(str::to_string));
                self.remember_own_sent_msg_id(msg_id.as_deref());
                Ok(msg_id)
            }
            OutboundAction::Poke {
                scope,
                channel_id,
                target_actor_id,
            } => {
                let uid = target_actor_id.trim();
                if !is_valid_mention_actor_id("qq", uid) {
                    return Err(SeamError::Adapter(format!(
                        "refusing invalid QQ poke target `{target_actor_id}`"
                    )));
                }
                match scope {
                    ActiveScope::Group { .. } => {
                        let params = serde_json::json!({
                            "group_id": parse_qq_id(&channel_id),
                            "user_id": parse_qq_id(uid),
                        });
                        if let Err(primary_err) =
                            self.call_action("group_poke", params.clone()).await
                        {
                            tracing::debug!(
                                error = %primary_err,
                                "OneBot group_poke failed; falling back to send_poke"
                            );
                            let _ = self.call_action("send_poke", params).await?;
                        }
                    }
                    ActiveScope::Private { .. } => {
                        let params = serde_json::json!({
                            "user_id": parse_qq_id(uid),
                        });
                        if let Err(primary_err) =
                            self.call_action("friend_poke", params.clone()).await
                        {
                            tracing::debug!(
                                error = %primary_err,
                                "OneBot friend_poke failed; falling back to send_poke"
                            );
                            let _ = self.call_action("send_poke", params).await?;
                        }
                    }
                }
                Ok(None)
            }
            OutboundAction::Image {
                scope,
                channel_id,
                artifact_scope,
                file_path,
                caption,
                reply_to_event_id,
            } => {
                if artifact_scope != scope.to_key() {
                    return Err(SeamError::Adapter(
                        "outbound image scope isolation violation".to_string(),
                    ));
                }
                let (artifacts_root, _) =
                    crate::adapters::media_roots_from_stickers(&self.cfg.stickers_root);
                let fp = PathBuf::from(&file_path);
                let sk = scope.to_key();
                let (bytes, _mime) = tokio::task::spawn_blocking(move || {
                    crate::memory::store::read_confined_outbound_bytes(
                        &fp,
                        &[artifacts_root],
                        &sk,
                        crate::memory::store::ArtifactKind::Image,
                        crate::memory::store::MAX_OUTBOUND_IMAGE_BYTES,
                    )
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("onebot image read join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let b64_uri = format!("base64://{}", encode_base64(&bytes));
                let mut segments = Vec::with_capacity(3);
                if let Some(rid) = reply_to_event_id.as_deref().map(str::trim)
                    && is_valid_onebot_reply_id(rid)
                {
                    segments.push(serde_json::json!({ "type": "reply", "data": { "id": rid } }));
                }
                if let Some(cap) = caption.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    segments.push(serde_json::json!({ "type": "text", "data": { "text": format!("{cap}\n") } }));
                }
                segments.push(serde_json::json!({
                    "type": "image",
                    "data": { "file": b64_uri }
                }));
                let (action, params) = if scope.is_group() {
                    (
                        "send_group_msg",
                        serde_json::json!({ "group_id": parse_qq_id(&channel_id), "message": segments }),
                    )
                } else {
                    (
                        "send_private_msg",
                        serde_json::json!({ "user_id": parse_qq_id(&channel_id), "message": segments }),
                    )
                };
                let resp = self.call_action(action, params).await?;
                let msg_id = resp["data"]["message_id"]
                    .as_i64()
                    .map(|i| i.to_string())
                    .or_else(|| resp["data"]["message_id"].as_str().map(str::to_string));
                self.remember_own_sent_msg_id(msg_id.as_deref());
                Ok(msg_id)
            }
            OutboundAction::File {
                scope,
                channel_id,
                artifact_scope,
                file_path,
                file_name,
                ..
            } => {
                if artifact_scope != scope.to_key() {
                    return Err(SeamError::Adapter(
                        "outbound file scope isolation violation".to_string(),
                    ));
                }
                let (artifacts_root, _) =
                    crate::adapters::media_roots_from_stickers(&self.cfg.stickers_root);
                let fp = PathBuf::from(&file_path);
                let sk = scope.to_key();
                let (bytes, _mime) = tokio::task::spawn_blocking(move || {
                    crate::memory::store::read_confined_outbound_bytes(
                        &fp,
                        &[artifacts_root],
                        &sk,
                        crate::memory::store::ArtifactKind::File,
                        crate::memory::store::MAX_OUTBOUND_FILE_BYTES,
                    )
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("onebot file read join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let safe_name = if file_name.trim().is_empty() {
                    "artifact.bin".to_string()
                } else {
                    file_name.trim().chars().take(128).collect()
                };
                let b64_uri = format!("base64://{}", encode_base64(&bytes));
                let (action, params) = if scope.is_group() {
                    (
                        "upload_group_file",
                        serde_json::json!({
                            "group_id": parse_qq_id(&channel_id),
                            "file": b64_uri,
                            "name": safe_name,
                        }),
                    )
                } else {
                    (
                        "upload_private_file",
                        serde_json::json!({
                            "user_id": parse_qq_id(&channel_id),
                            "file": b64_uri,
                            "name": safe_name,
                        }),
                    )
                };
                let _ = self.call_action(action, params).await?;
                Ok(None)
            }
            OutboundAction::Voice {
                scope,
                channel_id,
                artifact_scope,
                file_path,
                reply_to_event_id,
                ..
            } => {
                if artifact_scope != scope.to_key() {
                    return Err(SeamError::Adapter(
                        "outbound voice scope isolation violation".to_string(),
                    ));
                }
                let (artifacts_root, tts_root) =
                    crate::adapters::media_roots_from_stickers(&self.cfg.stickers_root);
                let fp = PathBuf::from(&file_path);
                let sk = scope.to_key();
                let (bytes, mime) = tokio::task::spawn_blocking(move || {
                    crate::memory::store::read_confined_outbound_bytes(
                        &fp,
                        &[tts_root, artifacts_root],
                        &sk,
                        crate::memory::store::ArtifactKind::Voice,
                        crate::memory::store::MAX_OUTBOUND_VOICE_BYTES,
                    )
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("onebot voice read join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let napcat_transcodes = std::env::var("JUST_MARTIN_ONEBOT_ALLOW_NON_SILK_VOICE")
                    .ok()
                    .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes"));
                if !crate::memory::store::is_silk_v3(&bytes) && !napcat_transcodes {
                    return Err(SeamError::Adapter(format!(
                        "QQ OneBot v11 voice bubble requires SILK v3 audio (got `{mime}`); configure external SILK transcoder or set JUST_MARTIN_ONEBOT_ALLOW_NON_SILK_VOICE=1 if NapCat handles transcoding"
                    )));
                }
                let b64_uri = format!("base64://{}", encode_base64(&bytes));
                let mut segments = Vec::with_capacity(2);
                if let Some(rid) = reply_to_event_id.as_deref().map(str::trim)
                    && is_valid_onebot_reply_id(rid)
                {
                    segments.push(serde_json::json!({ "type": "reply", "data": { "id": rid } }));
                }
                segments.push(serde_json::json!({
                    "type": "record",
                    "data": { "file": b64_uri }
                }));
                let (action, params) = if scope.is_group() {
                    (
                        "send_group_msg",
                        serde_json::json!({ "group_id": parse_qq_id(&channel_id), "message": segments }),
                    )
                } else {
                    (
                        "send_private_msg",
                        serde_json::json!({ "user_id": parse_qq_id(&channel_id), "message": segments }),
                    )
                };
                let resp = self.call_action(action, params).await?;
                let msg_id = resp["data"]["message_id"]
                    .as_i64()
                    .map(|i| i.to_string())
                    .or_else(|| resp["data"]["message_id"].as_str().map(str::to_string));
                self.remember_own_sent_msg_id(msg_id.as_deref());
                Ok(msg_id)
            }
        }
    }

    async fn fetch_group_roster(
        &self,
        channel_id: &str,
    ) -> Result<Vec<GroupRosterMember>, SeamError> {
        let resp = self
            .call_action(
                "get_group_member_list",
                serde_json::json!({
                    "group_id": parse_qq_id(channel_id),
                    "no_cache": false,
                }),
            )
            .await?;
        let Some(arr) = resp["data"].as_array() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(uid) = json_id_to_string(&item["user_id"]) else {
                continue;
            };
            let nickname = item["nickname"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&uid)
                .to_string();
            let card = item["card"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            out.push(GroupRosterMember {
                actor_id: uid,
                nickname,
                card,
            });
        }
        Ok(out)
    }

    async fn fetch_group_announcements(
        &self,
        channel_id: &str,
    ) -> Result<Vec<GroupAnnouncement>, SeamError> {
        let resp = self
            .call_action(
                "_get_group_notice",
                serde_json::json!({
                    "group_id": parse_qq_id(channel_id),
                }),
            )
            .await?;
        let Some(arr) = resp["data"].as_array() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let text = item["message"]["text"]
                .as_str()
                .or_else(|| item["text"].as_str())
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            if text.is_empty() {
                continue;
            }
            let id = json_id_to_string(&item["notice_id"]).unwrap_or_else(|| "notice".to_string());
            let publish_ts = item["publish_time"].as_i64().map(|t| {
                if t > 0 && t < 1_000_000_000_000 {
                    t.saturating_mul(1_000)
                } else {
                    t
                }
            });
            out.push(GroupAnnouncement {
                id,
                text,
                publish_ts,
            });
        }
        Ok(out)
    }

    async fn fetch_attachment_bytes(
        &self,
        attachment: &AttachmentRef,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Option<(Option<String>, Vec<u8>)>, SeamError> {
        let fw = crate::harness::firewall::ScopeFirewall::default();
        // 1. Direct public `http(s)://` CDN URL (IP-pinned Anti-SSRF, redirect-blocked).
        if let Some(url) = attachment
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
        {
            let (mime_hdr, bytes) = crate::skills::web_read::fetch_public_bytes_sandboxed(
                &fw,
                url,
                max_bytes,
                Duration::from_secs(10),
                cancel,
            )
            .await
            .map_err(|e| SeamError::Adapter(e.to_string()))?;
            return Ok(Some((
                mime_hdr.or_else(|| attachment.mime_type.clone()),
                bytes,
            )));
        }

        // 2. URL-less OneBot v11 / NapCat `file_id` -> resolve via bounded `get_file` RPC,
        //    accepting ONLY bounded `data.base64` or public `http(s)://` `data.url` (NEVER host `data.file` paths!).
        let Some(fid) = attachment
            .local_path
            .as_deref()
            .map(str::trim)
            .filter(|f| is_safe_onebot_attachment_file_id(f))
        else {
            return Ok(None);
        };
        let json = self
            .call_action_bounded(
                "get_file",
                serde_json::json!({ "file_id": fid }),
                Duration::from_secs(8),
                &cancel,
            )
            .await?;
        let max_b64_len = (max_bytes / 3 + 2).saturating_mul(4).saturating_add(64);
        if let Some(b64) = json["data"]["base64"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if b64.len() > max_b64_len {
                return Err(SeamError::Adapter(format!(
                    "OneBot get_file base64 payload exceeds {max_bytes}-byte limit"
                )));
            }
            let bytes = decode_base64(b64).ok_or_else(|| {
                SeamError::Adapter("invalid base64 from OneBot get_file".to_string())
            })?;
            if bytes.is_empty() {
                return Ok(None);
            }
            if bytes.len() > max_bytes {
                return Err(SeamError::Adapter(format!(
                    "OneBot get_file payload exceeds {max_bytes}-byte limit"
                )));
            }
            return Ok(Some((attachment.mime_type.clone(), bytes)));
        }
        if let Some(url) = json["data"]["url"]
            .as_str()
            .map(str::trim)
            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
        {
            let (mime_hdr, bytes) = crate::skills::web_read::fetch_public_bytes_sandboxed(
                &fw,
                url,
                max_bytes,
                Duration::from_secs(10),
                cancel,
            )
            .await
            .map_err(|e| SeamError::Adapter(e.to_string()))?;
            return Ok(Some((
                mime_hdr.or_else(|| attachment.mime_type.clone()),
                bytes,
            )));
        }
        Ok(None)
    }

    fn parse_inbound(&self, raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
        let post_type = raw["post_type"].as_str().unwrap_or("");
        let raw_ts = raw["time"].as_i64().unwrap_or(0).saturating_mul(1_000);
        let ts = if raw_ts > 0 { raw_ts } else { now_ms() };

        let self_id = self.effective_self_id();
        match post_type {
            "message" => {
                let user_id = json_id_to_string(&raw["user_id"])
                    .ok_or_else(|| SeamError::Adapter("missing user_id".to_string()))?;
                // Drop self-echoed bot messages to prevent self-triggering loops
                if !self_id.is_empty() && user_id == self_id {
                    return Err(SeamError::Adapter("ignoring self message echo".to_string()));
                }
                let msg_type = raw["message_type"].as_str().unwrap_or("private");
                let (scope, channel_id) = if msg_type == "group" {
                    let gid = json_id_to_string(&raw["group_id"])
                        .ok_or_else(|| SeamError::Adapter("missing group_id".to_string()))?;
                    (
                        ActiveScope::group("qq", &gid)
                            .map_err(|e| SeamError::Adapter(e.to_string()))?,
                        gid,
                    )
                } else {
                    (
                        ActiveScope::private("qq", &user_id)
                            .map_err(|e| SeamError::Adapter(e.to_string()))?,
                        user_id.clone(),
                    )
                };

                let msg_id = json_id_to_string(&raw["message_id"])
                    .unwrap_or_else(|| format!("ob-{}", uuid::Uuid::new_v4().simple()));

                let sender = &raw["sender"];
                let actor_name = sender["card"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| sender["nickname"].as_str().filter(|s| !s.trim().is_empty()))
                    .map(str::to_string)
                    .unwrap_or_else(|| user_id.clone());

                let aliases = self.effective_aliases_for_scope(&scope);
                let parsed = parse_onebot_message_body(
                    &raw["message"],
                    raw["raw_message"].as_str(),
                    &self_id,
                    &aliases,
                );
                let mut mentions_bot = parsed.mentions_bot;
                if !mentions_bot
                    && parsed.forward_context.is_none()
                    && !parsed.text.is_empty()
                    && self.effective_limits_for_scope(&scope).mention_bare_aliases
                {
                    let lower = parsed.text.to_ascii_lowercase();
                    if aliases
                        .iter()
                        .any(|alias| super::contains_bare_alias(&lower, alias))
                    {
                        mentions_bot = true;
                    }
                }

                Ok(InboundEvent {
                    event_id: msg_id,
                    seq: None,
                    ts,
                    platform: "qq".to_string(),
                    scope,
                    channel_id,
                    actor_id: user_id,
                    actor_name,
                    trust_tier: if msg_type == "group" {
                        self.cfg.default_group_member_tier
                    } else {
                        TrustTier::Unknown
                    },
                    kind: InboundEventKind::Message,
                    text: if parsed.text.is_empty() {
                        None
                    } else {
                        Some(parsed.text)
                    },
                    reply_to_event_id: parsed.reply_to_event_id,
                    target_event_id: None,
                    mentions_bot,
                    attachments: parsed.attachments,
                    reply_context: None,
                    forward_context: parsed.forward_context,
                    media_group_id: None,
                })
            }
            "notice" => {
                let notice_type = raw["notice_type"].as_str().unwrap_or("");
                let user_id = json_id_to_string(&raw["user_id"])
                    .or_else(|| json_id_to_string(&raw["operator_id"]))
                    .unwrap_or_else(|| "unknown".to_string());
                match notice_type {
                    "group_msg_emoji_like" => {
                        if !self_id.is_empty() && user_id == self_id {
                            return Err(SeamError::Adapter(
                                "ignoring self group_msg_emoji_like".to_string(),
                            ));
                        }
                        if raw["is_add"].as_bool() == Some(false) {
                            return Err(SeamError::Adapter(
                                "ignoring group_msg_emoji_like removal".to_string(),
                            ));
                        }
                        let gid = json_id_to_string(&raw["group_id"])
                            .ok_or_else(|| SeamError::Adapter("missing group_id".to_string()))?;
                        let target_id = json_id_to_string(&raw["message_id"])
                            .ok_or_else(|| SeamError::Adapter("missing message_id".to_string()))?;
                        let emoji_id = raw["likes"].as_array().and_then(|arr| {
                            arr.iter()
                                .find(|l| l["count"].as_i64().unwrap_or(1) > 0)
                                .and_then(|l| json_id_to_string(&l["emoji_id"]))
                        });
                        if emoji_id.is_none() {
                            return Err(SeamError::Adapter(
                                "ignoring zero-count group_msg_emoji_like".to_string(),
                            ));
                        }
                        Ok(InboundEvent {
                            event_id: format!("qq-react-{target_id}-{user_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope: ActiveScope::group("qq", &gid)
                                .map_err(|e| SeamError::Adapter(e.to_string()))?,
                            channel_id: gid,
                            actor_id: user_id.clone(),
                            actor_name: user_id,
                            trust_tier: self.cfg.default_group_member_tier,
                            kind: InboundEventKind::Reaction,
                            text: emoji_id,
                            reply_to_event_id: None,
                            target_event_id: Some(target_id),
                            mentions_bot: false,
                            attachments: vec![],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    "group_recall" => {
                        let gid = json_id_to_string(&raw["group_id"])
                            .ok_or_else(|| SeamError::Adapter("missing group_id".to_string()))?;
                        let target_id = json_id_to_string(&raw["message_id"])
                            .ok_or_else(|| SeamError::Adapter("missing message_id".to_string()))?;
                        let author_id =
                            json_id_to_string(&raw["user_id"]).unwrap_or_else(|| user_id.clone());
                        let operator_id = json_id_to_string(&raw["operator_id"])
                            .unwrap_or_else(|| author_id.clone());
                        let recall_tier = if operator_id != author_id {
                            TrustTier::Trusted
                        } else {
                            self.cfg.default_group_member_tier
                        };
                        let scope = ActiveScope::group("qq", &gid)
                            .map_err(|e| SeamError::Adapter(e.to_string()))?;
                        self.evict_cached_reply_msg(&scope.to_key(), &target_id);
                        Ok(InboundEvent {
                            event_id: format!("recall-{target_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope,
                            channel_id: gid,
                            actor_id: operator_id.clone(),
                            actor_name: operator_id,
                            trust_tier: recall_tier,
                            kind: InboundEventKind::Recall,
                            text: None,
                            reply_to_event_id: None,
                            target_event_id: Some(target_id),
                            mentions_bot: false,
                            attachments: vec![],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    "friend_recall" => {
                        let target_id = json_id_to_string(&raw["message_id"])
                            .ok_or_else(|| SeamError::Adapter("missing message_id".to_string()))?;
                        let scope = ActiveScope::private("qq", &user_id)
                            .map_err(|e| SeamError::Adapter(e.to_string()))?;
                        self.evict_cached_reply_msg(&scope.to_key(), &target_id);
                        Ok(InboundEvent {
                            event_id: format!("recall-{target_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope,
                            channel_id: user_id.clone(),
                            actor_id: user_id.clone(),
                            actor_name: user_id,
                            trust_tier: TrustTier::Unknown,
                            kind: InboundEventKind::Recall,
                            text: None,
                            reply_to_event_id: None,
                            target_event_id: Some(target_id),
                            mentions_bot: false,
                            attachments: vec![],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    "group_upload" => {
                        let gid = json_id_to_string(&raw["group_id"])
                            .ok_or_else(|| SeamError::Adapter("missing group_id".to_string()))?;
                        let f = &raw["file"];
                        let mut att = AttachmentRef::new(AttachmentKind::File);
                        let file_id = json_id_to_string(&f["id"]);
                        att.local_path = file_id.clone();
                        att.file_unique_id = file_id;
                        att.url = f["url"]
                            .as_str()
                            .map(str::trim)
                            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                            .map(str::to_string);
                        att.file_name = f["name"].as_str().map(str::to_string);
                        att.file_size = json_u64(&f["size"]);
                        Ok(InboundEvent {
                            event_id: format!(
                                "upload-{gid}-{}-{ts}",
                                att.local_path.as_deref().unwrap_or("file")
                            ),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope: ActiveScope::group("qq", &gid)
                                .map_err(|e| SeamError::Adapter(e.to_string()))?,
                            channel_id: gid,
                            actor_id: user_id.clone(),
                            actor_name: user_id,
                            trust_tier: self.cfg.default_group_member_tier,
                            kind: InboundEventKind::Message,
                            text: None,
                            reply_to_event_id: None,
                            target_event_id: None,
                            mentions_bot: false,
                            attachments: vec![att],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    "offline_file" => {
                        let f = &raw["file"];
                        let mut att = AttachmentRef::new(AttachmentKind::File);
                        att.file_name = f["name"].as_str().map(str::to_string);
                        att.file_size = json_u64(&f["size"]);
                        att.url = f["url"].as_str().map(str::to_string);
                        Ok(InboundEvent {
                            event_id: format!("offline-file-{user_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope: ActiveScope::private("qq", &user_id)
                                .map_err(|e| SeamError::Adapter(e.to_string()))?,
                            channel_id: user_id.clone(),
                            actor_id: user_id.clone(),
                            actor_name: user_id,
                            trust_tier: TrustTier::Unknown,
                            kind: InboundEventKind::Message,
                            text: None,
                            reply_to_event_id: None,
                            target_event_id: None,
                            mentions_bot: false,
                            attachments: vec![att],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    "notify" if raw["sub_type"].as_str() == Some("poke") => {
                        let target_is_bot = !self_id.is_empty()
                            && json_id_to_string(&raw["target_id"]).as_deref()
                                == Some(self_id.as_str());
                        let (scope, channel_id, tier) =
                            if let Some(gid) = json_id_to_string(&raw["group_id"]) {
                                (
                                    ActiveScope::group("qq", &gid)
                                        .map_err(|e| SeamError::Adapter(e.to_string()))?,
                                    gid,
                                    self.cfg.default_group_member_tier,
                                )
                            } else {
                                (
                                    ActiveScope::private("qq", &user_id)
                                        .map_err(|e| SeamError::Adapter(e.to_string()))?,
                                    user_id.clone(),
                                    TrustTier::Unknown,
                                )
                            };
                        Ok(InboundEvent {
                            event_id: format!("poke-{user_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope,
                            channel_id,
                            actor_id: user_id.clone(),
                            actor_name: user_id,
                            trust_tier: tier,
                            kind: InboundEventKind::Poke,
                            text: None,
                            reply_to_event_id: None,
                            target_event_id: None,
                            mentions_bot: target_is_bot,
                            attachments: vec![],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    "group_increase" => {
                        let gid = json_id_to_string(&raw["group_id"])
                            .ok_or_else(|| SeamError::Adapter("missing group_id".to_string()))?;
                        Ok(InboundEvent {
                            event_id: format!("join-{gid}-{user_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope: ActiveScope::group("qq", &gid)
                                .map_err(|e| SeamError::Adapter(e.to_string()))?,
                            channel_id: gid,
                            actor_id: user_id.clone(),
                            actor_name: user_id,
                            trust_tier: TrustTier::Unknown,
                            kind: InboundEventKind::MemberJoin,
                            text: None,
                            reply_to_event_id: None,
                            target_event_id: None,
                            mentions_bot: false,
                            attachments: vec![],
                            reply_context: None,
                            forward_context: None,
                            media_group_id: None,
                        })
                    }
                    other => Err(SeamError::Adapter(format!(
                        "unsupported OneBot notice_type `{other}`"
                    ))),
                }
            }
            other => Err(SeamError::Adapter(format!(
                "unsupported OneBot post_type `{other}`"
            ))),
        }
    }
}

struct ParsedOneBotBody {
    text: String,
    mentions_bot: bool,
    reply_to_event_id: Option<String>,
    attachments: Vec<AttachmentRef>,
    forward_context: Option<ForwardContext>,
    nested_forward_ids: Vec<String>,
}

fn parse_onebot_message_body(
    message: &serde_json::Value,
    raw_message: Option<&str>,
    self_id: &str,
    aliases: &[String],
) -> ParsedOneBotBody {
    let mut text_parts = Vec::new();
    let mut mentions_bot = false;
    let mut reply_to_event_id = None;
    let mut attachments = Vec::new();
    let mut forward_context: Option<ForwardContext> = None;
    let mut nested_forward_ids = Vec::new();

    if let Some(arr) = message.as_array() {
        for seg in arr {
            let seg_type = seg["type"].as_str().unwrap_or("");
            let data = &seg["data"];
            apply_onebot_segment(
                seg_type,
                data,
                self_id,
                &mut text_parts,
                &mut mentions_bot,
                &mut reply_to_event_id,
                &mut attachments,
                &mut forward_context,
                &mut nested_forward_ids,
            );
        }
    } else if let Some(raw_str) = message.as_str().or(raw_message) {
        // Structured CQ-code fallback parsing ALL media/reply/forward/json/face codes
        // with strict unescaping (`&amp;` LAST!).
        parse_cq_code_string(
            raw_str,
            self_id,
            &mut text_parts,
            &mut mentions_bot,
            &mut reply_to_event_id,
            &mut attachments,
            &mut forward_context,
            &mut nested_forward_ids,
        );
    }

    let joined = text_parts
        .join("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let lower = joined.to_ascii_lowercase();
    for alias in aliases {
        if contains_at_alias(&lower, alias) {
            mentions_bot = true;
        }
    }

    ParsedOneBotBody {
        text: joined,
        mentions_bot,
        reply_to_event_id,
        attachments,
        forward_context,
        nested_forward_ids,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_onebot_segment(
    seg_type: &str,
    data: &serde_json::Value,
    self_id: &str,
    text_parts: &mut Vec<String>,
    mentions_bot: &mut bool,
    reply_to_event_id: &mut Option<String>,
    attachments: &mut Vec<AttachmentRef>,
    forward_context: &mut Option<ForwardContext>,
    nested_forward_ids: &mut Vec<String>,
) {
    match seg_type {
        "text" => {
            if let Some(t) = data["text"].as_str() {
                text_parts.push(t.to_string());
            }
        }
        "at" => {
            if let Some(qq) = json_id_to_string(&data["qq"]) {
                if !self_id.is_empty() && qq == self_id {
                    *mentions_bot = true;
                }
                text_parts.push(format!("@{qq} "));
            }
        }
        "reply" => {
            if reply_to_event_id.is_none() {
                *reply_to_event_id = json_id_to_string(&data["id"]);
            }
        }
        "face" => {
            if let Some(fid) = json_id_to_string(&data["id"]) {
                text_parts.push(format_qq_face_tag(&fid));
            }
        }
        "image" => {
            let url = data["url"].as_str().map(str::to_string);
            let file = data["file"].as_str().map(str::to_string);
            let summary = data["summary"].as_str().map(str::to_string);
            let sub_type = json_u64(&data["subType"]).or_else(|| json_u64(&data["sub_type"]));
            let has_emoji_id = data.get("emoji_id").is_some_and(|v| !v.is_null());
            let is_sticker = sub_type == Some(1)
                || has_emoji_id
                || summary.as_deref().is_some_and(|s| s.contains("表情"));
            let mut att = AttachmentRef::new(if is_sticker {
                AttachmentKind::Sticker
            } else {
                AttachmentKind::Image
            });
            att.local_path = file;
            att.url = url;
            att.file_unique_id = json_id_to_string(&data["file_unique"])
                .or_else(|| json_id_to_string(&data["md5"]))
                .or_else(|| json_id_to_string(&data["emoji_id"]));
            att.file_size = json_u64(&data["file_size"]);
            att.mime_type = Some("image/jpeg".to_string());
            att.caption = summary.clone();
            att.summary = summary;
            attachments.push(att);
        }
        "mface" => {
            let mut att = AttachmentRef::new(AttachmentKind::Sticker);
            att.url = data["url"].as_str().map(str::to_string);
            att.file_unique_id = json_id_to_string(&data["emoji_id"]);
            let summary = data["summary"].as_str().map(str::to_string);
            att.caption = summary.clone();
            att.summary = summary;
            attachments.push(att);
        }
        "record" => {
            let mut att = AttachmentRef::new(AttachmentKind::Voice);
            att.local_path = data["file"].as_str().map(str::to_string);
            att.url = data["url"].as_str().map(str::to_string);
            att.file_size = json_u64(&data["file_size"]);
            attachments.push(att);
        }
        "video" => {
            let mut att = AttachmentRef::new(AttachmentKind::Video);
            att.local_path = data["file"].as_str().map(str::to_string);
            att.url = data["url"].as_str().map(str::to_string);
            att.file_size = json_u64(&data["file_size"]);
            attachments.push(att);
        }
        "file" => {
            let mut att = AttachmentRef::new(AttachmentKind::File);
            let file_id = json_id_to_string(&data["file_id"])
                .or_else(|| data["file"].as_str().map(str::to_string));
            att.local_path = file_id.clone();
            att.file_unique_id = data["file_unique"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or(file_id);
            att.url = data["url"]
                .as_str()
                .map(str::trim)
                .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                .map(str::to_string);
            att.file_name = data["name"]
                .as_str()
                .or_else(|| data["file"].as_str())
                .map(str::to_string);
            att.file_size = json_u64(&data["file_size"]);
            attachments.push(att);
        }
        "forward" => {
            let fid = json_id_to_string(&data["id"]);
            if let Some(ref id) = fid {
                nested_forward_ids.push(id.clone());
            }
            // Some NapCat builds inline `data.content` directly as an array of nodes!
            let mut inline_items = Vec::new();
            if let Some(inline_arr) = data["content"].as_array() {
                for node in inline_arr.iter().take(HARD_CAP_FORWARD_MAX_ITEMS) {
                    let (item, child_ids) = parse_forward_node(node, self_id, &[]);
                    if let Some(it) = item {
                        inline_items.push(it);
                    }
                    nested_forward_ids.extend(child_ids);
                }
            }
            if forward_context.is_none() {
                let label = if inline_items.is_empty() {
                    "合并转发".to_string()
                } else {
                    format!("合并转发({}条)", inline_items.len())
                };
                *forward_context = Some(ForwardContext {
                    origin_label: label,
                    origin_kind: "merged_forward".to_string(),
                    is_automatic_forward: false,
                    truncated: false,
                    forward_id: fid,
                    items: inline_items,
                });
            }
        }
        "json" => {
            if let Some(raw_json) = data["data"].as_str() {
                let (card_att, forward_resid) = parse_qq_json_card(raw_json);
                if let Some(att) = card_att {
                    attachments.push(att);
                }
                if let Some(fid) = forward_resid {
                    nested_forward_ids.push(fid.clone());
                    if forward_context.is_none() {
                        *forward_context = Some(ForwardContext {
                            origin_label: "合并转发".to_string(),
                            origin_kind: "merged_forward".to_string(),
                            is_automatic_forward: false,
                            truncated: false,
                            forward_id: Some(fid),
                            items: Vec::new(),
                        });
                    }
                }
            }
        }
        "xml" => {
            if let Some(raw_xml) = data["data"].as_str()
                && let Some(card_att) = parse_qq_xml_card(raw_xml)
            {
                attachments.push(card_att);
            }
        }
        _ => {}
    }
}

/// Parses one forward item handling BOTH NapCat's flat message objects in `data.messages[]`
/// AND strict OneBot v11 wrapped `{"type": "node", "data": {...}}` items.
fn parse_forward_node(
    node: &serde_json::Value,
    self_id: &str,
    aliases: &[String],
) -> (Option<ForwardedItem>, Vec<String>) {
    let inner = if node["type"].as_str() == Some("node") && node["data"].is_object() {
        &node["data"]
    } else {
        node
    };
    let sender = &inner["sender"];
    let author_id = json_id_to_string(&sender["user_id"])
        .or_else(|| json_id_to_string(&inner["user_id"]))
        .or_else(|| json_id_to_string(&inner["uin"]));
    let author_name = sender["card"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| sender["nickname"].as_str().filter(|s| !s.trim().is_empty()))
        .or_else(|| inner["nickname"].as_str().filter(|s| !s.trim().is_empty()))
        .or_else(|| inner["name"].as_str().filter(|s| !s.trim().is_empty()))
        .map(str::to_string)
        .or_else(|| author_id.clone())
        .unwrap_or_else(|| "未知成员".to_string());
    let ts = inner["time"].as_i64().map(|t| t.saturating_mul(1_000));

    // Probe payload order: `inner.message` -> `inner.content` -> `node.message` -> `node.content`
    let payload = [
        inner.get("message"),
        inner.get("content"),
        node.get("message"),
        node.get("content"),
    ]
    .into_iter()
    .flatten()
    .find(|v| !v.is_null());

    let Some(payload) = payload else {
        return (None, Vec::new());
    };
    let parsed =
        parse_onebot_message_body(payload, inner["raw_message"].as_str(), self_id, aliases);
    let has_content = !parsed.text.is_empty() || !parsed.attachments.is_empty();
    let item = has_content.then(|| ForwardedItem {
        author_name,
        author_id,
        ts,
        text: (!parsed.text.is_empty()).then_some(parsed.text),
        attachments: parsed.attachments,
    });
    (item, parsed.nested_forward_ids)
}

#[allow(clippy::too_many_arguments)]
fn parse_cq_code_string(
    raw_str: &str,
    self_id: &str,
    text_parts: &mut Vec<String>,
    mentions_bot: &mut bool,
    reply_to_event_id: &mut Option<String>,
    attachments: &mut Vec<AttachmentRef>,
    forward_context: &mut Option<ForwardContext>,
    nested_forward_ids: &mut Vec<String>,
) {
    let mut rest = raw_str;
    while let Some(start) = rest.find("[CQ:") {
        if start > 0 {
            text_parts.push(unescape_cq_value(&rest[..start]));
        }
        let after = &rest[start + 4..];
        let Some(end) = after.find(']') else {
            text_parts.push(unescape_cq_value(&rest[start..]));
            return;
        };
        let body = &after[..end];
        let mut parts = body.split(',');
        let cq_type = parts.next().unwrap_or("").trim();
        let mut map = serde_json::Map::new();
        for kv in parts {
            if let Some((k, v)) = kv.split_once('=') {
                map.insert(
                    k.trim().to_string(),
                    serde_json::Value::String(unescape_cq_value(v)),
                );
            }
        }
        let data = serde_json::Value::Object(map);
        apply_onebot_segment(
            cq_type,
            &data,
            self_id,
            text_parts,
            mentions_bot,
            reply_to_event_id,
            attachments,
            forward_context,
            nested_forward_ids,
        );
        rest = &after[end + 1..];
    }
    if !rest.is_empty() {
        text_parts.push(unescape_cq_value(rest));
    }
}

/// Unescapes CQ-code entities in strict order with `&amp;` LAST so `&amp;#91;` is never corrupted!
fn unescape_cq_value(s: &str) -> String {
    s.replace("&#91;", "[")
        .replace("&#93;", "]")
        .replace("&#44;", ",")
        .replace("&amp;", "&")
}

fn parse_qq_json_card(raw_json: &str) -> (Option<AttachmentRef>, Option<String>) {
    let unescaped = unescape_cq_value(raw_json);
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&unescaped) else {
        return (None, None);
    };
    let app = parsed["app"].as_str().unwrap_or("");
    let prompt = parsed["prompt"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let root_desc = parsed["desc"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // Multi-message forward preview wrapper (`com.tencent.multimsg`):
    // extract both fallback preview summary AND `meta.detail.resid` (or `m_resid`) so
    // `get_forward_msg` can expand the full body and image attachments.
    if app == "com.tencent.multimsg" {
        let resid = parsed["meta"]["detail"]["resid"]
            .as_str()
            .or_else(|| parsed["meta"]["detail"]["m_resid"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let mut lines = Vec::new();
        if let Some(news) = parsed["meta"]["detail"]["news"].as_array() {
            for item in news.iter().take(4) {
                if let Some(t) = item["text"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    lines.push(compact_snippet(t, 80));
                }
            }
        }
        let summary = if !lines.is_empty() {
            format!("聊天记录预览: {}", lines.join(" / "))
        } else {
            prompt.unwrap_or("[聊天记录]").to_string()
        };
        let mut att = AttachmentRef::new(AttachmentKind::Link);
        att.summary = Some(summary);
        return (Some(att), resid);
    }

    let meta = &parsed["meta"];
    let card = meta
        .get("detail_1")
        .or_else(|| meta.get("news"))
        .or_else(|| meta.get("music"))
        .or_else(|| {
            meta.as_object()
                .and_then(|obj| obj.values().find(|v| v.is_object()))
        });

    let title = card
        .and_then(|c| c["title"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let desc = card
        .and_then(|c| c["desc"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(root_desc);
    let url = card
        .and_then(|c| {
            c["qqdocurl"]
                .as_str()
                .or_else(|| c["jumpUrl"].as_str())
                .or_else(|| c["url"].as_str())
        })
        .map(str::trim)
        .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
        .map(str::to_string);

    let summary = match (title, desc) {
        (Some(t), Some(d)) if t != d => format!("{t} - {}", compact_snippet(d, 100)),
        (Some(t), _) => compact_snippet(t, 120),
        (None, Some(d)) => compact_snippet(d, 120),
        (None, None) => match prompt {
            Some(p) => compact_snippet(p, 120),
            None => return (None, None),
        },
    };

    let mut att = AttachmentRef::new(AttachmentKind::Link);
    att.summary = Some(summary);
    att.url = url;
    (Some(att), None)
}

fn parse_qq_xml_card(raw_xml: &str) -> Option<AttachmentRef> {
    let unescaped = unescape_cq_value(raw_xml);
    let extract_attr = |attr: &str| -> Option<String> {
        let pat = format!("{attr}=\"");
        let start = unescaped.find(&pat)? + pat.len();
        let end = unescaped[start..].find('"')?;
        let v = unescaped[start..start + end].trim();
        (!v.is_empty()).then(|| v.to_string())
    };
    let extract_tag = |tag: &str| -> Option<String> {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        let start = unescaped.find(&open)? + open.len();
        let end = unescaped[start..].find(&close)?;
        let v = unescaped[start..start + end].trim();
        (!v.is_empty()).then(|| v.to_string())
    };
    let title = extract_tag("title").or_else(|| extract_attr("brief"));
    let summary = extract_tag("summary");
    let url = extract_attr("url").filter(|u| u.starts_with("http://") || u.starts_with("https://"));
    let label = match (title.as_deref(), summary.as_deref()) {
        (Some(t), Some(s)) if t != s => format!("{t} - {}", compact_snippet(s, 100)),
        (Some(t), _) => compact_snippet(t, 120),
        (None, Some(s)) => compact_snippet(s, 120),
        (None, None) => return None,
    };
    let mut att = AttachmentRef::new(AttachmentKind::Link);
    att.summary = Some(label);
    att.url = url;
    Some(att)
}

fn needs_onebot_hydration(ev: &InboundEvent) -> bool {
    ev.reply_to_event_id.is_some()
        || ev.forward_context.as_ref().is_some_and(|fc| {
            fc.origin_kind == "merged_forward" && fc.items.is_empty() && fc.forward_id.is_some()
        })
        || ev.attachments.iter().any(|a| {
            (matches!(a.kind, AttachmentKind::Image | AttachmentKind::Sticker)
                && a.url.is_none()
                && a.local_path.is_some())
                || (a.kind == AttachmentKind::Voice
                    && a.summary.is_none()
                    && a.local_path.is_some())
        })
}

/// Validates inbound OneBot `data["file"]` identifiers before passing them to NapCat `get_image`
/// / `get_record`, blocking host file paths (`file:///`, `/etc/...`, `C:\...`, `..`) and SSRF URLs.
fn is_safe_onebot_file_id(file: &str) -> bool {
    let trimmed = file.trim();
    !trimmed.is_empty()
        && trimmed.len() <= 256
        && !trimmed.contains("://")
        && !trimmed.contains("..")
        && !trimmed.contains(':')
        && !trimmed.starts_with('/')
        && !trimmed.starts_with('\\')
        && !trimmed.chars().any(char::is_control)
}

/// Validates an opaque OneBot v11 / NTQQ `file_id` passed to `get_file`: allows optional single
/// leading `/` (NTQQ group file UUID format like `/550e8400-e29b-41d4-a716-446655440000`) while
/// blocking path traversal, nested host paths (`/etc/passwd`), URL schemes, backslashes, colons,
/// and control characters.
pub(crate) fn is_safe_onebot_attachment_file_id(file: &str) -> bool {
    let trimmed = file.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed.contains("://")
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.chars().any(char::is_control)
    {
        return false;
    }
    let body = trimmed.strip_prefix('/').unwrap_or(trimmed);
    !body.is_empty() && !body.contains('/')
}

/// Word-boundary `@alias` matcher that avoids false positives on emails (`a@martin.io`) or
/// longer handles (`@martinez`) while still matching CJK-adjacent mentions (`嘿@马丁帮我`).
fn contains_at_alias(text_lower: &str, alias_raw: &str) -> bool {
    let alias = alias_raw
        .trim()
        .trim_start_matches('@')
        .to_ascii_lowercase();
    if alias.is_empty() {
        return false;
    }
    let needle = format!("@{alias}");
    let mut start = 0;
    while let Some(rel) = text_lower[start..].find(&needle) {
        let idx = start + rel;
        let before_ok = text_lower[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')));
        let after_idx = idx + needle.len();
        let after_ok = text_lower[after_idx..]
            .chars()
            .next()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn format_qq_face_tag(id: &str) -> String {
    let label = match id {
        "0" => "惊讶",
        "1" => "撇嘴",
        "5" => "流泪",
        "9" => "大哭",
        "12" => "调皮",
        "13" => "呲牙",
        "14" => "微笑",
        "20" => "偷笑",
        "21" => "可爱",
        "32" => "疑问",
        "66" => "爱心",
        "76" => "赞",
        "176" => "小纠结",
        "178" => "斜眼笑",
        "179" => "doge",
        "182" => "笑哭",
        "277" => "汪汪",
        "285" => "摸鱼",
        "289" => "瞪眼",
        "319" => "比心",
        _ => return format!("[QQ表情:#{id}]"),
    };
    format!("[QQ表情:{label}]")
}

fn json_u64(v: &serde_json::Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

/// Extracts the QQ account's underlying `sender.nickname` whenever a group card (`sender.card`)
/// overrides `actor_name`, so both the group card and account nickname bind to the same `actor_id`.
pub fn extract_onebot_secondary_alias(raw: &serde_json::Value) -> Option<String> {
    if raw["post_type"].as_str() != Some("message") {
        return None;
    }
    let sender = &raw["sender"];
    let card = sender["card"].as_str().map(str::trim).unwrap_or("");
    let nickname = sender["nickname"].as_str().map(str::trim).unwrap_or("");
    if !card.is_empty() && !nickname.is_empty() && !card.eq_ignore_ascii_case(nickname) {
        Some(nickname.to_string())
    } else {
        None
    }
}

fn json_id_to_string(v: &serde_json::Value) -> Option<String> {
    v.as_i64()
        .map(|i| i.to_string())
        .or_else(|| v.as_u64().map(|u| u.to_string()))
        .or_else(|| v.as_str().map(str::to_string))
}

fn parse_qq_id(s: &str) -> serde_json::Value {
    if let Ok(n) = s.parse::<i64>() {
        serde_json::json!(n)
    } else {
        serde_json::json!(s)
    }
}

/// Only real numeric OneBot `message_id`s may be emitted in a wire `reply` segment;
/// synthetic non-message IDs such as `poke-<uid>-<ts>` are rejected cleanly.
fn is_valid_onebot_reply_id(rid: &str) -> bool {
    let trimmed = rid.trim();
    let digits = trimmed.strip_prefix('-').unwrap_or(trimmed);
    !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
}

fn validate_onebot_action_response(
    action: &str,
    json: &serde_json::Value,
) -> Result<(), SeamError> {
    let Some(status) = json["status"].as_str() else {
        return Err(SeamError::Adapter(format!(
            "OneBot v11 `{action}` returned malformed JSON missing `status`"
        )));
    };
    let retcode = json["retcode"].as_i64().unwrap_or(-1);
    if !matches!(status, "ok" | "async") || retcode != 0 {
        let msg = json["message"]
            .as_str()
            .or_else(|| json["wording"].as_str())
            .unwrap_or("unknown OneBot error");
        return Err(SeamError::Adapter(format!(
            "OneBot v11 `{action}` failed (status={status}, retcode={retcode}): {msg}"
        )));
    }
    Ok(())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// QQ face ID for `emoji`, or `None` when QQ has no matching face.
fn qq_face_for_emoji(emoji: &str) -> Option<&'static str> {
    match emoji {
        "👍" => Some("76"),
        "❤️" | "❤" => Some("66"),
        "😂" | "🤣" => Some("182"),
        "👀" => Some("289"),
        _ => None,
    }
}

fn map_emoji_to_qq_face(emoji: &str) -> &'static str {
    qq_face_for_emoji(emoji).unwrap_or("76")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onebot_v11_parses_array_segments_cq_fallback_recall_and_ignores_self() {
        let adapter = OneBotV11Adapter::new(OneBotV11Config::new(
            "http://127.0.0.1:3000".into(),
            "99999".into(),
        ));

        // 1. Group message with reply + @bot + image segments
        let msg = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_000_000,
            "message_id": 123456,
            "group_id": 88888,
            "user_id": 10001,
            "sender": { "card": "群友老王", "nickname": "老王" },
            "message": [
                { "type": "reply", "data": { "id": "123400" } },
                { "type": "at", "data": { "qq": "99999" } },
                { "type": "text", "data": { "text": "帮我看看这张图" } },
                { "type": "image", "data": { "url": "https://example.com/err.png", "file": "abc.png" } }
            ]
        });
        let ev = adapter.parse_inbound(msg).unwrap();
        assert_eq!(ev.scope.to_key(), "group/qq/88888");
        assert_eq!(ev.actor_id, "10001");
        assert_eq!(ev.actor_name, "群友老王");
        assert!(ev.mentions_bot);
        assert_eq!(ev.reply_to_event_id.as_deref(), Some("123400"));
        assert_eq!(ev.attachments.len(), 1);
        assert!(ev.text.as_deref().unwrap().contains("帮我看看这张图"));

        // 2. Group recall notice
        let recall = serde_json::json!({
            "post_type": "notice",
            "notice_type": "group_recall",
            "time": 1_700_000_010,
            "group_id": 88888,
            "user_id": 10001,
            "operator_id": 10001,
            "message_id": 123456
        });
        let rec_ev = adapter.parse_inbound(recall).unwrap();
        assert_eq!(rec_ev.kind, InboundEventKind::Recall);
        assert_eq!(rec_ev.target_event_id.as_deref(), Some("123456"));

        // 3. Self message echo must be dropped
        let self_msg = serde_json::json!({
            "post_type": "message",
            "message_type": "private",
            "time": 1_700_000_020,
            "message_id": 777,
            "user_id": 99999,
            "raw_message": "echo"
        });
        assert!(adapter.parse_inbound(self_msg).is_err());

        // 4. CQ-code string fallback
        let cq = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_000_030,
            "message_id": 778,
            "group_id": 88888,
            "user_id": 10002,
            "message": "[CQ:reply,id=555][CQ:at,qq=99999] 测试CQ码"
        });
        let cq_ev = adapter.parse_inbound(cq).unwrap();
        assert!(cq_ev.mentions_bot);
        assert_eq!(cq_ev.reply_to_event_id.as_deref(), Some("555"));
        assert_eq!(cq_ev.text.as_deref(), Some("@99999 测试CQ码"));

        // 5. OneBot HTTP 200 with retcode != 0, status != ok/async, or missing status MUST return Err!
        assert!(
            validate_onebot_action_response(
                "send_group_msg",
                &serde_json::json!({"status": "failed", "retcode": 1200, "message": "group muted"})
            )
            .is_err()
        );
        assert!(
            validate_onebot_action_response(
                "send_group_msg",
                &serde_json::json!({"error": "upstream gateway timeout"})
            )
            .is_err()
        );
        assert!(
            validate_onebot_action_response(
                "send_group_msg",
                &serde_json::json!({"status": "ok", "retcode": 0, "data": {"message_id": 42}})
            )
            .is_ok()
        );
    }

    #[test]
    fn onebot_v11_parses_voice_video_file_mface_face_cards_cq_entities_and_notices() {
        let adapter = OneBotV11Adapter::new(OneBotV11Config::new(
            "http://127.0.0.1:3000".into(),
            "99999".into(),
        ));

        let rich_msg = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_000_100,
            "message_id": 2001,
            "group_id": 88888,
            "user_id": 10001,
            "sender": { "nickname": "老王" },
            "message": [
                { "type": "face", "data": { "id": "179" } },
                { "type": "record", "data": { "file": "voice1.silk", "file_size": "2048" } },
                { "type": "video", "data": { "file": "clip.mp4", "file_size": 1048576 } },
                { "type": "file", "data": { "file_id": "f-99", "name": "report.pdf", "file_size": "51200" } },
                { "type": "mface", "data": { "emoji_id": "e-1", "summary": "[喝茶]", "url": "https://gxh.vip.qq.com/a.gif" } },
                {
                    "type": "json",
                    "data": {
                        "data": "{\"app\":\"com.tencent.miniapp_01\",\"meta\":{\"detail_1\":{\"title\":\"哔哩哔哩\",\"desc\":\"Rust 异步实战\",\"qqdocurl\":\"https://b23.tv/abc123\"}}}"
                    }
                }
            ]
        });
        let ev = adapter.parse_inbound(rich_msg).unwrap();
        assert_eq!(ev.text.as_deref(), Some("[QQ表情:doge]"));
        assert_eq!(ev.attachments.len(), 5);
        assert_eq!(ev.attachments[0].kind, AttachmentKind::Voice);
        assert_eq!(ev.attachments[0].file_size, Some(2048));
        assert_eq!(ev.attachments[1].kind, AttachmentKind::Video);
        assert_eq!(ev.attachments[2].kind, AttachmentKind::File);
        assert_eq!(ev.attachments[2].file_name.as_deref(), Some("report.pdf"));
        assert_eq!(ev.attachments[3].kind, AttachmentKind::Sticker);
        assert_eq!(ev.attachments[3].summary.as_deref(), Some("[喝茶]"));
        assert_eq!(ev.attachments[4].kind, AttachmentKind::Link);
        assert_eq!(
            ev.attachments[4].url.as_deref(),
            Some("https://b23.tv/abc123")
        );
        assert!(
            ev.attachments[4]
                .summary
                .as_deref()
                .unwrap()
                .contains("Rust 异步实战")
        );

        // CQ-code fallback parses media/forward AND unescapes `&amp;` LAST (`&amp;#91;` -> `&#91;`, NOT `[`)!
        let cq = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_000_110,
            "message_id": 2002,
            "group_id": 88888,
            "user_id": 10002,
            "message": "[CQ:image,file=a.png,url=https://example.com/a.png][CQ:forward,id=fwd-42] 字面量 &amp;#91;ok&#93;"
        });
        let cq_ev = adapter.parse_inbound(cq).unwrap();
        assert_eq!(cq_ev.attachments.len(), 1);
        assert_eq!(cq_ev.attachments[0].kind, AttachmentKind::Image);
        assert_eq!(
            cq_ev
                .forward_context
                .as_ref()
                .and_then(|f| f.forward_id.as_deref()),
            Some("fwd-42")
        );
        assert_eq!(cq_ev.text.as_deref(), Some("字面量 &#91;ok]"));

        // `group_upload` notice produces a visible File message
        let upload = serde_json::json!({
            "post_type": "notice",
            "notice_type": "group_upload",
            "time": 1_700_000_120,
            "group_id": 88888,
            "user_id": 10003,
            "file": { "id": "fid-1", "name": "spec.docx", "size": 4096 }
        });
        let up_ev = adapter.parse_inbound(upload).unwrap();
        assert_eq!(up_ev.kind, InboundEventKind::Message);
        assert_eq!(up_ev.attachments.len(), 1);
        assert_eq!(up_ev.attachments[0].kind, AttachmentKind::File);
        assert_eq!(up_ev.attachments[0].file_name.as_deref(), Some("spec.docx"));
    }

    #[tokio::test]
    async fn onebot_v11_hydrates_nested_forward_with_cycle_guard_and_missing_reply_via_get_msg() {
        use crate::cognition::{MockFastLlm, SocialEngine};
        use crate::decision::{DecisionRouter, System0RulesProvider};
        use crate::harness::firewall::ScopeFirewall;
        use crate::memory::store::ScopedMemoryStore;
        use crate::runtime::{AgentRuntime, RuntimeConfig};
        use tempfile::tempdir;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let png_b64 = encode_base64(b"\x89PNG\r\n\x1a\nfakebody");
        let srv = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let body = if first_line.contains("/get_msg") {
                    serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": {
                            "message_id": 900,
                            "sender": { "user_id": 99999, "nickname": "Martin" },
                            "message": [{ "type": "text", "data": { "text": "旧的回复消息" } }]
                        }
                    })
                    .to_string()
                } else if first_line.contains("/get_forward_msg") && req.contains("fwd-root") {
                    // Mix NapCat flat object + wrapped node + cyclic reference back to `fwd-root`!
                    serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": {
                            "messages": [
                                {
                                    "user_id": 10001,
                                    "sender": { "user_id": 10001, "nickname": "张三" },
                                    "message": [{ "type": "text", "data": { "text": "明天三点开会" } }]
                                },
                                {
                                    "type": "node",
                                    "data": {
                                        "nickname": "李四",
                                        "content": [
                                            { "type": "text", "data": { "text": "收到" } },
                                            { "type": "forward", "data": { "id": "fwd-root" } }
                                        ]
                                    }
                                }
                            ]
                        }
                    })
                    .to_string()
                } else if first_line.contains("/get_image") {
                    serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": { "base64": png_b64 }
                    })
                    .to_string()
                } else {
                    r#"{"status":"failed","retcode":100}"#.to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(System0RulesProvider::new())],
            Duration::from_millis(200),
        ));
        let engine = Arc::new(SocialEngine::new(
            fw,
            store,
            router,
            Arc::new(MockFastLlm),
            "persona".into(),
        ));
        let adapter = Arc::new(OneBotV11Adapter::new(OneBotV11Config::new(
            format!("http://{addr}"),
            "99999".into(),
        )));
        let (_rt, handle) = AgentRuntime::new(engine, adapter.clone(), RuntimeConfig::default());

        let raw = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_000_200,
            "message_id": 3001,
            "group_id": 88888,
            "user_id": 10001,
            "sender": { "nickname": "老王" },
            "message": [
                { "type": "reply", "data": { "id": "900" } },
                { "type": "forward", "data": { "id": "fwd-root" } },
                { "type": "image", "data": { "file": "local_only.png" } },
                { "type": "text", "data": { "text": "帮我看看" } }
            ]
        });
        let mut ev = adapter.parse_inbound(raw).unwrap();
        adapter
            .hydrate_inbound_event(&mut ev, &handle, &CancellationToken::new())
            .await;

        assert!(
            ev.mentions_bot,
            "replying to bot's own pre-startup message via get_msg should mark mentions_bot"
        );
        let rc = ev.reply_context.as_ref().expect("reply hydrated");
        assert_eq!(rc.snippet.as_deref(), Some("旧的回复消息"));
        let fc = ev.forward_context.as_ref().expect("forward expanded");
        assert_eq!(fc.items.len(), 2);
        assert_eq!(fc.items[0].author_name, "张三");
        assert_eq!(fc.items[1].author_name, "李四");
        assert!(
            fc.truncated,
            "cyclic forward reference must hit cycle guard"
        );
        assert!(
            ev.attachments[0]
                .url
                .as_deref()
                .is_some_and(|u| u.starts_with("data:image/png;base64,")),
            "URL-less QQ image should hydrate via get_image base64 + magic-byte verification"
        );
        srv.abort();

        // Security validation: unsafe NapCat file identifiers & false-positive @alias substrings are blocked
        assert!(is_safe_onebot_file_id("local_only.png"));
        assert!(is_safe_onebot_file_id("{E4B8-1234}.amr"));
        assert!(!is_safe_onebot_file_id("file:///etc/passwd"));
        assert!(!is_safe_onebot_file_id("http://127.0.0.1:8080/internal"));
        assert!(!is_safe_onebot_file_id("../../secret.db"));
        assert!(!is_safe_onebot_file_id("C:\\Windows\\win.ini"));
        assert!(contains_at_alias("嘿@martin 帮我看看", "martin"));
        assert!(contains_at_alias("嘿@马丁帮我", "马丁"));
        assert!(!contains_at_alias("contact a@martin.io please", "martin"));
        assert!(!contains_at_alias("@martinez hello", "martin"));

        // NapCat / Lagrange `group_msg_emoji_like` notice parses into `InboundEventKind::Reaction`
        let like_raw = serde_json::json!({
            "post_type": "notice",
            "notice_type": "group_msg_emoji_like",
            "time": 1_700_000_300,
            "group_id": 88888,
            "user_id": 10001,
            "message_id": 3001,
            "likes": [{ "emoji_id": "128514", "count": 1 }]
        });
        let like_ev = adapter.parse_inbound(like_raw).unwrap();
        assert_eq!(like_ev.kind, InboundEventKind::Reaction);
        assert_eq!(like_ev.target_event_id.as_deref(), Some("3001"));
        assert_eq!(like_ev.text.as_deref(), Some("128514"));

        // Self-reactions and `is_add: false` unlikes MUST be rejected!
        let unlike_raw = serde_json::json!({
            "post_type": "notice",
            "notice_type": "group_msg_emoji_like",
            "time": 1_700_000_301,
            "group_id": 88888,
            "user_id": 10001,
            "message_id": 3001,
            "is_add": false,
            "likes": [{ "emoji_id": "128514", "count": 1 }]
        });
        assert!(adapter.parse_inbound(unlike_raw).is_err());
        let self_like_raw = serde_json::json!({
            "post_type": "notice",
            "notice_type": "group_msg_emoji_like",
            "time": 1_700_000_302,
            "group_id": 88888,
            "user_id": 99999,
            "message_id": 3001,
            "likes": [{ "emoji_id": "128514", "count": 1 }]
        });
        assert!(adapter.parse_inbound(self_like_raw).is_err());

        // Secondary alias extraction captures QQ `sender.nickname` whenever `sender.card` overrides it
        let with_card = serde_json::json!({
            "post_type": "message",
            "sender": { "card": "群里叫阿强", "nickname": "原昵称老王" }
        });
        assert_eq!(
            extract_onebot_secondary_alias(&with_card).as_deref(),
            Some("原昵称老王")
        );
        let same_card = serde_json::json!({
            "post_type": "message",
            "sender": { "card": "老王", "nickname": "老王" }
        });
        assert!(extract_onebot_secondary_alias(&same_card).is_none());
    }

    #[tokio::test]
    async fn onebot_v11_ws_echo_rpc_sends_actions_without_http_server() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
            while let Some(Ok(WsMessage::Text(txt))) = ws.next().await {
                let req: serde_json::Value = serde_json::from_str(&txt).unwrap();
                let echo = req["echo"].as_str().unwrap().to_string();
                let (data, done) = match req["action"].as_str() {
                    Some("get_login_info") => (
                        serde_json::json!({
                            "user_id": 2107923973_i64,
                            "nickname": "小鲸鱼本体",
                        }),
                        false,
                    ),
                    Some("get_group_member_info") => (
                        serde_json::json!({
                            "group_id": 591789178_i64,
                            "user_id": 2107923973_i64,
                            "nickname": "小鲸鱼本体",
                            "card": "群宠大肥鱼",
                        }),
                        false,
                    ),
                    Some("send_group_msg") => (serde_json::json!({ "message_id": 424242 }), true),
                    other => panic!("unexpected action: {other:?}"),
                };
                let resp = serde_json::json!({
                    "status": "ok",
                    "retcode": 0,
                    "data": data,
                    "echo": echo,
                });
                ws.send(WsMessage::Text(resp.to_string().into()))
                    .await
                    .unwrap();
                if done {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        });

        let mut cfg = OneBotV11Config::new(String::new(), "2107923973".into());
        cfg.ws_url = Some(format!("ws://{addr}"));
        let adapter = Arc::new(OneBotV11Adapter::new(cfg));

        let fw = crate::harness::firewall::ScopeFirewall::default();
        let dir = tempfile::tempdir().unwrap();
        let mem = Arc::new(
            crate::memory::store::ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())
                .unwrap(),
        );
        let router = Arc::new(crate::decision::DecisionRouter::new(
            vec![Arc::new(crate::decision::System0RulesProvider::new())],
            Duration::from_millis(500),
        ));
        let engine = Arc::new(crate::cognition::SocialEngine::new(
            fw,
            mem,
            router,
            Arc::new(crate::cognition::MockFastLlm),
            "test".into(),
        ));
        let (_rt, handle) = crate::runtime::AgentRuntime::new(
            engine,
            Arc::clone(&adapter) as Arc<dyn AdapterSeam>,
            crate::runtime::RuntimeConfig::default(),
        );

        let shutdown = CancellationToken::new();
        let loop_adapter = Arc::clone(&adapter);
        let loop_shutdown = shutdown.clone();
        let ws_task = tokio::spawn(async move {
            let _ = loop_adapter.run_ws_loop(handle, loop_shutdown).await;
        });

        // Wait briefly for WS connection + startup `get_login_info`
        let group_scope = ActiveScope::group("qq", "591789178").unwrap();
        for _ in 0..50 {
            if adapter
                .bot_identity()
                .snapshot_for_scope(&group_scope)
                .and_then(|s| s.nickname)
                .is_some()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        adapter
            .refresh_group_card(&group_scope, "591789178", &shutdown)
            .await;

        let snap = adapter
            .bot_identity()
            .snapshot_for_scope(&group_scope)
            .expect("bot identity must be resolved");
        assert_eq!(snap.self_id.as_deref(), Some("2107923973"));
        assert_eq!(snap.nickname.as_deref(), Some("小鲸鱼本体"));
        assert_eq!(snap.group_card.as_deref(), Some("群宠大肥鱼"));

        // Dynamic `@<group_card>` mention must set `mentions_bot = true` even when not in static aliases!
        let dyn_ev = adapter
            .parse_inbound(serde_json::json!({
                "post_type": "message",
                "message_type": "group",
                "group_id": 591789178_i64,
                "user_id": 12345_i64,
                "message_id": 999,
                "sender": { "nickname": "初秋" },
                "message": [{ "type": "text", "data": { "text": "@群宠大肥鱼 在吗" } }]
            }))
            .unwrap();
        assert!(
            dyn_ev.mentions_bot,
            "mentioning the bot's live QQ group card must set mentions_bot=true"
        );

        let receipt = adapter
            .send_with_receipt(OutboundAction::Text {
                scope: group_scope,
                channel_id: "591789178".into(),
                text: "hello over ws".into(),
                reply_to_event_id: None,
                typing_delay_ms: None,
                mentions: Vec::new(),
            })
            .await
            .unwrap();
        assert_eq!(receipt.message_id.as_deref(), Some("424242"));

        shutdown.cancel();
        let _ = ws_task.await;
        let _ = server.await;
    }

    #[tokio::test]
    async fn onebot_v11_expands_quoted_and_direct_com_tencent_multimsg_with_text_and_images() {
        use crate::cognition::{MockFastLlm, SocialEngine};
        use crate::decision::{DecisionRouter, System0RulesProvider};
        use crate::harness::firewall::ScopeFirewall;
        use crate::memory::store::ScopedMemoryStore;
        use crate::runtime::{AgentRuntime, RuntimeConfig};
        use tempfile::tempdir;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let multimsg_json = serde_json::json!({
            "app": "com.tencent.multimsg",
            "desc": "[聊天记录]",
            "meta": {
                "detail": {
                    "news": [
                        { "text": "Karta: [图片]" },
                        { "text": "Karta: 4月20日快讯预览..." }
                    ],
                    "resid": "resid-karta-xhs-1321749054",
                    "source": "小红书图文解析"
                }
            },
            "prompt": "[聊天记录]"
        })
        .to_string();

        let forward_nodes = serde_json::json!([
            {
                "sender": { "user_id": 38890001_i64, "nickname": "Karta" },
                "message": [
                    { "type": "image", "data": { "url": "https://multimedia.nt.qq.com.cn/img1.jpg", "file": "img1.jpg" } }
                ]
            },
            {
                "sender": { "user_id": 38890001_i64, "nickname": "Karta" },
                "message": [
                    { "type": "image", "data": { "url": "https://multimedia.nt.qq.com.cn/img2.jpg", "file": "img2.jpg" } }
                ]
            },
            {
                "sender": { "user_id": 38890001_i64, "nickname": "Karta" },
                "message": [
                    { "type": "text", "data": { "text": "4月20日完整正文：这是小红书解析出来的完整多段内容，包含全部关键细节，绝不只是截断预览。" } }
                ]
            }
        ]);

        use std::sync::atomic::{AtomicUsize, Ordering};
        let get_msg_calls = Arc::new(AtomicUsize::new(0));
        let get_forward_calls = Arc::new(AtomicUsize::new(0));
        let get_msg_calls_c = Arc::clone(&get_msg_calls);
        let get_forward_calls_c = Arc::clone(&get_forward_calls);
        let multimsg_clone = multimsg_json.clone();
        let forward_nodes_clone = forward_nodes.clone();
        let srv = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let body = if first_line.contains("/get_msg") {
                    get_msg_calls_c.fetch_add(1, Ordering::SeqCst);
                    serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": {
                            "message_id": 1321749054_i64,
                            "user_id": 38890001_i64,
                            "sender": { "user_id": 38890001_i64, "nickname": "Karta" },
                            "message": [
                                { "type": "json", "data": { "data": multimsg_clone } }
                            ]
                        }
                    })
                    .to_string()
                } else if first_line.contains("/get_forward_msg")
                    && req.contains("resid-karta-xhs-1321749054")
                {
                    get_forward_calls_c.fetch_add(1, Ordering::SeqCst);
                    serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": {
                            "messages": forward_nodes_clone
                        }
                    })
                    .to_string()
                } else {
                    r#"{"status":"failed","retcode":100}"#.to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(System0RulesProvider::new())],
            Duration::from_millis(200),
        ));
        let engine = Arc::new(SocialEngine::new(
            fw,
            Arc::clone(&store),
            router,
            Arc::new(MockFastLlm),
            "persona".into(),
        ));
        let adapter = Arc::new(OneBotV11Adapter::new(OneBotV11Config::new(
            format!("http://{addr}"),
            "2107923973".into(),
        )));
        let (_rt, handle) = AgentRuntime::new(engine, adapter.clone(), RuntimeConfig::default());

        // Case 1: Quoted Karta `com.tencent.multimsg` not yet in SQLite -> `get_msg` + `get_forward_msg(resid)`
        let quoted_raw = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_001_000,
            "message_id": 5001,
            "group_id": 591789178_i64,
            "user_id": 123723119_i64,
            "sender": { "nickname": "烟花" },
            "message": [
                { "type": "reply", "data": { "id": "1321749054" } },
                { "type": "text", "data": { "text": "麦麦你怎么看这个" } }
            ]
        });
        let mut quoted_ev = adapter.parse_inbound(quoted_raw).unwrap();
        adapter
            .hydrate_inbound_event(&mut quoted_ev, &handle, &CancellationToken::new())
            .await;

        let rc = quoted_ev
            .reply_context
            .as_ref()
            .expect("quoted multimsg hydrated");
        let snippet = rc.snippet.as_deref().expect("expanded forward snippet");
        assert!(
            snippet.contains("[merged_forward(3 items)]")
                && snippet.contains("这是小红书解析出来的完整多段内容"),
            "unexpected quoted snippet: {snippet}"
        );
        assert_eq!(
            rc.media.len(),
            2,
            "must attach both real forwarded images and drop preview stub"
        );
        assert!(rc.media.iter().all(|a| a.kind == AttachmentKind::Image));
        assert_eq!(
            rc.media[0].url.as_deref(),
            Some("https://multimedia.nt.qq.com.cn/img1.jpg")
        );

        // Case 2: Legacy unexpanded preview stub already stored in SQLite -> upgraded via `get_msg` + `get_forward_msg`
        let scope = ActiveScope::group("qq", "591789178").unwrap();
        let mut legacy_stub = AttachmentRef::new(AttachmentKind::Link);
        legacy_stub.summary =
            Some("聊天记录预览: Karta: [图片] / Karta: 4月20日快讯预览...".into());
        let legacy_ev = InboundEvent {
            event_id: "1321749054".into(),
            seq: None,
            ts: 1_700_000_900_000,
            platform: "qq".into(),
            scope: scope.clone(),
            channel_id: "591789178".into(),
            actor_id: "38890001".into(),
            actor_name: "Karta".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: None,
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: vec![legacy_stub],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        store.append_inbound_event(&legacy_ev, 0.5).unwrap();

        let mut legacy_quote_ev = adapter
            .parse_inbound(serde_json::json!({
                "post_type": "message",
                "message_type": "group",
                "time": 1_700_001_005,
                "message_id": 5002,
                "group_id": 591789178_i64,
                "user_id": 123723119_i64,
                "sender": { "nickname": "烟花" },
                "message": [
                    { "type": "reply", "data": { "id": "1321749054" } },
                    { "type": "text", "data": { "text": "再看看这条旧的" } }
                ]
            }))
            .unwrap();
        adapter
            .hydrate_inbound_event(&mut legacy_quote_ev, &handle, &CancellationToken::new())
            .await;
        let legacy_rc = legacy_quote_ev
            .reply_context
            .as_ref()
            .expect("legacy preview stub in SQLite must upgrade via get_msg + get_forward_msg");
        assert!(
            legacy_rc
                .snippet
                .as_deref()
                .is_some_and(|s| s.contains("这是小红书解析出来的完整多段内容"))
        );
        assert_eq!(legacy_rc.media.len(), 2);

        // Case 3: Direct `com.tencent.multimsg` expands & persists `forward_context` -> SQLite `lookup_reply_target`
        // returns full text + images with ZERO extra RPCs!
        let mut direct_ev = adapter
            .parse_inbound(serde_json::json!({
                "post_type": "message",
                "message_type": "group",
                "time": 1_700_001_010,
                "message_id": 1321749999_i64,
                "group_id": 591789178_i64,
                "user_id": 38890001_i64,
                "sender": { "nickname": "Karta" },
                "message": [
                    { "type": "json", "data": { "data": multimsg_json } }
                ]
            }))
            .unwrap();
        adapter
            .hydrate_inbound_event(&mut direct_ev, &handle, &CancellationToken::new())
            .await;
        assert!(
            direct_ev.attachments.is_empty(),
            "redundant preview stub must be dropped after direct forward expansion"
        );
        assert_eq!(direct_ev.forward_context.as_ref().unwrap().items.len(), 3);
        store.append_inbound_event(&direct_ev, 0.5).unwrap();

        let lookup = store.lookup_reply_target(&scope, "1321749999").unwrap();
        match lookup {
            ReplyLookup::Found {
                forward_context: Some(fc),
                ..
            } => {
                let (summary, media) = fc.extract_reply_summary_and_media(1_200, 4);
                assert!(
                    summary
                        .as_deref()
                        .is_some_and(|s| s.contains("这是小红书解析出来的完整多段内容"))
                );
                assert_eq!(media.len(), 2);
                assert_eq!(
                    media[1].url.as_deref(),
                    Some("https://multimedia.nt.qq.com.cn/img2.jpg")
                );
            }
            other => panic!("expected ReplyLookup::Found with forward_context, got {other:?}"),
        }

        assert_eq!(
            get_msg_calls.load(Ordering::SeqCst),
            1,
            "repeated quote of same target must hit reply_msg_cache with 0 extra get_msg RPCs"
        );
        assert_eq!(
            get_forward_calls.load(Ordering::SeqCst),
            1,
            "direct forward and repeated quotes with same resid must hit forward_cache with 0 extra get_forward_msg RPCs"
        );

        // Case 4: `group_recall` immediately evicts `reply_msg_cache` so recalled messages never resurrect from RAM!
        let _recall_ev = adapter
            .parse_inbound(serde_json::json!({
                "post_type": "notice",
                "notice_type": "group_recall",
                "time": 1_700_001_020,
                "group_id": 591789178_i64,
                "user_id": 38890001_i64,
                "operator_id": 38890001_i64,
                "message_id": 1321749054_i64
            }))
            .unwrap();
        assert!(
            adapter
                .get_cached_reply_msg(&scope.to_key(), "1321749054", &ContentLimits::default())
                .is_none(),
            "group_recall must immediately evict reply_msg_cache entry"
        );

        // Case 5: Configurable per-adapter / per-scope ContentLimits control forward node truncation
        // and reply media count without modifying code!
        let mut custom_cfg = OneBotV11Config::new(format!("http://{addr}"), "2107923973".into());
        custom_cfg.content_limits.forward_max_items = 2;
        custom_cfg.content_limits.forward_max_node_chars = 100;
        custom_cfg.content_limits.vision_max_images = 1;
        let custom_adapter = OneBotV11Adapter::new(custom_cfg);
        let mut capped_ev = custom_adapter
            .parse_inbound(serde_json::json!({
                "post_type": "message",
                "message_type": "group",
                "time": 1_700_001_030,
                "message_id": 1321750000_i64,
                "group_id": 591789178_i64,
                "user_id": 123723119_i64,
                "sender": { "nickname": "烟花" },
                "message": [
                    { "type": "reply", "data": { "id": "1321749054" } },
                    { "type": "text", "data": { "text": "按新上限展开" } }
                ]
            }))
            .unwrap();
        custom_adapter
            .hydrate_inbound_event(&mut capped_ev, &handle, &CancellationToken::new())
            .await;
        let capped_rc = capped_ev.reply_context.expect("custom reply context");
        assert_eq!(
            capped_rc.media.len(),
            1,
            "vision_max_images=1 must cap extracted quoted forward media to 1"
        );

        // Case 6: `mention_bare_aliases` is strictly opt-in (false by default; true matches bare CJK/word-bounded aliases)
        let bare_raw = serde_json::json!({
            "post_type": "message",
            "message_type": "group",
            "time": 1_700_001_040,
            "message_id": 1321750001_i64,
            "group_id": 591789178_i64,
            "user_id": 123723119_i64,
            "sender": { "nickname": "烟花" },
            "message": [
                { "type": "text", "data": { "text": "睡觉了麦麦" } }
            ]
        });
        let mut bare_off_cfg = OneBotV11Config::new(format!("http://{addr}"), "2107923973".into());
        bare_off_cfg.aliases = vec!["麦麦".into(), "Evi".into()];
        let bare_off = OneBotV11Adapter::new(bare_off_cfg.clone());
        assert!(
            !bare_off
                .parse_inbound(bare_raw.clone())
                .unwrap()
                .mentions_bot,
            "bare alias mention must stay false when mention_bare_aliases=false"
        );
        bare_off_cfg.content_limits.mention_bare_aliases = true;
        let bare_on = OneBotV11Adapter::new(bare_off_cfg);
        assert!(
            bare_on.parse_inbound(bare_raw).unwrap().mentions_bot,
            "bare alias mention must trigger mentions_bot=true when mention_bare_aliases=true"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn onebot_v3_mentions_poke_fallback_and_scope_sync_apis_work() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_reqs = Arc::new(Mutex::new(Vec::<(String, serde_json::Value)>::new()));
        let seen_srv = Arc::clone(&seen_reqs);

        let srv = tokio::spawn(async move {
            for _ in 0..5 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_string();
                let body_str = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                let body: serde_json::Value =
                    serde_json::from_str(body_str).unwrap_or_else(|_| serde_json::json!({}));
                seen_srv.lock().unwrap().push((path.clone(), body));

                let resp_json = match path.as_str() {
                    "/send_group_msg" => serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": { "message_id": 777 }
                    }),
                    "/group_poke" => serde_json::json!({
                        "status": "failed",
                        "retcode": 100,
                        "message": "unsupported on legacy backend"
                    }),
                    "/send_poke" => serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": null
                    }),
                    "/get_group_member_list" => serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": [
                            { "user_id": 10001, "nickname": "老王", "card": "技术老王" },
                            { "user_id": 10002, "nickname": "小李", "card": "" }
                        ]
                    }),
                    "/_get_group_notice" => serde_json::json!({
                        "status": "ok",
                        "retcode": 0,
                        "data": [
                            { "notice_id": "n-1", "publish_time": 1_700_000_000, "message": { "text": "周五晚八点开黑" } }
                        ]
                    }),
                    _ => serde_json::json!({ "status": "ok", "retcode": 0, "data": {} }),
                };
                let body_bytes = resp_json.to_string();
                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body_bytes.len(),
                    body_bytes
                );
                sock.write_all(http_resp.as_bytes()).await.unwrap();
            }
        });

        let cfg = OneBotV11Config::new(format!("http://{addr}"), "2107923973".into());
        let adapter = OneBotV11Adapter::new(cfg);
        let scope = ActiveScope::group("qq", "591789178").unwrap();

        // 1. Mention serialization strips "all" / non-digits, emits pure numeric `at`,
        //    and suppresses invalid synthetic `poke-...` wire reply segments.
        let msg_id = adapter
            .send(OutboundAction::Text {
                scope: scope.clone(),
                channel_id: "591789178".into(),
                text: "开会啦".into(),
                reply_to_event_id: Some("poke-10001-1700000000".into()),
                typing_delay_ms: None,
                mentions: vec![
                    crate::core::types::MentionTarget {
                        actor_id: "all".into(),
                        display_name: None,
                    },
                    crate::core::types::MentionTarget {
                        actor_id: "10001".into(),
                        display_name: Some("老王".into()),
                    },
                ],
            })
            .await
            .unwrap();
        assert_eq!(msg_id.as_deref(), Some("777"));

        // 2. Poke calls `group_poke` then falls back to `send_poke` on error; non-digit target fails closed
        assert!(
            adapter
                .send(OutboundAction::Poke {
                    scope: scope.clone(),
                    channel_id: "591789178".into(),
                    target_actor_id: "all".into(),
                })
                .await
                .is_err()
        );
        adapter
            .send(OutboundAction::Poke {
                scope: scope.clone(),
                channel_id: "591789178".into(),
                target_actor_id: "10001".into(),
            })
            .await
            .unwrap();

        // 3. Roster & Announcements fetch
        let roster = adapter.fetch_group_roster("591789178").await.unwrap();
        assert_eq!(roster.len(), 2);
        assert_eq!(roster[0].card.as_deref(), Some("技术老王"));
        assert!(roster[1].card.is_none());

        let notices = adapter
            .fetch_group_announcements("591789178")
            .await
            .unwrap();
        assert_eq!(notices.len(), 1);
        assert_eq!(notices[0].id, "n-1");
        assert_eq!(notices[0].text, "周五晚八点开黑");

        srv.await.unwrap();
        let reqs = seen_reqs.lock().unwrap();
        assert_eq!(reqs.len(), 5);
        assert_eq!(reqs[0].0, "/send_group_msg");
        let segs = reqs[0].1["message"].as_array().unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0]["type"], "at");
        assert_eq!(segs[0]["data"]["qq"], "10001");
        assert_eq!(segs[1]["data"]["text"], " 开会啦");
        assert_eq!(reqs[1].0, "/group_poke");
        assert_eq!(reqs[2].0, "/send_poke");
    }
}
