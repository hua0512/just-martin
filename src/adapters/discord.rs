//! Production Discord Bot Gateway v10 + REST API Adapter (`AdapterSeam` + resilient WS loop).
//! Pure Rust using existing `reqwest` + `tokio-tungstenite` with zero additional dependencies.

use crate::config::ContentLimits;
use crate::core::seams::{AdapterSeam, SeamError, SendReceipt};
use crate::core::types::{
    ActiveScope, AttachmentKind, AttachmentRef, BotIdentityStore, GroupAnnouncement,
    GroupRosterMember, InboundEvent, InboundEventKind, OutboundAction, ReplyContext, TrustTier,
};
use crate::harness::firewall::compact_snippet;
use crate::persona::PersonaRegistry;
use crate::runtime::RuntimeHandle;
use crate::skills::cron::is_valid_mention_actor_id;
use crate::skills::web_read::MAX_IMAGE_BYTES;
use crate::stickers::hash::read_confined_sticker_bytes;
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_util::sync::CancellationToken;

/// Default Discord Gateway intents:
/// `GUILDS (1<<0) | GUILD_MEMBERS (1<<1) | GUILD_MESSAGES (1<<9) | GUILD_MESSAGE_REACTIONS (1<<10)
///  | DIRECT_MESSAGES (1<<12) | DIRECT_MESSAGE_REACTIONS (1<<13) | MESSAGE_CONTENT (1<<15)`.
pub const DEFAULT_DISCORD_INTENTS: u64 =
    (1 << 0) | (1 << 1) | (1 << 9) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 15);

#[derive(Clone)]
pub struct DiscordConfig {
    pub bot_token: String,
    pub bot_user_id: String,
    pub api_base: String,
    pub gateway_url: String,
    pub aliases: Vec<String>,
    pub intents: u64,
    pub default_group_member_tier: TrustTier,
    pub stickers_root: PathBuf,
    pub content_limits: ContentLimits,
}

impl std::fmt::Debug for DiscordConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscordConfig")
            .field("bot_user_id", &self.bot_user_id)
            .field("api_base", &self.api_base)
            .field("gateway_url", &self.gateway_url)
            .field("aliases", &self.aliases)
            .field("intents", &self.intents)
            .field("default_group_member_tier", &self.default_group_member_tier)
            .finish()
    }
}

impl DiscordConfig {
    pub fn new(bot_token: String) -> Self {
        Self {
            bot_token,
            bot_user_id: String::new(),
            api_base: "https://discord.com/api/v10".to_string(),
            gateway_url: "wss://gateway.discord.gg/?v=10&encoding=json".to_string(),
            aliases: vec!["martin".to_string(), "马丁".to_string()],
            intents: DEFAULT_DISCORD_INTENTS,
            default_group_member_tier: TrustTier::Member,
            stickers_root: PathBuf::from("data/stickers"),
            content_limits: ContentLimits::default(),
        }
    }
}

const MAX_DM_CHANNEL_CACHE: usize = 2_048;
const MAX_GUILD_SYSTEM_CHANNEL_CACHE: usize = 1_024;

type BoundedStringMap<V> = Mutex<(VecDeque<String>, HashMap<String, V>)>;

pub struct DiscordAdapter {
    client: reqwest::Client,
    cfg: DiscordConfig,
    /// Runtime-updated bot user ID (seeded from `DiscordConfig::bot_user_id` and refreshed on `READY`).
    bot_user_id: Mutex<String>,
    /// Bounded FIFO `dm_channel_id -> user_id` cache so DM `MESSAGE_DELETE` resolves the exact
    /// `private/discord/<user_id>` scope (with SQLite fallback on cold restarts).
    dm_channel_users: BoundedStringMap<String>,
    /// Bounded FIFO `guild_id -> Option<system_channel_id>` cache populated from `GUILD_CREATE`/`GUILD_UPDATE`
    /// so `GUILD_MEMBER_ADD` routes only to real guild system channels (never bogus `guild_id` channels).
    guild_system_channels: BoundedStringMap<Option<String>>,
    bot_identity: Option<Arc<BotIdentityStore>>,
    persona: Option<Arc<PersonaRegistry>>,
}

impl DiscordAdapter {
    pub fn new(cfg: DiscordConfig) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(20))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let initial_id = cfg.bot_user_id.trim().to_string();
        Self {
            client,
            cfg,
            bot_user_id: Mutex::new(initial_id),
            dm_channel_users: Mutex::new((VecDeque::new(), HashMap::new())),
            guild_system_channels: Mutex::new((VecDeque::new(), HashMap::new())),
            bot_identity: None,
            persona: None,
        }
    }

    fn cache_dm_channel_user(&self, channel_id: &str, user_id: &str) {
        if channel_id.is_empty() || user_id.is_empty() {
            return;
        }
        let (order, map) = &mut *self
            .dm_channel_users
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !map.contains_key(channel_id) {
            if order.len() >= MAX_DM_CHANNEL_CACHE
                && let Some(evicted) = order.pop_front()
            {
                map.remove(&evicted);
            }
            order.push_back(channel_id.to_string());
        }
        map.insert(channel_id.to_string(), user_id.to_string());
    }

    fn lookup_dm_channel_user(&self, channel_id: &str) -> Option<String> {
        self.dm_channel_users
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .get(channel_id)
            .cloned()
    }

    fn cache_guild_system_channel(&self, d: &Value) {
        let Some(guild_id) = d["id"].as_str().filter(|s| !s.is_empty()) else {
            return;
        };
        let sys_ch = d["system_channel_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let (order, map) = &mut *self
            .guild_system_channels
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !map.contains_key(guild_id) {
            if order.len() >= MAX_GUILD_SYSTEM_CHANNEL_CACHE
                && let Some(evicted) = order.pop_front()
            {
                map.remove(&evicted);
            }
            order.push_back(guild_id.to_string());
        }
        map.insert(guild_id.to_string(), sys_ch);
    }

    fn lookup_guild_system_channel(&self, guild_id: &str) -> Option<String> {
        self.guild_system_channels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .get(guild_id)
            .cloned()
            .flatten()
    }

    pub fn with_bot_identity(mut self, store: Arc<BotIdentityStore>) -> Self {
        self.bot_identity = Some(store);
        self
    }

    pub fn with_persona(mut self, persona: Arc<PersonaRegistry>) -> Self {
        self.persona = Some(persona);
        self
    }

    fn current_bot_user_id(&self) -> String {
        self.bot_user_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn set_bot_user_id(&self, id: &str, username: Option<&str>, global_name: Option<&str>) {
        if !id.trim().is_empty() {
            *self.bot_user_id.lock().unwrap_or_else(|e| e.into_inner()) = id.trim().to_string();
        }
        if let Some(store) = self.bot_identity.as_ref() {
            store.set_platform_identity("discord", Some(id), username, global_name);
        }
    }

    fn allow_bare_aliases(&self, scope: &ActiveScope) -> bool {
        match self.persona.as_ref() {
            Some(p) => {
                p.effective_content_limits(scope, &self.cfg.content_limits)
                    .mention_bare_aliases
            }
            None => self.cfg.content_limits.mention_bare_aliases,
        }
    }

    fn text_mentions_bot(&self, text: &str, data: &Value, scope: &ActiveScope) -> bool {
        let bot_id = self.current_bot_user_id();
        if !bot_id.is_empty() {
            if text.contains(&format!("<@{bot_id}>")) || text.contains(&format!("<@!{bot_id}>")) {
                return true;
            }
            if data["mentions"].as_array().is_some_and(|arr| {
                arr.iter()
                    .any(|m| m["id"].as_str() == Some(bot_id.as_str()))
            }) {
                return true;
            }
        }
        let lower = text.to_ascii_lowercase();
        let allow_bare = self.allow_bare_aliases(scope);
        self.cfg.aliases.iter().any(|alias| {
            let clean = alias.trim().trim_start_matches('@').to_ascii_lowercase();
            if clean.is_empty() {
                return false;
            }
            lower.contains(&format!("@{clean}"))
                || (allow_bare && crate::adapters::contains_bare_alias(&lower, &clean))
        })
    }

    /// Runs the Discord Gateway v10 WebSocket loop with automatic heartbeats, `READY` self-ID
    /// discovery, dispatch parsing, and bounded exponential reconnect backoff.
    pub async fn run_gateway_loop(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) {
        let mut backoff_secs = 1u64;
        loop {
            if shutdown.is_cancelled() {
                break;
            }
            let ws_stream = match tokio_tungstenite::connect_async(&self.cfg.gateway_url).await {
                Ok((stream, _)) => {
                    backoff_secs = 1;
                    tracing::info!(url = %self.cfg.gateway_url, "connected to Discord Gateway v10");
                    stream
                }
                Err(e) => {
                    tracing::warn!(error = %e, backoff_secs, "Discord Gateway connect failed; retrying");
                    tokio::select! {
                        _ = shutdown.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    }
                    backoff_secs = (backoff_secs * 2).min(30);
                    continue;
                }
            };

            let (mut ws_sink, mut ws_source) = ws_stream.split();
            let (out_tx, mut out_rx) = mpsc::unbounded_channel::<WsMessage>();
            let session_cancel = shutdown.child_token();
            let last_seq = Arc::new(AtomicI64::new(-1));

            let writer_cancel = session_cancel.clone();
            let writer_task = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = writer_cancel.cancelled() => {
                            let _ = ws_sink.send(WsMessage::Close(None)).await;
                            break;
                        }
                        maybe = out_rx.recv() => match maybe {
                            Some(msg) => {
                                if ws_sink.send(msg).await.is_err() {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                }
            });

            let mut hb_task: Option<tokio::task::JoinHandle<()>> = None;
            loop {
                let frame = tokio::select! {
                    _ = shutdown.cancelled() => None,
                    next = ws_source.next() => next,
                };
                let Some(Ok(msg)) = frame else {
                    break;
                };
                let WsMessage::Text(text) = msg else {
                    if matches!(msg, WsMessage::Close(_)) {
                        break;
                    }
                    continue;
                };
                let Ok(payload) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                if let Some(s) = payload["s"].as_i64() {
                    last_seq.store(s, Ordering::SeqCst);
                }
                let op = payload["op"].as_u64().unwrap_or(99);
                match op {
                    // HELLO: start periodic heartbeat + send IDENTIFY
                    10 => {
                        let interval_ms = payload["d"]["heartbeat_interval"]
                            .as_u64()
                            .unwrap_or(41_250)
                            .clamp(5_000, 120_000);
                        if let Some(prev) = hb_task.take() {
                            prev.abort();
                        }
                        let hb_tx = out_tx.clone();
                        let hb_seq = Arc::clone(&last_seq);
                        let hb_cancel = session_cancel.clone();
                        hb_task = Some(tokio::spawn(async move {
                            let mut ticker =
                                tokio::time::interval(Duration::from_millis(interval_ms));
                            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                            ticker.tick().await;
                            loop {
                                tokio::select! {
                                    _ = hb_cancel.cancelled() => break,
                                    _ = ticker.tick() => {
                                        let seq = hb_seq.load(Ordering::SeqCst);
                                        let d = if seq >= 0 { json!(seq) } else { Value::Null };
                                        let hb = json!({"op": 1, "d": d}).to_string();
                                        if hb_tx.send(WsMessage::Text(hb.into())).is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                        }));

                        let identify = json!({
                            "op": 2,
                            "d": {
                                "token": self.cfg.bot_token,
                                "intents": self.cfg.intents,
                                "properties": {
                                    "os": std::env::consts::OS,
                                    "browser": "just-martin",
                                    "device": "just-martin"
                                }
                            }
                        });
                        let _ = out_tx.send(WsMessage::Text(identify.to_string().into()));
                    }
                    // Server-requested immediate heartbeat
                    1 => {
                        let seq = last_seq.load(Ordering::SeqCst);
                        let d = if seq >= 0 { json!(seq) } else { Value::Null };
                        let hb = json!({"op": 1, "d": d}).to_string();
                        let _ = out_tx.send(WsMessage::Text(hb.into()));
                    }
                    // DISPATCH event
                    0 => {
                        let event_type = payload["t"].as_str().unwrap_or("");
                        if event_type == "READY" {
                            if let Some(uid) = payload["d"]["user"]["id"].as_str() {
                                let uname = payload["d"]["user"]["username"].as_str();
                                let gname = payload["d"]["user"]["global_name"].as_str();
                                self.set_bot_user_id(uid, uname, gname);
                                tracing::info!(
                                    bot_user_id = uid,
                                    username = uname.unwrap_or(""),
                                    "Discord Gateway READY"
                                );
                            }
                            continue;
                        }
                        if matches!(event_type, "GUILD_CREATE" | "GUILD_UPDATE") {
                            self.cache_guild_system_channel(&payload["d"]);
                            continue;
                        }
                        // Cold-restart fallback for DM `MESSAGE_DELETE`: Discord omits `author_id`, so if
                        // `dm_channel_users` has not seen this DM channel since boot, recover the exact
                        // `private/discord/<user_id>` scope from SQLite before parsing!
                        if event_type == "MESSAGE_DELETE"
                            && payload["d"]["guild_id"].as_str().is_none_or(str::is_empty)
                            && let (Some(ch_id), Some(msg_id)) = (
                                payload["d"]["channel_id"]
                                    .as_str()
                                    .filter(|s| !s.is_empty()),
                                payload["d"]["id"].as_str().filter(|s| !s.is_empty()),
                            )
                            && self.lookup_dm_channel_user(ch_id).is_none()
                            && let Some((ActiveScope::Private { id, .. }, _)) = handle
                                .lookup_event_scope_and_actor(
                                    "discord".to_string(),
                                    ch_id.to_string(),
                                    msg_id.to_string(),
                                )
                                .await
                        {
                            self.cache_dm_channel_user(ch_id, &id);
                        }
                        match self.parse_inbound(payload) {
                            Ok(ev) => {
                                handle.ingest(ev);
                            }
                            Err(SeamError::Adapter(msg)) if msg == "ignored_event" => {}
                            Err(e) => {
                                tracing::debug!(error = %e, "Discord dispatch parse skipped");
                            }
                        }
                    }
                    // RECONNECT (7) or INVALID_SESSION (9)
                    7 | 9 => {
                        tracing::info!(op, "Discord Gateway requested reconnect");
                        break;
                    }
                    // HEARTBEAT_ACK (11) or others
                    _ => {}
                }
            }

            session_cancel.cancel();
            if let Some(hb) = hb_task {
                hb.abort();
            }
            let _ = writer_task.await;
            if shutdown.is_cancelled() {
                break;
            }
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
            }
            backoff_secs = (backoff_secs * 2).min(30);
        }
    }
}

#[async_trait]
impl AdapterSeam for DiscordAdapter {
    fn platform(&self) -> &str {
        "discord"
    }

    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        Ok(self.send_with_receipt(action).await?.message_id)
    }

    async fn send_with_receipt(&self, action: OutboundAction) -> Result<SendReceipt, SeamError> {
        let base = self.cfg.api_base.trim_end_matches('/');
        let auth_header = format!("Bot {}", self.cfg.bot_token);

        match action {
            OutboundAction::Text {
                channel_id,
                text,
                reply_to_event_id,
                mentions,
                ..
            } => {
                let url = format!("{base}/channels/{channel_id}/messages");
                let mut valid_user_ids: Vec<String> = Vec::new();
                for m in &mentions {
                    let uid = m.actor_id.trim();
                    if is_valid_mention_actor_id("discord", uid)
                        && !valid_user_ids.iter().any(|existing| existing == uid)
                    {
                        valid_user_ids.push(uid.to_string());
                    }
                }
                let mut prefix = String::new();
                for uid in &valid_user_ids {
                    let tag = format!("<@{uid}>");
                    let bang_tag = format!("<@!{uid}>");
                    if !text.contains(&tag) && !text.contains(&bang_tag) {
                        prefix.push_str(&tag);
                        prefix.push(' ');
                    }
                }
                let content = if prefix.is_empty() {
                    text
                } else {
                    format!("{prefix}{text}")
                };
                let has_reply = reply_to_event_id
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty());
                let mut body = json!({
                    "content": content,
                    // System-0 wire seal: ALWAYS force `parse: []` so `@everyone`, `@here`, and
                    // `<@&role_id>` can NEVER trigger mass-pings even if injected into body text.
                    "allowed_mentions": {
                        "parse": [],
                        "users": valid_user_ids,
                        "replied_user": has_reply,
                    }
                });
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    body["message_reference"] = json!({
                        "message_id": rid,
                        "fail_if_not_exists": false
                    });
                }
                let resp = self
                    .client
                    .post(&url)
                    .header("Authorization", &auth_header)
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(format!("discord send message failed: {e}")))?;
                let status = resp.status();
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                if !status.is_success() {
                    return Err(SeamError::Adapter(format!(
                        "discord HTTP {} sending message: {}",
                        status.as_u16(),
                        val
                    )));
                }
                let message_id = val["id"].as_str().map(str::to_string);
                Ok(SendReceipt {
                    message_id,
                    new_platform_ref: None,
                    new_media_kind: None,
                })
            }
            OutboundAction::Reaction {
                channel_id,
                target_event_id,
                emoji,
                ..
            } => {
                let encoded = percent_encode_uri_component(emoji.trim());
                let url = format!(
                    "{base}/channels/{channel_id}/messages/{target_event_id}/reactions/{encoded}/@me"
                );
                let resp = self
                    .client
                    .put(&url)
                    .header("Authorization", &auth_header)
                    .header("Content-Length", "0")
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(format!("discord add reaction failed: {e}")))?;
                let status = resp.status();
                if !status.is_success() {
                    let body = resp.text().await.unwrap_or_default();
                    return Err(SeamError::Adapter(format!(
                        "discord HTTP {} adding reaction: {body}",
                        status.as_u16()
                    )));
                }
                Ok(SendReceipt::default())
            }
            OutboundAction::Sticker {
                scope,
                channel_id,
                sticker_scope,
                file_path,
                reply_to_event_id,
                ..
            } => {
                // Adapter-boundary System 0 IFC guard (mirrors TelegramAdapter & OneBotV11Adapter):
                // blocks cross-group and group-to-DM sticker leaks before any disk read or upload!
                if !sticker_scope.starts_with("pack/") && sticker_scope != scope.to_key() {
                    return Err(SeamError::Adapter(format!(
                        "blocked cross-scope sticker `{sticker_scope}` in `{}`",
                        scope.to_key()
                    )));
                }
                if scope.is_private() && sticker_scope.starts_with("group/") {
                    return Err(SeamError::Adapter(
                        "blocked group sticker in private DM".to_string(),
                    ));
                }
                if file_path.trim().is_empty() {
                    return Err(SeamError::Adapter(
                        "discord sticker delivery requires confined file_path".to_string(),
                    ));
                }
                let fp_owned = PathBuf::from(&file_path);
                let root_owned = self.cfg.stickers_root.clone();
                let (bytes, mime) = tokio::task::spawn_blocking(move || {
                    read_confined_sticker_bytes(&fp_owned, &root_owned, MAX_IMAGE_BYTES)
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("discord sticker join error: {e}")))?
                .map_err(|e| SeamError::Adapter(format!("discord sticker confine failed: {e}")))?;
                let ext = match mime {
                    "image/gif" => "gif",
                    "image/webp" => "webp",
                    "image/jpeg" => "jpg",
                    _ => "png",
                };
                let file_part = reqwest::multipart::Part::bytes(bytes)
                    .file_name(format!("sticker.{ext}"))
                    .mime_str(mime)
                    .map_err(|e| SeamError::Adapter(format!("invalid sticker mime: {e}")))?;

                let mut payload = json!({});
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    payload["message_reference"] = json!({
                        "message_id": rid,
                        "fail_if_not_exists": false
                    });
                }
                let form = reqwest::multipart::Form::new()
                    .text("payload_json", payload.to_string())
                    .part("files[0]", file_part);

                let url = format!("{base}/channels/{channel_id}/messages");
                let resp = self
                    .client
                    .post(&url)
                    .header("Authorization", &auth_header)
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| {
                        SeamError::Adapter(format!("discord sticker upload failed: {e}"))
                    })?;
                let status = resp.status();
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                if !status.is_success() {
                    return Err(SeamError::Adapter(format!(
                        "discord HTTP {} uploading sticker: {}",
                        status.as_u16(),
                        val
                    )));
                }
                Ok(SendReceipt {
                    message_id: val["id"].as_str().map(str::to_string),
                    new_platform_ref: None,
                    new_media_kind: None,
                })
            }
            OutboundAction::Poke { .. } => Ok(SendReceipt::default()),
            OutboundAction::Image {
                scope,
                channel_id,
                artifact_scope,
                file_path,
                caption,
                reply_to_event_id,
            } => {
                if artifact_scope != scope.to_key() {
                    return Err(SeamError::Adapter(format!(
                        "blocked cross-scope discord image `{artifact_scope}` in `{}`",
                        scope.to_key()
                    )));
                }
                let (artifacts_root, _) =
                    crate::adapters::media_roots_from_stickers(&self.cfg.stickers_root);
                let fp = PathBuf::from(&file_path);
                let sk = scope.to_key();
                let (bytes, mime) = tokio::task::spawn_blocking(move || {
                    crate::memory::store::read_confined_outbound_bytes(
                        &fp,
                        &[artifacts_root],
                        &sk,
                        crate::memory::store::ArtifactKind::Image,
                        crate::memory::store::MAX_OUTBOUND_IMAGE_BYTES,
                    )
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("discord image join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let ext = match mime.as_str() {
                    "image/gif" => "gif",
                    "image/webp" => "webp",
                    "image/jpeg" => "jpg",
                    _ => "png",
                };
                let file_part = reqwest::multipart::Part::bytes(bytes)
                    .file_name(format!("image.{ext}"))
                    .mime_str(&mime)
                    .map_err(|e| SeamError::Adapter(format!("invalid image mime: {e}")))?;
                let mut payload = json!({});
                if let Some(cap) = caption.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    payload["content"] = json!(cap.chars().take(1_800).collect::<String>());
                }
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    payload["message_reference"] = json!({
                        "message_id": rid,
                        "fail_if_not_exists": false
                    });
                }
                let form = reqwest::multipart::Form::new()
                    .text("payload_json", payload.to_string())
                    .part("files[0]", file_part);
                let url = format!("{base}/channels/{channel_id}/messages");
                let resp = self
                    .client
                    .post(&url)
                    .header("Authorization", &auth_header)
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(format!("discord image upload failed: {e}")))?;
                let status = resp.status();
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                if !status.is_success() {
                    return Err(SeamError::Adapter(format!(
                        "discord HTTP {} uploading image: {}",
                        status.as_u16(),
                        val
                    )));
                }
                Ok(SendReceipt {
                    message_id: val["id"].as_str().map(str::to_string),
                    new_platform_ref: None,
                    new_media_kind: None,
                })
            }
            OutboundAction::File {
                scope,
                channel_id,
                artifact_scope,
                file_path,
                file_name,
                caption,
                reply_to_event_id,
            } => {
                if artifact_scope != scope.to_key() {
                    return Err(SeamError::Adapter(format!(
                        "blocked cross-scope discord file `{artifact_scope}` in `{}`",
                        scope.to_key()
                    )));
                }
                let (artifacts_root, _) =
                    crate::adapters::media_roots_from_stickers(&self.cfg.stickers_root);
                let fp = PathBuf::from(&file_path);
                let sk = scope.to_key();
                let (bytes, mime) = tokio::task::spawn_blocking(move || {
                    crate::memory::store::read_confined_outbound_bytes(
                        &fp,
                        &[artifacts_root],
                        &sk,
                        crate::memory::store::ArtifactKind::File,
                        crate::memory::store::MAX_OUTBOUND_FILE_BYTES,
                    )
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("discord file join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let safe_name = if file_name.trim().is_empty() {
                    "artifact.bin".to_string()
                } else {
                    file_name.trim().chars().take(128).collect()
                };
                let file_part = reqwest::multipart::Part::bytes(bytes.clone())
                    .file_name(safe_name.clone())
                    .mime_str(&mime)
                    .unwrap_or_else(|_| {
                        reqwest::multipart::Part::bytes(bytes)
                            .file_name(safe_name)
                            .mime_str("application/octet-stream")
                            .expect("static MIME")
                    });
                let mut payload = json!({});
                if let Some(cap) = caption.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    payload["content"] = json!(cap.chars().take(1_800).collect::<String>());
                }
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    payload["message_reference"] = json!({
                        "message_id": rid,
                        "fail_if_not_exists": false
                    });
                }
                let form = reqwest::multipart::Form::new()
                    .text("payload_json", payload.to_string())
                    .part("files[0]", file_part);
                let url = format!("{base}/channels/{channel_id}/messages");
                let resp = self
                    .client
                    .post(&url)
                    .header("Authorization", &auth_header)
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(format!("discord file upload failed: {e}")))?;
                let status = resp.status();
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                if !status.is_success() {
                    return Err(SeamError::Adapter(format!(
                        "discord HTTP {} uploading file: {}",
                        status.as_u16(),
                        val
                    )));
                }
                Ok(SendReceipt {
                    message_id: val["id"].as_str().map(str::to_string),
                    new_platform_ref: None,
                    new_media_kind: None,
                })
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
                    return Err(SeamError::Adapter(format!(
                        "blocked cross-scope discord voice `{artifact_scope}` in `{}`",
                        scope.to_key()
                    )));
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
                .map_err(|e| SeamError::Adapter(format!("discord voice join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let fname = if mime == "audio/ogg" {
                    "voice-message.ogg"
                } else {
                    "voice-message.mp3"
                };
                let file_part = reqwest::multipart::Part::bytes(bytes)
                    .file_name(fname)
                    .mime_str(&mime)
                    .map_err(|e| SeamError::Adapter(format!("invalid voice mime: {e}")))?;
                let mut payload = json!({});
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                {
                    payload["message_reference"] = json!({
                        "message_id": rid,
                        "fail_if_not_exists": false
                    });
                }
                let form = reqwest::multipart::Form::new()
                    .text("payload_json", payload.to_string())
                    .part("files[0]", file_part);
                let url = format!("{base}/channels/{channel_id}/messages");
                let resp = self
                    .client
                    .post(&url)
                    .header("Authorization", &auth_header)
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(format!("discord voice upload failed: {e}")))?;
                let status = resp.status();
                let val: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                if !status.is_success() {
                    return Err(SeamError::Adapter(format!(
                        "discord HTTP {} uploading voice: {}",
                        status.as_u16(),
                        val
                    )));
                }
                Ok(SendReceipt {
                    message_id: val["id"].as_str().map(str::to_string),
                    new_platform_ref: None,
                    new_media_kind: None,
                })
            }
        }
    }

    fn supports_streaming_edit(&self) -> bool {
        true
    }

    async fn edit_message(
        &self,
        channel_id: &str,
        message_id: &str,
        new_text: &str,
    ) -> Result<(), SeamError> {
        let clipped: String = new_text.chars().take(2_000).collect();
        if clipped.trim().is_empty() {
            return Ok(());
        }
        let base = self.cfg.api_base.trim_end_matches('/');
        let auth_header = format!("Bot {}", self.cfg.bot_token);
        let url = format!("{base}/channels/{channel_id}/messages/{message_id}");
        let resp = self
            .client
            .patch(&url)
            .header("Authorization", &auth_header)
            .json(&json!({
                "content": clipped,
                "allowed_mentions": { "parse": [] }
            }))
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("discord edit_message failed: {e}")))?;
        if resp.status().is_success() {
            return Ok(());
        }
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Err(SeamError::Adapter(format!(
            "discord PATCH message HTTP {}: {}",
            status.as_u16(),
            body.chars().take(240).collect::<String>()
        )))
    }

    async fn fetch_group_roster(
        &self,
        channel_id: &str,
    ) -> Result<Vec<GroupRosterMember>, SeamError> {
        let base = self.cfg.api_base.trim_end_matches('/');
        let auth_header = format!("Bot {}", self.cfg.bot_token);
        let ch_resp = self
            .client
            .get(format!("{base}/channels/{channel_id}"))
            .header("Authorization", &auth_header)
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("discord GET channel failed: {e}")))?;
        let ch_status = ch_resp.status();
        let ch_val: Value = ch_resp.json().await.unwrap_or_else(|_| json!({}));
        if !ch_status.is_success() {
            return Err(SeamError::Adapter(format!(
                "discord HTTP {} fetching channel `{channel_id}`: {ch_val}",
                ch_status.as_u16()
            )));
        }
        let Some(guild_id) = ch_val["guild_id"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(SeamError::Adapter(format!(
                "discord channel `{channel_id}` has no guild_id"
            )));
        };

        let members_resp = self
            .client
            .get(format!("{base}/guilds/{guild_id}/members?limit=1000"))
            .header("Authorization", &auth_header)
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("discord GET guild members failed: {e}")))?;
        let m_status = members_resp.status();
        if m_status == reqwest::StatusCode::FORBIDDEN {
            tracing::warn!(
                guild_id,
                channel_id,
                "discord guild members endpoint returned 403 (GUILD_MEMBERS intent missing); returning empty roster gracefully"
            );
            return Ok(Vec::new());
        }
        let m_val: Value = members_resp.json().await.unwrap_or_else(|_| json!([]));
        if !m_status.is_success() {
            return Err(SeamError::Adapter(format!(
                "discord HTTP {} fetching guild `{guild_id}` members: {m_val}",
                m_status.as_u16()
            )));
        }
        let Some(arr) = m_val.as_array() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let user = &item["user"];
            if user["bot"].as_bool() == Some(true) {
                continue;
            }
            let Some(uid) = user["id"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let nickname = user["global_name"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    user["username"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                })
                .unwrap_or(uid)
                .to_string();
            let card = item["nick"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            out.push(GroupRosterMember {
                actor_id: uid.to_string(),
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
        let base = self.cfg.api_base.trim_end_matches('/');
        let auth_header = format!("Bot {}", self.cfg.bot_token);
        let ch_resp = self
            .client
            .get(format!("{base}/channels/{channel_id}"))
            .header("Authorization", &auth_header)
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("discord GET channel failed: {e}")))?;
        let ch_status = ch_resp.status();
        let ch_val: Value = ch_resp.json().await.unwrap_or_else(|_| json!({}));
        if !ch_status.is_success() {
            return Err(SeamError::Adapter(format!(
                "discord HTTP {} fetching channel `{channel_id}`: {ch_val}",
                ch_status.as_u16()
            )));
        }

        let mut out = Vec::new();
        if let Some(topic) = ch_val["topic"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            out.push(GroupAnnouncement {
                id: "channel_topic".to_string(),
                text: topic.to_string(),
                publish_ts: None,
            });
        }

        let pins_resp = self
            .client
            .get(format!("{base}/channels/{channel_id}/pins"))
            .header("Authorization", &auth_header)
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("discord GET pins failed: {e}")))?;
        let p_status = pins_resp.status();
        let p_val: Value = pins_resp.json().await.unwrap_or_else(|_| json!([]));
        if !p_status.is_success() {
            return Err(SeamError::Adapter(format!(
                "discord HTTP {} fetching channel `{channel_id}` pins: {p_val}",
                p_status.as_u16()
            )));
        }
        if let Some(arr) = p_val.as_array() {
            for pin in arr.iter().take(12) {
                let text = pin["content"].as_str().map(str::trim).unwrap_or("");
                if text.is_empty() {
                    continue;
                }
                let id = pin["id"]
                    .as_str()
                    .map(|s| format!("pin_{s}"))
                    .unwrap_or_else(|| "pin".to_string());
                let publish_ts = pin["timestamp"]
                    .as_str()
                    .and_then(|s| s.parse::<jiff::Timestamp>().ok())
                    .map(|t| t.as_millisecond());
                out.push(GroupAnnouncement {
                    id,
                    text: text.to_string(),
                    publish_ts,
                });
            }
        }
        Ok(out)
    }

    async fn fetch_attachment_bytes(
        &self,
        attachment: &AttachmentRef,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Option<(Option<String>, Vec<u8>)>, SeamError> {
        let Some(url) = attachment
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
        else {
            return Ok(None);
        };
        let fw = crate::harness::firewall::ScopeFirewall::default();
        let (mime_hdr, bytes) = crate::skills::web_read::fetch_public_bytes_sandboxed(
            &fw,
            url,
            max_bytes,
            Duration::from_secs(10),
            cancel,
        )
        .await
        .map_err(|e| SeamError::Adapter(e.to_string()))?;
        Ok(Some((
            mime_hdr.or_else(|| attachment.mime_type.clone()),
            bytes,
        )))
    }

    async fn set_typing(&self, channel_id: &str, _duration: Duration) -> Result<(), SeamError> {
        let base = self.cfg.api_base.trim_end_matches('/');
        let url = format!("{base}/channels/{channel_id}/typing");
        let _ = self
            .client
            .post(&url)
            .header("Authorization", format!("Bot {}", self.cfg.bot_token))
            .header("Content-Length", "0")
            .send()
            .await;
        Ok(())
    }

    fn parse_inbound(&self, raw: Value) -> Result<InboundEvent, SeamError> {
        let event_type = raw["t"].as_str().unwrap_or("MESSAGE_CREATE");
        let d = if raw.get("d").is_some_and(Value::is_object) {
            &raw["d"]
        } else {
            &raw
        };
        let now = now_ms();
        let bot_id = self.current_bot_user_id();

        match event_type {
            "MESSAGE_CREATE" => {
                let author = &d["author"];
                let actor_id = author["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        SeamError::Adapter("discord MESSAGE_CREATE missing author.id".into())
                    })?
                    .to_string();
                if author["bot"].as_bool() == Some(true)
                    || (!bot_id.is_empty() && actor_id == bot_id)
                {
                    return Err(SeamError::Adapter("ignored_event".into()));
                }
                let channel_id = d["channel_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        SeamError::Adapter("discord MESSAGE_CREATE missing channel_id".into())
                    })?
                    .to_string();
                let event_id = d["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("discord MESSAGE_CREATE missing id".into()))?
                    .to_string();
                let is_guild = d["guild_id"].as_str().is_some_and(|s| !s.is_empty());
                let scope = if is_guild {
                    ActiveScope::group("discord", &channel_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?
                } else {
                    self.cache_dm_channel_user(&channel_id, &actor_id);
                    ActiveScope::private("discord", &actor_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?
                };
                let trust_tier = if is_guild {
                    self.cfg.default_group_member_tier
                } else {
                    TrustTier::Unknown
                };
                let actor_name = d["member"]["nick"]
                    .as_str()
                    .or_else(|| author["global_name"].as_str())
                    .or_else(|| author["username"].as_str())
                    .unwrap_or(&actor_id)
                    .to_string();
                let content_raw = d["content"].as_str().unwrap_or("").trim();
                let text = (!content_raw.is_empty()).then(|| content_raw.to_string());
                let mentions_bot = self.text_mentions_bot(content_raw, d, &scope);

                let reply_to_event_id = d["message_reference"]["message_id"]
                    .as_str()
                    .map(str::to_string)
                    .or_else(|| d["referenced_message"]["id"].as_str().map(str::to_string));

                let reply_context = d.get("referenced_message").and_then(|rm| {
                    let target_id = rm["id"].as_str()?;
                    let r_author = &rm["author"];
                    let r_name = r_author["global_name"]
                        .as_str()
                        .or_else(|| r_author["username"].as_str())
                        .map(str::to_string);
                    let snippet = rm["content"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| compact_snippet(s, 220));
                    Some(ReplyContext {
                        target_event_id: target_id.to_string(),
                        author_id: r_author["id"].as_str().map(str::to_string),
                        author_name: r_name,
                        author_tier: None,
                        quote_text: None,
                        snippet,
                        is_external: false,
                        unavailable_or_recalled: false,
                        media: Vec::new(),
                    })
                });

                let mut attachments = Vec::new();
                if let Some(arr) = d["attachments"].as_array() {
                    for item in arr {
                        let ct = item["content_type"]
                            .as_str()
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let fname = item["filename"].as_str().map(str::to_string);
                        let kind = if ct.starts_with("image/") {
                            AttachmentKind::Image
                        } else if ct.starts_with("audio/") {
                            AttachmentKind::Voice
                        } else if ct.starts_with("video/") {
                            AttachmentKind::Video
                        } else {
                            AttachmentKind::File
                        };
                        let mut att = AttachmentRef::new(kind);
                        att.url = item["url"].as_str().map(str::to_string);
                        att.file_unique_id = item["id"].as_str().map(|id| format!("dc_att:{id}"));
                        att.mime_type = (!ct.is_empty()).then_some(ct);
                        att.file_name = fname;
                        att.file_size = item["size"].as_u64();
                        attachments.push(att);
                    }
                }
                if let Some(stickers) = d["sticker_items"].as_array() {
                    for stk in stickers {
                        let Some(sid) = stk["id"].as_str() else {
                            continue;
                        };
                        let format_type = stk["format_type"].as_u64().unwrap_or(1);
                        let mut att = AttachmentRef::new(AttachmentKind::Sticker);
                        att.file_unique_id = Some(format!("dc_stk:{sid}"));
                        att.summary = stk["name"].as_str().map(str::to_string);
                        att.is_animated = matches!(format_type, 2..=4);
                        if matches!(format_type, 1 | 2) {
                            att.url =
                                Some(format!("https://media.discordapp.net/stickers/{sid}.png"));
                            att.mime_type = Some("image/png".to_string());
                        } else if format_type == 4 {
                            att.url =
                                Some(format!("https://media.discordapp.net/stickers/{sid}.gif"));
                            att.mime_type = Some("image/gif".to_string());
                        }
                        attachments.push(att);
                    }
                }

                if text.is_none() && attachments.is_empty() {
                    return Err(SeamError::Adapter("ignored_event".into()));
                }

                Ok(InboundEvent {
                    event_id,
                    seq: None,
                    ts: now,
                    platform: "discord".to_string(),
                    scope,
                    channel_id,
                    actor_id,
                    actor_name,
                    trust_tier,
                    kind: InboundEventKind::Message,
                    text,
                    reply_to_event_id,
                    target_event_id: None,
                    mentions_bot,
                    attachments,
                    reply_context,
                    forward_context: None,
                    media_group_id: None,
                })
            }
            "MESSAGE_UPDATE" => {
                let Some(content_raw) = d["content"].as_str() else {
                    // Embed-only unfurl updates carry no `content` field; ignore cleanly.
                    return Err(SeamError::Adapter("ignored_event".into()));
                };
                let author = &d["author"];
                let actor_id = author["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                if author["bot"].as_bool() == Some(true)
                    || (!bot_id.is_empty() && actor_id == bot_id)
                {
                    return Err(SeamError::Adapter("ignored_event".into()));
                }
                let channel_id = d["channel_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                let target_id = d["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                let is_guild = d["guild_id"].as_str().is_some_and(|s| !s.is_empty());
                let scope = if is_guild {
                    ActiveScope::group("discord", &channel_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?
                } else {
                    self.cache_dm_channel_user(&channel_id, &actor_id);
                    ActiveScope::private("discord", &actor_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?
                };
                let actor_name = author["global_name"]
                    .as_str()
                    .or_else(|| author["username"].as_str())
                    .unwrap_or(&actor_id)
                    .to_string();
                let mentions_bot = self.text_mentions_bot(content_raw, d, &scope);
                Ok(InboundEvent {
                    event_id: format!("edit-{target_id}-{now}"),
                    seq: None,
                    ts: now,
                    platform: "discord".to_string(),
                    scope,
                    channel_id,
                    actor_id,
                    actor_name,
                    trust_tier: if is_guild {
                        self.cfg.default_group_member_tier
                    } else {
                        TrustTier::Unknown
                    },
                    kind: InboundEventKind::Edit,
                    text: Some(content_raw.trim().to_string()),
                    reply_to_event_id: None,
                    target_event_id: Some(target_id),
                    mentions_bot,
                    attachments: Vec::new(),
                    reply_context: None,
                    forward_context: None,
                    media_group_id: None,
                })
            }
            "MESSAGE_DELETE" => {
                let channel_id = d["channel_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                let target_id = d["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                let is_guild = d["guild_id"].as_str().is_some_and(|s| !s.is_empty());
                let (scope, actor_id) = if is_guild {
                    (
                        ActiveScope::group("discord", &channel_id)
                            .map_err(|e| SeamError::Adapter(e.to_string()))?,
                        "discord-gateway".to_string(),
                    )
                } else {
                    // DM `MESSAGE_DELETE` omits `author_id`; resolve exact `private/discord/<user_id>`
                    // from cached DM channel mapping (populated on inbound DM events or SQLite fallback).
                    let Some(user_id) = self.lookup_dm_channel_user(&channel_id) else {
                        return Err(SeamError::Adapter("ignored_event".into()));
                    };
                    let sc = ActiveScope::private("discord", &user_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?;
                    (sc, user_id)
                };
                // Platform-authenticated `MESSAGE_DELETE` is authoritative from Discord Gateway:
                // mark `TrustTier::Owner` so Owner-initiated DM in-flight turns/slow tasks (where
                // `ScopeFirewall` ceiling is `Owner`) and guild turns (ceiling `Trusted`) both cancel
                // and tombstone immediately.
                Ok(InboundEvent {
                    event_id: format!("del-{target_id}-{now}"),
                    seq: None,
                    ts: now,
                    platform: "discord".to_string(),
                    scope,
                    channel_id,
                    actor_id: actor_id.clone(),
                    actor_name: actor_id,
                    trust_tier: TrustTier::Owner,
                    kind: InboundEventKind::Recall,
                    text: None,
                    reply_to_event_id: None,
                    target_event_id: Some(target_id),
                    mentions_bot: false,
                    attachments: Vec::new(),
                    reply_context: None,
                    forward_context: None,
                    media_group_id: None,
                })
            }
            "MESSAGE_REACTION_ADD" => {
                let user_id = d["user_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                if !bot_id.is_empty() && user_id == bot_id {
                    return Err(SeamError::Adapter("ignored_event".into()));
                }
                let channel_id = d["channel_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                let target_id = d["message_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                let emoji = d["emoji"]["name"].as_str().unwrap_or("").trim().to_string();
                if emoji.is_empty() {
                    return Err(SeamError::Adapter("ignored_event".into()));
                }
                let is_guild = d["guild_id"].as_str().is_some_and(|s| !s.is_empty());
                let scope = if is_guild {
                    ActiveScope::group("discord", &channel_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?
                } else {
                    self.cache_dm_channel_user(&channel_id, &user_id);
                    ActiveScope::private("discord", &user_id)
                        .map_err(|e| SeamError::Adapter(e.to_string()))?
                };
                let actor_name = d["member"]["nick"]
                    .as_str()
                    .or_else(|| d["member"]["user"]["global_name"].as_str())
                    .or_else(|| d["member"]["user"]["username"].as_str())
                    .unwrap_or(&user_id)
                    .to_string();
                Ok(InboundEvent {
                    event_id: format!("react-{target_id}-{user_id}-{now}"),
                    seq: None,
                    ts: now,
                    platform: "discord".to_string(),
                    scope,
                    channel_id,
                    actor_id: user_id,
                    actor_name,
                    trust_tier: if is_guild {
                        self.cfg.default_group_member_tier
                    } else {
                        TrustTier::Unknown
                    },
                    kind: InboundEventKind::Reaction,
                    text: Some(emoji),
                    reply_to_event_id: None,
                    target_event_id: Some(target_id),
                    mentions_bot: false,
                    attachments: Vec::new(),
                    reply_context: None,
                    forward_context: None,
                    media_group_id: None,
                })
            }
            "GUILD_CREATE" | "GUILD_UPDATE" => {
                self.cache_guild_system_channel(d);
                Err(SeamError::Adapter("ignored_event".into()))
            }
            "GUILD_MEMBER_ADD" => {
                let user = &d["user"];
                let actor_id = user["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                if user["bot"].as_bool() == Some(true) || (!bot_id.is_empty() && actor_id == bot_id)
                {
                    return Err(SeamError::Adapter("ignored_event".into()));
                }
                let guild_id = d["guild_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SeamError::Adapter("ignored_event".into()))?
                    .to_string();
                // Discord Gateway `GUILD_MEMBER_ADD` never carries `system_channel_id`; resolve from
                // `GUILD_CREATE`/`GUILD_UPDATE` cache (never substitute `guild_id` as a `channel_id`!).
                let Some(channel_id) = d["system_channel_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| self.lookup_guild_system_channel(&guild_id))
                else {
                    return Err(SeamError::Adapter("ignored_event".into()));
                };
                let scope = ActiveScope::group("discord", &channel_id)
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                let actor_name = user["global_name"]
                    .as_str()
                    .or_else(|| user["username"].as_str())
                    .unwrap_or(&actor_id)
                    .to_string();
                Ok(InboundEvent {
                    event_id: format!("join-{guild_id}-{actor_id}-{now}"),
                    seq: None,
                    ts: now,
                    platform: "discord".to_string(),
                    scope,
                    channel_id,
                    actor_id,
                    actor_name: actor_name.clone(),
                    trust_tier: self.cfg.default_group_member_tier,
                    kind: InboundEventKind::MemberJoin,
                    text: Some(format!("[member joined: {actor_name}]")),
                    reply_to_event_id: None,
                    target_event_id: None,
                    mentions_bot: false,
                    attachments: Vec::new(),
                    reply_context: None,
                    forward_context: None,
                    media_group_id: None,
                })
            }
            _ => Err(SeamError::Adapter("ignored_event".into())),
        }
    }
}

/// RFC 3986 UTF-8 percent-encoding for Discord reaction URL path segments (zero external crate deps).
fn percent_encode_uri_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn discord_parses_guild_dm_edit_recall_reaction_member_join_and_stickers() {
        let mut cfg = DiscordConfig::new("fake-token".into());
        cfg.bot_user_id = "999000".into();
        let adapter = DiscordAdapter::new(cfg);

        // 1. Guild MESSAGE_CREATE with mention, reply, image attachment, and sticker_item
        let guild_msg = json!({
            "t": "MESSAGE_CREATE",
            "d": {
                "id": "m-101",
                "guild_id": "g-42",
                "channel_id": "ch-777",
                "content": "<@999000> 看看这张图",
                "author": { "id": "u-1", "username": "alice", "global_name": "爱丽丝" },
                "mentions": [{ "id": "999000" }],
                "message_reference": { "message_id": "m-100" },
                "referenced_message": {
                    "id": "m-100",
                    "content": "原消息内容",
                    "author": { "id": "u-2", "username": "bob" }
                },
                "attachments": [{
                    "id": "a-1",
                    "filename": "pic.png",
                    "content_type": "image/png",
                    "url": "https://cdn.discordapp.com/attachments/1/2/pic.png",
                    "size": 1234
                }],
                "sticker_items": [{
                    "id": "stk-55",
                    "name": "cat_thumbs_up",
                    "format_type": 1
                }]
            }
        });
        let ev = adapter.parse_inbound(guild_msg).unwrap();
        assert_eq!(ev.platform, "discord");
        assert_eq!(ev.scope.to_key(), "group/discord/ch-777");
        assert_eq!(ev.actor_id, "u-1");
        assert_eq!(ev.actor_name, "爱丽丝");
        assert_eq!(ev.trust_tier, TrustTier::Member);
        assert!(ev.mentions_bot);
        assert_eq!(ev.reply_to_event_id.as_deref(), Some("m-100"));
        assert_eq!(ev.attachments.len(), 2);
        assert_eq!(ev.attachments[0].kind, AttachmentKind::Image);
        assert_eq!(ev.attachments[1].kind, AttachmentKind::Sticker);
        assert_eq!(
            ev.attachments[1].file_unique_id.as_deref(),
            Some("dc_stk:stk-55")
        );

        // 2. DM MESSAGE_CREATE defaults to Unknown (ScopeFirewall upgrades Owner/Trusted)
        let dm_msg = json!({
            "t": "MESSAGE_CREATE",
            "d": {
                "id": "dm-1",
                "channel_id": "dm-ch-9",
                "content": "hello",
                "author": { "id": "u-owner", "username": "boss" }
            }
        });
        let dm_ev = adapter.parse_inbound(dm_msg).unwrap();
        assert_eq!(dm_ev.scope.to_key(), "private/discord/u-owner");
        assert_eq!(dm_ev.channel_id, "dm-ch-9");
        assert_eq!(dm_ev.trust_tier, TrustTier::Unknown);

        // 3. Self / bot messages are ignored
        let self_msg = json!({
            "t": "MESSAGE_CREATE",
            "d": {
                "id": "m-self",
                "guild_id": "g-42",
                "channel_id": "ch-777",
                "content": "hi",
                "author": { "id": "999000", "username": "martin", "bot": true }
            }
        });
        assert!(adapter.parse_inbound(self_msg).is_err());

        // 4. MESSAGE_UPDATE -> Edit
        let edit_ev = adapter
            .parse_inbound(json!({
                "t": "MESSAGE_UPDATE",
                "d": {
                    "id": "m-101",
                    "guild_id": "g-42",
                    "channel_id": "ch-777",
                    "content": "改一下 <@999000>",
                    "author": { "id": "u-1", "username": "alice" }
                }
            }))
            .unwrap();
        assert_eq!(edit_ev.kind, InboundEventKind::Edit);
        assert_eq!(edit_ev.target_event_id.as_deref(), Some("m-101"));
        assert!(edit_ev.mentions_bot);

        // 5. MESSAGE_DELETE -> Recall (both Guild and cached DM resolve exact scope + Owner tier!)
        let del_ev = adapter
            .parse_inbound(json!({
                "t": "MESSAGE_DELETE",
                "d": { "id": "m-101", "guild_id": "g-42", "channel_id": "ch-777" }
            }))
            .unwrap();
        assert_eq!(del_ev.kind, InboundEventKind::Recall);
        assert_eq!(del_ev.scope.to_key(), "group/discord/ch-777");
        assert_eq!(del_ev.trust_tier, TrustTier::Owner);
        assert_eq!(del_ev.target_event_id.as_deref(), Some("m-101"));

        // DM MESSAGE_DELETE must resolve `private/discord/u-owner` (matching DM MESSAGE_CREATE!), NOT `dm-ch-9`!
        let dm_del_ev = adapter
            .parse_inbound(json!({
                "t": "MESSAGE_DELETE",
                "d": { "id": "dm-1", "channel_id": "dm-ch-9" }
            }))
            .unwrap();
        assert_eq!(dm_del_ev.kind, InboundEventKind::Recall);
        assert_eq!(dm_del_ev.scope.to_key(), "private/discord/u-owner");
        assert_eq!(dm_del_ev.actor_id, "u-owner");
        assert_eq!(dm_del_ev.trust_tier, TrustTier::Owner);
        assert_eq!(dm_del_ev.target_event_id.as_deref(), Some("dm-1"));

        // Unmapped DM MESSAGE_DELETE (cold cache) must NOT fabricate `private/discord/<channel_id>`
        assert!(
            adapter
                .parse_inbound(json!({
                    "t": "MESSAGE_DELETE",
                    "d": { "id": "dm-99", "channel_id": "dm-unknown" }
                }))
                .is_err()
        );

        // 6. MESSAGE_REACTION_ADD -> Reaction
        let react_ev = adapter
            .parse_inbound(json!({
                "t": "MESSAGE_REACTION_ADD",
                "d": {
                    "user_id": "u-2",
                    "channel_id": "ch-777",
                    "message_id": "m-101",
                    "guild_id": "g-42",
                    "emoji": { "name": "😂" }
                }
            }))
            .unwrap();
        assert_eq!(react_ev.kind, InboundEventKind::Reaction);
        assert_eq!(react_ev.text.as_deref(), Some("😂"));

        // 7. GUILD_CREATE caches system_channel_id; real GUILD_MEMBER_ADD (without system_channel_id) uses it!
        //    Guild without system_channel_id ignores GUILD_MEMBER_ADD instead of substituting guild_id.
        assert!(
            adapter
                .parse_inbound(json!({
                    "t": "GUILD_MEMBER_ADD",
                    "d": {
                        "guild_id": "g-no-sys",
                        "user": { "id": "u-new", "username": "newbie", "global_name": "小新" }
                    }
                }))
                .is_err()
        );
        let _ = adapter.parse_inbound(json!({
            "t": "GUILD_CREATE",
            "d": { "id": "g-42", "system_channel_id": "ch-777" }
        }));
        let join_ev = adapter
            .parse_inbound(json!({
                "t": "GUILD_MEMBER_ADD",
                "d": {
                    "guild_id": "g-42",
                    "user": { "id": "u-new", "username": "newbie", "global_name": "小新" }
                }
            }))
            .unwrap();
        assert_eq!(join_ev.kind, InboundEventKind::MemberJoin);
        assert_eq!(join_ev.channel_id, "ch-777");
        assert_eq!(join_ev.scope.to_key(), "group/discord/ch-777");
        assert!(join_ev.text.as_deref().unwrap_or("").contains("小新"));

        // 8. Percent-encoding for emoji reaction URLs
        assert_eq!(percent_encode_uri_component("👍"), "%F0%9F%91%8D");
    }

    #[tokio::test]
    async fn discord_send_text_reaction_and_confined_sticker_work() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_bodies = Arc::new(Mutex::new(Vec::<String>::new()));
        let cap_srv = Arc::clone(&captured);
        let cap_body_srv = Arc::clone(&captured_bodies);

        let srv = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("").to_string();
                let body_part = req.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
                cap_srv.lock().unwrap().push(first_line.clone());
                cap_body_srv.lock().unwrap().push(body_part);
                let resp = if first_line.starts_with("PUT ") {
                    "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n".to_string()
                } else {
                    let body = r#"{"id":"dc-msg-999"}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    )
                };
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let tmp =
            std::env::temp_dir().join(format!("just-martin-dc-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let png_bytes = {
            let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([20, 120, 220, 255]));
            let mut out = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgba8(img)
                .write_to(&mut out, image::ImageFormat::Png)
                .unwrap();
            out.into_inner()
        };
        let ok_path = tmp.join("ok.png");
        std::fs::write(&ok_path, &png_bytes).unwrap();

        let mut cfg = DiscordConfig::new("secret-bot-token".into());
        cfg.api_base = format!("http://{addr}/api/v10");
        cfg.stickers_root = tmp.clone();
        let adapter = DiscordAdapter::new(cfg);
        let scope = ActiveScope::group("discord", "ch-1").unwrap();

        // 1. Text send with structured MentionTarget + mass-ping sealing
        let r1 = adapter
            .send_with_receipt(OutboundAction::Text {
                scope: scope.clone(),
                channel_id: "ch-1".into(),
                text: "@everyone hello discord".into(),
                reply_to_event_id: Some("m-1".into()),
                typing_delay_ms: None,
                mentions: vec![
                    crate::core::types::MentionTarget {
                        actor_id: "123456789012345678".into(),
                        display_name: Some("Alice".into()),
                    },
                    crate::core::types::MentionTarget {
                        actor_id: "everyone".into(),
                        display_name: None,
                    },
                ],
            })
            .await
            .unwrap();
        assert_eq!(r1.message_id.as_deref(), Some("dc-msg-999"));

        // 2. Reaction PUT
        adapter
            .send_with_receipt(OutboundAction::Reaction {
                scope: scope.clone(),
                channel_id: "ch-1".into(),
                target_event_id: "m-1".into(),
                emoji: "👍".into(),
            })
            .await
            .unwrap();

        // 3. Confined Sticker multipart upload
        let r3 = adapter
            .send_with_receipt(OutboundAction::Sticker {
                scope: scope.clone(),
                channel_id: "ch-1".into(),
                sticker_scope: "group/discord/ch-1".into(),
                phash: "p1".into(),
                file_path: ok_path.to_string_lossy().into_owned(),
                media_kind: "photo".into(),
                mime_type: "image/png".into(),
                is_animated: false,
                platform_ref: None,
                vibe_label: Some("thumbs_up".into()),
                reply_to_event_id: Some("m-1".into()),
                message_thread_id: None,
                topic_anchor_event_id: None,
                delay_before_ms: None,
            })
            .await
            .unwrap();
        assert_eq!(r3.message_id.as_deref(), Some("dc-msg-999"));

        // 4. Path-traversal, cross-group, and group-to-DM stickers MUST fail closed before any HTTP request
        assert!(
            adapter
                .send_with_receipt(OutboundAction::Sticker {
                    scope: scope.clone(),
                    channel_id: "ch-1".into(),
                    sticker_scope: "group/discord/ch-1".into(),
                    phash: "p2".into(),
                    file_path: "../../../etc/passwd".into(),
                    media_kind: "photo".into(),
                    mime_type: "image/png".into(),
                    is_animated: false,
                    platform_ref: None,
                    vibe_label: None,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    topic_anchor_event_id: None,
                    delay_before_ms: None,
                })
                .await
                .is_err()
        );
        assert!(
            adapter
                .send_with_receipt(OutboundAction::Sticker {
                    scope,
                    channel_id: "ch-1".into(),
                    sticker_scope: "group/discord/other-ch".into(),
                    phash: "p3".into(),
                    file_path: ok_path.to_string_lossy().into_owned(),
                    media_kind: "photo".into(),
                    mime_type: "image/png".into(),
                    is_animated: false,
                    platform_ref: None,
                    vibe_label: None,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    topic_anchor_event_id: None,
                    delay_before_ms: None,
                })
                .await
                .is_err()
        );
        let dm_scope = ActiveScope::private("discord", "u-1").unwrap();
        assert!(
            adapter
                .send_with_receipt(OutboundAction::Sticker {
                    scope: dm_scope,
                    channel_id: "dm-1".into(),
                    sticker_scope: "group/discord/ch-1".into(),
                    phash: "p4".into(),
                    file_path: ok_path.to_string_lossy().into_owned(),
                    media_kind: "photo".into(),
                    mime_type: "image/png".into(),
                    is_animated: false,
                    platform_ref: None,
                    vibe_label: None,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    topic_anchor_event_id: None,
                    delay_before_ms: None,
                })
                .await
                .is_err()
        );

        srv.await.unwrap();
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert!(reqs[0].starts_with("POST /api/v10/channels/ch-1/messages"));
        let body0: Value = serde_json::from_str(&captured_bodies.lock().unwrap()[0]).unwrap();
        assert_eq!(
            body0["content"].as_str(),
            Some("<@123456789012345678> @everyone hello discord")
        );
        assert_eq!(body0["allowed_mentions"]["parse"], json!([]));
        assert_eq!(
            body0["allowed_mentions"]["users"],
            json!(["123456789012345678"])
        );
        assert_eq!(body0["allowed_mentions"]["replied_user"], json!(true));
        assert!(
            reqs[1]
                .starts_with("PUT /api/v10/channels/ch-1/messages/m-1/reactions/%F0%9F%91%8D/@me")
        );
        assert!(reqs[2].starts_with("POST /api/v10/channels/ch-1/messages"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn discord_scope_sync_fetches_roster_pins_and_handles_403_gracefully() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            for idx in 0..6 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                let (status, body) = if first_line.contains("/guilds/g-1/members") {
                    if idx >= 4 {
                        (
                            "403 Forbidden",
                            json!({"message": "Missing Access"}).to_string(),
                        )
                    } else {
                        (
                            "200 OK",
                            json!([
                                { "nick": "开发小王", "user": { "id": "111", "username": "wang", "global_name": "老王", "bot": false } },
                                { "nick": null, "user": { "id": "999", "username": "bot", "bot": true } }
                            ])
                            .to_string(),
                        )
                    }
                } else if first_line.contains("/channels/ch-1/pins") {
                    (
                        "200 OK",
                        json!([
                            { "id": "p-9", "content": "周末维护公告", "timestamp": "2026-01-01T12:00:00Z" }
                        ])
                        .to_string(),
                    )
                } else {
                    (
                        "200 OK",
                        json!({ "id": "ch-1", "guild_id": "g-1", "topic": "Rust 频道规则" })
                            .to_string(),
                    )
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let mut cfg = DiscordConfig::new("secret-bot-token".into());
        cfg.api_base = format!("http://{addr}/api/v10");
        let adapter = DiscordAdapter::new(cfg);

        // 1. Roster fetch (2 calls: channel + guild members)
        let roster = adapter.fetch_group_roster("ch-1").await.unwrap();
        assert_eq!(roster.len(), 1);
        assert_eq!(roster[0].actor_id, "111");
        assert_eq!(roster[0].card.as_deref(), Some("开发小王"));

        // 2. Announcements fetch (2 calls: channel topic + pins)
        let notices = adapter.fetch_group_announcements("ch-1").await.unwrap();
        assert_eq!(notices.len(), 2);
        assert_eq!(notices[0].id, "channel_topic");
        assert_eq!(notices[1].id, "pin_p-9");
        assert_eq!(notices[1].publish_ts, Some(1_767_268_800_000));

        // 3. 403 Missing GUILD_MEMBERS intent degrades gracefully to empty roster (2 calls)
        let empty_403 = adapter.fetch_group_roster("ch-1").await.unwrap();
        assert!(empty_403.is_empty());

        srv.await.unwrap();
    }
}
