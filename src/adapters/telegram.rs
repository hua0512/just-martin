//! Production Telegram Bot API Adapter (`AdapterSeam` + resilient `getUpdates` long-polling loop).
//! Uses pure HTTPS via `reqwest` (`rustls-tls`) with zero external dependencies.

use crate::config::ContentLimits;
use crate::core::seams::{AdapterSeam, AsrInput, AsrSeam, SeamError, SendReceipt};
use crate::core::types::{
    ActiveScope, AttachmentKind, AttachmentRef, ForwardContext, GroupAnnouncement,
    GroupRosterMember, InboundEvent, InboundEventKind, MentionTarget, OutboundAction, ReplyContext,
    TrustTier,
};
use crate::harness::firewall::{ScopeFirewall, compact_snippet};
use crate::memory::store::ReplyLookup;
use crate::persona::PersonaRegistry;
use crate::runtime::RuntimeHandle;
use crate::skills::asr::OpenAiAudioTranscribeAsr;
use crate::skills::cron::is_valid_mention_actor_id;
use crate::skills::web_read::{
    MAX_AUDIO_BYTES, MAX_AUDIO_DURATION_SECS, MAX_IMAGE_BYTES, SttConfig, encode_base64,
    sniff_image_mime,
};
use crate::stickers::hash::{convert_image_bytes_to_png, read_confined_sticker_bytes};
use async_trait::async_trait;
use futures_util::future::join_all;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

/// Telegram Bot API `getFile` hard cap on public `api.telegram.org` (20 MiB).
const TELEGRAM_GET_FILE_MAX_BYTES: u64 = 20 * 1024 * 1024;
const MAX_CONCURRENT_TG_HYDRATIONS: usize = 8;

#[derive(Clone)]
pub struct TelegramConfig {
    pub bot_token: String,
    pub bot_username: String,
    pub api_base: String,
    pub aliases: Vec<String>,
    pub default_group_member_tier: TrustTier,
    pub stt: Option<SttConfig>,
    pub asr: Option<Arc<dyn AsrSeam>>,
    pub stickers_root: PathBuf,
    pub content_limits: ContentLimits,
}

impl std::fmt::Debug for TelegramConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TelegramConfig")
            .field("bot_username", &self.bot_username)
            .field("api_base", &self.api_base)
            .field("aliases", &self.aliases)
            .field("default_group_member_tier", &self.default_group_member_tier)
            .field("asr", &self.asr.as_ref().map(|a| a.provider_id()))
            .field("content_limits", &self.content_limits)
            .finish()
    }
}

impl TelegramConfig {
    pub fn new(bot_token: String, bot_username: String) -> Self {
        Self {
            bot_token,
            // Normalize optional leading `@` (e.g. `@MartinBot` -> `MartinBot`)
            bot_username: bot_username.trim().trim_start_matches('@').to_string(),
            api_base: "https://api.telegram.org".to_string(),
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

type ForumTopicKey = (String, String);
type ForumTopicCache = (VecDeque<ForumTopicKey>, HashMap<ForumTopicKey, i64>);

pub struct TelegramAdapter {
    client: reqwest::Client,
    cfg: TelegramConfig,
    /// Optional hot-reloading persona registry used to resolve per-scope `ContentLimits` overrides.
    persona: Option<Arc<PersonaRegistry>>,
    /// Bounded FIFO `(channel_id, message_id) -> message_thread_id` cache for Forum Supergroup topics.
    recent_forum_topics: Mutex<ForumTopicCache>,
}

impl TelegramAdapter {
    pub fn new(cfg: TelegramConfig) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(40))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            client,
            cfg,
            persona: None,
            recent_forum_topics: Mutex::new((VecDeque::new(), HashMap::new())),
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

    fn record_forum_topic(&self, channel_id: &str, event_id: &str, thread_id: i64) {
        let mut guard = self
            .recent_forum_topics
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (order, map) = &mut *guard;
        let key = (channel_id.to_string(), event_id.to_string());
        if !map.contains_key(&key) {
            while map.len() >= 2_048 {
                let Some(oldest) = order.pop_front() else {
                    break;
                };
                map.remove(&oldest);
            }
            order.push_back(key.clone());
        }
        map.insert(key, thread_id);
    }

    fn lookup_forum_topic(&self, channel_id: &str, event_id: Option<&str>) -> Option<i64> {
        let eid = event_id?;
        self.recent_forum_topics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .get(&(channel_id.to_string(), eid.to_string()))
            .copied()
    }

    fn endpoint(&self, method: &str) -> String {
        format!(
            "{}/bot{}/{method}",
            self.cfg.api_base.trim_end_matches('/'),
            self.cfg.bot_token
        )
    }

    async fn build_safe_media_client(
        &self,
        firewall: &ScopeFirewall,
        raw_url: &str,
    ) -> Result<(reqwest::Client, reqwest::Url), SeamError> {
        let parsed = reqwest::Url::parse(raw_url)
            .map_err(|e| SeamError::Adapter(format!("invalid Telegram URL: {e}")))?;
        let base_parsed = reqwest::Url::parse(&self.cfg.api_base)
            .map_err(|e| SeamError::Adapter(format!("invalid Telegram api_base: {e}")))?;
        let is_explicit_loopback_base = base_parsed.host_str().is_some_and(|h| {
            h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1" || h == "[::1]"
        }) && parsed.scheme() == base_parsed.scheme()
            && parsed.host_str() == base_parsed.host_str()
            && parsed.port_or_known_default() == base_parsed.port_or_known_default();

        if is_explicit_loopback_base {
            // Allow explicitly configured local test servers while STILL forbidding redirects & proxies!
            let client = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(10))
                .build()
                .map_err(|e| SeamError::Adapter(e.to_string()))?;
            Ok((client, parsed))
        } else {
            let resolved = firewall
                .assert_url_safe(raw_url)
                .await
                .map_err(|e| SeamError::Adapter(e.to_string()))?;
            let client = firewall
                .build_pinned_http_client(&resolved)
                .map_err(|e| SeamError::Adapter(e.to_string()))?;
            Ok((client, resolved.url))
        }
    }

    /// Downloads raw bytes of a Telegram `file_id` via `getFile` + `/file/bot<token>/<file_path>`
    /// using the System-0 IP-pinned, redirect-disabled, no-proxy client with a strict `max_bytes` cap.
    async fn download_telegram_file_bytes(
        &self,
        firewall: &ScopeFirewall,
        file_id: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Option<(String, Vec<u8>)>, SeamError> {
        let fut = async {
            let get_file_url = self.endpoint("getFile");
            let (meta_client, meta_url) = self
                .build_safe_media_client(firewall, &get_file_url)
                .await?;
            let resp = meta_client
                .post(meta_url)
                .json(&serde_json::json!({ "file_id": file_id }))
                .send()
                .await
                .map_err(|e| SeamError::Adapter(e.to_string()))?;
            if resp.status().is_redirection() || !resp.status().is_success() {
                return Ok(None);
            }
            let json: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| SeamError::Adapter(e.to_string()))?;
            if let Some(sz) = json["result"]["file_size"].as_u64()
                && (sz > TELEGRAM_GET_FILE_MAX_BYTES || sz as usize > max_bytes)
            {
                return Ok(None);
            }
            let Some(file_path) = json["result"]["file_path"].as_str() else {
                return Ok(None);
            };
            if !is_safe_telegram_file_path(file_path) {
                return Ok(None);
            }
            let file_url = format!(
                "{}/file/bot{}/{}",
                self.cfg.api_base.trim_end_matches('/'),
                self.cfg.bot_token,
                file_path
            );
            let (file_client, pinned_file_url) =
                self.build_safe_media_client(firewall, &file_url).await?;
            let mut file_resp = file_client
                .get(pinned_file_url)
                .send()
                .await
                .map_err(|e| SeamError::Adapter(e.to_string()))?;
            if file_resp.status().is_redirection() || !file_resp.status().is_success() {
                return Ok(None);
            }
            let mut buf = Vec::new();
            while let Some(chunk) = file_resp
                .chunk()
                .await
                .map_err(|e| SeamError::Adapter(e.to_string()))?
            {
                if buf.len().saturating_add(chunk.len()) > max_bytes {
                    return Ok(None);
                }
                buf.extend_from_slice(&chunk);
            }
            if buf.is_empty() {
                return Ok(None);
            }
            Ok(Some((file_path.to_string(), buf)))
        };

        tokio::select! {
            _ = cancel.cancelled() => Err(SeamError::Cancelled),
            res = tokio::time::timeout(Duration::from_secs(12), fut) => match res {
                Ok(inner) => inner,
                Err(_) => Ok(None),
            }
        }
    }

    /// Resolves a Telegram image/thumbnail `file_id` via `getFile` + `/file/bot<token>/<file_path>`
    /// using the System-0 IP-pinned, redirect-disabled, no-proxy HTTP client with a `<= 4 MiB` cap
    /// and magic-byte verification, returning `data:<mime>;base64,...` without leaking bot tokens.
    pub async fn resolve_file_to_data_uri(
        &self,
        firewall: &ScopeFirewall,
        file_id: &str,
        fallback_mime: &str,
        cancel: CancellationToken,
    ) -> Result<Option<(String, String)>, SeamError> {
        self.resolve_file_to_data_uri_bounded(
            firewall,
            file_id,
            fallback_mime,
            MAX_IMAGE_BYTES,
            cancel,
        )
        .await
    }

    async fn resolve_file_to_data_uri_bounded(
        &self,
        firewall: &ScopeFirewall,
        file_id: &str,
        fallback_mime: &str,
        max_image_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Option<(String, String)>, SeamError> {
        let Some((file_path, buf)) = self
            .download_telegram_file_bytes(firewall, file_id, max_image_bytes, cancel)
            .await?
        else {
            return Ok(None);
        };
        let Some(sniffed) = sniff_image_mime(&buf) else {
            tracing::debug!(
                file_path = %file_path,
                fallback_mime,
                "dropping Telegram attachment with non-image magic bytes"
            );
            return Ok(None);
        };
        Ok(Some((
            sniffed.to_string(),
            format!("data:{sniffed};base64,{}", encode_base64(&buf)),
        )))
    }

    async fn hydrate_attachment(
        &self,
        att: &mut AttachmentRef,
        firewall: &ScopeFirewall,
        max_image_bytes: usize,
        cancel: &CancellationToken,
    ) {
        if att
            .file_size
            .is_some_and(|s| s > TELEGRAM_GET_FILE_MAX_BYTES)
        {
            return;
        }
        // 1. Static images & static stickers -> hydrate into verified data URI
        if att.url.is_none()
            && matches!(att.kind, AttachmentKind::Image | AttachmentKind::Sticker)
            && !att.is_animated
            && att.file_size.is_none_or(|s| s as usize <= max_image_bytes)
            && let Some(fid) = att.local_path.as_deref()
        {
            let fallback_mime = att.mime_type.as_deref().unwrap_or("image/jpeg");
            if let Ok(Some((mime, data_uri))) = self
                .resolve_file_to_data_uri_bounded(
                    firewall,
                    fid,
                    fallback_mime,
                    max_image_bytes,
                    cancel.clone(),
                )
                .await
            {
                att.mime_type = Some(mime);
                att.url = Some(data_uri);
            }
        }
        // 2. Lightweight static preview thumbnail for video / video_note / animation / animated sticker
        if let Some(thumb_fid) = att.thumbnail_url.clone()
            && !thumb_fid.starts_with("data:")
            && !thumb_fid.starts_with("http://")
            && !thumb_fid.starts_with("https://")
        {
            match self
                .resolve_file_to_data_uri_bounded(
                    firewall,
                    &thumb_fid,
                    "image/jpeg",
                    max_image_bytes,
                    cancel.clone(),
                )
                .await
            {
                Ok(Some((_, data_uri))) => att.thumbnail_url = Some(data_uri),
                _ => att.thumbnail_url = None,
            }
        }
        // 3. Optional pluggable ASR (`AsrSeam` fallback chain) for voice notes and short audio clips (fail-soft!)
        if let Some(asr) = self.cfg.effective_asr()
            && matches!(att.kind, AttachmentKind::Voice | AttachmentKind::Audio)
            && att.summary.is_none()
            && att
                .duration_secs
                .is_none_or(|d| d <= MAX_AUDIO_DURATION_SECS)
            && att.file_size.is_none_or(|s| s as usize <= MAX_AUDIO_BYTES)
            && let Some(fid) = att.local_path.as_deref()
            && let Ok(Some((file_path, bytes))) = self
                .download_telegram_file_bytes(firewall, fid, MAX_AUDIO_BYTES, cancel.clone())
                .await
        {
            let fname = att
                .file_name
                .as_deref()
                .or_else(|| file_path.rsplit('/').next())
                .unwrap_or("voice.ogg")
                .to_string();
            let mime = att.mime_type.as_deref().unwrap_or("audio/ogg").to_string();
            match asr
                .transcribe(AsrInput {
                    bytes,
                    filename: fname,
                    mime_type: mime,
                    language_hint: None,
                    prompt_hint: None,
                    cancel: cancel.clone(),
                })
                .await
            {
                Ok(out) => att.summary = Some(out.render_summary()),
                Err(err) => {
                    tracing::debug!(error = %err, "Telegram audio ASR failed; keeping placeholder");
                }
            }
        }
    }

    /// Runs a resilient Telegram `getUpdates` long-polling loop pushing parsed events into `handle`.
    pub async fn run_polling_loop(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) {
        let mut offset: i64 = 0;
        let mut backoff_secs: u64 = 1;

        tracing::info!(
            bot_username = %self.cfg.bot_username,
            "starting Telegram long-polling adapter"
        );

        loop {
            if shutdown.is_cancelled() {
                break;
            }

            let req = self
                .client
                .post(self.endpoint("getUpdates"))
                .json(&serde_json::json!({
                    "offset": offset,
                    "timeout": 25,
                    "allowed_updates": ["message", "edited_message", "message_reaction"],
                }));

            let resp_res = tokio::select! {
                _ = shutdown.cancelled() => break,
                r = req.send() => r,
            };

            match resp_res {
                Ok(resp) if resp.status().is_success() => {
                    backoff_secs = 1;
                    match resp.json::<serde_json::Value>().await {
                        Ok(body) => {
                            if let Some(updates) = body["result"].as_array() {
                                let mut parsed_batch = Vec::with_capacity(updates.len());
                                for upd in updates {
                                    if let Some(uid) = upd["update_id"].as_i64() {
                                        offset = offset.max(uid + 1);
                                    }
                                    let secondary_alias = extract_telegram_secondary_alias(upd);
                                    match self.parse_inbound(upd.clone()) {
                                        Ok(ev) => {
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
                                            parsed_batch.push(ev);
                                        }
                                        Err(e) => {
                                            tracing::debug!(error = %e, "skipping Telegram update");
                                        }
                                    }
                                }
                                // Hydrate all eligible updates in this poll batch CONCURRENTLY before
                                // ingesting in original order so 4-photo `media_group_id` albums finish
                                // downloading together and never get split across debounce frames!
                                let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_TG_HYDRATIONS));
                                let hydrated = join_all(parsed_batch.into_iter().map(|mut ev| {
                                    let adapter_c = Arc::clone(&self);
                                    let handle_c = handle.clone();
                                    let sem_c = Arc::clone(&sem);
                                    let shutdown_c = shutdown.clone();
                                    async move {
                                        // Enforce local recall tombstone on quoted replies BEFORE hydrating any media!
                                        if let Some(rid) = ev.reply_to_event_id.clone()
                                            && let Some(ReplyLookup::Recalled) = handle_c
                                                .lookup_reply_target(ev.scope.clone(), rid.clone())
                                                .await
                                        {
                                            ev.reply_context = Some(ReplyContext {
                                                target_event_id: rid,
                                                unavailable_or_recalled: true,
                                                ..Default::default()
                                            });
                                        }
                                        // Hydrate Telegram `file_id` media & optional ASR ONLY for `>= Member`
                                        // non-automatic-forward messages!
                                        let should_hydrate = ev.kind == InboundEventKind::Message
                                            && !ev.is_automatic_forward()
                                            && handle_c.resolve_effective_tier(&ev)
                                                >= TrustTier::Member
                                            && (!ev.attachments.is_empty()
                                                || ev.reply_context.as_ref().is_some_and(|rc| {
                                                    !rc.unavailable_or_recalled
                                                        && !rc.media.is_empty()
                                                }));
                                        if should_hydrate && let Ok(_permit) = sem_c.acquire().await
                                        {
                                            let limits =
                                                adapter_c.effective_limits_for_scope(&ev.scope);
                                            let mut visual_count = 0_usize;
                                            let mut audio_count = 0_usize;
                                            for att in &mut ev.attachments {
                                                let is_audio = matches!(
                                                    att.kind,
                                                    AttachmentKind::Voice | AttachmentKind::Audio
                                                );
                                                if is_audio {
                                                    if audio_count >= 2 {
                                                        continue;
                                                    }
                                                    audio_count += 1;
                                                } else {
                                                    if visual_count >= limits.vision_max_images {
                                                        continue;
                                                    }
                                                    visual_count += 1;
                                                }
                                                // L0 Zero-Download check BEFORE calling `getFile`!
                                                if matches!(
                                                    att.kind,
                                                    AttachmentKind::Sticker
                                                        | AttachmentKind::Image
                                                        | AttachmentKind::Animation
                                                ) && let Some(uid) = att
                                                    .file_unique_id
                                                    .as_deref()
                                                    .map(str::trim)
                                                    .filter(|s| !s.is_empty())
                                                    && let Some(hint) = handle_c
                                                        .lookup_l0_media_hint(
                                                            ev.scope.clone(),
                                                            uid.to_string(),
                                                        )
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
                                                adapter_c
                                                    .hydrate_attachment(
                                                        att,
                                                        handle_c.firewall(),
                                                        limits.vision_max_image_bytes,
                                                        &shutdown_c,
                                                    )
                                                    .await;
                                            }
                                            if let Some(rc) = ev.reply_context.as_mut()
                                                && !rc.unavailable_or_recalled
                                            {
                                                let mut reply_visual = 0_usize;
                                                let mut reply_audio = 0_usize;
                                                for att in &mut rc.media {
                                                    let is_audio = matches!(
                                                        att.kind,
                                                        AttachmentKind::Voice
                                                            | AttachmentKind::Audio
                                                    );
                                                    if is_audio {
                                                        if reply_audio >= 2 {
                                                            continue;
                                                        }
                                                        reply_audio += 1;
                                                    } else {
                                                        if reply_visual >= limits.vision_max_images
                                                        {
                                                            continue;
                                                        }
                                                        reply_visual += 1;
                                                    }
                                                    if matches!(
                                                        att.kind,
                                                        AttachmentKind::Sticker
                                                            | AttachmentKind::Image
                                                            | AttachmentKind::Animation
                                                    ) && let Some(uid) = att
                                                        .file_unique_id
                                                        .as_deref()
                                                        .map(str::trim)
                                                        .filter(|s| !s.is_empty())
                                                        && let Some(hint) = handle_c
                                                            .lookup_l0_media_hint(
                                                                ev.scope.clone(),
                                                                uid.to_string(),
                                                            )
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
                                                    adapter_c
                                                        .hydrate_attachment(
                                                            att,
                                                            handle_c.firewall(),
                                                            limits.vision_max_image_bytes,
                                                            &shutdown_c,
                                                        )
                                                        .await;
                                                }
                                            }
                                        }
                                        ev
                                    }
                                }))
                                .await;
                                for ev in hydrated {
                                    handle.ingest(ev);
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "failed to parse Telegram getUpdates JSON");
                        }
                    }
                }
                Ok(resp) => {
                    tracing::warn!(status = %resp.status(), backoff_secs, "Telegram getUpdates HTTP error");
                    sleep_or_cancel(Duration::from_secs(backoff_secs), &shutdown).await;
                    backoff_secs = (backoff_secs * 2).min(30);
                }
                Err(e) => {
                    tracing::warn!(error = %e, backoff_secs, "Telegram getUpdates network error");
                    sleep_or_cancel(Duration::from_secs(backoff_secs), &shutdown).await;
                    backoff_secs = (backoff_secs * 2).min(30);
                }
            }
        }
    }
}

#[async_trait]
impl AdapterSeam for TelegramAdapter {
    fn platform(&self) -> &str {
        "telegram"
    }

    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        Ok(self.send_with_receipt(action).await?.message_id)
    }

    async fn send_with_receipt(&self, action: OutboundAction) -> Result<SendReceipt, SeamError> {
        match action {
            OutboundAction::Text {
                channel_id,
                text,
                reply_to_event_id,
                mentions,
                ..
            } => {
                let (rendered_text, entities) = build_telegram_text_and_entities(&text, &mentions);
                let mut payload = serde_json::json!({
                    "chat_id": parse_tg_id(&channel_id),
                    "text": rendered_text,
                });
                if !entities.is_empty() {
                    payload["entities"] = serde_json::Value::Array(entities);
                }
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .and_then(|s| s.parse::<i64>().ok())
                {
                    payload["reply_parameters"] = serde_json::json!({ "message_id": rid });
                }
                let resp = self
                    .client
                    .post(self.endpoint("sendMessage"))
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram sendMessage HTTP {}",
                        resp.status()
                    )));
                }
                let json: serde_json::Value = resp
                    .json()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                let sent_id = json["result"]["message_id"]
                    .as_i64()
                    .map(|id| id.to_string());
                Ok(SendReceipt {
                    message_id: sent_id,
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
                let msg_id = target_event_id.parse::<i64>().map_err(|_| {
                    SeamError::Adapter(format!("invalid Telegram message_id `{target_event_id}`"))
                })?;
                let payload = serde_json::json!({
                    "chat_id": parse_tg_id(&channel_id),
                    "message_id": msg_id,
                    "reaction": [{ "type": "emoji", "emoji": emoji }],
                });
                let resp = self
                    .client
                    .post(self.endpoint("setMessageReaction"))
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram setMessageReaction HTTP {}",
                        resp.status()
                    )));
                }
                Ok(SendReceipt::default())
            }
            OutboundAction::Sticker {
                scope,
                channel_id,
                sticker_scope,
                file_path,
                platform_ref,
                media_kind,
                reply_to_event_id,
                message_thread_id,
                topic_anchor_event_id,
                ..
            } => {
                if !sticker_scope.starts_with("pack/") && sticker_scope != scope.to_key() {
                    return Err(SeamError::Adapter(
                        "sticker scope isolation violation".to_string(),
                    ));
                }
                if scope.is_private() && !sticker_scope.starts_with("pack/") {
                    return Err(SeamError::Adapter(
                        "group stickers are forbidden in private DMs".to_string(),
                    ));
                }
                let thread_id = message_thread_id
                    .or_else(|| {
                        self.lookup_forum_topic(&channel_id, topic_anchor_event_id.as_deref())
                    })
                    .or_else(|| self.lookup_forum_topic(&channel_id, reply_to_event_id.as_deref()));
                let reply_msg_id = reply_to_event_id
                    .as_deref()
                    .and_then(|s| s.parse::<i64>().ok());

                // 1. Prefer zero-upload Telegram native `file_id` dispatched by `media_kind`
                if let Some(fid) = platform_ref
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let (method, field) = match media_kind.as_str() {
                        "animation" => ("sendAnimation", "animation"),
                        "photo" => ("sendPhoto", "photo"),
                        _ => ("sendSticker", "sticker"),
                    };
                    let mut payload = serde_json::json!({
                        "chat_id": parse_tg_id(&channel_id),
                        field: fid,
                    });
                    if let Some(tid) = thread_id {
                        payload["message_thread_id"] = serde_json::json!(tid);
                    }
                    if let Some(rid) = reply_msg_id {
                        payload["reply_parameters"] = serde_json::json!({ "message_id": rid });
                    }
                    let resp = self
                        .client
                        .post(self.endpoint(method))
                        .json(&payload)
                        .send()
                        .await
                        .map_err(|e| SeamError::Adapter(e.to_string()))?;
                    if resp.status().is_success() {
                        let body = resp.json::<serde_json::Value>().await.ok();
                        let msg_id = body
                            .as_ref()
                            .and_then(|v| v["result"]["message_id"].as_i64())
                            .map(|id| id.to_string());
                        return Ok(SendReceipt {
                            message_id: msg_id,
                            new_platform_ref: None,
                            new_media_kind: None,
                        });
                    }
                    // On HTTP 400 (e.g. rotated bot token), fall through to multipart upload whenever
                    // a valid local raster/GIF file exists (even if `is_animated` for `.gif`!).
                    if resp.status() != reqwest::StatusCode::BAD_REQUEST || file_path.is_empty() {
                        return Err(SeamError::Adapter(format!(
                            "Telegram {method} HTTP {}",
                            resp.status()
                        )));
                    }
                }

                // 2. Confined local file multipart upload (runs off Tokio worker; blocks `../../.env` traversal!)
                let fp_owned = PathBuf::from(&file_path);
                let root_owned = self.cfg.stickers_root.clone();
                let (bytes, mime) = tokio::task::spawn_blocking(move || {
                    read_confined_sticker_bytes(&fp_owned, &root_owned, MAX_IMAGE_BYTES)
                })
                .await
                .map_err(|e| SeamError::Adapter(format!("sticker read join error: {e}")))?
                .map_err(SeamError::Adapter)?;
                let (method, field, filename) = match mime {
                    "image/webp" => ("sendSticker", "sticker", "sticker.webp"),
                    "image/gif" => ("sendAnimation", "animation", "meme.gif"),
                    "image/png" => ("sendPhoto", "photo", "meme.png"),
                    _ => ("sendPhoto", "photo", "meme.jpg"),
                };
                let build_form = |field_name: &'static str,
                                  fname: &'static str,
                                  mime_str: &'static str,
                                  raw: Vec<u8>| {
                    let part = reqwest::multipart::Part::bytes(raw)
                        .file_name(fname)
                        .mime_str(mime_str)
                        .unwrap_or_else(|_| reqwest::multipart::Part::bytes(Vec::new()));
                    let mut form = reqwest::multipart::Form::new()
                        .text("chat_id", channel_id.clone())
                        .part(field_name, part);
                    if let Some(tid) = thread_id {
                        form = form.text("message_thread_id", tid.to_string());
                    }
                    if let Some(rid) = reply_msg_id {
                        form = form.text(
                            "reply_parameters",
                            serde_json::json!({ "message_id": rid }).to_string(),
                        );
                    }
                    form
                };
                let mut resp = self
                    .client
                    .post(self.endpoint(method))
                    .multipart(build_form(field, filename, mime, bytes.clone()))
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                let mut fell_back_to_photo = false;
                // Fallback `sendSticker -> sendPhoto` on Telegram `STICKER_PNG_DIMENSIONS` HTTP 400:
                // Telegram `sendPhoto` rejects WebP, so transcode WebP -> PNG off the async worker first!
                if resp.status() == reqwest::StatusCode::BAD_REQUEST && method == "sendSticker" {
                    let (photo_bytes, photo_fname, photo_mime) = if mime == "image/webp" {
                        let png =
                            tokio::task::spawn_blocking(move || convert_image_bytes_to_png(&bytes))
                                .await
                                .map_err(|e| {
                                    SeamError::Adapter(format!("webp->png join error: {e}"))
                                })?
                                .map_err(SeamError::Adapter)?;
                        (png, "meme.png", "image/png")
                    } else {
                        (bytes, filename, mime)
                    };
                    resp = self
                        .client
                        .post(self.endpoint("sendPhoto"))
                        .multipart(build_form("photo", photo_fname, photo_mime, photo_bytes))
                        .send()
                        .await
                        .map_err(|e| SeamError::Adapter(e.to_string()))?;
                    fell_back_to_photo = true;
                }
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram multipart {method} HTTP {}",
                        resp.status()
                    )));
                }
                let body = resp.json::<serde_json::Value>().await.ok();
                let msg_id = body
                    .as_ref()
                    .and_then(|v| v["result"]["message_id"].as_i64())
                    .map(|id| id.to_string());
                let new_platform_ref = body.as_ref().and_then(extract_telegram_media_file_id);
                let new_media_kind = if fell_back_to_photo {
                    Some("photo".to_string())
                } else {
                    match method {
                        "sendAnimation" => Some("animation".to_string()),
                        "sendPhoto" => Some("photo".to_string()),
                        _ => None,
                    }
                };
                Ok(SendReceipt {
                    message_id: msg_id,
                    new_platform_ref,
                    new_media_kind,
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
                        "blocked cross-scope outbound image `{artifact_scope}` in `{}`",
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
                .map_err(|e| SeamError::Adapter(format!("telegram image read join error: {e}")))?
                .map_err(SeamError::Adapter)?;

                let ext = match mime.as_str() {
                    "image/png" => "png",
                    "image/gif" => "gif",
                    "image/webp" => "webp",
                    _ => "jpg",
                };
                let (method, field) = if mime == "image/gif" {
                    ("sendAnimation", "animation")
                } else {
                    ("sendPhoto", "photo")
                };
                let part = reqwest::multipart::Part::bytes(bytes)
                    .file_name(format!("image.{ext}"))
                    .mime_str(&mime)
                    .map_err(|e| SeamError::Adapter(format!("invalid image mime: {e}")))?;
                let mut form = reqwest::multipart::Form::new()
                    .text("chat_id", channel_id.clone())
                    .part(field, part);
                if let Some(cap) = caption.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    form = form.text("caption", cap.chars().take(1_000).collect::<String>());
                }
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                {
                    form = form.text(
                        "reply_parameters",
                        serde_json::json!({ "message_id": rid }).to_string(),
                    );
                }
                let resp = self
                    .client
                    .post(self.endpoint(method))
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram {method} HTTP {}",
                        resp.status()
                    )));
                }
                let body = resp.json::<serde_json::Value>().await.ok();
                Ok(SendReceipt {
                    message_id: body
                        .as_ref()
                        .and_then(|v| v["result"]["message_id"].as_i64())
                        .map(|id| id.to_string()),
                    new_platform_ref: body.as_ref().and_then(extract_telegram_media_file_id),
                    new_media_kind: Some("photo".to_string()),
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
                        "blocked cross-scope outbound file `{artifact_scope}` in `{}`",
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
                .map_err(|e| SeamError::Adapter(format!("telegram file read join error: {e}")))?
                .map_err(SeamError::Adapter)?;

                let safe_name = if file_name.trim().is_empty() {
                    "artifact.bin".to_string()
                } else {
                    file_name.trim().chars().take(128).collect()
                };
                let part = reqwest::multipart::Part::bytes(bytes.clone())
                    .file_name(safe_name.clone())
                    .mime_str(&mime)
                    .unwrap_or_else(|_| {
                        reqwest::multipart::Part::bytes(bytes)
                            .file_name(safe_name)
                            .mime_str("application/octet-stream")
                            .expect("static MIME")
                    });
                let mut form = reqwest::multipart::Form::new()
                    .text("chat_id", channel_id.clone())
                    .part("document", part);
                if let Some(cap) = caption.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    form = form.text("caption", cap.chars().take(1_000).collect::<String>());
                }
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                {
                    form = form.text(
                        "reply_parameters",
                        serde_json::json!({ "message_id": rid }).to_string(),
                    );
                }
                let resp = self
                    .client
                    .post(self.endpoint("sendDocument"))
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram sendDocument HTTP {}",
                        resp.status()
                    )));
                }
                let body = resp.json::<serde_json::Value>().await.ok();
                Ok(SendReceipt {
                    message_id: body
                        .as_ref()
                        .and_then(|v| v["result"]["message_id"].as_i64())
                        .map(|id| id.to_string()),
                    new_platform_ref: None,
                    new_media_kind: None,
                })
            }
            OutboundAction::Voice {
                scope,
                channel_id,
                artifact_scope,
                file_path,
                duration_secs,
                reply_to_event_id,
            } => {
                if artifact_scope != scope.to_key() {
                    return Err(SeamError::Adapter(format!(
                        "blocked cross-scope outbound voice `{artifact_scope}` in `{}`",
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
                .map_err(|e| SeamError::Adapter(format!("telegram voice read join error: {e}")))?
                .map_err(SeamError::Adapter)?;

                // Telegram `sendVoice` consumes OGG/Opus directly; fall back to `sendAudio` for MP3/WAV.
                let (method, field, fname) = if mime == "audio/ogg" {
                    ("sendVoice", "voice", "voice.ogg")
                } else {
                    ("sendAudio", "audio", "voice.mp3")
                };
                let part = reqwest::multipart::Part::bytes(bytes)
                    .file_name(fname)
                    .mime_str(&mime)
                    .map_err(|e| SeamError::Adapter(format!("invalid voice mime: {e}")))?;
                let mut form = reqwest::multipart::Form::new()
                    .text("chat_id", channel_id.clone())
                    .part(field, part);
                if let Some(d) = duration_secs {
                    form = form.text("duration", d.to_string());
                }
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                {
                    form = form.text(
                        "reply_parameters",
                        serde_json::json!({ "message_id": rid }).to_string(),
                    );
                }
                let resp = self
                    .client
                    .post(self.endpoint(method))
                    .multipart(form)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram {method} HTTP {}",
                        resp.status()
                    )));
                }
                let body = resp.json::<serde_json::Value>().await.ok();
                Ok(SendReceipt {
                    message_id: body
                        .as_ref()
                        .and_then(|v| v["result"]["message_id"].as_i64())
                        .map(|id| id.to_string()),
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
        let msg_id = message_id.trim().parse::<i64>().map_err(|_| {
            SeamError::Adapter(format!("invalid Telegram message_id `{message_id}`"))
        })?;
        let clipped: String = new_text.chars().take(4_096).collect();
        if clipped.trim().is_empty() {
            return Ok(());
        }
        let resp = self
            .client
            .post(self.endpoint("editMessageText"))
            .json(&serde_json::json!({
                "chat_id": parse_tg_id(channel_id),
                "message_id": msg_id,
                "text": clipped,
            }))
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("Telegram editMessageText failed: {e}")))?;
        if resp.status().is_success() {
            return Ok(());
        }
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if body
            .to_ascii_lowercase()
            .contains("message is not modified")
        {
            return Ok(());
        }
        Err(SeamError::Adapter(format!(
            "Telegram editMessageText HTTP {}: {}",
            status.as_u16(),
            body.chars().take(240).collect::<String>()
        )))
    }

    async fn fetch_group_roster(
        &self,
        channel_id: &str,
    ) -> Result<Vec<GroupRosterMember>, SeamError> {
        let resp = self
            .client
            .post(self.endpoint("getChatAdministrators"))
            .json(&serde_json::json!({ "chat_id": parse_tg_id(channel_id) }))
            .send()
            .await
            .map_err(|e| {
                SeamError::Adapter(format!("Telegram getChatAdministrators failed: {e}"))
            })?;
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.map_err(|e| {
            SeamError::Adapter(format!("Telegram getChatAdministrators parse failed: {e}"))
        })?;
        if !status.is_success() || body["ok"].as_bool() != Some(true) {
            return Err(SeamError::Adapter(format!(
                "Telegram getChatAdministrators error (HTTP {}): {}",
                status.as_u16(),
                body["description"].as_str().unwrap_or("unknown error")
            )));
        }
        let Some(arr) = body["result"].as_array() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(arr.len());
        for member in arr {
            let user = &member["user"];
            if user["is_bot"].as_bool() == Some(true) {
                continue;
            }
            let Some(uid) = user["id"]
                .as_i64()
                .map(|i| i.to_string())
                .or_else(|| user["id"].as_u64().map(|u| u.to_string()))
            else {
                continue;
            };
            let nickname = format_tg_user_name(user);
            let card = member["custom_title"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    user["username"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|u| format!("@{u}"))
                });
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
            .client
            .post(self.endpoint("getChat"))
            .json(&serde_json::json!({ "chat_id": parse_tg_id(channel_id) }))
            .send()
            .await
            .map_err(|e| SeamError::Adapter(format!("Telegram getChat failed: {e}")))?;
        let status = resp.status();
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| SeamError::Adapter(format!("Telegram getChat parse failed: {e}")))?;
        if !status.is_success() || body["ok"].as_bool() != Some(true) {
            return Err(SeamError::Adapter(format!(
                "Telegram getChat error (HTTP {}): {}",
                status.as_u16(),
                body["description"].as_str().unwrap_or("unknown error")
            )));
        }
        let res = &body["result"];
        let mut out = Vec::new();
        if let Some(desc) = res["description"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            out.push(GroupAnnouncement {
                id: "chat_description".to_string(),
                text: desc.to_string(),
                publish_ts: None,
            });
        }
        if let Some(pinned) = res.get("pinned_message").filter(|v| v.is_object()) {
            let text = pinned["text"]
                .as_str()
                .or_else(|| pinned["caption"].as_str())
                .map(str::trim)
                .unwrap_or("");
            if !text.is_empty() {
                let id = pinned["message_id"]
                    .as_i64()
                    .map(|mid| format!("pinned_{mid}"))
                    .unwrap_or_else(|| "pinned_message".to_string());
                let publish_ts = pinned["date"].as_i64().map(|d| d.saturating_mul(1_000));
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
        // Telegram stores opaque `file_id` in `local_path` (never a host filesystem path) and
        // downloads via `getFile` + `/file/bot<token>/...` without ever exposing the token to LLMs.
        let Some(fid) = attachment
            .local_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.contains('/') && !s.contains('\\'))
        else {
            return Ok(None);
        };
        let fw = ScopeFirewall::default();
        let Some((_file_path, bytes)) = self
            .download_telegram_file_bytes(&fw, fid, max_bytes, cancel)
            .await?
        else {
            return Ok(None);
        };
        Ok(Some((attachment.mime_type.clone(), bytes)))
    }

    async fn set_typing(&self, channel_id: &str, _duration: Duration) -> Result<(), SeamError> {
        let payload = serde_json::json!({
            "chat_id": parse_tg_id(channel_id),
            "action": "typing",
        });
        let _ = self
            .client
            .post(self.endpoint("sendChatAction"))
            .json(&payload)
            .send()
            .await;
        Ok(())
    }

    fn parse_inbound(&self, raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
        if let Some(mr) = raw.get("message_reaction").filter(|v| v.is_object()) {
            let chat = &mr["chat"];
            let chat_id = chat["id"]
                .as_i64()
                .map(|i| i.to_string())
                .or_else(|| chat["id"].as_str().map(str::to_string))
                .ok_or_else(|| SeamError::Adapter("missing chat.id on message_reaction".into()))?;
            let chat_type = chat["type"].as_str().unwrap_or("private");
            let scope = if chat_type == "private" {
                ActiveScope::private("telegram", &chat_id)
            } else {
                ActiveScope::group("telegram", &chat_id)
            }
            .map_err(|e| SeamError::Adapter(e.to_string()))?;
            let target_id = mr["message_id"]
                .as_i64()
                .map(|i| i.to_string())
                .ok_or_else(|| {
                    SeamError::Adapter("missing message_id on message_reaction".into())
                })?;
            let user_obj = mr.get("user").filter(|v| v.is_object());
            let (actor_id, actor_name, trust_tier) = if let Some(user) = user_obj {
                let is_bot = user["is_bot"].as_bool().unwrap_or(false);
                let aid = user["id"]
                    .as_i64()
                    .map(|i| i.to_string())
                    .unwrap_or_else(|| "unknown".to_string());
                let aname = user["first_name"]
                    .as_str()
                    .or_else(|| user["username"].as_str())
                    .unwrap_or(&aid)
                    .to_string();
                let tier = if is_bot {
                    TrustTier::Bot
                } else if chat_type == "private" {
                    TrustTier::Unknown
                } else {
                    self.cfg.default_group_member_tier
                };
                (aid, aname, tier)
            } else {
                // Anonymous admin / channel reaction: never elevate to Member!
                (
                    "unknown".to_string(),
                    "unknown".to_string(),
                    TrustTier::Unknown,
                )
            };
            let emoji = mr["new_reaction"].as_array().and_then(|arr| {
                arr.iter()
                    .find_map(|r| r["emoji"].as_str().map(str::to_string))
            });
            if emoji.is_none() {
                return Err(SeamError::Adapter(
                    "ignoring empty Telegram message_reaction removal".into(),
                ));
            }
            let ts = mr["date"]
                .as_i64()
                .map(|s| s.saturating_mul(1_000))
                .unwrap_or_else(now_ms);
            return Ok(InboundEvent {
                event_id: format!("tg-react-{target_id}-{actor_id}-{ts}"),
                seq: None,
                ts,
                platform: "telegram".to_string(),
                scope,
                channel_id: chat_id,
                actor_id,
                actor_name,
                trust_tier,
                kind: InboundEventKind::Reaction,
                text: emoji,
                reply_to_event_id: None,
                target_event_id: Some(target_id),
                mentions_bot: false,
                attachments: Vec::new(),
                reply_context: None,
                forward_context: None,
                media_group_id: None,
            });
        }

        let (kind, msg) = if let Some(m) = raw.get("message") {
            (InboundEventKind::Message, m)
        } else if let Some(m) = raw.get("edited_message") {
            (InboundEventKind::Edit, m)
        } else {
            return Err(SeamError::Adapter(
                "unsupported Telegram update type".to_string(),
            ));
        };

        let chat = &msg["chat"];
        let chat_id = chat["id"]
            .as_i64()
            .map(|i| i.to_string())
            .or_else(|| chat["id"].as_str().map(str::to_string))
            .ok_or_else(|| SeamError::Adapter("missing chat.id".to_string()))?;
        let chat_type = chat["type"].as_str().unwrap_or("private");

        let from = &msg["from"];
        let actor_id = from["id"]
            .as_i64()
            .map(|i| i.to_string())
            .or_else(|| from["id"].as_str().map(str::to_string))
            .unwrap_or_else(|| "unknown".to_string());
        let is_bot = from["is_bot"].as_bool().unwrap_or(false);
        let first_name = from["first_name"].as_str().unwrap_or("");
        let last_name = from["last_name"].as_str().unwrap_or("");
        let actor_name = match (first_name.is_empty(), last_name.is_empty()) {
            (false, false) => format!("{first_name} {last_name}"),
            (false, true) => first_name.to_string(),
            _ => from["username"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| actor_id.clone()),
        };

        let scope = if chat_type == "private" {
            ActiveScope::private("telegram", &actor_id)
        } else {
            ActiveScope::group("telegram", &chat_id)
        }
        .map_err(|e| SeamError::Adapter(e.to_string()))?;

        let msg_id = msg["message_id"]
            .as_i64()
            .map(|i| i.to_string())
            .ok_or_else(|| SeamError::Adapter("missing message_id".to_string()))?;
        let raw_ts = msg["edit_date"]
            .as_i64()
            .or_else(|| msg["date"].as_i64())
            .unwrap_or(0)
            .saturating_mul(1_000);
        let ts = if raw_ts > 0 { raw_ts } else { now_ms() };

        let mut text = msg["text"]
            .as_str()
            .or_else(|| msg["caption"].as_str())
            .map(str::to_string);

        let attachments = parse_telegram_attachments(msg);

        // Parse Telegram `new_chat_members` into `InboundEventKind::MemberJoin`
        if kind == InboundEventKind::Message
            && text.is_none()
            && attachments.is_empty()
            && let Some(joined) = msg["new_chat_members"]
                .as_array()
                .filter(|arr| !arr.is_empty())
        {
            let first_joined = &joined[0];
            let join_is_bot = first_joined["is_bot"].as_bool().unwrap_or(false);
            let join_id = first_joined["id"]
                .as_i64()
                .map(|i| i.to_string())
                .or_else(|| first_joined["id"].as_str().map(str::to_string))
                .unwrap_or_else(|| actor_id.clone());
            let names: Vec<String> = joined
                .iter()
                .take(5)
                .map(|u| {
                    let fnm = u["first_name"].as_str().unwrap_or("");
                    let lnm = u["last_name"].as_str().unwrap_or("");
                    match (fnm.is_empty(), lnm.is_empty()) {
                        (false, false) => format!("{fnm} {lnm}"),
                        (false, true) => fnm.to_string(),
                        _ => u["username"]
                            .as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| join_id.clone()),
                    }
                })
                .collect();
            let join_name = names.first().cloned().unwrap_or_else(|| actor_name.clone());
            text = Some(format!("[member joined: {}]", names.join(", ")));
            return Ok(InboundEvent {
                event_id: msg_id,
                seq: None,
                ts,
                platform: "telegram".to_string(),
                scope,
                channel_id: chat_id,
                actor_id: join_id,
                actor_name: join_name,
                trust_tier: if join_is_bot {
                    TrustTier::Bot
                } else {
                    TrustTier::Member
                },
                kind: InboundEventKind::MemberJoin,
                text,
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: false,
                attachments: Vec::new(),
                reply_context: None,
                forward_context: None,
                media_group_id: None,
            });
        }

        // Silently drop Telegram live-location GPS pings delivered as `edited_message`
        // (avoids triggering full LLM turns every few seconds when someone shares live location).
        if kind == InboundEventKind::Edit
            && msg
                .get("location")
                .is_some_and(serde_json::Value::is_object)
            && text.is_none()
            && attachments.is_empty()
        {
            return Err(SeamError::Adapter(
                "ignoring Telegram live-location edit update".to_string(),
            ));
        }

        // Parse Bot API 7.0+ `forward_origin` (+ legacy `forward_from*` fallback) & `is_automatic_forward`.
        let forward_context = parse_telegram_forward_context(msg);

        // Ignore implicit forum-topic creation reply (`reply_to_message` pointing to topic starter banner).
        if msg["is_topic_message"].as_bool() == Some(true)
            && let Some(tid) = msg["message_thread_id"].as_i64()
            && let Some(mid) = msg["message_id"].as_i64()
        {
            self.record_forum_topic(&chat_id, &mid.to_string(), tid);
        }
        let is_implicit_topic_reply = msg["is_topic_message"].as_bool() == Some(true)
            && msg["reply_to_message"]["message_id"].as_i64().is_some()
            && msg["reply_to_message"]["message_id"].as_i64() == msg["message_thread_id"].as_i64()
            && msg["reply_to_message"].get("forum_topic_created").is_some();

        let (reply_to_event_id, reply_context, replied_to_bot_username) =
            parse_telegram_reply_context(msg, is_implicit_topic_reply, &self.cfg.bot_username);

        // Command/mention isolation invariant (OpenClaw pattern):
        // Text inside a forwarded message MUST NOT trigger `mentions_bot` in groups!
        let mut mentions_bot = false;
        if forward_context.is_none()
            && let Some(ref t) = text
        {
            let lower = t.to_ascii_lowercase();
            if !self.cfg.bot_username.is_empty()
                && contains_at_alias(&lower, &self.cfg.bot_username)
            {
                mentions_bot = true;
            }
            for alias in &self.cfg.aliases {
                if contains_at_alias(&lower, alias) {
                    mentions_bot = true;
                }
            }
            if !mentions_bot && self.effective_limits_for_scope(&scope).mention_bare_aliases {
                if !self.cfg.bot_username.is_empty()
                    && super::contains_bare_alias(&lower, &self.cfg.bot_username)
                {
                    mentions_bot = true;
                }
                for alias in &self.cfg.aliases {
                    if super::contains_bare_alias(&lower, alias) {
                        mentions_bot = true;
                    }
                }
            }
        }
        if forward_context.is_none() && replied_to_bot_username {
            mentions_bot = true;
        }

        let media_group_id = msg["media_group_id"].as_str().map(str::to_string);

        let event_id = if kind == InboundEventKind::Edit {
            format!("edit-{msg_id}-{ts}")
        } else {
            msg_id.clone()
        };
        let target_event_id = if kind == InboundEventKind::Edit {
            Some(msg_id)
        } else {
            None
        };

        Ok(InboundEvent {
            event_id,
            seq: None,
            ts,
            platform: "telegram".to_string(),
            scope,
            channel_id: chat_id,
            actor_id,
            actor_name,
            trust_tier: if is_bot {
                TrustTier::Bot
            } else if chat_type == "private" {
                // Unlisted DM strangers default to `Unknown` (preventing Sybil DM SlowWorker wallet-drain DoS);
                // `OWNER_TELEGRAM_IDS` / `TRUSTED_TELEGRAM_IDS` are elevated by `ScopeFirewall::resolve_effective_tier`.
                TrustTier::Unknown
            } else {
                self.cfg.default_group_member_tier
            },
            kind,
            text,
            reply_to_event_id,
            target_event_id,
            mentions_bot,
            attachments,
            reply_context,
            forward_context,
            media_group_id,
        })
    }
}

/// Extracts Telegram `@username` as a secondary alias whenever present so both display name
/// (`first_name last_name`) and `@username` bind to the same immutable Telegram `user.id`.
pub fn extract_telegram_secondary_alias(raw: &serde_json::Value) -> Option<String> {
    let msg = raw.get("message").or_else(|| raw.get("edited_message"))?;
    let username = msg["from"]["username"].as_str()?.trim();
    if username.is_empty() {
        None
    } else {
        Some(format!("@{}", username.trim_start_matches('@')))
    }
}

fn format_tg_user_name(user: &serde_json::Value) -> String {
    let first = user["first_name"].as_str().unwrap_or("");
    let last = user["last_name"].as_str().unwrap_or("");
    match (first.is_empty(), last.is_empty()) {
        (false, false) => format!("{first} {last}"),
        (false, true) => first.to_string(),
        _ => user["username"]
            .as_str()
            .map(str::to_string)
            .or_else(|| user["id"].as_i64().map(|i| i.to_string()))
            .unwrap_or_else(|| "unknown".to_string()),
    }
}

fn parse_telegram_attachments(msg: &serde_json::Value) -> Vec<AttachmentRef> {
    let mut attachments = Vec::new();
    let caption = msg["caption"].as_str().map(str::to_string);

    // 1. Photos: pick largest size within MAX_IMAGE_BYTES (falling back to smallest if all exceed).
    if let Some(photos) = msg["photo"].as_array()
        && !photos.is_empty()
    {
        let chosen = photos
            .iter()
            .rev()
            .find(|p| {
                p["file_size"]
                    .as_u64()
                    .is_none_or(|s| s as usize <= MAX_IMAGE_BYTES)
            })
            .or_else(|| photos.first());
        if let Some(p) = chosen
            && let Some(fid) = p["file_id"].as_str()
        {
            let mut att = AttachmentRef::new(AttachmentKind::Image);
            att.local_path = Some(fid.to_string());
            att.file_unique_id = p["file_unique_id"].as_str().map(str::to_string);
            att.file_size = p["file_size"].as_u64();
            att.mime_type = Some("image/jpeg".to_string());
            att.caption = caption.clone();
            attachments.push(att);
        }
    }

    // 2. Stickers: distinguish static WebP vs animated (.tgs) / video (.webm) stickers!
    if let Some(st) = msg.get("sticker").filter(|v| v.is_object())
        && let Some(fid) = st["file_id"].as_str()
    {
        let is_animated = st["is_animated"].as_bool().unwrap_or(false)
            || st["is_video"].as_bool().unwrap_or(false);
        let emoji = st["emoji"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let set_name = st["set_name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let label = match (emoji, set_name) {
            (Some(e), Some(s)) => Some(format!("{e} ({s})")),
            (Some(e), None) => Some(e.to_string()),
            (None, Some(s)) => Some(s.to_string()),
            (None, None) => None,
        };
        let mut att = AttachmentRef::new(AttachmentKind::Sticker);
        att.is_animated = is_animated;
        att.file_unique_id = st["file_unique_id"].as_str().map(str::to_string);
        att.file_size = st["file_size"].as_u64();
        att.caption = emoji.map(str::to_string);
        att.summary = label;
        // Always preserve `file_id` in `local_path` (even for `.tgs`/`.webm` animated stickers!)
        // so `StickerEngine` can store `platform_ref` for zero-upload `sendSticker` playback.
        // (`hydrate_attachment` checks `!att.is_animated` so `.tgs`/`.webm` bytes are never sent to static VLMs.)
        att.local_path = Some(fid.to_string());
        if is_animated {
            att.thumbnail_url = st["thumbnail"]["file_id"].as_str().map(str::to_string);
        } else {
            att.mime_type = Some("image/webp".to_string());
        }
        attachments.push(att);
    }

    // 3. Voice notes (OGG/OPUS PTT)
    if let Some(v) = msg.get("voice").filter(|v| v.is_object())
        && let Some(fid) = v["file_id"].as_str()
    {
        let mut att = AttachmentRef::new(AttachmentKind::Voice);
        att.local_path = Some(fid.to_string());
        att.file_unique_id = v["file_unique_id"].as_str().map(str::to_string);
        att.file_size = v["file_size"].as_u64();
        att.duration_secs = v["duration"]
            .as_u64()
            .map(|d| d.min(u32::MAX as u64) as u32);
        att.mime_type = Some(v["mime_type"].as_str().unwrap_or("audio/ogg").to_string());
        att.caption = caption.clone();
        attachments.push(att);
    }

    // 4. Audio files (music / forwarded audio voice notes)
    if let Some(a) = msg.get("audio").filter(|v| v.is_object())
        && let Some(fid) = a["file_id"].as_str()
    {
        let mut att = AttachmentRef::new(AttachmentKind::Audio);
        att.local_path = Some(fid.to_string());
        att.file_unique_id = a["file_unique_id"].as_str().map(str::to_string);
        att.file_size = a["file_size"].as_u64();
        att.duration_secs = a["duration"]
            .as_u64()
            .map(|d| d.min(u32::MAX as u64) as u32);
        att.mime_type = a["mime_type"].as_str().map(str::to_string);
        let performer = a["performer"].as_str().unwrap_or("").trim();
        let title = a["title"].as_str().unwrap_or("").trim();
        att.file_name = a["file_name"].as_str().map(str::to_string).or_else(|| {
            match (performer.is_empty(), title.is_empty()) {
                (false, false) => Some(format!("{performer} - {title}")),
                (true, false) => Some(title.to_string()),
                _ => None,
            }
        });
        att.caption = caption.clone();
        attachments.push(att);
    }

    // 5. Animation (GIF / muted H.264) — MUST be checked BEFORE `document` because Telegram
    //    populates BOTH `animation` and `document` on animation messages!
    let has_animation = msg
        .get("animation")
        .is_some_and(serde_json::Value::is_object);
    if let Some(anim) = msg.get("animation").filter(|v| v.is_object())
        && let Some(fid) = anim["file_id"].as_str()
    {
        let mut att = AttachmentRef::new(AttachmentKind::Animation);
        att.local_path = Some(fid.to_string());
        att.file_unique_id = anim["file_unique_id"].as_str().map(str::to_string);
        att.file_name = anim["file_name"].as_str().map(str::to_string);
        att.file_size = anim["file_size"].as_u64();
        att.duration_secs = anim["duration"]
            .as_u64()
            .map(|d| d.min(u32::MAX as u64) as u32);
        att.mime_type = anim["mime_type"].as_str().map(str::to_string);
        att.thumbnail_url = anim["thumbnail"]["file_id"].as_str().map(str::to_string);
        att.caption = caption.clone();
        attachments.push(att);
    }

    // 6. Video & circular VideoNote (hydrate static cover/thumbnail rather than raw video!)
    if let Some(vid) = msg.get("video").filter(|v| v.is_object())
        && let Some(fid) = vid["file_id"].as_str()
    {
        let mut att = AttachmentRef::new(AttachmentKind::Video);
        att.local_path = Some(fid.to_string());
        att.file_unique_id = vid["file_unique_id"].as_str().map(str::to_string);
        att.file_name = vid["file_name"].as_str().map(str::to_string);
        att.file_size = vid["file_size"].as_u64();
        att.duration_secs = vid["duration"]
            .as_u64()
            .map(|d| d.min(u32::MAX as u64) as u32);
        att.mime_type = vid["mime_type"].as_str().map(str::to_string);
        att.thumbnail_url = vid["cover"]
            .as_array()
            .and_then(|arr| arr.last())
            .and_then(|c| c["file_id"].as_str())
            .or_else(|| vid["thumbnail"]["file_id"].as_str())
            .map(str::to_string);
        att.caption = caption.clone();
        attachments.push(att);
    }
    if let Some(vn) = msg.get("video_note").filter(|v| v.is_object())
        && let Some(fid) = vn["file_id"].as_str()
    {
        let mut att = AttachmentRef::new(AttachmentKind::Video);
        att.local_path = Some(fid.to_string());
        att.file_unique_id = vn["file_unique_id"].as_str().map(str::to_string);
        att.file_name = Some("圆形视频消息".to_string());
        att.file_size = vn["file_size"].as_u64();
        att.duration_secs = vn["duration"]
            .as_u64()
            .map(|d| d.min(u32::MAX as u64) as u32);
        att.thumbnail_url = vn["thumbnail"]["file_id"].as_str().map(str::to_string);
        attachments.push(att);
    }

    // 7. Documents (skipped when `animation` is present to avoid duplicate attachments).
    //    Uncompressed photos sent "as file" (`image/jpeg`, `image/png`, `image/webp`, `image/gif`)
    //    are routed to `AttachmentKind::Image` so Vision can inspect them!
    if !has_animation
        && let Some(doc) = msg.get("document").filter(|v| v.is_object())
        && let Some(fid) = doc["file_id"].as_str()
    {
        let mime = doc["mime_type"].as_str().map(str::to_ascii_lowercase);
        let is_raster_image = mime.as_deref().is_some_and(|m| {
            matches!(
                m,
                "image/jpeg" | "image/jpg" | "image/png" | "image/webp" | "image/gif"
            )
        });
        let mut att = AttachmentRef::new(if is_raster_image {
            AttachmentKind::Image
        } else {
            AttachmentKind::File
        });
        att.local_path = Some(fid.to_string());
        att.file_unique_id = doc["file_unique_id"].as_str().map(str::to_string);
        att.file_name = doc["file_name"].as_str().map(str::to_string);
        att.file_size = doc["file_size"].as_u64();
        att.mime_type = mime;
        att.caption = caption;
        attachments.push(att);
    }

    attachments
}

fn parse_telegram_origin_label(origin: &serde_json::Value) -> (String, String) {
    match origin["type"].as_str().unwrap_or("") {
        "user" => (
            format_tg_user_name(&origin["sender_user"]),
            "user".to_string(),
        ),
        "hidden_user" => (
            origin["sender_user_name"]
                .as_str()
                .unwrap_or("隐藏用户")
                .to_string(),
            "hidden_user".to_string(),
        ),
        "chat" => {
            let title = origin["sender_chat"]["title"]
                .as_str()
                .or_else(|| origin["sender_chat"]["username"].as_str())
                .unwrap_or("群聊");
            let sig = origin["author_signature"].as_str().unwrap_or("");
            let label = if sig.is_empty() {
                format!("chat:{title}")
            } else {
                format!("chat:{title} ({sig})")
            };
            (label, "chat".to_string())
        }
        "channel" => {
            let title = origin["chat"]["title"]
                .as_str()
                .or_else(|| origin["chat"]["username"].as_str())
                .unwrap_or("频道");
            let sig = origin["author_signature"].as_str().unwrap_or("");
            let label = if sig.is_empty() {
                format!("channel:{title}")
            } else {
                format!("channel:{title} ({sig})")
            };
            (label, "channel".to_string())
        }
        _ => ("未知来源".to_string(), "unknown".to_string()),
    }
}

/// Builds Telegram `sendMessage` text + UTF-16 `text_mention` entities from validated
/// `MentionTarget`s. Uses `str::encode_utf16().count()` so supplementary plane emojis (e.g. `🔥`)
/// never misalign Telegram entity offsets.
pub(crate) fn build_telegram_text_and_entities(
    text: &str,
    mentions: &[MentionTarget],
) -> (String, Vec<serde_json::Value>) {
    let mut entities: Vec<serde_json::Value> = Vec::new();
    let mut seen_uids: Vec<i64> = Vec::new();
    let mut prefix = String::new();
    let mut utf16_offset: usize = 0;

    for m in mentions {
        let uid_str = m.actor_id.trim();
        if !is_valid_mention_actor_id("telegram", uid_str) {
            continue;
        }
        let Ok(uid) = uid_str.parse::<i64>() else {
            continue;
        };
        if uid <= 0 || seen_uids.contains(&uid) {
            continue;
        }
        seen_uids.push(uid);

        let clean_name: String = m
            .display_name
            .as_deref()
            .unwrap_or("")
            .trim()
            .trim_start_matches('@')
            .chars()
            .filter(|c| !c.is_control() && !c.is_whitespace())
            .take(48)
            .collect();
        let label = if clean_name.is_empty() {
            format!("@{uid}")
        } else {
            format!("@{clean_name}")
        };
        let label_utf16_len = label.encode_utf16().count();
        entities.push(serde_json::json!({
            "type": "text_mention",
            "offset": utf16_offset,
            "length": label_utf16_len,
            "user": { "id": uid }
        }));
        prefix.push_str(&label);
        prefix.push(' ');
        // ASCII space is exactly 1 UTF-16 code unit.
        utf16_offset += label_utf16_len + 1;
    }

    if entities.is_empty() {
        (text.to_string(), Vec::new())
    } else {
        (format!("{prefix}{text}"), entities)
    }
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

fn parse_telegram_forward_context(msg: &serde_json::Value) -> Option<ForwardContext> {
    let is_auto = msg["is_automatic_forward"].as_bool().unwrap_or(false);
    if let Some(origin) = msg.get("forward_origin").filter(|v| v.is_object()) {
        let (origin_label, origin_kind) = parse_telegram_origin_label(origin);
        return Some(ForwardContext {
            origin_label,
            origin_kind,
            is_automatic_forward: is_auto,
            truncated: false,
            forward_id: None,
            items: Vec::new(),
        });
    }
    // Legacy Bot API (< 7.0) fallback fields
    if let Some(u) = msg.get("forward_from").filter(|v| v.is_object()) {
        return Some(ForwardContext {
            origin_label: format_tg_user_name(u),
            origin_kind: "user".to_string(),
            is_automatic_forward: is_auto,
            truncated: false,
            forward_id: None,
            items: Vec::new(),
        });
    }
    if let Some(name) = msg["forward_sender_name"].as_str() {
        return Some(ForwardContext {
            origin_label: name.to_string(),
            origin_kind: "hidden_user".to_string(),
            is_automatic_forward: is_auto,
            truncated: false,
            forward_id: None,
            items: Vec::new(),
        });
    }
    if let Some(ch) = msg.get("forward_from_chat").filter(|v| v.is_object()) {
        let title = ch["title"]
            .as_str()
            .or_else(|| ch["username"].as_str())
            .unwrap_or("频道/群聊");
        let kind = ch["type"].as_str().unwrap_or("channel");
        return Some(ForwardContext {
            origin_label: format!("{kind}:{title}"),
            origin_kind: kind.to_string(),
            is_automatic_forward: is_auto,
            truncated: false,
            forward_id: None,
            items: Vec::new(),
        });
    }
    if is_auto {
        return Some(ForwardContext {
            origin_label: "channel:auto".to_string(),
            origin_kind: "channel".to_string(),
            is_automatic_forward: true,
            truncated: false,
            forward_id: None,
            items: Vec::new(),
        });
    }
    None
}

fn parse_telegram_reply_context(
    msg: &serde_json::Value,
    is_implicit_topic_reply: bool,
    bot_username: &str,
) -> (Option<String>, Option<ReplyContext>, bool) {
    // Partial quote (`msg.quote.text`) takes precedence over full message text (Hermes #22619).
    let quote_text = msg["quote"]["text"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| compact_snippet(s, 240));

    if !is_implicit_topic_reply
        && let Some(rtm) = msg.get("reply_to_message").filter(|v| v.is_object())
        && let Some(rid) = rtm["message_id"].as_i64().map(|i| i.to_string())
    {
        let replied_to_bot = !bot_username.is_empty()
            && rtm["from"]["username"]
                .as_str()
                .is_some_and(|u| u.eq_ignore_ascii_case(bot_username));
        let author_id = rtm["from"]["id"].as_i64().map(|i| i.to_string());
        let author_name = if rtm.get("from").is_some_and(serde_json::Value::is_object) {
            Some(format_tg_user_name(&rtm["from"]))
        } else {
            None
        };
        let snippet = rtm["text"]
            .as_str()
            .or_else(|| rtm["caption"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| compact_snippet(s, 240));
        let media = parse_telegram_attachments(rtm);
        let rc = ReplyContext {
            target_event_id: rid.clone(),
            author_id,
            author_name,
            author_tier: None,
            quote_text,
            snippet,
            is_external: false,
            unavailable_or_recalled: false,
            media,
        };
        return (Some(rid), Some(rc), replied_to_bot);
    }

    // Cross-chat / cross-topic `external_reply` (note: ExternalReplyInfo has NO `text` field;
    // any quoted substring lives on `msg.quote.text`).
    if let Some(ext) = msg.get("external_reply").filter(|v| v.is_object()) {
        let (origin_label, _) = parse_telegram_origin_label(&ext["origin"]);
        let target_id = ext["message_id"]
            .as_i64()
            .map(|i| i.to_string())
            .unwrap_or_else(|| "external".to_string());
        let media = parse_telegram_attachments(ext);
        let rc = ReplyContext {
            target_event_id: target_id,
            author_id: None,
            author_name: Some(origin_label),
            author_tier: Some(TrustTier::Unknown),
            quote_text,
            snippet: None,
            is_external: true,
            unavailable_or_recalled: false,
            media,
        };
        return (None, Some(rc), false);
    }

    (None, None, false)
}

fn is_safe_telegram_file_path(file_path: &str) -> bool {
    !file_path.is_empty()
        && !file_path.starts_with('/')
        && !file_path.contains("..")
        && !file_path
            .chars()
            .any(|c| matches!(c, '?' | '#' | '\\') || c.is_control())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn extract_telegram_media_file_id(resp_json: &serde_json::Value) -> Option<String> {
    let result = &resp_json["result"];
    result["sticker"]["file_id"]
        .as_str()
        .or_else(|| result["animation"]["file_id"].as_str())
        .or_else(|| {
            result["photo"]
                .as_array()
                .and_then(|arr| arr.last())
                .and_then(|p| p["file_id"].as_str())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_tg_id(s: &str) -> serde_json::Value {
    if let Ok(n) = s.parse::<i64>() {
        serde_json::json!(n)
    } else {
        serde_json::json!(s)
    }
}

async fn sleep_or_cancel(dur: Duration, cancel: &CancellationToken) {
    tokio::select! {
        _ = cancel.cancelled() => {}
        _ = tokio::time::sleep(dur) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telegram_adapter_parses_supergroup_message_edits_at_username_and_stranger_dm_tier() {
        // Leading `@` in TELEGRAM_BOT_USERNAME must be normalized automatically!
        let adapter = TelegramAdapter::new(TelegramConfig::new(
            "dummy-token".into(),
            "@MartinBot".into(),
        ));
        assert_eq!(adapter.cfg.bot_username, "MartinBot");

        let group_update = serde_json::json!({
            "update_id": 1001,
            "message": {
                "message_id": 42,
                "date": 1_700_000_000,
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "from": { "id": 777, "is_bot": false, "first_name": "老王" },
                "text": "@MartinBot 帮我看看这条报错"
            }
        });
        let ev = adapter.parse_inbound(group_update).unwrap();
        assert_eq!(ev.scope.to_key(), "group/telegram/-1001234567890");
        assert_eq!(ev.event_id, "42");
        assert_eq!(ev.actor_id, "777");
        assert_eq!(ev.trust_tier, TrustTier::Member);
        assert!(ev.mentions_bot);
        assert_eq!(ev.kind, InboundEventKind::Message);

        let edit_update = serde_json::json!({
            "update_id": 1002,
            "edited_message": {
                "message_id": 42,
                "date": 1_700_000_000,
                "edit_date": 1_700_000_030,
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "from": { "id": 777, "is_bot": false, "first_name": "老王" },
                "text": "@MartinBot 改好了不用看了"
            }
        });
        let edit_ev = adapter.parse_inbound(edit_update).unwrap();
        assert_eq!(edit_ev.kind, InboundEventKind::Edit);
        assert_eq!(edit_ev.target_event_id.as_deref(), Some("42"));

        let dm_bot = serde_json::json!({
            "update_id": 1003,
            "message": {
                "message_id": 99,
                "date": 1_700_000_050,
                "chat": { "id": 888, "type": "private" },
                "from": { "id": 888, "is_bot": true, "username": "other_bot" },
                "text": "ping"
            }
        });
        let bot_ev = adapter.parse_inbound(dm_bot).unwrap();
        assert_eq!(bot_ev.scope.to_key(), "private/telegram/888");
        assert_eq!(bot_ev.trust_tier, TrustTier::Bot);

        // Unlisted human stranger DM defaults to Unknown (prevents Sybil DM wallet-drain)
        let dm_stranger = serde_json::json!({
            "update_id": 1004,
            "message": {
                "message_id": 100,
                "date": 1_700_000_060,
                "chat": { "id": 999, "type": "private" },
                "from": { "id": 999, "is_bot": false, "first_name": "Stranger" },
                "text": "hi"
            }
        });
        let stranger_ev = adapter.parse_inbound(dm_stranger).unwrap();
        assert_eq!(stranger_ev.trust_tier, TrustTier::Unknown);
    }

    #[tokio::test]
    async fn telegram_file_path_validation_and_no_redirect_media_hydration() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        assert!(is_safe_telegram_file_path("photos/file_12.png"));
        assert!(!is_safe_telegram_file_path(""));
        assert!(!is_safe_telegram_file_path("/etc/passwd"));
        assert!(!is_safe_telegram_file_path("photos/../secret.png"));
        assert!(!is_safe_telegram_file_path("photos/a.png?token=evil"));
        assert!(!is_safe_telegram_file_path("photos/a.png#frag"));
        assert!(!is_safe_telegram_file_path("photos\\a.png"));
        assert!(!is_safe_telegram_file_path("photos/a.png\r\n"));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            // Serve 3 requests: getFile(ok) -> file(ok PNG), then getFile(redirect-target) -> file(302 blocked)
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let resp = if first_line.contains("/getFile") && req.contains("fid-ok") {
                    let body = r#"{"ok":true,"result":{"file_path":"photos/ok.png"}}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .into_bytes()
                } else if first_line.contains("/getFile") && req.contains("fid-redir") {
                    let body = r#"{"ok":true,"result":{"file_path":"photos/redir.png"}}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .into_bytes()
                } else if first_line.contains("/photos/ok.png") {
                    let png = b"\x89PNG\r\n\x1a\n";
                    let mut out = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        png.len()
                    )
                    .into_bytes();
                    out.extend_from_slice(png);
                    out
                } else {
                    b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                };
                let _ = sock.write_all(&resp).await;
            }
        });

        let mut cfg = TelegramConfig::new("tok".into(), "MartinBot".into());
        cfg.api_base = format!("http://{addr}");
        let adapter = TelegramAdapter::new(cfg);
        let fw = ScopeFirewall::default();

        let ok_res = adapter
            .resolve_file_to_data_uri(&fw, "fid-ok", "image/jpeg", CancellationToken::new())
            .await
            .unwrap();
        let (mime, uri) = ok_res.expect("valid PNG should resolve to data URI");
        assert_eq!(mime, "image/png");
        assert!(uri.starts_with("data:image/png;base64,"));

        // Redirect response MUST be blocked (returns Ok(None), never follows 302)!
        let redir_res = adapter
            .resolve_file_to_data_uri(&fw, "fid-redir", "image/jpeg", CancellationToken::new())
            .await
            .unwrap();
        assert!(redir_res.is_none());
        srv.await.unwrap();
    }

    #[test]
    fn telegram_parses_rich_media_quotes_external_reply_forwards_and_ignores_live_location_and_topic_reply()
     {
        let adapter = TelegramAdapter::new(TelegramConfig::new(
            "dummy-token".into(),
            "@MartinBot".into(),
        ));

        // 1. Partial quote + reply_to_message carrying a photo
        let quoted_photo_upd = serde_json::json!({
            "update_id": 2001,
            "message": {
                "message_id": 50,
                "date": 1_700_000_100,
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "from": { "id": 777, "is_bot": false, "first_name": "老王" },
                "text": "@MartinBot 帮我看看这句报错",
                "quote": { "text": "connection reset by peer", "position": 10 },
                "reply_to_message": {
                    "message_id": 48,
                    "from": { "id": 888, "is_bot": false, "first_name": "小李" },
                    "caption": "完整长文日志 connection reset by peer 还有别的",
                    "photo": [{ "file_id": "photo-48", "file_unique_id": "uniq-48", "file_size": 1024 }]
                }
            }
        });
        let ev = adapter.parse_inbound(quoted_photo_upd).unwrap();
        let rc = ev.reply_context.as_ref().expect("reply_context parsed");
        assert_eq!(rc.target_event_id, "48");
        assert_eq!(rc.author_name.as_deref(), Some("小李"));
        assert_eq!(rc.quote_text.as_deref(), Some("connection reset by peer"));
        assert_eq!(rc.media.len(), 1);
        assert_eq!(rc.media[0].kind, AttachmentKind::Image);

        // 2. Forwarded channel post with `is_automatic_forward` & `@MartinBot` inside MUST NOT set mentions_bot!
        let auto_fwd = serde_json::json!({
            "update_id": 2002,
            "message": {
                "message_id": 51,
                "date": 1_700_000_110,
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "from": { "id": 777000, "is_bot": false, "first_name": "Telegram" },
                "is_automatic_forward": true,
                "forward_origin": {
                    "type": "channel",
                    "date": 1_700_000_105,
                    "chat": { "id": -100999, "title": "Rust Weekly" },
                    "message_id": 9
                },
                "text": "@MartinBot Tokio 1.55 released"
            }
        });
        let fwd_ev = adapter.parse_inbound(auto_fwd).unwrap();
        assert!(
            !fwd_ev.mentions_bot,
            "forwarded text must NEVER set mentions_bot"
        );
        assert!(fwd_ev.is_automatic_forward());
        assert_eq!(
            fwd_ev.forward_context.as_ref().unwrap().origin_label,
            "channel:Rust Weekly"
        );

        // 3. Animation + duplicate `document` field produces ONLY 1 Animation attachment (not 2!)
        //    and animated `.tgs` sticker preserves `file_id` in `local_path` for `sendSticker` playback
        //    while providing static `thumbnail_url` for Vision hydration!
        let anim_upd = serde_json::json!({
            "update_id": 2003,
            "message": {
                "message_id": 52,
                "date": 1_700_000_120,
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "from": { "id": 777, "is_bot": false, "first_name": "老王" },
                "animation": {
                    "file_id": "anim-1",
                    "duration": 3,
                    "mime_type": "video/mp4",
                    "thumbnail": { "file_id": "anim-thumb-1" }
                },
                "document": {
                    "file_id": "anim-1",
                    "file_name": "cat.mp4",
                    "mime_type": "video/mp4"
                },
                "sticker": {
                    "file_id": "tgs-1",
                    "is_animated": true,
                    "emoji": "😂",
                    "set_name": "FunnyPack",
                    "thumbnail": { "file_id": "tgs-thumb-1" }
                },
                "voice": { "file_id": "voice-1", "duration": 12, "mime_type": "audio/ogg" }
            }
        });
        let anim_ev = adapter.parse_inbound(anim_upd).unwrap();
        assert_eq!(anim_ev.attachments.len(), 3);
        assert!(
            anim_ev
                .attachments
                .iter()
                .any(|a| a.kind == AttachmentKind::Animation
                    && a.thumbnail_url.as_deref() == Some("anim-thumb-1"))
        );
        assert!(
            anim_ev
                .attachments
                .iter()
                .any(|a| a.kind == AttachmentKind::Sticker
                    && a.is_animated
                    && a.local_path.as_deref() == Some("tgs-1")
                    && a.thumbnail_url.as_deref() == Some("tgs-thumb-1"))
        );
        assert!(
            anim_ev
                .attachments
                .iter()
                .any(|a| a.kind == AttachmentKind::Voice && a.duration_secs == Some(12))
        );

        // 4. Document with `image/png` routes to `AttachmentKind::Image`; `external_reply` parsed;
        //    forum topic creation implicit reply ignored; live-location `edited_message` dropped!
        let doc_img_upd = serde_json::json!({
            "update_id": 2004,
            "message": {
                "message_id": 53,
                "date": 1_700_000_130,
                "is_topic_message": true,
                "message_thread_id": 10,
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "from": { "id": 777, "is_bot": false, "first_name": "老王" },
                "media_group_id": "album-7",
                "reply_to_message": {
                    "message_id": 10,
                    "forum_topic_created": { "name": "Rust讨论" }
                },
                "external_reply": {
                    "origin": { "type": "hidden_user", "sender_user_name": "外部路人" },
                    "message_id": 900
                },
                "quote": { "text": "跨群引用的句子" },
                "document": {
                    "file_id": "doc-img-1",
                    "file_name": "raw_screenshot.png",
                    "mime_type": "image/png",
                    "file_size": 20480
                }
            }
        });
        let doc_ev = adapter.parse_inbound(doc_img_upd).unwrap();
        assert_eq!(doc_ev.media_group_id.as_deref(), Some("album-7"));
        assert!(
            doc_ev.reply_to_event_id.is_none(),
            "implicit forum topic reply ignored"
        );
        let ext_rc = doc_ev
            .reply_context
            .as_ref()
            .expect("external_reply parsed");
        assert!(ext_rc.is_external);
        assert_eq!(ext_rc.author_tier, Some(TrustTier::Unknown));
        assert_eq!(ext_rc.quote_text.as_deref(), Some("跨群引用的句子"));
        assert_eq!(doc_ev.attachments.len(), 1);
        assert_eq!(doc_ev.attachments[0].kind, AttachmentKind::Image);

        let live_loc_edit = serde_json::json!({
            "update_id": 2005,
            "edited_message": {
                "message_id": 60,
                "date": 1_700_000_140,
                "edit_date": 1_700_000_145,
                "chat": { "id": 777, "type": "private" },
                "from": { "id": 777, "is_bot": false, "first_name": "老王" },
                "location": { "latitude": 31.23, "longitude": 121.47 }
            }
        });
        assert!(adapter.parse_inbound(live_loc_edit).is_err());

        // 5. Telegram `message_reaction` update parses into `InboundEventKind::Reaction`
        //    for passive sticker feedback loop.
        let reaction_upd = serde_json::json!({
            "update_id": 2006,
            "message_reaction": {
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "message_id": 88,
                "user": { "id": 777, "is_bot": false, "first_name": "老王" },
                "date": 1_700_000_200,
                "old_reaction": [],
                "new_reaction": [{ "type": "emoji", "emoji": "😂" }]
            }
        });
        let react_ev = adapter.parse_inbound(reaction_upd).unwrap();
        assert_eq!(react_ev.kind, InboundEventKind::Reaction);
        assert_eq!(react_ev.target_event_id.as_deref(), Some("88"));
        assert_eq!(react_ev.text.as_deref(), Some("😂"));

        // Bot reactions must be tagged `TrustTier::Bot`, anonymous reactions `TrustTier::Unknown`,
        // and empty reaction removals must be ignored!
        let bot_react = serde_json::json!({
            "update_id": 2007,
            "message_reaction": {
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "message_id": 88,
                "user": { "id": 555, "is_bot": true, "first_name": "SpamBot" },
                "date": 1_700_000_201,
                "old_reaction": [],
                "new_reaction": [{ "type": "emoji", "emoji": "😂" }]
            }
        });
        assert_eq!(
            adapter.parse_inbound(bot_react).unwrap().trust_tier,
            TrustTier::Bot
        );
        let anon_react = serde_json::json!({
            "update_id": 2008,
            "message_reaction": {
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "message_id": 88,
                "date": 1_700_000_202,
                "old_reaction": [],
                "new_reaction": [{ "type": "emoji", "emoji": "😂" }]
            }
        });
        assert_eq!(
            adapter.parse_inbound(anon_react).unwrap().trust_tier,
            TrustTier::Unknown
        );
        let empty_remove = serde_json::json!({
            "update_id": 2009,
            "message_reaction": {
                "chat": { "id": -1001234567890_i64, "type": "supergroup" },
                "message_id": 88,
                "user": { "id": 777, "is_bot": false, "first_name": "老王" },
                "date": 1_700_000_203,
                "old_reaction": [{ "type": "emoji", "emoji": "😂" }],
                "new_reaction": []
            }
        });
        assert!(adapter.parse_inbound(empty_remove).is_err());

        // Secondary alias extraction captures Telegram `@username`
        let with_username = serde_json::json!({
            "message": { "from": { "id": 777, "first_name": "老王", "username": "laowang_dev" } }
        });
        assert_eq!(
            extract_telegram_secondary_alias(&with_username).as_deref(),
            Some("@laowang_dev")
        );
        let without_username = serde_json::json!({
            "message": { "from": { "id": 777, "first_name": "老王" } }
        });
        assert!(extract_telegram_secondary_alias(&without_username).is_none());
    }

    #[test]
    fn telegram_text_mention_entities_use_exact_utf16_offsets() {
        let mentions = vec![
            MentionTarget {
                actor_id: "1001".into(),
                // Includes a 4-byte supplementary emoji (2 UTF-16 code units!) + CJK chars.
                display_name: Some("🔥小王".into()),
            },
            MentionTarget {
                actor_id: "not-a-number".into(),
                display_name: Some("Bad".into()),
            },
            MentionTarget {
                actor_id: "1002".into(),
                display_name: Some("@Alice".into()),
            },
        ];
        let (text, entities) = build_telegram_text_and_entities("开会啦", &mentions);
        assert_eq!(text, "@🔥小王 @Alice 开会啦");
        assert_eq!(entities.len(), 2);
        // `@` (1) + `🔥` (2 UTF-16 units) + `小` (1) + `王` (1) = 5 UTF-16 code units
        assert_eq!(entities[0]["type"], "text_mention");
        assert_eq!(entities[0]["offset"], 0);
        assert_eq!(entities[0]["length"], 5);
        assert_eq!(entities[0]["user"]["id"], 1001);
        // Space (1) -> next entity starts at offset 6; `@Alice` = 6 UTF-16 code units
        assert_eq!(entities[1]["offset"], 6);
        assert_eq!(entities[1]["length"], 6);
        assert_eq!(entities[1]["user"]["id"], 1002);
    }

    #[tokio::test]
    async fn telegram_scope_sync_fetches_administrators_and_pinned_announcements() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                let body = if first_line.contains("getChatAdministrators") {
                    serde_json::json!({
                        "ok": true,
                        "result": [
                            {
                                "status": "administrator",
                                "custom_title": "群主老王",
                                "user": { "id": 1001, "is_bot": false, "first_name": "老王", "username": "laowang" }
                            },
                            {
                                "status": "administrator",
                                "user": { "id": 9999, "is_bot": true, "first_name": "MartinBot" }
                            }
                        ]
                    })
                } else {
                    serde_json::json!({
                        "ok": true,
                        "result": {
                            "id": -1001234567890_i64,
                            "description": "Rust 技术交流群",
                            "pinned_message": {
                                "message_id": 42,
                                "date": 1_700_000_000,
                                "text": "周五晚八点代码评审"
                            }
                        }
                    })
                }
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let mut cfg = TelegramConfig::new("fake-token".into(), "MartinBot".into());
        cfg.api_base = format!("http://{addr}");
        let adapter = TelegramAdapter::new(cfg);

        let roster = adapter.fetch_group_roster("-1001234567890").await.unwrap();
        assert_eq!(roster.len(), 1);
        assert_eq!(roster[0].actor_id, "1001");
        assert_eq!(roster[0].card.as_deref(), Some("群主老王"));

        let notices = adapter
            .fetch_group_announcements("-1001234567890")
            .await
            .unwrap();
        assert_eq!(notices.len(), 2);
        assert_eq!(notices[0].id, "chat_description");
        assert_eq!(notices[1].id, "pinned_42");
        assert_eq!(notices[1].text, "周五晚八点代码评审");
        srv.await.unwrap();
    }
}
