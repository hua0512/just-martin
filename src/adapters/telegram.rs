//! Production Telegram Bot API Adapter (`AdapterSeam` + resilient `getUpdates` long-polling loop).
//! Uses pure HTTPS via `reqwest` (`rustls-tls`) with zero external dependencies.

use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, AttachmentKind, AttachmentRef, InboundEvent, InboundEventKind, OutboundAction,
    TrustTier,
};
use crate::harness::firewall::ScopeFirewall;
use crate::runtime::RuntimeHandle;
use crate::skills::web_read::{MAX_IMAGE_BYTES, encode_base64};
use async_trait::async_trait;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct TelegramConfig {
    pub bot_token: String,
    pub bot_username: String,
    pub api_base: String,
    pub aliases: Vec<String>,
    pub default_group_member_tier: TrustTier,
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
        }
    }
}

pub struct TelegramAdapter {
    client: reqwest::Client,
    cfg: TelegramConfig,
}

impl TelegramAdapter {
    pub fn new(cfg: TelegramConfig) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(40))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client, cfg }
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

    /// Resolves a Telegram `file_id` via `getFile` + `/file/bot<token>/<file_path>` using the
    /// System-0 IP-pinned, redirect-disabled, no-proxy HTTP client with a `<= 4 MiB` streaming cap,
    /// returning a verified `data:<mime>;base64,...` URI without leaking bot tokens to LLMs.
    pub async fn resolve_file_to_data_uri(
        &self,
        firewall: &ScopeFirewall,
        file_id: &str,
        fallback_mime: &str,
        cancel: CancellationToken,
    ) -> Result<Option<(String, String)>, SeamError> {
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
            let mime = detect_image_mime(file_path, fallback_mime);
            let mut buf = Vec::new();
            while let Some(chunk) = file_resp
                .chunk()
                .await
                .map_err(|e| SeamError::Adapter(e.to_string()))?
            {
                if buf.len().saturating_add(chunk.len()) > MAX_IMAGE_BYTES {
                    return Ok(None);
                }
                buf.extend_from_slice(&chunk);
            }
            if buf.is_empty() {
                return Ok(None);
            }
            Ok(Some((
                mime.to_string(),
                format!("data:{mime};base64,{}", encode_base64(&buf)),
            )))
        };

        tokio::select! {
            _ = cancel.cancelled() => Err(SeamError::Cancelled),
            res = tokio::time::timeout(Duration::from_secs(10), fut) => match res {
                Ok(inner) => inner,
                Err(_) => Ok(None),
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
                    "allowed_updates": ["message", "edited_message"],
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
                                for upd in updates {
                                    if let Some(uid) = upd["update_id"].as_i64() {
                                        offset = offset.max(uid + 1);
                                    }
                                    match self.parse_inbound(upd.clone()) {
                                        Ok(mut ev) => {
                                            // Only hydrate Telegram `file_id` images for `>= Member` speakers
                                            // (prevents Unknown DM strangers / Bots from stalling polling with 4 MiB downloads!).
                                            if handle.resolve_effective_tier(&ev)
                                                >= TrustTier::Member
                                            {
                                                for att in ev.attachments.iter_mut().take(2) {
                                                    if att.url.is_none()
                                                        && matches!(
                                                            att.kind,
                                                            AttachmentKind::Image
                                                                | AttachmentKind::Sticker
                                                        )
                                                        && let Some(fid) = att.local_path.as_deref()
                                                    {
                                                        let fallback_mime = att
                                                            .mime_type
                                                            .as_deref()
                                                            .unwrap_or("image/jpeg");
                                                        if let Ok(Some((mime, data_uri))) = self
                                                            .resolve_file_to_data_uri(
                                                                handle.firewall(),
                                                                fid,
                                                                fallback_mime,
                                                                shutdown.clone(),
                                                            )
                                                            .await
                                                        {
                                                            att.mime_type = Some(mime);
                                                            att.url = Some(data_uri);
                                                        }
                                                    }
                                                }
                                            }
                                            handle.ingest(ev);
                                        }
                                        Err(e) => {
                                            tracing::debug!(error = %e, "skipping Telegram update");
                                        }
                                    }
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
        match action {
            OutboundAction::Text {
                channel_id,
                text,
                reply_to_event_id,
                ..
            } => {
                let mut payload = serde_json::json!({
                    "chat_id": parse_tg_id(&channel_id),
                    "text": text,
                });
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
                Ok(sent_id)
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
                Ok(None)
            }
            OutboundAction::Sticker {
                channel_id,
                file_path,
                reply_to_event_id,
                ..
            } => {
                let mut payload = serde_json::json!({
                    "chat_id": parse_tg_id(&channel_id),
                    "sticker": file_path,
                });
                if let Some(rid) = reply_to_event_id
                    .as_deref()
                    .and_then(|s| s.parse::<i64>().ok())
                {
                    payload["reply_parameters"] = serde_json::json!({ "message_id": rid });
                }
                let resp = self
                    .client
                    .post(self.endpoint("sendSticker"))
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| SeamError::Adapter(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Adapter(format!(
                        "Telegram sendSticker HTTP {}",
                        resp.status()
                    )));
                }
                Ok(None)
            }
        }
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

        let text = msg["text"]
            .as_str()
            .or_else(|| msg["caption"].as_str())
            .map(str::to_string);

        let reply_to_event_id = msg["reply_to_message"]["message_id"]
            .as_i64()
            .map(|i| i.to_string());

        let mut mentions_bot = false;
        if let Some(ref t) = text {
            let lower = t.to_ascii_lowercase();
            let handle = format!("@{}", self.cfg.bot_username.to_ascii_lowercase());
            if !self.cfg.bot_username.is_empty() && lower.contains(&handle) {
                mentions_bot = true;
            }
            for alias in &self.cfg.aliases {
                if !alias.is_empty() && lower.contains(&format!("@{}", alias.to_ascii_lowercase()))
                {
                    mentions_bot = true;
                }
            }
        }
        if msg["reply_to_message"]["from"]["username"]
            .as_str()
            .is_some_and(|u| u.eq_ignore_ascii_case(&self.cfg.bot_username))
        {
            mentions_bot = true;
        }

        let mut attachments = Vec::new();
        if let Some(photos) = msg["photo"].as_array()
            && let Some(largest) = photos.last()
            && let Some(fid) = largest["file_id"].as_str()
        {
            attachments.push(AttachmentRef {
                kind: AttachmentKind::Image,
                local_path: Some(fid.to_string()),
                url: None,
                phash: None,
                mime_type: Some("image/jpeg".to_string()),
                caption: msg["caption"].as_str().map(str::to_string),
            });
        }
        if let Some(fid) = msg["sticker"]["file_id"].as_str() {
            attachments.push(AttachmentRef {
                kind: AttachmentKind::Sticker,
                local_path: Some(fid.to_string()),
                url: None,
                phash: None,
                mime_type: Some("image/webp".to_string()),
                caption: msg["sticker"]["emoji"].as_str().map(str::to_string),
            });
        }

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
        })
    }
}

fn is_safe_telegram_file_path(file_path: &str) -> bool {
    !file_path.is_empty()
        && !file_path.starts_with('/')
        && !file_path.contains("..")
        && !file_path
            .chars()
            .any(|c| matches!(c, '?' | '#' | '\\') || c.is_control())
}

fn detect_image_mime(file_path: &str, fallback: &str) -> &'static str {
    let lower = file_path.to_ascii_lowercase();
    if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".webp") {
        "image/webp"
    } else if lower.ends_with(".gif") {
        "image/gif"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else {
        match fallback {
            "image/png" => "image/png",
            "image/webp" => "image/webp",
            "image/gif" => "image/gif",
            _ => "image/jpeg",
        }
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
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
}
