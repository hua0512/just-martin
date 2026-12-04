//! Production Telegram Bot API Adapter (`AdapterSeam` + resilient `getUpdates` long-polling loop).
//! Uses pure HTTPS via `reqwest` (`rustls-tls`) with zero external dependencies.

use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, AttachmentKind, AttachmentRef, InboundEvent, InboundEventKind, OutboundAction,
    TrustTier,
};
use crate::runtime::RuntimeHandle;
use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct TelegramConfig {
    pub bot_token: String,
    pub bot_username: String,
    pub api_base: String,
    pub aliases: Vec<String>,
    pub default_member_tier: TrustTier,
}

impl TelegramConfig {
    pub fn new(bot_token: String, bot_username: String) -> Self {
        Self {
            bot_token,
            bot_username,
            api_base: "https://api.telegram.org".to_string(),
            aliases: vec!["martin".to_string(), "马丁".to_string()],
            default_member_tier: TrustTier::Member,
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
                                        Ok(ev) => handle.ingest(ev),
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
        let ts = msg["edit_date"]
            .as_i64()
            .or_else(|| msg["date"].as_i64())
            .unwrap_or(0)
            .saturating_mul(1_000);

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
            } else {
                self.cfg.default_member_tier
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
    fn telegram_adapter_parses_supergroup_message_edits_and_bot_mentions() {
        let adapter = TelegramAdapter::new(TelegramConfig::new(
            "dummy-token".into(),
            "MartinBot".into(),
        ));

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
    }
}
