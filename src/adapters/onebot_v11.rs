//! Production QQ NapCat OneBot v11 Adapter (`AdapterSeam` + auto-reconnecting WebSocket ingress).
//! Supports OneBot v11 array-segment messages & CQ-code fallback, recall/poke/member_join notices,
//! group/private HTTP action APIs, and rustls-backed WebSocket connections (zero OpenSSL).

use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, AttachmentKind, AttachmentRef, InboundEvent, InboundEventKind, OutboundAction,
    TrustTier,
};
use crate::runtime::RuntimeHandle;
use async_trait::async_trait;
use futures_util::StreamExt;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_util::sync::CancellationToken;

const WS_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WS_READ_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Debug, Clone)]
pub struct OneBotV11Config {
    pub http_base: String,
    pub ws_url: Option<String>,
    pub access_token: Option<String>,
    pub self_id: String,
    pub aliases: Vec<String>,
    pub default_group_member_tier: TrustTier,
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
        }
    }
}

pub struct OneBotV11Adapter {
    client: reqwest::Client,
    cfg: OneBotV11Config,
}

impl OneBotV11Adapter {
    pub fn new(cfg: OneBotV11Config) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client, cfg }
    }

    async fn call_action(
        &self,
        action: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, SeamError> {
        let url = format!(
            "{}/{}",
            self.cfg.http_base.trim_end_matches('/'),
            action.trim_start_matches('/')
        );
        let mut req = self.client.post(&url).json(&body);
        if let Some(tok) = self.cfg.access_token.as_deref().filter(|t| !t.is_empty()) {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| SeamError::Adapter(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(SeamError::Adapter(format!(
                "OneBot v11 `{action}` HTTP {}",
                resp.status()
            )));
        }
        let json: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| SeamError::Adapter(e.to_string()))?;
        validate_onebot_action_response(action, &json)?;
        Ok(json)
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
                Ok(Ok((mut ws_stream, _))) => {
                    tracing::info!("connected to OneBot v11 WebSocket");
                    backoff_secs = 1;
                    loop {
                        let next_msg = tokio::select! {
                            _ = shutdown.cancelled() => break,
                            m = tokio::time::timeout(WS_READ_WATCHDOG_TIMEOUT, ws_stream.next()) => m,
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
                                let Ok(json) = serde_json::from_str::<serde_json::Value>(txt)
                                else {
                                    continue;
                                };
                                if json["post_type"].as_str() == Some("meta_event") {
                                    continue;
                                }
                                match self.parse_inbound(json) {
                                    Ok(ev) => handle.ingest(ev),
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

    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        match action {
            OutboundAction::Text {
                scope,
                channel_id,
                text,
                reply_to_event_id,
                ..
            } => {
                let mut segments = Vec::new();
                if let Some(rid) = reply_to_event_id.as_deref()
                    && !rid.is_empty()
                {
                    segments.push(serde_json::json!({
                        "type": "reply",
                        "data": { "id": rid }
                    }));
                }
                segments.push(serde_json::json!({
                    "type": "text",
                    "data": { "text": text }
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
                file_path,
                ..
            } => {
                if !scope.is_group() {
                    return Err(SeamError::Adapter(
                        "stickers are restricted to group scopes".to_string(),
                    ));
                }
                let segments = vec![serde_json::json!({
                    "type": "image",
                    "data": { "file": file_path }
                })];
                let resp = self
                    .call_action(
                        "send_group_msg",
                        serde_json::json!({
                            "group_id": parse_qq_id(&channel_id),
                            "message": segments,
                        }),
                    )
                    .await?;
                let msg_id = resp["data"]["message_id"].as_i64().map(|i| i.to_string());
                Ok(msg_id)
            }
        }
    }

    fn parse_inbound(&self, raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
        let post_type = raw["post_type"].as_str().unwrap_or("");
        let raw_ts = raw["time"].as_i64().unwrap_or(0).saturating_mul(1_000);
        let ts = if raw_ts > 0 { raw_ts } else { now_ms() };

        match post_type {
            "message" => {
                let user_id = json_id_to_string(&raw["user_id"])
                    .ok_or_else(|| SeamError::Adapter("missing user_id".to_string()))?;
                // Drop self-echoed bot messages to prevent self-triggering loops
                if !self.cfg.self_id.is_empty() && user_id == self.cfg.self_id {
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

                let (text, mentions_bot, reply_to_event_id, attachments) =
                    parse_onebot_message_body(
                        &raw["message"],
                        raw["raw_message"].as_str(),
                        &self.cfg.self_id,
                        &self.cfg.aliases,
                    );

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
                    text: if text.is_empty() { None } else { Some(text) },
                    reply_to_event_id,
                    target_event_id: None,
                    mentions_bot,
                    attachments,
                })
            }
            "notice" => {
                let notice_type = raw["notice_type"].as_str().unwrap_or("");
                let user_id = json_id_to_string(&raw["user_id"])
                    .or_else(|| json_id_to_string(&raw["operator_id"]))
                    .unwrap_or_else(|| "unknown".to_string());
                match notice_type {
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
                        Ok(InboundEvent {
                            event_id: format!("recall-{target_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope: ActiveScope::group("qq", &gid)
                                .map_err(|e| SeamError::Adapter(e.to_string()))?,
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
                        })
                    }
                    "friend_recall" => {
                        let target_id = json_id_to_string(&raw["message_id"])
                            .ok_or_else(|| SeamError::Adapter("missing message_id".to_string()))?;
                        Ok(InboundEvent {
                            event_id: format!("recall-{target_id}-{ts}"),
                            seq: None,
                            ts,
                            platform: "qq".to_string(),
                            scope: ActiveScope::private("qq", &user_id)
                                .map_err(|e| SeamError::Adapter(e.to_string()))?,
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
                        })
                    }
                    "notify" if raw["sub_type"].as_str() == Some("poke") => {
                        let target_is_bot = json_id_to_string(&raw["target_id"]).as_deref()
                            == Some(&self.cfg.self_id);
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

fn parse_onebot_message_body(
    message: &serde_json::Value,
    raw_message: Option<&str>,
    self_id: &str,
    aliases: &[String],
) -> (String, bool, Option<String>, Vec<AttachmentRef>) {
    let mut text_parts = Vec::new();
    let mut mentions_bot = false;
    let mut reply_to_event_id = None;
    let mut attachments = Vec::new();

    if let Some(arr) = message.as_array() {
        for seg in arr {
            let seg_type = seg["type"].as_str().unwrap_or("");
            let data = &seg["data"];
            match seg_type {
                "text" => {
                    if let Some(t) = data["text"].as_str() {
                        text_parts.push(t.to_string());
                    }
                }
                "at" => {
                    if let Some(qq) = json_id_to_string(&data["qq"]) {
                        if !self_id.is_empty() && qq == self_id {
                            mentions_bot = true;
                        }
                        text_parts.push(format!("@{qq} "));
                    }
                }
                "reply" => {
                    if reply_to_event_id.is_none() {
                        reply_to_event_id = json_id_to_string(&data["id"]);
                    }
                }
                "image" => {
                    let url = data["url"].as_str().map(str::to_string);
                    let file = data["file"].as_str().map(str::to_string);
                    let is_sticker = data["subType"].as_i64() == Some(1)
                        || data["summary"].as_str().is_some_and(|s| s.contains("表情"));
                    attachments.push(AttachmentRef {
                        kind: if is_sticker {
                            AttachmentKind::Sticker
                        } else {
                            AttachmentKind::Image
                        },
                        local_path: file,
                        url,
                        phash: None,
                        mime_type: Some("image/jpeg".to_string()),
                        caption: data["summary"].as_str().map(str::to_string),
                    });
                }
                _ => {}
            }
        }
    } else if let Some(raw_str) = message.as_str().or(raw_message) {
        // CQ-code string fallback
        if !self_id.is_empty() && raw_str.contains(&format!("[CQ:at,qq={self_id}]")) {
            mentions_bot = true;
        }
        if let Some(idx) = raw_str.find("[CQ:reply,id=") {
            let after = &raw_str[idx + "[CQ:reply,id=".len()..];
            if let Some(end) = after.find([',', ']']) {
                reply_to_event_id = Some(after[..end].to_string());
            }
        }
        text_parts.push(strip_cq_codes(raw_str));
    }

    let joined = text_parts.join("").trim().to_string();
    let lower = joined.to_ascii_lowercase();
    for alias in aliases {
        if !alias.is_empty() && lower.contains(&format!("@{}", alias.to_ascii_lowercase())) {
            mentions_bot = true;
        }
    }

    (joined, mentions_bot, reply_to_event_id, attachments)
}

fn strip_cq_codes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("[CQ:") {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        if let Some(end) = after.find(']') {
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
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

fn map_emoji_to_qq_face(emoji: &str) -> &'static str {
    match emoji {
        "👍" => "76",
        "❤️" | "❤" => "66",
        "😂" | "🤣" => "182",
        "👀" => "289",
        _ => "76",
    }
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
        assert_eq!(cq_ev.text.as_deref(), Some("测试CQ码"));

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
}
