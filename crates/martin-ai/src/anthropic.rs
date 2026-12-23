//! Anthropic Messages API (`/v1/messages`) [`ChatModel`] implementation.
//!
//! Maps [`CacheControl::Ephemeral`] directly onto `"cache_control": { "type": "ephemeral" }`
//! across system blocks, user/assistant content blocks, and tool results, without leaking
//! any social-agent prompt layout assumptions into `martin-ai`.

use crate::message::{
    CacheControl, ContentBlock, MediaSource, ModelMessage, ModelUsage, StopReason,
};
use crate::model::{AiError, ChatModel, ChatRequest, ChatResponse, ToolChoice};
use crate::stream::{ModelStream, SseParser, StreamEvent};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::time::Duration;

/// Configuration for [`AnthropicChatModel`].
#[derive(Debug, Clone)]
pub struct AnthropicModelConfig {
    pub provider_id: String,
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub default_temperature: f64,
    pub anthropic_version: String,
    pub extra_headers: Vec<(String, String)>,
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub timeout: Duration,
}

impl AnthropicModelConfig {
    pub fn new(
        endpoint: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            provider_id: "anthropic".to_string(),
            endpoint: endpoint.into(),
            api_key: api_key.into(),
            model: model.into(),
            default_temperature: 0.7,
            anthropic_version: "2023-06-01".to_string(),
            extra_headers: Vec::new(),
            extra_body: None,
            timeout: Duration::from_secs(90),
        }
    }

    pub fn with_provider_id(mut self, id: impl Into<String>) -> Self {
        self.provider_id = id.into();
        self
    }

    pub fn with_temperature(mut self, temp: f64) -> Self {
        self.default_temperature = temp;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

fn attach_cache(val: &mut serde_json::Value, cc: Option<CacheControl>) {
    if matches!(cc, Some(CacheControl::Ephemeral)) {
        val["cache_control"] = serde_json::json!({ "type": "ephemeral" });
    }
}

/// Builds an Anthropic `/v1/messages` JSON payload from a canonical [`ChatRequest`].
///
/// Automatically coalesces adjacent same-role turns (`user` + `tool_result`, or consecutive `user`
/// messages) into single block arrays so Anthropic's strict alternating-turn invariant holds.
pub fn build_anthropic_payload(
    cfg: &AnthropicModelConfig,
    req: &ChatRequest,
    stream: bool,
) -> serde_json::Value {
    let mut system_blocks: Vec<serde_json::Value> = Vec::new();
    let mut wire_msgs: Vec<(String, Vec<serde_json::Value>)> = Vec::new();

    let push_turn_blocks = |turns: &mut Vec<(String, Vec<serde_json::Value>)>,
                            role: &str,
                            blocks: Vec<serde_json::Value>| {
        if blocks.is_empty() {
            return;
        }
        if let Some((last_role, last_blocks)) = turns.last_mut()
            && last_role == role
        {
            last_blocks.extend(blocks);
            return;
        }
        turns.push((role.to_string(), blocks));
    };

    for msg in &req.messages {
        match msg {
            ModelMessage::System { blocks } => {
                for b in blocks {
                    if b.text.trim().is_empty() {
                        continue;
                    }
                    let mut obj = serde_json::json!({
                        "type": "text",
                        "text": b.text,
                    });
                    attach_cache(&mut obj, b.cache_control);
                    system_blocks.push(obj);
                }
            }
            ModelMessage::User { content } => {
                let mut blocks = Vec::new();
                for b in content {
                    match b {
                        ContentBlock::Text {
                            text,
                            cache_control,
                        } if !text.is_empty() => {
                            let mut obj = serde_json::json!({
                                "type": "text",
                                "text": text,
                            });
                            attach_cache(&mut obj, *cache_control);
                            blocks.push(obj);
                        }
                        ContentBlock::Image {
                            source,
                            cache_control,
                        } => {
                            let obj_opt = match source {
                                MediaSource::Base64 { media_type, data } => {
                                    Some(serde_json::json!({
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type,
                                            "data": data,
                                        }
                                    }))
                                }
                                MediaSource::Url { url } if url.starts_with("https://") => {
                                    Some(serde_json::json!({
                                        "type": "image",
                                        "source": {
                                            "type": "url",
                                            "url": url,
                                        }
                                    }))
                                }
                                MediaSource::Url { .. } => None,
                            };
                            if let Some(mut obj) = obj_opt {
                                attach_cache(&mut obj, *cache_control);
                                blocks.push(obj);
                            }
                        }
                        _ => {}
                    }
                }
                push_turn_blocks(&mut wire_msgs, "user", blocks);
            }
            ModelMessage::Assistant { content } => {
                let mut blocks = Vec::new();
                for b in content {
                    match b {
                        ContentBlock::Thinking {
                            thinking,
                            signature,
                        } if !thinking.is_empty() => {
                            let mut obj = serde_json::json!({
                                "type": "thinking",
                                "thinking": thinking,
                            });
                            if let Some(sig) = signature {
                                obj["signature"] = serde_json::Value::String(sig.clone());
                            }
                            blocks.push(obj);
                        }
                        ContentBlock::Text {
                            text,
                            cache_control,
                        } if !text.trim().is_empty() => {
                            let mut obj = serde_json::json!({
                                "type": "text",
                                "text": text,
                            });
                            attach_cache(&mut obj, *cache_control);
                            blocks.push(obj);
                        }
                        ContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                        } => {
                            let wire_input = if arguments.is_object() {
                                arguments.clone()
                            } else {
                                serde_json::json!({})
                            };
                            blocks.push(serde_json::json!({
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": wire_input,
                            }));
                        }
                        _ => {}
                    }
                }
                push_turn_blocks(&mut wire_msgs, "assistant", blocks);
            }
            ModelMessage::ToolResult {
                tool_call_id,
                content,
                is_error,
                cache_control,
                ..
            } => {
                let mut obj = serde_json::json!({
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": content,
                    "is_error": is_error,
                });
                attach_cache(&mut obj, *cache_control);
                push_turn_blocks(&mut wire_msgs, "user", vec![obj]);
            }
        }
    }

    if wire_msgs
        .first()
        .is_some_and(|(role, _)| role == "assistant")
    {
        wire_msgs.insert(
            0,
            (
                "user".to_string(),
                vec![serde_json::json!({ "type": "text", "text": "<context_continued/>" })],
            ),
        );
    }

    if wire_msgs.is_empty() {
        wire_msgs.push((
            "user".to_string(),
            vec![serde_json::json!({ "type": "text", "text": "." })],
        ));
    }

    let messages_json: Vec<serde_json::Value> = wire_msgs
        .into_iter()
        .map(|(role, content)| serde_json::json!({ "role": role, "content": content }))
        .collect();

    let mut payload = serde_json::json!({
        "model": cfg.model,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature.unwrap_or(cfg.default_temperature),
        "messages": messages_json,
        "stream": stream,
    });

    if !system_blocks.is_empty() {
        payload["system"] = serde_json::Value::Array(system_blocks);
    }

    if !req.tools.is_empty() {
        let tools_json: Vec<serde_json::Value> = req
            .tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters_schema,
                })
            })
            .collect();
        payload["tools"] = serde_json::Value::Array(tools_json);
        payload["tool_choice"] = match req.tool_choice {
            ToolChoice::Auto => serde_json::json!({ "type": "auto" }),
            ToolChoice::None => serde_json::json!({ "type": "none" }),
        };
    }

    if let (Some(extra), Some(obj)) = (&cfg.extra_body, payload.as_object_mut()) {
        for (k, v) in extra {
            if !matches!(
                k.as_str(),
                "model" | "messages" | "system" | "tools" | "tool_choice" | "max_tokens" | "stream"
            ) {
                obj.insert(k.clone(), v.clone());
            }
        }
    }

    payload
}

/// Anthropic Messages API [`ChatModel`] client.
pub struct AnthropicChatModel {
    client: reqwest::Client,
    cfg: AnthropicModelConfig,
}

impl AnthropicChatModel {
    pub fn new(cfg: AnthropicModelConfig) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(cfg.timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client, cfg }
    }

    pub fn config(&self) -> &AnthropicModelConfig {
        &self.cfg
    }

    fn prepare_request(&self, payload: &serde_json::Value) -> reqwest::RequestBuilder {
        let mut rb = self
            .client
            .post(&self.cfg.endpoint)
            .header("anthropic-version", &self.cfg.anthropic_version);
        if !self.cfg.api_key.trim().is_empty() {
            rb = rb.header("x-api-key", &self.cfg.api_key);
        }
        for (k, v) in &self.cfg.extra_headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        rb.json(payload)
    }
}

#[derive(Deserialize)]
struct AnthropicUsageWire {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
}

impl AnthropicUsageWire {
    fn into_usage(self) -> ModelUsage {
        let input = self.input_tokens.unwrap_or(0);
        let cache_read = self.cache_read_input_tokens.unwrap_or(0);
        let cache_write = self.cache_creation_input_tokens.unwrap_or(0);
        ModelUsage {
            prompt_tokens: input.saturating_add(cache_read).saturating_add(cache_write),
            completion_tokens: self.output_tokens.unwrap_or(0),
            cached_tokens: cache_read,
            cache_write_tokens: cache_write,
        }
    }
}

#[derive(Deserialize)]
struct AnthropicNonStreamResp {
    model: Option<String>,
    content: Vec<AnthropicWireBlock>,
    stop_reason: Option<String>,
    usage: Option<AnthropicUsageWire>,
}

#[derive(Deserialize)]
struct AnthropicWireBlock {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    thinking: Option<String>,
    signature: Option<String>,
    id: Option<String>,
    name: Option<String>,
    input: Option<serde_json::Value>,
}

fn map_stop_reason(raw: Option<&str>, has_tools: bool) -> StopReason {
    match raw {
        Some("tool_use") => StopReason::ToolUse,
        Some("max_tokens") => StopReason::MaxTokens,
        Some("stop_sequence") => StopReason::StopSequence,
        Some("end_turn") | None => {
            if has_tools {
                StopReason::ToolUse
            } else {
                StopReason::EndTurn
            }
        }
        Some(other) => StopReason::Unknown(other.to_string()),
    }
}

#[async_trait]
impl ChatModel for AnthropicChatModel {
    fn provider_id(&self) -> &str {
        &self.cfg.provider_id
    }

    fn model_id(&self) -> &str {
        &self.cfg.model
    }

    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, AiError> {
        if req.cancel.is_cancelled() {
            return Err(AiError::Cancelled);
        }
        let payload = build_anthropic_payload(&self.cfg, &req, false);
        let send_fut = self.prepare_request(&payload).send();

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AiError::Cancelled),
            res = send_fut => res.map_err(|e| {
                if e.is_timeout() {
                    AiError::Timeout(self.cfg.timeout.as_millis() as u64)
                } else {
                    AiError::Provider {
                        provider: self.cfg.provider_id.clone(),
                        status: e.status().map(|s| s.as_u16()),
                        message: e.to_string(),
                    }
                }
            })?,
        };

        let status = resp.status();
        if status.as_u16() == 429 {
            return Err(AiError::RateLimit {
                provider: self.cfg.provider_id.clone(),
                message: "HTTP 429 Too Many Requests".to_string(),
            });
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(AiError::Provider {
                provider: self.cfg.provider_id.clone(),
                status: Some(status.as_u16()),
                message: body,
            });
        }

        let parsed: AnthropicNonStreamResp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AiError::Cancelled),
            body = resp.json::<AnthropicNonStreamResp>() => body.map_err(|e| AiError::Serialization(e.to_string()))?,
        };

        let mut content = Vec::new();
        let mut has_tools = false;
        for b in parsed.content {
            match b.kind.as_str() {
                "thinking" => {
                    if let Some(thinking) = b.thinking.filter(|s| !s.is_empty()) {
                        content.push(ContentBlock::Thinking {
                            thinking,
                            signature: b.signature,
                        });
                    }
                }
                "text" => {
                    if let Some(text) = b.text.filter(|s| !s.trim().is_empty()) {
                        content.push(ContentBlock::text(text));
                    }
                }
                "tool_use" => {
                    if let (Some(id), Some(name)) = (b.id, b.name) {
                        has_tools = true;
                        let arguments = match b.input {
                            Some(v) if v.is_object() => v,
                            _ => serde_json::Value::String(
                                "malformed or null tool_use input (expected JSON object)"
                                    .to_string(),
                            ),
                        };
                        content.push(ContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                        });
                    }
                }
                _ => {}
            }
        }

        Ok(ChatResponse {
            content,
            stop_reason: map_stop_reason(parsed.stop_reason.as_deref(), has_tools),
            usage: parsed.usage.map(|u| u.into_usage()).unwrap_or_default(),
            model: parsed.model.unwrap_or_else(|| self.cfg.model.clone()),
        })
    }

    async fn stream(&self, req: ChatRequest) -> Result<ModelStream, AiError> {
        if req.cancel.is_cancelled() {
            return Err(AiError::Cancelled);
        }
        let payload = build_anthropic_payload(&self.cfg, &req, true);
        let send_fut = self.prepare_request(&payload).send();

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AiError::Cancelled),
            res = send_fut => res.map_err(|e| {
                if e.is_timeout() {
                    AiError::Timeout(self.cfg.timeout.as_millis() as u64)
                } else {
                    AiError::Provider {
                        provider: self.cfg.provider_id.clone(),
                        status: e.status().map(|s| s.as_u16()),
                        message: e.to_string(),
                    }
                }
            })?,
        };

        let status = resp.status();
        if status.as_u16() == 429 {
            return Err(AiError::RateLimit {
                provider: self.cfg.provider_id.clone(),
                message: "HTTP 429 Too Many Requests".to_string(),
            });
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(AiError::Provider {
                provider: self.cfg.provider_id.clone(),
                status: Some(status.as_u16()),
                message: body,
            });
        }

        let provider_id = self.cfg.provider_id.clone();
        let default_model = self.cfg.model.clone();
        let cancel = req.cancel.clone();
        let byte_stream = resp.bytes_stream();

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamEvent, AiError>>(64);
        tokio::spawn(async move {
            let mut parser = SseParser::new();
            let mut stop_reason: Option<String> = None;
            let mut tool_blocks: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
            let mut completed_tool_blocks: Vec<(usize, String, String, String)> = Vec::new();
            let mut has_tools = false;
            let mut stream = byte_stream;

            loop {
                let next_chunk = tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = tx.send(Err(AiError::Cancelled)).await;
                        return;
                    }
                    item = stream.next() => item,
                };

                let frames = match next_chunk {
                    Some(Ok(bytes)) => parser.feed(&bytes),
                    Some(Err(e)) => {
                        let _ = tx
                            .send(Err(AiError::Provider {
                                provider: provider_id,
                                status: None,
                                message: e.to_string(),
                            }))
                            .await;
                        return;
                    }
                    None => {
                        let tail = parser.finish();
                        if tail.is_empty() {
                            break;
                        }
                        tail
                    }
                };

                for frame in frames {
                    let Ok(val) = serde_json::from_str::<serde_json::Value>(&frame.data) else {
                        continue;
                    };
                    let ev_type = val
                        .get("type")
                        .and_then(|v| v.as_str())
                        .or(frame.event.as_deref())
                        .unwrap_or("");

                    match ev_type {
                        "message_start" => {
                            let model = val
                                .pointer("/message/model")
                                .and_then(|v| v.as_str())
                                .unwrap_or(&default_model)
                                .to_string();
                            let _ = tx.send(Ok(StreamEvent::MessageStart { model })).await;
                            if let Some(u_val) = val.pointer("/message/usage")
                                && let Ok(u) =
                                    serde_json::from_value::<AnthropicUsageWire>(u_val.clone())
                            {
                                let _ = tx.send(Ok(StreamEvent::Usage(u.into_usage()))).await;
                            }
                        }
                        "content_block_start" => {
                            let idx =
                                val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            if let Some(cb) = val.get("content_block")
                                && cb.get("type").and_then(|v| v.as_str()) == Some("tool_use")
                            {
                                has_tools = true;
                                let id = cb
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let name = cb
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                tool_blocks.insert(idx, (id.clone(), name.clone(), String::new()));
                                let _ = tx
                                    .send(Ok(StreamEvent::ToolCallStart {
                                        index: idx,
                                        id,
                                        name,
                                    }))
                                    .await;
                            }
                        }
                        "content_block_delta" => {
                            let idx =
                                val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            if let Some(delta) = val.get("delta") {
                                match delta.get("type").and_then(|v| v.as_str()) {
                                    Some("text_delta") => {
                                        if let Some(t) = delta.get("text").and_then(|v| v.as_str())
                                            && !t.is_empty()
                                        {
                                            let _ = tx
                                                .send(Ok(StreamEvent::TextDelta(t.to_string())))
                                                .await;
                                        }
                                    }
                                    Some("thinking_delta") => {
                                        if let Some(t) =
                                            delta.get("thinking").and_then(|v| v.as_str())
                                            && !t.is_empty()
                                        {
                                            let _ = tx
                                                .send(Ok(StreamEvent::ThinkingDelta(t.to_string())))
                                                .await;
                                        }
                                    }
                                    Some("input_json_delta") => {
                                        if let Some(part) =
                                            delta.get("partial_json").and_then(|v| v.as_str())
                                            && !part.is_empty()
                                        {
                                            if let Some(entry) = tool_blocks.get_mut(&idx) {
                                                entry.2.push_str(part);
                                            }
                                            let _ = tx
                                                .send(Ok(StreamEvent::ToolCallDelta {
                                                    index: idx,
                                                    arguments_delta: part.to_string(),
                                                }))
                                                .await;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        "content_block_stop" => {
                            let idx =
                                val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            if let Some((id, name, args_raw)) = tool_blocks.remove(&idx) {
                                completed_tool_blocks.push((idx, id, name, args_raw));
                            }
                        }
                        "message_delta" => {
                            if let Some(sr) =
                                val.pointer("/delta/stop_reason").and_then(|v| v.as_str())
                            {
                                stop_reason = Some(sr.to_string());
                            }
                            if let Some(out_toks) =
                                val.pointer("/usage/output_tokens").and_then(|v| v.as_u64())
                            {
                                let _ = tx
                                    .send(Ok(StreamEvent::Usage(ModelUsage {
                                        completion_tokens: out_toks as u32,
                                        ..ModelUsage::default()
                                    })))
                                    .await;
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Drain any unclosed tool_use blocks (e.g. abrupt EOF or max_tokens truncation)
            // and validate all tool arguments once `stop_reason` is known.
            for (idx, (id, name, args_raw)) in tool_blocks {
                completed_tool_blocks.push((idx, id, name, args_raw));
            }
            let truncated_by_length = stop_reason.as_deref() == Some("max_tokens");
            for (idx, id, name, args_raw) in completed_tool_blocks {
                let arguments = crate::stream::parse_tool_arguments(&args_raw, truncated_by_length);
                let _ = tx
                    .send(Ok(StreamEvent::ToolCallEnd {
                        index: idx,
                        id,
                        name,
                        arguments,
                    }))
                    .await;
            }

            let _ = tx
                .send(Ok(StreamEvent::MessageEnd {
                    stop_reason: map_stop_reason(stop_reason.as_deref(), has_tools),
                }))
                .await;
        });

        let out_stream = futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Box::pin(out_stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::SystemBlock;

    #[test]
    fn maps_ephemeral_cache_breakpoints_and_coalesces_turns() {
        let cfg = AnthropicModelConfig::new("https://api.anthropic.com/v1/messages", "k", "claude");
        let req = ChatRequest::new(
            vec![
                ModelMessage::system_blocks(vec![
                    SystemBlock::cached("Zone 1 static persona"),
                    SystemBlock::cached("Zone 2 scoped index"),
                ]),
                ModelMessage::user_text("Turn 1"),
                ModelMessage::assistant_cached_text("Reply 1"),
                ModelMessage::user_text("Volatile tail"),
                ModelMessage::user_text("Current burst"),
            ],
            512,
        );

        let payload = build_anthropic_payload(&cfg, &req, false);
        assert_eq!(payload["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(payload["system"][1]["cache_control"]["type"], "ephemeral");
        // Consecutive user turns at the end are coalesced into one `user` turn with 2 blocks!
        assert_eq!(payload["messages"].as_array().unwrap().len(), 3);
        assert_eq!(
            payload["messages"][1]["content"][0]["cache_control"]["type"],
            "ephemeral"
        );
        assert_eq!(
            payload["messages"][2]["content"].as_array().unwrap().len(),
            2
        );
    }
}
