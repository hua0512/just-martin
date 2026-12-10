//! OpenAI-compatible (`/v1/chat/completions`) [`ChatModel`] implementation.
//!
//! Supports OpenAI, DeepSeek (`reasoning_content` + `prompt_cache_hit_tokens`), OpenRouter,
//! DashScope, Groq, and local vLLM/Ollama/SGLang gateways in both JSON `complete` and SSE `stream` modes.

use crate::message::{ContentBlock, ModelMessage, ModelUsage, StopReason, ToolDefinition};
use crate::model::{AiError, ChatModel, ChatRequest, ChatResponse, ToolChoice};
use crate::stream::{ModelStream, SseParser, StreamEvent};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::time::Duration;

/// Configuration for [`OpenAiChatModel`].
#[derive(Debug, Clone)]
pub struct OpenAiModelConfig {
    pub provider_id: String,
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub default_temperature: f64,
    pub extra_headers: Vec<(String, String)>,
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub timeout: Duration,
}

impl OpenAiModelConfig {
    pub fn new(
        endpoint: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            provider_id: "openai-compatible".to_string(),
            endpoint: endpoint.into(),
            api_key: api_key.into(),
            model: model.into(),
            default_temperature: 0.7,
            extra_headers: Vec::new(),
            extra_body: None,
            timeout: Duration::from_secs(60),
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

/// Builds an OpenAI `/v1/chat/completions` JSON payload from a canonical [`ChatRequest`].
pub fn build_openai_payload(
    cfg: &OpenAiModelConfig,
    req: &ChatRequest,
    stream: bool,
) -> serde_json::Value {
    let mut wire_msgs: Vec<serde_json::Value> = Vec::with_capacity(req.messages.len());

    for msg in &req.messages {
        match msg {
            ModelMessage::System { blocks } => {
                let joined: String = blocks
                    .iter()
                    .map(|b| b.text.as_str())
                    .filter(|t| !t.trim().is_empty())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                if !joined.is_empty() {
                    wire_msgs.push(serde_json::json!({
                        "role": "system",
                        "content": joined,
                    }));
                }
            }
            ModelMessage::User { content } => {
                let has_image = content
                    .iter()
                    .any(|b| matches!(b, ContentBlock::Image { .. }));
                if !has_image {
                    let text: String = content
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    wire_msgs.push(serde_json::json!({
                        "role": "user",
                        "content": text,
                    }));
                } else {
                    let mut parts = Vec::new();
                    for block in content {
                        match block {
                            ContentBlock::Text { text, .. } if !text.is_empty() => {
                                parts.push(serde_json::json!({
                                    "type": "text",
                                    "text": text,
                                }));
                            }
                            ContentBlock::Image { source, .. } => {
                                parts.push(serde_json::json!({
                                    "type": "image_url",
                                    "image_url": {
                                        "url": source.to_url_or_data_uri(),
                                    }
                                }));
                            }
                            _ => {}
                        }
                    }
                    wire_msgs.push(serde_json::json!({
                        "role": "user",
                        "content": parts,
                    }));
                }
            }
            ModelMessage::Assistant { content } => {
                let text: String = content
                    .iter()
                    .filter_map(|b| match b {
                        ContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                let tool_calls: Vec<serde_json::Value> = content
                    .iter()
                    .filter_map(|b| match b {
                        ContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                        } => {
                            let wire_args = if arguments.is_object() {
                                serde_json::to_string(arguments)
                                    .unwrap_or_else(|_| "{}".to_string())
                            } else {
                                "{}".to_string()
                            };
                            Some(serde_json::json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": wire_args,
                                }
                            }))
                        }
                        _ => None,
                    })
                    .collect();

                if tool_calls.is_empty() {
                    wire_msgs.push(serde_json::json!({
                        "role": "assistant",
                        "content": text,
                    }));
                } else {
                    // Use `null` when assistant text is empty alongside `tool_calls` for strict OpenAI/vLLM compatibility.
                    let content_val = if text.is_empty() {
                        serde_json::Value::Null
                    } else {
                        serde_json::Value::String(text)
                    };
                    wire_msgs.push(serde_json::json!({
                        "role": "assistant",
                        "content": content_val,
                        "tool_calls": tool_calls,
                    }));
                }
            }
            ModelMessage::ToolResult {
                tool_call_id,
                content,
                ..
            } => {
                wire_msgs.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": content,
                }));
            }
        }
    }

    let mut payload = serde_json::json!({
        "model": cfg.model,
        "messages": wire_msgs,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature.unwrap_or(cfg.default_temperature),
        "stream": stream,
    });

    if stream {
        payload["stream_options"] = serde_json::json!({ "include_usage": true });
    }

    if !req.tools.is_empty() {
        let tools_json: Vec<serde_json::Value> = req.tools.iter().map(tool_to_openai).collect();
        payload["tools"] = serde_json::Value::Array(tools_json);
        payload["tool_choice"] = match req.tool_choice {
            ToolChoice::Auto => serde_json::json!("auto"),
            ToolChoice::None => serde_json::json!("none"),
        };
    }

    if let (Some(extra), Some(obj)) = (&cfg.extra_body, payload.as_object_mut()) {
        for (k, v) in extra {
            if !matches!(
                k.as_str(),
                "model" | "messages" | "tools" | "tool_choice" | "max_tokens" | "stream"
            ) {
                obj.insert(k.clone(), v.clone());
            }
        }
    }

    payload
}

fn tool_to_openai(t: &ToolDefinition) -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters_schema,
        }
    })
}

/// OpenAI-compatible [`ChatModel`] client.
pub struct OpenAiChatModel {
    client: reqwest::Client,
    cfg: OpenAiModelConfig,
}

impl OpenAiChatModel {
    pub fn new(cfg: OpenAiModelConfig) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(cfg.timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client, cfg }
    }

    pub fn config(&self) -> &OpenAiModelConfig {
        &self.cfg
    }

    fn prepare_request(&self, payload: &serde_json::Value) -> reqwest::RequestBuilder {
        let mut rb = self.client.post(&self.cfg.endpoint);
        if !self.cfg.api_key.trim().is_empty() {
            rb = rb.bearer_auth(&self.cfg.api_key);
        }
        for (k, v) in &self.cfg.extra_headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        rb.json(payload)
    }
}

#[derive(Deserialize)]
struct OpenAiUsageWire {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    prompt_cache_hit_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
    prompt_tokens_details: Option<OpenAiPromptDetails>,
}

#[derive(Deserialize)]
struct OpenAiPromptDetails {
    cached_tokens: Option<u32>,
}

impl OpenAiUsageWire {
    fn into_usage(self) -> ModelUsage {
        let cached = [
            self.prompt_tokens_details.and_then(|d| d.cached_tokens),
            self.prompt_cache_hit_tokens,
            self.cache_read_input_tokens,
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);
        ModelUsage {
            prompt_tokens: self.prompt_tokens.unwrap_or(0),
            completion_tokens: self.completion_tokens.unwrap_or(0),
            cached_tokens: cached,
            cache_write_tokens: self.cache_creation_input_tokens.unwrap_or(0),
        }
    }
}

fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct OpenAiNonStreamResp {
    model: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsageWire>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiRespMsg,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiRespMsg {
    content: Option<String>,
    reasoning_content: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    tool_calls: Vec<OpenAiWireToolCall>,
}

#[derive(Deserialize)]
struct OpenAiWireToolCall {
    #[serde(default, deserialize_with = "de_null_default")]
    id: String,
    function: OpenAiWireFn,
}

#[derive(Deserialize)]
struct OpenAiWireFn {
    #[serde(default, deserialize_with = "de_null_default")]
    name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    arguments: String,
}

#[derive(Deserialize)]
struct OpenAiStreamChunk {
    model: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    choices: Vec<OpenAiStreamChoice>,
    usage: Option<OpenAiUsageWire>,
}

#[derive(Deserialize)]
struct OpenAiStreamChoice {
    delta: Option<OpenAiStreamDelta>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiStreamDelta {
    content: Option<String>,
    reasoning_content: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    tool_calls: Vec<OpenAiStreamToolCallDelta>,
}

#[derive(Deserialize)]
struct OpenAiStreamToolCallDelta {
    index: Option<usize>,
    id: Option<String>,
    function: Option<OpenAiStreamFnDelta>,
}

#[derive(Deserialize)]
struct OpenAiStreamFnDelta {
    name: Option<String>,
    arguments: Option<String>,
}

fn map_finish_reason(raw: Option<&str>, has_tools: bool) -> StopReason {
    match raw {
        Some("tool_calls") => StopReason::ToolUse,
        Some("length") => StopReason::MaxTokens,
        Some("stop") if has_tools => StopReason::ToolUse,
        Some("stop") | None => {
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
impl ChatModel for OpenAiChatModel {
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
        let payload = build_openai_payload(&self.cfg, &req, false);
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

        let raw_body: String = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AiError::Cancelled),
            body = resp.text() => body.map_err(|e| AiError::Serialization(e.to_string()))?,
        };
        let parsed: OpenAiNonStreamResp = serde_json::from_str(&raw_body).map_err(|e| {
            let preview: String = raw_body.chars().take(200).collect();
            AiError::Serialization(format!("{e} (body_preview={preview:?})"))
        })?;

        let choice = parsed.choices.into_iter().next().ok_or_else(|| {
            AiError::Serialization("empty `choices` array in OpenAI response".to_string())
        })?;

        let mut content = Vec::new();
        if let Some(thinking) = choice.message.reasoning_content.filter(|s| !s.is_empty()) {
            content.push(ContentBlock::Thinking {
                thinking,
                signature: None,
            });
        }
        if let Some(text) = choice.message.content.filter(|s| !s.is_empty()) {
            content.push(ContentBlock::text(text));
        }
        let has_tools = !choice.message.tool_calls.is_empty();
        let truncated_by_length = choice.finish_reason.as_deref() == Some("length");
        for tc in choice.message.tool_calls {
            let arguments =
                crate::stream::parse_tool_arguments(&tc.function.arguments, truncated_by_length);
            content.push(ContentBlock::ToolCall {
                id: tc.id,
                name: tc.function.name,
                arguments,
            });
        }

        Ok(ChatResponse {
            content,
            stop_reason: map_finish_reason(choice.finish_reason.as_deref(), has_tools),
            usage: parsed.usage.map(|u| u.into_usage()).unwrap_or_default(),
            model: parsed.model.unwrap_or_else(|| self.cfg.model.clone()),
        })
    }

    async fn stream(&self, req: ChatRequest) -> Result<ModelStream, AiError> {
        if req.cancel.is_cancelled() {
            return Err(AiError::Cancelled);
        }
        let payload = build_openai_payload(&self.cfg, &req, true);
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
            let mut started = false;
            let mut finish_reason: Option<String> = None;
            let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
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
                    if frame.data.trim() == "[DONE]" {
                        continue;
                    }
                    let Ok(chunk) = serde_json::from_str::<OpenAiStreamChunk>(&frame.data) else {
                        continue;
                    };
                    if !started {
                        started = true;
                        let _ = tx
                            .send(Ok(StreamEvent::MessageStart {
                                model: chunk.model.unwrap_or_else(|| default_model.clone()),
                            }))
                            .await;
                    }
                    if let Some(u) = chunk.usage {
                        let _ = tx.send(Ok(StreamEvent::Usage(u.into_usage()))).await;
                    }
                    for choice in chunk.choices {
                        if let Some(fr) = choice.finish_reason {
                            finish_reason = Some(fr);
                        }
                        if let Some(delta) = choice.delta {
                            if let Some(t) = delta.reasoning_content.filter(|s| !s.is_empty()) {
                                let _ = tx.send(Ok(StreamEvent::ThinkingDelta(t))).await;
                            }
                            if let Some(c) = delta.content.filter(|s| !s.is_empty()) {
                                let _ = tx.send(Ok(StreamEvent::TextDelta(c))).await;
                            }
                            for tc in delta.tool_calls {
                                let idx = tc.index.unwrap_or(0);
                                let is_new = !tool_acc.contains_key(&idx);
                                let entry = tool_acc.entry(idx).or_default();
                                if let Some(id) = tc.id.filter(|s| !s.is_empty()) {
                                    entry.0 = id;
                                }
                                if let Some(ref f) = tc.function {
                                    if let Some(ref name) = f.name
                                        && !name.is_empty()
                                    {
                                        entry.1.push_str(name);
                                    }
                                    if is_new {
                                        let _ = tx
                                            .send(Ok(StreamEvent::ToolCallStart {
                                                index: idx,
                                                id: entry.0.clone(),
                                                name: entry.1.clone(),
                                            }))
                                            .await;
                                    }
                                    if let Some(ref args) = f.arguments
                                        && !args.is_empty()
                                    {
                                        entry.2.push_str(args);
                                        let _ = tx
                                            .send(Ok(StreamEvent::ToolCallDelta {
                                                index: idx,
                                                arguments_delta: args.clone(),
                                            }))
                                            .await;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if !started {
                let _ = tx
                    .send(Ok(StreamEvent::MessageStart {
                        model: default_model,
                    }))
                    .await;
            }

            let has_tools = !tool_acc.is_empty();
            let truncated_by_length = finish_reason.as_deref() == Some("length");
            for (idx, (id, name, args_raw)) in tool_acc {
                let arguments =
                    crate::stream::parse_tool_arguments(&args_raw, truncated_by_length);
                let _ = tx
                    .send(Ok(StreamEvent::ToolCallEnd {
                        index: idx,
                        id: if id.is_empty() {
                            format!("call_{idx}")
                        } else {
                            id
                        },
                        name,
                        arguments,
                    }))
                    .await;
            }

            let _ = tx
                .send(Ok(StreamEvent::MessageEnd {
                    stop_reason: map_finish_reason(finish_reason.as_deref(), has_tools),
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

    #[test]
    fn assistant_tool_calls_emit_null_content_when_empty() {
        let cfg = OpenAiModelConfig::new("https://api.example.com/v1/chat/completions", "k", "m");
        let req = ChatRequest::new(
            vec![
                ModelMessage::system("sys"),
                ModelMessage::user_text("hi"),
                ModelMessage::Assistant {
                    content: vec![ContentBlock::tool_call(
                        "call_1",
                        "web_search",
                        serde_json::json!({"q": "rust"}),
                    )],
                },
                ModelMessage::tool_result("call_1", "web_search", "hit", false),
            ],
            256,
        );
        let payload = build_openai_payload(&cfg, &req, false);
        assert!(payload["messages"][2]["content"].is_null());
        assert_eq!(
            payload["messages"][2]["tool_calls"][0]["function"]["name"],
            "web_search"
        );
        assert_eq!(payload["messages"][3]["role"], "tool");
    }

    #[test]
    fn deserializes_explicit_null_tool_calls_in_non_stream_and_stream_responses() {
        // Many OpenAI-compatible proxies emit `"tool_calls": null` when the assistant replies with
        // text during a tool-enabled request; both non-stream and stream decoders must handle it.
        let non_stream_json = r#"{
            "id": "abc",
            "model": "deepseek-v4-1-flash",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": { "role": "assistant", "tool_calls": null, "content": "Hi!" }
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": { "cached_tokens": 0 } }
        }"#;
        let parsed: OpenAiNonStreamResp = serde_json::from_str(non_stream_json).unwrap();
        assert_eq!(parsed.choices.len(), 1);
        assert_eq!(parsed.choices[0].message.content.as_deref(), Some("Hi!"));
        assert!(parsed.choices[0].message.tool_calls.is_empty());

        let stream_json = r#"{
            "model": "deepseek-v4-1-flash",
            "choices": [{
                "delta": { "content": "Hi!", "tool_calls": null },
                "finish_reason": null
            }]
        }"#;
        let chunk: OpenAiStreamChunk = serde_json::from_str(stream_json).unwrap();
        assert_eq!(chunk.choices.len(), 1);
        let delta = chunk.choices[0].delta.as_ref().unwrap();
        assert_eq!(delta.content.as_deref(), Some("Hi!"));
        assert!(delta.tool_calls.is_empty());
    }
}
