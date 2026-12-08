use crate::core::seams::{
    GenerateTextInput, GenerateTextOutput, LlmSeam, SeamError, ToolCallContext, ToolLoopInput,
    ToolLoopOutput,
};
use crate::core::types::{DecisionMediaPart, TokenUsage};
use crate::harness::firewall::escape_xml_text;
use async_trait::async_trait;
use serde::Deserialize;
use std::time::Duration;

/// Configuration for `AnthropicCompatibleLlm` (`/v1/messages` with explicit KV-Cache breakpoints).
#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub temperature: f64,
    pub cache_breakpoints: Vec<String>,
    /// Optional custom HTTP headers (e.g. `anthropic-beta`, custom gateway auth headers).
    pub extra_headers: Vec<(String, String)>,
    /// Optional extra top-level JSON fields merged into outbound request bodies.
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    /// Optional per-profile request timeout override.
    pub timeout: Option<Duration>,
}

impl AnthropicConfig {
    pub fn new(
        endpoint: String,
        api_key: String,
        model: String,
        temperature: f64,
        cache_breakpoints: Vec<String>,
    ) -> Self {
        Self {
            endpoint,
            api_key,
            model,
            temperature,
            cache_breakpoints,
            extra_headers: Vec::new(),
            extra_body: None,
            timeout: None,
        }
    }
}

/// Anthropic Messages API client supporting:
/// - Explicit `cache_control: { type: "ephemeral" }` breakpoints on Zone 1, Zone 2, and Zone 3;
/// - `cache_read_input_tokens` telemetry surfaced in `TokenUsage.cached_tokens`;
/// - Multimodal image blocks for `LlmTier::Vision` (data URI base64 + public URL);
/// - Native multi-step `tool_use` / `tool_result` loop via `run_tool_loop`.
pub struct AnthropicCompatibleLlm {
    client: reqwest::Client,
    cfg: AnthropicConfig,
}

impl AnthropicCompatibleLlm {
    pub fn new(cfg: AnthropicConfig) -> Self {
        let timeout = cfg.timeout.unwrap_or(Duration::from_secs(90));
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client, cfg }
    }

    fn has_breakpoint(&self, zone: &str) -> bool {
        self.cfg
            .cache_breakpoints
            .iter()
            .any(|z| z.eq_ignore_ascii_case(zone))
    }
}

#[derive(Deserialize)]
struct AnthropicResp {
    content: Vec<AnthropicContentBlock>,
    stop_reason: Option<String>,
    usage: Option<AnthropicUsage>,
}

#[derive(Deserialize)]
struct AnthropicContentBlock {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    id: Option<String>,
    name: Option<String>,
    input: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct AnthropicUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
}

/// Builds the Anthropic Messages API payload with 4-Zone KV-Cache breakpoints (`zone1`, `zone2`, `zone3`).
pub fn build_anthropic_payload(
    cfg: &AnthropicConfig,
    input: &GenerateTextInput,
) -> serde_json::Value {
    let has_bp = |z: &str| {
        cfg.cache_breakpoints
            .iter()
            .any(|b| b.eq_ignore_ascii_case(z))
    };

    let mut system_blocks = Vec::new();
    if !input.prompt.static_prefix.trim().is_empty() {
        let mut z1 = serde_json::json!({
            "type": "text",
            "text": input.prompt.static_prefix,
        });
        if has_bp("zone1") {
            z1["cache_control"] = serde_json::json!({ "type": "ephemeral" });
        }
        system_blocks.push(z1);
    }
    if !input.prompt.low_freq_memory_block.trim().is_empty() {
        let mut z2 = serde_json::json!({
            "type": "text",
            "text": format!("<memory_index>\n{}\n</memory_index>", input.prompt.low_freq_memory_block),
        });
        if has_bp("zone2") {
            z2["cache_control"] = serde_json::json!({ "type": "ephemeral" });
        }
        system_blocks.push(z2);
    }

    let mut messages: Vec<serde_json::Value> = Vec::new();
    for turn in &input.prompt.transcript_turns {
        if turn.content.trim().is_empty() {
            continue;
        }
        let block = serde_json::json!({
            "type": "text",
            "text": turn.content,
        });
        // Merge consecutive same-role turns so Anthropic always sees strictly alternating roles
        if let Some(last) = messages.last_mut()
            && last["role"] == turn.role
            && let Some(arr) = last["content"].as_array_mut()
        {
            arr.push(block);
        } else {
            messages.push(serde_json::json!({
                "role": turn.role,
                "content": [block],
            }));
        }
    }

    // Place Zone 3 breakpoint on the last stable non-empty Zone 3 block (before Zone 4 volatile tail)
    if has_bp("zone3")
        && let Some(last_msg) = messages.last_mut()
        && let Some(arr) = last_msg["content"].as_array_mut()
        && let Some(last_blk) = arr.last_mut()
    {
        last_blk["cache_control"] = serde_json::json!({ "type": "ephemeral" });
    }

    // Anthropic `/v1/messages` strictly requires `messages[0].role == "user"` (rejects leading `assistant` with HTTP 400).
    // Step-compaction OFFSET, early recalls, or scheduled reminders can leave an assistant turn first -> prepend user anchor!
    if messages.first().is_some_and(|m| m["role"] == "assistant") {
        messages.insert(
            0,
            serde_json::json!({
                "role": "user",
                "content": [{ "type": "text", "text": "<context_continued/>" }],
            }),
        );
    }

    let mut tail_blocks: Vec<serde_json::Value> = Vec::new();
    if !input.prompt.transient_tail.trim().is_empty() {
        tail_blocks.push(serde_json::json!({
            "type": "text",
            "text": format!("<runtime_context_readonly>\n{}\n</runtime_context_readonly>", input.prompt.transient_tail),
        }));
    }
    for media in &input.media {
        if let Some(img_block) = media_to_anthropic_block(media) {
            tail_blocks.push(img_block);
        }
    }

    if !tail_blocks.is_empty() {
        if let Some(last) = messages.last_mut()
            && last["role"] == "user"
            && let Some(arr) = last["content"].as_array_mut()
        {
            arr.extend(tail_blocks);
        } else {
            messages.push(serde_json::json!({
                "role": "user",
                "content": tail_blocks,
            }));
        }
    }

    if messages.is_empty() {
        messages.push(serde_json::json!({
            "role": "user",
            "content": [{ "type": "text", "text": "(empty)" }],
        }));
    }

    let mut body = serde_json::json!({
        "model": cfg.model,
        "max_tokens": input.max_tokens,
        "temperature": cfg.temperature,
        "messages": messages,
    });
    if !system_blocks.is_empty() {
        body["system"] = serde_json::Value::Array(system_blocks);
    }
    if let Some(extra) = cfg.extra_body.as_ref()
        && let Some(obj) = body.as_object_mut()
    {
        for (k, v) in extra {
            if !matches!(k.as_str(), "model" | "messages" | "system") {
                obj.insert(k.clone(), v.clone());
            }
        }
    }
    body
}

fn media_to_anthropic_block(media: &DecisionMediaPart) -> Option<serde_json::Value> {
    let raw = media.data_or_url.trim();
    if raw.starts_with("data:") {
        // Parse `data:<mime>;base64,<payload>`
        let (header, b64) = raw.split_once(',')?;
        if !header.ends_with(";base64") {
            return None;
        }
        let mime = header
            .strip_prefix("data:")
            .and_then(|s| s.strip_suffix(";base64"))
            .unwrap_or(&media.mime_type);
        Some(serde_json::json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": b64,
            }
        }))
    } else if raw.starts_with("https://") {
        // Anthropic rejects plaintext `http://` image URLs; only HTTPS or System-0 base64 data URIs are permitted.
        Some(serde_json::json!({
            "type": "image",
            "source": {
                "type": "url",
                "url": raw,
            }
        }))
    } else {
        None
    }
}

#[async_trait]
impl LlmSeam for AnthropicCompatibleLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let body = build_anthropic_payload(&self.cfg, &input);
        let mut req = self
            .client
            .post(&self.cfg.endpoint)
            .header("anthropic-version", "2023-06-01");
        if !self.cfg.api_key.is_empty() {
            req = req.header("x-api-key", &self.cfg.api_key);
        }
        for (hk, hv) in &self.cfg.extra_headers {
            req = req.header(hk, hv);
        }
        let req = req.json(&body);

        let parsed: AnthropicResp = tokio::select! {
            _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
            res = async {
                let resp = req.send().await.map_err(|e| SeamError::Llm(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Llm(format!("HTTP {} from Anthropic API", resp.status())));
                }
                resp.json::<AnthropicResp>()
                    .await
                    .map_err(|e| SeamError::Llm(e.to_string()))
            } => res?,
        };

        let text = parsed
            .content
            .iter()
            .filter(|b| b.kind == "text")
            .filter_map(|b| b.text.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        let usage = parsed.usage.map_or_else(TokenUsage::default, |u| {
            let cached = u.cache_read_input_tokens.unwrap_or(0);
            let total_in =
                u.input_tokens.unwrap_or(0) + cached + u.cache_creation_input_tokens.unwrap_or(0);
            TokenUsage {
                input_tokens: total_in,
                cached_tokens: cached,
                output_tokens: u.output_tokens.unwrap_or(0),
            }
        });
        Ok(GenerateTextOutput { text, usage })
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        let defs = input.executor.definitions(input.effective_tier);
        let tools_json: Vec<serde_json::Value> = defs
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters_schema,
                })
            })
            .collect();

        let system_blocks = if input.system_prompt.trim().is_empty() {
            Vec::new()
        } else {
            let mut system_block = serde_json::json!({
                "type": "text",
                "text": input.system_prompt,
            });
            if self.has_breakpoint("zone1") {
                system_block["cache_control"] = serde_json::json!({ "type": "ephemeral" });
            }
            vec![system_block]
        };

        let mut initial_blocks = vec![serde_json::json!({ "type": "text", "text": input.goal })];
        for media in &input.media {
            if let Some(img_block) = media_to_anthropic_block(media) {
                initial_blocks.push(img_block);
            }
        }
        let mut messages: Vec<serde_json::Value> = vec![serde_json::json!({
            "role": "user",
            "content": initial_blocks,
        })];

        let ctx = ToolCallContext {
            active_scope: input.active_scope,
            channel_id: input.channel_id,
            trigger_event_id: input.trigger_event_id,
            source_event_ids: input.source_event_ids,
            requester_id: input.requester_id,
            effective_tier: input.effective_tier,
            search_depth: input.search_depth,
        };

        let max_steps = input.max_steps.clamp(1, 12);
        let mut total_usage = TokenUsage::default();
        let mut tools_called = Vec::new();
        let mut last_text = String::new();

        for step in 0..max_steps {
            if input.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
            let is_final_step = step + 1 == max_steps;
            let mut body = serde_json::json!({
                "model": self.cfg.model,
                "max_tokens": input.max_tokens,
                "temperature": self.cfg.temperature,
                "messages": messages,
            });
            if !system_blocks.is_empty() {
                body["system"] = serde_json::Value::Array(system_blocks.clone());
            }
            // Keep `tools` defined on the final step whenever prior steps invoked tools
            // (Anthropic requires `tools` whenever `tool_use`/`tool_result` blocks exist in `messages`),
            // and disable further tool calls via `tool_choice: { type: "none" }` so the model synthesizes cleanly.
            if !tools_json.is_empty() {
                if !is_final_step {
                    body["tools"] = serde_json::Value::Array(tools_json.clone());
                    body["tool_choice"] = serde_json::json!({ "type": "auto" });
                } else if !tools_called.is_empty() {
                    body["tools"] = serde_json::Value::Array(tools_json.clone());
                    body["tool_choice"] = serde_json::json!({ "type": "none" });
                }
            }

            if let Some(extra) = self.cfg.extra_body.as_ref()
                && let Some(obj) = body.as_object_mut()
            {
                for (k, v) in extra {
                    if !matches!(
                        k.as_str(),
                        "model" | "messages" | "system" | "tools" | "tool_choice"
                    ) {
                        obj.insert(k.clone(), v.clone());
                    }
                }
            }

            let mut req = self
                .client
                .post(&self.cfg.endpoint)
                .header("anthropic-version", "2023-06-01");
            if !self.cfg.api_key.is_empty() {
                req = req.header("x-api-key", &self.cfg.api_key);
            }
            for (hk, hv) in &self.cfg.extra_headers {
                req = req.header(hk, hv);
            }
            let req = req.json(&body);

            let parsed: AnthropicResp = tokio::select! {
                _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                res = async {
                    let resp = req.send().await.map_err(|e| SeamError::Llm(e.to_string()))?;
                    if !resp.status().is_success() {
                        return Err(SeamError::Llm(format!("HTTP {} from Anthropic tool loop", resp.status())));
                    }
                    resp.json::<AnthropicResp>()
                        .await
                        .map_err(|e| SeamError::Llm(e.to_string()))
                } => res?,
            };

            if let Some(u) = parsed.usage {
                let cached = u.cache_read_input_tokens.unwrap_or(0);
                total_usage.input_tokens += u.input_tokens.unwrap_or(0)
                    + cached
                    + u.cache_creation_input_tokens.unwrap_or(0);
                total_usage.cached_tokens += cached;
                total_usage.output_tokens += u.output_tokens.unwrap_or(0);
            }

            let mut assistant_blocks = Vec::new();
            let mut tool_calls = Vec::new();
            let mut step_texts = Vec::new();
            for blk in parsed.content {
                match blk.kind.as_str() {
                    "text" => {
                        let t = blk.text.unwrap_or_default();
                        // Never push empty text blocks (Anthropic rejects `text: ""` with HTTP 400!)
                        if !t.trim().is_empty() {
                            step_texts.push(t.clone());
                            assistant_blocks.push(serde_json::json!({ "type": "text", "text": t }));
                        }
                    }
                    "tool_use" => {
                        let id = blk.id.unwrap_or_else(|| format!("tu-{step}"));
                        let name = blk.name.unwrap_or_default();
                        let valid_input = matches!(blk.input, Some(serde_json::Value::Object(_)));
                        let echo_args = match blk.input {
                            Some(v) if v.is_object() => v,
                            _ => serde_json::json!({}),
                        };
                        assistant_blocks.push(serde_json::json!({
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": echo_args,
                        }));
                        tool_calls.push((id, name, echo_args, valid_input));
                    }
                    _ => {}
                }
            }
            if !step_texts.is_empty() {
                last_text = step_texts.join("\n");
            }

            if is_final_step
                || tool_calls.is_empty()
                || parsed.stop_reason.as_deref() != Some("tool_use")
            {
                return Ok(ToolLoopOutput {
                    text: last_text,
                    steps_used: step + 1,
                    tools_called,
                    usage: total_usage,
                });
            }

            messages.push(serde_json::json!({
                "role": "assistant",
                "content": assistant_blocks,
            }));

            let mut result_blocks = Vec::new();
            for (call_id, name, args, valid_input) in tool_calls {
                tools_called.push(name.clone());
                let (content, is_error) = if !valid_input {
                    (
                        format!(
                            "<tool_error name=\"{}\">malformed or null tool_use input (expected JSON object)</tool_error>",
                            escape_xml_text(&name)
                        ),
                        true,
                    )
                } else {
                    match input
                        .executor
                        .execute(&name, args, &ctx, input.cancel.clone())
                        .await
                    {
                        Ok(ok_str) => (
                            format!(
                                "<tool_result name=\"{}\">\n{}\n</tool_result>",
                                escape_xml_text(&name),
                                ok_str
                            ),
                            false,
                        ),
                        Err(err_str) => (
                            format!(
                                "<tool_error name=\"{}\">{}</tool_error>",
                                escape_xml_text(&name),
                                escape_xml_text(&err_str)
                            ),
                            true,
                        ),
                    }
                };
                result_blocks.push(serde_json::json!({
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content,
                    "is_error": is_error,
                }));
            }
            messages.push(serde_json::json!({
                "role": "user",
                "content": result_blocks,
            }));
        }

        Ok(ToolLoopOutput {
            text: last_text,
            steps_used: max_steps,
            tools_called,
            usage: total_usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{ChatTurn, FourZonePrompt, LlmTier};
    use std::sync::Arc;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn anthropic_payload_places_cache_control_breakpoints_on_zones_1_2_3_and_media() {
        let cfg = AnthropicConfig::new(
            "https://api.anthropic.com/v1/messages".into(),
            "test".into(),
            "claude-sonnet-5-5".into(),
            0.4,
            vec!["zone1".into(), "zone2".into(), "zone3".into()],
        );
        let input = GenerateTextInput {
            tier: LlmTier::Vision,
            prompt: FourZonePrompt {
                static_prefix: "ZONE1_PERSONA".into(),
                low_freq_memory_block: "ZONE2_MEMORY".into(),
                transcript_turns: vec![ChatTurn {
                    role: "user".into(),
                    content: "<msg>看看这张报错图</msg>".into(),
                }],
                transient_tail: "[粗粒度时间: 2026-12-04 12:00 UTC]".into(),
            },
            max_tokens: 300,
            media: vec![DecisionMediaPart {
                phash: "abc".into(),
                mime_type: "image/png".into(),
                data_or_url: "data:image/png;base64,iVBORw0KGgo=".into(),
            }],
            cancel: CancellationToken::new(),
        };

        let payload = build_anthropic_payload(&cfg, &input);
        assert_eq!(payload["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(payload["system"][1]["cache_control"]["type"], "ephemeral");
        assert_eq!(
            payload["messages"][0]["content"][0]["cache_control"]["type"],
            "ephemeral"
        );
        assert_eq!(payload["messages"][0]["content"][2]["type"], "image");
        assert_eq!(
            payload["messages"][0]["content"][2]["source"]["type"],
            "base64"
        );

        // Leading assistant turn (e.g. after step-compaction OFFSET) must prepend a synthetic user message!
        let leading_asst = GenerateTextInput {
            tier: LlmTier::Strong,
            prompt: FourZonePrompt {
                static_prefix: "Z1".into(),
                low_freq_memory_block: String::new(),
                transcript_turns: vec![
                    ChatTurn {
                        role: "assistant".into(),
                        content: "之前的回复".into(),
                    },
                    ChatTurn {
                        role: "user".into(),
                        content: "新问题".into(),
                    },
                ],
                transient_tail: String::new(),
            },
            max_tokens: 100,
            media: vec![DecisionMediaPart {
                phash: "http".into(),
                mime_type: "image/png".into(),
                data_or_url: "http://example.com/plain.png".into(), // Plaintext HTTP must be dropped!
            }],
            cancel: CancellationToken::new(),
        };
        let p2 = build_anthropic_payload(&cfg, &leading_asst);
        assert_eq!(p2["messages"][0]["role"], "user");
        assert_eq!(p2["messages"][1]["role"], "assistant");
        // Plaintext http:// image was dropped -> user message has only its text block
        assert_eq!(p2["messages"][2]["content"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn anthropic_tool_loop_keeps_tools_with_tool_choice_none_on_final_synthesis_step() {
        use crate::core::seams::{ToolExecutor, ToolSpec};
        use crate::core::types::{ActiveScope, TrustTier};
        use std::sync::Mutex;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct EchoTool;
        #[async_trait]
        impl ToolExecutor for EchoTool {
            fn definitions(&self, _tier: TrustTier) -> Vec<ToolSpec> {
                vec![ToolSpec {
                    name: "echo".into(),
                    description: "echo".into(),
                    parameters_schema: serde_json::json!({"type": "object"}),
                }]
            }
            async fn execute(
                &self,
                _tool_name: &str,
                _arguments: serde_json::Value,
                _ctx: &ToolCallContext,
                _cancel: CancellationToken,
            ) -> Result<String, String> {
                Ok("tool-output-ok".into())
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let captured_srv = Arc::clone(&captured);

        let srv = tokio::spawn(async move {
            for step in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len: Option<usize> = None;
                let mut header_end: Option<usize> = None;
                loop {
                    let n = sock.read(&mut tmp).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some(v) =
                                line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                content_len = v.trim().parse().ok();
                            }
                        }
                    }
                    if let (Some(he), Some(cl)) = (header_end, content_len)
                        && buf.len() >= he + cl
                    {
                        break;
                    }
                }
                let body_bytes = &buf[header_end.unwrap_or(buf.len())..];
                let req_json: serde_json::Value =
                    serde_json::from_slice(body_bytes).unwrap_or(serde_json::json!({}));
                captured_srv.lock().unwrap().push(req_json);

                let resp_body = if step == 0 {
                    serde_json::json!({
                        "content": [
                            { "type": "text", "text": "   " },
                            { "type": "tool_use", "id": "tu_1", "name": "echo", "input": {} }
                        ],
                        "stop_reason": "tool_use",
                        "usage": { "input_tokens": 50, "output_tokens": 10 }
                    })
                    .to_string()
                } else {
                    serde_json::json!({
                        "content": [{ "type": "text", "text": "final-synthesized-answer" }],
                        "stop_reason": "end_turn",
                        "usage": { "input_tokens": 80, "output_tokens": 12 }
                    })
                    .to_string()
                };
                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                sock.write_all(http_resp.as_bytes()).await.unwrap();
            }
        });

        let llm = AnthropicCompatibleLlm::new(AnthropicConfig::new(
            format!("http://{addr}/v1/messages"),
            "test-key".into(),
            "claude-sonnet-5-5".into(),
            0.2,
            vec!["zone1".into()],
        ));
        let out = llm
            .run_tool_loop(ToolLoopInput {
                tier: LlmTier::Strong,
                system_prompt: "SYS".into(),
                goal: "run echo".into(),
                media: vec![],
                active_scope: ActiveScope::group("qq", "1").unwrap(),
                channel_id: "1".into(),
                trigger_event_id: "e1".into(),
                source_event_ids: vec!["e1".into()],
                requester_id: "u1".into(),
                effective_tier: TrustTier::Member,
                search_depth: crate::core::seams::SearchDepth::Basic,
                executor: Arc::new(EchoTool),
                max_steps: 2,
                max_tokens: 200,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        srv.await.unwrap();

        assert_eq!(out.text, "final-synthesized-answer");
        assert_eq!(out.steps_used, 2);
        assert_eq!(out.tools_called, vec!["echo".to_string()]);

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0]["tool_choice"]["type"], "auto");
        // Final synthesis step MUST keep `tools` defined AND disable tool invocation via `tool_choice: {"type": "none"}`!
        assert!(reqs[1]["tools"].as_array().is_some_and(|a| a.len() == 1));
        assert_eq!(reqs[1]["tool_choice"]["type"], "none");
        // Assistant history message MUST NOT include empty whitespace-only text block!
        let asst_blocks = reqs[1]["messages"][1]["content"].as_array().unwrap();
        assert_eq!(asst_blocks.len(), 1);
        assert_eq!(asst_blocks[0]["type"], "tool_use");
    }
}
