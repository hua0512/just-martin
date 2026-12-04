use crate::core::seams::{
    GenerateTextInput, GenerateTextOutput, LlmSeam, SeamError, ToolCallContext, ToolLoopInput,
    ToolLoopOutput,
};
use crate::core::types::{DecisionMediaPart, LlmTier, TokenUsage};
use crate::harness::firewall::escape_xml_text;
use async_trait::async_trait;
use serde::Deserialize;
use std::sync::Arc;
use std::time::Duration;

/// Configuration for `AnthropicCompatibleLlm` (`/v1/messages` with explicit KV-Cache breakpoints).
#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub temperature: f64,
    pub cache_breakpoints: Vec<String>,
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
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(90))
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
    let turns = &input.prompt.transcript_turns;
    for (idx, turn) in turns.iter().enumerate() {
        let is_last_turn = idx + 1 == turns.len();
        let mut block = serde_json::json!({
            "type": "text",
            "text": turn.content,
        });
        // Place Zone 3 breakpoint on the last stable Zone 3 turn (before Zone 4 volatile tail)
        if is_last_turn && has_bp("zone3") {
            block["cache_control"] = serde_json::json!({ "type": "ephemeral" });
        }
        messages.push(serde_json::json!({
            "role": turn.role,
            "content": [block],
        }));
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

    serde_json::json!({
        "model": cfg.model,
        "max_tokens": input.max_tokens,
        "temperature": cfg.temperature,
        "system": system_blocks,
        "messages": messages,
    })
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
    } else if raw.starts_with("https://") || raw.starts_with("http://") {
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
        let req = self
            .client
            .post(&self.cfg.endpoint)
            .header("x-api-key", &self.cfg.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body);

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

        let mut system_block = serde_json::json!({
            "type": "text",
            "text": input.system_prompt,
        });
        if self.has_breakpoint("zone1") {
            system_block["cache_control"] = serde_json::json!({ "type": "ephemeral" });
        }

        let mut messages: Vec<serde_json::Value> = vec![serde_json::json!({
            "role": "user",
            "content": [{ "type": "text", "text": input.goal }],
        })];

        let ctx = ToolCallContext {
            active_scope: input.active_scope,
            channel_id: input.channel_id,
            trigger_event_id: input.trigger_event_id,
            requester_id: input.requester_id,
            effective_tier: input.effective_tier,
        };

        let max_steps = input.max_steps.clamp(1, 12);
        let mut total_usage = TokenUsage::default();
        let mut tools_called = Vec::new();
        let mut last_text = String::new();

        for step in 0..max_steps {
            if input.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
            let mut body = serde_json::json!({
                "model": self.cfg.model,
                "max_tokens": input.max_tokens,
                "temperature": self.cfg.temperature,
                "system": [system_block.clone()],
                "messages": messages,
            });
            if !tools_json.is_empty() {
                body["tools"] = serde_json::Value::Array(tools_json.clone());
            }

            let req = self
                .client
                .post(&self.cfg.endpoint)
                .header("x-api-key", &self.cfg.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body);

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
                        step_texts.push(t.clone());
                        assistant_blocks.push(serde_json::json!({ "type": "text", "text": t }));
                    }
                    "tool_use" => {
                        let id = blk.id.unwrap_or_else(|| format!("tu-{step}"));
                        let name = blk.name.unwrap_or_default();
                        let args = blk.input.unwrap_or(serde_json::json!({}));
                        assistant_blocks.push(serde_json::json!({
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": args,
                        }));
                        tool_calls.push((id, name, args));
                    }
                    _ => {}
                }
            }
            if !step_texts.is_empty() {
                last_text = step_texts.join("\n");
            }

            if tool_calls.is_empty() || parsed.stop_reason.as_deref() != Some("tool_use") {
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
            for (call_id, name, args) in tool_calls {
                tools_called.push(name.clone());
                let (content, is_error) = match input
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

/// Multi-provider `LlmSeam` router pairing heterogeneous Fast (`VoiceFast`), Strong (`WorkerStrong`),
/// and Vision (`LlmTier::Vision`) backends behind the single Seam 3 trait
/// (e.g., DeepSeek `OpenAiCompatibleLlm` for Fast + Claude `AnthropicCompatibleLlm` for Strong/Vision).
pub struct TieredLlmRouter {
    fast: Arc<dyn LlmSeam>,
    strong: Arc<dyn LlmSeam>,
    vision: Arc<dyn LlmSeam>,
}

impl TieredLlmRouter {
    pub fn new(fast: Arc<dyn LlmSeam>, strong: Arc<dyn LlmSeam>, vision: Arc<dyn LlmSeam>) -> Self {
        Self {
            fast,
            strong,
            vision,
        }
    }
}

#[async_trait]
impl LlmSeam for TieredLlmRouter {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        match input.tier {
            LlmTier::Fast => self.fast.generate_text(input).await,
            LlmTier::Strong => self.strong.generate_text(input).await,
            LlmTier::Vision => self.vision.generate_text(input).await,
        }
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        self.strong.run_tool_loop(input).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{ChatTurn, FourZonePrompt};
    use tokio_util::sync::CancellationToken;

    #[test]
    fn anthropic_payload_places_cache_control_breakpoints_on_zones_1_2_3_and_media() {
        let cfg = AnthropicConfig {
            endpoint: "https://api.anthropic.com/v1/messages".into(),
            api_key: "test".into(),
            model: "claude-sonnet-5-5".into(),
            temperature: 0.4,
            cache_breakpoints: vec!["zone1".into(), "zone2".into(), "zone3".into()],
        };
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
    }
}
