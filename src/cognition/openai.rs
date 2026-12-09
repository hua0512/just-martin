//! OpenAI-compatible HTTP LlmSeam implementation and offline MockFastLlm.

use crate::core::seams::{
    GenerateTextInput, GenerateTextOutput, LlmSeam, SeamError, ToolCallContext, ToolLoopInput,
    ToolLoopOutput,
};
use crate::core::types::{LlmTier, TokenUsage};
use crate::harness::firewall::escape_xml_text;
use async_trait::async_trait;
use serde::Deserialize;
use std::time::Duration;

/// Configuration for one LLM tier (`VoiceFast`, `WorkerStrong`, or `Vision`).
#[derive(Debug, Clone)]
pub struct LlmTierConfig {
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub temperature: f64,
    /// Optional custom HTTP headers (e.g. OpenRouter `HTTP-Referer`/`X-Title`, Azure `api-key`).
    pub extra_headers: Vec<(String, String)>,
    /// Optional extra top-level JSON fields merged into outbound request bodies (e.g. `provider`, `reasoning_effort`).
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    /// Optional per-profile request timeout override.
    pub timeout: Option<Duration>,
}

impl LlmTierConfig {
    pub fn new(endpoint: String, api_key: String, model: String, temperature: f64) -> Self {
        Self {
            endpoint,
            api_key,
            model,
            temperature,
            extra_headers: Vec::new(),
            extra_body: None,
            timeout: None,
        }
    }
}

/// Real OpenAI-compatible HTTP client supporting:
/// - Separate `Fast` (VoiceFast, 30s timeout) and `Strong`/`Vision` (90s timeout) tiers;
/// - Full-body Barge-in cancellation;
/// - `cached_tokens` telemetry across OpenAI (`prompt_tokens_details.cached_tokens`),
///   DeepSeek (`prompt_cache_hit_tokens`), and Anthropic-proxy (`cache_read_input_tokens`) schemas;
/// - Multimodal `image_url` blocks for `LlmTier::Vision` (receives verified `data:image/...;base64,...`);
/// - Multi-step function-calling `run_tool_loop` with tool-disabled final-step synthesis and strict `null` content.
pub struct OpenAiCompatibleLlm {
    fast_client: reqwest::Client,
    strong_client: reqwest::Client,
    fast: LlmTierConfig,
    strong: LlmTierConfig,
}

impl OpenAiCompatibleLlm {
    pub fn new(endpoint: String, api_key: String, model: String, temperature: f64) -> Self {
        let fast = LlmTierConfig::new(
            endpoint.clone(),
            api_key.clone(),
            model.clone(),
            temperature,
        );
        let strong = LlmTierConfig::new(endpoint, api_key, model, temperature.min(0.4));
        Self::with_tiers(fast, strong)
    }

    pub fn single(cfg: LlmTierConfig) -> Self {
        Self::with_tiers(cfg.clone(), cfg)
    }

    pub fn with_tiers(fast: LlmTierConfig, strong: LlmTierConfig) -> Self {
        let fast_timeout = fast.timeout.unwrap_or(Duration::from_secs(30));
        let strong_timeout = strong.timeout.unwrap_or(Duration::from_secs(90));
        let fast_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(fast_timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let strong_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(strong_timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            fast_client,
            strong_client,
            fast,
            strong,
        }
    }

    pub fn config_for_tier(&self, tier: LlmTier) -> &LlmTierConfig {
        match tier {
            LlmTier::Fast => &self.fast,
            LlmTier::FastTools | LlmTier::Strong | LlmTier::Vision | LlmTier::Dreaming => {
                &self.strong
            }
        }
    }

    fn client_for_tier(&self, tier: LlmTier) -> &reqwest::Client {
        match tier {
            LlmTier::Fast | LlmTier::FastTools => &self.fast_client,
            LlmTier::Strong | LlmTier::Vision | LlmTier::Dreaming => &self.strong_client,
        }
    }
}

#[derive(Deserialize)]
struct ChatCompletionResp {
    choices: Vec<ChatChoice>,
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessageResp,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChatMessageResp {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Deserialize, Clone)]
struct OpenAiToolCall {
    id: String,
    function: OpenAiFunctionCall,
}

#[derive(Deserialize, Clone)]
struct OpenAiFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct ChatPromptTokensDetails {
    cached_tokens: Option<u32>,
}

#[derive(Deserialize)]
pub(super) struct ChatUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    prompt_cache_hit_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    prompt_tokens_details: Option<ChatPromptTokensDetails>,
}

impl ChatUsage {
    pub(super) fn into_token_usage(self) -> TokenUsage {
        let cached = [
            self.prompt_tokens_details.and_then(|d| d.cached_tokens),
            self.prompt_cache_hit_tokens,
            self.cache_read_input_tokens,
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);
        TokenUsage {
            input_tokens: self.prompt_tokens.unwrap_or(0),
            cached_tokens: cached,
            output_tokens: self.completion_tokens.unwrap_or(0),
        }
    }
}

#[async_trait]
impl LlmSeam for OpenAiCompatibleLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let tier_cfg = self.config_for_tier(input.tier);
        let mut messages = Vec::new();
        let system_content = if input.prompt.low_freq_memory_block.trim().is_empty() {
            input.prompt.static_prefix.clone()
        } else {
            format!(
                "{}\n\n<memory_index>\n{}\n</memory_index>",
                input.prompt.static_prefix, input.prompt.low_freq_memory_block
            )
        };
        messages.push(serde_json::json!({ "role": "system", "content": system_content }));

        for turn in &input.prompt.transcript_turns {
            messages.push(serde_json::json!({ "role": turn.role, "content": turn.content }));
        }

        let tail_xml = if input.prompt.transient_tail.trim().is_empty() {
            None
        } else {
            Some(format!(
                "<runtime_context_readonly>\n{}\n</runtime_context_readonly>",
                input.prompt.transient_tail
            ))
        };

        if !input.media.is_empty() {
            let mut parts: Vec<serde_json::Value> = Vec::new();
            let existing_user = if messages
                .last()
                .is_some_and(|m| m["role"] == "user" && m["content"].is_string())
            {
                let popped = messages.pop().unwrap();
                popped["content"].as_str().unwrap_or_default().to_string()
            } else {
                String::new()
            };
            let combined_text = match (existing_user.is_empty(), tail_xml) {
                (false, Some(t)) => format!("{existing_user}\n\n{t}"),
                (false, None) => existing_user,
                (true, Some(t)) => t,
                (true, None) => "Inspect the attached image(s).".to_string(),
            };
            parts.push(serde_json::json!({ "type": "text", "text": combined_text }));
            for media in &input.media {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": media.data_or_url },
                }));
            }
            messages.push(serde_json::json!({ "role": "user", "content": parts }));
        } else if let Some(tail_xml) = tail_xml
            && let Some(last) = messages.last_mut()
        {
            if last["role"] == "user" {
                let existing = last["content"].as_str().unwrap_or_default();
                last["content"] = serde_json::json!(format!("{existing}\n\n{tail_xml}"));
            } else {
                messages.push(serde_json::json!({ "role": "user", "content": tail_xml }));
            }
        }

        let mut body = serde_json::json!({
            "model": tier_cfg.model,
            "temperature": tier_cfg.temperature,
            "max_tokens": input.max_tokens,
            "messages": messages,
        });
        if let Some(extra) = tier_cfg.extra_body.as_ref()
            && let Some(obj) = body.as_object_mut()
        {
            for (k, v) in extra {
                if !matches!(k.as_str(), "model" | "messages") {
                    obj.insert(k.clone(), v.clone());
                }
            }
        }

        let mut req = self.client_for_tier(input.tier).post(&tier_cfg.endpoint);
        if !tier_cfg.api_key.is_empty() {
            req = req.bearer_auth(&tier_cfg.api_key);
        }
        for (hk, hv) in &tier_cfg.extra_headers {
            req = req.header(hk, hv);
        }
        let req = req.json(&body);

        let parsed: ChatCompletionResp = tokio::select! {
            _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
            res = async {
                let resp = req.send().await.map_err(|e| SeamError::Llm(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(SeamError::Llm(format!("HTTP {} from LLM", resp.status())));
                }
                resp.json::<ChatCompletionResp>()
                    .await
                    .map_err(|e| SeamError::Llm(e.to_string()))
            } => res?,
        };
        let text = parsed
            .choices
            .first()
            .and_then(|c| c.message.content.clone())
            .unwrap_or_default();
        let usage = parsed
            .usage
            .map_or_else(TokenUsage::default, ChatUsage::into_token_usage);
        Ok(GenerateTextOutput { text, usage })
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        let tier_cfg = self.config_for_tier(input.tier);
        let defs = input.executor.definitions(input.effective_tier);
        let tools_json: Vec<serde_json::Value> = defs
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    }
                })
            })
            .collect();

        let initial_user = if input.media.is_empty() {
            serde_json::json!({ "role": "user", "content": input.goal })
        } else {
            let mut parts = vec![serde_json::json!({ "type": "text", "text": input.goal })];
            for media in &input.media {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": media.data_or_url },
                }));
            }
            serde_json::json!({ "role": "user", "content": parts })
        };
        let mut messages = vec![
            serde_json::json!({ "role": "system", "content": input.system_prompt }),
            initial_user,
        ];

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
                "model": tier_cfg.model,
                "temperature": tier_cfg.temperature,
                "max_tokens": input.max_tokens,
                "messages": messages,
            });
            // Keep `tools` defined on the final step whenever prior steps invoked tools
            // (strict OpenAI/vLLM servers require `tools` when `tool_calls`/`role: "tool"` exist),
            // and force pure final synthesis via `tool_choice: "none"`.
            if !tools_json.is_empty() {
                if !is_final_step {
                    body["tools"] = serde_json::Value::Array(tools_json.clone());
                    body["tool_choice"] = serde_json::json!("auto");
                } else if !tools_called.is_empty() {
                    body["tools"] = serde_json::Value::Array(tools_json.clone());
                    body["tool_choice"] = serde_json::json!("none");
                }
            }

            if let Some(extra) = tier_cfg.extra_body.as_ref()
                && let Some(obj) = body.as_object_mut()
            {
                for (k, v) in extra {
                    if !matches!(k.as_str(), "model" | "messages" | "tools" | "tool_choice") {
                        obj.insert(k.clone(), v.clone());
                    }
                }
            }

            let mut req = self.client_for_tier(input.tier).post(&tier_cfg.endpoint);
            if !tier_cfg.api_key.is_empty() {
                req = req.bearer_auth(&tier_cfg.api_key);
            }
            for (hk, hv) in &tier_cfg.extra_headers {
                req = req.header(hk, hv);
            }
            let req = req.json(&body);

            let parsed: ChatCompletionResp = tokio::select! {
                _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                res = async {
                    let resp = req.send().await.map_err(|e| SeamError::Llm(e.to_string()))?;
                    if !resp.status().is_success() {
                        return Err(SeamError::Llm(format!("HTTP {} from LLM tool loop", resp.status())));
                    }
                    resp.json::<ChatCompletionResp>()
                        .await
                        .map_err(|e| SeamError::Llm(e.to_string()))
                } => res?,
            };

            if let Some(u) = parsed.usage {
                let tu = u.into_token_usage();
                total_usage.input_tokens += tu.input_tokens;
                total_usage.cached_tokens += tu.cached_tokens;
                total_usage.output_tokens += tu.output_tokens;
            }

            let Some(choice) = parsed.choices.into_iter().next() else {
                break;
            };
            if let Some(ref c) = choice.message.content
                && !c.trim().is_empty()
            {
                last_text = c.clone();
            }

            let calls = choice.message.tool_calls.unwrap_or_default();
            if is_final_step || calls.is_empty() {
                return Ok(ToolLoopOutput {
                    text: last_text,
                    steps_used: step + 1,
                    tools_called,
                    usage: total_usage,
                });
            }

            // Record assistant message preserving JSON `null` when `content` is `None` (strict OpenAI spec!)
            let raw_calls_json: Vec<serde_json::Value> = calls
                .iter()
                .map(|c| {
                    serde_json::json!({
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        }
                    })
                })
                .collect();
            messages.push(serde_json::json!({
                "role": "assistant",
                "content": choice.message.content,
                "tool_calls": raw_calls_json,
            }));

            let truncated_by_length = choice.finish_reason.as_deref() == Some("length");
            for call in calls {
                tools_called.push(call.function.name.clone());
                let raw_args = call.function.arguments.trim();
                let parsed_args: Result<serde_json::Value, String> = if truncated_by_length {
                    Err("tool call truncated by max_tokens (finish_reason=length); retry with concise arguments".to_string())
                } else if raw_args.is_empty() {
                    Ok(serde_json::json!({}))
                } else {
                    match serde_json::from_str::<serde_json::Value>(raw_args) {
                        Ok(v) if v.is_object() => Ok(v),
                        Ok(_) => Err("tool arguments JSON must be an object".to_string()),
                        Err(e) => Err(format!("malformed JSON tool arguments: {e}")),
                    }
                };
                let result_xml = match parsed_args {
                    Err(parse_err) => format!(
                        "<tool_error name=\"{}\">{}</tool_error>",
                        escape_xml_text(&call.function.name),
                        escape_xml_text(&parse_err)
                    ),
                    Ok(args) => match input
                        .executor
                        .execute(&call.function.name, args, &ctx, input.cancel.clone())
                        .await
                    {
                        Ok(ok_str) => format!(
                            "<tool_result name=\"{}\">\n{}\n</tool_result>",
                            escape_xml_text(&call.function.name),
                            ok_str
                        ),
                        Err(err_str) => format!(
                            "<tool_error name=\"{}\">{}</tool_error>",
                            escape_xml_text(&call.function.name),
                            escape_xml_text(&err_str)
                        ),
                    },
                };
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result_xml,
                }));
            }
        }

        Ok(ToolLoopOutput {
            text: last_text,
            steps_used: max_steps,
            tools_called,
            usage: total_usage,
        })
    }
}

/// Offline zero-cost Mock LLM for deterministic V0/V1 local simulation & golden evals.
pub struct MockFastLlm;

#[async_trait]
impl LlmSeam for MockFastLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let last_user = input
            .prompt
            .transcript_turns
            .iter()
            .rev()
            .find(|t| t.role == "user")
            .map(|t| t.content.as_str())
            .unwrap_or("");
        let is_somber = input.prompt.transient_tail.contains("somber");

        let reply = if input.tier == LlmTier::Vision && !input.media.is_empty() {
            "看到你发的图了，里面像是一段终端报错日志，重点看最后两行栈信息就行。".to_string()
        } else if input.tier == LlmTier::Strong && last_user.contains("代码") {
            "```rust\nfn main() { println!(\"ok\"); }\n```".to_string()
        } else if input.tier == LlmTier::Strong {
            serde_json::json!({
                "conclusion": "核实好了，核心参数以官方文档为准。",
                "exact_anchors": ["v1.54.1", "https://tokio.rs"]
            })
            .to_string()
        } else if input.prompt.transient_tail.contains("[worker_conclusion]") {
            let anchors = input
                .prompt
                .transient_tail
                .lines()
                .find(|l| l.starts_with("[exact_anchors]:"))
                .map(|l| l.trim_start_matches("[exact_anchors]:").trim())
                .unwrap_or("");
            if anchors.is_empty() {
                "刚帮你查了一圈，结论已经核实好了。".to_string()
            } else {
                format!("刚帮你查了一下，关键信息是 {anchors}，你可以直接照这个看。")
            }
        } else if is_somber {
            "抱抱，这种事确实很难受，我在呢，想聊或者想静静都可以。".to_string()
        } else if last_user.contains("记住") || last_user.contains("过敏") {
            "记下了，放心吧不会忘的。".to_string()
        } else if input.prompt.transient_tail.contains("[recalled_memory]") {
            "刚翻了下印象，之前好像提过这事儿，你要我再细看下吗？".to_string()
        } else {
            "哈哈确实，我也刚刷到这事。".to_string()
        };

        Ok(GenerateTextOutput {
            text: reply,
            usage: TokenUsage {
                input_tokens: 120,
                cached_tokens: 80,
                output_tokens: 18,
            },
        })
    }
}
