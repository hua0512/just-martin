//! Reactive streaming protocol (`StreamEvent`, `ModelStream`, and SSE framing).

use crate::message::{ContentBlock, ModelUsage, StopReason};
use crate::model::{AiError, ChatResponse};
use futures_util::{Stream, StreamExt};
use std::collections::BTreeMap;
use std::pin::Pin;

/// Fine-grained incremental event emitted by [`crate::ChatModel::stream`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    MessageStart {
        model: String,
    },
    TextDelta(String),
    ThinkingDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallDelta {
        index: usize,
        arguments_delta: String,
    },
    ToolCallEnd {
        index: usize,
        id: String,
        name: String,
        arguments: serde_json::Value,
    },
    Usage(ModelUsage),
    MessageEnd {
        stop_reason: StopReason,
    },
}

/// Boxed async stream of [`StreamEvent`] items.
pub type ModelStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, AiError>> + Send>>;

/// Converts a completed [`ChatResponse`] into a deterministic [`ModelStream`].
pub fn response_to_stream(resp: ChatResponse) -> ModelStream {
    let mut events = Vec::with_capacity(resp.content.len() + 3);
    events.push(Ok(StreamEvent::MessageStart { model: resp.model }));
    let mut tool_idx = 0usize;
    for block in resp.content {
        match block {
            ContentBlock::Text { text, .. } => {
                if !text.is_empty() {
                    events.push(Ok(StreamEvent::TextDelta(text)));
                }
            }
            ContentBlock::Thinking { thinking, .. } => {
                if !thinking.is_empty() {
                    events.push(Ok(StreamEvent::ThinkingDelta(thinking)));
                }
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } => {
                let raw = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string());
                events.push(Ok(StreamEvent::ToolCallStart {
                    index: tool_idx,
                    id: id.clone(),
                    name: name.clone(),
                }));
                events.push(Ok(StreamEvent::ToolCallDelta {
                    index: tool_idx,
                    arguments_delta: raw,
                }));
                events.push(Ok(StreamEvent::ToolCallEnd {
                    index: tool_idx,
                    id,
                    name,
                    arguments,
                }));
                tool_idx += 1;
            }
            ContentBlock::Image { .. } => {}
        }
    }
    events.push(Ok(StreamEvent::Usage(resp.usage)));
    events.push(Ok(StreamEvent::MessageEnd {
        stop_reason: resp.stop_reason,
    }));
    Box::pin(futures_util::stream::iter(events))
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    args_buf: String,
    finalized: Option<serde_json::Value>,
}

/// Validates raw JSON tool-call arguments identically across `complete()`, `stream()`, and
/// `collect_stream()`. Truncated (`StopReason::MaxTokens`), malformed, or non-object JSON is
/// preserved as `Value::String(...)` so `AgentLoopRunner` rejects `!arguments.is_object()`
/// without executing the tool with empty/default arguments.
pub(crate) fn parse_tool_arguments(args_raw: &str, truncated_by_length: bool) -> serde_json::Value {
    let trimmed = args_raw.trim();
    if truncated_by_length {
        serde_json::Value::String(
            "tool call truncated by max_tokens (finish_reason=length); retry with concise arguments"
                .to_string(),
        )
    } else if trimmed.is_empty() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(v) if v.is_object() => v,
            Ok(_) => serde_json::Value::String("tool arguments JSON must be an object".to_string()),
            Err(e) => serde_json::Value::String(format!("malformed JSON tool arguments: {e}")),
        }
    }
}

/// Collects a [`ModelStream`] into a single [`ChatResponse`].
pub async fn collect_stream(mut stream: ModelStream) -> Result<ChatResponse, AiError> {
    let mut model = String::new();
    let mut text_buf = String::new();
    let mut thinking_buf = String::new();
    let mut tool_calls: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
    let mut usage = ModelUsage::default();
    let mut stop_reason = StopReason::EndTurn;

    while let Some(item) = stream.next().await {
        match item? {
            StreamEvent::MessageStart { model: m } => {
                if !m.is_empty() {
                    model = m;
                }
            }
            StreamEvent::TextDelta(delta) => text_buf.push_str(&delta),
            StreamEvent::ThinkingDelta(delta) => thinking_buf.push_str(&delta),
            StreamEvent::ToolCallStart { index, id, name } => {
                let entry = tool_calls.entry(index).or_default();
                if !id.is_empty() {
                    entry.id = id;
                }
                if !name.is_empty() {
                    entry.name = name;
                }
            }
            StreamEvent::ToolCallDelta {
                index,
                arguments_delta,
            } => {
                tool_calls
                    .entry(index)
                    .or_default()
                    .args_buf
                    .push_str(&arguments_delta);
            }
            StreamEvent::ToolCallEnd {
                index,
                id,
                name,
                arguments,
            } => {
                let entry = tool_calls.entry(index).or_default();
                if !id.is_empty() {
                    entry.id = id;
                }
                if !name.is_empty() {
                    entry.name = name;
                }
                entry.finalized = Some(arguments);
            }
            StreamEvent::Usage(u) => usage.accumulate(u),
            StreamEvent::MessageEnd { stop_reason: sr } => stop_reason = sr,
        }
    }

    let mut content = Vec::new();
    if !thinking_buf.is_empty() {
        content.push(ContentBlock::Thinking {
            thinking: thinking_buf,
            signature: None,
        });
    }
    if !text_buf.is_empty() {
        content.push(ContentBlock::text(text_buf));
    }
    let has_tools = !tool_calls.is_empty();
    let truncated_by_length = stop_reason == StopReason::MaxTokens;
    for (idx, tc) in tool_calls {
        let arguments = match tc.finalized {
            Some(v) if truncated_by_length && v.is_object() => parse_tool_arguments("", true),
            Some(v) => v,
            None => parse_tool_arguments(&tc.args_buf, truncated_by_length),
        };
        let id = if tc.id.is_empty() {
            format!("call_{idx}")
        } else {
            tc.id
        };
        content.push(ContentBlock::ToolCall {
            id,
            name: tc.name,
            arguments,
        });
    }
    if has_tools && stop_reason == StopReason::EndTurn {
        stop_reason = StopReason::ToolUse;
    }

    Ok(ChatResponse {
        content,
        stop_reason,
        usage,
        model,
    })
}

/// Parsed Server-Sent Event (`event` + `data`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental UTF-8 SSE frame parser resilient to arbitrary TCP chunk splits.
#[derive(Debug, Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes and drains all complete [`SseFrame`]s.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseFrame> {
        self.buffer.extend_from_slice(chunk);
        let mut out = Vec::new();

        while let Some(nl_pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.buffer.drain(..=nl_pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(&line, &mut out);
        }

        out
    }

    /// Flushes any trailing buffered event at EOF.
    pub fn finish(&mut self) -> Vec<SseFrame> {
        let mut out = Vec::new();
        if !self.buffer.is_empty() {
            let remaining = std::mem::take(&mut self.buffer);
            let line = String::from_utf8_lossy(&remaining);
            self.process_line(line.trim_end_matches('\r'), &mut out);
        }
        self.flush_event(&mut out);
        out
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<SseFrame>) {
        if line.is_empty() {
            self.flush_event(out);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.current_event = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            self.data_lines.push(payload.to_string());
        }
    }

    fn flush_event(&mut self, out: &mut Vec<SseFrame>) {
        if self.data_lines.is_empty() {
            self.current_event = None;
            return;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        let event = self.current_event.take();
        out.push(SseFrame { event, data });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parser_reassembles_split_utf8_chunks() {
        let mut parser = SseParser::new();
        let raw =
            "event: content_block_delta\r\ndata: {\"text\":\"你好，世界\"}\r\n\r\ndata: [DONE]\n\n";
        let bytes = raw.as_bytes();
        // Split right inside a multi-byte UTF-8 Chinese character!
        let mut frames = parser.feed(&bytes[..37]);
        frames.extend(parser.feed(&bytes[37..]));
        frames.extend(parser.finish());

        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].event.as_deref(), Some("content_block_delta"));
        assert_eq!(frames[0].data, "{\"text\":\"你好，世界\"}");
        assert_eq!(frames[1].data, "[DONE]");
    }

    #[tokio::test]
    async fn collect_stream_rejects_malformed_and_length_truncated_tool_args() {
        let malformed_stream: ModelStream = Box::pin(futures_util::stream::iter(vec![
            Ok(StreamEvent::ToolCallStart {
                index: 0,
                id: "c1".into(),
                name: "web_read".into(),
            }),
            Ok(StreamEvent::ToolCallDelta {
                index: 0,
                arguments_delta: "{\"url\":\"https://example.com".into(),
            }),
            Ok(StreamEvent::MessageEnd {
                stop_reason: StopReason::ToolUse,
            }),
        ]));
        let resp = collect_stream(malformed_stream).await.unwrap();
        let tc = resp.tool_calls();
        assert_eq!(tc.len(), 1);
        assert!(
            tc[0].2.is_string(),
            "malformed tool args must stay Value::String so AgentLoopRunner blocks execution, got {:?}",
            tc[0].2
        );

        let trunc_stream: ModelStream = Box::pin(futures_util::stream::iter(vec![
            Ok(StreamEvent::ToolCallStart {
                index: 0,
                id: "c2".into(),
                name: "schedule_reminder".into(),
            }),
            Ok(StreamEvent::ToolCallEnd {
                index: 0,
                id: "c2".into(),
                name: "schedule_reminder".into(),
                arguments: serde_json::json!({}),
            }),
            Ok(StreamEvent::MessageEnd {
                stop_reason: StopReason::MaxTokens,
            }),
        ]));
        let resp2 = collect_stream(trunc_stream).await.unwrap();
        let tc2 = resp2.tool_calls();
        assert_eq!(tc2.len(), 1);
        assert!(
            tc2[0].2.is_string(),
            "StopReason::MaxTokens tool args must be rejected as Value::String, got {:?}",
            tc2[0].2
        );
    }
}
