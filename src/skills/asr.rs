//! Pluggable Automatic Speech Recognition (`AsrSeam`) providers & failover router.
//!
//! Supported wire protocols (zero extra dependencies, `unsafe_code = "forbid"`):
//! - `OpenAiAudioTranscribeAsr`: RFC 7578 multipart `POST /v1/audio/transcriptions`
//!   (OpenAI `gpt-transcribe`, Groq `whisper-large-v3-turbo`, local SenseVoice/FunASR OpenAI proxy)
//! - `ChatAudioAsr`: OpenAI-compatible `POST /v1/chat/completions` with `input_audio`
//!   (DashScope `qwen3-asr-flash` / `qwen3-omni-flash`, Gemini `gemini-3.8-flash`, with optional tone tag)
//! - `FallbackAsrRouter`: ordered multi-provider fallback chain (e.g. `qwen3-asr-flash` -> `gpt-transcribe` -> `whisper-large-v3-turbo`)

use crate::core::seams::{AsrInput, AsrOutput, AsrSeam};
use crate::skills::web_read::{MAX_AUDIO_BYTES, SttConfig, encode_base64};
use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;

const MAX_ASR_RESPONSE_BYTES: usize = 128 * 1024;
const MAX_TRANSCRIPT_CHARS: usize = 800;

/// OpenAI `/v1/audio/transcriptions` multipart ASR backend (`gpt-transcribe`, Groq Whisper, local SenseVoice).
pub struct OpenAiAudioTranscribeAsr {
    provider_id: String,
    endpoint: String,
    api_key: String,
    model: String,
    default_language: Option<String>,
    extra_headers: Vec<(String, String)>,
    timeout: Duration,
    client: reqwest::Client,
}

impl OpenAiAudioTranscribeAsr {
    pub fn new(
        provider_id: impl Into<String>,
        endpoint: String,
        api_key: String,
        model: String,
        default_language: Option<String>,
        timeout: Duration,
    ) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            provider_id: provider_id.into(),
            endpoint,
            api_key,
            model,
            default_language,
            extra_headers: Vec::new(),
            timeout,
            client,
        }
    }

    pub fn with_headers(mut self, headers: Vec<(String, String)>) -> Self {
        self.extra_headers = headers;
        self
    }

    pub fn from_stt_config(cfg: &SttConfig) -> Self {
        Self::new(
            "openai-transcribe",
            cfg.endpoint.clone(),
            cfg.api_key.clone().unwrap_or_default(),
            cfg.model.clone(),
            cfg.language.clone(),
            Duration::from_secs(15),
        )
    }
}

#[async_trait]
impl AsrSeam for OpenAiAudioTranscribeAsr {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn transcribe(&self, input: AsrInput) -> Result<AsrOutput, String> {
        if input.bytes.is_empty() || input.bytes.len() > MAX_AUDIO_BYTES {
            return Err("audio empty or exceeds safety cap".to_string());
        }
        let safe_name: String = input
            .filename
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
            .take(64)
            .collect();
        let safe_name = if safe_name.is_empty() {
            "audio.ogg".to_string()
        } else {
            safe_name
        };
        let safe_mime: String = input
            .mime_type
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '-' | '.' | '+'))
            .take(64)
            .collect();
        let safe_mime = if safe_mime.is_empty() {
            "application/octet-stream".to_string()
        } else {
            safe_mime
        };

        let boundary = format!("----JustMartinAsr{}", uuid::Uuid::new_v4().simple());
        let mut body: Vec<u8> = Vec::with_capacity(input.bytes.len() + 768);
        let push_field = |buf: &mut Vec<u8>, name: &str, value: &str| {
            buf.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            buf.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
            buf.extend_from_slice(value.as_bytes());
            buf.extend_from_slice(b"\r\n");
        };
        push_field(&mut body, "model", &self.model);
        let lang = input
            .language_hint
            .as_deref()
            .or(self.default_language.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(l) = lang {
            push_field(&mut body, "language", l);
        }
        if let Some(hint) = input
            .prompt_hint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let clipped: String = hint.chars().take(240).collect();
            push_field(&mut body, "prompt", &clipped);
        }
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{safe_name}\"\r\n\
                 Content-Type: {safe_mime}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&input.bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let mut req = self
            .client
            .post(&self.endpoint)
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }
        for (hk, hv) in &self.extra_headers {
            req = req.header(hk, hv);
        }

        let fut = async {
            let resp = req
                .send()
                .await
                .map_err(|e| format!("asr request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("asr HTTP {}", resp.status()));
            }
            let bytes = read_bounded_bytes(resp, MAX_ASR_RESPONSE_BYTES).await?;
            let json: serde_json::Value =
                serde_json::from_slice(&bytes).map_err(|e| format!("invalid asr JSON: {e}"))?;
            let text = json["text"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "asr response missing text".to_string())?;
            Ok(AsrOutput {
                transcript: clip_chars(text, MAX_TRANSCRIPT_CHARS),
                tone_hint: None,
                provider_used: self.provider_id.clone(),
            })
        };

        tokio::select! {
            _ = input.cancel.cancelled() => Err("cancelled".to_string()),
            res = tokio::time::timeout(self.timeout, fut) => match res {
                Ok(inner) => inner,
                Err(_) => Err("asr request timed out".to_string()),
            }
        }
    }
}

/// Multimodal OpenAI-compatible Chat Completions `input_audio` ASR backend
/// (`qwen3-asr-flash`, `qwen3-omni-flash`, `gemini-3.8-flash` OpenAI-compatible endpoint).
pub struct ChatAudioAsr {
    provider_id: String,
    endpoint: String,
    api_key: String,
    model: String,
    default_language: Option<String>,
    extract_tone: bool,
    use_data_uri: bool,
    extra_headers: Vec<(String, String)>,
    timeout: Duration,
    client: reqwest::Client,
}

impl ChatAudioAsr {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider_id: impl Into<String>,
        endpoint: String,
        api_key: String,
        model: String,
        default_language: Option<String>,
        extract_tone: bool,
        timeout: Duration,
    ) -> Self {
        let lower_ep = endpoint.to_ascii_lowercase();
        let use_data_uri = lower_ep.contains("dashscope") || lower_ep.contains("aliyuncs.com");
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            provider_id: provider_id.into(),
            endpoint,
            api_key,
            model,
            default_language,
            extract_tone,
            use_data_uri,
            extra_headers: Vec::new(),
            timeout,
            client,
        }
    }

    pub fn with_data_uri_mode(mut self, use_data_uri: bool) -> Self {
        self.use_data_uri = use_data_uri;
        self
    }

    pub fn with_headers(mut self, headers: Vec<(String, String)>) -> Self {
        self.extra_headers = headers;
        self
    }
}

fn infer_audio_format(mime: &str, filename: &str) -> &'static str {
    let m = mime.to_ascii_lowercase();
    let f = filename.to_ascii_lowercase();
    if m.contains("mpeg") || m.contains("mp3") || f.ends_with(".mp3") {
        "mp3"
    } else if m.contains("wav") || f.ends_with(".wav") {
        "wav"
    } else if m.contains("ogg") || m.contains("opus") || f.ends_with(".ogg") || f.ends_with(".oga")
    {
        "ogg"
    } else if m.contains("mp4") || m.contains("m4a") || f.ends_with(".m4a") {
        "m4a"
    } else if m.contains("flac") || f.ends_with(".flac") {
        "flac"
    } else if m.contains("webm") || f.ends_with(".webm") {
        "webm"
    } else {
        "mp3"
    }
}

#[async_trait]
impl AsrSeam for ChatAudioAsr {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn transcribe(&self, input: AsrInput) -> Result<AsrOutput, String> {
        if input.bytes.is_empty() || input.bytes.len() > MAX_AUDIO_BYTES {
            return Err("audio empty or exceeds safety cap".to_string());
        }
        let b64 = encode_base64(&input.bytes);
        let fmt = infer_audio_format(&input.mime_type, &input.filename);
        let is_dedicated_asr = self.model.to_ascii_lowercase().contains("-asr");
        let audio_part = if self.use_data_uri {
            let mime = if input.mime_type.trim().is_empty() {
                "audio/mpeg"
            } else {
                input.mime_type.trim()
            };
            let data_uri = format!("data:{mime};base64,{b64}");
            // Dedicated DashScope ASR (`qwen3-asr-flash`) accepts `{ data: data_uri }`;
            // DashScope Omni (`qwen3-omni-flash`) requires `"format"` alongside `data`!
            if is_dedicated_asr {
                serde_json::json!({
                    "type": "input_audio",
                    "input_audio": { "data": data_uri }
                })
            } else {
                serde_json::json!({
                    "type": "input_audio",
                    "input_audio": { "data": data_uri, "format": fmt }
                })
            }
        } else {
            serde_json::json!({
                "type": "input_audio",
                "input_audio": { "data": b64, "format": fmt }
            })
        };

        let mut user_content = vec![audio_part];
        let mut messages = Vec::new();
        let effective_extract_tone = self.extract_tone && !is_dedicated_asr;

        if effective_extract_tone {
            let lang_note = input
                .language_hint
                .as_deref()
                .or(self.default_language.as_deref())
                .map(|l| format!(" Primary language hint: {l}."))
                .unwrap_or_default();
            user_content.push(serde_json::json!({
                "type": "text",
                "text": format!(
                    "Transcribe this voice message verbatim in its spoken language and extract a concise vocal tone label (e.g., calm/happy/urgent/joking).{lang_note} \
                     Return strict JSON only: {{\"transcript\": \"verbatim text\", \"tone\": \"short tone label or null\"}}."
                )
            }));
        } else if !is_dedicated_asr {
            let lang_note = input
                .language_hint
                .as_deref()
                .or(self.default_language.as_deref())
                .map(|l| format!(" (language hint: {l})"))
                .unwrap_or_default();
            user_content.push(serde_json::json!({
                "type": "text",
                "text": format!("Transcribe this voice message verbatim in its spoken language{lang_note}. Output only the transcript with no extra commentary.")
            }));
        }

        if let Some(hint) = input
            .prompt_hint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            messages.push(serde_json::json!({
                "role": "system",
                "content": clip_chars(hint, 240)
            }));
        }
        messages.push(serde_json::json!({
            "role": "user",
            "content": user_content
        }));

        let mut body = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 512,
        });
        // DashScope HTTP API expects `asr_options` at the ROOT of the JSON body (NOT Python-SDK `extra_body`!).
        if is_dedicated_asr
            && let Some(lang) = input
                .language_hint
                .as_deref()
                .or(self.default_language.as_deref())
                .filter(|s| !s.trim().is_empty())
        {
            body["asr_options"] = serde_json::json!({ "language": lang });
        }

        let mut req = self.client.post(&self.endpoint).json(&body);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }
        for (hk, hv) in &self.extra_headers {
            req = req.header(hk, hv);
        }

        let fut = async {
            let resp = req
                .send()
                .await
                .map_err(|e| format!("chat-audio asr request failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("chat-audio asr HTTP {}", resp.status()));
            }
            let bytes = read_bounded_bytes(resp, MAX_ASR_RESPONSE_BYTES).await?;
            let json: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|e| format!("invalid chat-audio JSON: {e}"))?;
            let raw_text = json["choices"][0]["message"]["content"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "chat-audio response missing content".to_string())?;
            Ok(parse_chat_audio_output(
                raw_text,
                effective_extract_tone,
                &self.provider_id,
            ))
        };

        tokio::select! {
            _ = input.cancel.cancelled() => Err("cancelled".to_string()),
            res = tokio::time::timeout(self.timeout, fut) => match res {
                Ok(inner) => inner,
                Err(_) => Err("chat-audio asr timed out".to_string()),
            }
        }
    }
}

fn parse_chat_audio_output(raw: &str, extract_tone: bool, provider_id: &str) -> AsrOutput {
    if extract_tone {
        let trimmed = raw
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
            && let Some(t) = v["transcript"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let tone = v["tone"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"))
                .map(|s| clip_chars(s, 24));
            return AsrOutput {
                transcript: clip_chars(t, MAX_TRANSCRIPT_CHARS),
                tone_hint: tone,
                provider_used: provider_id.to_string(),
            };
        }
    }
    AsrOutput {
        transcript: clip_chars(raw.trim(), MAX_TRANSCRIPT_CHARS),
        tone_hint: None,
        provider_used: provider_id.to_string(),
    }
}

/// Ordered multi-provider ASR router with transparent failover (always fail-soft).
pub struct FallbackAsrRouter {
    label: String,
    providers: Vec<Arc<dyn AsrSeam>>,
}

impl FallbackAsrRouter {
    pub fn new(providers: Vec<Arc<dyn AsrSeam>>) -> Self {
        let label = providers
            .iter()
            .map(|p| p.provider_id())
            .collect::<Vec<_>>()
            .join("->");
        Self { label, providers }
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }
}

#[async_trait]
impl AsrSeam for FallbackAsrRouter {
    fn provider_id(&self) -> &str {
        if self.label.is_empty() {
            "asr-empty"
        } else {
            &self.label
        }
    }

    async fn transcribe(&self, input: AsrInput) -> Result<AsrOutput, String> {
        if self.providers.is_empty() {
            return Err("no ASR provider configured".to_string());
        }
        let mut last_err = String::from("all ASR providers failed");
        for (idx, provider) in self.providers.iter().enumerate() {
            if input.cancel.is_cancelled() {
                return Err("cancelled".to_string());
            }
            match provider.transcribe(input.clone()).await {
                Ok(out) if !out.transcript.trim().is_empty() => return Ok(out),
                Ok(_) => {
                    last_err = format!("{} returned empty transcript", provider.provider_id());
                }
                Err(err) => {
                    if err == "cancelled" {
                        return Err(err);
                    }
                    if idx + 1 < self.providers.len() {
                        tracing::debug!(
                            failed = provider.provider_id(),
                            next = self.providers[idx + 1].provider_id(),
                            error = %err,
                            "ASR provider failed; failing over"
                        );
                    }
                    last_err = err;
                }
            }
        }
        Err(last_err)
    }
}

async fn read_bounded_bytes(mut resp: reqwest::Response, cap: usize) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("asr stream error: {e}"))?
    {
        if buf.len().saturating_add(chunk.len()) > cap {
            return Err(format!("asr response exceeded {cap}-byte cap"));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn asr_router_handles_chat_audio_tone_and_fails_over_to_openai_transcribe() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 32_768];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                let body_str = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                let (status, body) = if first_line.contains("/fail-asr") {
                    (
                        "503 Service Unavailable",
                        r#"{"error":"overloaded"}"#.to_string(),
                    )
                } else if first_line.contains("/dashscope-asr") {
                    let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
                    assert_eq!(parsed["asr_options"]["language"], "zh");
                    assert!(
                        parsed.get("extra_body").is_none(),
                        "HTTP JSON must place asr_options at root, not Python-SDK extra_body"
                    );
                    let content_arr = parsed["messages"][0]["content"].as_array().unwrap();
                    assert_eq!(content_arr.len(), 1);
                    (
                        "200 OK",
                        serde_json::json!({
                            "choices": [{ "message": { "content": "明天上午十点开会" } }]
                        })
                        .to_string(),
                    )
                } else if first_line.contains("/chat/completions") {
                    let parsed: serde_json::Value = serde_json::from_str(body_str).unwrap();
                    assert_eq!(
                        parsed["messages"][0]["content"][0]["input_audio"]["format"], "mp3",
                        "DashScope Omni must include format alongside data URI"
                    );
                    (
                        "200 OK",
                        serde_json::json!({
                            "choices": [{
                                "message": {
                                    "content": r#"{"transcript":"晚上七点一起吃火锅","tone":"开心"}"#
                                }
                            }]
                        })
                        .to_string(),
                    )
                } else if first_line.contains("/audio/transcriptions") {
                    assert!(req.contains("gpt-transcribe"));
                    assert!(req.contains("name=\"prompt\""));
                    (
                        "200 OK",
                        serde_json::json!({ "text": "帮我定个半小时后的闹钟" }).to_string(),
                    )
                } else {
                    ("404 Not Found", "{}".to_string())
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        // 1. FallbackAsrRouter: primary 503 -> secondary OpenAI `gpt-transcribe` succeeds
        let failing = Arc::new(OpenAiAudioTranscribeAsr::new(
            "primary-down",
            format!("http://{addr}/fail-asr"),
            "k1".into(),
            "whisper-large-v3-turbo".into(),
            Some("zh".into()),
            Duration::from_secs(5),
        ));
        let backup = Arc::new(OpenAiAudioTranscribeAsr::new(
            "openai-transcribe",
            format!("http://{addr}/audio/transcriptions"),
            "k2".into(),
            "gpt-transcribe".into(),
            Some("zh".into()),
            Duration::from_secs(5),
        ));
        let router = FallbackAsrRouter::new(vec![failing, backup]);
        let out = router
            .transcribe(AsrInput {
                bytes: vec![0x49, 0x44, 0x33, 0x01],
                filename: "voice.mp3".into(),
                mime_type: "audio/mpeg".into(),
                language_hint: Some("zh".into()),
                prompt_hint: Some("日常群聊术语".into()),
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(out.provider_used, "openai-transcribe");
        assert_eq!(out.transcript, "帮我定个半小时后的闹钟");

        // 2. ChatAudioAsr DashScope Omni (`use_data_uri = true`) includes `"format"` + tone extraction
        let chat_asr = ChatAudioAsr::new(
            "qwen3-omni",
            format!("http://{addr}/chat/completions"),
            "k3".into(),
            "qwen3-omni-flash".into(),
            Some("zh".into()),
            true,
            Duration::from_secs(5),
        )
        .with_data_uri_mode(true);
        let out2 = chat_asr
            .transcribe(AsrInput {
                bytes: vec![0x49, 0x44, 0x33, 0x01],
                filename: "voice.mp3".into(),
                mime_type: "audio/mpeg".into(),
                language_hint: None,
                prompt_hint: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(out2.transcript, "晚上七点一起吃火锅");
        assert_eq!(out2.tone_hint.as_deref(), Some("开心"));
        assert_eq!(out2.render_summary(), "[语气:开心] 晚上七点一起吃火锅");

        // 3. DashScope dedicated `qwen3-asr-flash` places `asr_options` at root & skips generative tone prompt
        let dedicated_asr = ChatAudioAsr::new(
            "qwen3-asr-flash",
            format!("http://{addr}/dashscope-asr"),
            "k4".into(),
            "qwen3-asr-flash".into(),
            Some("zh".into()),
            true,
            Duration::from_secs(5),
        )
        .with_data_uri_mode(true);
        let out3 = dedicated_asr
            .transcribe(AsrInput {
                bytes: vec![0x49, 0x44, 0x33, 0x01],
                filename: "voice.mp3".into(),
                mime_type: "audio/mpeg".into(),
                language_hint: None,
                prompt_hint: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(out3.transcript, "明天上午十点开会");
        assert!(out3.tone_hint.is_none());

        srv.abort();
    }
}
