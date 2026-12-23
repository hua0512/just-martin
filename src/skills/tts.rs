//! Opt-in Text-to-Speech (`TtsSeam`, 7th Trait Seam, RFC-0005 §4.4).
//!
//! Supports `openai-tts` (`/v1/audio/speech`), `elevenlabs` (`/v1/text-to-speech/{voice}`), and
//! `gpt-sovits` HTTP endpoints declaratively via `roles.tts` (default OFF).
//!
//! Codec boundary:
//! - Telegram (`sendVoice`) and Discord accept OGG/Opus directly.
//! - QQ OneBot v11 playable voice bubbles require SILK v3; callers may configure an optional
//!   external transcoder command (e.g. `ffmpeg` + `silk_v3_encoder`) without bundling C/FFmpeg
//!   binaries into the pure-Rust core.

use crate::core::seams::{SeamError, TtsOutput, TtsRequest, TtsSeam};
use crate::memory::store::{MAX_OUTBOUND_VOICE_BYTES, scoped_media_dir, sniff_audio_mime};
use async_trait::async_trait;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Supported wire protocols for `roles.tts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsProtocol {
    OpenAiTts,
    ElevenLabs,
    GptSovits,
}

impl TtsProtocol {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai-tts" | "openai_tts" | "openai-speech" => Some(Self::OpenAiTts),
            "elevenlabs" | "eleven-labs" => Some(Self::ElevenLabs),
            "gpt-sovits" | "gpt_sovits" | "gptsovits" => Some(Self::GptSovits),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiTts => "openai-tts",
            Self::ElevenLabs => "elevenlabs",
            Self::GptSovits => "gpt-sovits",
        }
    }
}

/// Configuration for an HTTP TTS provider instance.
#[derive(Debug, Clone)]
pub struct HttpTtsConfig {
    pub profile_id: String,
    pub protocol: TtsProtocol,
    pub endpoint: String,
    pub api_key: Option<String>,
    pub model: String,
    pub default_voice: String,
    pub default_format: String,
    pub headers: HashMap<String, String>,
    pub timeout: Duration,
}

/// Production HTTP `TtsSeam` supporting `openai-tts`, `elevenlabs`, and `gpt-sovits`.
pub struct HttpTtsSeam {
    cfg: HttpTtsConfig,
    client: reqwest::Client,
}

impl HttpTtsSeam {
    pub fn new(cfg: HttpTtsConfig) -> Result<Self, SeamError> {
        let client = reqwest::Client::builder()
            .timeout(cfg.timeout)
            .build()
            .map_err(|e| SeamError::Adapter(format!("tts client init failed: {e}")))?;
        Ok(Self { cfg, client })
    }
}

#[async_trait]
impl TtsSeam for HttpTtsSeam {
    fn provider_id(&self) -> &str {
        &self.cfg.profile_id
    }

    async fn synthesize(&self, req: TtsRequest) -> Result<TtsOutput, SeamError> {
        let text = req.text.trim();
        if text.is_empty() {
            return Err(SeamError::Adapter("TTS text must not be empty".to_string()));
        }
        let clipped_text: String = text.chars().take(1_500).collect();
        let voice = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.cfg.default_voice);
        let fmt = if req.format.trim().is_empty() {
            self.cfg.default_format.as_str()
        } else {
            req.format.trim()
        };

        let fut = async {
            let mut builder = match self.cfg.protocol {
                TtsProtocol::OpenAiTts => {
                    let body = serde_json::json!({
                        "model": self.cfg.model,
                        "input": clipped_text,
                        "voice": voice,
                        "response_format": fmt,
                    });
                    let mut b = self.client.post(&self.cfg.endpoint).json(&body);
                    if let Some(ref key) = self.cfg.api_key {
                        b = b.bearer_auth(key);
                    }
                    b
                }
                TtsProtocol::ElevenLabs => {
                    let ep = self.cfg.endpoint.replace("{voice}", voice);
                    let body = serde_json::json!({
                        "text": clipped_text,
                        "model_id": self.cfg.model,
                    });
                    let mut b = self
                        .client
                        .post(ep)
                        .header("Accept", "audio/mpeg")
                        .json(&body);
                    if let Some(ref key) = self.cfg.api_key {
                        b = b.header("xi-api-key", key);
                    }
                    b
                }
                TtsProtocol::GptSovits => {
                    let body = serde_json::json!({
                        "text": clipped_text,
                        "text_lang": "auto",
                        "ref_audio_path": voice,
                        "media_type": fmt,
                    });
                    let mut b = self.client.post(&self.cfg.endpoint).json(&body);
                    if let Some(ref key) = self.cfg.api_key {
                        b = b.bearer_auth(key);
                    }
                    b
                }
            };

            for (k, v) in &self.cfg.headers {
                builder = builder.header(k, v);
            }

            let resp = builder
                .timeout(req.timeout)
                .send()
                .await
                .map_err(|e| SeamError::Adapter(format!("TTS HTTP error: {e}")))?;
            if !resp.status().is_success() {
                return Err(SeamError::Adapter(format!(
                    "TTS provider `{}` HTTP {}",
                    self.cfg.profile_id,
                    resp.status()
                )));
            }
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| SeamError::Adapter(format!("TTS body read error: {e}")))?
                .to_vec();
            if bytes.is_empty() || bytes.len() > MAX_OUTBOUND_VOICE_BYTES {
                return Err(SeamError::Adapter(format!(
                    "TTS returned invalid audio size {} bytes",
                    bytes.len()
                )));
            }
            let mime = sniff_audio_mime(&bytes)
                .ok_or_else(|| {
                    SeamError::Adapter(
                        "TTS provider returned non-audio bytes (failed container magic check)"
                            .to_string(),
                    )
                })?
                .to_string();
            let file_ext = match mime.as_str() {
                "audio/ogg" => "ogg",
                "audio/silk" => "silk",
                "audio/mpeg" => "mp3",
                "audio/wav" => "wav",
                "audio/flac" => "flac",
                "audio/mp4" => "m4a",
                _ => "ogg",
            }
            .to_string();
            // Rough conservative duration estimate (~16 chars/sec) when container header isn't parsed.
            let est_secs = ((clipped_text.chars().count() as f64) / 14.0)
                .ceil()
                .clamp(1.0, 120.0) as u32;
            Ok(TtsOutput {
                provider_used: self.cfg.profile_id.clone(),
                audio_bytes: bytes,
                mime_type: mime,
                file_ext,
                duration_secs: Some(est_secs),
            })
        };

        tokio::select! {
            _ = req.cancel.cancelled() => Err(SeamError::Cancelled),
            res = fut => res,
        }
    }
}

/// Synthesizes or serves a cached scoped voice clip strictly inside `<tts_cache_root>/<scope_hash>/`,
/// returning `(file_path, mime_type, duration_secs)` ready for `OutboundAction::Voice`.
pub async fn synthesize_to_scoped_cache(
    tts: &dyn TtsSeam,
    tts_cache_root: &Path,
    req: TtsRequest,
) -> Result<(PathBuf, String, Option<u32>), SeamError> {
    let scope_key = req.scope.to_key();
    let mut hasher = Sha256::new();
    hasher.update(tts.provider_id().as_bytes());
    hasher.update(b"\0");
    hasher.update(req.voice.as_deref().unwrap_or("").as_bytes());
    hasher.update(b"\0");
    hasher.update(req.format.as_bytes());
    hasher.update(b"\0");
    hasher.update(req.text.trim().as_bytes());
    let cache_key = hex::encode(hasher.finalize())[..24].to_string();

    let dir = scoped_media_dir(tts_cache_root, &scope_key);
    let out = tts.synthesize(req).await?;

    let ext = out.file_ext.clone();
    let bytes = out.audio_bytes;
    let file_path = dir.join(format!("{cache_key}.{ext}"));
    let write_path = file_path.clone();
    tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        fs::create_dir_all(&dir)?;
        let tmp = dir.join(format!(".{cache_key}.tmp"));
        fs::write(&tmp, &bytes)?;
        fs::rename(&tmp, &write_path)?;
        Ok(())
    })
    .await
    .map_err(|e| SeamError::Adapter(format!("tts cache join error: {e}")))?
    .map_err(|e| SeamError::Adapter(format!("tts cache write error: {e}")))?;

    Ok((file_path, out.mime_type, out.duration_secs))
}

/// Ordered failover router across multiple configured [`TtsSeam`] profiles (`roles.tts`).
pub struct FallbackTtsRouter {
    providers: Vec<std::sync::Arc<dyn TtsSeam>>,
}

impl FallbackTtsRouter {
    pub fn new(providers: Vec<std::sync::Arc<dyn TtsSeam>>) -> Self {
        Self { providers }
    }
}

#[async_trait]
impl TtsSeam for FallbackTtsRouter {
    fn provider_id(&self) -> &str {
        self.providers
            .first()
            .map(|p| p.provider_id())
            .unwrap_or("tts-router")
    }

    async fn synthesize(&self, req: TtsRequest) -> Result<TtsOutput, SeamError> {
        let mut last_err = SeamError::Adapter("no TTS providers configured".to_string());
        for provider in &self.providers {
            if req.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
            match provider.synthesize(req.clone()).await {
                Ok(out) => return Ok(out),
                Err(SeamError::Cancelled) => return Err(SeamError::Cancelled),
                Err(err) => {
                    tracing::warn!(
                        provider = provider.provider_id(),
                        error = %err,
                        "TTS provider failed; attempting next fallback profile"
                    );
                    last_err = err;
                }
            }
        }
        Err(last_err)
    }
}

/// Declaratively builds an opt-in [`TtsSeam`] from `ModelQuirksConfig::roles.tts` (default OFF).
/// Assembles all resolvable `roles.tts.ordered_profile_ids()` into a [`FallbackTtsRouter`].
pub fn build_tts_seam_from_quirks<F>(
    cfg: &crate::config::ModelQuirksConfig,
    get_env: F,
) -> Option<std::sync::Arc<dyn TtsSeam>>
where
    F: Fn(&str) -> Option<String>,
{
    let binding = cfg.roles.tts.as_ref()?;
    let mut providers: Vec<std::sync::Arc<dyn TtsSeam>> = Vec::new();
    for id in binding.ordered_profile_ids() {
        let Some(resolved) = cfg.resolve_profile_with_env(&id, &get_env) else {
            continue;
        };
        let Some(protocol) = TtsProtocol::parse(&resolved.kind) else {
            continue;
        };
        let model = resolved
            .model
            .unwrap_or_else(|| "gpt-4o-mini-tts".to_string());
        let http_cfg = HttpTtsConfig {
            profile_id: id,
            protocol,
            endpoint: resolved.endpoint,
            api_key: if resolved.api_key.is_empty() {
                None
            } else {
                Some(resolved.api_key)
            },
            model,
            default_voice: "alloy".to_string(),
            default_format: "opus".to_string(),
            headers: resolved.headers.into_iter().collect(),
            timeout: Duration::from_millis(resolved.timeout_ms.unwrap_or(15_000)),
        };
        if let Ok(seam) = HttpTtsSeam::new(http_cfg) {
            providers.push(std::sync::Arc::new(seam));
        }
    }
    match providers.len() {
        0 => None,
        1 => providers.into_iter().next(),
        _ => Some(std::sync::Arc::new(FallbackTtsRouter::new(providers))),
    }
}
