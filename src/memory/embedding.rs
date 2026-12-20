//! Optional Stage B Embedding seam implementations (`/v1/embeddings`), symmetric `i8` unit-vector
//! quantization, sliding-window circuit-breaker router, and zero-lock background `EmbeddingIndexer`.

use crate::config::CircuitBreakerConfig;
use crate::core::seams::{EmbeddingConfigMeta, EmbeddingOutput, EmbeddingPurpose, EmbeddingSeam};
use crate::memory::store::ScopedMemoryStore;
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

pub const MIN_EMBED_DIMS: usize = 64;
pub const MAX_EMBED_DIMS: usize = 1536;
const INDEXER_BATCH_SIZE: usize = 16;
const INDEXER_MAX_BATCHES_PER_SWEEP: usize = 64;
const INDEXER_HTTP_TIMEOUT: Duration = Duration::from_secs(10);
const INDEXER_IDLE_SWEEP_INTERVAL: Duration = Duration::from_secs(30);
const INDEXER_ERROR_BACKOFF: Duration = Duration::from_secs(5);

/// Truncates (MRL) to `max_dims` (`64..=1536`), verifies finiteness, and L2-normalizes to unit length.
pub fn normalize_and_truncate_f32(raw: &[f32], max_dims: usize) -> Result<Vec<f32>, String> {
    if raw.len() < MIN_EMBED_DIMS {
        return Err(format!(
            "embedding vector too short: {} dims (min {MIN_EMBED_DIMS})",
            raw.len()
        ));
    }
    let cap = max_dims.clamp(MIN_EMBED_DIMS, MAX_EMBED_DIMS);
    let take_len = raw.len().min(cap);
    let slice = &raw[..take_len];
    let mut sum_sq: f64 = 0.0;
    for &v in slice {
        if !v.is_finite() {
            return Err("embedding vector contains non-finite value (NaN/Inf)".to_string());
        }
        let f = v as f64;
        sum_sq += f * f;
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return Err("embedding vector has zero L2 norm".to_string());
    }
    Ok(slice.iter().map(|&v| ((v as f64) / norm) as f32).collect())
}

/// Per-vector full-range symmetric `i8` quantization (`q_i = round(v_i / max_abs * 127)`).
/// Uses the entire `[-127, 127]` dynamic range regardless of dimensionality (64d–1536d) while
/// packing 512d into exactly 512 bytes (zero SQLite 4KB overflow pages, `< 0.05%` cosine error).
pub fn quantize_unit_i8(unit: &[f32]) -> Vec<u8> {
    let max_abs = unit
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max)
        .max(1e-12);
    let scale = 127.0 / max_abs;
    unit.iter()
        .map(|&v| {
            let q = (v * scale).round().clamp(-127.0, 127.0) as i8;
            q as u8
        })
        .collect()
}

/// Fast single-pass pure-Rust cosine similarity between a per-vector `i8` SQLite BLOB and a
/// unit-length `f32` query (`dot(q, query) / ||q||_2`), invariant to per-vector quantization scale.
pub fn cosine_i8_unit(blob: &[u8], query_unit: &[f32]) -> Option<f32> {
    if blob.len() != query_unit.len() || blob.is_empty() {
        return None;
    }
    let mut dot: f32 = 0.0;
    let mut q_norm_sq: f32 = 0.0;
    for (&b, &qv) in blob.iter().zip(query_unit.iter()) {
        let bv = b as i8 as f32;
        dot += bv * qv;
        q_norm_sq += bv * bv;
    }
    if q_norm_sq <= 1e-12 {
        return None;
    }
    Some((dot / q_norm_sq.sqrt()).clamp(-1.0, 1.0))
}

fn compute_model_fingerprint(
    profile_id: &str,
    model: &str,
    dimensions: Option<usize>,
    document_prefix: Option<&str>,
) -> String {
    let dims_tag = dimensions
        .map(|d| d.clamp(MIN_EMBED_DIMS, MAX_EMBED_DIMS).to_string())
        .unwrap_or_else(|| "auto".to_string());
    let mut hasher = Sha256::new();
    hasher.update(document_prefix.unwrap_or_default().as_bytes());
    let digest = hex::encode(hasher.finalize());
    let prefix_tag = &digest[..8];
    format!("{profile_id}:{model}:{dims_tag}:{prefix_tag}")
}

#[derive(Debug, Clone)]
pub struct OpenAiEmbeddingConfig {
    pub profile_id: String,
    pub endpoint: String,
    pub api_key: String,
    pub model: String,
    pub dimensions: Option<usize>,
    pub min_cosine: f32,
    pub document_prefix: Option<String>,
    pub query_prefix: Option<String>,
    pub headers: Vec<(String, String)>,
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub default_timeout_ms: u64,
}

/// OpenAI-compatible `/v1/embeddings` provider (supports local Ollama/vLLM `Qwen3-Embedding` &
/// `BGE-M3`, DashScope `text-embedding-v4`, OpenAI `text-embedding-3-*`, and custom gateways).
pub struct OpenAiEmbeddingProvider {
    client: Client,
    cfg: OpenAiEmbeddingConfig,
    meta: EmbeddingConfigMeta,
}

impl OpenAiEmbeddingProvider {
    pub fn new(cfg: OpenAiEmbeddingConfig) -> Self {
        let max_dims = cfg
            .dimensions
            .map(|d| d.clamp(MIN_EMBED_DIMS, MAX_EMBED_DIMS))
            .unwrap_or(MAX_EMBED_DIMS);
        let model_fingerprint = compute_model_fingerprint(
            &cfg.profile_id,
            &cfg.model,
            cfg.dimensions,
            cfg.document_prefix.as_deref(),
        );
        let meta = EmbeddingConfigMeta {
            model_fingerprint,
            min_cosine: cfg.min_cosine.clamp(0.05, 0.98),
            max_dims,
            document_prefix: cfg.document_prefix.clone(),
            query_prefix: cfg.query_prefix.clone(),
        };
        Self {
            client: Client::new(),
            cfg,
            meta,
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedItem>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbedItem {
    #[serde(default)]
    index: usize,
    embedding: Vec<f32>,
}

#[async_trait]
impl EmbeddingSeam for OpenAiEmbeddingProvider {
    fn provider_id(&self) -> &str {
        &self.cfg.profile_id
    }

    fn meta(&self) -> &EmbeddingConfigMeta {
        &self.meta
    }

    async fn embed(
        &self,
        texts: &[String],
        purpose: EmbeddingPurpose,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<EmbeddingOutput, String> {
        if texts.is_empty() {
            return Ok(EmbeddingOutput {
                provider_used: self.cfg.profile_id.clone(),
                model_fingerprint: self.meta.model_fingerprint.clone(),
                min_cosine: self.meta.min_cosine,
                vectors: Vec::new(),
            });
        }
        if cancel.is_cancelled() {
            return Err("embedding request cancelled".to_string());
        }

        let prefix = match purpose {
            EmbeddingPurpose::Document => self.cfg.document_prefix.as_deref(),
            EmbeddingPurpose::Query => self.cfg.query_prefix.as_deref(),
        };
        let inputs: Vec<String> = texts
            .iter()
            .map(|t| match prefix {
                Some(p) if !p.is_empty() => format!("{p}{t}"),
                _ => t.clone(),
            })
            .collect();

        let mut body = serde_json::Map::new();
        body.insert("model".to_string(), serde_json::json!(self.cfg.model));
        body.insert("input".to_string(), serde_json::json!(inputs));
        if let Some(dims) = self.cfg.dimensions {
            body.insert(
                "dimensions".to_string(),
                serde_json::json!(dims.clamp(MIN_EMBED_DIMS, MAX_EMBED_DIMS)),
            );
        }
        if let Some(extra) = &self.cfg.extra_body {
            for (k, v) in extra {
                body.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }

        let effective_timeout = if timeout.is_zero() {
            Duration::from_millis(self.cfg.default_timeout_ms.max(100))
        } else {
            timeout
        };

        let mut req = self
            .client
            .post(&self.cfg.endpoint)
            .timeout(effective_timeout)
            .json(&serde_json::Value::Object(body));
        if !self.cfg.api_key.is_empty() {
            req = req.bearer_auth(&self.cfg.api_key);
        }
        for (k, v) in &self.cfg.headers {
            req = req.header(k, v);
        }

        let resp = tokio::select! {
            _ = cancel.cancelled() => return Err("embedding request cancelled".to_string()),
            r = req.send() => r.map_err(|e| format!("embedding HTTP error ({}): {e}", self.cfg.profile_id))?,
        };

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(180).collect();
            return Err(format!(
                "embedding provider {} returned HTTP {}: {}",
                self.cfg.profile_id,
                status.as_u16(),
                snippet
            ));
        }

        let mut parsed: OpenAiEmbedResponse = tokio::select! {
            _ = cancel.cancelled() => return Err("embedding request cancelled".to_string()),
            j = resp.json() => j.map_err(|e| format!("embedding JSON parse error ({}): {e}", self.cfg.profile_id))?,
        };

        if parsed.data.len() != texts.len() {
            return Err(format!(
                "embedding provider {} returned {} vectors for {} inputs",
                self.cfg.profile_id,
                parsed.data.len(),
                texts.len()
            ));
        }
        parsed.data.sort_by_key(|item| item.index);

        let mut vectors = Vec::with_capacity(parsed.data.len());
        let mut expected_dims: Option<usize> = None;
        for item in parsed.data {
            let norm = normalize_and_truncate_f32(&item.embedding, self.meta.max_dims)?;
            if let Some(d) = expected_dims {
                if norm.len() != d {
                    return Err(format!(
                        "embedding provider {} returned inconsistent dims ({} vs {d})",
                        self.cfg.profile_id,
                        norm.len()
                    ));
                }
            } else {
                expected_dims = Some(norm.len());
            }
            vectors.push(norm);
        }

        Ok(EmbeddingOutput {
            provider_used: self.cfg.profile_id.clone(),
            model_fingerprint: self.meta.model_fingerprint.clone(),
            min_cosine: self.meta.min_cosine,
            vectors,
        })
    }
}

#[derive(Default)]
struct BreakerState {
    outcomes: VecDeque<(Instant, bool)>,
    open_until: Option<Instant>,
}

impl BreakerState {
    fn is_open(&mut self, now: Instant) -> bool {
        if let Some(until) = self.open_until {
            if now < until {
                return true;
            }
            self.open_until = None;
            self.outcomes.clear();
        }
        false
    }

    fn record(&mut self, now: Instant, ok: bool, cfg: &CircuitBreakerConfig) {
        let window = Duration::from_secs(cfg.window_seconds.max(1));
        while let Some(&(ts, _)) = self.outcomes.front() {
            if now.saturating_duration_since(ts) > window {
                self.outcomes.pop_front();
            } else {
                break;
            }
        }
        self.outcomes.push_back((now, ok));
        if ok {
            self.open_until = None;
            return;
        }
        if self.outcomes.len() >= 3 {
            let failures = self.outcomes.iter().filter(|(_, o)| !*o).count();
            let ratio = failures as f64 / self.outcomes.len() as f64;
            if ratio >= cfg.failure_ratio_threshold {
                self.open_until = Some(now + Duration::from_millis(cfg.open_duration_ms.max(1000)));
            }
        }
    }
}

/// Multi-provider embedding fallback router with sliding-window circuit breakers so a down
/// or slow embedding backend trips cleanly and fails soft to FTS5 in 0ms.
pub struct FallbackEmbeddingRouter {
    providers: Vec<Arc<dyn EmbeddingSeam>>,
    breakers: Vec<Mutex<BreakerState>>,
    breaker_cfg: CircuitBreakerConfig,
    primary_meta: EmbeddingConfigMeta,
}

impl FallbackEmbeddingRouter {
    pub fn new(
        providers: Vec<Arc<dyn EmbeddingSeam>>,
        breaker_cfg: CircuitBreakerConfig,
    ) -> Option<Self> {
        if providers.is_empty() {
            return None;
        }
        let primary_meta = providers[0].meta().clone();
        let breakers = providers
            .iter()
            .map(|_| Mutex::new(BreakerState::default()))
            .collect();
        Some(Self {
            providers,
            breakers,
            breaker_cfg,
            primary_meta,
        })
    }
}

#[async_trait]
impl EmbeddingSeam for FallbackEmbeddingRouter {
    fn provider_id(&self) -> &str {
        "embedding-router"
    }

    fn meta(&self) -> &EmbeddingConfigMeta {
        // Returns the primary provider's metadata; `embed()` returns the exact provider fingerprint used.
        &self.primary_meta
    }

    fn active_model_fingerprint(&self) -> String {
        let now = Instant::now();
        for (idx, provider) in self.providers.iter().enumerate() {
            let mut br = self.breakers[idx].lock().unwrap_or_else(|e| e.into_inner());
            if !br.is_open(now) {
                return provider.meta().model_fingerprint.clone();
            }
        }
        self.primary_meta.model_fingerprint.clone()
    }

    async fn embed(
        &self,
        texts: &[String],
        purpose: EmbeddingPurpose,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<EmbeddingOutput, String> {
        let mut last_err = "no embedding providers available".to_string();
        for (idx, provider) in self.providers.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err("embedding request cancelled".to_string());
            }
            let now = Instant::now();
            {
                let mut br = self.breakers[idx].lock().unwrap_or_else(|e| e.into_inner());
                if br.is_open(now) {
                    last_err =
                        format!("embedding provider {} circuit open", provider.provider_id());
                    continue;
                }
            }
            match provider
                .embed(texts, purpose, timeout, cancel.clone())
                .await
            {
                Ok(out) => {
                    let mut br = self.breakers[idx].lock().unwrap_or_else(|e| e.into_inner());
                    br.record(Instant::now(), true, &self.breaker_cfg);
                    return Ok(out);
                }
                Err(e) => {
                    if !cancel.is_cancelled() {
                        let mut br = self.breakers[idx].lock().unwrap_or_else(|e| e.into_inner());
                        br.record(Instant::now(), false, &self.breaker_cfg);
                    }
                    tracing::warn!(
                        provider = provider.provider_id(),
                        error = %e,
                        "embedding provider failed; falling back"
                    );
                    last_err = e;
                }
            }
        }
        Err(last_err)
    }
}

/// Zero-lock background wiki embedding indexer:
/// 1. Acquires short SQLite read lock to fetch `<= 16` unembedded `wiki_chunks`.
/// 2. Releases DB lock completely while calling `EmbeddingSeam::embed`.
/// 3. Commits quantized `i8` vectors in a short CAS transaction (`WHERE EXISTS` in `wiki_chunks`)
///    so any concurrent `Recall` / `Edit` / `Dreaming` deletion can NEVER be resurrected.
pub struct EmbeddingIndexer;

impl EmbeddingIndexer {
    pub async fn sync_pending_once(
        memory: &Arc<ScopedMemoryStore>,
        embedding: &Arc<dyn EmbeddingSeam>,
        cancel: CancellationToken,
    ) -> Result<usize, String> {
        let mut total_written = 0usize;
        let mut target_fp = embedding.active_model_fingerprint();

        for _ in 0..INDEXER_MAX_BATCHES_PER_SWEEP {
            if cancel.is_cancelled() {
                break;
            }
            let mem_read = Arc::clone(memory);
            let fp_read = target_fp.clone();
            let pending = tokio::task::spawn_blocking(move || {
                mem_read.list_unembedded_wiki_chunks(&fp_read, INDEXER_BATCH_SIZE)
            })
            .await
            .map_err(|e| format!("indexer read join error: {e}"))?
            .map_err(|e| e.to_string())?;

            if pending.is_empty() {
                break;
            }

            let texts: Vec<String> = pending.iter().map(|p| p.embed_text.clone()).collect();
            let out = embedding
                .embed(
                    &texts,
                    EmbeddingPurpose::Document,
                    INDEXER_HTTP_TIMEOUT,
                    cancel.clone(),
                )
                .await?;
            if out.vectors.len() != pending.len() {
                return Err(format!(
                    "embedding batch size mismatch: expected {}, got {}",
                    pending.len(),
                    out.vectors.len()
                ));
            }

            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let items: Vec<(String, String, Vec<u8>)> = pending
                .into_iter()
                .zip(out.vectors.iter())
                .map(|(p, vec)| (p.scope, p.chunk_hash, quantize_unit_i8(vec)))
                .collect();
            let actual_fp = out.model_fingerprint;
            let actual_fp_write = actual_fp.clone();
            let mem_write = Arc::clone(memory);
            let written = tokio::task::spawn_blocking(move || {
                mem_write.upsert_wiki_embeddings_cas(&actual_fp_write, &items, now_ts)
            })
            .await
            .map_err(|e| format!("indexer write join error: {e}"))?
            .map_err(|e| e.to_string())?;
            total_written += written;

            // If fallback served a different fingerprint than primary, advance `target_fp` to that
            // active fingerprint so the sweep finishes cleanly instead of re-embedding the same batch.
            if actual_fp != target_fp {
                target_fp = actual_fp;
            }
            if written == 0 {
                break;
            }
        }

        // Backfill unembedded `ACTIVE` sticker_bank rows (group memes & curated packs) with CAS guards
        // so model switches (`prune_stale_model_embeddings`) or transient embedding outages self-heal.
        for _ in 0..INDEXER_MAX_BATCHES_PER_SWEEP {
            if cancel.is_cancelled() {
                break;
            }
            let mem_read = Arc::clone(memory);
            let fp_read = target_fp.clone();
            let pending = tokio::task::spawn_blocking(move || {
                mem_read.list_unembedded_active_stickers(&fp_read, INDEXER_BATCH_SIZE)
            })
            .await
            .map_err(|e| format!("sticker indexer read join error: {e}"))?
            .map_err(|e| e.to_string())?;

            if pending.is_empty() {
                break;
            }

            let texts: Vec<String> = pending.iter().map(|p| p.embed_text.clone()).collect();
            let out = embedding
                .embed(
                    &texts,
                    EmbeddingPurpose::Document,
                    INDEXER_HTTP_TIMEOUT,
                    cancel.clone(),
                )
                .await?;
            if out.vectors.len() != pending.len() {
                return Err(format!(
                    "sticker embedding batch size mismatch: expected {}, got {}",
                    pending.len(),
                    out.vectors.len()
                ));
            }

            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let items: Vec<(String, String, String, Vec<u8>)> = pending
                .into_iter()
                .zip(out.vectors.iter())
                .map(|(p, vec)| (p.scope, p.phash, p.sha256, quantize_unit_i8(vec)))
                .collect();
            let actual_fp = out.model_fingerprint;
            let actual_fp_write = actual_fp.clone();
            let mem_write = Arc::clone(memory);
            let written = tokio::task::spawn_blocking(move || {
                mem_write.upsert_sticker_embeddings_cas(&actual_fp_write, &items, now_ts)
            })
            .await
            .map_err(|e| format!("sticker indexer write join error: {e}"))?
            .map_err(|e| e.to_string())?;
            total_written += written;

            if actual_fp != target_fp {
                target_fp = actual_fp;
            }
            if written == 0 {
                break;
            }
        }

        // Backfill unembedded `APPROVED` `mcp_tool_pins` rows with CAS guards so model/dimension
        // switches or startup sync timeouts self-heal without re-spawning MCP transports.
        for _ in 0..INDEXER_MAX_BATCHES_PER_SWEEP {
            if cancel.is_cancelled() {
                break;
            }
            let mem_read = Arc::clone(memory);
            let fp_read = target_fp.clone();
            let pending = tokio::task::spawn_blocking(move || {
                mem_read.list_unembedded_approved_mcp_tools(&fp_read, INDEXER_BATCH_SIZE)
            })
            .await
            .map_err(|e| format!("mcp tool indexer read join error: {e}"))?
            .map_err(|e| e.to_string())?;

            if pending.is_empty() {
                break;
            }

            let texts: Vec<String> = pending.iter().map(|p| p.embed_text.clone()).collect();
            let out = embedding
                .embed(
                    &texts,
                    EmbeddingPurpose::Document,
                    INDEXER_HTTP_TIMEOUT,
                    cancel.clone(),
                )
                .await?;
            if out.vectors.len() != pending.len() {
                return Err(format!(
                    "mcp tool embedding batch size mismatch: expected {}, got {}",
                    pending.len(),
                    out.vectors.len()
                ));
            }

            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let items: Vec<(String, String, Vec<u8>)> = pending
                .into_iter()
                .zip(out.vectors.iter())
                .map(|(p, vec)| (p.canonical_id, p.schema_sha256, quantize_unit_i8(vec)))
                .collect();
            let actual_fp = out.model_fingerprint;
            let actual_fp_write = actual_fp.clone();
            let mem_write = Arc::clone(memory);
            let written = tokio::task::spawn_blocking(move || {
                mem_write.upsert_mcp_tool_embeddings(&actual_fp_write, &items, now_ts)
            })
            .await
            .map_err(|e| format!("mcp tool indexer write join error: {e}"))?
            .map_err(|e| e.to_string())?;
            total_written += written;

            if actual_fp != target_fp {
                target_fp = actual_fp;
            }
            if written == 0 {
                break;
            }
        }

        // Backfill unembedded read-only `knowledge_chunks` (`data/knowledge/`) with CAS guards.
        for _ in 0..INDEXER_MAX_BATCHES_PER_SWEEP {
            if cancel.is_cancelled() {
                break;
            }
            let mem_read = Arc::clone(memory);
            let fp_read = target_fp.clone();
            let pending = tokio::task::spawn_blocking(move || {
                mem_read.list_unembedded_knowledge_chunks(&fp_read, INDEXER_BATCH_SIZE)
            })
            .await
            .map_err(|e| format!("knowledge indexer read join error: {e}"))?
            .map_err(|e| e.to_string())?;

            if pending.is_empty() {
                break;
            }

            let texts: Vec<String> = pending.iter().map(|p| p.embed_text.clone()).collect();
            let out = embedding
                .embed(
                    &texts,
                    EmbeddingPurpose::Document,
                    INDEXER_HTTP_TIMEOUT,
                    cancel.clone(),
                )
                .await?;
            if out.vectors.len() != pending.len() {
                return Err(format!(
                    "knowledge embedding batch size mismatch: expected {}, got {}",
                    pending.len(),
                    out.vectors.len()
                ));
            }

            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let items: Vec<(String, String, Vec<u8>)> = pending
                .into_iter()
                .zip(out.vectors.iter())
                .map(|(p, vec)| (p.scope, p.chunk_hash, quantize_unit_i8(vec)))
                .collect();
            let actual_fp = out.model_fingerprint;
            let actual_fp_write = actual_fp.clone();
            let mem_write = Arc::clone(memory);
            let written = tokio::task::spawn_blocking(move || {
                mem_write.upsert_knowledge_embeddings_cas(&actual_fp_write, &items, now_ts)
            })
            .await
            .map_err(|e| format!("knowledge indexer write join error: {e}"))?
            .map_err(|e| e.to_string())?;
            total_written += written;

            if actual_fp != target_fp {
                target_fp = actual_fp;
            }
            if written == 0 {
                break;
            }
        }

        // Backfill unembedded `ACTIVE` bi-temporal `memory_facts` with CAS guards (RFC-0005 Phase 1).
        for _ in 0..INDEXER_MAX_BATCHES_PER_SWEEP {
            if cancel.is_cancelled() {
                break;
            }
            let mem_read = Arc::clone(memory);
            let fp_read = target_fp.clone();
            let pending = tokio::task::spawn_blocking(move || {
                mem_read.list_unembedded_active_facts(&fp_read, INDEXER_BATCH_SIZE)
            })
            .await
            .map_err(|e| format!("fact indexer read join error: {e}"))?
            .map_err(|e| e.to_string())?;

            if pending.is_empty() {
                break;
            }

            let texts: Vec<String> = pending.iter().map(|p| p.embed_text.clone()).collect();
            let out = embedding
                .embed(
                    &texts,
                    EmbeddingPurpose::Document,
                    INDEXER_HTTP_TIMEOUT,
                    cancel.clone(),
                )
                .await?;
            if out.vectors.len() != pending.len() {
                return Err(format!(
                    "fact embedding batch size mismatch: expected {}, got {}",
                    pending.len(),
                    out.vectors.len()
                ));
            }

            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let items: Vec<(String, String, String, Vec<u8>)> = pending
                .into_iter()
                .zip(out.vectors.iter())
                .map(|(p, vec)| (p.scope, p.fact_id, p.source_sha256, quantize_unit_i8(vec)))
                .collect();
            let actual_fp = out.model_fingerprint;
            let actual_fp_write = actual_fp.clone();
            let mem_write = Arc::clone(memory);
            let written = tokio::task::spawn_blocking(move || {
                mem_write.upsert_fact_embeddings_cas(&actual_fp_write, &items, now_ts)
            })
            .await
            .map_err(|e| format!("fact indexer write join error: {e}"))?
            .map_err(|e| e.to_string())?;
            total_written += written;

            if actual_fp != target_fp {
                target_fp = actual_fp;
            }
            if written == 0 {
                break;
            }
        }
        Ok(total_written)
    }

    pub async fn run_background_loop(
        memory: Arc<ScopedMemoryStore>,
        embedding: Arc<dyn EmbeddingSeam>,
        shutdown: CancellationToken,
    ) {
        let notify = memory.wiki_dirty_notify();
        let initial_fp = embedding.meta().model_fingerprint.clone();
        let mem_prune = Arc::clone(&memory);
        if let Ok(Ok(pruned)) =
            tokio::task::spawn_blocking(move || mem_prune.prune_stale_model_embeddings(&initial_fp))
                .await
            && pruned > 0
        {
            tracing::info!(
                pruned,
                "pruned stale wiki embeddings after model/dimension change"
            );
        }

        loop {
            if shutdown.is_cancelled() {
                break;
            }
            match Self::sync_pending_once(&memory, &embedding, shutdown.clone()).await {
                Ok(written) => {
                    if written > 0 {
                        tracing::debug!(written, "background wiki embedding sync committed");
                    }
                    tokio::select! {
                        _ = shutdown.cancelled() => break,
                        _ = notify.notified() => {}
                        _ = tokio::time::sleep(INDEXER_IDLE_SWEEP_INTERVAL) => {}
                    }
                }
                Err(e) => {
                    if shutdown.is_cancelled() {
                        break;
                    }
                    tracing::warn!(error = %e, "background wiki embedding sync failed; backing off");
                    tokio::select! {
                        _ = shutdown.cancelled() => break,
                        _ = tokio::time::sleep(INDEXER_ERROR_BACKOFF) => {}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i8_quantization_preserves_cosine_similarity_within_half_percent() {
        let mut a = vec![0.0f32; 512];
        let mut b = vec![0.0f32; 512];
        for i in 0..512 {
            a[i] = ((i as f32) * 0.13).sin();
            b[i] = ((i as f32) * 0.13 + 0.35).sin();
        }
        let na = normalize_and_truncate_f32(&a, 512).unwrap();
        let nb = normalize_and_truncate_f32(&b, 512).unwrap();
        let exact: f32 = na.iter().zip(nb.iter()).map(|(x, y)| x * y).sum();
        let qb = quantize_unit_i8(&nb);
        assert_eq!(qb.len(), 512);
        let approx = cosine_i8_unit(&qb, &na).unwrap();
        assert!(
            (exact - approx).abs() < 0.005,
            "expected <0.5% error: exact={exact}, approx={approx}"
        );
    }

    #[test]
    fn rejects_nan_and_short_vectors_and_applies_mrl_cap() {
        assert!(normalize_and_truncate_f32(&[1.0; 16], 512).is_err());
        let mut bad = vec![0.5f32; 128];
        bad[10] = f32::NAN;
        assert!(normalize_and_truncate_f32(&bad, 512).is_err());
        let big = vec![1.0f32; 2048];
        let capped = normalize_and_truncate_f32(&big, 512).unwrap();
        assert_eq!(capped.len(), 512);
        let norm: f32 = capped.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    struct FailingEmbed {
        meta: EmbeddingConfigMeta,
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl EmbeddingSeam for FailingEmbed {
        fn provider_id(&self) -> &str {
            "failing-primary"
        }
        fn meta(&self) -> &EmbeddingConfigMeta {
            &self.meta
        }
        async fn embed(
            &self,
            _texts: &[String],
            _purpose: EmbeddingPurpose,
            _timeout: Duration,
            _cancel: CancellationToken,
        ) -> Result<EmbeddingOutput, String> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err("simulated upstream 503".to_string())
        }
    }

    struct StaticOkEmbed {
        meta: EmbeddingConfigMeta,
    }

    #[async_trait]
    impl EmbeddingSeam for StaticOkEmbed {
        fn provider_id(&self) -> &str {
            "ok-secondary"
        }
        fn meta(&self) -> &EmbeddingConfigMeta {
            &self.meta
        }
        async fn embed(
            &self,
            texts: &[String],
            _purpose: EmbeddingPurpose,
            _timeout: Duration,
            _cancel: CancellationToken,
        ) -> Result<EmbeddingOutput, String> {
            let v = normalize_and_truncate_f32(&[1.0; 64], 64).unwrap();
            Ok(EmbeddingOutput {
                provider_used: "ok-secondary".to_string(),
                model_fingerprint: self.meta.model_fingerprint.clone(),
                min_cosine: self.meta.min_cosine,
                vectors: vec![v; texts.len()],
            })
        }
    }

    #[tokio::test]
    async fn fallback_embedding_router_trips_breaker_and_skips_open_primary() {
        let primary = Arc::new(FailingEmbed {
            meta: EmbeddingConfigMeta {
                model_fingerprint: "p1:m1:64:00000000".into(),
                min_cosine: 0.58,
                max_dims: 64,
                document_prefix: None,
                query_prefix: None,
            },
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let secondary = Arc::new(StaticOkEmbed {
            meta: EmbeddingConfigMeta {
                model_fingerprint: "p2:m2:64:00000000".into(),
                min_cosine: 0.45,
                max_dims: 64,
                document_prefix: None,
                query_prefix: None,
            },
        });
        let router = FallbackEmbeddingRouter::new(
            vec![
                Arc::clone(&primary) as Arc<dyn EmbeddingSeam>,
                secondary as Arc<dyn EmbeddingSeam>,
            ],
            CircuitBreakerConfig {
                failure_ratio_threshold: 0.3,
                window_seconds: 20,
                open_duration_ms: 30_000,
            },
        )
        .unwrap();

        // 3 consecutive failures trip primary's sliding-window breaker while secondary serves all calls
        for _ in 0..3 {
            let out = router
                .embed(
                    &["hello".into()],
                    EmbeddingPurpose::Query,
                    Duration::from_millis(200),
                    CancellationToken::new(),
                )
                .await
                .unwrap();
            assert_eq!(out.provider_used, "ok-secondary");
            assert_eq!(out.model_fingerprint, "p2:m2:64:00000000");
        }
        assert_eq!(primary.calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        // Active fingerprint now reflects secondary without touching primary!
        assert_eq!(router.active_model_fingerprint(), "p2:m2:64:00000000");
        let _ = router
            .embed(
                &["world".into()],
                EmbeddingPurpose::Query,
                Duration::from_millis(200),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(
            primary.calls.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "open breaker must skip primary in 0ms"
        );
    }
}
