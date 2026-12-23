//! Hardened Inbound Webhook Ingress (`POST /api/hooks/:hook_id`, RFC-0005 §4.3).
//!
//! Security Guarantees:
//! - Mounted on a dedicated ingress route with explicit reverse-proxy `WebhookIngressPolicy`
//!   (never colliding with WebUI `127.0.0.1` `Host: 421` and never exposing WebUI admin routes!).
//! - Constant-time RFC 2104 HMAC-SHA256 over **`"{timestamp}.{raw_body}"`** (`±300s` skew window).
//! - Bounded `(hook_id, timestamp, payload_sha256)` replay-nonce LRU cache blocking duplicate
//!   replays within a 10-minute (`600s`) window (`409 Conflict`).
//! - All accepted payloads enter SQLite `wakeup_jobs` as `WakeupJobKind::InboundWebhook`
//!   and execute strictly as `TaintFlags::UNTRUSTED_WEBHOOK` inside `<untrusted_webhook>`.

use crate::core::types::{ActiveScope, TrustTier};
use crate::memory::store::{NewWakeupJob, ScopedMemoryStore, WakeupJobKind};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::header::HOST;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_WEBHOOK_MAX_BODY_BYTES: usize = 256 * 1024;
pub const DEFAULT_WEBHOOK_SKEW_SECS: i64 = 300;
pub const DEFAULT_WEBHOOK_REPLAY_WINDOW_SECS: i64 = 600;
pub const DEFAULT_WEBHOOK_REPLAY_CACHE_CAP: usize = 4_096;

/// Declarative endpoint registration for one inbound webhook (`hook_id`).
#[derive(Debug, Clone)]
pub struct WebhookEndpointConfig {
    pub hook_id: String,
    pub secret: String,
    pub target_scope: ActiveScope,
    pub target_channel_id: String,
    pub prompt_prefix: Option<String>,
}

/// Dedicated reverse-proxy host & ingress policy for `/api/hooks/:hook_id`, completely decoupled
/// from WebUI's loopback `127.0.0.1` `Host` allowlist.
#[derive(Debug, Clone)]
pub struct WebhookIngressPolicy {
    pub allowed_hosts: HashSet<String>,
    pub max_body_bytes: usize,
    pub max_skew_secs: i64,
    pub replay_window_secs: i64,
    pub replay_cache_cap: usize,
}

impl Default for WebhookIngressPolicy {
    fn default() -> Self {
        Self {
            allowed_hosts: HashSet::new(),
            max_body_bytes: DEFAULT_WEBHOOK_MAX_BODY_BYTES,
            max_skew_secs: DEFAULT_WEBHOOK_SKEW_SECS,
            replay_window_secs: DEFAULT_WEBHOOK_REPLAY_WINDOW_SECS,
            replay_cache_cap: DEFAULT_WEBHOOK_REPLAY_CACHE_CAP,
        }
    }
}

impl WebhookIngressPolicy {
    pub fn with_allowed_hosts(hosts: impl IntoIterator<Item = String>) -> Self {
        let mut set = HashSet::new();
        for h in hosts {
            let norm = h.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                set.insert(norm);
            }
        }
        Self {
            allowed_hosts: set,
            ..Self::default()
        }
    }

    /// Validates the `Host` header against configured reverse-proxy ingress hosts.
    /// If `allowed_hosts` is non-empty, requires exact host (or host-without-port) match.
    pub fn is_host_allowed(&self, raw_host: Option<&str>) -> bool {
        if self.allowed_hosts.is_empty() {
            return raw_host.is_some_and(|h| !h.trim().is_empty());
        }
        let Some(host) = raw_host.map(|h| h.trim().to_ascii_lowercase()) else {
            return false;
        };
        if self.allowed_hosts.contains(&host) {
            return true;
        }
        let host_no_port = host.split(':').next().unwrap_or(&host);
        self.allowed_hosts.contains(host_no_port)
    }
}

/// Pure-Rust RFC 2104 HMAC-SHA256 (`unsafe_code = "forbid"`, zero extra crates).
pub fn compute_hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let digest = Sha256::digest(key);
        key_block[..32].copy_from_slice(&digest);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5Cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

/// Computes `sha256=<hex>` HMAC signature over `"{timestamp}.{raw_body}"`.
pub fn sign_webhook_payload(secret: &str, timestamp: i64, raw_body: &[u8]) -> String {
    let ts_str = timestamp.to_string();
    let mut msg = Vec::with_capacity(ts_str.len() + 1 + raw_body.len());
    msg.extend_from_slice(ts_str.as_bytes());
    msg.push(b'.');
    msg.extend_from_slice(raw_body);
    let mac = compute_hmac_sha256(secret.as_bytes(), &msg);
    format!("sha256={}", hex::encode(mac))
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebhookVerifyError {
    MissingTimestamp,
    InvalidTimestamp,
    TimestampSkewExceeded,
    MissingSignature,
    InvalidSignatureFormat,
    SignatureMismatch,
    ReplayDetected,
}

impl WebhookVerifyError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::ReplayDetected => StatusCode::CONFLICT,
            Self::TimestampSkewExceeded
            | Self::SignatureMismatch
            | Self::MissingSignature
            | Self::InvalidSignatureFormat => StatusCode::UNAUTHORIZED,
            Self::MissingTimestamp | Self::InvalidTimestamp => StatusCode::BAD_REQUEST,
        }
    }

    pub fn message(&self) -> &'static str {
        match self {
            Self::MissingTimestamp => "missing X-Martin-Timestamp header",
            Self::InvalidTimestamp => "invalid X-Martin-Timestamp header",
            Self::TimestampSkewExceeded => "webhook timestamp outside +/-300s skew window",
            Self::MissingSignature => "missing X-Martin-Signature header",
            Self::InvalidSignatureFormat => {
                "invalid X-Martin-Signature format (expected sha256=<64-hex>)"
            }
            Self::SignatureMismatch => "webhook HMAC-SHA256 signature verification failed",
            Self::ReplayDetected => "duplicate webhook replay rejected within 10m nonce window",
        }
    }
}

/// Verifies `X-Martin-Timestamp` (`±max_skew_secs`) and constant-time HMAC-SHA256 over
/// `"{timestamp}.{raw_body}"`.
pub fn verify_webhook_hmac(
    secret: &str,
    timestamp_raw: &str,
    raw_body: &[u8],
    signature_raw: &str,
    now_secs: i64,
    max_skew_secs: i64,
) -> Result<i64, WebhookVerifyError> {
    let ts_trimmed = timestamp_raw.trim();
    if ts_trimmed.is_empty() {
        return Err(WebhookVerifyError::MissingTimestamp);
    }
    let ts: i64 = ts_trimmed
        .parse()
        .map_err(|_| WebhookVerifyError::InvalidTimestamp)?;
    if (now_secs - ts).abs() > max_skew_secs {
        return Err(WebhookVerifyError::TimestampSkewExceeded);
    }

    let sig_trimmed = signature_raw.trim();
    if sig_trimmed.is_empty() {
        return Err(WebhookVerifyError::MissingSignature);
    }
    let hex_part = sig_trimmed
        .strip_prefix("sha256=")
        .or_else(|| sig_trimmed.strip_prefix("SHA256="))
        .unwrap_or(sig_trimmed);
    let decoded = hex::decode(hex_part).map_err(|_| WebhookVerifyError::InvalidSignatureFormat)?;
    if decoded.len() != 32 {
        return Err(WebhookVerifyError::InvalidSignatureFormat);
    }
    let mut provided = [0u8; 32];
    provided.copy_from_slice(&decoded);

    let mut msg = Vec::with_capacity(ts_trimmed.len() + 1 + raw_body.len());
    msg.extend_from_slice(ts_trimmed.as_bytes());
    msg.push(b'.');
    msg.extend_from_slice(raw_body);
    let expected = compute_hmac_sha256(secret.as_bytes(), &msg);

    if !ct_eq_32(&expected, &provided) {
        return Err(WebhookVerifyError::SignatureMismatch);
    }
    Ok(ts)
}

/// Bounded `(hook_id, timestamp, payload_sha256)` replay-nonce LRU cache blocking duplicate
/// replays within `replay_window_secs` (default 10 minutes).
pub struct ReplayNonceCache {
    window_secs: i64,
    cap: usize,
    entries: HashMap<String, i64>,
    order: VecDeque<(String, i64)>,
}

impl ReplayNonceCache {
    pub fn new(window_secs: i64, cap: usize) -> Self {
        Self {
            window_secs: window_secs.max(60),
            cap: cap.clamp(64, 65_536),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Inserts `(hook_id, timestamp, payload_sha256)` if unseen within `window_secs`, returning
    /// `Err(WebhookVerifyError::ReplayDetected)` on duplicate replay.
    pub fn check_and_record(
        &mut self,
        hook_id: &str,
        timestamp: i64,
        raw_body: &[u8],
        now_secs: i64,
    ) -> Result<String, WebhookVerifyError> {
        let cutoff = now_secs.saturating_sub(self.window_secs);
        while let Some(&(_, seen_at)) = self.order.front() {
            if seen_at < cutoff {
                let (k, _) = self.order.pop_front().unwrap();
                if self.entries.get(&k).copied() == Some(seen_at) {
                    self.entries.remove(&k);
                }
            } else {
                break;
            }
        }

        let payload_sha = hex::encode(Sha256::digest(raw_body));
        let nonce_key = format!("{hook_id}:{timestamp}:{payload_sha}");
        if let Some(&prev_seen) = self.entries.get(&nonce_key)
            && prev_seen >= cutoff
        {
            return Err(WebhookVerifyError::ReplayDetected);
        }

        while self.entries.len() >= self.cap {
            if let Some((oldest_key, oldest_ts)) = self.order.pop_front() {
                if self.entries.get(&oldest_key).copied() == Some(oldest_ts) {
                    self.entries.remove(&oldest_key);
                }
            } else {
                break;
            }
        }
        self.entries.insert(nonce_key.clone(), now_secs);
        self.order.push_back((nonce_key, now_secs));
        Ok(payload_sha)
    }

    /// Rolls back a freshly recorded replay nonce if durable SQLite enqueue fails, so a transient
    /// storage error never locks out legitimate sender retries with `409 Conflict`.
    pub fn rollback_nonce(&mut self, hook_id: &str, timestamp: i64, payload_sha: &str) {
        let nonce_key = format!("{hook_id}:{timestamp}:{payload_sha}");
        self.entries.remove(&nonce_key);
    }
}

/// Shared state powering the dedicated `/api/hooks/:hook_id` ingress router.
pub struct WebhookIngressState {
    pub policy: WebhookIngressPolicy,
    pub memory: Arc<ScopedMemoryStore>,
    endpoints: Mutex<HashMap<String, WebhookEndpointConfig>>,
    replay_cache: Mutex<ReplayNonceCache>,
}

impl WebhookIngressState {
    pub fn new(
        memory: Arc<ScopedMemoryStore>,
        policy: WebhookIngressPolicy,
        endpoints: Vec<WebhookEndpointConfig>,
    ) -> Self {
        let mut map = HashMap::new();
        for ep in endpoints {
            map.insert(ep.hook_id.clone(), ep);
        }
        let cache = ReplayNonceCache::new(policy.replay_window_secs, policy.replay_cache_cap);
        Self {
            policy,
            memory,
            endpoints: Mutex::new(map),
            replay_cache: Mutex::new(cache),
        }
    }

    pub fn register_endpoint(&self, ep: WebhookEndpointConfig) {
        self.endpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ep.hook_id.clone(), ep);
    }

    pub fn get_endpoint(&self, hook_id: &str) -> Option<WebhookEndpointConfig> {
        self.endpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(hook_id)
            .cloned()
    }
}

fn now_epoch_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Dedicated Axum handler for `POST /api/hooks/{hook_id}`.
pub async fn handle_inbound_webhook(
    State(state): State<Arc<WebhookIngressState>>,
    Path(hook_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let raw_host = headers.get(HOST).and_then(|v| v.to_str().ok());
    if !state.policy.is_host_allowed(raw_host) {
        return (
            StatusCode::MISDIRECTED_REQUEST,
            Json(serde_json::json!({ "error": "webhook Host header rejected by ingress policy" })),
        )
            .into_response();
    }

    if body.len() > state.policy.max_body_bytes {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(serde_json::json!({ "error": "webhook payload exceeds max_body_bytes" })),
        )
            .into_response();
    }

    let Some(endpoint) = state.get_endpoint(&hook_id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "unknown webhook hook_id" })),
        )
            .into_response();
    };

    let ts_header = headers
        .get("x-martin-timestamp")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let sig_header = headers
        .get("x-martin-signature")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let now_s = now_epoch_secs();
    let verified_ts = match verify_webhook_hmac(
        &endpoint.secret,
        ts_header,
        &body,
        sig_header,
        now_s,
        state.policy.max_skew_secs,
    ) {
        Ok(ts) => ts,
        Err(err) => {
            return (
                err.status_code(),
                Json(serde_json::json!({ "error": err.message() })),
            )
                .into_response();
        }
    };

    let payload_sha = {
        let mut cache = state.replay_cache.lock().unwrap_or_else(|e| e.into_inner());
        match cache.check_and_record(&hook_id, verified_ts, &body, now_s) {
            Ok(sha) => sha,
            Err(err) => {
                return (
                    err.status_code(),
                    Json(serde_json::json!({ "error": err.message() })),
                )
                    .into_response();
            }
        }
    };

    let body_text = String::from_utf8_lossy(&body)
        .chars()
        .take(16_000)
        .collect::<String>();
    let now_ms = now_epoch_ms();
    let payload_json = serde_json::json!({
        "hook_id": hook_id,
        "timestamp": verified_ts,
        "payload_sha256": payload_sha,
        "body": body_text,
        "prompt_prefix": endpoint.prompt_prefix,
        "received_at": now_ms,
    })
    .to_string();

    let mem = Arc::clone(&state.memory);
    let new_job = NewWakeupJob {
        kind: WakeupJobKind::InboundWebhook,
        scope: endpoint.target_scope.to_key(),
        channel_id: endpoint.target_channel_id,
        requester_id: format!("webhook:{hook_id}"),
        effective_tier: TrustTier::Member,
        schedule_kind: "once".to_string(),
        cron_expr: None,
        tz_spec: "UTC+00:00".to_string(),
        run_at: now_ms,
        payload_json,
        source_event_ids: Vec::new(),
        deliver_if_changed: false,
        max_fires: 1,
    };
    let rollback_sha = payload_sha.clone();
    match tokio::task::spawn_blocking(move || mem.insert_wakeup_job(&new_job, now_ms)).await {
        Ok(Ok(job)) => (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "ok": true,
                "jobId": job.job_id,
                "hookId": hook_id,
            })),
        )
            .into_response(),
        Ok(Err(e)) => {
            state
                .replay_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .rollback_nonce(&hook_id, verified_ts, &rollback_sha);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response()
        }
        Err(e) => {
            state
                .replay_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .rollback_nonce(&hook_id, verified_ts, &rollback_sha);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response()
        }
    }
}
