//! Security middleware and session authentication for the embedded WebUI console (RFC-0004 Pillar 2).
//!
//! Enforces defense-in-depth across every HTTP request:
//! - Strict `Host` allowlist (`421 Misdirected Request`) blocking DNS-rebinding attacks.
//! - Unconditional rejection (`400 Bad Request`) of `?token=` / `?access_token=` / `?api_key=` query parameters.
//! - Constant-time SHA-256 token verification + per-IP failure lockout (`429 Too Many Requests`).
//! - `HttpOnly; SameSite=Strict` session cookies minted by `POST /api/v1/auth/login` (bounded `MAX_SESSIONS = 32`).
//! - `X-Martin-CSRF: 1` + same-origin `Origin`/`Referer` enforcement (`403 Forbidden`) on all mutating routes.
//! - Hardened security response headers (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).

use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::header::{AUTHORIZATION, CACHE_CONTROL, COOKIE, HOST, ORIGIN, REFERER, SET_COOKIE};
use axum::http::{HeaderName, HeaderValue, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use uuid::Uuid;

pub const SESSION_COOKIE_NAME: &str = "jm_session";
pub const CSRF_HEADER_NAME: &str = "x-martin-csrf";
const MAX_SESSIONS: usize = 32;
const SESSION_TTL: Duration = Duration::from_secs(24 * 60 * 60);
const MAX_FAILURES_BEFORE_LOCKOUT: u32 = 5;
const FAILURE_WINDOW: Duration = Duration::from_secs(5 * 60);
const LOCKOUT_DURATION: Duration = Duration::from_secs(60);
const MAX_LOCKOUT_TRACKED_IPS: usize = 512;

const CSP_POLICY: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

#[derive(Debug, Clone)]
struct FailureRecord {
    count: u32,
    window_start: Instant,
    locked_until: Option<Instant>,
}

/// Shared authentication, Host allowlist, session table, and per-IP brute-force guard.
pub struct WebAuthState {
    token_sha256: [u8; 32],
    allowed_hosts: HashSet<String>,
    pub allow_remote: bool,
    pub allow_mutations: bool,
    sessions: Mutex<HashMap<[u8; 32], Instant>>,
    failures: Mutex<HashMap<String, FailureRecord>>,
}

impl WebAuthState {
    pub fn new(
        token: &str,
        bound_addr: SocketAddr,
        allow_remote: bool,
        allow_mutations: bool,
        extra_allowed_hosts: &[String],
    ) -> Self {
        let mut allowed_hosts = HashSet::new();
        let port = bound_addr.port();
        // Loopback hosts are always allowed for the actual bound port.
        allowed_hosts.insert(format!("127.0.0.1:{port}"));
        allowed_hosts.insert(format!("localhost:{port}"));
        allowed_hosts.insert(format!("[::1]:{port}"));
        if port == 80 {
            allowed_hosts.insert("127.0.0.1".to_string());
            allowed_hosts.insert("localhost".to_string());
            allowed_hosts.insert("[::1]".to_string());
        }
        if allow_remote {
            match bound_addr.ip() {
                IpAddr::V4(v4) if !v4.is_unspecified() => {
                    allowed_hosts.insert(format!("{v4}:{port}"));
                }
                IpAddr::V6(v6) if !v6.is_unspecified() => {
                    allowed_hosts.insert(format!("[{v6}]:{port}"));
                }
                _ => {}
            }
            for raw in extra_allowed_hosts {
                let norm = raw.trim().to_ascii_lowercase();
                if !norm.is_empty() {
                    allowed_hosts.insert(norm.clone());
                    if !norm.contains(':') {
                        allowed_hosts.insert(format!("{norm}:{port}"));
                    }
                }
            }
        }
        Self {
            token_sha256: sha256_bytes(token.as_bytes()),
            allowed_hosts,
            allow_remote,
            allow_mutations,
            sessions: Mutex::new(HashMap::new()),
            failures: Mutex::new(HashMap::new()),
        }
    }

    pub fn is_host_allowed(&self, raw_host: &str) -> bool {
        let host = raw_host.trim().to_ascii_lowercase();
        !host.is_empty() && self.allowed_hosts.contains(&host)
    }

    pub fn verify_master_token(&self, candidate: &str) -> bool {
        let digest = sha256_bytes(candidate.as_bytes());
        ct_eq_32(&digest, &self.token_sha256)
    }

    pub fn is_ip_locked_out(&self, peer: &str) -> bool {
        let now = Instant::now();
        let mut map = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = map.get(peer)
            && let Some(until) = rec.locked_until
        {
            if now < until {
                return true;
            }
            map.remove(peer);
        }
        false
    }

    pub fn record_auth_failure(&self, peer: &str) {
        let now = Instant::now();
        let mut map = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= MAX_LOCKOUT_TRACKED_IPS && !map.contains_key(peer) {
            map.retain(|_, v| {
                v.locked_until.is_some_and(|u| now < u)
                    || now.saturating_duration_since(v.window_start) < FAILURE_WINDOW
            });
            if map.len() >= MAX_LOCKOUT_TRACKED_IPS
                && let Some(first_key) = map.keys().next().cloned()
            {
                map.remove(&first_key);
            }
        }
        let rec = map.entry(peer.to_string()).or_insert(FailureRecord {
            count: 0,
            window_start: now,
            locked_until: None,
        });
        if now.saturating_duration_since(rec.window_start) > FAILURE_WINDOW {
            rec.count = 0;
            rec.window_start = now;
            rec.locked_until = None;
        }
        rec.count = rec.count.saturating_add(1);
        if rec.count >= MAX_FAILURES_BEFORE_LOCKOUT {
            rec.locked_until = Some(now + LOCKOUT_DURATION);
        }
    }

    pub fn clear_auth_failures(&self, peer: &str) {
        self.failures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(peer);
    }

    pub fn create_session(&self) -> String {
        let raw_token = generate_random_hex_token_64();
        let key = sha256_bytes(raw_token.as_bytes());
        let now = Instant::now();
        let expires = now + SESSION_TTL;

        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions.retain(|_, exp| *exp > now);
        while sessions.len() >= MAX_SESSIONS {
            if let Some(oldest_key) = sessions
                .iter()
                .min_by_key(|(_, exp)| **exp)
                .map(|(k, _)| *k)
            {
                sessions.remove(&oldest_key);
            } else {
                break;
            }
        }
        sessions.insert(key, expires);
        raw_token
    }

    pub fn validate_session_cookie(&self, raw_cookie_value: &str) -> bool {
        if raw_cookie_value.len() != 64 || !raw_cookie_value.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return false;
        }
        let key = sha256_bytes(raw_cookie_value.as_bytes());
        let now = Instant::now();
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        match sessions.get(&key).copied() {
            Some(exp) if exp > now => true,
            Some(_) => {
                sessions.remove(&key);
                false
            }
            None => false,
        }
    }

    pub fn revoke_session_cookie(&self, raw_cookie_value: &str) {
        let key = sha256_bytes(raw_cookie_value.as_bytes());
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }
}

/// Generates a 256-bit (64 lowercase hex characters) cryptographically random token from OS CSPRNG.
pub fn generate_random_hex_token_64() -> String {
    let mut hasher = Sha256::new();
    hasher.update(Uuid::new_v4().as_bytes());
    hasher.update(Uuid::new_v4().as_bytes());
    hasher.update(Uuid::new_v4().as_bytes());
    hex::encode(hasher.finalize())
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let out = hasher.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn extract_session_cookie(req: &Request<Body>) -> Option<String> {
    for val in req.headers().get_all(COOKIE) {
        let Ok(raw) = val.to_str() else {
            continue;
        };
        for part in raw.split(';') {
            let trimmed = part.trim();
            if let Some(v) = trimmed.strip_prefix(&format!("{SESSION_COOKIE_NAME}=")) {
                let cleaned = v.trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

pub fn build_session_set_cookie(session_token: &str, secure: bool) -> String {
    let mut s = format!(
        "{SESSION_COOKIE_NAME}={session_token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=86400"
    );
    if secure {
        s.push_str("; Secure");
    }
    s
}

pub fn build_clear_session_cookie() -> String {
    format!("{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")
}

pub fn peer_ip_label(req: &Request<Body>) -> String {
    req.extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip().to_string())
        .unwrap_or_else(|| "local".to_string())
}

fn has_forbidden_query_token(query: Option<&str>) -> bool {
    let Some(q) = query else {
        return false;
    };
    for pair in q.split('&') {
        let key = pair
            .split('=')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if matches!(key.as_str(), "token" | "access_token" | "api_key") {
            return true;
        }
    }
    false
}

fn json_error_response(status: StatusCode, msg: &str) -> Response {
    let body = serde_json::json!({ "error": msg }).to_string();
    (
        status,
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=utf-8"),
        )],
        body,
    )
        .into_response()
}

fn apply_security_headers(resp: &mut Response, is_api_path: bool) {
    let headers = resp.headers_mut();
    let csp_name = HeaderName::from_static("content-security-policy");
    if !headers.contains_key(&csp_name) {
        headers.insert(csp_name, HeaderValue::from_static(CSP_POLICY));
    }
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    let xfo_name = HeaderName::from_static("x-frame-options");
    if !headers.contains_key(&xfo_name) {
        headers.insert(xfo_name, HeaderValue::from_static("DENY"));
    }
    headers.insert(
        HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
    if is_api_path {
        headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
}

/// Global outermost middleware enforcing DNS-rebinding `Host` allowlist (`421`),
/// unconditional `?token=` query rejection (`400`), and strict CSP/security headers on every route.
pub async fn security_envelope_middleware(
    State(auth): State<Arc<WebAuthState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let is_api_path = req.uri().path().starts_with("/api/");

    // 1. DNS-rebinding `Host` allowlist check (421 Misdirected Request).
    let host_ok = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|h| auth.is_host_allowed(h));
    if !host_ok {
        let mut resp = json_error_response(
            StatusCode::MISDIRECTED_REQUEST,
            "Host header rejected by DNS-rebinding protection",
        );
        apply_security_headers(&mut resp, true);
        return resp;
    }

    // 2. Forbid credentials in URL query string on ALL routes (including SSE).
    if has_forbidden_query_token(req.uri().query()) {
        let mut resp = json_error_response(
            StatusCode::BAD_REQUEST,
            "query token parameter is forbidden; authenticate via POST /api/v1/auth/login cookie or Authorization Bearer header",
        );
        apply_security_headers(&mut resp, true);
        return resp;
    }

    let mut resp = next.run(req).await;
    apply_security_headers(&mut resp, is_api_path);
    resp
}

/// Authentication middleware protecting `/api/v1/read/*` (excluding `/health`) and `/api/v1/admin/*`.
/// Accepts a valid `HttpOnly` `jm_session` cookie OR `Authorization: Bearer <token>`.
pub async fn require_auth_middleware(
    State(auth): State<Arc<WebAuthState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let peer = peer_ip_label(&req);

    // 1. Session cookie path (fast constant-time hash lookup).
    if let Some(cookie_val) = extract_session_cookie(&req)
        && auth.validate_session_cookie(&cookie_val)
    {
        return next.run(req).await;
    }

    // 2. Bearer token path (for CLI/programmatic clients & tests, rate-limited per IP).
    if let Some(auth_hdr) = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if auth.is_ip_locked_out(&peer) {
            return json_error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "too many failed authentication attempts; retry later",
            );
        }
        if let Some(bearer) = auth_hdr
            .strip_prefix("Bearer ")
            .or_else(|| auth_hdr.strip_prefix("bearer "))
        {
            if auth.verify_master_token(bearer.trim()) {
                auth.clear_auth_failures(&peer);
                return next.run(req).await;
            }
            auth.record_auth_failure(&peer);
            return json_error_response(StatusCode::UNAUTHORIZED, "invalid bearer token");
        }
    }

    json_error_response(StatusCode::UNAUTHORIZED, "authentication required")
}

fn origin_or_referer_matches_allowed_host(raw_url: &str, auth: &WebAuthState) -> bool {
    let Ok(parsed) = url::Url::parse(raw_url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host_port = match parsed.port() {
        Some(p) => format!("{host}:{p}"),
        None => host.to_string(),
    };
    auth.is_host_allowed(&host_port)
}

/// CSRF + mutation-policy middleware protecting `/api/v1/admin/*` and `/api/v1/auth/logout`.
pub async fn require_csrf_middleware(
    State(auth): State<Arc<WebAuthState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    // 1. Require explicit custom header (`X-Martin-CSRF: 1`) so cross-site forms cannot forge POSTs.
    let csrf_ok = req
        .headers()
        .get(CSRF_HEADER_NAME)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "1");
    if !csrf_ok {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "missing or invalid X-Martin-CSRF: 1 header",
        );
    }

    // 2. If `Origin` is present, enforce exact allowed host match; else validate `Referer` if present.
    if let Some(origin) = req.headers().get(ORIGIN).and_then(|v| v.to_str().ok()) {
        if !origin_or_referer_matches_allowed_host(origin, &auth) {
            return json_error_response(
                StatusCode::FORBIDDEN,
                "cross-origin Origin header rejected",
            );
        }
    } else if let Some(referer) = req.headers().get(REFERER).and_then(|v| v.to_str().ok())
        && !origin_or_referer_matches_allowed_host(referer, &auth)
    {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "cross-origin Referer header rejected",
        );
    }

    // 3. Admin routes additionally enforce `allow_mutations`.
    if (req.uri().path().starts_with("/api/v1/admin/")
        || req.uri().path().starts_with("/api/admin/"))
        && !auth.allow_mutations
    {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "WebUI mutations are disabled in read-only mode",
        );
    }

    next.run(req).await
}

/// Helper to attach `Set-Cookie` header cleanly on login/logout responses.
pub fn set_cookie_header(value: String) -> (axum::http::header::HeaderName, HeaderValue) {
    (
        SET_COOKIE,
        HeaderValue::from_str(&value).unwrap_or_else(|_| HeaderValue::from_static("")),
    )
}
