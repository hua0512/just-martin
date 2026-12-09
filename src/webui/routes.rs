//! Axum route handlers for the embedded Just-Martin WebUI console (RFC-0004 Pillar 2).
//!
//! - All `/api/v1/read/*` data routes query strictly through [`WebReadPool`] (isolated WAL
//!   read-only connections with `250ms` progress-handler deadlines) inside `spawn_blocking`.
//! - `/api/v1/read/config/safe` exposes ONLY environment variable names and boolean `isSet` flags
//!   — NEVER raw secret values, keys, or `.env` strings.
//! - `/api/v1/read/persona/readonly` exposes core `data/persona/` files strictly read-only.
//! - `/api/v1/admin/*` routes enforce Auth + `X-Martin-CSRF: 1` + same-origin + `allow_mutations`.

use crate::bootstrap::env_non_empty;
use crate::cognition::RoleLlmRouter;
use crate::config::{ContentLimits, ModelQuirksConfig, TelemetryBudgetConfig};
use crate::core::types::ActiveScope;
use crate::memory::read_pool::WebReadPool;
use crate::memory::store::ScopedMemoryStore;
use crate::persona::PersonaRegistry;
use crate::telemetry::TelemetrySink;
use crate::webui::auth::{
    WebAuthState, build_clear_session_cookie, build_session_set_cookie, extract_session_cookie,
    peer_ip_label, require_auth_middleware, require_csrf_middleware, security_envelope_middleware,
    set_cookie_header,
};
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::stream::Stream;
use martin_agent::{AgentEvent, EventBus};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast::error::RecvError;
use tokio_util::sync::CancellationToken;

const INDEX_HTML: &str = include_str!("assets/index.html");
const APP_JS: &str = include_str!("assets/app.js");
const STYLES_CSS: &str = include_str!("assets/styles.css");

pub struct WebAppState {
    pub auth: Arc<WebAuthState>,
    pub read_pool: Arc<WebReadPool>,
    pub memory: Arc<ScopedMemoryStore>,
    pub telemetry: Arc<TelemetrySink>,
    pub persona: Arc<PersonaRegistry>,
    pub events: EventBus,
    pub quirks_config: Option<Arc<ModelQuirksConfig>>,
    pub role_router: Option<Arc<RoleLlmRouter>>,
    pub limits: ContentLimits,
    pub telemetry_config: TelemetryBudgetConfig,
    pub mode_label: String,
    pub shutdown: CancellationToken,
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn err_json(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": msg.into() }))).into_response()
}

pub fn build_router(state: Arc<WebAppState>) -> Router {
    let auth_state = Arc::clone(&state.auth);

    // Static SPA assets + minimal unauthenticated health + login endpoint.
    let public_routes = Router::new()
        .route("/", get(serve_index))
        .route("/app.js", get(serve_app_js))
        .route("/styles.css", get(serve_styles_css))
        .route("/api/v1/read/health", get(handle_health))
        .route("/api/v1/auth/login", post(handle_login));

    // Logout requires CSRF header + same-origin (so cross-site forms cannot force logout).
    let logout_routes = Router::new()
        .route("/api/v1/auth/logout", post(handle_logout))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&auth_state),
            require_csrf_middleware,
        ));

    // Authenticated read-only dashboard & SSE stream endpoints.
    let read_routes = Router::new()
        .route("/api/v1/read/overview", get(handle_overview))
        .route("/api/v1/read/usage", get(handle_usage))
        .route("/api/v1/read/scopes", get(handle_scopes))
        .route("/api/v1/read/scopes/{stem}/events", get(handle_scope_events))
        .route("/api/v1/read/reminders", get(handle_reminders))
        .route("/api/v1/read/gate/report", get(handle_gate_report))
        .route("/api/v1/read/gate/samples", get(handle_gate_samples))
        .route("/api/v1/read/jargon", get(handle_jargon_list))
        .route("/api/v1/read/config/safe", get(handle_safe_config))
        .route("/api/v1/read/persona/readonly", get(handle_persona_readonly))
        .route("/api/v1/read/stream", get(handle_sse_stream))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&auth_state),
            require_auth_middleware,
        ));

    // Authenticated + CSRF-protected mutation endpoints (gated by `allow_mutations`).
    // Notice axum applies layers inner-to-outer: auth runs BEFORE csrf when auth wraps csrf.
    let admin_routes = Router::new()
        .route("/api/v1/admin/gate/label", post(handle_admin_gate_label))
        .route(
            "/api/v1/admin/reminders/{task_id}/cancel",
            post(handle_admin_cancel_reminder),
        )
        .route(
            "/api/v1/admin/scopes/{stem}/mask",
            post(handle_admin_save_scope_mask),
        )
        .route(
            "/api/v1/admin/jargon/{jargon_id}/update",
            post(handle_admin_update_jargon),
        )
        .layer(middleware::from_fn_with_state(
            Arc::clone(&auth_state),
            require_csrf_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&auth_state),
            require_auth_middleware,
        ));

    Router::new()
        .merge(public_routes)
        .merge(logout_routes)
        .merge(read_routes)
        .merge(admin_routes)
        .with_state(state)
        .layer(middleware::from_fn_with_state(
            auth_state,
            security_envelope_middleware,
        ))
}

async fn serve_index() -> impl IntoResponse {
    (
        [(
            CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        )],
        INDEX_HTML,
    )
}

async fn serve_app_js() -> impl IntoResponse {
    (
        [(
            CONTENT_TYPE,
            HeaderValue::from_static("application/javascript; charset=utf-8"),
        )],
        APP_JS,
    )
}

async fn serve_styles_css() -> impl IntoResponse {
    (
        [(
            CONTENT_TYPE,
            HeaderValue::from_static("text/css; charset=utf-8"),
        )],
        STYLES_CSS,
    )
}

async fn handle_health(State(state): State<Arc<WebAppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "ok": true,
        "mode": state.mode_label,
    }))
}

#[derive(Deserialize)]
struct LoginRequest {
    token: String,
}

async fn handle_login(
    State(state): State<Arc<WebAppState>>,
    req: Request<Body>,
) -> Response {
    let peer = peer_ip_label(&req);
    let is_https = state.auth.allow_remote
        && req
            .headers()
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|p| p.eq_ignore_ascii_case("https"));

    if state.auth.is_ip_locked_out(&peer) {
        return err_json(
            StatusCode::TOO_MANY_REQUESTS,
            "too many failed login attempts; retry after cooldown",
        );
    }

    let bytes = match axum::body::to_bytes(req.into_body(), 4 * 1024).await {
        Ok(b) => b,
        Err(_) => return err_json(StatusCode::BAD_REQUEST, "invalid login request body"),
    };
    let Ok(payload) = serde_json::from_slice::<LoginRequest>(&bytes) else {
        return err_json(StatusCode::BAD_REQUEST, "expected JSON {\"token\": \"...\"}");
    };

    if !state.auth.verify_master_token(payload.token.trim()) {
        state.auth.record_auth_failure(&peer);
        return err_json(StatusCode::UNAUTHORIZED, "invalid access token");
    }
    state.auth.clear_auth_failures(&peer);

    let session_token = state.auth.create_session();
    let cookie_val = build_session_set_cookie(&session_token, is_https);
    (
        StatusCode::OK,
        [set_cookie_header(cookie_val)],
        Json(serde_json::json!({
            "ok": true,
            "allowMutations": state.auth.allow_mutations,
            "mode": state.mode_label,
        })),
    )
        .into_response()
}

async fn handle_logout(State(state): State<Arc<WebAppState>>, req: Request<Body>) -> Response {
    if let Some(cookie) = extract_session_cookie(&req) {
        state.auth.revoke_session_cookie(&cookie);
    }
    (
        StatusCode::OK,
        [set_cookie_header(build_clear_session_cookie())],
        Json(serde_json::json!({ "ok": true })),
    )
        .into_response()
}

#[derive(Deserialize)]
struct OverviewQuery {
    #[serde(default = "default_days_7")]
    days: u32,
}

fn default_days_7() -> u32 {
    7
}

async fn handle_overview(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<OverviewQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let now = now_epoch_ms();
    let days = q.days.clamp(1, 90);
    let overview = match tokio::task::spawn_blocking(move || pool.query_overview(now, days)).await {
        Ok(Ok(ov)) => ov,
        Ok(Err(e)) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let live_budget = state.telemetry.live_status();
    Json(serde_json::json!({
        "overview": overview,
        "liveBudget": live_budget,
        "mode": state.mode_label,
        "allowMutations": state.auth.allow_mutations,
        "dedicatedReadPool": state.read_pool.has_dedicated_readonly_conns(),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct UsageQuery {
    #[serde(default = "default_days_7")]
    days: u32,
    scope: Option<String>,
    role: Option<String>,
    #[serde(default = "default_usage_limit")]
    limit: usize,
}

fn default_usage_limit() -> usize {
    100
}

async fn handle_usage(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<UsageQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let now = now_epoch_ms();
    let res = tokio::task::spawn_blocking(move || {
        pool.query_usage(now, q.days, q.scope.as_deref(), q.role.as_deref(), q.limit)
    })
    .await;
    match res {
        Ok(Ok(data)) => Json(data).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_scopes(State(state): State<Arc<WebAppState>>) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let now = now_epoch_ms();
    let res = tokio::task::spawn_blocking(move || pool.query_scopes(now)).await;
    match res {
        Ok(Ok(scopes)) => {
            let mask_scopes: HashSet<String> = state
                .persona
                .list_configured_mask_scopes()
                .into_iter()
                .collect();
            let enriched: Vec<serde_json::Value> = scopes
                .into_iter()
                .map(|s| {
                    let has_mask = mask_scopes.contains(&s.scope);
                    serde_json::json!({
                        "scope": s.scope,
                        "stem": s.stem,
                        "platform": s.platform,
                        "messageCount": s.message_count,
                        "lastTs": s.last_ts,
                        "activeReminders": s.active_reminders,
                        "tempoTag": s.tempo_tag,
                        "todayCostMicroUsd": s.today_cost_micro_usd,
                        "hasMask": has_mask,
                    })
                })
                .collect();
            Json(serde_json::json!({ "scopes": enriched })).into_response()
        }
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn parse_scope_stem(stem: &str) -> Result<ActiveScope, String> {
    if stem.is_empty()
        || stem.contains('/')
        || stem.contains('\\')
        || stem.contains("..")
        || stem.starts_with('_')
    {
        return Err(format!("invalid scope stem `{stem}`"));
    }
    let parts: Vec<&str> = stem.splitn(3, "__").collect();
    if parts.len() != 3 {
        return Err(format!("invalid scope stem `{stem}`"));
    }
    ActiveScope::try_from(format!("{}/{}/{}", parts[0], parts[1], parts[2]))
        .map_err(|e| format!("invalid scope stem `{stem}`: {e}"))
}

#[derive(Deserialize)]
struct ScopeEventsQuery {
    #[serde(default = "default_events_limit")]
    limit: usize,
}

fn default_events_limit() -> usize {
    60
}

async fn handle_scope_events(
    State(state): State<Arc<WebAppState>>,
    Path(stem): Path<String>,
    Query(q): Query<ScopeEventsQuery>,
) -> Response {
    let scope = match parse_scope_stem(&stem) {
        Ok(s) => s,
        Err(msg) => return err_json(StatusCode::BAD_REQUEST, msg),
    };
    let scope_key = scope.to_key();
    let pool = Arc::clone(&state.read_pool);
    let key_c = scope_key.clone();
    let events_res =
        tokio::task::spawn_blocking(move || pool.query_scope_events(&key_c, q.limit)).await;
    let mask_json = state.persona.read_scope_mask_json(&scope);
    match events_res {
        Ok(Ok(events)) => Json(serde_json::json!({
            "scope": scope_key,
            "stem": stem,
            "events": events,
            "maskJson": mask_json,
            "masksWritable": state.auth.allow_mutations && state.persona.masks_dir().is_some(),
        }))
        .into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct RemindersQuery {
    scope: Option<String>,
    #[serde(default)]
    history: bool,
}

async fn handle_reminders(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<RemindersQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let res = tokio::task::spawn_blocking(move || {
        pool.query_reminders(q.scope.as_deref(), q.history)
    })
    .await;
    match res {
        Ok(Ok(rows)) => Json(serde_json::json!({ "reminders": rows })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct GateReportQuery {
    #[serde(default = "default_min_labels")]
    min_labels: usize,
}

fn default_min_labels() -> usize {
    30
}

async fn handle_gate_report(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<GateReportQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let res =
        tokio::task::spawn_blocking(move || pool.query_gate_report_and_fit(q.min_labels)).await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct GateSamplesQuery {
    #[serde(default = "default_per_stratum")]
    per_stratum: usize,
}

fn default_per_stratum() -> usize {
    15
}

async fn handle_gate_samples(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<GateSamplesQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let res = tokio::task::spawn_blocking(move || pool.query_gate_samples(q.per_stratum)).await;
    match res {
        Ok(Ok(samples)) => Json(serde_json::json!({ "samples": samples })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SafeProfileSummary {
    id: String,
    kind: String,
    model: Option<String>,
    api_key_env: Option<String>,
    api_key_set: bool,
    has_pricing: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SafeEnvFlag {
    env_name: String,
    is_set: bool,
}

/// Strictly redacted read-only configuration view: exposes ONLY env var names and boolean
/// `isSet` presence checks — NEVER raw API keys, tokens, headers, or `.env` values.
async fn handle_safe_config(State(state): State<Arc<WebAppState>>) -> impl IntoResponse {
    let active_roles: Vec<serde_json::Value> = state
        .role_router
        .as_ref()
        .map(|r| {
            r.active_role_chains()
                .into_iter()
                .map(|(role, chain)| {
                    serde_json::json!({
                        "role": role,
                        "chain": chain.into_iter().map(|(pid, model)| {
                            serde_json::json!({ "profileId": pid, "model": model })
                        }).collect::<Vec<_>>(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let mut profiles = Vec::new();
    if let Some(cfg) = state.quirks_config.as_ref() {
        let mut ids: Vec<&String> = cfg.profiles.keys().collect();
        ids.sort();
        for id in ids {
            if let Some(p) = cfg.profiles.get(id) {
                let api_key_env = p.api_key_env.clone().or_else(|| {
                    p.gateway
                        .as_deref()
                        .and_then(|gw| cfg.gateways.get(gw))
                        .and_then(|g| g.api_key_env.clone())
                });
                let api_key_set = api_key_env
                    .as_deref()
                    .is_some_and(|env_name| env_non_empty(env_name).is_some());
                profiles.push(SafeProfileSummary {
                    id: id.clone(),
                    kind: p.kind.clone(),
                    model: p.model.clone(),
                    api_key_env,
                    api_key_set,
                    has_pricing: p.pricing.is_some(),
                });
            }
        }
    }

    const KNOWN_ENV_FLAGS: &[&str] = &[
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "CUSTOM_GATEWAY_API_KEY",
        "OPENAI_DECISIONS_API_KEY",
        "TG_BOT_TOKEN",
        "DISCORD_BOT_TOKEN",
        "ONEBOT_WS_URL",
        "ONEBOT_ACCESS_TOKEN",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "JUST_MARTIN_WEBUI_TOKEN",
    ];
    let env_status: Vec<SafeEnvFlag> = KNOWN_ENV_FLAGS
        .iter()
        .map(|&name| SafeEnvFlag {
            env_name: name.to_string(),
            is_set: env_non_empty(name).is_some(),
        })
        .collect();

    Json(serde_json::json!({
        "mode": state.mode_label,
        "allowMutations": state.auth.allow_mutations,
        "limits": state.limits,
        "telemetry": state.telemetry_config,
        "activeRoles": active_roles,
        "profiles": profiles,
        "envStatus": env_status,
    }))
}

async fn handle_persona_readonly(State(state): State<Arc<WebAppState>>) -> impl IntoResponse {
    let core_files = state.persona.list_readonly_core_files();
    let configured_masks = state.persona.list_configured_mask_scopes();
    Json(serde_json::json!({
        "identityId": state.persona.manifest.identity.id,
        "identityName": state.persona.manifest.identity.name,
        "identityRole": state.persona.manifest.identity.role,
        "coreReadOnly": true,
        "masksDirConfigured": state.persona.masks_dir().is_some(),
        "configuredMaskScopes": configured_masks,
        "coreFiles": core_files,
    }))
}

fn agent_event_to_sse(ev: AgentEvent) -> Option<Event> {
    let (event_name, payload) = match ev {
        AgentEvent::RunStart { run_id, scope } => (
            "run_start",
            serde_json::json!({
                "type": "run_start",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "scope": scope.to_key(),
            }),
        ),
        AgentEvent::StageDecision {
            run_id,
            scope,
            action,
            provider,
            latency_ms,
            shadow,
        } => (
            "stage_decision",
            serde_json::json!({
                "type": "stage_decision",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "scope": scope.to_key(),
                "action": action,
                "provider": provider,
                "latencyMs": latency_ms,
                "shadow": shadow,
            }),
        ),
        AgentEvent::ToolExecutionStart {
            run_id,
            step,
            tool_name,
            ..
        } => (
            "tool_start",
            serde_json::json!({
                "type": "tool_start",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "step": step,
                "toolName": tool_name,
            }),
        ),
        AgentEvent::ToolExecutionEnd {
            run_id,
            step,
            tool_name,
            is_error,
            duration_ms,
            ..
        } => (
            "tool_end",
            serde_json::json!({
                "type": "tool_end",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "step": step,
                "toolName": tool_name,
                "isError": is_error,
                "durationMs": duration_ms,
            }),
        ),
        AgentEvent::OutboundAudited { run_id, outcome } => (
            "outbound_audited",
            serde_json::json!({
                "type": "outbound_audited",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "outcome": outcome,
            }),
        ),
        AgentEvent::OutboundDelivered {
            run_id,
            scope,
            kind,
            message_id,
        } => (
            "outbound_delivered",
            serde_json::json!({
                "type": "outbound_delivered",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "scope": scope.to_key(),
                "kind": kind,
                "messageId": message_id,
            }),
        ),
        AgentEvent::EventRecalled { scope, event_id } => (
            "event_recalled",
            serde_json::json!({
                "type": "event_recalled",
                "ts": now_epoch_ms(),
                "scope": scope.to_key(),
                "eventId": event_id,
            }),
        ),
        AgentEvent::RunEnd {
            run_id,
            scope,
            steps,
            usage,
            cancelled,
        } => (
            "run_end",
            serde_json::json!({
                "type": "run_end",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "scope": scope.to_key(),
                "steps": steps,
                "usage": usage,
                "cancelled": cancelled,
            }),
        ),
        // Intentionally skip streaming raw delta text so sensitive/recalled draft tokens never sit in SSE buffers.
        AgentEvent::ContextBuilt { .. }
        | AgentEvent::TurnStart { .. }
        | AgentEvent::MessageDelta { .. }
        | AgentEvent::ThinkingDelta { .. }
        | AgentEvent::Steered { .. }
        | AgentEvent::FollowUpQueued { .. }
        | AgentEvent::TurnEnd { .. } => return None,
    };
    Some(Event::default().event(event_name).data(payload.to_string()))
}

async fn handle_sse_stream(
    State(state): State<Arc<WebAppState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.events.subscribe();
    let shutdown = state.shutdown.clone();
    let stream = futures_util::stream::unfold(
        (rx, shutdown, true),
        |(mut rx, shutdown, send_hello)| async move {
            if shutdown.is_cancelled() {
                return None;
            }
            if send_hello {
                let hello = Event::default()
                    .event("connected")
                    .data(serde_json::json!({ "ok": true, "ts": now_epoch_ms() }).to_string());
                return Some((Ok::<Event, Infallible>(hello), (rx, shutdown, false)));
            }
            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => return None,
                    res = rx.recv() => match res {
                        Ok(ev) => {
                            if let Some(sse_ev) = agent_event_to_sse(ev) {
                                return Some((Ok::<Event, Infallible>(sse_ev), (rx, shutdown, false)));
                            }
                        }
                        Err(RecvError::Lagged(skipped)) => {
                            let resync = Event::default().event("resync").data(
                                serde_json::json!({ "reason": "lagged", "skipped": skipped })
                                    .to_string(),
                            );
                            return Some((Ok::<Event, Infallible>(resync), (rx, shutdown, false)));
                        }
                        Err(RecvError::Closed) => return None,
                    }
                }
            }
        },
    );

    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GateLabelBody {
    decision_id: i64,
    label: String,
}

async fn handle_admin_gate_label(
    State(state): State<Arc<WebAppState>>,
    Json(body): Json<GateLabelBody>,
) -> Response {
    let mem = Arc::clone(&state.memory);
    let label = body.label.trim().to_ascii_lowercase();
    if !matches!(label.as_str(), "respond" | "silent") {
        return err_json(
            StatusCode::BAD_REQUEST,
            "label must be `respond` or `silent`",
        );
    }
    let now = now_epoch_ms();
    let res = tokio::task::spawn_blocking(move || {
        mem.label_gate_decision(body.decision_id, &label, now)
    })
    .await;
    match res {
        Ok(Ok(true)) => Json(serde_json::json!({
            "ok": true,
            "decisionId": body.decision_id,
        }))
        .into_response(),
        Ok(Ok(false)) => err_json(StatusCode::NOT_FOUND, "gate decision not found"),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_admin_cancel_reminder(
    State(state): State<Arc<WebAppState>>,
    Path(task_id): Path<String>,
) -> Response {
    let mem = Arc::clone(&state.memory);
    let now = now_epoch_ms();
    let tid = task_id.clone();
    let res = tokio::task::spawn_blocking(move || mem.cancel_reminder_by_admin(&tid, now)).await;
    match res {
        Ok(Ok(true)) => Json(serde_json::json!({
            "ok": true,
            "taskId": task_id,
            "cancelled": true,
        }))
        .into_response(),
        Ok(Ok(false)) => err_json(
            StatusCode::NOT_FOUND,
            "active scheduled reminder not found",
        ),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveScopeMaskBody {
    mask_json: String,
}

async fn handle_admin_save_scope_mask(
    State(state): State<Arc<WebAppState>>,
    Path(stem): Path<String>,
    Json(body): Json<SaveScopeMaskBody>,
) -> Response {
    let scope = match parse_scope_stem(&stem) {
        Ok(s) => s,
        Err(msg) => return err_json(StatusCode::BAD_REQUEST, msg),
    };
    let persona = Arc::clone(&state.persona);
    let scope_c = scope.clone();
    let raw = body.mask_json;
    let res =
        tokio::task::spawn_blocking(move || persona.write_scope_mask_json_safe(&scope_c, &raw))
            .await;
    match res {
        Ok(Ok(_path)) => Json(serde_json::json!({
            "ok": true,
            "scope": scope.to_key(),
            "stem": stem,
        }))
        .into_response(),
        Ok(Err(msg)) => err_json(StatusCode::BAD_REQUEST, msg),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct JargonQuery {
    scope: Option<String>,
    status: Option<String>,
    #[serde(default = "default_jargon_limit")]
    limit: usize,
}

fn default_jargon_limit() -> usize {
    200
}

async fn handle_jargon_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<JargonQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let res = tokio::task::spawn_blocking(move || {
        pool.query_scope_jargon(q.scope.as_deref(), q.status.as_deref(), q.limit)
    })
    .await;
    match res {
        Ok(Ok(entries)) => Json(serde_json::json!({ "jargon": entries })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UpdateJargonBody {
    status: Option<String>,
    meaning: Option<String>,
}

async fn handle_admin_update_jargon(
    State(state): State<Arc<WebAppState>>,
    Path(jargon_id): Path<i64>,
    Json(body): Json<UpdateJargonBody>,
) -> Response {
    let parsed_status = match body.status.as_deref() {
        Some(raw) => match crate::memory::jargon::JargonStatus::parse(raw) {
            Some(st) => Some(st),
            None => {
                return err_json(
                    StatusCode::BAD_REQUEST,
                    "status must be CANDIDATE, ACTIVE, PINNED, or REJECTED",
                );
            }
        },
        None => None,
    };
    let mem = Arc::clone(&state.memory);
    let meaning = body.meaning;
    let now = now_epoch_ms();
    let res = tokio::task::spawn_blocking(move || {
        mem.update_scope_jargon_admin(jargon_id, parsed_status, meaning.as_deref(), now)
    })
    .await;
    match res {
        Ok(Ok(true)) => Json(serde_json::json!({
            "ok": true,
            "jargonId": jargon_id,
        }))
        .into_response(),
        Ok(Ok(false)) => err_json(StatusCode::NOT_FOUND, "jargon entry not found"),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}
