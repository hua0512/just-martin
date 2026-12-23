//! Axum route handlers for the embedded Just-Martin WebUI console (RFC-0004 Pillar 2).
//!
//! - All `/api/v1/read/*` data routes query strictly through [`WebReadPool`] (isolated WAL
//!   read-only connections with `250ms` progress-handler deadlines) inside `spawn_blocking`.
//! - `/api/v1/read/config/safe` exposes ONLY environment variable names and boolean `isSet` flags
//!   — NEVER raw secret values, keys, or `.env` strings.
//! - `/api/v1/read/persona/readonly` exposes core `data/persona/` files strictly read-only.
//! - `/api/v1/admin/*` routes enforce Auth + `X-Martin-CSRF: 1` + same-origin + `allow_mutations`.

use crate::bootstrap::{HotReloader, SingleKeySetupRequest, env_non_empty};
use crate::cognition::{DispatchOptions, RoleLlmRouter, SocialEngine};
use crate::config::{ContentLimits, ModelQuirksConfig, TelemetryBudgetConfig};
use crate::core::types::{
    ActiveScope, EventFrame, InboundEvent, InboundEventKind, OutboundAction, TrustTier,
};
use crate::memory::read_pool::WebReadPool;
use crate::memory::store::ScopedMemoryStore;
use crate::persona::PersonaRegistry;
use crate::telemetry::TelemetrySink;
use crate::webui::auth::{
    WebAuthState, build_clear_session_cookie, build_session_set_cookie, extract_session_cookie,
    peer_ip_label, require_auth_middleware, require_csrf_middleware, security_envelope_middleware,
    set_cookie_header,
};
use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderValue, Request, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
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
    pub engine_slot: Arc<std::sync::RwLock<Option<Arc<SocialEngine>>>>,
    pub reloader_slot: Arc<std::sync::RwLock<Option<Arc<HotReloader>>>>,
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
    build_router_with_webhooks(state, None)
}

/// Builds the full Axum router with WebUI console routes protected by `security_envelope_middleware`
/// AND an optional dedicated `/api/hooks/{hook_id}` ingress sub-router governed strictly by
/// `WebhookIngressPolicy` (decoupled from WebUI's `127.0.0.1` Host allowlist, RFC-0005 §4.3).
pub fn build_router_with_webhooks(
    state: Arc<WebAppState>,
    webhook_ingress: Option<Arc<crate::webui::webhooks::WebhookIngressState>>,
) -> Router {
    let auth_state = Arc::clone(&state.auth);

    // Static SPA assets + `/a/{slug}` public SPA shell + minimal unauthenticated health + login.
    // Serving `/a/{slug}` as the SPA shell lets chat links work seamlessly with `SameSite=Strict`
    // cookies when `app.js` performs same-origin `fetch('/api/v1/read/artifacts/{slug}')`.
    let public_routes = Router::new()
        .route("/", get(serve_index))
        .route("/a/{slug}", get(serve_index))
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
        .route(
            "/api/v1/read/scopes/{stem}/events",
            get(handle_scope_events),
        )
        .route("/api/v1/read/reminders", get(handle_reminders))
        .route("/api/v1/read/gate/report", get(handle_gate_report))
        .route("/api/v1/read/gate/samples", get(handle_gate_samples))
        .route("/api/v1/read/jargon", get(handle_jargon_list))
        .route("/api/v1/read/facts", get(handle_facts_list))
        .route("/api/v1/read/approvals", get(handle_approvals_list))
        .route("/api/v1/read/workflows", get(handle_workflows_list))
        .route("/api/v1/read/artifacts", get(handle_artifacts_list))
        .route("/api/v1/read/artifacts/{slug}", get(handle_artifact_get))
        .route(
            "/api/v1/read/artifacts/{slug}/raw",
            get(handle_artifact_raw_iframe),
        )
        .route("/api/v1/read/skills", get(handle_skills_list))
        .route("/api/v1/read/skills/{slug}", get(handle_skill_get))
        .route("/api/v1/read/expressions", get(handle_expressions_list))
        .route("/api/v1/read/config/safe", get(handle_safe_config))
        .route(
            "/api/v1/read/persona/readonly",
            get(handle_persona_readonly),
        )
        .route("/api/v1/read/traces", get(handle_read_traces))
        .route("/api/v1/read/webchat/history", get(handle_webchat_history))
        .route("/api/v1/read/setup/status", get(handle_setup_status))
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
        .route(
            "/api/v1/admin/facts/{fact_id}/action",
            post(handle_admin_fact_action),
        )
        .route(
            "/api/v1/admin/approvals/{short_id}/resolve",
            post(handle_admin_resolve_approval),
        )
        .route(
            "/api/v1/admin/skills/{slug}/action",
            post(handle_admin_skill_action),
        )
        .route(
            "/api/v1/admin/expressions/{expr_id}/action",
            post(handle_admin_expression_action),
        )
        .route("/api/v1/admin/reload", post(handle_admin_reload))
        .route("/api/admin/reload", post(handle_admin_reload))
        .route(
            "/api/v1/admin/setup/configure",
            post(handle_admin_setup_configure),
        )
        .route(
            "/api/v1/admin/webchat/send",
            post(handle_admin_webchat_send),
        )
        .layer(middleware::from_fn_with_state(
            Arc::clone(&auth_state),
            require_csrf_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&auth_state),
            require_auth_middleware,
        ));

    let webui_router = Router::new()
        .merge(public_routes)
        .merge(logout_routes)
        .merge(read_routes)
        .merge(admin_routes)
        .with_state(state)
        .layer(middleware::from_fn_with_state(
            auth_state,
            security_envelope_middleware,
        ));

    if let Some(wh) = webhook_ingress {
        let hook_router = Router::new()
            .route(
                "/api/hooks/{hook_id}",
                post(crate::webui::webhooks::handle_inbound_webhook),
            )
            .with_state(wh);
        webui_router.merge(hook_router)
    } else {
        webui_router
    }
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

async fn handle_login(State(state): State<Arc<WebAppState>>, req: Request<Body>) -> Response {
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
        return err_json(
            StatusCode::BAD_REQUEST,
            "expected JSON {\"token\": \"...\"}",
        );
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
    let res =
        tokio::task::spawn_blocking(move || pool.query_reminders(q.scope.as_deref(), q.history))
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
        AgentEvent::ApprovalRequired {
            run_id,
            scope,
            tool_name,
            taint_flags,
            reason,
        } => (
            "approval_required",
            serde_json::json!({
                "type": "approval_required",
                "ts": now_epoch_ms(),
                "runId": run_id,
                "scope": scope.to_key(),
                "toolName": tool_name,
                "taintFlags": taint_flags,
                "reason": reason,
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
    let res =
        tokio::task::spawn_blocking(move || mem.label_gate_decision(body.decision_id, &label, now))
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
        Ok(Ok(false)) => err_json(StatusCode::NOT_FOUND, "active scheduled reminder not found"),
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

#[derive(Deserialize)]
struct FactsQuery {
    scope: Option<String>,
    status: Option<String>,
    #[serde(default = "default_facts_limit")]
    limit: usize,
}

fn default_facts_limit() -> usize {
    100
}

async fn handle_facts_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<FactsQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let status = q.status.filter(|s| !s.trim().is_empty());
    let limit = q.limit.clamp(1, 200);
    let res = tokio::task::spawn_blocking(move || {
        pool.query_memory_facts(scope.as_deref(), status.as_deref(), limit)
    })
    .await;
    match res {
        Ok(Ok(facts)) => Json(serde_json::json!({ "facts": facts })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FactActionBody {
    action: String,
    #[serde(default)]
    replacement_value: Option<String>,
    #[serde(default)]
    replacement_object_entity: Option<String>,
}

async fn handle_admin_fact_action(
    State(state): State<Arc<WebAppState>>,
    Path(fact_id): Path<String>,
    Json(body): Json<FactActionBody>,
) -> Response {
    let action = match body.action.trim().to_ascii_lowercase().as_str() {
        "confirm" => crate::memory::store::FactAdminAction::Confirm,
        "pin" => crate::memory::store::FactAdminAction::Pin,
        "unpin" => crate::memory::store::FactAdminAction::Unpin,
        "revoke" => crate::memory::store::FactAdminAction::Revoke,
        "supersede" => {
            let Some(val) = body
                .replacement_value
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return err_json(
                    StatusCode::BAD_REQUEST,
                    "supersede requires non-empty `replacementValue`",
                );
            };
            let mem_chk = Arc::clone(&state.memory);
            let fid_chk = fact_id.clone();
            let existing = match tokio::task::spawn_blocking(move || {
                mem_chk.get_memory_fact(&fid_chk)
            })
            .await
            {
                Ok(Ok(row)) => row,
                Ok(Err(e)) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            };
            let Some(existing_fact) = existing else {
                return err_json(StatusCode::NOT_FOUND, "memory fact not found");
            };
            let live_persona = state
                .engine_slot
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(|e| e.persona_snapshot()))
                .unwrap_or_else(|| Arc::clone(&state.persona));
            if let Ok(scope) = crate::core::types::ActiveScope::try_from(existing_fact.scope)
                && live_persona.hits_scope_forbidden_term(val, &scope)
            {
                return err_json(
                    StatusCode::BAD_REQUEST,
                    "replacementValue violates scope forbiddenTerms policy",
                );
            }
            crate::memory::store::FactAdminAction::Supersede {
                replacement_value: val.to_string(),
                replacement_object_entity: body.replacement_object_entity,
                valid_from_ms: None,
            }
        }
        _ => {
            return err_json(
                StatusCode::BAD_REQUEST,
                "action must be confirm, pin, unpin, revoke, or supersede",
            );
        }
    };
    let mem = Arc::clone(&state.memory);
    let fid = fact_id.clone();
    let now = now_epoch_ms();
    let res =
        tokio::task::spawn_blocking(move || mem.admin_update_memory_fact(&fid, action, now)).await;
    match res {
        Ok(Ok(Some(out))) => Json(serde_json::json!({
            "ok": true,
            "factId": out.fact_id,
            "newFactId": out.new_fact_id,
            "status": out.status,
            "isPinned": out.is_pinned,
        }))
        .into_response(),
        Ok(Ok(None)) => err_json(StatusCode::NOT_FOUND, "memory fact not found"),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct TracesQuery {
    scope: Option<String>,
    #[serde(default = "default_traces_limit")]
    limit: usize,
}

fn default_traces_limit() -> usize {
    60
}

async fn handle_read_traces(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<TracesQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let limit = q.limit.clamp(1, 200);
    let res =
        tokio::task::spawn_blocking(move || pool.query_turn_traces(scope.as_deref(), limit)).await;
    match res {
        Ok(Ok(traces)) => Json(serde_json::json!({ "traces": traces })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct WebChatHistoryQuery {
    #[serde(default = "default_webchat_history_limit")]
    limit: usize,
}

fn default_webchat_history_limit() -> usize {
    80
}

async fn handle_webchat_history(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<WebChatHistoryQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let limit = q.limit.clamp(1, 200);
    let res =
        tokio::task::spawn_blocking(move || pool.query_scope_events("private/webui/owner", limit))
            .await;
    match res {
        Ok(Ok(events)) => Json(serde_json::json!({
            "scope": "private/webui/owner",
            "events": events,
        }))
        .into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_setup_status(State(state): State<Arc<WebAppState>>) -> Response {
    let has_engine = state
        .engine_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    let (live_llm, active_roles, known_profiles) = match state.role_router.as_ref() {
        Some(r) => (!r.is_empty(), r.describe_roles(), r.known_profile_ids()),
        None => (false, "direct/mock".to_string(), Vec::new()),
    };
    Json(serde_json::json!({
        "liveLlm": live_llm,
        "activeRoles": active_roles,
        "knownProfiles": known_profiles,
        "hasEngine": has_engine,
        "allowMutations": state.auth.allow_mutations,
        "webchatScope": "private/webui/owner",
        "presets": [
            { "id": "openai", "label": "OpenAI", "defaultModel": "gpt-4o-mini", "defaultBaseUrl": "https://api.openai.com/v1" },
            { "id": "anthropic", "label": "Anthropic", "defaultModel": "claude-sonnet-4-5", "defaultBaseUrl": "https://api.anthropic.com" },
            { "id": "deepseek", "label": "DeepSeek", "defaultModel": "deepseek-chat", "defaultBaseUrl": "https://api.deepseek.com/v1" },
            { "id": "openrouter", "label": "OpenRouter", "defaultModel": "openai/gpt-4o-mini", "defaultBaseUrl": "https://openrouter.ai/api/v1" },
            { "id": "gemini", "label": "Gemini (OpenAI compat)", "defaultModel": "gemini-2.5-flash", "defaultBaseUrl": "https://generativelanguage.googleapis.com/v1beta/openai" },
            { "id": "ollama", "label": "Local Ollama / vLLM", "defaultModel": "qwen2.5:7b", "defaultBaseUrl": "http://127.0.0.1:11434/v1" },
            { "id": "custom", "label": "Custom OpenAI/Anthropic Relay", "defaultModel": "", "defaultBaseUrl": "" }
        ]
    }))
    .into_response()
}

async fn handle_admin_reload(State(state): State<Arc<WebAppState>>) -> Response {
    let reloader = state
        .reloader_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(reloader) = reloader else {
        return err_json(
            StatusCode::SERVICE_UNAVAILABLE,
            "hot-reloader is not attached to this WebUI instance",
        );
    };
    let res = tokio::task::spawn_blocking(move || reloader.reload()).await;
    match res {
        Ok(Ok(summary)) => Json(serde_json::json!({
            "ok": true,
            "summary": summary,
        }))
        .into_response(),
        Ok(Err(msg)) => err_json(StatusCode::BAD_REQUEST, msg),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_admin_setup_configure(
    State(state): State<Arc<WebAppState>>,
    Json(body): Json<SingleKeySetupRequest>,
) -> Response {
    let reloader = state
        .reloader_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(reloader) = reloader else {
        return err_json(
            StatusCode::SERVICE_UNAVAILABLE,
            "hot-reloader is not attached to this WebUI instance",
        );
    };
    match reloader.configure_single_key(body) {
        Ok(result) => Json(result).into_response(),
        Err(msg) => err_json(StatusCode::BAD_REQUEST, msg),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WebChatSendBody {
    text: String,
    #[serde(default)]
    stream: bool,
}

fn extract_webchat_reply_text(outcome: &crate::cognition::TurnOutcome) -> String {
    let mut parts = Vec::new();
    if let Some(OutboundAction::Text { ref text, .. }) = outcome.outbound {
        parts.push(text.clone());
    }
    for extra in &outcome.extra_outbounds {
        if let OutboundAction::Text { ref text, .. } = *extra {
            parts.push(text.clone());
        }
    }
    parts.join("\n\n")
}

async fn handle_admin_webchat_send(
    State(state): State<Arc<WebAppState>>,
    Json(body): Json<WebChatSendBody>,
) -> Response {
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "message text cannot be empty");
    }
    if text.chars().count() > 8_000 {
        return err_json(
            StatusCode::BAD_REQUEST,
            "message text exceeds 8000 characters",
        );
    }
    let engine = state
        .engine_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(engine) = engine else {
        return err_json(
            StatusCode::SERVICE_UNAVAILABLE,
            "WebChat engine is not attached to this WebUI instance",
        );
    };

    let Ok(scope) = ActiveScope::private("webui", "owner") else {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, "invalid webchat scope");
    };
    let now = now_epoch_ms();
    let event_id = format!("webchat-{}", uuid::Uuid::new_v4());
    let frame = EventFrame {
        frame_id: format!("frame-webchat-{}", uuid::Uuid::new_v4()),
        platform: "webui".to_string(),
        scope: scope.clone(),
        channel_id: "owner".to_string(),
        started_at: now,
        closed_at: now,
        events: vec![InboundEvent {
            seq: None,
            event_id: event_id.clone(),
            platform: "webui".to_string(),
            scope,
            channel_id: "owner".to_string(),
            actor_id: "owner".to_string(),
            actor_name: "Owner".to_string(),
            trust_tier: TrustTier::Owner,
            kind: InboundEventKind::Message,
            text: Some(text),
            attachments: Vec::new(),
            mentions_bot: true,
            reply_to_event_id: None,
            reply_context: None,
            forward_context: None,
            target_event_id: None,
            media_group_id: None,
            ts: now,
        }],
    };
    let cancel = state.shutdown.child_token();

    if !body.stream {
        return match engine
            .handle_frame_dispatch(&frame, DispatchOptions::inline(None, true), cancel)
            .await
        {
            Ok(outcome) => {
                let reply = extract_webchat_reply_text(&outcome);
                Json(serde_json::json!({
                    "ok": true,
                    "scope": "private/webui/owner",
                    "eventId": event_id,
                    "gateAction": outcome.gate_action.as_str(),
                    "provider": outcome.decision_provider,
                    "reply": reply,
                    "usage": outcome.token_usage,
                }))
                .into_response()
            }
            Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }

    // Live SSE streaming path: emits real LLM token deltas via task-local `VOICE_STREAM_TX`,
    // followed by a final `done` event carrying the System-0-audited reply and token usage.
    let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
    tokio::spawn(async move {
        let (delta_tx, mut delta_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let sse_tx_deltas = sse_tx.clone();
        let forward_task = tokio::spawn(async move {
            while let Some(chunk) = delta_rx.recv().await {
                if chunk.is_empty() {
                    continue;
                }
                if chunk == crate::cognition::voice::VOICE_STREAM_RESET_SENTINEL {
                    let ev = Event::default().event("reset").data("{}");
                    if sse_tx_deltas.send(ev).is_err() {
                        break;
                    }
                    continue;
                }
                let ev = Event::default()
                    .event("delta")
                    .data(serde_json::json!({ "text": chunk }).to_string());
                if sse_tx_deltas.send(ev).is_err() {
                    break;
                }
            }
        });

        let result = crate::cognition::voice::with_voice_stream_tx(
            delta_tx,
            engine.handle_frame_dispatch(&frame, DispatchOptions::inline(None, true), cancel),
        )
        .await;
        let _ = forward_task.await;

        match result {
            Ok(outcome) => {
                let reply = extract_webchat_reply_text(&outcome);
                let done = Event::default().event("done").data(
                    serde_json::json!({
                        "ok": true,
                        "scope": "private/webui/owner",
                        "eventId": event_id,
                        "gateAction": outcome.gate_action.as_str(),
                        "provider": outcome.decision_provider,
                        "reply": reply,
                        "usage": outcome.token_usage,
                    })
                    .to_string(),
                );
                let _ = sse_tx.send(done);
            }
            Err(err) => {
                let ev = Event::default()
                    .event("error")
                    .data(serde_json::json!({ "error": err.to_string() }).to_string());
                let _ = sse_tx.send(ev);
            }
        }
    });

    let stream = futures_util::stream::unfold(sse_rx, |mut rx| async move {
        rx.recv().await.map(|ev| (Ok::<Event, Infallible>(ev), rx))
    });
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(10))
                .text("keepalive"),
        )
        .into_response()
}

// =============================================================================
// Phase 2: CaMeL Approvals, Unified Workflows & Zero-Escape Sandboxed Artifacts
// =============================================================================

const ARTIFACT_RAW_SANDBOX_CSP: &str = "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'self'";

#[derive(Deserialize)]
struct ApprovalsQuery {
    scope: Option<String>,
    status: Option<String>,
    #[serde(default = "default_approvals_limit")]
    limit: usize,
}

fn default_approvals_limit() -> usize {
    50
}

async fn handle_approvals_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<ApprovalsQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let status = q.status.filter(|s| !s.trim().is_empty());
    let limit = q.limit.clamp(1, 200);
    match tokio::task::spawn_blocking(move || {
        pool.query_pending_approvals(scope.as_deref(), status.as_deref(), limit)
    })
    .await
    {
        Ok(Ok(approvals)) => Json(serde_json::json!({ "approvals": approvals })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ResolveApprovalBody {
    approve: bool,
}

async fn handle_admin_resolve_approval(
    State(state): State<Arc<WebAppState>>,
    Path(short_id): Path<String>,
    Json(body): Json<ResolveApprovalBody>,
) -> Response {
    if !state.auth.allow_mutations {
        return err_json(
            StatusCode::FORBIDDEN,
            "WebUI is running in read-only mode (allow_mutations=false)",
        );
    }
    let mem = Arc::clone(&state.memory);
    let now = now_epoch_ms();
    match tokio::task::spawn_blocking(move || {
        crate::runtime::wakeup::claim_and_enqueue_approval_resolution(
            &mem,
            &short_id,
            "webui:owner",
            body.approve,
            now,
        )
    })
    .await
    {
        Ok(Ok(res)) if res.ok => Json(res).into_response(),
        Ok(Ok(res)) => {
            let status = match res.status.as_str() {
                "NOT_FOUND" => StatusCode::NOT_FOUND,
                "EXPIRED" | "CANCELLED" => StatusCode::GONE,
                _ => StatusCode::CONFLICT,
            };
            (status, Json(res)).into_response()
        }
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct WorkflowsQuery {
    scope: Option<String>,
    #[serde(default = "default_approvals_limit")]
    limit: usize,
}

async fn handle_workflows_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<WorkflowsQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let limit = q.limit.clamp(1, 200);
    match tokio::task::spawn_blocking(move || {
        pool.query_wakeup_jobs(
            scope.as_deref(),
            Some(crate::memory::store::WakeupJobKind::AgentWorkflow),
            None,
            limit,
        )
    })
    .await
    {
        Ok(Ok(workflows)) => Json(serde_json::json!({ "workflows": workflows })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_artifacts_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<WorkflowsQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let limit = q.limit.clamp(1, 200);
    match tokio::task::spawn_blocking(move || pool.query_artifacts(scope.as_deref(), limit)).await {
        Ok(Ok(artifacts)) => Json(serde_json::json!({ "artifacts": artifacts })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_artifact_get(
    State(state): State<Arc<WebAppState>>,
    Path(slug): Path<String>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let artifacts_root = state.memory.artifacts_root();
    let tts_root = state.memory.tts_cache_root();
    let slug_c = slug.clone();
    let res = tokio::task::spawn_blocking(
        move || -> Result<Option<(crate::memory::store::ArtifactRow, Option<String>)>, String> {
            let row = pool
                .query_artifact_by_slug(&slug_c)
                .map_err(|e| e.to_string())?;
            let Some(art) = row else {
                return Ok(None);
            };
            let html_content = if art.kind == crate::memory::store::ArtifactKind::HtmlSandbox {
                let (bytes, _) = crate::memory::store::read_confined_outbound_bytes(
                    std::path::Path::new(&art.file_path),
                    &[artifacts_root, tts_root],
                    &art.scope,
                    crate::memory::store::ArtifactKind::HtmlSandbox,
                    crate::memory::store::MAX_HTML_ARTIFACT_BYTES,
                )?;
                Some(String::from_utf8_lossy(&bytes).into_owned())
            } else {
                None
            };
            Ok(Some((art, html_content)))
        },
    )
    .await;

    match res {
        Ok(Ok(Some((art, html_content)))) => Json(serde_json::json!({
            "slug": art.slug,
            "scope": art.scope,
            "kind": art.kind,
            "title": art.title,
            "mimeType": art.mime_type,
            "sizeBytes": art.size_bytes,
            "sha256": art.sha256,
            "createdAt": art.created_at,
            "htmlContent": html_content,
        }))
        .into_response(),
        Ok(Ok(None)) => err_json(StatusCode::NOT_FOUND, "artifact not found"),
        Ok(Err(e)) => err_json(StatusCode::FORBIDDEN, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Defense-in-depth raw artifact endpoint:
/// 1. Rejects any direct top-level navigation (`Sec-Fetch-Dest != "iframe"` -> `403 Forbidden`).
/// 2. Mandates `Content-Security-Policy: sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:`
///    so even if navigated directly, the browser forces an opaque `null` origin with zero cookie/API access.
async fn handle_artifact_raw_iframe(
    State(state): State<Arc<WebAppState>>,
    Path(slug): Path<String>,
    headers: axum::http::HeaderMap,
) -> Response {
    let fetch_dest = headers
        .get("sec-fetch-dest")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase());
    if fetch_dest.as_deref() != Some("iframe") {
        return err_json(
            StatusCode::FORBIDDEN,
            "raw artifact endpoint requires Sec-Fetch-Dest: iframe; open /a/{slug} instead",
        );
    }

    let pool = Arc::clone(&state.read_pool);
    let artifacts_root = state.memory.artifacts_root();
    let res = tokio::task::spawn_blocking(move || -> Result<Option<Vec<u8>>, String> {
        let Some(art) = pool
            .query_artifact_by_slug(&slug)
            .map_err(|e| e.to_string())?
        else {
            return Ok(None);
        };
        if art.kind != crate::memory::store::ArtifactKind::HtmlSandbox {
            return Err("raw iframe endpoint serves html_sandbox artifacts only".to_string());
        }
        let (bytes, _) = crate::memory::store::read_confined_outbound_bytes(
            std::path::Path::new(&art.file_path),
            &[artifacts_root],
            &art.scope,
            crate::memory::store::ArtifactKind::HtmlSandbox,
            crate::memory::store::MAX_HTML_ARTIFACT_BYTES,
        )?;
        Ok(Some(bytes))
    })
    .await;

    match res {
        Ok(Ok(Some(bytes))) => {
            let mut resp = (
                StatusCode::OK,
                [
                    (
                        CONTENT_TYPE,
                        HeaderValue::from_static("text/html; charset=utf-8"),
                    ),
                    (
                        axum::http::HeaderName::from_static("content-security-policy"),
                        HeaderValue::from_static(ARTIFACT_RAW_SANDBOX_CSP),
                    ),
                    (
                        axum::http::HeaderName::from_static("x-frame-options"),
                        HeaderValue::from_static("SAMEORIGIN"),
                    ),
                ],
                bytes,
            )
                .into_response();
            resp.headers_mut().insert(
                axum::http::HeaderName::from_static("referrer-policy"),
                HeaderValue::from_static("no-referrer"),
            );
            resp
        }
        Ok(Ok(None)) => err_json(StatusCode::NOT_FOUND, "artifact not found"),
        Ok(Err(e)) => err_json(StatusCode::FORBIDDEN, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

// =============================================================================
// Phase 3: Declarative SKILL.md Registry & Mem^p Promotion Endpoints
// =============================================================================

#[derive(Deserialize)]
struct SkillsQuery {
    scope: Option<String>,
    status: Option<String>,
    #[serde(default = "default_approvals_limit")]
    limit: usize,
}

async fn handle_skills_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<SkillsQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let registry = state
        .engine_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|e| e.skill_registry())
        .unwrap_or_default();
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let status = q
        .status
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    let limit = q.limit.clamp(1, 200);
    let mem = Arc::clone(&state.memory);
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let metrics = pool
            .query_skill_metrics(scope.as_deref(), status.as_deref(), limit)
            .map_err(|e| e.to_string())?;
        let docs = registry.load_all(None);
        let doc_map: std::collections::HashMap<String, crate::skills::registry::SkillDocument> =
            docs.into_iter().map(|d| (d.slug.clone(), d)).collect();
        let mut items = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for m in metrics {
            seen.insert(m.slug.clone());
            let doc = doc_map.get(&m.slug);
            items.push(serde_json::json!({
                "slug": m.slug,
                "name": doc.map(|d| d.name.as_str()).unwrap_or(&m.slug),
                "description": doc.map(|d| d.description.as_str()).unwrap_or(""),
                "triggers": doc.map(|d| d.triggers.clone()).unwrap_or_default(),
                "body": doc.map(|d| d.body.as_str()).unwrap_or(""),
                "status": m.status.as_db_str(),
                "origin": m.origin.as_str(),
                "scopeKey": m.scope_key,
                "sourceTaintFlags": m.source_taint_flags,
                "cleanValidations": m.clean_validations,
                "uses": m.uses,
                "successes": m.successes,
                "failures": m.failures,
                "updatedAt": m.updated_at,
            }));
        }
        // Also surface read-only `manual/` skills that have no DB metric row yet (filtered by `?scope=`).
        let parsed_scope = scope
            .as_deref()
            .and_then(|s| crate::core::types::ActiveScope::try_from(s.to_string()).ok());
        if status.is_none() || status.as_deref() == Some("ACTIVE") {
            for (slug, doc) in doc_map {
                if doc.origin == crate::memory::store::SkillOrigin::Manual && !seen.contains(&slug)
                {
                    if let Some(ref sc) = parsed_scope
                        && !doc.allows_in_scope(
                            sc,
                            crate::core::types::TrustTier::Owner,
                            mem.is_verified_owner_private_scope(sc),
                        )
                    {
                        continue;
                    }
                    items.push(serde_json::json!({
                        "slug": doc.slug,
                        "name": doc.name,
                        "description": doc.description,
                        "triggers": doc.triggers,
                        "body": doc.body,
                        "status": doc.status.as_db_str(),
                        "origin": "manual",
                        "scopeKey": "manual",
                        "sourceTaintFlags": 0,
                        "cleanValidations": 0,
                        "uses": 0,
                        "successes": 0,
                        "failures": 0,
                        "updatedAt": 0,
                    }));
                }
            }
        }
        Ok(serde_json::json!({ "skills": items }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn handle_skill_get(
    State(state): State<Arc<WebAppState>>,
    Path(slug): Path<String>,
) -> Response {
    let clean_slug = match crate::skills::registry::sanitize_skill_slug(&slug) {
        Ok(s) => s,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let mem = Arc::clone(&state.memory);
    let registry = state
        .engine_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|e| e.skill_registry())
        .unwrap_or_default();
    let res = tokio::task::spawn_blocking(move || -> Result<Option<serde_json::Value>, String> {
        let metric = mem
            .get_skill_metric(&clean_slug)
            .map_err(|e| e.to_string())?;
        let doc = registry
            .load_all(Some(&mem))
            .into_iter()
            .find(|d| d.slug == clean_slug);
        match (doc, metric) {
            (Some(d), m_opt) => Ok(Some(serde_json::json!({
                "slug": d.slug,
                "name": d.name,
                "description": d.description,
                "triggers": d.triggers,
                "allowedScopes": d.allowed_scopes,
                "minTier": d.min_tier.as_str(),
                "body": d.body,
                "status": m_opt.as_ref().map(|m| m.status.as_db_str()).unwrap_or_else(|| d.status.as_db_str()),
                "origin": d.origin.as_str(),
                "scopeKey": m_opt.as_ref().map(|m| m.scope_key.as_str()).unwrap_or("manual"),
                "sourceTaintFlags": m_opt.as_ref().map(|m| m.source_taint_flags).unwrap_or(0),
                "cleanValidations": m_opt.as_ref().map(|m| m.clean_validations).unwrap_or(0),
                "uses": m_opt.as_ref().map(|m| m.uses).unwrap_or(0),
                "successes": m_opt.as_ref().map(|m| m.successes).unwrap_or(0),
                "failures": m_opt.as_ref().map(|m| m.failures).unwrap_or(0),
                "updatedAt": m_opt.as_ref().map(|m| m.updated_at).unwrap_or(0),
            }))),
            (None, Some(m)) => Ok(Some(serde_json::json!({
                "slug": m.slug,
                "name": m.slug,
                "description": "",
                "triggers": [],
                "allowedScopes": [m.scope_key],
                "minTier": "MEMBER",
                "body": "",
                "status": m.status.as_db_str(),
                "origin": m.origin.as_str(),
                "scopeKey": m.scope_key,
                "sourceTaintFlags": m.source_taint_flags,
                "cleanValidations": m.clean_validations,
                "uses": m.uses,
                "successes": m.successes,
                "failures": m.failures,
                "updatedAt": m.updated_at,
            }))),
            (None, None) => Ok(None),
        }
    })
    .await;

    match res {
        Ok(Ok(Some(val))) => Json(val).into_response(),
        Ok(Ok(None)) => err_json(StatusCode::NOT_FOUND, "skill not found"),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SkillAdminActionBody {
    action: String,
}

async fn handle_admin_skill_action(
    State(state): State<Arc<WebAppState>>,
    Path(slug): Path<String>,
    Json(body): Json<SkillAdminActionBody>,
) -> Response {
    if !state.auth.allow_mutations {
        return err_json(StatusCode::FORBIDDEN, "admin mutations are disabled");
    }
    let clean_slug = match crate::skills::registry::sanitize_skill_slug(&slug) {
        Ok(s) => s,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let registry = state
        .engine_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|e| e.skill_registry())
        .unwrap_or_default();
    let mem = Arc::clone(&state.memory);
    let action = body.action.clone();
    let now = now_epoch_ms();
    let res = tokio::task::spawn_blocking(
        move || -> Result<crate::memory::store::SkillMetricRow, String> {
            let updated = mem
                .apply_skill_admin_action(&clean_slug, &action, now)
                .map_err(|e| e.to_string())?;
            let _ = registry.sync_distilled_status_on_disk(&updated.slug, updated.status);
            Ok(updated)
        },
    )
    .await;

    match res {
        Ok(Ok(row)) => Json(serde_json::json!({
            "ok": true,
            "skill": row,
        }))
        .into_response(),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

// =============================================================================
// Phase 4: Quorum-Guarded Group Expression Cues Read & Curation Endpoints
// =============================================================================

#[derive(Deserialize)]
struct ExpressionsQuery {
    scope: Option<String>,
    status: Option<String>,
    #[serde(default = "default_approvals_limit")]
    limit: usize,
}

async fn handle_expressions_list(
    State(state): State<Arc<WebAppState>>,
    Query(q): Query<ExpressionsQuery>,
) -> Response {
    let pool = Arc::clone(&state.read_pool);
    let scope = q.scope.filter(|s| !s.trim().is_empty());
    let status = q
        .status
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    let limit = q.limit.clamp(1, 200);
    let res = tokio::task::spawn_blocking(move || {
        pool.query_scope_expressions(scope.as_deref(), status.as_deref(), limit)
            .map_err(|e| e.to_string())
    })
    .await;
    match res {
        Ok(Ok(rows)) => Json(serde_json::json!({ "expressions": rows })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExpressionAdminActionBody {
    action: String,
    situation: Option<String>,
    style_cue: Option<String>,
}

async fn handle_admin_expression_action(
    State(state): State<Arc<WebAppState>>,
    Path(expr_id): Path<i64>,
    Json(body): Json<ExpressionAdminActionBody>,
) -> Response {
    if !state.auth.allow_mutations {
        return err_json(StatusCode::FORBIDDEN, "admin mutations are disabled");
    }
    let mem = Arc::clone(&state.memory);
    let (persona_opt, canaries) = state
        .engine_slot
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|e| (Some(e.persona_snapshot()), e.forbidden_canaries.clone()))
        .unwrap_or((None, Vec::new()));
    let now = now_epoch_ms();
    let res = tokio::task::spawn_blocking(
        move || -> Result<Option<crate::memory::expressions::ScopeExpressionRow>, String> {
            let Some(existing) = mem
                .get_scope_expression(expr_id)
                .map_err(|e| e.to_string())?
            else {
                return Ok(None);
            };
            let mut forbidden = crate::core::types::ActiveScope::try_from(existing.scope)
                .ok()
                .and_then(|sc| {
                    persona_opt
                        .as_ref()
                        .map(|p| p.load_scope_config(&sc).forbidden_terms)
                })
                .unwrap_or_default();
            forbidden.extend(canaries);
            mem.update_scope_expression_admin(
                expr_id,
                &body.action,
                body.situation.as_deref(),
                body.style_cue.as_deref(),
                &forbidden,
                now,
            )
            .map_err(|e| e.to_string())
        },
    )
    .await;
    match res {
        Ok(Ok(Some(row))) => {
            Json(serde_json::json!({ "ok": true, "expression": row })).into_response()
        }
        Ok(Ok(None)) => err_json(StatusCode::NOT_FOUND, "expression cue not found"),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}
