//! Unified Durable `WakeupBus` Driver (`wakeup_jobs`, RFC-0005 §4.3).
//!
//! Single SQLite-backed scheduler coordinating:
//! - `ApprovalResume` (Owner-approved/rejected CaMeL checkpoints with slow-slot re-acquisition,
//!   `ActiveSlowMap` registration, TOCTOU binding/MCP pin check, and recall verification);
//! - `AgentWorkflow` (recurring autonomous workflows bounded to `<= 6` steps, `TelemetryBudget`
//!   shedding, `workflowDailyRunsCap = 24`, and `deliver_if_changed` normalized hash dedup);
//! - `InboundWebhook` (HMAC-verified webhook payloads strictly entering as `TaintFlags::UNTRUSTED_WEBHOOK`
//!   inside `<untrusted_webhook>`);
//! - `ReminderText`, `ProactiveCheckin`, `ProactiveFollowup` (see `followup`), and
//!   `OfflineMaintenance`.

use crate::adapters::AdapterRegistry;
use crate::cognition::SocialEngine;
use crate::core::types::{ActiveScope, OutboundAction, TrustTier};
use crate::harness::firewall::escape_xml_text;
use crate::memory::dreaming::DreamingRunner;
use crate::memory::store::{
    ApprovalClaimOutcome, NewWakeupJob, ScopedMemoryStore, WakeupJobKind, WakeupJobRow,
    normalized_output_sha256,
};
use crate::runtime::{
    ActiveSlowMap, ProactiveConfig, deliver_outbound, dispatch_proactive_checkins,
    register_active_slow_run,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

/// How long a voiced workflow waits before looking again whether the room is still somber.
const SOMBER_RETRY_MS: i64 = 30 * 60_000;

/// Result of an atomic approval resolution (`/approve` / `/reject` in Owner DM or WebUI admin).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApprovalResolutionResult {
    pub ok: bool,
    pub status: String,
    pub approval_id: Option<String>,
    pub short_id: String,
    pub tool_name: Option<String>,
    pub wakeup_job_id: Option<String>,
    pub message: String,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Shared atomic CAS approval resolver called by BOTH Owner private DM `/approve` / `/reject`
/// AND authenticated WebUI `POST /api/v1/admin/approvals/{short_id}/resolve`.
///
/// Atomically claims `PENDING -> RESUMING` (or `REJECTED`) via SQLite CAS and immediately enqueues
/// a `WakeupJobKind::ApprovalResume` job into `wakeup_jobs`.
pub fn claim_and_enqueue_approval_resolution(
    memory: &ScopedMemoryStore,
    short_id: &str,
    resolver_id: &str,
    approve: bool,
    now_ts: i64,
) -> Result<ApprovalResolutionResult, String> {
    let clean_short = short_id.trim().to_ascii_lowercase();
    let outcome = memory
        .claim_pending_approval_cas(&clean_short, resolver_id, approve, now_ts)
        .map_err(|e| e.to_string())?;

    match outcome {
        ApprovalClaimOutcome::ClaimedForApprove(row) => {
            let payload = serde_json::json!({
                "approval_id": row.approval_id,
                "approved": true,
                "resolver_id": resolver_id,
            })
            .to_string();
            let job = memory
                .insert_wakeup_job(
                    &NewWakeupJob {
                        kind: WakeupJobKind::ApprovalResume,
                        scope: row.scope.clone(),
                        channel_id: row.channel_id.clone(),
                        requester_id: row.requester_id.clone(),
                        effective_tier: if row.scope.starts_with("private/") {
                            TrustTier::Owner
                        } else {
                            TrustTier::Trusted
                        },
                        schedule_kind: "once".to_string(),
                        cron_expr: None,
                        tz_spec: "UTC+00:00".to_string(),
                        run_at: now_ts,
                        payload_json: payload,
                        source_event_ids: row.source_event_ids.clone(),
                        deliver_if_changed: false,
                        max_fires: 1,
                    },
                    now_ts,
                )
                .map_err(|e| e.to_string())?;
            Ok(ApprovalResolutionResult {
                ok: true,
                status: "RESUMING".to_string(),
                approval_id: Some(row.approval_id),
                short_id: row.short_id.clone(),
                tool_name: Some(row.tool_name.clone()),
                wakeup_job_id: Some(job.job_id),
                message: format!(
                    "Approved `{}` (`{}`). Resuming execution via WakeupBus.",
                    row.short_id, row.tool_name
                ),
            })
        }
        ApprovalClaimOutcome::ClaimedForReject(row) => {
            let payload = serde_json::json!({
                "approval_id": row.approval_id,
                "approved": false,
                "resolver_id": resolver_id,
            })
            .to_string();
            let job = memory
                .insert_wakeup_job(
                    &NewWakeupJob {
                        kind: WakeupJobKind::ApprovalResume,
                        scope: row.scope.clone(),
                        channel_id: row.channel_id.clone(),
                        requester_id: row.requester_id.clone(),
                        effective_tier: if row.scope.starts_with("private/") {
                            TrustTier::Owner
                        } else {
                            TrustTier::Trusted
                        },
                        schedule_kind: "once".to_string(),
                        cron_expr: None,
                        tz_spec: "UTC+00:00".to_string(),
                        run_at: now_ts,
                        payload_json: payload,
                        source_event_ids: row.source_event_ids.clone(),
                        deliver_if_changed: false,
                        max_fires: 1,
                    },
                    now_ts,
                )
                .map_err(|e| e.to_string())?;
            Ok(ApprovalResolutionResult {
                ok: true,
                status: "REJECTED".to_string(),
                approval_id: Some(row.approval_id),
                short_id: row.short_id.clone(),
                tool_name: Some(row.tool_name.clone()),
                wakeup_job_id: Some(job.job_id),
                message: format!(
                    "Rejected `{}` (`{}`). Synthesizing paired tool cancellation.",
                    row.short_id, row.tool_name
                ),
            })
        }
        ApprovalClaimOutcome::CancelledByRecall => Ok(ApprovalResolutionResult {
            ok: false,
            status: "CANCELLED".to_string(),
            approval_id: None,
            short_id: clean_short.clone(),
            tool_name: None,
            wakeup_job_id: None,
            message: format!(
                "Approval `{clean_short}` was cancelled because a source message was recalled."
            ),
        }),
        ApprovalClaimOutcome::Expired => Ok(ApprovalResolutionResult {
            ok: false,
            status: "EXPIRED".to_string(),
            approval_id: None,
            short_id: clean_short.clone(),
            tool_name: None,
            wakeup_job_id: None,
            message: format!("Approval `{clean_short}` has expired."),
        }),
        ApprovalClaimOutcome::AlreadyResolved { status } => Ok(ApprovalResolutionResult {
            ok: false,
            status: status.clone(),
            approval_id: None,
            short_id: clean_short.clone(),
            tool_name: None,
            wakeup_job_id: None,
            message: format!("Approval `{clean_short}` is already `{status}`."),
        }),
        ApprovalClaimOutcome::NotFound => Ok(ApprovalResolutionResult {
            ok: false,
            status: "NOT_FOUND".to_string(),
            approval_id: None,
            short_id: clean_short.clone(),
            tool_name: None,
            wakeup_job_id: None,
            message: format!("No pending approval found for `{clean_short}`."),
        }),
    }
}

/// Runtime context passed into the unified `WakeupBus` tick driver.
pub(crate) struct WakeupDispatchCtx<'a> {
    pub adapters: &'a AdapterRegistry,
    pub active_slow: &'a ActiveSlowMap,
    pub max_retries: usize,
    pub live_allow_scopes: Option<&'a HashSet<String>>,
    pub proactive: &'a ProactiveConfig,
    pub in_flight_scopes: &'a Arc<Mutex<HashMap<String, usize>>>,
}

/// Runs a standalone background `WakeupBus` polling loop for `just-martin dashboard` (where no
/// full chat `AgentRuntime` is spawned), ensuring WebChat approvals, workflows, and webhooks run.
pub async fn run_standalone_wakeup_loop(
    engine: Arc<SocialEngine>,
    live_allow_scopes: Option<HashSet<String>>,
    poll_interval: std::time::Duration,
    cancel: CancellationToken,
) {
    let active_slow: ActiveSlowMap = Arc::new(Mutex::new(HashMap::new()));
    let mut ticker = tokio::time::interval(poll_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            _ = ticker.tick() => {
                if let Err(e) = process_due_wakeup_jobs_once(
                    &engine,
                    engine.adapter_registry(),
                    &active_slow,
                    1,
                    live_allow_scopes.as_ref(),
                    &cancel,
                )
                .await
                {
                    tracing::warn!(error = %e, "standalone dashboard wakeup_bus tick failed");
                }
                if let Err(e) = crate::runtime::dispatch_due_webui_reminders(
                    &engine,
                    live_allow_scopes.as_ref(),
                )
                .await
                {
                    tracing::warn!(error = %e, "standalone dashboard webui reminder tick failed");
                }
            }
        }
    }
}

/// Processes one batch of due `wakeup_jobs` through the unified `WakeupBus`.
///
/// Designed to be called directly in deterministic offline evals and standalone WebUI dashboard mode.
pub(crate) async fn process_due_wakeup_jobs_once(
    engine: &Arc<SocialEngine>,
    adapters: &AdapterRegistry,
    active_slow: &ActiveSlowMap,
    max_retries: usize,
    live_allow_scopes: Option<&HashSet<String>>,
    cancel: &CancellationToken,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let default_proactive = ProactiveConfig::default();
    let empty_in_flight: Arc<Mutex<HashMap<String, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let ctx = WakeupDispatchCtx {
        adapters,
        active_slow,
        max_retries,
        live_allow_scopes,
        proactive: &default_proactive,
        in_flight_scopes: &empty_in_flight,
    };
    process_due_wakeup_jobs_with_ctx(engine, &ctx, cancel).await
}

/// Full runtime entry point driving all `WakeupJobKind` variants including `ProactiveCheckin`
/// and `OfflineMaintenance`.
pub(crate) async fn process_due_wakeup_jobs_with_ctx(
    engine: &Arc<SocialEngine>,
    ctx: &WakeupDispatchCtx<'_>,
    cancel: &CancellationToken,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let now = now_ms();
    let mem = Arc::clone(&engine.memory);
    let due = tokio::task::spawn_blocking(move || mem.claim_due_wakeup_jobs(now, 8)).await??;
    let count = due.len();
    for job in due {
        if cancel.is_cancelled() {
            break;
        }
        if let Err(err) = dispatch_single_wakeup_job(engine, ctx, job, cancel).await {
            tracing::warn!(error = %err, "wakeup_bus job execution failed");
        }
    }
    Ok(count)
}

/// Audits outbound text through System 0 persona + plugin auditors, delivers over the matching
/// platform adapter (or directly into SQLite `events` for `webui` without falling back to any
/// external chat adapter), and persists the delivered reply into `events` with tier capped at
/// `<= TRUSTED` so next-turn Zone 3 context and `is_reply_to_bot` stay accurate.
#[allow(clippy::too_many_arguments)]
async fn audit_deliver_and_persist_wakeup(
    engine: &Arc<SocialEngine>,
    adapters: &AdapterRegistry,
    run_id: &str,
    scope: &ActiveScope,
    channel_id: &str,
    requester_id: &str,
    tier: TrustTier,
    raw_text: &str,
    preserve_markdown: bool,
    max_retries: usize,
    live_allow_scopes: Option<&HashSet<String>>,
    cancel: &CancellationToken,
) -> bool {
    if raw_text.trim().is_empty() {
        return false;
    }
    let scope_key = scope.to_key();
    if !live_allow_scopes.is_none_or(|allow| allow.contains(&scope_key)) {
        return false;
    }
    let Some(safe_text) = engine
        .audit_autonomous_outbound(
            run_id,
            scope,
            requester_id,
            tier,
            raw_text,
            preserve_markdown,
        )
        .await
    else {
        return false;
    };

    let mut sent_event_id: Option<String> = None;
    let delivered = if scope.platform() == "webui" {
        // Embedded WebChat (`private/webui/*`) reads directly from SQLite `events`; never route
        // through a Telegram/Discord/QQ adapter even when one is registered in the same process.
        true
    } else if let Some(adapter) = adapters.get_or_default(scope.platform()) {
        match deliver_outbound(
            &adapter,
            OutboundAction::Text {
                scope: scope.clone(),
                channel_id: channel_id.to_string(),
                text: safe_text.clone(),
                reply_to_event_id: None,
                typing_delay_ms: None,
                mentions: Vec::new(),
            },
            max_retries,
            cancel,
        )
        .await
        {
            Some(receipt) => {
                sent_event_id = receipt.message_id;
                true
            }
            None => false,
        }
    } else {
        false
    };

    if delivered {
        let mem = Arc::clone(&engine.memory);
        let sc = scope.clone();
        let ch = channel_id.to_string();
        let capped_tier = tier.min(TrustTier::Trusted);
        let txt = safe_text;
        let ts = now_ms();
        let _ = tokio::task::spawn_blocking(move || {
            mem.append_reminder_reply(&sc, &ch, capped_tier, sent_event_id.as_deref(), &txt, ts)
        })
        .await;
    }
    delivered
}

async fn dispatch_single_wakeup_job(
    engine: &Arc<SocialEngine>,
    ctx: &WakeupDispatchCtx<'_>,
    job: WakeupJobRow,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let adapters = ctx.adapters;
    let active_slow = ctx.active_slow;
    let max_retries = ctx.max_retries;
    let live_allow_scopes = ctx.live_allow_scopes;
    let now = now_ms();
    let next_cron = job
        .cron_expr
        .as_deref()
        .and_then(|expr| crate::skills::cron::next_cron_after(expr, &job.tz_spec, now).ok());

    match job.kind {
        WakeupJobKind::ApprovalResume => {
            let payload: serde_json::Value =
                serde_json::from_str(&job.payload_json).unwrap_or_default();
            let Some(approval_id) = payload["approval_id"].as_str() else {
                let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                return Ok(());
            };
            let approved = payload["approved"].as_bool().unwrap_or(false);
            let Ok(scope) = ActiveScope::try_from(job.scope.clone()) else {
                let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                return Ok(());
            };

            // Re-acquire slow slot + re-register `ActiveSlowMap` via RAII guard so recalling a
            // source event mid-resume cancels execution immediately (RFC-0005 §4.2)!
            let limits = engine.effective_content_limits(&scope);
            let tier = if scope.is_private() {
                TrustTier::Owner
            } else {
                TrustTier::Trusted
            };
            let (acquired, _slot_guard, deny_reason) =
                engine.reserve_slow_slot(&scope, &job.requester_id, tier, now, &limits, true);
            if !acquired {
                tracing::warn!(
                    job_id = %job.job_id,
                    reason = deny_reason.unwrap_or("slow slot saturated"),
                    "ApprovalResume could not re-acquire slow slot; retrying next tick"
                );
                // Re-queue cleanly as SCHEDULED with 2s backoff instead of failing the approval!
                let mem_rq = Arc::clone(&engine.memory);
                let jid_rq = job.job_id.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    mem_rq.requeue_wakeup_job(&jid_rq, now + 2_000, now)
                })
                .await;
                return Ok(());
            }
            let run_cancel = cancel.child_token();
            let controller = martin_agent::RunController::new(run_cancel.clone());
            let _cancel_guard = register_active_slow_run(
                active_slow,
                job.job_id.clone(),
                scope.to_key(),
                job.requester_id.clone(),
                tier,
                job.source_event_ids.clone(),
                controller.handle(),
                run_cancel.clone(),
            );

            let res = engine
                .slow_worker()
                .resume_pending_approval(approval_id, approved, run_cancel)
                .await;
            drop(_cancel_guard);
            drop(_slot_guard);

            match res {
                Ok(out) => {
                    let _ = audit_deliver_and_persist_wakeup(
                        engine,
                        adapters,
                        &job.job_id,
                        &out.scope,
                        &out.channel_id,
                        &job.requester_id,
                        tier,
                        &out.reply_text,
                        true,
                        max_retries,
                        live_allow_scopes,
                        cancel,
                    )
                    .await;
                    let _ = complete_job_async(&engine.memory, &job.job_id, None, None, now).await;
                }
                Err(err) => {
                    let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                    return Err(err);
                }
            }
        }
        WakeupJobKind::AgentWorkflow => {
            let Ok(scope) = ActiveScope::try_from(job.scope.clone()) else {
                let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                return Ok(());
            };
            // TelemetryBudget shedding & global rolling 24h `workflowDailyRunsCap` enforcement!
            // Requeue cleanly without incrementing `fire_count` or inserting into `wakeup_job_runs`.
            if engine
                .telemetry()
                .as_ref()
                .is_some_and(|t| t.should_shed_purpose(&job.scope, "agent_workflow"))
            {
                tracing::info!(
                    job_id = %job.job_id,
                    scope = %job.scope,
                    "shedding AgentWorkflow execution under TelemetryBudget guardrail"
                );
                let defer_to = next_cron.unwrap_or(now + 1_800_000);
                let _ = requeue_job_async(&engine.memory, &job.job_id, defer_to, now).await;
                return Ok(());
            }
            let limits = engine.effective_content_limits(&scope);
            let mem_cap = Arc::clone(&engine.memory);
            let daily_runs =
                tokio::task::spawn_blocking(move || mem_cap.count_daily_workflow_runs(now))
                    .await??;
            if daily_runs >= limits.workflow_daily_runs_cap {
                tracing::warn!(
                    job_id = %job.job_id,
                    daily_runs,
                    cap = limits.workflow_daily_runs_cap,
                    "skipping AgentWorkflow tick: workflowDailyRunsCap reached"
                );
                let defer_to = next_cron.unwrap_or(now + 1_800_000);
                let _ = requeue_job_async(&engine.memory, &job.job_id, defer_to, now).await;
                return Ok(());
            }

            // A persona that tells results in its own voice waits out a sad moment. Checked before the
            // run, so the result is fresh when it does go out.
            let voiced = engine
                .persona_snapshot()
                .effective_initiative_policy(&scope)
                .voice_workflows;
            if voiced && scope.is_group() && engine.is_room_somber(&scope, now).await {
                let retry = now + SOMBER_RETRY_MS;
                let defer_to = next_cron.map_or(retry, |cron| cron.min(retry));
                let _ = requeue_job_async(&engine.memory, &job.job_id, defer_to, now).await;
                return Ok(());
            }

            let payload: serde_json::Value =
                serde_json::from_str(&job.payload_json).unwrap_or_default();
            let goal = payload["goal"].as_str().unwrap_or("").trim().to_string();
            let tier = TrustTier::from_db_str(&job.effective_tier);
            let read_only = payload["read_only"]
                .as_bool()
                .unwrap_or(!(scope.is_private() && tier == TrustTier::Owner))
                || !(scope.is_private() && tier == TrustTier::Owner);
            let max_steps = payload["max_steps"].as_u64().unwrap_or(4).clamp(1, 6) as usize;
            let allowed_sinks: Vec<String> = payload["allowed_sinks"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let initial_taint = if scope.is_group() || tier != TrustTier::Owner {
                martin_kernel::TaintFlags::UNTRUSTED_GROUP_MSG
            } else {
                martin_kernel::TaintFlags::CLEAN
            };
            let sink_envelope = if !read_only && scope.is_private() && tier == TrustTier::Owner {
                martin_kernel::SinkEnvelope::for_owner_workflow(&scope, tier, &allowed_sinks, &[])
            } else {
                martin_kernel::SinkEnvelope::empty()
            };

            let run_cancel = cancel.child_token();
            let controller = martin_agent::RunController::new(run_cancel.clone());
            let _cancel_guard = register_active_slow_run(
                active_slow,
                job.job_id.clone(),
                scope.to_key(),
                job.requester_id.clone(),
                tier,
                job.source_event_ids.clone(),
                controller.handle(),
                run_cancel.clone(),
            );

            match engine
                .slow_worker()
                .execute_autonomous_wakeup(
                    &job.job_id,
                    &scope,
                    &job.channel_id,
                    &job.requester_id,
                    tier,
                    &goal,
                    read_only,
                    initial_taint,
                    sink_envelope,
                    &job.source_event_ids,
                    max_steps,
                    "agent_workflow",
                    run_cancel.clone(),
                )
                .await
            {
                Ok(out) => {
                    drop(_cancel_guard);
                    // Suppress delivery if any source event was recalled while the workflow ran!
                    let recalled =
                        any_source_event_recalled(&engine.memory, &scope, &job.source_event_ids)
                            .await
                            .unwrap_or(false);
                    if recalled || run_cancel.is_cancelled() {
                        let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                        return Ok(());
                    }
                    let trimmed = out.text.trim();
                    let new_sha = if trimmed.is_empty() {
                        None
                    } else {
                        Some(normalized_output_sha256(trimmed))
                    };
                    let unchanged = job.deliver_if_changed
                        && out.paused_approval_short_id.is_none()
                        && new_sha.is_some()
                        && job.last_output_sha256.as_deref() == new_sha.as_deref();
                    let mut delivered = false;
                    if !unchanged && !trimmed.is_empty() {
                        let live = live_allow_scopes.is_none_or(|allow| allow.contains(&job.scope));
                        let in_character =
                            if voiced && live && out.paused_approval_short_id.is_none() {
                                engine
                                    .voice_workflow_delivery(
                                        &scope,
                                        &job.channel_id,
                                        &goal,
                                        trimmed,
                                        now_ms(),
                                        cancel,
                                    )
                                    .await
                            } else {
                                None
                            };
                        // Voicing takes a few seconds, enough for someone to recall the request.
                        if in_character.is_some()
                            && any_source_event_recalled(
                                &engine.memory,
                                &scope,
                                &job.source_event_ids,
                            )
                            .await
                            .unwrap_or(false)
                        {
                            let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                            return Ok(());
                        }
                        delivered = audit_deliver_and_persist_wakeup(
                            engine,
                            adapters,
                            &job.job_id,
                            &scope,
                            &job.channel_id,
                            &job.requester_id,
                            tier,
                            in_character.as_deref().unwrap_or(trimmed),
                            in_character.is_none(),
                            max_retries,
                            live_allow_scopes,
                            cancel,
                        )
                        .await;
                    }
                    // Remember a result only once people have seen it; otherwise `deliver_if_changed`
                    // would skip it forever after one failed send.
                    let _ = complete_job_async(
                        &engine.memory,
                        &job.job_id,
                        new_sha.as_deref().filter(|_| delivered),
                        next_cron,
                        now,
                    )
                    .await;
                }
                Err(err) => {
                    drop(_cancel_guard);
                    let _ = fail_job_async(&engine.memory, &job.job_id, next_cron, now).await;
                    return Err(err);
                }
            }
        }
        WakeupJobKind::InboundWebhook => {
            let Ok(scope) = ActiveScope::try_from(job.scope.clone()) else {
                let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                return Ok(());
            };
            let payload: serde_json::Value =
                serde_json::from_str(&job.payload_json).unwrap_or_default();
            let hook_id = payload["hook_id"].as_str().unwrap_or("webhook");
            let body = payload["body"].as_str().unwrap_or("");
            let prefix = payload["prompt_prefix"]
                .as_str()
                .unwrap_or("Summarize this verified inbound webhook event concisely for the user.");
            let fenced_goal = format!(
                "{prefix}\n\n<untrusted_webhook hook_id=\"{}\" verified_hmac=\"true\">\n{}\n</untrusted_webhook>",
                escape_xml_text(hook_id),
                escape_xml_text(body)
            );
            // Inbound webhooks ALWAYS enter strictly read-only AND tainted (`UNTRUSTED_WEBHOOK`)
            // with an EMPTY SinkEnvelope so untrusted payloads can NEVER autonomously mutate state
            // or trigger external side effects!
            match engine
                .slow_worker()
                .execute_autonomous_wakeup(
                    &job.job_id,
                    &scope,
                    &job.channel_id,
                    "webhook",
                    TrustTier::Member,
                    &fenced_goal,
                    true,
                    martin_kernel::TaintFlags::UNTRUSTED_WEBHOOK,
                    martin_kernel::SinkEnvelope::empty(),
                    &job.source_event_ids,
                    4,
                    "inbound_webhook",
                    cancel.clone(),
                )
                .await
            {
                Ok(out) => {
                    let trimmed = out.text.trim();
                    if !trimmed.is_empty() {
                        let _ = audit_deliver_and_persist_wakeup(
                            engine,
                            adapters,
                            &job.job_id,
                            &scope,
                            &job.channel_id,
                            "webhook",
                            TrustTier::Member,
                            trimmed,
                            true,
                            max_retries,
                            live_allow_scopes,
                            cancel,
                        )
                        .await;
                    }
                    let _ = complete_job_async(&engine.memory, &job.job_id, None, None, now).await;
                }
                Err(err) => {
                    let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                    return Err(err);
                }
            }
        }
        WakeupJobKind::ReminderText => {
            let Ok(scope) = ActiveScope::try_from(job.scope.clone()) else {
                let _ = fail_job_async(&engine.memory, &job.job_id, None, now).await;
                return Ok(());
            };
            let payload: serde_json::Value =
                serde_json::from_str(&job.payload_json).unwrap_or_default();
            let text = payload["text"]
                .as_str()
                .or_else(|| payload["goal"].as_str())
                .unwrap_or("")
                .trim();
            let tier = TrustTier::from_db_str(&job.effective_tier);
            if !text.is_empty() {
                let _ = audit_deliver_and_persist_wakeup(
                    engine,
                    adapters,
                    &job.job_id,
                    &scope,
                    &job.channel_id,
                    &job.requester_id,
                    tier,
                    text,
                    false,
                    max_retries,
                    live_allow_scopes,
                    cancel,
                )
                .await;
            }
            let _ = complete_job_async(&engine.memory, &job.job_id, None, next_cron, now).await;
        }
        WakeupJobKind::ProactiveCheckin => {
            let platforms = adapters.platforms();
            for plat in platforms {
                if cancel.is_cancelled() {
                    break;
                }
                if plat == "webui" {
                    continue;
                }
                if let Some(adapter) = adapters.get(&plat)
                    && let Err(e) = dispatch_proactive_checkins(
                        engine,
                        &adapter,
                        ctx.proactive,
                        max_retries,
                        live_allow_scopes,
                        ctx.in_flight_scopes,
                        cancel,
                    )
                    .await
                {
                    tracing::warn!(platform = %plat, error = %e, "wakeup_bus ProactiveCheckin tick failed");
                }
            }
            let _ = complete_job_async(&engine.memory, &job.job_id, None, next_cron, now).await;
        }
        WakeupJobKind::ProactiveFollowup => {
            super::followup::run_followup_job(engine, ctx, &job, now, cancel).await?;
        }
        WakeupJobKind::OfflineMaintenance => {
            let runner = DreamingRunner::new(Arc::clone(&engine.memory), Arc::clone(&engine.llm))
                .with_persona(Some(engine.persona_snapshot()))
                .with_proactive_default(ctx.proactive.enabled)
                .with_telemetry(engine.telemetry());
            match runner.run_once(None, cancel.clone()).await {
                Ok(out) => {
                    tracing::info!(
                        run_id = %out.run_id,
                        scopes_updated = out.scopes_updated.len(),
                        cas_conflicts = out.cas_conflicts.len(),
                        archived = out.archived_members,
                        forgotten = out.forgotten_entries,
                        jargon_accepted = out.jargon_accepted,
                        jargon_promoted = out.jargon_promoted,
                        facts_asserted = out.facts_asserted,
                        facts_contested = out.facts_contested,
                        facts_superseded = out.facts_superseded,
                        facts_dropped_policy = out.facts_dropped_policy,
                        facts_dropped_recalled = out.facts_dropped_recalled,
                        expressions_accepted = out.expressions_accepted,
                        expressions_promoted = out.expressions_promoted,
                        followups_scheduled = out.followups_scheduled,
                        rejected = out.scope_errors.len(),
                        "wakeup_bus OfflineMaintenance dreaming run complete"
                    );
                }
                Err(e) => {
                    tracing::warn!(error = %e, "wakeup_bus OfflineMaintenance dreaming run failed");
                }
            }
            // Strictly separate background Mem^p Strong->Fast trajectory distillation pass
            // (never stuffed into the 4096-token DreamingRunner Markdown call, RFC-0005 §5.2).
            if !cancel.is_cancelled() {
                let distiller = crate::skills::registry::SkillDistiller::new(
                    Arc::clone(&engine.memory),
                    Arc::clone(&engine.llm),
                    engine.skill_registry(),
                )
                .with_telemetry(engine.telemetry());
                match distiller.distill_pending_once(4, cancel.clone()).await {
                    Ok(out) if !out.distilled_slugs.is_empty() => {
                        tracing::info!(
                            distilled = ?out.distilled_slugs,
                            inspected = out.inspected,
                            "wakeup_bus Mem^p skill distillation complete"
                        );
                    }
                    Ok(_) => {}
                    Err(e) => {
                        tracing::warn!(error = %e, "wakeup_bus Mem^p skill distillation failed");
                    }
                }
            }
            let _ = complete_job_async(&engine.memory, &job.job_id, None, next_cron, now).await;
            // Prune terminal system maintenance/proactive wakeup rows older than 7 days to keep SQLite compact.
            let mem_prune = Arc::clone(&engine.memory);
            let prune_cutoff = now.saturating_sub(7 * 24 * 3_600_000);
            if let Ok(Ok(pruned)) = tokio::task::spawn_blocking(move || {
                mem_prune.prune_completed_system_wakeup_jobs(prune_cutoff, 500)
            })
            .await
                && pruned > 0
            {
                tracing::debug!(pruned, "pruned old completed system wakeup_jobs");
            }
        }
    }

    Ok(())
}

pub(super) async fn complete_job_async(
    memory: &Arc<ScopedMemoryStore>,
    job_id: &str,
    new_sha: Option<&str>,
    next_run_at: Option<i64>,
    now: i64,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mem = Arc::clone(memory);
    let jid = job_id.to_string();
    let sha = new_sha.map(str::to_string);
    tokio::task::spawn_blocking(move || {
        mem.complete_wakeup_job(&jid, sha.as_deref(), next_run_at, now)
    })
    .await??;
    Ok(())
}

async fn requeue_job_async(
    memory: &Arc<ScopedMemoryStore>,
    job_id: &str,
    next_run_at: i64,
    now: i64,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mem = Arc::clone(memory);
    let jid = job_id.to_string();
    tokio::task::spawn_blocking(move || mem.requeue_wakeup_job(&jid, next_run_at, now)).await??;
    Ok(())
}

pub(super) async fn any_source_event_recalled(
    memory: &Arc<ScopedMemoryStore>,
    scope: &ActiveScope,
    source_event_ids: &[String],
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    if source_event_ids.is_empty() {
        return Ok(false);
    }
    let mem = Arc::clone(memory);
    let sc = scope.clone();
    let ids = source_event_ids.to_vec();
    let recalled =
        tokio::task::spawn_blocking(move || -> Result<bool, crate::memory::store::MemoryError> {
            for eid in &ids {
                if mem.is_event_recalled(&sc, eid)? {
                    return Ok(true);
                }
            }
            Ok(false)
        })
        .await??;
    Ok(recalled)
}

async fn fail_job_async(
    memory: &Arc<ScopedMemoryStore>,
    job_id: &str,
    next_run_at: Option<i64>,
    now: i64,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mem = Arc::clone(memory);
    let jid = job_id.to_string();
    tokio::task::spawn_blocking(move || mem.fail_wakeup_job(&jid, next_run_at, now)).await??;
    Ok(())
}
