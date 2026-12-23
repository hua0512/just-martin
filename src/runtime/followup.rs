//! Delivers `ProactiveFollowup` jobs: one question to one person, or nothing at all.

use super::wakeup::{WakeupDispatchCtx, any_source_event_recalled, complete_job_async};
use super::{deliver_outbound, now_ms};
use crate::cognition::{FollowupOutcome, SocialEngine, configured_timezone};
use crate::core::types::{ActiveScope, OutboundAction};
use crate::memory::store::WakeupJobRow;
use crate::persona::ProactiveMode;
use crate::skills::cron::quiet_hours_end;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// How long to wait when the moment is wrong (someone is talking, a sad mood, quiet hours).
const RETRY_MS: i64 = 30 * 60_000;
/// Asking later than this after the event would feel odd.
const STALE_AFTER_MS: i64 = 24 * 3_600_000;

enum Step {
    Done,
    Retry(i64),
    Drop(&'static str),
}

pub(super) async fn run_followup_job(
    engine: &Arc<SocialEngine>,
    ctx: &WakeupDispatchCtx<'_>,
    job: &WakeupJobRow,
    now: i64,
    cancel: &CancellationToken,
) -> Result<(), BoxError> {
    let step = attempt(engine, ctx, job, now, cancel)
        .await
        .unwrap_or_else(|e| {
            tracing::warn!(job_id = %job.job_id, error = %e, "follow-up failed; trying again later");
            Step::Retry(now + RETRY_MS)
        });
    let deadline = job
        .followup_plan()
        .map_or(0, |p| p.event_ts + STALE_AFTER_MS);
    let step = match step {
        Step::Retry(at) if at > deadline => Step::Drop("too long ago"),
        step => step,
    };
    match step {
        Step::Done => complete_job_async(&engine.memory, &job.job_id, None, None, now).await?,
        Step::Retry(at) => {
            let (mem, id) = (Arc::clone(&engine.memory), job.job_id.clone());
            tokio::task::spawn_blocking(move || mem.requeue_wakeup_job(&id, at, now)).await??;
        }
        Step::Drop(why) => {
            tracing::info!(scope = %job.scope, job_id = %job.job_id, why, "follow-up dropped");
            if let Ok(scope) = ActiveScope::try_from(job.scope.clone()) {
                let (mem, id) = (Arc::clone(&engine.memory), job.job_id.clone());
                tokio::task::spawn_blocking(move || mem.cancel_wakeup_job(&scope, &id, now))
                    .await??;
            }
        }
    }
    Ok(())
}

async fn attempt(
    engine: &Arc<SocialEngine>,
    ctx: &WakeupDispatchCtx<'_>,
    job: &WakeupJobRow,
    now: i64,
    cancel: &CancellationToken,
) -> Result<Step, BoxError> {
    let (Ok(scope), Some(plan)) = (
        ActiveScope::try_from(job.scope.clone()),
        job.followup_plan(),
    ) else {
        return Ok(Step::Drop("unreadable job"));
    };
    if now > plan.event_ts + STALE_AFTER_MS {
        return Ok(Step::Drop("too long ago"));
    }
    let persona = engine.persona_snapshot();
    let policy = persona.effective_initiative_policy(&scope).proactive;
    let settings = ctx.proactive.for_scope(&policy);
    if !settings.enabled || !policy.allows(ProactiveMode::Followup) {
        return Ok(Step::Drop("follow-ups are switched off here"));
    }
    if ctx
        .live_allow_scopes
        .is_some_and(|allow| !allow.contains(&job.scope))
    {
        return Ok(Step::Drop("scope is not live"));
    }
    let Some(adapter) = ctx.adapters.get(scope.platform()) else {
        return Ok(Step::Drop("no adapter for this platform"));
    };
    if any_source_event_recalled(&engine.memory, &scope, &job.source_event_ids).await? {
        return Ok(Step::Drop("message was recalled"));
    }
    if !engine.may_message_first(&scope).await {
        return Ok(Step::Drop("not close enough to write first"));
    }

    let tz = configured_timezone(&persona.load_scope_config(&scope))
        .unwrap_or_else(|| job.tz_spec.clone());
    if let Some(end) = quiet_hours_end(now, &tz, settings.quiet_start_hour, settings.quiet_end_hour)
    {
        // Not on the dot, and not at the same minute every time.
        return Ok(Step::Retry(end + now.rem_euclid(RETRY_MS)));
    }
    let is_busy = || {
        ctx.in_flight_scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&job.scope)
    };
    if is_busy() {
        return Ok(Step::Retry(now + RETRY_MS));
    }
    let text = match engine
        .evaluate_followup(&scope, &job.channel_id, &plan, now, cancel)
        .await?
    {
        FollowupOutcome::Say(text) => text,
        FollowupOutcome::Later => return Ok(Step::Retry(now + RETRY_MS)),
        FollowupOutcome::Never => return Ok(Step::Drop("nothing to ask")),
    };

    // Writing takes a few seconds, enough for someone to start talking or recall the message.
    if is_busy() || cancel.is_cancelled() {
        return Ok(Step::Retry(now + RETRY_MS));
    }
    if any_source_event_recalled(&engine.memory, &scope, &job.source_event_ids).await? {
        return Ok(Step::Drop("message was recalled"));
    }
    let action = OutboundAction::Text {
        scope: scope.clone(),
        channel_id: job.channel_id.clone(),
        text: text.clone(),
        reply_to_event_id: None,
        typing_delay_ms: Some(400),
        mentions: Vec::new(),
    };
    let Some(receipt) = deliver_outbound(&adapter, action, ctx.max_retries, cancel).await else {
        return Ok(Step::Retry(now + RETRY_MS));
    };
    tracing::info!(scope = %job.scope, "followup_delivered");
    // It has been sent, so a failure to record it must not lead to asking twice.
    if let Err(e) = engine
        .commit_proactive_delivery(
            &scope,
            &job.channel_id,
            &text,
            receipt.message_id.as_deref(),
            now_ms(),
        )
        .await
    {
        tracing::warn!(scope = %job.scope, error = %e, "could not record a delivered follow-up");
    }
    Ok(Step::Done)
}
