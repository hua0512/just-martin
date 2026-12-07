//! Unified V1 `AgentRuntime` orchestrating:
//! - `AdapterSeam` (inbound push + outbound send with retry, typing indicators, and post-send `event_id` persistence);
//! - `ChannelScheduler` (per-scope adaptive debounce, safe barge-in, authorized instant recall scrubbing);
//! - `SocialEngine` fast-path + truly decoupled background `SlowWorker` tasks (race-free recall cancellation);
//! - Sanitized periodic `worker_tasks(SCHEDULED)` reminder poller, offline `DreamingRunner` daemon,
//!   and graceful shutdown task draining.

use crate::cognition::SocialEngine;
use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, InboundEvent, InboundEventKind, OutboundAction, RoomTempoTag, TrustTier,
};
use crate::harness::firewall::ScopeFirewall;
use crate::harness::scheduler::{ChannelScheduler, DebounceConfig, ScheduledFrame};
use crate::memory::dreaming::DreamingRunner;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub debounce: DebounceConfig,
    pub reminder_poll_interval: Option<Duration>,
    pub dream_interval: Option<Duration>,
    pub send_max_retries: usize,
    pub defer_slow_worker: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            debounce: DebounceConfig::default(),
            reminder_poll_interval: Some(Duration::from_secs(5)),
            dream_interval: Some(Duration::from_secs(3_600)),
            send_max_retries: 2,
            defer_slow_worker: true,
        }
    }
}

struct ActiveSlowEntry {
    requester_id: String,
    requester_tier: TrustTier,
    cancel: CancellationToken,
}

type ActiveSlowMap = Arc<Mutex<HashMap<(String, String), ActiveSlowEntry>>>;

/// Cloneable ingress handle used by platform adapters (`Telegram`, `OneBot v11`, `LocalSim`)
/// to feed inbound events into `ChannelScheduler` and cancel matching detached slow tasks on authorized `Recall`.
#[derive(Clone)]
pub struct RuntimeHandle {
    scheduler: ChannelScheduler,
    firewall: ScopeFirewall,
    active_slow_cancels: ActiveSlowMap,
}

impl RuntimeHandle {
    /// Resolves the authoritative effective trust tier for an inbound event (used by adapters
    /// to gate expensive media hydration such as Telegram `getFile` to `>= Member`).
    pub fn resolve_effective_tier(&self, ev: &InboundEvent) -> TrustTier {
        self.firewall
            .resolve_effective_tier(&ev.platform, &ev.actor_id, ev.trust_tier, &ev.scope)
    }

    pub fn firewall(&self) -> &ScopeFirewall {
        &self.firewall
    }

    pub fn ingest(&self, ev: InboundEvent) {
        if ev.kind == InboundEventKind::Recall
            && let Some(target_id) = ev.target_event_id.as_deref()
        {
            let eff_tier = self.resolve_effective_tier(&ev);
            cancel_matching_slow_entry(
                &self.active_slow_cancels,
                &ev.scope.to_key(),
                target_id,
                &ev.actor_id,
                eff_tier,
            );
        }
        self.scheduler.ingest(ev);
    }
}

fn cancel_matching_slow_entry(
    active_slow_cancels: &ActiveSlowMap,
    scope_key: &str,
    target_id: &str,
    actor_id: &str,
    eff_tier: TrustTier,
) {
    let map = active_slow_cancels
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get(&(scope_key.to_string(), target_id.to_string())) {
        let authorized = entry.requester_id == actor_id
            || (eff_tier >= TrustTier::Trusted && eff_tier >= entry.requester_tier);
        if authorized {
            entry.cancel.cancel();
        }
    }
}

/// Main V1 Agent Runtime tying `AdapterSeam` + `ChannelScheduler` + `SocialEngine` + background daemons together.
pub struct AgentRuntime {
    engine: Arc<SocialEngine>,
    adapter: Arc<dyn AdapterSeam>,
    rx: mpsc::UnboundedReceiver<ScheduledFrame>,
    active_slow_cancels: ActiveSlowMap,
    cfg: RuntimeConfig,
}

impl AgentRuntime {
    pub fn new(
        engine: Arc<SocialEngine>,
        adapter: Arc<dyn AdapterSeam>,
        cfg: RuntimeConfig,
    ) -> (Self, RuntimeHandle) {
        let (scheduler, rx) = ChannelScheduler::new(cfg.debounce.clone(), engine.firewall.clone());
        let active_slow_cancels: ActiveSlowMap = Arc::new(Mutex::new(HashMap::new()));
        let handle = RuntimeHandle {
            scheduler,
            firewall: engine.firewall.clone(),
            active_slow_cancels: Arc::clone(&active_slow_cancels),
        };
        let runtime = Self {
            engine,
            adapter,
            rx,
            active_slow_cancels,
            cfg,
        };
        (runtime, handle)
    }

    /// Runs the event dispatch loop alongside optional background reminder and Dreaming daemons,
    /// draining active tasks gracefully on `shutdown` before exiting.
    pub async fn run(mut self, shutdown: CancellationToken) {
        // 1. Background Reminder Poller (`worker_tasks` where `status = 'SCHEDULED' AND run_at <= now`)
        let reminder_handle = self.cfg.reminder_poll_interval.map(|period| {
            let engine = Arc::clone(&self.engine);
            let adapter = Arc::clone(&self.adapter);
            let cancel = shutdown.clone();
            let retries = self.cfg.send_max_retries;
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(period);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = ticker.tick() => {
                            if let Err(e) = dispatch_due_reminders(&engine, &adapter, retries, &cancel).await {
                                tracing::warn!(error = %e, "reminder poll tick failed");
                            }
                        }
                    }
                }
            })
        });

        // 2. Background Offline Dreaming Scheduler
        let dream_handle = self.cfg.dream_interval.map(|period| {
            let engine = Arc::clone(&self.engine);
            let cancel = shutdown.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(period);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                ticker.tick().await;
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = ticker.tick() => {
                            let runner = DreamingRunner::new(
                                Arc::clone(&engine.memory),
                                Arc::clone(&engine.llm),
                            );
                            match runner.run_once(None, cancel.clone()).await {
                                Ok(out) => {
                                    tracing::info!(
                                        run_id = %out.run_id,
                                        scopes_updated = out.scopes_updated.len(),
                                        cas_conflicts = out.cas_conflicts.len(),
                                        archived = out.archived_members,
                                        "scheduled dreaming run complete"
                                    );
                                }
                                Err(e) => {
                                    tracing::warn!(error = %e, "scheduled dreaming run failed");
                                }
                            }
                        }
                    }
                }
            })
        });

        // 3. Main Per-Scope Frame Dispatch Loop (tracked in JoinSet for clean bounded drain on shutdown)
        let mut active_tasks: JoinSet<()> = JoinSet::new();
        loop {
            while active_tasks.try_join_next().is_some() {}

            let scheduled = tokio::select! {
                _ = shutdown.cancelled() => break,
                maybe = self.rx.recv() => match maybe {
                    Some(sf) => sf,
                    None => break,
                }
            };

            let engine = Arc::clone(&self.engine);
            let adapter = Arc::clone(&self.adapter);
            let slow_map = Arc::clone(&self.active_slow_cancels);
            let defer_slow = self.cfg.defer_slow_worker;
            let retries = self.cfg.send_max_retries;
            let global_shutdown = shutdown.clone();

            active_tasks.spawn(async move {
                let frame_cancel = scheduled.cancel.clone();
                let child_cancel = global_shutdown.child_token();
                let turn_cancel = child_cancel.clone();
                let forward_cancel = tokio::spawn(async move {
                    frame_cancel.cancelled().await;
                    turn_cancel.cancel();
                });

                // Belt-and-suspenders: if this frame carries any Recall, also cancel any matching
                // authorized detached slow task before/during Stage 0.1!
                for ev in &scheduled.frame.events {
                    if ev.kind == InboundEventKind::Recall
                        && let Some(target_id) = ev.target_event_id.as_deref()
                    {
                        let eff_tier = engine.firewall.resolve_effective_tier(
                            &ev.platform,
                            &ev.actor_id,
                            ev.trust_tier,
                            &ev.scope,
                        );
                        cancel_matching_slow_entry(
                            &slow_map,
                            &ev.scope.to_key(),
                            target_id,
                            &ev.actor_id,
                            eff_tier,
                        );
                    }
                }

                // Pass `defer_outbound_persist = true` so `bot_reply` is persisted ONLY AFTER `adapter.send`
                // succeeds with the real platform `message_id` (enabling `is_reply_to_bot` in production!).
                let res = engine
                    .handle_frame_dispatch(
                        &scheduled.frame,
                        None,
                        true,
                        defer_slow,
                        true,
                        child_cancel.clone(),
                    )
                    .await;

                let outcome = match res {
                    Ok(o) => o,
                    Err(e) => {
                        forward_cancel.abort();
                        if e.downcast_ref::<SeamError>()
                            .is_some_and(|se| matches!(se, SeamError::Cancelled))
                        {
                            tracing::debug!(
                                frame_id = %scheduled.frame.frame_id,
                                "in-flight frame cancelled by safe barge-in or recall"
                            );
                        } else {
                            tracing::warn!(
                                frame_id = %scheduled.frame.frame_id,
                                error = %e,
                                "handle_frame_dispatch failed"
                            );
                        }
                        return;
                    }
                };

                // Deliver immediate outbound action and persist real platform `sent_id` on success.
                // `child_cancel` stays wired to `scheduled.cancel` + `global_shutdown` so retry sleeps abort immediately!
                if !child_cancel.is_cancelled()
                    && let Some(action) = outcome.outbound
                    && let Some(sent_id) =
                        deliver_outbound(&adapter, action, retries, &child_cancel).await
                    && let Some(ref plan) = outcome.persistence_plan
                    && let Err(e) = engine
                        .commit_outbound_delivery(plan, sent_id.as_deref())
                        .await
                {
                    tracing::warn!(error = %e, "failed to commit delivered bot_reply");
                }
                forward_cancel.abort();

                if let Some(pending) = outcome.pending_slow_task {
                    let scope_key = pending.scope.to_key();
                    let trigger_id = pending.primary_event_id.clone();
                    let channel_id = pending.channel_id.clone();
                    let slow_cancel = global_shutdown.child_token();

                    // Register `slow_key` in `active_slow_cancels` BEFORE checking `scheduled.cancel` and
                    // BEFORE dropping `scheduled` (`InFlightGuard`), eliminating any window where a Recall
                    // could miss both `in_flight` and `active_slow_cancels`!
                    let slow_key = (scope_key.clone(), trigger_id.clone());
                    {
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        guard.insert(
                            slow_key.clone(),
                            ActiveSlowEntry {
                                requester_id: pending.primary_actor_id.clone(),
                                requester_tier: pending.primary_tier,
                                cancel: slow_cancel.clone(),
                            },
                        );
                    }

                    let was_frame_cancelled = scheduled.cancel.is_cancelled();
                    drop(scheduled);

                    let recalled_before_start = if was_frame_cancelled || slow_cancel.is_cancelled()
                    {
                        true
                    } else {
                        let mem_chk = Arc::clone(&engine.memory);
                        let sc = pending.scope.clone();
                        let tid = trigger_id.clone();
                        tokio::task::spawn_blocking(move || mem_chk.is_event_recalled(&sc, &tid))
                            .await
                            .ok()
                            .and_then(Result::ok)
                            .unwrap_or(false)
                    };

                    if recalled_before_start {
                        slow_cancel.cancel();
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        guard.remove(&slow_key);
                        return;
                    }

                    let _ = adapter
                        .set_typing(&channel_id, Duration::from_secs(5))
                        .await;
                    let slow_res = engine
                        .execute_pending_slow_task(pending, slow_cancel.clone())
                        .await;

                    {
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        guard.remove(&slow_key);
                    }

                    match slow_res {
                        Ok(slow_out) => {
                            if !slow_cancel.is_cancelled()
                                && let Some(action) = slow_out.outbound
                            {
                                // Final recall check immediately prior to sending detached slow output
                                let recalled_now = if let Some(ref plan) = slow_out.persistence_plan
                                {
                                    let mem_chk = Arc::clone(&engine.memory);
                                    let sc = plan.scope.clone();
                                    let tid = plan.reply_to_event_id.clone();
                                    tokio::task::spawn_blocking(move || {
                                        mem_chk.is_event_recalled(&sc, &tid)
                                    })
                                    .await
                                    .ok()
                                    .and_then(Result::ok)
                                    .unwrap_or(false)
                                } else {
                                    false
                                };
                                if !recalled_now
                                    && let Some(sent_id) = deliver_outbound(
                                        &adapter,
                                        action,
                                        retries,
                                        &slow_cancel,
                                    )
                                    .await
                                    && let Some(ref plan) = slow_out.persistence_plan
                                    && let Err(e) = engine
                                        .commit_outbound_delivery(plan, sent_id.as_deref())
                                        .await
                                {
                                    tracing::warn!(error = %e, "failed to commit detached slow reply");
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                scope = %scope_key,
                                trigger_event_id = %trigger_id,
                                error = %e,
                                "detached slow-brain task failed or was cancelled"
                            );
                        }
                    }
                } else {
                    drop(scheduled);
                }
            });
        }

        // Graceful shutdown drain with bounded timeout so in-flight reminders & tasks finish cleanly
        let drain_fut = async {
            while active_tasks.join_next().await.is_some() {}
            if let Some(h) = reminder_handle {
                let _ = h.await;
            }
            if let Some(h) = dream_handle {
                let _ = h.await;
            }
        };
        if tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, drain_fut)
            .await
            .is_err()
        {
            tracing::warn!("shutdown drain timed out; aborting remaining background tasks");
            active_tasks.abort_all();
        }
    }
}

/// Delivers an `OutboundAction` with cancellation-aware exponential backoff retries.
/// Returns `Some(platform_message_id)` on success, or `None` if cancelled or delivery permanently failed.
async fn deliver_outbound(
    adapter: &Arc<dyn AdapterSeam>,
    action: OutboundAction,
    max_retries: usize,
    cancel: &CancellationToken,
) -> Option<Option<String>> {
    if cancel.is_cancelled() {
        return None;
    }
    if let OutboundAction::Text {
        ref channel_id,
        typing_delay_ms: Some(ms),
        ..
    } = action
    {
        let _ = adapter
            .set_typing(channel_id, Duration::from_millis(ms))
            .await;
    }

    let mut attempt = 0;
    loop {
        if cancel.is_cancelled() {
            return None;
        }
        match adapter.send(action.clone()).await {
            Ok(sent_id) => return Some(sent_id),
            Err(e) if attempt < max_retries => {
                attempt += 1;
                let backoff = Duration::from_millis(300 * (1_u64 << (attempt - 1)));
                tracing::warn!(
                    platform = adapter.platform(),
                    attempt,
                    error = %e,
                    "adapter.send failed; retrying after backoff"
                );
                tokio::select! {
                    _ = cancel.cancelled() => return None,
                    _ = tokio::time::sleep(backoff) => {}
                }
            }
            Err(e) => {
                tracing::error!(
                    platform = adapter.platform(),
                    error = %e,
                    "adapter.send permanently failed after retries"
                );
                return None;
            }
        }
    }
}

async fn dispatch_due_reminders(
    engine: &Arc<SocialEngine>,
    adapter: &Arc<dyn AdapterSeam>,
    max_retries: usize,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let now = now_ms();
    let mem = Arc::clone(&engine.memory);
    let platform = adapter.platform().to_string();
    let due = tokio::task::spawn_blocking(move || {
        mem.claim_due_reminders_for_platform(now, Some(&platform))
    })
    .await??;
    for rem in due {
        let channel_id = if !rem.channel_id.is_empty() {
            rem.channel_id.clone()
        } else {
            scope_to_channel_id(&rem.scope)
        };
        let raw_text = format!("提醒一下：{}", rem.goal);
        // Audit due reminders through `PersonaRegistry::sanitize_and_audit_outbound` (blocks canary/soul leaks!)
        let audit = engine.persona.sanitize_and_audit_outbound(
            &raw_text,
            &rem.scope,
            RoomTempoTag::Neutral,
            &engine.forbidden_canaries,
            false,
        );
        let Some(safe_text) = audit.text else {
            tracing::warn!(
                task_id = %rem.task_id,
                reason = ?audit.blocked_reason,
                "blocked unsafe scheduled reminder at outbound audit"
            );
            let mem_fail = Arc::clone(&engine.memory);
            let tid = rem.task_id.clone();
            let ts = now_ms();
            let _ = tokio::task::spawn_blocking(move || {
                mem_fail.finish_worker_task(&tid, "FAILED", Some("[BLOCKED_BY_AUDIT]"), ts)
            })
            .await;
            continue;
        };

        let action = OutboundAction::Text {
            scope: rem.scope.clone(),
            channel_id: channel_id.clone(),
            text: safe_text.clone(),
            reply_to_event_id: None,
            typing_delay_ms: None,
        };
        let sent_res = deliver_outbound(adapter, action, max_retries, cancel).await;

        let mem_done = Arc::clone(&engine.memory);
        let status = if sent_res.is_some() {
            "FOLDED"
        } else {
            "FAILED"
        };
        let sent_id = sent_res.flatten();
        let ts = now_ms();
        let tid = rem.task_id.clone();
        let sc = rem.scope.clone();
        let ch = channel_id.clone();
        let tier = rem.effective_tier;
        let txt = safe_text.clone();
        tokio::task::spawn_blocking(move || -> Result<(), crate::memory::store::MemoryError> {
            if status == "FOLDED" {
                // Persist with capped requester tier (NEVER 'OWNER') + real platform message_id
                let _ =
                    mem_done.append_reminder_reply(&sc, &ch, tier, sent_id.as_deref(), &txt, ts)?;
            }
            mem_done.finish_worker_task(&tid, status, Some(&txt), ts)?;
            Ok(())
        })
        .await??;
    }
    Ok(())
}

fn scope_to_channel_id(scope: &ActiveScope) -> String {
    match scope {
        ActiveScope::Group { id, .. } | ActiveScope::Private { id, .. } => id.clone(),
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::MockFastLlm;
    use crate::core::seams::{
        DecisionEvalInput, DecisionEvalOutput, DecisionSeam, GenerateTextInput, GenerateTextOutput,
        LlmSeam,
    };
    use crate::core::types::{
        AnswerStatus, DecisionAnswer, DecisionCapabilities, LlmTier, Locality, TokenUsage,
        TrustTier,
    };
    use crate::decision::{DecisionRouter, System0RulesProvider};
    use crate::harness::firewall::ScopeFirewall;
    use crate::memory::store::ScopedMemoryStore;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tempfile::tempdir;

    struct RecordingAdapter {
        sent: Arc<Mutex<Vec<OutboundAction>>>,
        next_id: AtomicU64,
    }

    impl RecordingAdapter {
        fn new(sent: Arc<Mutex<Vec<OutboundAction>>>) -> Self {
            Self {
                sent,
                next_id: AtomicU64::new(100),
            }
        }
    }

    #[async_trait]
    impl AdapterSeam for RecordingAdapter {
        fn platform(&self) -> &str {
            "test-sim"
        }

        async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
            self.sent.lock().unwrap().push(action);
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            Ok(Some(format!("plat-msg-{id}")))
        }

        fn parse_inbound(&self, _raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
            Err(SeamError::Adapter("unused".into()))
        }
    }

    #[tokio::test]
    async fn runtime_debounces_persists_platform_message_id_and_sanitizes_reminders() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(System0RulesProvider::new())],
            Duration::from_millis(200),
        ));
        let engine = Arc::new(
            SocialEngine::new(
                fw,
                Arc::clone(&store),
                router,
                Arc::new(MockFastLlm),
                "persona".into(),
            )
            .with_canaries(vec!["SECRET-CANARY-999".into()]),
        );
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));

        let group = ActiveScope::group("test-sim", "g1").unwrap();
        // Seed 1 benign due reminder + 1 canary-leaking due reminder (must be blocked by outbound audit!)
        store
            .insert_worker_task(
                "rem-due-1",
                &group,
                "g1-chan",
                "ev-0",
                "u1",
                TrustTier::Member,
                "开站会",
                "[\"schedule_reminder\"]",
                "SCHEDULED",
                Some(now_ms() - 1_000),
                now_ms() - 5_000,
            )
            .unwrap();
        store
            .insert_worker_task(
                "rem-due-leak",
                &group,
                "g1-chan",
                "ev-0",
                "u1",
                TrustTier::Member,
                "口令是 SECRET-CANARY-999",
                "[\"schedule_reminder\"]",
                "SCHEDULED",
                Some(now_ms() - 900),
                now_ms() - 5_000,
            )
            .unwrap();

        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                group_base: Duration::from_millis(25),
                group_extended: Duration::from_millis(40),
                private_base: Duration::from_millis(25),
                private_extended: Duration::from_millis(40),
                hard_cap: Duration::from_millis(60),
            },
            reminder_poll_interval: Some(Duration::from_millis(30)),
            dream_interval: None,
            send_max_retries: 1,
            defer_slow_worker: true,
        };

        let (runtime, handle) = AgentRuntime::new(engine, adapter, cfg);
        let shutdown = CancellationToken::new();
        let rt_task = tokio::spawn(runtime.run(shutdown.clone()));

        handle.ingest(InboundEvent {
            event_id: "e1".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "g1-chan".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("@martin 等下".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: vec![],
        });
        handle.ingest(InboundEvent {
            event_id: "e2".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "g1-chan".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("帮我看看这个。".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: vec![],
        });

        tokio::time::sleep(Duration::from_millis(160)).await;
        shutdown.cancel();
        let _ = rt_task.await;

        let actions = sent.lock().unwrap();
        assert_eq!(
            actions.len(),
            2,
            "expected 1 debounced reply + 1 clean reminder (canary reminder blocked!), got {}",
            actions.len()
        );
        assert!(actions.iter().any(|a| matches!(
            a,
            OutboundAction::Text { text, channel_id, .. } if text.contains("开站会") && channel_id == "g1-chan"
        )));
        assert!(!actions.iter().any(|a| matches!(
            a,
            OutboundAction::Text { text, .. } if text.contains("SECRET-CANARY-999")
        )));
        // Real platform message IDs returned by adapter.send MUST match `is_reply_to_bot`!
        assert!(
            store.is_reply_to_bot(&group, "plat-msg-100").unwrap()
                || store.is_reply_to_bot(&group, "plat-msg-101").unwrap(),
            "persisted bot_reply must store real platform message_id for quote-reply matching!"
        );
    }

    struct SlowOrFastDecision;

    #[async_trait]
    impl DecisionSeam for SlowOrFastDecision {
        fn provider_id(&self) -> &str {
            "slow-or-fast"
        }
        fn capabilities(&self) -> &DecisionCapabilities {
            static CAPS: DecisionCapabilities = DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 16,
                supports_vision: false,
                supports_structured_input: true,
                locality: Locality::InProcess,
            };
            &CAPS
        }
        async fn evaluate(
            &self,
            input: DecisionEvalInput,
        ) -> Result<DecisionEvalOutput, SeamError> {
            let text = input
                .context
                .untrusted_events
                .iter()
                .filter_map(|e| e.text.as_deref())
                .collect::<Vec<_>>()
                .join(" ");
            let chosen = if text.contains("深度调研") {
                "DELEGATE_TASK"
            } else {
                "REPLY_FAST"
            };
            let mut probs = HashMap::new();
            probs.insert(chosen.into(), 0.95);
            probs.insert("IGNORE".into(), 0.05);
            let mut answers = HashMap::new();
            answers.insert(
                "gate_action".into(),
                DecisionAnswer::Choice {
                    status: AnswerStatus::Ok,
                    choice: chosen.into(),
                    raw_probabilities: probs.clone(),
                    calibrated_probabilities: probs,
                    entropy: 0.2,
                },
            );
            Ok(DecisionEvalOutput {
                answers,
                latency_ms: 1,
                provider_used: self.provider_id().into(),
                degraded_reason: None,
            })
        }
    }

    struct DelayedSlowLlm;

    #[async_trait]
    impl LlmSeam for DelayedSlowLlm {
        async fn generate_text(
            &self,
            input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            if input.tier == LlmTier::Strong {
                tokio::select! {
                    _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                    _ = tokio::time::sleep(Duration::from_millis(120)) => {}
                }
                return Ok(GenerateTextOutput {
                    text: r#"{"conclusion":"调研完毕","exact_anchors":["ANCHOR-99"]}"#.into(),
                    usage: TokenUsage::default(),
                });
            }
            let txt = if input.prompt.transient_tail.contains("ANCHOR-99") {
                "慢脑调研完成：ANCHOR-99"
            } else {
                "快脑立刻回复！"
            };
            Ok(GenerateTextOutput {
                text: txt.into(),
                usage: TokenUsage::default(),
            })
        }
    }

    #[tokio::test]
    async fn runtime_decouples_slow_worker_so_fast_chat_is_not_blocked() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let engine = Arc::new(SocialEngine::new(
            fw,
            store,
            Arc::new(DecisionRouter::new(
                vec![Arc::new(SlowOrFastDecision)],
                Duration::from_millis(200),
            )),
            Arc::new(DelayedSlowLlm),
            "persona".into(),
        ));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));
        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                group_base: Duration::from_millis(15),
                group_extended: Duration::from_millis(20),
                private_base: Duration::from_millis(15),
                private_extended: Duration::from_millis(20),
                hard_cap: Duration::from_millis(30),
            },
            reminder_poll_interval: None,
            dream_interval: None,
            send_max_retries: 0,
            defer_slow_worker: true,
        };
        let (runtime, handle) = AgentRuntime::new(engine, adapter, cfg);
        let shutdown = CancellationToken::new();
        let rt_task = tokio::spawn(runtime.run(shutdown.clone()));
        let group = ActiveScope::group("test-sim", "g2").unwrap();

        handle.ingest(InboundEvent {
            event_id: "slow-1".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "g2".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("@martin 帮我深度调研一下。".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: vec![],
        });
        tokio::time::sleep(Duration::from_millis(40)).await;

        handle.ingest(InboundEvent {
            event_id: "fast-2".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group,
            channel_id: "g2".into(),
            actor_id: "u2".into(),
            actor_name: "小李".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("@martin 晚上好！".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: vec![],
        });

        tokio::time::sleep(Duration::from_millis(200)).await;
        shutdown.cancel();
        let _ = rt_task.await;

        let texts: Vec<String> = sent
            .lock()
            .unwrap()
            .iter()
            .filter_map(|a| match a {
                OutboundAction::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(texts.len(), 2, "both fast and slow replies must arrive");
        assert!(
            texts[0].contains("快脑立刻回复"),
            "fast chat must not wait behind 120ms slow task; got order: {texts:?}"
        );
        assert!(texts[1].contains("ANCHOR-99"));
    }
}
