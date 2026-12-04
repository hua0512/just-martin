//! Unified V1 `AgentRuntime` orchestrating:
//! - `AdapterSeam` (inbound push + outbound send with retry & typing indicators);
//! - `ChannelScheduler` (per-scope adaptive debounce, safe barge-in, instant recall scrubbing);
//! - `SocialEngine` fast-path + truly decoupled background `SlowWorker` tasks (with recall cancellation);
//! - Periodic `worker_tasks(SCHEDULED)` reminder poller and offline `DreamingRunner` daemon.

use crate::cognition::SocialEngine;
use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{ActiveScope, InboundEvent, InboundEventKind, OutboundAction};
use crate::harness::scheduler::{ChannelScheduler, DebounceConfig, ScheduledFrame};
use crate::memory::dreaming::DreamingRunner;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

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

type ActiveSlowMap = Arc<Mutex<HashMap<String, (String, CancellationToken)>>>;

/// Cloneable ingress handle used by platform adapters (`Telegram`, `OneBot v11`, `LocalSim`)
/// to feed inbound events into `ChannelScheduler` and cancel matching detached slow tasks on `Recall`.
#[derive(Clone)]
pub struct RuntimeHandle {
    scheduler: ChannelScheduler,
    active_slow_cancels: ActiveSlowMap,
}

impl RuntimeHandle {
    pub fn ingest(&self, ev: InboundEvent) {
        if ev.kind == InboundEventKind::Recall
            && let Some(target_id) = ev.target_event_id.as_deref()
        {
            let scope_key = ev.scope.to_key();
            let map = self
                .active_slow_cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((trigger_id, cancel)) = map.get(&scope_key)
                && trigger_id == target_id
            {
                cancel.cancel();
            }
        }
        self.scheduler.ingest(ev);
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

    /// Runs the event dispatch loop alongside optional background reminder and Dreaming daemons
    /// until `shutdown` is cancelled or all `RuntimeHandle` senders are dropped.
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
                            if let Err(e) = dispatch_due_reminders(&engine, &adapter, retries).await {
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
                // Consume immediate tick at t=0 so startup doesn't hammer LLM immediately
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

        // 3. Main Per-Scope Frame Dispatch Loop
        loop {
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

            tokio::spawn(async move {
                // Keep `scheduled` (and its RAII `InFlightGuard`) alive ONLY for the fast path!
                let frame_cancel = scheduled.cancel.clone();
                let child_cancel = global_shutdown.child_token();
                let turn_cancel = child_cancel.clone();
                let forward_cancel = tokio::spawn(async move {
                    frame_cancel.cancelled().await;
                    turn_cancel.cancel();
                });

                let res = engine
                    .handle_frame_dispatch(&scheduled.frame, None, true, defer_slow, child_cancel)
                    .await;
                forward_cancel.abort();

                let outcome = match res {
                    Ok(o) => o,
                    Err(e) => {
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

                // Deliver immediate outbound action if present
                if let Some(action) = outcome.outbound {
                    deliver_outbound(&adapter, action, retries).await;
                }

                // Release `scheduled` (`InFlightGuard`) BEFORE awaiting any detached slow-brain task
                // so casual chat in this group stays completely non-blocking!
                drop(scheduled);

                if let Some(pending) = outcome.pending_slow_task {
                    let scope_key = pending.scope.to_key();
                    let trigger_id = pending.primary_event_id.clone();
                    let channel_id = pending.channel_id.clone();
                    let slow_cancel = global_shutdown.child_token();

                    {
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        guard.insert(scope_key.clone(), (trigger_id.clone(), slow_cancel.clone()));
                    }

                    let _ = adapter
                        .set_typing(&channel_id, Duration::from_secs(5))
                        .await;
                    let slow_res = engine.execute_pending_slow_task(pending, slow_cancel).await;

                    {
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        if guard
                            .get(&scope_key)
                            .is_some_and(|(tid, _)| tid == &trigger_id)
                        {
                            guard.remove(&scope_key);
                        }
                    }

                    match slow_res {
                        Ok(slow_out) => {
                            if let Some(action) = slow_out.outbound {
                                deliver_outbound(&adapter, action, retries).await;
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
                }
            });
        }

        if let Some(h) = reminder_handle {
            h.abort();
        }
        if let Some(h) = dream_handle {
            h.abort();
        }
    }
}

async fn deliver_outbound(
    adapter: &Arc<dyn AdapterSeam>,
    action: OutboundAction,
    max_retries: usize,
) {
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
        match adapter.send(action.clone()).await {
            Ok(_) => return,
            Err(e) if attempt < max_retries => {
                attempt += 1;
                let backoff = Duration::from_millis(300 * (1_u64 << (attempt - 1)));
                tracing::warn!(
                    platform = adapter.platform(),
                    attempt,
                    error = %e,
                    "adapter.send failed; retrying after backoff"
                );
                tokio::time::sleep(backoff).await;
            }
            Err(e) => {
                tracing::error!(
                    platform = adapter.platform(),
                    error = %e,
                    "adapter.send permanently failed after retries"
                );
                return;
            }
        }
    }
}

async fn dispatch_due_reminders(
    engine: &Arc<SocialEngine>,
    adapter: &Arc<dyn AdapterSeam>,
    max_retries: usize,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let now = now_ms();
    let mem = Arc::clone(&engine.memory);
    let due = tokio::task::spawn_blocking(move || mem.claim_due_reminders(now)).await??;
    for (task_id, scope, goal) in due {
        let channel_id = scope_to_channel_id(&scope);
        let reminder_text = format!("提醒一下：{goal}");
        let action = OutboundAction::Text {
            scope: scope.clone(),
            channel_id: channel_id.clone(),
            text: reminder_text.clone(),
            reply_to_event_id: None,
            typing_delay_ms: None,
        };
        let mut sent_ok = false;
        for attempt in 0..=max_retries {
            if adapter.send(action.clone()).await.is_ok() {
                sent_ok = true;
                break;
            }
            if attempt < max_retries {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        }

        let mem_done = Arc::clone(&engine.memory);
        let status = if sent_ok { "FOLDED" } else { "FAILED" };
        let ts = now_ms();
        let tid = task_id.clone();
        let sc = scope.clone();
        let ch = channel_id.clone();
        let txt = reminder_text.clone();
        tokio::task::spawn_blocking(move || -> Result<(), crate::memory::store::MemoryError> {
            if sent_ok {
                let _ = mem_done.append_bot_reply(&sc, &ch, None, &txt, ts)?;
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
    use tempfile::tempdir;

    struct RecordingAdapter {
        sent: Arc<Mutex<Vec<OutboundAction>>>,
    }

    #[async_trait]
    impl AdapterSeam for RecordingAdapter {
        fn platform(&self) -> &str {
            "test-sim"
        }

        async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
            self.sent.lock().unwrap().push(action);
            Ok(Some("sent-1".into()))
        }

        fn parse_inbound(&self, _raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
            Err(SeamError::Adapter("unused".into()))
        }
    }

    #[tokio::test]
    async fn runtime_debounces_and_delivers_scheduled_reminders_through_adapter() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(System0RulesProvider::new())],
            Duration::from_millis(200),
        ));
        let engine = Arc::new(SocialEngine::new(
            fw,
            Arc::clone(&store),
            router,
            Arc::new(MockFastLlm),
            "persona".into(),
        ));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter {
            sent: Arc::clone(&sent),
        });

        let group = ActiveScope::group("test-sim", "g1").unwrap();
        // Seed an immediately due reminder
        store
            .insert_worker_task(
                "rem-due-1",
                &group,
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

        // Burst two messages -> debounced into 1 frame -> 1 bot reply + 1 due reminder = 2 outbound messages
        handle.ingest(InboundEvent {
            event_id: "e1".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "g1".into(),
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
            scope: group,
            channel_id: "g1".into(),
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
        assert!(
            actions.len() >= 2,
            "expected debounced reply + due reminder, got {}",
            actions.len()
        );
        assert!(actions.iter().any(|a| matches!(
            a,
            OutboundAction::Text { text, .. } if text.contains("开站会")
        )));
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
        let adapter = Arc::new(RecordingAdapter {
            sent: Arc::clone(&sent),
        });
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

        // 1. Trigger a 120ms slow task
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
        // Wait just enough for slow-1 to flush and spawn detached slow worker
        tokio::time::sleep(Duration::from_millis(40)).await;

        // 2. Another group member chats while slow-1 is still running -> MUST receive fast reply BEFORE slow-1 finishes!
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
