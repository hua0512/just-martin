//! Unified V1 `AgentRuntime` orchestrating:
//! - `AdapterSeam` (inbound push + outbound send with retry, typing indicators, and post-send `event_id` persistence);
//! - `ChannelScheduler` (per-scope adaptive debounce, safe barge-in, authorized instant recall scrubbing);
//! - `SocialEngine` fast-path + truly decoupled background `SlowWorker` tasks (race-free recall cancellation);
//! - Sanitized periodic `worker_tasks(SCHEDULED)` reminder poller, offline `DreamingRunner` daemon,
//!   and graceful shutdown task draining.

use crate::cognition::{DispatchOptions, SocialEngine};
use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, InboundEvent, InboundEventKind, OutboundAction, RoomTempoTag, TrustTier,
};
use crate::harness::firewall::ScopeFirewall;
use crate::harness::scheduler::{ChannelScheduler, DebounceConfig, ScheduledFrame};
use crate::memory::dreaming::DreamingRunner;
use crate::memory::embedding::EmbeddingIndexer;
use crate::memory::store::{ReplyLookup, ScopedMemoryStore};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Semaphore, mpsc};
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
    /// Observe-only: classify and log every frame but never reply, react, delegate or remind.
    pub shadow: bool,
    /// Optional live-speaking scope allowlist (`group/<platform>/<id>` or `private/<platform>/<id>`).
    /// When `Some`, scopes outside this set run in shadow mode automatically (safe co-deployment alongside other bots).
    pub live_allow_scopes: Option<HashSet<String>>,
    /// How many frames may run the pipeline (classifier + voice model) at once across all chats.
    /// Further frames wait their turn, so a burst across many chats shows up as latency instead
    /// of a stampede of provider calls and rate-limit failures. Recalls never wait.
    pub max_concurrent_frames: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            debounce: DebounceConfig::default(),
            reminder_poll_interval: Some(Duration::from_secs(5)),
            dream_interval: Some(Duration::from_secs(3_600)),
            send_max_retries: 2,
            defer_slow_worker: true,
            shadow: false,
            live_allow_scopes: None,
            max_concurrent_frames: 16,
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
    memory: Arc<ScopedMemoryStore>,
    stickers: Option<Arc<crate::stickers::StickerEngine>>,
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

    /// L0 Zero-Download scoped image/sticker cache check run off the async worker before adapters
    /// perform remote `getFile` / CDN downloads.
    pub async fn lookup_l0_media_hint(
        &self,
        scope: ActiveScope,
        unique_id: String,
    ) -> Option<crate::stickers::CachedMediaHint> {
        let st_eng = self.stickers.as_ref()?.clone();
        let now = now_ms();
        tokio::task::spawn_blocking(move || st_eng.lookup_l0_by_unique_id(&scope, &unique_id, now))
            .await
            .ok()
            .flatten()
    }

    /// Recall-safe local lookup for a replied-to message (runs off the async worker via `spawn_blocking`).
    pub async fn lookup_reply_target(
        &self,
        scope: ActiveScope,
        event_id: String,
    ) -> Option<ReplyLookup> {
        let mem = Arc::clone(&self.memory);
        tokio::task::spawn_blocking(move || mem.lookup_reply_target(&scope, &event_id))
            .await
            .ok()
            .and_then(Result::ok)
    }

    /// Fire-and-forget secondary alias recording (e.g. QQ `sender.nickname` when group card
    /// overrides it, or Telegram `@username`) without blocking adapter event loops.
    pub fn record_actor_alias(&self, scope: ActiveScope, actor_id: String, alias: String, ts: i64) {
        if actor_id.is_empty() || alias.trim().is_empty() {
            return;
        }
        let mem = Arc::clone(&self.memory);
        tokio::task::spawn_blocking(move || {
            let _ = mem.record_actor_alias(&scope, &actor_id, &alias, ts);
        });
    }

    /// Passively persists a message sent by a sibling bot sharing the same platform account
    /// (e.g. Karta link previews from OneBot `message_sent`) into Zone 3 history WITHOUT
    /// triggering `ChannelScheduler`, guaranteeing zero self-triggering reply loops.
    pub fn record_external_self_message(
        &self,
        scope: ActiveScope,
        channel_id: String,
        event_id: String,
        text: String,
        ts: i64,
    ) {
        if event_id.trim().is_empty() || text.trim().is_empty() {
            return;
        }
        let mem = Arc::clone(&self.memory);
        tokio::task::spawn_blocking(move || {
            if let Err(e) =
                mem.append_external_self_message(&scope, &channel_id, &event_id, &text, ts)
            {
                tracing::debug!(error = %e, "failed to persist external_self_msg");
            }
        });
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
            memory: Arc::clone(&engine.memory),
            stickers: engine.sticker_engine(),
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
        // A shadow runtime must stay silent, so due reminders are left untouched for a live run.
        let reminder_interval = self.cfg.reminder_poll_interval.filter(|_| !self.cfg.shadow);
        let reminder_handle = reminder_interval.map(|period| {
            let engine = Arc::clone(&self.engine);
            let adapter = Arc::clone(&self.adapter);
            let cancel = shutdown.clone();
            let retries = self.cfg.send_max_retries;
            let live_allow = self.cfg.live_allow_scopes.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(period);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = ticker.tick() => {
                            if let Err(e) = dispatch_due_reminders(&engine, &adapter, retries, live_allow.as_ref(), &cancel).await {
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
                                        forgotten = out.forgotten_entries,
                                        rejected = out.scope_errors.len(),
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

        // 2b. Optional Stage B Background Wiki/Sticker Embedding Indexer (zero-lock, CAS-guarded, fail-soft)
        let embed_handle = self.engine.embedding_seam().map(|emb| {
            let mem = Arc::clone(&self.engine.memory);
            let cancel = shutdown.clone();
            tokio::spawn(async move {
                EmbeddingIndexer::run_background_loop(mem, emb, cancel).await;
            })
        });

        // 2c. Optional MCP on-demand idle transport reaper
        let mcp_reaper_handle = self.engine.mcp_gateway().map(|mcp| {
            let cancel = shutdown.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(60));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                ticker.tick().await;
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = ticker.tick() => {
                            mcp.reap_idle_transports().await;
                        }
                    }
                }
            })
        });

        // 2d. Optional Background Sticker Intake + Multimodal LLM Curation Daemon
        let sticker_handle = self.engine.sticker_engine().map(|st_eng| {
            let rx = st_eng.init_intake_channel();
            let cancel = shutdown.clone();
            tokio::spawn(async move {
                st_eng.run_background_loop(rx, cancel).await;
            })
        });

        // 3. Main Per-Scope Frame Dispatch Loop (tracked in JoinSet for clean bounded drain on shutdown)
        let mut active_tasks: JoinSet<()> = JoinSet::new();
        let frame_slots = Arc::new(Semaphore::new(self.cfg.max_concurrent_frames.max(1)));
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
            let scope_allowed_live = self
                .cfg
                .live_allow_scopes
                .as_ref()
                .is_none_or(|allow| allow.contains(&scheduled.frame.scope.to_key()));
            let shadow = self.cfg.shadow || !scope_allowed_live;
            let retries = self.cfg.send_max_retries;
            let global_shutdown = shutdown.clone();
            let frame_slots = Arc::clone(&frame_slots);

            active_tasks.spawn(async move {
                let turn_started = std::time::Instant::now();
                // Backpressure: wait for a pipeline slot. The frame stays registered as in-flight
                // while it waits, so its chat keeps buffering (and barge-in still works) instead
                // of queueing more frames behind it.
                let frame_permit = if scheduled.is_recall_only() {
                    None
                } else {
                    tokio::select! {
                        _ = global_shutdown.cancelled() => return,
                        permit = frame_slots.acquire_owned() => permit.ok(),
                    }
                };
                let queued_ms = turn_started.elapsed().as_millis() as u64;
                if queued_ms >= 1_000 {
                    tracing::warn!(
                        frame_id = %scheduled.frame.frame_id,
                        queued_ms,
                        "frame waited for a pipeline slot; consider raising max_concurrent_frames"
                    );
                }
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
                        DispatchOptions::live(defer_slow).with_shadow(shadow),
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
                // `try_begin_delivery` settles the barge-in vs. delivery race: if a follow-up already
                // cancelled this frame, its events ride in the next frame and must not be answered here.
                if !child_cancel.is_cancelled()
                    && let Some(action) = outcome.outbound
                    && scheduled.try_begin_delivery()
                {
                    let is_standalone_sticker = match &action {
                        OutboundAction::Sticker {
                            scope,
                            channel_id,
                            sticker_scope,
                            phash,
                            vibe_label,
                            reply_to_event_id,
                            ..
                        } => Some((
                            scope.clone(),
                            channel_id.clone(),
                            sticker_scope.clone(),
                            phash.clone(),
                            vibe_label.clone(),
                            reply_to_event_id.clone(),
                        )),
                        _ => None,
                    };
                    if let Some(receipt) =
                        deliver_outbound(&adapter, action, retries, &child_cancel).await
                    {
                        tracing::info!(
                            frame_id = %scheduled.frame.frame_id,
                            gate = ?outcome.gate_action,
                            post_debounce_ms = turn_started.elapsed().as_millis() as u64,
                            queued_ms,
                            "turn_delivered"
                        );
                        // Commit Text IMMEDIATELY before any follow-up sticker delay so mid-delay Recall
                        // never loses Text's platform `message_id`!
                        if let Some((sc, ch, st_sc, ph, vl, rid)) = is_standalone_sticker {
                            let src_ids = outcome
                                .persistence_plan
                                .as_ref()
                                .map(|p| p.source_event_ids.as_slice())
                                .unwrap_or(&[]);
                            let _ = engine
                                .commit_sticker_delivery(
                                    &sc,
                                    &ch,
                                    &st_sc,
                                    &ph,
                                    vl.as_deref(),
                                    rid.as_deref(),
                                    src_ids,
                                    outcome.persistence_plan.as_ref(),
                                    receipt.message_id.as_deref(),
                                    receipt.new_platform_ref.as_deref(),
                                )
                                .await;
                        } else if let Some(ref plan) = outcome.persistence_plan
                            && let Err(e) = engine
                                .commit_outbound_delivery(plan, receipt.message_id.as_deref())
                                .await
                        {
                            tracing::warn!(error = %e, "failed to commit delivered bot_reply");
                        }

                        // Additional paced text bubbles (`#2..N`) when multi-bubble is enabled
                        if !outcome.extra_outbounds.is_empty() {
                            let src_ids = outcome
                                .persistence_plan
                                .as_ref()
                                .map(|p| p.source_event_ids.as_slice())
                                .unwrap_or(&[]);
                            deliver_extra_text_bubbles(
                                &engine,
                                &adapter,
                                outcome.extra_outbounds,
                                src_ids,
                                retries,
                                &child_cancel,
                            )
                            .await;
                        }

                        // Paired follow-up Sticker delivery (cancellation-guarded human pacing, no double loop-guard!)
                        if let Some(followup) = outcome.followup_outbound {
                            let src_ids = outcome
                                .persistence_plan
                                .as_ref()
                                .map(|p| p.source_event_ids.as_slice())
                                .unwrap_or(&[]);
                            deliver_followup_sticker(
                                &engine,
                                &adapter,
                                followup,
                                src_ids,
                                retries,
                                &child_cancel,
                            )
                            .await;
                        }
                    }
                }
                forward_cancel.abort();
                // Slow-brain work has its own global limit and must not hold a fast-path slot.
                drop(frame_permit);

                if let Some(pending) = outcome.pending_slow_task {
                    let scope_key = pending.scope.to_key();
                    let trigger_id = pending.primary_event_id.clone();
                    let channel_id = pending.channel_id.clone();
                    let slow_cancel = global_shutdown.child_token();

                    // Register EVERY contributing burst `source_event_id` in `active_slow_cancels` with its
                    // true author BEFORE checking `scheduled.cancel` and BEFORE dropping `scheduled`
                    // (`InFlightGuard`), so recalling ANY message in a multi-speaker burst cancels cleanly!
                    let mut source_authors = pending.task_input.source_event_authors.clone();
                    for eid in &pending.task_input.source_event_ids {
                        if !source_authors.iter().any(|(id, _)| id == eid) {
                            source_authors.push((eid.clone(), pending.primary_actor_id.clone()));
                        }
                    }
                    if !source_authors.iter().any(|(id, _)| id == &trigger_id) {
                        source_authors.push((trigger_id.clone(), pending.primary_actor_id.clone()));
                    }
                    let source_ids: Vec<String> =
                        source_authors.iter().map(|(id, _)| id.clone()).collect();
                    let slow_keys: Vec<(String, String)> = source_ids
                        .iter()
                        .map(|eid| (scope_key.clone(), eid.clone()))
                        .collect();
                    {
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        for (eid, author_id) in &source_authors {
                            guard.insert(
                                (scope_key.clone(), eid.clone()),
                                ActiveSlowEntry {
                                    requester_id: author_id.clone(),
                                    requester_tier: pending.primary_tier,
                                    cancel: slow_cancel.clone(),
                                },
                            );
                        }
                    }

                    let was_frame_cancelled = scheduled.cancel.is_cancelled();
                    drop(scheduled);

                    let recalled_before_start = if was_frame_cancelled || slow_cancel.is_cancelled()
                    {
                        true
                    } else {
                        let mem_chk = Arc::clone(&engine.memory);
                        let sc = pending.scope.clone();
                        let ids = source_ids.clone();
                        tokio::task::spawn_blocking(move || {
                            for eid in &ids {
                                if mem_chk.is_event_recalled(&sc, eid)? {
                                    return Ok::<_, crate::memory::store::MemoryError>(true);
                                }
                            }
                            Ok(false)
                        })
                        .await
                        .ok()
                        .and_then(Result::ok)
                        .unwrap_or(false)
                    };

                    if recalled_before_start {
                        slow_cancel.cancel();
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        for key in &slow_keys {
                            guard.remove(key);
                        }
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
                        for key in &slow_keys {
                            guard.remove(key);
                        }
                    }

                    match slow_res {
                        Ok(slow_out) => {
                            if !slow_cancel.is_cancelled()
                                && let Some(action) = slow_out.outbound
                            {
                                // Final recall check across ALL contributing burst events prior to sending
                                let recalled_now = if let Some(ref plan) = slow_out.persistence_plan
                                {
                                    let mem_chk = Arc::clone(&engine.memory);
                                    let sc = plan.scope.clone();
                                    let ids = source_ids.clone();
                                    tokio::task::spawn_blocking(move || {
                                        for eid in &ids {
                                            if mem_chk.is_event_recalled(&sc, eid)? {
                                                return Ok::<_, crate::memory::store::MemoryError>(true);
                                            }
                                        }
                                        Ok(false)
                                    })
                                    .await
                                    .ok()
                                    .and_then(Result::ok)
                                    .unwrap_or(false)
                                } else {
                                    false
                                };
                                let slow_standalone_sticker = match &action {
                                    OutboundAction::Sticker {
                                        scope,
                                        channel_id,
                                        sticker_scope,
                                        phash,
                                        vibe_label,
                                        reply_to_event_id,
                                        ..
                                    } => Some((
                                        scope.clone(),
                                        channel_id.clone(),
                                        sticker_scope.clone(),
                                        phash.clone(),
                                        vibe_label.clone(),
                                        reply_to_event_id.clone(),
                                    )),
                                    _ => None,
                                };
                                if !recalled_now
                                    && let Some(receipt) = deliver_outbound(
                                        &adapter,
                                        action,
                                        retries,
                                        &slow_cancel,
                                    )
                                    .await
                                {
                                    if let Some((sc, ch, st_sc, ph, vl, rid)) =
                                        slow_standalone_sticker
                                    {
                                        let _ = engine
                                            .commit_sticker_delivery(
                                                &sc,
                                                &ch,
                                                &st_sc,
                                                &ph,
                                                vl.as_deref(),
                                                rid.as_deref(),
                                                &source_ids,
                                                slow_out.persistence_plan.as_ref(),
                                                receipt.message_id.as_deref(),
                                                receipt.new_platform_ref.as_deref(),
                                            )
                                            .await;
                                    } else if let Some(ref plan) = slow_out.persistence_plan
                                        && let Err(e) = engine
                                            .commit_outbound_delivery(
                                                plan,
                                                receipt.message_id.as_deref(),
                                            )
                                            .await
                                    {
                                        tracing::warn!(error = %e, "failed to commit detached slow reply");
                                    }
                                    if !slow_out.extra_outbounds.is_empty() {
                                        deliver_extra_text_bubbles(
                                            &engine,
                                            &adapter,
                                            slow_out.extra_outbounds,
                                            &source_ids,
                                            retries,
                                            &slow_cancel,
                                        )
                                        .await;
                                    }
                                    if let Some(followup) = slow_out.followup_outbound {
                                        deliver_followup_sticker(
                                            &engine,
                                            &adapter,
                                            followup,
                                            &source_ids,
                                            retries,
                                            &slow_cancel,
                                        )
                                        .await;
                                    }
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

        // Graceful shutdown drain with bounded timeout so in-flight reminders, tasks & MCP servers finish cleanly
        let engine_for_shutdown = Arc::clone(&self.engine);
        let drain_fut = async {
            while active_tasks.join_next().await.is_some() {}
            if let Some(h) = reminder_handle {
                let _ = h.await;
            }
            if let Some(h) = dream_handle {
                let _ = h.await;
            }
            if let Some(h) = embed_handle {
                let _ = h.await;
            }
            if let Some(h) = mcp_reaper_handle {
                let _ = h.await;
            }
            if let Some(h) = sticker_handle {
                let _ = h.await;
            }
            engine_for_shutdown.shutdown_mcp().await;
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

/// Delivers follow-up text bubbles (`#2..N`) for casual multi-bubble replies with realistic
/// human typing pauses, cancellation checks, and Recall TOCTOU checks before each bubble.
async fn deliver_extra_text_bubbles(
    engine: &Arc<SocialEngine>,
    adapter: &Arc<dyn AdapterSeam>,
    bubbles: Vec<OutboundAction>,
    source_event_ids: &[String],
    max_retries: usize,
    cancel: &CancellationToken,
) {
    for action in bubbles {
        if cancel.is_cancelled() {
            return;
        }
        let OutboundAction::Text {
            ref scope,
            ref channel_id,
            ref text,
            typing_delay_ms,
            ..
        } = action
        else {
            continue;
        };
        let pause_ms = typing_delay_ms.unwrap_or(650).clamp(300, 1_500);
        let _ = adapter
            .set_typing(channel_id, Duration::from_millis(pause_ms))
            .await;
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = tokio::time::sleep(Duration::from_millis(pause_ms)) => {}
        }
        if cancel.is_cancelled() || engine.has_any_recalled_event(scope, source_event_ids).await {
            return;
        }
        let sc = scope.clone();
        let ch = channel_id.clone();
        let txt = text.clone();
        let send_action = OutboundAction::Text {
            scope: sc.clone(),
            channel_id: ch.clone(),
            text: txt.clone(),
            reply_to_event_id: None,
            typing_delay_ms: None,
        };
        if let Some(receipt) = deliver_outbound(adapter, send_action, max_retries, cancel).await
            && let Err(e) = engine
                .commit_extra_bubble_delivery(
                    &sc,
                    &ch,
                    &txt,
                    source_event_ids,
                    receipt.message_id.as_deref(),
                )
                .await
        {
            tracing::warn!(error = %e, "failed to commit extra multi-bubble text");
        }
    }
}

/// Delivers a paired follow-up `OutboundAction::Sticker` after an optional natural human pause
/// (`delay_before_ms`, cancellation-guarded so mid-delay Recall aborts cleanly without losing `Text`!)
/// and records it via `commit_sticker_delivery` (without double-counting `SingleActorLoopGuard`).
async fn deliver_followup_sticker(
    engine: &Arc<SocialEngine>,
    adapter: &Arc<dyn AdapterSeam>,
    action: OutboundAction,
    source_event_ids: &[String],
    max_retries: usize,
    cancel: &CancellationToken,
) {
    let OutboundAction::Sticker {
        ref scope,
        ref channel_id,
        ref sticker_scope,
        ref phash,
        ref vibe_label,
        ref reply_to_event_id,
        delay_before_ms,
        ..
    } = action
    else {
        return;
    };
    if let Some(ms) = delay_before_ms
        && ms > 0
    {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = tokio::time::sleep(Duration::from_millis(ms.min(1_500))) => {}
        }
    }
    if cancel.is_cancelled() {
        return;
    }
    let sc = scope.clone();
    let ch = channel_id.clone();
    let st_sc = sticker_scope.clone();
    let ph = phash.clone();
    let vl = vibe_label.clone();
    let rid = reply_to_event_id.clone();
    if let Some(receipt) = deliver_outbound(adapter, action, max_retries, cancel).await
        && let Err(e) = engine
            .commit_sticker_delivery(
                &sc,
                &ch,
                &st_sc,
                &ph,
                vl.as_deref(),
                rid.as_deref(),
                source_event_ids,
                None,
                receipt.message_id.as_deref(),
                receipt.new_platform_ref.as_deref(),
            )
            .await
    {
        tracing::warn!(error = %e, "failed to commit delivered follow-up sticker");
    }
}

/// Delivers an `OutboundAction` with cancellation-aware exponential backoff retries.
/// Returns `Some(SendReceipt)` on success, or `None` if cancelled or delivery permanently failed.
async fn deliver_outbound(
    adapter: &Arc<dyn AdapterSeam>,
    action: OutboundAction,
    max_retries: usize,
    cancel: &CancellationToken,
) -> Option<crate::core::seams::SendReceipt> {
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
        match adapter.send_with_receipt(action.clone()).await {
            Ok(receipt) => return Some(receipt),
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
    live_allow_scopes: Option<&HashSet<String>>,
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
        if live_allow_scopes.is_some_and(|allow| !allow.contains(&rem.scope.to_key())) {
            continue;
        }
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
        let sent_id = sent_res.and_then(|r| r.message_id);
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
            shadow: false,
            live_allow_scopes: None,
            max_concurrent_frames: 16,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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
            shadow: false,
            live_allow_scopes: None,
            max_concurrent_frames: 16,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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

    /// Fast-tier model slow enough that a follow-up can land while the reply is generating.
    struct SlowVoiceLlm {
        prompts: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl LlmSeam for SlowVoiceLlm {
        async fn generate_text(
            &self,
            input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            tokio::select! {
                _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                _ = tokio::time::sleep(Duration::from_millis(150)) => {}
            }
            let transcript: Vec<&str> = input
                .prompt
                .transcript_turns
                .iter()
                .map(|t| t.content.as_str())
                .collect();
            self.prompts.lock().unwrap().push(transcript.join("\n"));
            Ok(GenerateTextOutput {
                text: "好的".into(),
                usage: TokenUsage::default(),
            })
        }
    }

    #[tokio::test]
    async fn rapid_typist_follow_up_mid_generation_still_gets_exactly_one_reply() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let prompts = Arc::new(Mutex::new(Vec::new()));
        // The rules gate replies in a group only when a frame event addresses the bot, so the
        // continuation is answered only if the barged frame's `@mention` was carried over.
        let engine = Arc::new(SocialEngine::new(
            fw,
            store,
            Arc::new(DecisionRouter::new(
                vec![Arc::new(System0RulesProvider::new())],
                Duration::from_millis(200),
            )),
            Arc::new(SlowVoiceLlm {
                prompts: Arc::clone(&prompts),
            }),
            "persona".into(),
        ));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));
        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                group_base: Duration::from_millis(30),
                group_extended: Duration::from_millis(40),
                private_base: Duration::from_millis(30),
                private_extended: Duration::from_millis(40),
                hard_cap: Duration::from_millis(60),
            },
            reminder_poll_interval: None,
            dream_interval: None,
            send_max_retries: 0,
            defer_slow_worker: true,
            shadow: false,
            live_allow_scopes: None,
            max_concurrent_frames: 16,
        };
        let (runtime, handle) = AgentRuntime::new(engine, adapter, cfg);
        let shutdown = CancellationToken::new();
        let rt_task = tokio::spawn(runtime.run(shutdown.clone()));
        let group = ActiveScope::group("test-sim", "g3").unwrap();
        let mk = |id: &str, text: &str, mentions_bot: bool| InboundEvent {
            event_id: id.into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "g3".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some(text.into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };

        handle.ingest(mk("b1", "@martin 问你个事。", true));
        // Past the debounce window: the first frame is dispatched and its reply is generating.
        tokio::time::sleep(Duration::from_millis(90)).await;
        handle.ingest(mk("b2", "周末那家店还开吗。", false));

        tokio::time::sleep(Duration::from_millis(500)).await;
        shutdown.cancel();
        let _ = rt_task.await;

        assert_eq!(
            sent.lock().unwrap().len(),
            1,
            "the barged reply is dropped and the merged turn is answered once"
        );
        let prompts = prompts.lock().unwrap();
        assert_eq!(
            prompts.len(),
            1,
            "only the merged turn completes generation"
        );
        assert!(prompts[0].contains("问你个事") && prompts[0].contains("周末那家店还开吗"));
    }

    /// Counts how many voice generations overlap.
    struct OverlapProbeLlm {
        running: Arc<AtomicU64>,
        peak: Arc<AtomicU64>,
    }

    #[async_trait]
    impl LlmSeam for OverlapProbeLlm {
        async fn generate_text(
            &self,
            _input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            let now_running = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now_running, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(80)).await;
            self.running.fetch_sub(1, Ordering::SeqCst);
            Ok(GenerateTextOutput {
                text: "好的".into(),
                usage: TokenUsage::default(),
            })
        }
    }

    #[tokio::test]
    async fn frame_concurrency_cap_queues_chats_instead_of_stampeding_the_model() {
        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let peak = Arc::new(AtomicU64::new(0));
        let engine = Arc::new(SocialEngine::new(
            fw,
            store,
            Arc::new(DecisionRouter::new(
                vec![Arc::new(System0RulesProvider::new())],
                Duration::from_millis(200),
            )),
            Arc::new(OverlapProbeLlm {
                running: Arc::new(AtomicU64::new(0)),
                peak: Arc::clone(&peak),
            }),
            "persona".into(),
        ));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));
        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                group_base: Duration::from_millis(20),
                group_extended: Duration::from_millis(30),
                private_base: Duration::from_millis(20),
                private_extended: Duration::from_millis(30),
                hard_cap: Duration::from_millis(40),
            },
            reminder_poll_interval: None,
            dream_interval: None,
            send_max_retries: 0,
            defer_slow_worker: true,
            shadow: false,
            live_allow_scopes: None,
            max_concurrent_frames: 2,
        };
        let (runtime, handle) = AgentRuntime::new(engine, adapter, cfg);
        let shutdown = CancellationToken::new();
        let rt_task = tokio::spawn(runtime.run(shutdown.clone()));

        // Five chats all address the bot at the same moment.
        for i in 0..5 {
            let group = ActiveScope::group("test-sim", format!("burst{i}")).unwrap();
            handle.ingest(InboundEvent {
                event_id: format!("q{i}"),
                seq: None,
                ts: now_ms(),
                platform: "test-sim".into(),
                scope: group,
                channel_id: format!("burst{i}"),
                actor_id: "u1".into(),
                actor_name: "老王".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Message,
                text: Some("@martin 在吗？".into()),
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: true,
                attachments: vec![],
                reply_context: None,
                forward_context: None,
                media_group_id: None,
            });
        }

        tokio::time::sleep(Duration::from_millis(700)).await;
        shutdown.cancel();
        let _ = rt_task.await;

        assert_eq!(
            sent.lock().unwrap().len(),
            5,
            "every chat is still answered"
        );
        assert_eq!(
            peak.load(Ordering::SeqCst),
            2,
            "no more than max_concurrent_frames generations may overlap"
        );
    }

    #[tokio::test]
    async fn recalling_non_primary_burst_event_cancels_detached_slow_worker() {
        struct AlwaysDelegateSlow;
        #[async_trait]
        impl DecisionSeam for AlwaysDelegateSlow {
            fn provider_id(&self) -> &str {
                "always-slow"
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
                _input: DecisionEvalInput,
            ) -> Result<DecisionEvalOutput, SeamError> {
                let mut probs = HashMap::new();
                probs.insert("DELEGATE_TASK".into(), 0.96);
                probs.insert("IGNORE".into(), 0.04);
                let mut answers = HashMap::new();
                answers.insert(
                    "gate_action".into(),
                    DecisionAnswer::Choice {
                        status: AnswerStatus::Ok,
                        choice: "DELEGATE_TASK".into(),
                        raw_probabilities: probs.clone(),
                        calibrated_probabilities: probs,
                        entropy: 0.1,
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

        struct CancellableSlowLlm;
        #[async_trait]
        impl LlmSeam for CancellableSlowLlm {
            async fn generate_text(
                &self,
                input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                tokio::select! {
                    _ = input.cancel.cancelled() => Err(SeamError::Cancelled),
                    _ = tokio::time::sleep(Duration::from_millis(300)) => Ok(GenerateTextOutput {
                        text: r#"{"conclusion":"不该发出的慢脑结果","exact_anchors":[]}"#.into(),
                        usage: TokenUsage::default(),
                    }),
                }
            }
        }

        let dir = tempdir().unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone()).unwrap());
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(AlwaysDelegateSlow)],
            Duration::from_millis(200),
        ));
        let engine = Arc::new(SocialEngine::new(
            fw,
            Arc::clone(&store),
            router,
            Arc::new(CancellableSlowLlm),
            "persona".into(),
        ));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));
        let group = ActiveScope::group("test-sim", "burst-rec").unwrap();
        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                group_base: Duration::from_millis(25),
                group_extended: Duration::from_millis(35),
                private_base: Duration::from_millis(25),
                private_extended: Duration::from_millis(35),
                hard_cap: Duration::from_millis(50),
            },
            reminder_poll_interval: None,
            dream_interval: None,
            send_max_retries: 1,
            defer_slow_worker: true,
            shadow: false,
            live_allow_scopes: None,
            max_concurrent_frames: 4,
        };

        let (runtime, handle) = AgentRuntime::new(engine, adapter, cfg);
        let shutdown = CancellationToken::new();
        let rt_task = tokio::spawn(runtime.run(shutdown.clone()));

        // Burst `[e1, e2]`: `e2` carries `@martin` and becomes `primary_event_id`, while `e1`
        // contributed sensitive context into `slow_goal`!
        handle.ingest(InboundEvent {
            event_id: "e1".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "burst-rec".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("这是我要撤回的敏感背景信息".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        });
        handle.ingest(InboundEvent {
            event_id: "e2".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group.clone(),
            channel_id: "burst-rec".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("@martin 帮我调研一下这个。".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        });

        // Wait for debounce to flush and detached slow task to start running, then recall NON-PRIMARY `e1`!
        tokio::time::sleep(Duration::from_millis(120)).await;
        handle.ingest(InboundEvent {
            event_id: "rec-e1".into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: group,
            channel_id: "burst-rec".into(),
            actor_id: "u1".into(),
            actor_name: "老王".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Recall,
            text: None,
            reply_to_event_id: None,
            target_event_id: Some("e1".into()),
            mentions_bot: false,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        });

        tokio::time::sleep(Duration::from_millis(320)).await;
        shutdown.cancel();
        let _ = rt_task.await;

        assert!(
            sent.lock().unwrap().is_empty(),
            "recalling non-primary burst event e1 MUST cancel the detached slow task and send nothing!"
        );
    }
}
