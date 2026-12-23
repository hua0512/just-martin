//! Unified V1 `AgentRuntime` orchestrating:
//! - `AdapterSeam` (inbound push + outbound send with retry, typing indicators, and post-send `event_id` persistence);
//! - `ChannelScheduler` (per-scope adaptive debounce, safe barge-in, authorized instant recall scrubbing);
//! - `SocialEngine` fast-path + truly decoupled background `SlowWorker` tasks (race-free recall cancellation);
//! - Sanitized periodic `worker_tasks(SCHEDULED)` reminder poller, offline `DreamingRunner` daemon,
//!   and graceful shutdown task draining.

mod followup;
pub mod streaming_edit;
#[cfg(test)]
mod unprompted_tests;
pub mod wakeup;

use crate::cognition::{DispatchOptions, SocialEngine};
use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{
    ActiveScope, InboundEvent, InboundEventKind, OutboundAction, RoomTempoTag, TrustTier,
};
use crate::harness::firewall::ScopeFirewall;
use crate::harness::scheduler::{ChannelScheduler, DebounceConfig, ScheduledFrame};
use crate::memory::embedding::EmbeddingIndexer;
use crate::memory::store::{ReplyLookup, ScopedMemoryStore};
use crate::persona::{
    MAX_BUBBLE_PAUSE_MS, MIN_BUBBLE_PAUSE_MS, MIN_PROACTIVE_COOLDOWN_SECS, MIN_PROACTIVE_IDLE_SECS,
    ProactiveMode,
};
use async_trait::async_trait;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
pub struct ProactiveConfig {
    /// Global opt-in default for low-frequency proactive check-ins (`false` by default;
    /// individual scopes can opt in or opt out via `proactiveEnabled` in their mask JSON).
    pub enabled: bool,
    /// Polling cadence for checking idle candidate scopes (`None` disables the poller completely).
    pub poll_interval: Option<Duration>,
    /// Minimum silence duration since the last human message before a check-in is considered (default 6h).
    pub min_idle_secs: u64,
    /// Maximum silence duration (avoid necroing dead/abandoned chats, default 72h).
    pub max_idle_secs: u64,
    /// Minimum cooldown between proactive check-ins in the same scope (default 24h).
    pub cooldown_secs: u64,
    /// Quiet-hours start hour in scope local timezone (`0..24`, default 23).
    pub quiet_start_hour: u8,
    /// Quiet-hours end hour in scope local timezone (`0..24`, default 9).
    pub quiet_end_hour: u8,
}

/// Scopes looked at per tick, and how many of those may cost a Stage 1 call.
const MAX_PROACTIVE_CANDIDATES: usize = 256;
const MAX_PROACTIVE_EVALUATIONS: usize = 8;

impl ProactiveConfig {
    /// These settings with a scope's own `initiativePolicy.proactive` values on top.
    pub(crate) fn for_scope(&self, policy: &crate::persona::ProactivePolicy) -> Self {
        Self {
            enabled: policy.enabled.unwrap_or(self.enabled),
            poll_interval: self.poll_interval,
            min_idle_secs: policy.min_idle_secs.unwrap_or(self.min_idle_secs),
            max_idle_secs: self.max_idle_secs,
            cooldown_secs: policy.cooldown_secs.unwrap_or(self.cooldown_secs),
            quiet_start_hour: policy.quiet_start_hour.unwrap_or(self.quiet_start_hour),
            quiet_end_hour: policy.quiet_end_hour.unwrap_or(self.quiet_end_hour),
        }
    }
}

impl Default for ProactiveConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            poll_interval: Some(Duration::from_secs(600)),
            min_idle_secs: 6 * 3_600,
            max_idle_secs: 72 * 3_600,
            cooldown_secs: 24 * 3_600,
            quiet_start_hour: 23,
            quiet_end_hour: 9,
        }
    }
}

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
    /// Controlled low-frequency proactive engagement configuration (RFC-0001 §4/§9).
    pub proactive: ProactiveConfig,
    /// Optional progressive streaming `editMessage` (`600ms` debounce) for long `private/*` DMs
    /// on Telegram and Discord (strictly disabled on QQ and ALL `group/*` scopes, RFC-0005 §6.3).
    pub dm_streaming_edit: bool,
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
            proactive: ProactiveConfig::default(),
            dm_streaming_edit: false,
        }
    }
}

struct ActiveSlowRun {
    task_id: String,
    scope_key: String,
    requester_id: String,
    handle: martin_agent::RunHandle,
    cancel: CancellationToken,
    tracked_source_ids: Arc<Mutex<Vec<String>>>,
    registered_keys: Mutex<Vec<(String, String)>>,
}

pub(crate) struct ActiveSlowEntry {
    requester_id: String,
    requester_tier: TrustTier,
    cancel: CancellationToken,
    run: Arc<ActiveSlowRun>,
}

pub(crate) type ActiveSlowMap = Arc<Mutex<HashMap<(String, String), ActiveSlowEntry>>>;

/// Registers a running slow/resumed task into `ActiveSlowMap` and returns an RAII guard that
/// unregisters all keys on drop (ensuring mid-flight `Recall` cancels immediately).
#[allow(clippy::too_many_arguments)]
pub(crate) fn register_active_slow_run(
    map: &ActiveSlowMap,
    task_id: String,
    scope_key: String,
    requester_id: String,
    requester_tier: TrustTier,
    source_event_ids: Vec<String>,
    handle: martin_agent::RunHandle,
    cancel: CancellationToken,
) -> SlowCancelMapGuard {
    let keys: Vec<(String, String)> = source_event_ids
        .iter()
        .map(|eid| (scope_key.clone(), eid.clone()))
        .collect();
    let run = Arc::new(ActiveSlowRun {
        task_id,
        scope_key,
        requester_id: requester_id.clone(),
        handle,
        cancel: cancel.clone(),
        tracked_source_ids: Arc::new(Mutex::new(source_event_ids)),
        registered_keys: Mutex::new(keys.clone()),
    });
    {
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        for key in keys {
            guard.insert(
                key,
                ActiveSlowEntry {
                    requester_id: requester_id.clone(),
                    requester_tier,
                    cancel: cancel.clone(),
                    run: Arc::clone(&run),
                },
            );
        }
    }
    SlowCancelMapGuard {
        map: Arc::clone(map),
        run,
    }
}

/// RAII guard keeping active in-flight frame scopes tracked so background proactive check-ins
/// never interleave with live inbound conversation handling.
struct InFlightScopeGuard {
    map: Arc<Mutex<HashMap<String, usize>>>,
    scope_key: String,
}

impl InFlightScopeGuard {
    fn enter(map: Arc<Mutex<HashMap<String, usize>>>, scope_key: String) -> Self {
        {
            let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
            *guard.entry(scope_key.clone()).or_insert(0) += 1;
        }
        Self { map, scope_key }
    }
}

impl Drop for InFlightScopeGuard {
    fn drop(&mut self) {
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cnt) = guard.get_mut(&self.scope_key) {
            if *cnt <= 1 {
                guard.remove(&self.scope_key);
            } else {
                *cnt -= 1;
            }
        }
    }
}

/// RAII guard keeping slow-task recall cancellation keys registered across the ENTIRE
/// detached slow lifecycle (worker execution, voice folding, text delivery, extra bubbles,
/// and delayed follow-up sticker delivery) so a Recall during delivery/delay always cancels!
pub(crate) struct SlowCancelMapGuard {
    map: ActiveSlowMap,
    run: Arc<ActiveSlowRun>,
}

impl Drop for SlowCancelMapGuard {
    fn drop(&mut self) {
        let keys = self
            .run
            .registered_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        for key in &keys {
            guard.remove(key);
        }
    }
}

/// Platform adapter capable of driving its own live inbound transport loop
/// (Telegram long-polling, OneBot v11 WebSocket, Discord Gateway v10, or custom adapters).
#[async_trait]
pub trait LiveAdapter: AdapterSeam {
    async fn run_ingress(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) -> Result<(), SeamError>;
}

#[async_trait]
impl LiveAdapter for crate::adapters::telegram::TelegramAdapter {
    async fn run_ingress(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) -> Result<(), SeamError> {
        self.run_polling_loop(handle, shutdown).await;
        Ok(())
    }
}

#[async_trait]
impl LiveAdapter for crate::adapters::onebot_v11::OneBotV11Adapter {
    async fn run_ingress(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) -> Result<(), SeamError> {
        self.run_ws_loop(handle, shutdown).await
    }
}

#[async_trait]
impl LiveAdapter for crate::adapters::discord::DiscordAdapter {
    async fn run_ingress(
        self: Arc<Self>,
        handle: RuntimeHandle,
        shutdown: CancellationToken,
    ) -> Result<(), SeamError> {
        self.run_gateway_loop(handle, shutdown).await;
        Ok(())
    }
}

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

    /// Resolves `(scope, actor_id)` for a persisted event by `(platform, channel_id, event_id)`
    /// off the Tokio async worker (used by Discord DM `MESSAGE_DELETE` after restarts).
    pub async fn lookup_event_scope_and_actor(
        &self,
        platform: String,
        channel_id: String,
        event_id: String,
    ) -> Option<(ActiveScope, String)> {
        let mem = Arc::clone(&self.memory);
        tokio::task::spawn_blocking(move || {
            mem.lookup_event_scope_and_actor(&platform, &channel_id, &event_id)
        })
        .await
        .ok()
        .and_then(Result::ok)
        .flatten()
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

    /// Attempts to steer a currently running detached `SlowWorker` in `ev.scope` started by the
    /// same `>= Member` speaker (`ev.actor_id`). Returns `true` if steered (and atomically binds
    /// `ev.event_id` into `active_slow_cancels` + SQLite `events` + `worker_task_sources` so
    /// recalling either original OR steered message cancels & redacts cleanly!).
    pub fn try_steer_active_slow(&self, ev: &InboundEvent) -> bool {
        if ev.kind != InboundEventKind::Message || ev.is_automatic_forward() {
            return false;
        }
        let Some(raw_text) = ev.text.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        if crate::cognition::slash::parse_slash_command(raw_text).is_some() {
            return false;
        }
        let eff_tier = self.resolve_effective_tier(ev);
        if eff_tier < TrustTier::Member {
            return false;
        }

        let scope_key = ev.scope.to_key();
        let matched_run = {
            let mut map = self
                .active_slow_cancels
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let found = map
                .values()
                .find(|entry| {
                    entry.run.scope_key == scope_key
                        && entry.run.requester_id == ev.actor_id
                        && !entry.run.cancel.is_cancelled()
                })
                .map(|entry| Arc::clone(&entry.run));
            if let Some(ref run) = found {
                let steer_key = (scope_key.clone(), ev.event_id.clone());
                map.insert(
                    steer_key.clone(),
                    ActiveSlowEntry {
                        requester_id: ev.actor_id.clone(),
                        requester_tier: eff_tier,
                        cancel: run.cancel.clone(),
                        run: Arc::clone(run),
                    },
                );
                {
                    let mut ids = run
                        .tracked_source_ids
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if !ids.iter().any(|id| id == &ev.event_id) {
                        ids.push(ev.event_id.clone());
                    }
                }
                {
                    let mut keys = run
                        .registered_keys
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if !keys.iter().any(|k| k == &steer_key) {
                        keys.push(steer_key);
                    }
                }
            }
            found
        };

        let Some(run) = matched_run else {
            return false;
        };

        // Enqueue duplex steering message into `martin_agent::RunHandle` (picked up before the next
        // LLM step inside `AgentLoopRunner`).
        let steer_msg = format!(
            "<live_followup_steering actor=\"{}\">\n{}\n</live_followup_steering>",
            crate::harness::firewall::escape_xml_text(&ev.actor_id),
            crate::harness::firewall::escape_xml_text(raw_text)
        );
        run.handle
            .steer(martin_ai::ModelMessage::user_text(steer_msg));

        // Persist the steering inbound message AND bind `ev.event_id` to `worker_task_sources` off
        // the async worker so recalling either the original or steering message redacts cleanly.
        let mem = Arc::clone(&self.memory);
        let mut norm_ev = ev.clone();
        norm_ev.trust_tier = eff_tier;
        if norm_ev.ts <= 0 {
            norm_ev.ts = now_ms();
        }
        let task_id = run.task_id.clone();
        let ev_id = norm_ev.event_id.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = mem.append_inbound_event(&norm_ev, 0.5) {
                tracing::debug!(error = %e, event_id = %ev_id, "failed to persist steered inbound event");
            }
            if let Err(e) = mem.append_worker_task_source_event(&task_id, &ev_id) {
                tracing::debug!(error = %e, task_id = %task_id, event_id = %ev_id, "failed to bind steered event to worker_task_sources");
            }
        });
        true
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
        } else if self.try_steer_active_slow(&ev) {
            return;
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

/// Main Agent Runtime tying one or more `AdapterSeam`s (`AdapterRegistry`) + `ChannelScheduler` +
/// `SocialEngine` + unified `WakeupBus` daemons together inside a single Rust process.
pub struct AgentRuntime {
    engine: Arc<SocialEngine>,
    adapters: crate::adapters::AdapterRegistry,
    scheduler: ChannelScheduler,
    rx: mpsc::UnboundedReceiver<ScheduledFrame>,
    active_slow_cancels: ActiveSlowMap,
    live_allow_scopes: Arc<std::sync::RwLock<Option<HashSet<String>>>>,
    cfg: RuntimeConfig,
}

impl AgentRuntime {
    pub fn new(
        engine: Arc<SocialEngine>,
        adapter: Arc<dyn AdapterSeam>,
        cfg: RuntimeConfig,
    ) -> (Self, RuntimeHandle) {
        Self::new_multi(engine, vec![adapter], cfg)
    }

    /// Creates a unified multi-adapter `AgentRuntime` powering `just-martin serve --all` inside
    /// one process sharing `AdapterRegistry`, `ChannelScheduler`, SQLite WAL, `WakeupBus`, and
    /// `SocialEngine` while keeping every platform's `ActiveScope` 100% isolated.
    pub fn new_multi(
        engine: Arc<SocialEngine>,
        adapters_list: Vec<Arc<dyn AdapterSeam>>,
        cfg: RuntimeConfig,
    ) -> (Self, RuntimeHandle) {
        for ad in adapters_list {
            engine.attach_adapter(ad);
        }
        let adapters = engine.adapter_registry().clone();
        let (scheduler, rx) = ChannelScheduler::new(cfg.debounce.clone(), engine.firewall.clone());
        let active_slow_cancels: ActiveSlowMap = Arc::new(Mutex::new(HashMap::new()));
        let live_allow_scopes = Arc::new(std::sync::RwLock::new(cfg.live_allow_scopes.clone()));
        let handle = RuntimeHandle {
            scheduler: scheduler.clone(),
            firewall: engine.firewall.clone(),
            memory: Arc::clone(&engine.memory),
            stickers: engine.sticker_engine(),
            active_slow_cancels: Arc::clone(&active_slow_cancels),
        };
        let runtime = Self {
            engine,
            adapters,
            scheduler,
            rx,
            active_slow_cancels,
            live_allow_scopes,
            cfg,
        };
        (runtime, handle)
    }

    /// Returns a hot-reloadable handle to the live-speaking scope allowlist.
    pub fn live_allow_scopes_handle(&self) -> Arc<std::sync::RwLock<Option<HashSet<String>>>> {
        Arc::clone(&self.live_allow_scopes)
    }

    /// Runs the event dispatch loop alongside optional background reminder and Dreaming daemons,
    /// draining active tasks gracefully on `shutdown` before exiting.
    pub async fn run(mut self, shutdown: CancellationToken) {
        // 1. Unified `WakeupBus` Poller (`wakeup_jobs`: ApprovalResume, AgentWorkflow, InboundWebhook,
        // Track scopes with active inbound frames so proactive check-ins never collide with live turns.
        let in_flight_scopes: Arc<Mutex<HashMap<String, usize>>> =
            Arc::new(Mutex::new(HashMap::new()));

        // 1. Unified Durable `WakeupBus` Driver (`wakeup_jobs`: ApprovalResume, AgentWorkflow,
        //    InboundWebhook, ReminderText, ProactiveCheckin, OfflineMaintenance) + legacy
        //    `worker_tasks` reminders. Replaces separate reminder/proactive/dreaming pollers!
        //    A shadow runtime stays silent for chat deliveries while still allowing offline dreaming.
        let reminder_interval = self.cfg.reminder_poll_interval.filter(|_| !self.cfg.shadow);
        let dream_interval = self.cfg.dream_interval.filter(|p| !p.is_zero());
        let proactive_interval = self
            .cfg
            .proactive
            .poll_interval
            .filter(|p| !p.is_zero() && !self.cfg.shadow);
        let unified_tick_period = [reminder_interval, dream_interval, proactive_interval]
            .into_iter()
            .flatten()
            .min();
        let wakeup_bus_handle = unified_tick_period.map(|base_period| {
            let engine = Arc::clone(&self.engine);
            let adapters_reg = self.adapters.clone();
            let active_slow = Arc::clone(&self.active_slow_cancels);
            let cancel = shutdown.clone();
            let retries = self.cfg.send_max_retries;
            let live_allow = Arc::clone(&self.live_allow_scopes);
            let proactive_cfg = self.cfg.proactive.clone();
            let in_flight = Arc::clone(&in_flight_scopes);
            let shadow = self.cfg.shadow;
            let run_reminders = reminder_interval.is_some();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(base_period);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                let mut next_dream_at = dream_interval.map(|p| now_ms() + p.as_millis() as i64);
                let mut next_proactive_at =
                    proactive_interval.map(|p| now_ms() + p.as_millis() as i64);
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = ticker.tick() => {
                            let now = now_ms();
                            // Enqueue durable `OfflineMaintenance` wakeup job when dreaming cadence elapses.
                            if let (Some(period), Some(due_at)) = (dream_interval, next_dream_at)
                                && now >= due_at
                            {
                                next_dream_at = Some(now + period.as_millis() as i64);
                                let mem_d = Arc::clone(&engine.memory);
                                let _ = tokio::task::spawn_blocking(move || {
                                    let existing = mem_d
                                        .list_wakeup_jobs(
                                            None,
                                            Some(crate::memory::store::WakeupJobKind::OfflineMaintenance),
                                            Some("SCHEDULED"),
                                            1,
                                        )
                                        .unwrap_or_default();
                                    if existing.is_empty()
                                        && let Err(e) = mem_d.insert_wakeup_job(
                                            &crate::memory::store::NewWakeupJob {
                                                kind: crate::memory::store::WakeupJobKind::OfflineMaintenance,
                                                scope: "self".to_string(),
                                                channel_id: "maintenance".to_string(),
                                                requester_id: "system".to_string(),
                                                effective_tier: TrustTier::Owner,
                                                schedule_kind: "once".to_string(),
                                                cron_expr: None,
                                                tz_spec: "UTC+00:00".to_string(),
                                                run_at: now,
                                                payload_json: "{}".to_string(),
                                                source_event_ids: Vec::new(),
                                                deliver_if_changed: false,
                                                max_fires: 1,
                                            },
                                            now,
                                        )
                                    {
                                        tracing::warn!(error = %e, "failed to enqueue OfflineMaintenance wakeup job");
                                    }
                                })
                                .await;
                            }
                            // Enqueue durable `ProactiveCheckin` wakeup job when proactive cadence elapses.
                            if let (Some(period), Some(due_at)) = (proactive_interval, next_proactive_at)
                                && now >= due_at
                            {
                                next_proactive_at = Some(now + period.as_millis() as i64);
                                let mem_p = Arc::clone(&engine.memory);
                                let _ = tokio::task::spawn_blocking(move || {
                                    let existing = mem_p
                                        .list_wakeup_jobs(
                                            None,
                                            Some(crate::memory::store::WakeupJobKind::ProactiveCheckin),
                                            Some("SCHEDULED"),
                                            1,
                                        )
                                        .unwrap_or_default();
                                    if existing.is_empty()
                                        && let Err(e) = mem_p.insert_wakeup_job(
                                            &crate::memory::store::NewWakeupJob {
                                                kind: crate::memory::store::WakeupJobKind::ProactiveCheckin,
                                                scope: "self".to_string(),
                                                channel_id: "proactive".to_string(),
                                                requester_id: "system".to_string(),
                                                effective_tier: TrustTier::Trusted,
                                                schedule_kind: "once".to_string(),
                                                cron_expr: None,
                                                tz_spec: "UTC+00:00".to_string(),
                                                run_at: now,
                                                payload_json: "{}".to_string(),
                                                source_event_ids: Vec::new(),
                                                deliver_if_changed: false,
                                                max_fires: 1,
                                            },
                                            now,
                                        )
                                    {
                                        tracing::warn!(error = %e, "failed to enqueue ProactiveCheckin wakeup job");
                                    }
                                })
                                .await;
                            }

                            let allow_snap = live_allow
                                .read()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            let empty_allow = HashSet::new();
                            let effective_allow = if shadow {
                                Some(&empty_allow)
                            } else {
                                allow_snap.as_ref()
                            };
                            let ctx = wakeup::WakeupDispatchCtx {
                                adapters: engine.adapter_registry(),
                                active_slow: &active_slow,
                                max_retries: retries,
                                live_allow_scopes: effective_allow,
                                proactive: &proactive_cfg,
                                in_flight_scopes: &in_flight,
                            };
                            if let Err(e) = wakeup::process_due_wakeup_jobs_with_ctx(&engine, &ctx, &cancel).await {
                                tracing::warn!(error = %e, "wakeup_bus tick failed");
                            }
                            if run_reminders {
                                for plat in adapters_reg.platforms() {
                                    if plat == "webui" {
                                        continue;
                                    }
                                    if let Some(ad) = adapters_reg.get(&plat)
                                        && let Err(e) = dispatch_due_reminders(
                                            &engine,
                                            &ad,
                                            retries,
                                            allow_snap.as_ref(),
                                            &cancel,
                                        )
                                        .await
                                    {
                                        tracing::warn!(platform = %plat, error = %e, "reminder poll tick failed");
                                    }
                                }
                                if let Err(e) = dispatch_due_webui_reminders(
                                    &engine,
                                    allow_snap.as_ref(),
                                )
                                .await
                                {
                                    tracing::warn!(error = %e, "webui reminder poll tick failed");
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
            let Some(adapter) = self
                .adapters
                .get_or_default(scheduled.frame.scope.platform())
            else {
                tracing::warn!(
                    scope = %scheduled.frame.scope,
                    platform = %scheduled.frame.scope.platform(),
                    "no registered adapter for frame platform; skipping dispatch"
                );
                continue;
            };
            let scheduler = self.scheduler.clone();
            let slow_map = Arc::clone(&self.active_slow_cancels);
            let in_flight_ref = Arc::clone(&in_flight_scopes);
            let defer_slow = self.cfg.defer_slow_worker;
            let dm_streaming_edit = self.cfg.dm_streaming_edit;
            let scope_allowed_live = self
                .live_allow_scopes
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_none_or(|allow| allow.contains(&scheduled.frame.scope.to_key()));
            let shadow = self.cfg.shadow || !scope_allowed_live;
            let retries = self.cfg.send_max_retries;
            let global_shutdown = shutdown.clone();
            let frame_slots = Arc::clone(&frame_slots);

            active_tasks.spawn(async move {
                let _in_flight_guard =
                    InFlightScopeGuard::enter(in_flight_ref, scheduled.frame.scope.to_key());
                let turn_started = std::time::Instant::now();
                // Backpressure: wait for a pipeline slot. The frame stays registered as in-flight
                // while it waits, so its chat keeps buffering (and barge-in still works) instead
                // of queueing more frames behind it.
                let mut frame_permit = if scheduled.is_recall_only() {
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
                // Optional progressive `editMessage` (`600ms` debounce) ONLY for `private/*` DMs on
                // Telegram/Discord when `dm_streaming_edit = true` (strictly disabled on QQ/groups).
                let mut streaming_session_handle: Option<
                    tokio::task::JoinHandle<streaming_edit::DmStreamingEditSession>,
                > = None;
                // A persona that holds replies back must not show a live draft in the meantime.
                let may_hold_reply = engine
                    .persona_snapshot()
                    .effective_rhythm_policy(&scheduled.frame.scope)
                    .may_delay_replies();
                let res = if dm_streaming_edit
                    && !shadow
                    && !may_hold_reply
                    && streaming_edit::is_streaming_edit_allowed(
                        &scheduled.frame.scope,
                        adapter.as_ref(),
                    )
                    && let Ok(sess_base) = streaming_edit::DmStreamingEditSession::try_new_default(
                        scheduled.frame.scope.clone(),
                        scheduled.frame.channel_id.clone(),
                        None,
                        Arc::clone(&adapter),
                    )
                {
                    let persona_snap = engine.persona_snapshot();
                    let forbidden = persona_snap
                        .load_scope_config(&scheduled.frame.scope)
                        .forbidden_terms;
                    let mut sess = sess_base
                        .with_forbidden_terms(forbidden)
                        .with_persona_guard(persona_snap, engine.forbidden_canaries.clone());
                    let (delta_tx, mut delta_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                    let stream_cancel = child_cancel.clone();
                    streaming_session_handle = Some(tokio::spawn(async move {
                        while let Some(chunk) = delta_rx.recv().await {
                            if stream_cancel.is_cancelled() {
                                break;
                            }
                            let _ = sess.push_delta(&chunk).await;
                        }
                        sess
                    }));
                    crate::cognition::voice::with_voice_stream_tx(
                        delta_tx,
                        engine.handle_frame_dispatch(
                            &scheduled.frame,
                            DispatchOptions::live(defer_slow).with_shadow(shadow),
                            child_cancel.clone(),
                        ),
                    )
                    .await
                } else {
                    engine
                        .handle_frame_dispatch(
                            &scheduled.frame,
                            DispatchOptions::live(defer_slow).with_shadow(shadow),
                            child_cancel.clone(),
                        )
                        .await
                };
                let mut streaming_session = match streaming_session_handle {
                    Some(h) => h.await.ok(),
                    None => None,
                };

                let outcome = match res {
                    Ok(o) => o,
                    Err(e) => {
                        forward_cancel.abort();
                        if let Some(ref mut sess) = streaming_session
                            && sess.message_id().is_some()
                        {
                            // Overwrite any interim draft bubble on cancellation, recall, or LLM
                            // error so half-streamed unaudited text never lingers in chat.
                            let _ = sess.finish_with_audited_text("...").await;
                        }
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

                // Opt-in persona pacing (`rhythmPolicy`). The chat stays in-flight, so a message from
                // the same speaker still cancels the draft, but other chats get the pipeline slot back.
                let mut recalled_while_waiting = false;
                let reply_delay = engine.reply_delay(&scheduled.frame.scope, &outcome, now_ms());
                if !reply_delay.is_zero() {
                    drop(frame_permit.take());
                    tokio::select! {
                        _ = child_cancel.cancelled() => {}
                        _ = tokio::time::sleep(reply_delay) => {}
                    }
                    let source_ids = outcome
                        .persistence_plan
                        .as_ref()
                        .map(|p| p.source_event_ids.as_slice())
                        .unwrap_or(&[]);
                    recalled_while_waiting = engine
                        .has_any_recalled_event(&scheduled.frame.scope, source_ids)
                        .await;
                }

                // Deliver immediate outbound action and persist real platform `sent_id` on success.
                // `child_cancel` stays wired to `scheduled.cancel` + `global_shutdown` so retry sleeps abort immediately!
                // `try_begin_delivery` settles the barge-in vs. delivery race: if a follow-up already
                // cancelled this frame, its events ride in the next frame and must not be answered here.
                if !child_cancel.is_cancelled()
                    && !recalled_while_waiting
                    && let Some(mut action) = outcome.outbound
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
                    apply_dynamic_quote_policy(&engine, &scheduler, &mut action).await;
                    let delivered_kind = match &action {
                        OutboundAction::Text { .. } => "text",
                        OutboundAction::Reaction { .. } => "reaction",
                        OutboundAction::Sticker { .. } => "sticker",
                        OutboundAction::Poke { .. } => "poke",
                        OutboundAction::Image { .. } => "image",
                        OutboundAction::File { .. } => "file",
                        OutboundAction::Voice { .. } => "voice",
                    };
                    let delivered_receipt = if let (
                        Some(sess),
                        OutboundAction::Text { text, .. },
                    ) = (streaming_session.as_mut(), &action)
                        && sess.message_id().is_some()
                    {
                        sess.finish_with_audited_text(text)
                            .await
                            .ok()
                            .map(|mid| crate::core::seams::SendReceipt {
                                message_id: mid,
                                new_platform_ref: None,
                                new_media_kind: None,
                            })
                    } else {
                        if let Some(ref mut sess) = streaming_session
                            && sess.message_id().is_some()
                        {
                            // Final action resolved to non-Text (e.g. Sticker/Reaction/Media):
                            // overwrite any published interim draft bubble cleanly!
                            let _ = sess.finish_with_audited_text("...").await;
                        }
                        deliver_outbound(&adapter, action, retries, &child_cancel).await
                    };
                    if let Some(receipt) = delivered_receipt {
                        engine.event_bus().emit(martin_agent::AgentEvent::OutboundDelivered {
                            run_id: scheduled.frame.frame_id.clone(),
                            scope: scheduled.frame.scope.clone(),
                            kind: delivered_kind.to_string(),
                            message_id: receipt.message_id.clone(),
                        });
                        tracing::info!(
                            frame_id = %scheduled.frame.frame_id,
                            gate = ?outcome.gate_action,
                            post_debounce_ms = turn_started.elapsed().as_millis() as u64,
                            persona_delay_ms = reply_delay.as_millis() as u64,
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
                                    receipt.new_media_kind.as_deref(),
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
                } else if let Some(ref mut sess) = streaming_session
                    && sess.message_id().is_some()
                {
                    // If System 0 outbound audit blocked the final reply or barge-in aborted delivery
                    // after an interim draft appeared, overwrite the draft safely so unaudited text never lingers.
                    let _ = sess.finish_with_audited_text("...").await;
                }
                forward_cancel.abort();
                // Slow-brain work has its own global limit and must not hold a fast-path slot.
                drop(frame_permit);

                if let Some(mut pending) = outcome.pending_slow_task {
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
                    let slow_controller = martin_agent::RunController::new(slow_cancel.clone());
                    let tracked_source_ids = Arc::new(Mutex::new(source_ids.clone()));
                    pending.live_source_event_ids = Some(Arc::clone(&tracked_source_ids));
                    let active_run = Arc::new(ActiveSlowRun {
                        task_id: pending.task_input.task_id.clone(),
                        scope_key: scope_key.clone(),
                        requester_id: pending.primary_actor_id.clone(),
                        handle: slow_controller.handle(),
                        cancel: slow_cancel.clone(),
                        tracked_source_ids,
                        registered_keys: Mutex::new(slow_keys),
                    });
                    {
                        let mut guard = slow_map.lock().unwrap_or_else(|e| e.into_inner());
                        for (eid, author_id) in &source_authors {
                            guard.insert(
                                (scope_key.clone(), eid.clone()),
                                ActiveSlowEntry {
                                    requester_id: author_id.clone(),
                                    requester_tier: pending.primary_tier,
                                    cancel: slow_cancel.clone(),
                                    run: Arc::clone(&active_run),
                                },
                            );
                        }
                    }
                    // Keep all initial + dynamically steered keys active across worker execution
                    // AND delivery/follow-up delays!
                    let _slow_cancel_guard = SlowCancelMapGuard {
                        map: Arc::clone(&slow_map),
                        run: Arc::clone(&active_run),
                    };

                    let was_frame_cancelled = scheduled.cancel.is_cancelled();
                    let slow_frame_id = scheduled.frame.frame_id.clone();
                    drop(scheduled);

                    let recalled_before_start = if was_frame_cancelled || slow_cancel.is_cancelled()
                    {
                        true
                    } else {
                        let mem_chk = Arc::clone(&engine.memory);
                        let sc = pending.scope.clone();
                        let ids = active_run
                            .tracked_source_ids
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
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
                        return;
                    }

                    let slow_scope = pending.scope.clone();
                    let _ = adapter
                        .set_typing(&channel_id, Duration::from_secs(5))
                        .await;
                    let slow_res = engine
                        .execute_pending_slow_task_with_controller(pending, slow_controller)
                        .await;

                    match slow_res {
                        Ok(mut slow_out) => {
                            let all_source_ids = active_run
                                .tracked_source_ids
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            if let Some(ref mut plan) = slow_out.persistence_plan {
                                for sid in &all_source_ids {
                                    if !plan.source_event_ids.iter().any(|x| x == sid) {
                                        plan.source_event_ids.push(sid.clone());
                                    }
                                }
                            }
                            if !slow_cancel.is_cancelled()
                                && let Some(mut action) = slow_out.outbound
                            {
                                // Unconditional final recall check across ALL contributing burst
                                // AND dynamically steered events prior to sending!
                                let recalled_now = engine
                                    .has_any_recalled_event(&slow_scope, &all_source_ids)
                                    .await;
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
                                if !recalled_now {
                                    apply_dynamic_quote_policy(&engine, &scheduler, &mut action)
                                        .await;
                                }
                                if !recalled_now
                                    && let Some(receipt) = deliver_outbound(
                                        &adapter,
                                        action,
                                        retries,
                                        &slow_cancel,
                                    )
                                    .await
                                {
                                    tracing::info!(
                                        frame_id = %slow_frame_id,
                                        gate = ?slow_out.gate_action,
                                        post_debounce_ms = turn_started.elapsed().as_millis() as u64,
                                        queued_ms,
                                        detached_slow = true,
                                        "turn_delivered"
                                    );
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
                                                &all_source_ids,
                                                slow_out.persistence_plan.as_ref(),
                                                receipt.message_id.as_deref(),
                                                receipt.new_platform_ref.as_deref(),
                                                receipt.new_media_kind.as_deref(),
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
                                            &all_source_ids,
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
                                            &all_source_ids,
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
            if let Some(h) = wakeup_bus_handle {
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
            engine_for_shutdown
                .shutdown_all(SHUTDOWN_DRAIN_TIMEOUT)
                .await;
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

/// Evaluates at most one eligible idle scope per tick for a controlled low-frequency proactive
/// check-in, respecting each scope's `initiativePolicy.proactive`, `live_allow_scopes`,
/// active in-flight frames, quiet hours, somber tempo, and the Stage 1 `proactive_intent` gate.
pub(crate) async fn dispatch_proactive_checkins(
    engine: &Arc<SocialEngine>,
    adapter: &Arc<dyn AdapterSeam>,
    cfg: &ProactiveConfig,
    max_retries: usize,
    live_allow_scopes: Option<&HashSet<String>>,
    in_flight_scopes: &Arc<Mutex<HashMap<String, usize>>>,
    cancel: &CancellationToken,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let now = now_ms();
    let ago = |secs: u64| {
        now - i64::try_from(secs)
            .unwrap_or(i64::MAX / 1_000)
            .saturating_mul(1_000)
    };
    // A persona or mask may use shorter times than the runtime, so ask for everything that could
    // qualify and check each scope against its own settings below.
    let min_idle_ts = ago(cfg.min_idle_secs.min(MIN_PROACTIVE_IDLE_SECS));
    let max_idle_ts = ago(cfg.max_idle_secs);
    let cooldown_cutoff_ts = ago(cfg.cooldown_secs.min(MIN_PROACTIVE_COOLDOWN_SECS));
    let platform = adapter.platform().to_string();
    let mem = Arc::clone(&engine.memory);

    let candidates = tokio::task::spawn_blocking(move || {
        mem.list_proactive_candidate_scopes(
            &platform,
            max_idle_ts,
            min_idle_ts,
            cooldown_cutoff_ts,
            MAX_PROACTIVE_CANDIDATES,
        )
    })
    .await??;
    let persona = engine.persona_snapshot();
    let mut evaluated = 0usize;

    for (scope, channel_id, last_event_ts) in candidates {
        if cancel.is_cancelled() {
            break;
        }
        let scope_key = scope.to_key();
        if let Some(allow) = live_allow_scopes
            && !allow.contains(&scope_key)
        {
            continue;
        }
        let policy = persona.effective_initiative_policy(&scope).proactive;
        let scope_settings = cfg.for_scope(&policy);
        if !scope_settings.enabled
            || !policy.allows(ProactiveMode::IdleCheckin)
            || last_event_ts > ago(scope_settings.min_idle_secs)
        {
            continue;
        }
        let mem = Arc::clone(&engine.memory);
        let key = scope_key.clone();
        let (last_sent_ts, _) =
            tokio::task::spawn_blocking(move || mem.load_proactive_state(&key)).await??;
        if last_sent_ts > ago(scope_settings.cooldown_secs) {
            continue;
        }
        let is_busy = in_flight_scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&scope_key);
        if is_busy {
            continue;
        }
        if !engine.may_message_first(&scope).await {
            continue;
        }

        evaluated += 1;
        if evaluated > MAX_PROACTIVE_EVALUATIONS {
            break;
        }
        let Some(action) = engine
            .evaluate_proactive_turn(
                &scope,
                &channel_id,
                last_event_ts,
                now,
                scope_settings.quiet_start_hour,
                scope_settings.quiet_end_hour,
                cancel.clone(),
            )
            .await?
        else {
            continue;
        };

        // Re-check in-flight right before delivery so we never interrupt a just-arrived human message.
        let became_busy = in_flight_scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&scope_key);
        if became_busy || cancel.is_cancelled() {
            continue;
        }

        let sent_text = match &action {
            OutboundAction::Text { text, .. } => text.clone(),
            _ => continue,
        };
        if let Some(receipt) = deliver_outbound(adapter, action, max_retries, cancel).await {
            tracing::info!(scope = %scope_key, "proactive_checkin_delivered");
            let _ = engine
                .commit_proactive_delivery(
                    &scope,
                    &channel_id,
                    &sent_text,
                    receipt.message_id.as_deref(),
                    now_ms(),
                )
                .await;
            // Deliver at most one proactive message per poll tick across the whole bot.
            break;
        }
    }
    Ok(())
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
        let pause_ms = typing_delay_ms
            .unwrap_or(400)
            .clamp(MIN_BUBBLE_PAUSE_MS, MAX_BUBBLE_PAUSE_MS);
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
            mentions: Vec::new(),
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
    // Recall TOCTOU guard AFTER sleeping `delay_before_ms`: abort follow-up sticker if any
    // contributing burst event was recalled during the pacing pause!
    if engine.has_any_recalled_event(scope, source_event_ids).await {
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
                receipt.new_media_kind.as_deref(),
            )
            .await
    {
        tracing::warn!(error = %e, "failed to commit delivered follow-up sticker");
    }
}

/// Delivers an `OutboundAction` with cancellation-aware exponential backoff retries.
/// Returns `Some(SendReceipt)` on success, or `None` if cancelled or delivery permanently failed.
/// Send-time Dynamic Quoting: when `dynamic_quote_reply` is enabled for the scope, strips the
/// redundant platform quote-reply box on the wire ONLY when no newer visible messages are buffered
/// in `ChannelScheduler` and no newer non-recalled visible event exists in SQLite after `target_id`.
/// Logical `reply_to_event_id` in `OutboundPersistencePlan` stays intact for DB lineage & Recall safety.
async fn apply_dynamic_quote_policy(
    engine: &Arc<SocialEngine>,
    scheduler: &ChannelScheduler,
    action: &mut OutboundAction,
) {
    let (scope, reply_slot) = match action {
        OutboundAction::Text {
            scope,
            reply_to_event_id,
            ..
        }
        | OutboundAction::Sticker {
            scope,
            reply_to_event_id,
            ..
        } => (scope.clone(), reply_to_event_id),
        _ => return,
    };
    let Some(target_id) = reply_slot.clone() else {
        return;
    };
    if !engine.effective_content_limits(&scope).dynamic_quote_reply {
        return;
    }
    if scheduler.has_pending_visible_messages(&scope.to_key()) {
        return;
    }
    let mem = Arc::clone(&engine.memory);
    let sc = scope.clone();
    let tid = target_id.clone();
    let has_newer =
        tokio::task::spawn_blocking(move || mem.has_newer_visible_event_after(&sc, &tid))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or(true);
    if !has_newer {
        *reply_slot = None;
    }
}

pub(crate) async fn deliver_outbound(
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
    let allow_owned = live_allow_scopes.cloned();
    let due = tokio::task::spawn_blocking(move || {
        mem.claim_due_reminders_for_platform_filtered(now, Some(&platform), allow_owned.as_ref())
    })
    .await??;
    for rem in due {
        let limits = engine.effective_content_limits(&rem.scope);
        let next_cron_after_now = |base_ms: i64, next_fire_count: u32| -> Option<i64> {
            if rem.schedule_kind != "cron" || next_fire_count >= rem.max_fires {
                return None;
            }
            let expr = rem.cron_expr.as_deref()?;
            let next_ms = crate::skills::cron::next_cron_after(expr, &rem.tz_spec, base_ms).ok()?;
            if rem.expires_at.is_some_and(|exp| next_ms > exp) {
                return None;
            }
            Some(next_ms)
        };

        // Downtime staleness guard: if a recurring cron reminder missed its slot by more than
        // `reminder_max_staleness_secs`, skip catch-up spam and advance to the next future slot.
        let staleness_ms = i64::try_from(limits.reminder_max_staleness_secs.saturating_mul(1_000))
            .unwrap_or(1_800_000);
        if rem.schedule_kind == "cron" && now.saturating_sub(rem.run_at) > staleness_ms {
            tracing::warn!(
                task_id = %rem.task_id,
                short_id = %rem.short_id,
                missed_by_secs = now.saturating_sub(rem.run_at) / 1_000,
                "skipping stale overdue cron reminder firing and advancing to next future slot"
            );
            let next_opt = next_cron_after_now(now, rem.fire_count);
            let mem_skip = Arc::clone(&engine.memory);
            let tid = rem.task_id.clone();
            let ts = now_ms();
            let _ = tokio::task::spawn_blocking(move || {
                mem_skip.advance_or_finish_reminder_cas(
                    &tid,
                    next_opt,
                    false,
                    true,
                    Some("[SKIPPED_STALE]"),
                    ts,
                )
            })
            .await;
            continue;
        }

        let channel_id = if !rem.channel_id.is_empty() {
            rem.channel_id.clone()
        } else {
            scope_to_channel_id(&rem.scope)
        };
        let raw_text = engine.persona_snapshot().format_reminder(&rem.goal);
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
                mem_fail.advance_or_finish_reminder_cas(
                    &tid,
                    None,
                    false,
                    false,
                    Some("[BLOCKED_BY_AUDIT]"),
                    ts,
                )
            })
            .await;
            continue;
        };

        let platform = rem.scope.platform();
        let validated_mentions: Vec<crate::core::types::MentionTarget> = rem
            .mention_targets
            .iter()
            .filter(|m| crate::skills::cron::is_valid_mention_actor_id(platform, &m.actor_id))
            .take(limits.outbound_max_mentions)
            .cloned()
            .collect();

        let action = OutboundAction::Text {
            scope: rem.scope.clone(),
            channel_id: channel_id.clone(),
            text: safe_text.clone(),
            reply_to_event_id: None,
            typing_delay_ms: None,
            mentions: validated_mentions,
        };
        let sent_res = deliver_outbound(adapter, action, max_retries, cancel).await;

        let mem_done = Arc::clone(&engine.memory);
        let delivered_ok = sent_res.is_some();
        let sent_id = sent_res.and_then(|r| r.message_id);
        let ts = now_ms();
        let next_opt = if delivered_ok {
            let base = rem.run_at.max(ts);
            next_cron_after_now(base, rem.fire_count.saturating_add(1))
        } else {
            next_cron_after_now(ts, rem.fire_count)
        };
        let tid = rem.task_id.clone();
        let sc = rem.scope.clone();
        let ch = channel_id.clone();
        let tier = rem.effective_tier;
        let txt = safe_text.clone();
        tokio::task::spawn_blocking(move || -> Result<(), crate::memory::store::MemoryError> {
            // Execute CAS FIRST (`WHERE status = 'RUNNING'`): if `tombstone_recall` or
            // `cancel_reminder` fired concurrently during `deliver_outbound`, `cas_ok` is `false`
            // and we MUST NOT re-insert recalled reminder text into Zone 3 / FTS5!
            let cas_ok = mem_done.advance_or_finish_reminder_cas(
                &tid,
                next_opt,
                delivered_ok,
                delivered_ok,
                Some(&txt),
                ts,
            )?;
            if delivered_ok && cas_ok {
                // Persist with capped requester tier (NEVER 'OWNER') + real platform message_id
                let _ =
                    mem_done.append_reminder_reply(&sc, &ch, tier, sent_id.as_deref(), &txt, ts)?;
            }
            Ok(())
        })
        .await??;
    }
    Ok(())
}

/// Claims and persists due `worker_tasks` reminders scheduled inside Embedded WebChat
/// (`private/webui/*`), auditing outbound text through System 0 and writing directly into
/// SQLite `events` (matching `WakeupBus` WebChat delivery with zero external chat adapter).
pub(crate) async fn dispatch_due_webui_reminders(
    engine: &Arc<SocialEngine>,
    live_allow_scopes: Option<&HashSet<String>>,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let now = now_ms();
    let mem = Arc::clone(&engine.memory);
    let allow_owned = live_allow_scopes.cloned();
    let due = tokio::task::spawn_blocking(move || {
        mem.claim_due_reminders_for_platform_filtered(now, Some("webui"), allow_owned.as_ref())
    })
    .await??;
    let mut delivered = 0usize;
    for rem in due {
        let limits = engine.effective_content_limits(&rem.scope);
        let next_cron_after_now = |base_ms: i64, next_fire_count: u32| -> Option<i64> {
            if rem.schedule_kind != "cron" || next_fire_count >= rem.max_fires {
                return None;
            }
            let expr = rem.cron_expr.as_deref()?;
            let next_ms = crate::skills::cron::next_cron_after(expr, &rem.tz_spec, base_ms).ok()?;
            if rem.expires_at.is_some_and(|exp| next_ms > exp) {
                return None;
            }
            Some(next_ms)
        };
        let staleness_ms = i64::try_from(limits.reminder_max_staleness_secs.saturating_mul(1_000))
            .unwrap_or(1_800_000);
        if rem.schedule_kind == "cron" && now.saturating_sub(rem.run_at) > staleness_ms {
            let next_opt = next_cron_after_now(now, rem.fire_count);
            let mem_skip = Arc::clone(&engine.memory);
            let tid = rem.task_id.clone();
            let ts = now_ms();
            let _ = tokio::task::spawn_blocking(move || {
                mem_skip.advance_or_finish_reminder_cas(
                    &tid,
                    next_opt,
                    false,
                    true,
                    Some("[SKIPPED_STALE]"),
                    ts,
                )
            })
            .await;
            continue;
        }
        let channel_id = if !rem.channel_id.is_empty() {
            rem.channel_id.clone()
        } else {
            scope_to_channel_id(&rem.scope)
        };
        let raw_text = format!("Reminder: {}", rem.goal);
        let audit = engine.persona_snapshot().sanitize_and_audit_outbound(
            &raw_text,
            &rem.scope,
            RoomTempoTag::Neutral,
            &engine.forbidden_canaries,
            false,
        );
        let Some(safe_text) = audit.text else {
            let mem_fail = Arc::clone(&engine.memory);
            let tid = rem.task_id.clone();
            let ts = now_ms();
            let _ = tokio::task::spawn_blocking(move || {
                mem_fail.advance_or_finish_reminder_cas(
                    &tid,
                    None,
                    false,
                    false,
                    Some("[BLOCKED_BY_AUDIT]"),
                    ts,
                )
            })
            .await;
            continue;
        };
        let ts = now_ms();
        let base = rem.run_at.max(ts);
        let next_opt = next_cron_after_now(base, rem.fire_count.saturating_add(1));
        let mem_done = Arc::clone(&engine.memory);
        let tid = rem.task_id.clone();
        let sc = rem.scope.clone();
        let ch = channel_id.clone();
        let tier = rem.effective_tier;
        let txt = safe_text.clone();
        let cas_ok = tokio::task::spawn_blocking(
            move || -> Result<bool, crate::memory::store::MemoryError> {
                let ok = mem_done.advance_or_finish_reminder_cas(
                    &tid,
                    next_opt,
                    true,
                    true,
                    Some(&txt),
                    ts,
                )?;
                if ok {
                    let _ = mem_done.append_reminder_reply(&sc, &ch, tier, None, &txt, ts)?;
                }
                Ok(ok)
            },
        )
        .await??;
        if cas_ok {
            delivered += 1;
        }
    }
    Ok(delivered)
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
                addressed: Duration::from_millis(25),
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
            proactive: ProactiveConfig::default(),
            dm_streaming_edit: false,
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
            if chosen == "DELEGATE_TASK" {
                answers.insert(
                    "needs_deep_reasoning".into(),
                    DecisionAnswer::Predicate {
                        status: AnswerStatus::Ok,
                        raw_probability: 0.95,
                        calibrated_probability: 0.95,
                        unassigned_mass: Some(0.0),
                    },
                );
            }
            Ok(DecisionEvalOutput {
                answers,
                latency_ms: 1,
                provider_used: self.provider_id().into(),
                degraded_reason: None,
            })
        }
    }

    struct DelayedSlowLlm {
        slow_started: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl LlmSeam for DelayedSlowLlm {
        async fn generate_text(
            &self,
            input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            if input.tier == LlmTier::Strong {
                self.slow_started.notify_one();
                tokio::select! {
                    _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                    _ = tokio::time::sleep(Duration::from_millis(200)) => {}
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
        let slow_started = Arc::new(tokio::sync::Notify::new());
        let engine = Arc::new(SocialEngine::new(
            fw,
            store,
            Arc::new(DecisionRouter::new(
                vec![Arc::new(SlowOrFastDecision)],
                Duration::from_millis(200),
            )),
            Arc::new(DelayedSlowLlm {
                slow_started: Arc::clone(&slow_started),
            }),
            "persona".into(),
        ));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let adapter = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));
        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                addressed: Duration::from_millis(15),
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
            proactive: ProactiveConfig::default(),
            dm_streaming_edit: false,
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
        let _ = tokio::time::timeout(Duration::from_secs(2), slow_started.notified()).await;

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

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while tokio::time::Instant::now() < deadline {
            if sent.lock().unwrap().len() >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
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
                addressed: Duration::from_millis(30),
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
            proactive: ProactiveConfig::default(),
            dm_streaming_edit: false,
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
                addressed: Duration::from_millis(20),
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
            proactive: ProactiveConfig::default(),
            dm_streaming_edit: false,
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
                addressed: Duration::from_millis(25),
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
            proactive: ProactiveConfig::default(),
            dm_streaming_edit: false,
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

    #[tokio::test]
    async fn mid_delay_recall_cancels_followup_sticker_without_losing_text_commit() {
        let dir =
            std::env::temp_dir().join(format!("just-martin-rt-mid-delay-{}", uuid::Uuid::new_v4()));
        let fw = ScopeFirewall::default();
        let store = Arc::new(
            ScopedMemoryStore::open(dir.join("md.db"), dir.join("wiki"), fw.clone()).unwrap(),
        );
        let group = ActiveScope::group("test-sim", "md-1").unwrap();
        let now = now_ms();
        store
            .append_inbound_event(
                &InboundEvent {
                    event_id: "ev-md-1".into(),
                    seq: None,
                    ts: now,
                    platform: "test-sim".into(),
                    scope: group.clone(),
                    channel_id: "md-1".into(),
                    actor_id: "u1".into(),
                    actor_name: "老王".into(),
                    trust_tier: TrustTier::Member,
                    kind: InboundEventKind::Message,
                    text: Some("原消息".into()),
                    reply_to_event_id: None,
                    target_event_id: None,
                    mentions_bot: true,
                    attachments: vec![],
                    reply_context: None,
                    forward_context: None,
                    media_group_id: None,
                },
                0.5,
            )
            .unwrap();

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
        let sent = Arc::new(Mutex::new(Vec::<OutboundAction>::new()));
        let adapter: Arc<dyn AdapterSeam> = Arc::new(RecordingAdapter::new(Arc::clone(&sent)));

        // Simulate Text already committed with platform `message_id`, then Recall arrives DURING the
        // 350ms follow-up sticker pacing delay!
        let plan = crate::cognition::OutboundPersistencePlan {
            scope: group.clone(),
            channel_id: "md-1".into(),
            reply_to_event_id: "ev-md-1".into(),
            source_event_ids: vec!["ev-md-1".into()],
            primary_actor_id: "u1".into(),
            primary_tier: TrustTier::Member,
            text: "刚回的文字".into(),
            artifact_placeholder: None,
            corrective_hint: None,
            now_ts: now,
            count_loop_guard: true,
        };
        engine
            .commit_outbound_delivery(&plan, Some("plat-text-77"))
            .await
            .unwrap();

        let store_bg = Arc::clone(&store);
        let group_bg = group.clone();
        let recall_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            let _ =
                store_bg.tombstone_recall(&group_bg, "ev-md-1", "u1", TrustTier::Member, now + 80);
        });

        let followup = OutboundAction::Sticker {
            scope: group.clone(),
            channel_id: "md-1".into(),
            phash: "p1".into(),
            sticker_scope: group.to_key(),
            file_path: "x.png".into(),
            platform_ref: None,
            media_kind: "sticker".into(),
            mime_type: "image/png".into(),
            is_animated: false,
            vibe_label: Some("无语".into()),
            reply_to_event_id: None,
            message_thread_id: None,
            topic_anchor_event_id: Some("ev-md-1".into()),
            delay_before_ms: Some(300),
        };
        deliver_followup_sticker(
            &engine,
            &adapter,
            followup,
            &["ev-md-1".to_string()],
            1,
            &CancellationToken::new(),
        )
        .await;
        recall_task.await.unwrap();

        // Follow-up sticker MUST NOT be sent after mid-delay recall, while Text's message_id stays committed
        // and SingleActorLoopGuard was incremented ONLY ONCE (for Text, not double-counted)!
        assert!(
            sent.lock().unwrap().is_empty(),
            "mid-delay recall must suppress follow-up sticker delivery"
        );
        assert!(
            store.is_reply_to_bot(&group, "plat-text-77").unwrap(),
            "Text platform message_id must remain committed"
        );
        let lg = store.load_loop_guard_entries(16).unwrap();
        let streak = lg
            .iter()
            .find(|(sc, a, _, _)| sc == &group.to_key() && a == "u1")
            .map(|(_, _, s, _)| *s)
            .unwrap_or(0);
        assert_eq!(streak, 1, "SingleActorLoopGuard must count once, not twice");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn dynamic_quote_reply_suppresses_quiet_quote_and_keeps_interrupted_quote() {
        struct DummyLlm;
        #[async_trait]
        impl LlmSeam for DummyLlm {
            async fn generate_text(
                &self,
                _input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                Ok(GenerateTextOutput {
                    text: "在".into(),
                    usage: TokenUsage::default(),
                })
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "just_martin_dyn_quote_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let store = Arc::new(
            ScopedMemoryStore::open(
                dir.join("events.db"),
                dir.join("memory"),
                ScopeFirewall::default(),
            )
            .unwrap(),
        );
        let group = ActiveScope::group("qq", "591789178").unwrap();
        let now = now_ms();
        let ev1 = InboundEvent {
            event_id: "ev-q1".into(),
            seq: None,
            ts: now,
            platform: "qq".into(),
            scope: group.clone(),
            channel_id: "591789178".into(),
            actor_id: "u1".into(),
            actor_name: "Alice".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("在吗".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        store.append_inbound_event(&ev1, 0.5).unwrap();

        let (scheduler, _rx) =
            ChannelScheduler::new(DebounceConfig::default(), ScopeFirewall::default());
        let engine = Arc::new(SocialEngine::new(
            ScopeFirewall::default(),
            Arc::clone(&store),
            Arc::new(DecisionRouter::new(vec![], Duration::from_millis(500))),
            Arc::new(DummyLlm),
            "persona".into(),
        ));

        // 1. Quiet linear turn (no newer DB message, no buffered message) -> strips quote box!
        let mut quiet_action = OutboundAction::Text {
            scope: group.clone(),
            channel_id: "591789178".into(),
            text: "在".into(),
            reply_to_event_id: Some("ev-q1".into()),
            typing_delay_ms: None,
            mentions: Vec::new(),
        };
        apply_dynamic_quote_policy(&engine, &scheduler, &mut quiet_action).await;
        match quiet_action {
            OutboundAction::Text {
                reply_to_event_id, ..
            } => assert_eq!(
                reply_to_event_id, None,
                "quiet linear reply must suppress redundant quote box"
            ),
            _ => unreachable!(),
        }

        // 2. Another message sitting in ChannelScheduler debounce buffer -> KEEPS quote box!
        let mut ev_buf = ev1.clone();
        ev_buf.event_id = "ev-buf".into();
        ev_buf.actor_id = "u2".into();
        ev_buf.actor_name = "Bob".into();
        ev_buf.text = Some("插句话".into());
        scheduler.ingest(ev_buf);
        let mut buffered_action = OutboundAction::Text {
            scope: group.clone(),
            channel_id: "591789178".into(),
            text: "在".into(),
            reply_to_event_id: Some("ev-q1".into()),
            typing_delay_ms: None,
            mentions: Vec::new(),
        };
        apply_dynamic_quote_policy(&engine, &scheduler, &mut buffered_action).await;
        match buffered_action {
            OutboundAction::Text {
                reply_to_event_id, ..
            } => assert_eq!(
                reply_to_event_id.as_deref(),
                Some("ev-q1"),
                "buffered intervening message must keep quote box"
            ),
            _ => unreachable!(),
        }

        // 3. Intervening persisted message in SQLite -> KEEPS quote box even with empty scheduler!
        let (clean_sched, _rx2) =
            ChannelScheduler::new(DebounceConfig::default(), ScopeFirewall::default());
        let mut ev2 = ev1.clone();
        ev2.event_id = "ev-q2".into();
        ev2.ts = now + 2_000;
        ev2.actor_id = "u2".into();
        ev2.actor_name = "Bob".into();
        ev2.text = Some("中午吃啥".into());
        store.append_inbound_event(&ev2, 0.2).unwrap();
        let mut interrupted_action = OutboundAction::Text {
            scope: group.clone(),
            channel_id: "591789178".into(),
            text: "在".into(),
            reply_to_event_id: Some("ev-q1".into()),
            typing_delay_ms: None,
            mentions: Vec::new(),
        };
        apply_dynamic_quote_policy(&engine, &clean_sched, &mut interrupted_action).await;
        match interrupted_action {
            OutboundAction::Text {
                reply_to_event_id, ..
            } => assert_eq!(
                reply_to_event_id.as_deref(),
                Some("ev-q1"),
                "persisted intervening message must keep quote box"
            ),
            _ => unreachable!(),
        }

        // 4. `dynamic_quote_reply = false` -> ALWAYS keeps quote box even on latest message!
        let engine_off = Arc::new(
            SocialEngine::new(
                ScopeFirewall::default(),
                Arc::clone(&store),
                Arc::new(DecisionRouter::new(vec![], Duration::from_millis(500))),
                Arc::new(DummyLlm),
                "persona".into(),
            )
            .with_content_limits(crate::config::ContentLimits {
                dynamic_quote_reply: false,
                ..Default::default()
            }),
        );
        let mut off_action = OutboundAction::Text {
            scope: group.clone(),
            channel_id: "591789178".into(),
            text: "吃面".into(),
            reply_to_event_id: Some("ev-q2".into()),
            typing_delay_ms: None,
            mentions: Vec::new(),
        };
        apply_dynamic_quote_policy(&engine_off, &clean_sched, &mut off_action).await;
        match off_action {
            OutboundAction::Text {
                reply_to_event_id, ..
            } => assert_eq!(
                reply_to_event_id.as_deref(),
                Some("ev-q2"),
                "disabling dynamic_quote_reply must keep quote box"
            ),
            _ => unreachable!(),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_maintenance_and_proactive_wakeup_jobs_satisfy_sqlite_scope_check() {
        let dir = std::env::temp_dir().join(format!("jm-rt-wakeup-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = ScopedMemoryStore::open_in_memory(&dir, ScopeFirewall::default()).unwrap();
        let now = now_ms();
        let dream_job = store
            .insert_wakeup_job(
                &crate::memory::store::NewWakeupJob {
                    kind: crate::memory::store::WakeupJobKind::OfflineMaintenance,
                    scope: "self".to_string(),
                    channel_id: "maintenance".to_string(),
                    requester_id: "system".to_string(),
                    effective_tier: TrustTier::Owner,
                    schedule_kind: "once".to_string(),
                    cron_expr: None,
                    tz_spec: "UTC+00:00".to_string(),
                    run_at: now,
                    payload_json: "{}".to_string(),
                    source_event_ids: Vec::new(),
                    deliver_if_changed: false,
                    max_fires: 1,
                },
                now,
            )
            .expect("OfflineMaintenance wakeup job must satisfy wakeup_jobs.scope CHECK");
        let proactive_job = store
            .insert_wakeup_job(
                &crate::memory::store::NewWakeupJob {
                    kind: crate::memory::store::WakeupJobKind::ProactiveCheckin,
                    scope: "self".to_string(),
                    channel_id: "proactive".to_string(),
                    requester_id: "system".to_string(),
                    effective_tier: TrustTier::Trusted,
                    schedule_kind: "once".to_string(),
                    cron_expr: None,
                    tz_spec: "UTC+00:00".to_string(),
                    run_at: now,
                    payload_json: "{}".to_string(),
                    source_event_ids: Vec::new(),
                    deliver_if_changed: false,
                    max_fires: 1,
                },
                now,
            )
            .expect("ProactiveCheckin wakeup job must satisfy wakeup_jobs.scope CHECK");
        assert_eq!(dream_job.scope, "self");
        assert_eq!(proactive_job.scope, "self");
        let claimed = store.claim_due_wakeup_jobs(now + 1, 8).unwrap();
        assert_eq!(claimed.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Engine + runtime on a `private/test-sim/u1` chat with the given `persona.json`.
    fn paced_runtime(
        dir: &std::path::Path,
        persona_json: &str,
    ) -> (
        Arc<Mutex<Vec<OutboundAction>>>,
        Arc<ScopedMemoryStore>,
        AgentRuntime,
        RuntimeHandle,
    ) {
        std::fs::write(dir.join("persona.json"), persona_json).unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(ScopedMemoryStore::open_in_memory(dir, fw.clone()).unwrap());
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
            .with_persona(crate::persona::PersonaRegistry::load_from_dir(dir).unwrap()),
        );
        let sent = Arc::new(Mutex::new(Vec::new()));
        let cfg = RuntimeConfig {
            debounce: DebounceConfig {
                addressed: Duration::from_millis(15),
                group_base: Duration::from_millis(15),
                group_extended: Duration::from_millis(25),
                private_base: Duration::from_millis(15),
                private_extended: Duration::from_millis(25),
                hard_cap: Duration::from_millis(60),
            },
            reminder_poll_interval: None,
            dream_interval: None,
            ..RuntimeConfig::default()
        };
        let (runtime, handle) = AgentRuntime::new(
            engine,
            Arc::new(RecordingAdapter::new(Arc::clone(&sent))),
            cfg,
        );
        (sent, store, runtime, handle)
    }

    fn dm_text(id: &str, text: &str) -> InboundEvent {
        InboundEvent {
            event_id: id.into(),
            seq: None,
            ts: now_ms(),
            platform: "test-sim".into(),
            scope: ActiveScope::private("test-sim", "u1").unwrap(),
            channel_id: "u1".into(),
            actor_id: "u1".into(),
            actor_name: "Ann".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some(text.into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        }
    }

    #[tokio::test]
    async fn a_held_reply_is_dropped_when_the_speaker_goes_on_or_recalls() {
        let slow = r#"{ "rhythmPolicy": { "replyDelayMs": [400, 400] } }"#;

        // The speaker goes on while the draft is held: one reply, to the full text.
        let dir = tempdir().unwrap();
        let (sent, store, runtime, handle) = paced_runtime(dir.path(), slow);
        let stop = CancellationToken::new();
        let task = tokio::spawn(runtime.run(stop.clone()));
        handle.ingest(dm_text("m1", "tell me something"));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(sent.lock().unwrap().is_empty(), "the reply is still held");
        handle.ingest(dm_text("m2", "about the weather"));
        tokio::time::sleep(Duration::from_millis(900)).await;
        stop.cancel();
        let _ = task.await;
        {
            let actions = sent.lock().unwrap();
            assert_eq!(
                actions.len(),
                1,
                "the cancelled draft was sent: {actions:?}"
            );
            assert!(matches!(
                &actions[0],
                OutboundAction::Text { reply_to_event_id, .. }
                    if reply_to_event_id.as_deref().is_none_or(|id| id == "m2")
            ));
        }
        drop(store);

        // The message is recalled in storage while the draft is held: nothing is sent.
        let dir = tempdir().unwrap();
        let (sent, store, runtime, handle) = paced_runtime(dir.path(), slow);
        let stop = CancellationToken::new();
        let task = tokio::spawn(runtime.run(stop.clone()));
        handle.ingest(dm_text("m1", "tell me something"));
        tokio::time::sleep(Duration::from_millis(200)).await;
        let scope = ActiveScope::private("test-sim", "u1").unwrap();
        store
            .tombstone_recall(&scope, "m1", "u1", TrustTier::Member, now_ms())
            .unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        stop.cancel();
        let _ = task.await;
        assert!(
            sent.lock().unwrap().is_empty(),
            "replied to a recalled message"
        );
    }

    #[tokio::test]
    async fn owner_commands_skip_the_persona_delay() {
        let dir = tempdir().unwrap();
        let (sent, _store, runtime, handle) = paced_runtime(
            dir.path(),
            r#"{ "rhythmPolicy": { "replyDelayMs": [60000, 60000] } }"#,
        );
        let stop = CancellationToken::new();
        let task = tokio::spawn(runtime.run(stop.clone()));
        let mut ev = dm_text("c1", "/status");
        ev.trust_tier = TrustTier::Owner;
        handle.ingest(ev);
        tokio::time::sleep(Duration::from_millis(400)).await;
        stop.cancel();
        let _ = task.await;
        assert_eq!(sent.lock().unwrap().len(), 1);
    }
}
