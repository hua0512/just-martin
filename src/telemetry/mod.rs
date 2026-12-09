//! Non-blocking LLM usage metering, task-local call attribution, daily micro-USD budget tracking,
//! and bounded batched persistence into SQLite `llm_usage_log` + `llm_usage_daily_rollup`
//! (RFC-0004 Pillar 2).

use crate::config::{BudgetExceededPolicy, ModelPricingConfig, TelemetryBudgetConfig};
use crate::memory::store::ScopedMemoryStore;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

const TELEMETRY_CHANNEL_CAP: usize = 256;
const TELEMETRY_FLUSH_BATCH_SIZE: usize = 32;
const TELEMETRY_FLUSH_INTERVAL: Duration = Duration::from_secs(1);
const ROLLING_CACHE_WINDOW_MS: i64 = 3_600_000;
const MAX_ROLLING_CACHE_SAMPLES: usize = 1_024;

/// Structured call-site attribution propagated invisibly across async call stacks via
/// `tokio::task_local!` so every `RoleLlmRouter` / `DecisionRouter` call records exact purpose,
/// scope, and latency without polluting `LlmSeam` signatures.
#[derive(Debug, Clone, Default)]
pub struct CallAttribution {
    pub run_id: String,
    pub scope: String,
    pub call_purpose: String,
    pub gate_action: Option<String>,
    pub post_debounce_ms: Option<i64>,
}

impl CallAttribution {
    pub fn new(
        run_id: impl Into<String>,
        scope: impl Into<String>,
        call_purpose: impl Into<String>,
    ) -> Self {
        Self {
            run_id: run_id.into(),
            scope: scope.into(),
            call_purpose: call_purpose.into(),
            gate_action: None,
            post_debounce_ms: None,
        }
    }

    pub fn with_gate_action(mut self, action: impl Into<String>) -> Self {
        self.gate_action = Some(action.into());
        self
    }

    pub fn with_post_debounce_ms(mut self, ms: i64) -> Self {
        self.post_debounce_ms = Some(ms.max(0));
        self
    }
}

tokio::task_local! {
    static CALL_ATTRIBUTION: CallAttribution;
}

/// Runs `fut` with `attr` bound in the current Tokio task-local attribution slot.
pub async fn with_call_attribution<F>(attr: CallAttribution, fut: F) -> F::Output
where
    F: Future,
{
    CALL_ATTRIBUTION.scope(attr, fut).await
}

/// Reads the active task-local [`CallAttribution`], if set.
pub fn current_call_attribution() -> Option<CallAttribution> {
    CALL_ATTRIBUTION.try_with(Clone::clone).ok()
}

/// One metered LLM / Decision / Embedding call row persisted into `llm_usage_log`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmUsageRecord {
    pub ts: i64,
    pub day_utc: i64,
    pub run_id: String,
    pub scope: String,
    pub call_purpose: String,
    pub role: String,
    pub profile_id: String,
    pub model: String,
    pub input_tokens: u32,
    pub cached_tokens: u32,
    pub cache_write_tokens: u32,
    pub output_tokens: u32,
    pub cache_hit_pct: f64,
    pub latency_ms: u64,
    pub post_debounce_ms: Option<i64>,
    pub gate_action: Option<String>,
    pub est_cost_micro_usd: i64,
    pub status: String,
}

impl LlmUsageRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ts: i64,
        attr: Option<CallAttribution>,
        role: impl Into<String>,
        profile_id: impl Into<String>,
        model: impl Into<String>,
        input_tokens: u32,
        cached_tokens: u32,
        cache_write_tokens: u32,
        output_tokens: u32,
        latency_ms: u64,
        pricing: Option<&ModelPricingConfig>,
        status: &str,
    ) -> Self {
        let attr = attr.unwrap_or_else(|| CallAttribution::new("unattributed", "global", "unknown"));
        let clamped_cached = cached_tokens.min(input_tokens);
        let cache_hit_pct = if input_tokens > 0 {
            (f64::from(clamped_cached) / f64::from(input_tokens)) * 100.0
        } else {
            0.0
        };
        let est_cost_micro_usd = pricing
            .map(|p| {
                p.estimate_cost_micro_usd(
                    input_tokens,
                    clamped_cached,
                    cache_write_tokens,
                    output_tokens,
                )
            })
            .unwrap_or(0);
        let safe_status = match status {
            "ok" | "error" | "cancelled" => status.to_string(),
            _ => "ok".to_string(),
        };
        Self {
            ts,
            day_utc: utc_day_bucket(ts),
            run_id: if attr.run_id.is_empty() {
                "unattributed".to_string()
            } else {
                attr.run_id
            },
            scope: if attr.scope.is_empty() {
                "global".to_string()
            } else {
                attr.scope
            },
            call_purpose: if attr.call_purpose.is_empty() {
                "unknown".to_string()
            } else {
                attr.call_purpose
            },
            role: role.into(),
            profile_id: profile_id.into(),
            model: model.into(),
            input_tokens,
            cached_tokens: clamped_cached,
            cache_write_tokens,
            output_tokens,
            cache_hit_pct,
            latency_ms,
            post_debounce_ms: attr.post_debounce_ms,
            gate_action: attr.gate_action,
            est_cost_micro_usd,
            status: safe_status,
        }
    }
}

/// Converts Unix epoch milliseconds to an integer UTC day number (`ts / 86_400_000`).
pub fn utc_day_bucket(ts_ms: i64) -> i64 {
    ts_ms.div_euclid(86_400_000)
}

enum TelemetryMsg {
    Record(Box<LlmUsageRecord>),
    Flush(oneshot::Sender<()>),
}

struct LiveSpendState {
    day_utc: i64,
    global_micro_usd: i64,
    per_scope_micro_usd: HashMap<String, i64>,
    rolling_cache_samples: VecDeque<(i64, u32, u32)>,
}

impl LiveSpendState {
    fn new(now_ms: i64) -> Self {
        Self {
            day_utc: utc_day_bucket(now_ms),
            global_micro_usd: 0,
            per_scope_micro_usd: HashMap::new(),
            rolling_cache_samples: VecDeque::new(),
        }
    }

    fn roll_day_if_needed(&mut self, day: i64) {
        if day > self.day_utc {
            self.day_utc = day;
            self.global_micro_usd = 0;
            self.per_scope_micro_usd.clear();
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveBudgetStatus {
    pub day_utc: i64,
    pub global_spend_micro_usd: i64,
    pub global_budget_micro_usd: Option<i64>,
    pub global_exceeded: bool,
    pub policy: BudgetExceededPolicy,
    pub rolling_1h_cache_hit_pct: Option<f64>,
    pub rolling_1h_samples: usize,
    pub cache_hit_alert_floor_pct: f64,
    pub cache_hit_alert_active: bool,
    pub dropped_records: u64,
}

/// Non-blocking telemetry sink shared across `RoleLlmRouter`, `DecisionRouter`, `SocialEngine`,
/// `SlowWorker`, `DreamingRunner`, and `WebConsolePlugin`.
///
/// Hot-path `record()` performs zero SQLite I/O and never awaits: it updates in-memory spend
/// counters and pushes onto a bounded channel (`cap = 256`) drained by a single background
/// batch writer (`32` records or `1s` flush).
pub struct TelemetrySink {
    tx: mpsc::Sender<TelemetryMsg>,
    budget: TelemetryBudgetConfig,
    spend: Mutex<LiveSpendState>,
    dropped_records: AtomicU64,
    last_prune_day: AtomicI64,
}

impl TelemetrySink {
    /// Creates a [`TelemetrySink`] and immediately spawns its background batch writer task
    /// bound to `memory` and `cancel`. Seeds today's spend from SQLite so restarts preserve budgets.
    pub fn spawn(
        memory: Arc<ScopedMemoryStore>,
        budget: TelemetryBudgetConfig,
        cancel: CancellationToken,
    ) -> Arc<Self> {
        let budget = budget.sanitized();
        let now = now_ms();
        let today = utc_day_bucket(now);
        let mut initial = LiveSpendState::new(now);
        if let Ok((global_sum, scope_map)) = memory.load_today_spend_micro_usd(today) {
            initial.global_micro_usd = global_sum;
            initial.per_scope_micro_usd = scope_map;
        }
        let (tx, rx) = mpsc::channel(TELEMETRY_CHANNEL_CAP);
        let sink = Arc::new(Self {
            tx,
            budget: budget.clone(),
            spend: Mutex::new(initial),
            dropped_records: AtomicU64::new(0),
            last_prune_day: AtomicI64::new(0),
        });
        let sink_bg = Arc::clone(&sink);
        tokio::spawn(async move {
            run_telemetry_flusher(rx, memory, sink_bg, budget, cancel).await;
        });
        sink
    }

    pub fn budget(&self) -> &TelemetryBudgetConfig {
        &self.budget
    }

    /// Non-blocking hot-path record enqueue (`try_send` — never blocks chat latency).
    pub fn record(&self, rec: LlmUsageRecord) {
        {
            let mut st = self.spend.lock().unwrap_or_else(|e| e.into_inner());
            st.roll_day_if_needed(rec.day_utc);
            if rec.day_utc == st.day_utc && rec.est_cost_micro_usd > 0 {
                st.global_micro_usd = st.global_micro_usd.saturating_add(rec.est_cost_micro_usd);
                if !rec.scope.is_empty() && rec.scope != "global" {
                    let entry = st.per_scope_micro_usd.entry(rec.scope.clone()).or_insert(0);
                    *entry = entry.saturating_add(rec.est_cost_micro_usd);
                }
            }
            if rec.status == "ok" && rec.input_tokens > 0 && rec.role != "stage1_gate" {
                let cutoff = rec.ts.saturating_sub(ROLLING_CACHE_WINDOW_MS);
                while st
                    .rolling_cache_samples
                    .front()
                    .is_some_and(|(ts, _, _)| *ts < cutoff)
                {
                    st.rolling_cache_samples.pop_front();
                }
                while st.rolling_cache_samples.len() >= MAX_ROLLING_CACHE_SAMPLES {
                    st.rolling_cache_samples.pop_front();
                }
                st.rolling_cache_samples
                    .push_back((rec.ts, rec.input_tokens, rec.cached_tokens));
            }
        }
        if self.tx.try_send(TelemetryMsg::Record(Box::new(rec))).is_err() {
            self.dropped_records.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Returns `true` when `on_budget_exceeded == ShedBackgroundAndSlow`, daily spend has exceeded
    /// global or per-scope budget, and `call_purpose` is a sheddable background/slow workload
    /// (`media_caption`, `sticker_curate`, `dreaming`, `proactive`, `slow_loop`).
    /// Primary user-facing chat (`voice_fast`, `vision_reply`, `stage1_gate`) is NEVER shed.
    pub fn should_shed_purpose(&self, scope: &str, call_purpose: &str) -> bool {
        if self.budget.on_budget_exceeded != BudgetExceededPolicy::ShedBackgroundAndSlow {
            return false;
        }
        let sheddable = matches!(
            call_purpose,
            "media_caption" | "sticker_curate" | "dreaming" | "proactive" | "slow_loop"
        );
        if !sheddable {
            return false;
        }
        let now_day = utc_day_bucket(now_ms());
        let mut st = self.spend.lock().unwrap_or_else(|e| e.into_inner());
        st.roll_day_if_needed(now_day);
        if let Some(cap) = self.budget.global_daily_micro_usd()
            && st.global_micro_usd >= cap
        {
            return true;
        }
        if let Some(scope_cap) = self.budget.per_scope_daily_micro_usd()
            && st
                .per_scope_micro_usd
                .get(scope)
                .copied()
                .unwrap_or(0)
                >= scope_cap
        {
            return true;
        }
        false
    }

    /// Returns a fast in-memory snapshot of daily spend, budget exhaustion, and 1h rolling cache-hit alert.
    pub fn live_status(&self) -> LiveBudgetStatus {
        let now = now_ms();
        let today = utc_day_bucket(now);
        let cutoff = now.saturating_sub(ROLLING_CACHE_WINDOW_MS);
        let mut st = self.spend.lock().unwrap_or_else(|e| e.into_inner());
        st.roll_day_if_needed(today);
        while st
            .rolling_cache_samples
            .front()
            .is_some_and(|(ts, _, _)| *ts < cutoff)
        {
            st.rolling_cache_samples.pop_front();
        }
        let samples = st.rolling_cache_samples.len();
        let (sum_in, sum_cached) = st
            .rolling_cache_samples
            .iter()
            .fold((0u64, 0u64), |(acc_i, acc_c), (_, i, c)| {
                (acc_i + u64::from(*i), acc_c + u64::from(*c))
            });
        let rolling_pct = (sum_in > 0).then(|| (sum_cached as f64 / sum_in as f64) * 100.0);
        let global_cap = self.budget.global_daily_micro_usd();
        let global_exceeded = global_cap.is_some_and(|cap| st.global_micro_usd >= cap);
        let cache_hit_alert_active = samples >= 5
            && rolling_pct.is_some_and(|pct| pct < self.budget.alert_cache_hit_floor_pct);
        LiveBudgetStatus {
            day_utc: st.day_utc,
            global_spend_micro_usd: st.global_micro_usd,
            global_budget_micro_usd: global_cap,
            global_exceeded,
            policy: self.budget.on_budget_exceeded,
            rolling_1h_cache_hit_pct: rolling_pct,
            rolling_1h_samples: samples,
            cache_hit_alert_floor_pct: self.budget.alert_cache_hit_floor_pct,
            cache_hit_alert_active,
            dropped_records: self.dropped_records.load(Ordering::Relaxed),
        }
    }

    /// Requests an explicit flush of queued records into SQLite (used by graceful shutdown and tests).
    pub async fn flush(&self) {
        let (ack_tx, ack_rx) = oneshot::channel();
        if self.tx.send(TelemetryMsg::Flush(ack_tx)).await.is_ok() {
            let _ = tokio::time::timeout(Duration::from_secs(3), ack_rx).await;
        }
    }
}

async fn run_telemetry_flusher(
    mut rx: mpsc::Receiver<TelemetryMsg>,
    memory: Arc<ScopedMemoryStore>,
    sink: Arc<TelemetrySink>,
    budget: TelemetryBudgetConfig,
    cancel: CancellationToken,
) {
    let mut batch: Vec<LlmUsageRecord> = Vec::with_capacity(TELEMETRY_FLUSH_BATCH_SIZE);
    let mut ticker = tokio::time::interval(TELEMETRY_FLUSH_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                while let Ok(msg) = rx.try_recv() {
                    if let TelemetryMsg::Record(rec) = msg {
                        batch.push(*rec);
                    }
                }
                flush_batch(&memory, &sink, &budget, &mut batch).await;
                break;
            }
            _ = ticker.tick() => {
                if !batch.is_empty() {
                    flush_batch(&memory, &sink, &budget, &mut batch).await;
                }
            }
            maybe = rx.recv() => match maybe {
                Some(TelemetryMsg::Record(rec)) => {
                    batch.push(*rec);
                    if batch.len() >= TELEMETRY_FLUSH_BATCH_SIZE {
                        flush_batch(&memory, &sink, &budget, &mut batch).await;
                    }
                }
                Some(TelemetryMsg::Flush(ack)) => {
                    flush_batch(&memory, &sink, &budget, &mut batch).await;
                    let _ = ack.send(());
                }
                None => {
                    flush_batch(&memory, &sink, &budget, &mut batch).await;
                    break;
                }
            }
        }
    }
}

async fn flush_batch(
    memory: &Arc<ScopedMemoryStore>,
    sink: &Arc<TelemetrySink>,
    budget: &TelemetryBudgetConfig,
    batch: &mut Vec<LlmUsageRecord>,
) {
    if batch.is_empty() {
        return;
    }
    let drained = std::mem::take(batch);
    let today = utc_day_bucket(now_ms());
    let should_prune = sink.last_prune_day.swap(today, Ordering::Relaxed) != today;
    let raw_days = budget.raw_log_retention_days;
    let rollup_days = budget.rollup_retention_days;
    let mem = Arc::clone(memory);
    let res = tokio::task::spawn_blocking(move || {
        mem.insert_llm_usage_batch(&drained)?;
        if should_prune {
            let _ = mem.prune_old_llm_usage(today, raw_days, rollup_days);
        }
        Ok::<(), crate::memory::store::MemoryError>(())
    })
    .await;
    if let Ok(Err(err)) = res {
        tracing::warn!(error = %err, "failed to flush telemetry batch to SQLite");
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}
