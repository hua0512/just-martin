//! Isolated read-only SQLite WAL pool for the embedded WebUI console (RFC-0004 Pillar 2).
//!
//! - On-disk stores open `2` independent `SQLITE_OPEN_READ_ONLY | SQLITE_OPEN_NO_MUTEX`
//!   connections with `PRAGMA query_only = ON` and `PRAGMA busy_timeout = 1500` so heavy
//!   dashboard scans never contend with [`ScopedMemoryStore`]'s primary write lock.
//! - Ephemeral in-memory stores (`db_path == None`) fall back cleanly to the store's connection
//!   under the same read-only deadline guard.
//! - Every query installs a `250ms` SQLite `progress_handler` deadline via an RAII guard so
//!   runaway queries abort deterministically instead of starving HTTP workers.

use crate::core::types::{ActiveScope, MentionTarget, ReplyContext};
use crate::eval::gate::{GateCalibrationFit, GateReport};
use crate::harness::firewall::render_event_plain_summary;
use crate::memory::store::{
    GateDecisionSample, MemoryError, MemoryFactRow, ScopedMemoryStore, TurnTraceRow,
    list_gate_decisions_conn, list_memory_facts_conn, list_turn_traces_conn, parse_rich_payload,
    sample_unlabeled_gate_decisions_conn,
};
use crate::telemetry::utc_day_bucket;
use rusqlite::{Connection, OpenFlags, params};
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const WEB_READ_POOL_CONNS: usize = 2;
const WEB_READ_QUERY_DEADLINE: Duration = Duration::from_millis(250);
const PROGRESS_HANDLER_STEP_OPS: i32 = 1_000;

/// Isolated read-only query pool backing all `/api/v1/read/*` WebUI endpoints.
pub struct WebReadPool {
    conns: Vec<Mutex<Connection>>,
    rr: AtomicUsize,
    fallback: Arc<ScopedMemoryStore>,
}

struct ProgressDeadlineGuard<'a> {
    conn: &'a mut Connection,
}

impl<'a> ProgressDeadlineGuard<'a> {
    fn arm(conn: &'a mut Connection, timeout: Duration) -> Self {
        let deadline = Instant::now() + timeout;
        let _ = conn.progress_handler(
            PROGRESS_HANDLER_STEP_OPS,
            Some(move || Instant::now() >= deadline),
        );
        Self { conn }
    }

    fn conn(&self) -> &Connection {
        self.conn
    }
}

impl Drop for ProgressDeadlineGuard<'_> {
    fn drop(&mut self) {
        let _ = self.conn.progress_handler(0, None::<fn() -> bool>);
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DailyUsagePoint {
    pub day_utc: i64,
    pub calls: i64,
    pub error_calls: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub cache_write_tokens: i64,
    pub output_tokens: i64,
    pub cache_hit_pct: f64,
    pub est_cost_micro_usd: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OverviewSnapshot {
    pub today_day_utc: i64,
    pub days: u32,
    pub today_calls: i64,
    pub today_error_calls: i64,
    pub today_input_tokens: i64,
    pub today_cached_tokens: i64,
    pub today_output_tokens: i64,
    pub today_cache_hit_pct: f64,
    pub today_cost_micro_usd: i64,
    pub period_calls: i64,
    pub period_cost_micro_usd: i64,
    pub active_scopes: i64,
    pub active_reminders: i64,
    pub gate_decisions_total: i64,
    pub gate_decisions_labeled: i64,
    pub daily_series: Vec<DailyUsagePoint>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageLogRow {
    pub id: i64,
    pub ts: i64,
    pub day_utc: i64,
    pub run_id: String,
    pub scope: String,
    pub call_purpose: String,
    pub role: String,
    pub profile_id: String,
    pub model: String,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub cache_write_tokens: i64,
    pub output_tokens: i64,
    pub cache_hit_pct: f64,
    pub latency_ms: i64,
    pub post_debounce_ms: Option<i64>,
    pub gate_action: Option<String>,
    pub est_cost_micro_usd: i64,
    pub status: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageBreakdownRow {
    pub scope: String,
    pub role: String,
    pub model: String,
    pub calls: i64,
    pub error_calls: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub cache_hit_pct: f64,
    pub est_cost_micro_usd: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageQueryResult {
    pub days: u32,
    pub breakdown: Vec<UsageBreakdownRow>,
    pub recent: Vec<UsageLogRow>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScopeSummaryRow {
    pub scope: String,
    pub stem: String,
    pub platform: String,
    pub message_count: i64,
    pub last_ts: Option<i64>,
    pub active_reminders: i64,
    pub tempo_tag: Option<String>,
    pub today_cost_micro_usd: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScopeEventRow {
    pub seq: i64,
    pub event_id: String,
    pub ts: i64,
    pub actor_id: String,
    pub actor_name: Option<String>,
    pub trust_tier: String,
    pub event_type: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminReminderRow {
    pub task_id: String,
    pub short_id: String,
    pub scope: String,
    pub channel_id: String,
    pub requester_id: String,
    pub effective_tier: String,
    pub goal: String,
    pub schedule_kind: String,
    pub cron_expr: Option<String>,
    pub tz_spec: String,
    pub run_at: i64,
    pub fire_count: u32,
    pub max_fires: u32,
    pub expires_at: Option<i64>,
    pub status: String,
    pub consecutive_failures: u32,
    pub mention_targets: Vec<MentionTarget>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GateReportResponse {
    pub report: GateReport,
    pub respond_rate: f64,
    pub precision: Option<f64>,
    pub miss_rate: Option<f64>,
    pub estimated_recall: Option<f64>,
    pub fit: GateCalibrationFit,
    pub recommended_patch: serde_json::Value,
}

impl WebReadPool {
    /// Opens an isolated read-only pool against `memory`'s SQLite file (2 WAL read-only
    /// connections) or falls back to `memory` for ephemeral in-memory stores.
    pub fn open(memory: Arc<ScopedMemoryStore>) -> Result<Self, MemoryError> {
        let mut conns = Vec::new();
        if let Some(path) = memory.db_path() {
            let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            for _ in 0..WEB_READ_POOL_CONNS {
                let conn = Connection::open_with_flags(path, flags)?;
                conn.execute_batch("PRAGMA query_only = ON; PRAGMA busy_timeout = 1500;")?;
                conns.push(Mutex::new(conn));
            }
        }
        Ok(Self {
            conns,
            rr: AtomicUsize::new(0),
            fallback: memory,
        })
    }

    /// Returns whether this pool runs on dedicated OS-level read-only WAL connections.
    pub fn has_dedicated_readonly_conns(&self) -> bool {
        !self.conns.is_empty()
    }

    /// Runs a read-only closure with an automatic `250ms` SQLite progress-handler deadline.
    pub fn with_readonly<T>(
        &self,
        f: impl FnOnce(&Connection) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        if self.conns.is_empty() {
            self.fallback.with_conn_readonly(|conn| {
                let guard = ProgressDeadlineGuard::arm(conn, WEB_READ_QUERY_DEADLINE);
                f(guard.conn())
            })
        } else {
            let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.conns.len();
            let mut conn = self.conns[idx].lock().unwrap_or_else(|e| e.into_inner());
            let guard = ProgressDeadlineGuard::arm(&mut conn, WEB_READ_QUERY_DEADLINE);
            f(guard.conn())
        }
    }

    pub fn query_overview(&self, now_ms: i64, days: u32) -> Result<OverviewSnapshot, MemoryError> {
        let clamped_days = days.clamp(1, 90);
        let today = utc_day_bucket(now_ms);
        let start_day = today.saturating_sub(i64::from(clamped_days - 1));

        self.with_readonly(|conn| {
            let mut stmt = conn.prepare(
                "SELECT day_utc,
                        COALESCE(SUM(call_count), 0),
                        COALESCE(SUM(error_calls), 0),
                        COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(cached_tokens), 0),
                        COALESCE(SUM(cache_write_tokens), 0),
                        COALESCE(SUM(output_tokens), 0),
                        COALESCE(SUM(est_cost_micro_usd), 0)
                 FROM llm_usage_daily_rollup
                 WHERE day_utc >= ?1 AND day_utc <= ?2
                 GROUP BY day_utc
                 ORDER BY day_utc ASC",
            )?;
            let mut by_day: BTreeMap<i64, DailyUsagePoint> = BTreeMap::new();
            let rows = stmt.query_map(params![start_day, today], |r| {
                let day_utc: i64 = r.get(0)?;
                let calls: i64 = r.get(1)?;
                let error_calls: i64 = r.get(2)?;
                let input_tokens: i64 = r.get(3)?;
                let cached_tokens: i64 = r.get(4)?;
                let cache_write_tokens: i64 = r.get(5)?;
                let output_tokens: i64 = r.get(6)?;
                let est_cost_micro_usd: i64 = r.get(7)?;
                let cache_hit_pct = if input_tokens > 0 {
                    (cached_tokens as f64 / input_tokens as f64) * 100.0
                } else {
                    0.0
                };
                Ok(DailyUsagePoint {
                    day_utc,
                    calls,
                    error_calls,
                    input_tokens,
                    cached_tokens,
                    cache_write_tokens,
                    output_tokens,
                    cache_hit_pct,
                    est_cost_micro_usd,
                })
            })?;
            for row in rows {
                let pt = row?;
                by_day.insert(pt.day_utc, pt);
            }

            let mut daily_series = Vec::with_capacity(clamped_days as usize);
            let mut period_calls = 0i64;
            let mut period_cost_micro_usd = 0i64;
            for d in start_day..=today {
                let pt = by_day.remove(&d).unwrap_or(DailyUsagePoint {
                    day_utc: d,
                    calls: 0,
                    error_calls: 0,
                    input_tokens: 0,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    output_tokens: 0,
                    cache_hit_pct: 0.0,
                    est_cost_micro_usd: 0,
                });
                period_calls = period_calls.saturating_add(pt.calls);
                period_cost_micro_usd = period_cost_micro_usd.saturating_add(pt.est_cost_micro_usd);
                daily_series.push(pt);
            }
            let today_pt = daily_series.last().cloned().unwrap_or(DailyUsagePoint {
                day_utc: today,
                calls: 0,
                error_calls: 0,
                input_tokens: 0,
                cached_tokens: 0,
                cache_write_tokens: 0,
                output_tokens: 0,
                cache_hit_pct: 0.0,
                est_cost_micro_usd: 0,
            });

            let active_scopes: i64 = conn
                .query_row(
                    "SELECT COUNT(DISTINCT scope) FROM events WHERE recalled_at IS NULL AND scope <> 'self'",
                    [],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let active_reminders: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM worker_tasks WHERE status = 'SCHEDULED' AND run_at IS NOT NULL",
                    [],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            let (gate_decisions_total, gate_decisions_labeled): (i64, i64) = conn
                .query_row(
                    "SELECT COUNT(*), COUNT(label) FROM gate_decisions",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap_or((0, 0));

            Ok(OverviewSnapshot {
                today_day_utc: today,
                days: clamped_days,
                today_calls: today_pt.calls,
                today_error_calls: today_pt.error_calls,
                today_input_tokens: today_pt.input_tokens,
                today_cached_tokens: today_pt.cached_tokens,
                today_output_tokens: today_pt.output_tokens,
                today_cache_hit_pct: today_pt.cache_hit_pct,
                today_cost_micro_usd: today_pt.est_cost_micro_usd,
                period_calls,
                period_cost_micro_usd,
                active_scopes,
                active_reminders,
                gate_decisions_total,
                gate_decisions_labeled,
                daily_series,
            })
        })
    }

    pub fn query_usage(
        &self,
        now_ms: i64,
        days: u32,
        scope_filter: Option<&str>,
        role_filter: Option<&str>,
        limit: usize,
    ) -> Result<UsageQueryResult, MemoryError> {
        let clamped_days = days.clamp(1, 90);
        let clamped_limit = limit.clamp(1, 200) as i64;
        let today = utc_day_bucket(now_ms);
        let start_day = today.saturating_sub(i64::from(clamped_days - 1));
        let scope_param = scope_filter.map(str::trim).filter(|s| !s.is_empty());
        let role_param = role_filter.map(str::trim).filter(|s| !s.is_empty());

        self.with_readonly(|conn| {
            let mut b_stmt = conn.prepare(
                "SELECT scope, role, model,
                        COALESCE(SUM(call_count), 0),
                        COALESCE(SUM(error_calls), 0),
                        COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(cached_tokens), 0),
                        COALESCE(SUM(output_tokens), 0),
                        COALESCE(SUM(est_cost_micro_usd), 0)
                 FROM llm_usage_daily_rollup
                 WHERE day_utc >= ?1
                   AND (?2 IS NULL OR scope = ?2)
                   AND (?3 IS NULL OR role = ?3)
                 GROUP BY scope, role, model
                 ORDER BY SUM(est_cost_micro_usd) DESC, SUM(call_count) DESC
                 LIMIT 200",
            )?;
            let breakdown = b_stmt
                .query_map(params![start_day, scope_param, role_param], |r| {
                    let input_tokens: i64 = r.get(5)?;
                    let cached_tokens: i64 = r.get(6)?;
                    let cache_hit_pct = if input_tokens > 0 {
                        (cached_tokens as f64 / input_tokens as f64) * 100.0
                    } else {
                        0.0
                    };
                    Ok(UsageBreakdownRow {
                        scope: r.get(0)?,
                        role: r.get(1)?,
                        model: r.get(2)?,
                        calls: r.get(3)?,
                        error_calls: r.get(4)?,
                        input_tokens,
                        cached_tokens,
                        output_tokens: r.get(7)?,
                        cache_hit_pct,
                        est_cost_micro_usd: r.get(8)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;

            let mut r_stmt = conn.prepare(
                "SELECT usage_id, ts, day_utc, run_id, scope, call_purpose, role, profile_id, model,
                        input_tokens, cached_tokens, cache_write_tokens, output_tokens,
                        cache_hit_pct, latency_ms, post_debounce_ms, gate_action,
                        est_cost_micro_usd, status
                 FROM llm_usage_log
                 WHERE day_utc >= ?1
                   AND (?2 IS NULL OR scope = ?2)
                   AND (?3 IS NULL OR role = ?3)
                 ORDER BY ts DESC, usage_id DESC
                 LIMIT ?4",
            )?;
            let recent = r_stmt
                .query_map(
                    params![start_day, scope_param, role_param, clamped_limit],
                    |r| {
                        Ok(UsageLogRow {
                            id: r.get(0)?,
                            ts: r.get(1)?,
                            day_utc: r.get(2)?,
                            run_id: r.get(3)?,
                            scope: r.get(4)?,
                            call_purpose: r.get(5)?,
                            role: r.get(6)?,
                            profile_id: r.get(7)?,
                            model: r.get(8)?,
                            input_tokens: r.get(9)?,
                            cached_tokens: r.get(10)?,
                            cache_write_tokens: r.get(11)?,
                            output_tokens: r.get(12)?,
                            cache_hit_pct: r.get(13)?,
                            latency_ms: r.get(14)?,
                            post_debounce_ms: r.get(15)?,
                            gate_action: r.get(16)?,
                            est_cost_micro_usd: r.get(17)?,
                            status: r.get(18)?,
                        })
                    },
                )?
                .collect::<Result<Vec<_>, _>>()?;

            Ok(UsageQueryResult {
                days: clamped_days,
                breakdown,
                recent,
            })
        })
    }

    pub fn query_scopes(&self, now_ms: i64) -> Result<Vec<ScopeSummaryRow>, MemoryError> {
        let today = utc_day_bucket(now_ms);
        self.with_readonly(|conn| {
            let mut stmt = conn.prepare(
                "SELECT e.scope,
                        COUNT(*) AS msg_count,
                        MAX(e.ts) AS last_ts,
                        (SELECT COUNT(*) FROM worker_tasks wt
                         WHERE wt.scope = e.scope AND wt.status = 'SCHEDULED' AND wt.run_at IS NOT NULL),
                        (SELECT rt.tag FROM room_tempo rt WHERE rt.scope = e.scope LIMIT 1),
                        (SELECT COALESCE(SUM(u.est_cost_micro_usd), 0)
                         FROM llm_usage_daily_rollup u
                         WHERE u.scope = e.scope AND u.day_utc = ?1)
                 FROM events e
                 WHERE e.recalled_at IS NULL AND e.scope <> 'self'
                 GROUP BY e.scope
                 ORDER BY last_ts DESC
                 LIMIT 200",
            )?;
            let rows = stmt
                .query_map(params![today], |r| {
                    let scope_key: String = r.get(0)?;
                    let parsed = ActiveScope::try_from(scope_key.clone()).ok();
                    let stem = scope_key.replace('/', "__");
                    let platform = parsed
                        .as_ref()
                        .map(|s| s.platform().to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    Ok(ScopeSummaryRow {
                        scope: scope_key,
                        stem,
                        platform,
                        message_count: r.get(1)?,
                        last_ts: r.get(2)?,
                        active_reminders: r.get(3)?,
                        tempo_tag: r.get(4)?,
                        today_cost_micro_usd: r.get(5)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Reads recent non-recalled events for a scope (never leaks `recalled_at IS NOT NULL` rows
    /// and scrubs quoted reply snippets pointing at recalled/tombstoned events).
    pub fn query_scope_events(
        &self,
        scope_key: &str,
        limit: usize,
    ) -> Result<Vec<ScopeEventRow>, MemoryError> {
        let clamped_limit = limit.clamp(1, 200) as i64;
        self.with_readonly(|conn| {
            let mut stmt = conn.prepare(
                "SELECT e.seq, e.event_id, e.ts, e.actor_id, e.actor_name, e.trust_tier,
                        e.event_type, e.text_content, e.payload_json, e.reply_to_id,
                        CASE WHEN e.reply_to_id IS NOT NULL AND (
                            EXISTS(SELECT 1 FROM events r WHERE r.scope = e.scope AND r.event_id = e.reply_to_id AND r.recalled_at IS NOT NULL)
                            OR EXISTS(SELECT 1 FROM recall_tombstones rt WHERE rt.scope = e.scope AND rt.event_id = e.reply_to_id)
                        ) THEN 1 ELSE 0 END
                 FROM events e
                 WHERE e.scope = ?1
                   AND e.recalled_at IS NULL
                   AND e.event_type IN (
                     'message', 'poke', 'member_join', 'bot_reply',
                     'bot_followup', 'external_self_msg', 'compaction', 'worker_fold'
                   )
                 ORDER BY e.seq DESC
                 LIMIT ?2",
            )?;
            let mut rows = stmt
                .query_map(params![scope_key, clamped_limit], |r| {
                    let seq: i64 = r.get(0)?;
                    let event_id: String = r.get(1)?;
                    let ts: i64 = r.get(2)?;
                    let actor_id: String = r.get(3)?;
                    let actor_name: Option<String> = r.get(4)?;
                    let trust_tier: String = r.get(5)?;
                    let event_type: String = r.get(6)?;
                    let text_opt: Option<String> = r.get(7)?;
                    let payload_json: String = r.get(8)?;
                    let reply_to_id: Option<String> = r.get(9)?;
                    let reply_recalled: i64 = r.get(10)?;

                    let (atts, mut rc, fc, _) = parse_rich_payload(&payload_json);
                    if reply_recalled != 0
                        && let Some(rid) = reply_to_id.as_deref()
                    {
                        rc = Some(ReplyContext {
                            target_event_id: rid.to_string(),
                            unavailable_or_recalled: true,
                            ..Default::default()
                        });
                    }
                    let text = if atts.is_empty() && rc.is_none() && fc.is_none() {
                        text_opt.unwrap_or_default()
                    } else {
                        render_event_plain_summary(
                            text_opt.as_deref(),
                            &atts,
                            rc.as_ref(),
                            fc.as_ref(),
                        )
                        .unwrap_or_default()
                    };
                    Ok(ScopeEventRow {
                        seq,
                        event_id,
                        ts,
                        actor_id,
                        actor_name,
                        trust_tier,
                        event_type,
                        text,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            rows.reverse();
            Ok(rows)
        })
    }

    pub fn query_reminders(
        &self,
        scope_filter: Option<&str>,
        include_history: bool,
    ) -> Result<Vec<AdminReminderRow>, MemoryError> {
        let scope_param = scope_filter.map(str::trim).filter(|s| !s.is_empty());
        let status_clause = if include_history {
            "status IN ('SCHEDULED','RUNNING','FOLDED','CANCELLED','FAILED')"
        } else {
            "status IN ('SCHEDULED','RUNNING')"
        };
        self.with_readonly(|conn| {
            let sql = format!(
                "SELECT task_id, short_id, scope, channel_id, requester_id, effective_tier, goal,
                        schedule_kind, cron_expr, tz_spec, run_at, fire_count, max_fires,
                        expires_at, status, consecutive_failures, mention_targets_json
                 FROM worker_tasks
                 WHERE run_at IS NOT NULL
                   AND goal != '[REDACTED_BY_RECALL]'
                   AND {status_clause}
                   AND (?1 IS NULL OR scope = ?1)
                 ORDER BY CASE WHEN status IN ('SCHEDULED','RUNNING') THEN 0 ELSE 1 END, run_at ASC
                 LIMIT 200"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![scope_param], |r| {
                    let task_id: String = r.get(0)?;
                    let raw_short: String = r.get(1)?;
                    let short_id = if raw_short.trim().is_empty() {
                        crate::skills::cron::derive_reminder_short_id(&task_id)
                    } else {
                        raw_short
                    };
                    let targets_json: String = r.get(16)?;
                    let mention_targets: Vec<MentionTarget> =
                        serde_json::from_str(&targets_json).unwrap_or_default();
                    Ok(AdminReminderRow {
                        task_id,
                        short_id,
                        scope: r.get(2)?,
                        channel_id: r.get(3)?,
                        requester_id: r.get(4)?,
                        effective_tier: r.get(5)?,
                        goal: r.get(6)?,
                        schedule_kind: r.get(7)?,
                        cron_expr: r.get(8)?,
                        tz_spec: r.get(9)?,
                        run_at: r.get(10)?,
                        fire_count: r.get::<_, i64>(11)?.max(0) as u32,
                        max_fires: r.get::<_, i64>(12)?.max(1) as u32,
                        expires_at: r.get(13)?,
                        status: r.get(14)?,
                        consecutive_failures: r.get::<_, i64>(15)?.max(0) as u32,
                        mention_targets,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    pub fn query_gate_report_and_fit(
        &self,
        min_labels: usize,
    ) -> Result<GateReportResponse, MemoryError> {
        let rows = self.with_readonly(list_gate_decisions_conn)?;
        let report = GateReport::from_rows(&rows);
        let fit = GateCalibrationFit::from_rows(&rows, min_labels.max(1));

        let mut profile_patches = serde_json::Map::new();
        let mut mask_patches = serde_json::Map::new();
        for p in &fit.providers {
            let a_rounded = (p.platt_a * 1000.0).round() / 1000.0;
            let bias_rounded = (p.gate_bias * 1000.0).round() / 1000.0;
            profile_patches.insert(
                p.provider.clone(),
                serde_json::json!({
                    "calibration": {
                        "gate.action": {
                            "method": "platt",
                            "a": a_rounded,
                            "b": 0.0,
                        }
                    }
                }),
            );
            mask_patches.insert(
                p.provider.clone(),
                serde_json::json!({
                    "gateBias": bias_rounded,
                    "sufficientSamples": p.sufficient_samples,
                }),
            );
        }
        let recommended_patch = serde_json::json!({
            "modelQuirks": {
                "profiles": profile_patches,
            },
            "scopeMaskDefault": mask_patches,
        });
        Ok(GateReportResponse {
            respond_rate: report.respond_rate(),
            precision: report.precision(),
            miss_rate: report.miss_rate(),
            estimated_recall: report.estimated_recall(),
            report,
            fit,
            recommended_patch,
        })
    }

    pub fn query_gate_samples(
        &self,
        per_stratum: usize,
    ) -> Result<Vec<GateDecisionSample>, MemoryError> {
        let clamped = per_stratum.clamp(1, 50);
        self.with_readonly(|conn| sample_unlabeled_gate_decisions_conn(conn, clamped))
    }

    pub fn query_scope_jargon(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::jargon::ScopeJargonRow>, MemoryError> {
        self.with_readonly(|conn| {
            crate::memory::jargon::list_scope_jargon_conn(conn, scope_filter, status_filter, limit)
        })
    }

    pub fn query_turn_traces(
        &self,
        scope_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<TurnTraceRow>, MemoryError> {
        self.with_readonly(|conn| list_turn_traces_conn(conn, scope_filter, limit))
    }

    pub fn query_memory_facts(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryFactRow>, MemoryError> {
        self.with_readonly(|conn| list_memory_facts_conn(conn, scope_filter, status_filter, limit))
    }

    pub fn query_pending_approvals(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::store::PendingApprovalSummary>, MemoryError> {
        self.with_readonly(|conn| {
            crate::memory::store::list_pending_approvals_conn(
                conn,
                scope_filter,
                status_filter,
                limit,
            )
        })
    }

    pub fn query_wakeup_jobs(
        &self,
        scope_filter: Option<&str>,
        kind_filter: Option<crate::memory::store::WakeupJobKind>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::store::WakeupJobRow>, MemoryError> {
        self.with_readonly(|conn| {
            crate::memory::store::list_wakeup_jobs_conn(
                conn,
                scope_filter,
                kind_filter,
                status_filter,
                limit,
            )
        })
    }

    pub fn query_artifact_by_slug(
        &self,
        slug: &str,
    ) -> Result<Option<crate::memory::store::ArtifactRow>, MemoryError> {
        self.with_readonly(|conn| crate::memory::store::get_artifact_by_slug_conn(conn, slug))
    }

    pub fn query_artifacts(
        &self,
        scope_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::store::ArtifactRow>, MemoryError> {
        self.with_readonly(|conn| {
            crate::memory::store::list_artifacts_conn(conn, scope_filter, limit)
        })
    }

    pub fn query_skill_metrics(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::store::SkillMetricRow>, MemoryError> {
        self.with_readonly(|conn| {
            crate::memory::store::list_skill_metrics_conn(conn, scope_filter, status_filter, limit)
        })
    }

    pub fn query_scope_expressions(
        &self,
        scope_filter: Option<&str>,
        status_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<crate::memory::expressions::ScopeExpressionRow>, MemoryError> {
        self.with_readonly(|conn| {
            Ok(crate::memory::expressions::list_scope_expressions_in_conn(
                conn,
                scope_filter,
                status_filter,
                limit,
            )?)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::firewall::ScopeFirewall;
    use crate::telemetry::LlmUsageRecord;
    use tempfile::tempdir;

    #[test]
    fn on_disk_read_pool_enforces_query_only_and_reads_wal_concurrently() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("martin.db");
        let wiki_root = dir.path().join("wiki");
        let store = Arc::new(
            ScopedMemoryStore::open(&db_path, &wiki_root, ScopeFirewall::default()).unwrap(),
        );

        let pool = WebReadPool::open(Arc::clone(&store)).unwrap();
        assert!(pool.has_dedicated_readonly_conns());

        // Attempting any write on the read-only pool MUST fail with SQLite READONLY error!
        let write_attempt = pool.with_readonly(|conn| {
            conn.execute(
                "INSERT INTO llm_usage_daily_rollup
                 (day_utc, scope, role, model, call_count, error_calls, input_tokens, cached_tokens,
                  cache_write_tokens, output_tokens, est_cost_micro_usd)
                 VALUES (20000, 'global', 'fast', 'test', 1, 0, 10, 0, 0, 5, 1)",
                [],
            )?;
            Ok(())
        });
        assert!(
            write_attempt.is_err(),
            "WebReadPool MUST enforce PRAGMA query_only = ON"
        );

        // Concurrent write through primary ScopedMemoryStore becomes immediately visible on WAL read pool.
        let ts = 1_765_300_000_000i64;
        let rec = LlmUsageRecord::build(
            ts,
            None,
            "fast",
            "deepseek-chat",
            "deepseek-chat",
            1_000,
            800,
            0,
            100,
            320,
            None,
            "ok",
        );
        store.insert_llm_usage_batch(&[rec]).unwrap();

        let ov = pool.query_overview(ts, 7).unwrap();
        assert_eq!(ov.today_calls, 1);
        assert_eq!(ov.today_input_tokens, 1_000);
        assert_eq!(ov.today_cached_tokens, 800);
        assert!((ov.today_cache_hit_pct - 80.0).abs() < 1e-6);
    }
}
