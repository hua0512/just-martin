//! Things people said they were going to do, which the persona may ask about once.
//!
//! A plan lives only in its `ProactiveFollowup` wakeup job, not in `memory_facts`: an `ACTIVE` fact
//! can't have an end date, and a plan is worthless a day after it happened. Recalling the message
//! cancels the job and blanks the plan like any other job.

use super::wakeup::list_wakeup_jobs_conn;
use super::*;

/// Waiting follow-ups per scope, so a busy week doesn't turn into an interrogation.
pub const MAX_PENDING_FOLLOWUPS: usize = 3;
/// Two plans of one person this close together are treated as one.
const SAME_PLAN_MS: i64 = 2 * 3_600_000;

/// One line of chat, oldest first, bot messages included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatLine {
    pub seq: i64,
    pub event_id: String,
    pub channel_id: String,
    pub actor_id: String,
    pub actor_name: String,
    pub trust_tier: TrustTier,
    pub ts: i64,
    pub text: String,
    /// Written by a person the bot trusts at least as a member, in their own words.
    pub first_hand: bool,
}

/// Payload of a `ProactiveFollowup` job.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FollowupPlan {
    pub person: String,
    pub summary: String,
    pub event_ts: i64,
}

#[derive(Debug, Clone)]
pub struct NewFollowup {
    pub channel_id: String,
    pub actor_id: String,
    pub tier: TrustTier,
    pub plan: FollowupPlan,
    pub run_at: i64,
    pub tz_spec: String,
    pub source_event_ids: Vec<String>,
}

impl WakeupJobRow {
    pub fn followup_plan(&self) -> Option<FollowupPlan> {
        serde_json::from_str(&self.payload_json).ok()
    }
}

impl ScopedMemoryStore {
    /// The last `limit` messages of `scope` with `after_seq < seq <= up_to_seq` and `ts >= since_ts`.
    pub fn load_chat_lines(
        &self,
        scope: &ActiveScope,
        after_seq: i64,
        up_to_seq: i64,
        since_ts: i64,
        limit: usize,
    ) -> Result<Vec<ChatLine>, MemoryError> {
        self.with_read_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT seq, event_id, channel_id, actor_id, COALESCE(actor_name, actor_id),
                        trust_tier, ts, text_content, payload_json, event_type = 'message'
                 FROM events
                 WHERE scope = ?1 AND seq > ?2 AND seq <= ?3 AND ts >= ?4
                   AND event_type IN ('message', 'bot_reply', 'bot_followup')
                   AND recalled_at IS NULL AND text_content IS NOT NULL
                   AND text_content NOT LIKE '<sticker%'
                 ORDER BY seq DESC LIMIT ?5",
            )?;
            let mut lines = stmt
                .query_map(
                    params![scope.to_key(), after_seq, up_to_seq, since_ts, limit as i64],
                    |r| {
                        let trust_tier = parse_trust_tier(&r.get::<_, String>(5)?);
                        let payload: String = r.get(8)?;
                        Ok(ChatLine {
                            seq: r.get(0)?,
                            event_id: r.get(1)?,
                            channel_id: r.get(2)?,
                            actor_id: r.get(3)?,
                            actor_name: r.get(4)?,
                            trust_tier,
                            ts: r.get(6)?,
                            text: r.get(7)?,
                            first_hand: r.get::<_, bool>(9)?
                                && trust_tier >= TrustTier::Member
                                && trust_tier != TrustTier::Bot
                                && !is_forwarded_payload(&payload),
                        })
                    },
                )?
                .collect::<Result<Vec<_>, _>>()?;
            lines.reverse();
            Ok(lines)
        })
    }

    /// Follow-ups waiting in `scope`, soonest first.
    pub fn list_pending_followups(
        &self,
        scope: &ActiveScope,
    ) -> Result<Vec<WakeupJobRow>, MemoryError> {
        self.list_wakeup_jobs(
            Some(&scope.to_key()),
            Some(WakeupJobKind::ProactiveFollowup),
            Some("SCHEDULED"),
            200,
        )
    }

    /// Schedules one follow-up. `false` when this message already led to one, the person already
    /// has one around that time, or the scope has enough waiting.
    pub fn schedule_followup(
        &self,
        scope: &ActiveScope,
        new: &NewFollowup,
        now_ts: i64,
    ) -> Result<bool, MemoryError> {
        let known = {
            let conn = self.lock_conn();
            list_wakeup_jobs_conn(
                &conn,
                Some(&scope.to_key()),
                Some(WakeupJobKind::ProactiveFollowup),
                None,
                200,
            )?
        };
        let waiting = known.iter().filter(|j| j.status == "SCHEDULED").count();
        let duplicate = known.iter().any(|j| {
            j.status != "CANCELLED"
                && (j
                    .source_event_ids
                    .iter()
                    .any(|id| new.source_event_ids.contains(id))
                    || (j.requester_id == new.actor_id
                        && j.followup_plan().is_some_and(|p| {
                            (p.event_ts - new.plan.event_ts).abs() < SAME_PLAN_MS
                        })))
        });
        if duplicate || waiting >= MAX_PENDING_FOLLOWUPS {
            return Ok(false);
        }
        let job = NewWakeupJob {
            kind: WakeupJobKind::ProactiveFollowup,
            scope: scope.to_key(),
            channel_id: new.channel_id.clone(),
            requester_id: new.actor_id.clone(),
            effective_tier: new.tier,
            schedule_kind: "once".into(),
            cron_expr: None,
            tz_spec: new.tz_spec.clone(),
            run_at: new.run_at,
            payload_json: serde_json::to_string(&new.plan).unwrap_or_default(),
            source_event_ids: new.source_event_ids.clone(),
            deliver_if_changed: false,
            max_fires: 1,
        };
        match self.insert_wakeup_job(&job, now_ts) {
            Ok(_) => Ok(true),
            // Recalled while Dreaming was reading it.
            Err(MemoryError::PolicyViolation(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }
}
