//! Long-term continuity: what the bot said about itself (`self_claims`) and how well it knows
//! people (`actor_closeness`).
//!
//! Self-claims live outside `memory_facts` on purpose. That ledger only accepts evidence from
//! people, and keeping the bot's own words in another table means no exception to that rule.

use super::*;
use crate::memory::dreaming::sanitize_for_markdown_prompt;
use serde::Deserialize;

const DAY_MS: i64 = 86_400_000;
const MAX_CLAIM_CHARS: usize = 160;
const MAX_CLAIMS_PER_SCOPE: i64 = 40;
const MAX_CLAIMS_PER_BATCH: usize = 8;

/// Closeness looks at this many days of shared history.
const CLOSENESS_WINDOW_DAYS: i64 = 60;
/// Distinct days of talking needed for levels 1, 2 and 3.
const CLOSENESS_DAYS: [i64; 3] = [3, 8, 20];
const CLOSENESS_RISE_MS: i64 = 7 * DAY_MS;
const CLOSENESS_FADE_MS: i64 = 30 * DAY_MS;
/// A person the bot was annoyed by or guarded with this recently doesn't get past level 1.
const FRICTION_MEMORY_MS: i64 = 14 * DAY_MS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelfClaim {
    pub claim_id: i64,
    pub claim: String,
    pub said_at: i64,
}

/// One message the bot sent, with the message it was answering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BotStatement {
    pub seq: i64,
    pub event_id: String,
    pub ts: i64,
    pub text: String,
    pub prompt_event_id: Option<String>,
    pub prompt_text: Option<String>,
}

/// One claim proposed by Dreaming.
#[derive(Debug, Clone, Deserialize)]
pub struct SelfClaimInput {
    pub claim: String,
    pub evidence_seq: i64,
    /// Earlier claim this one takes the place of.
    #[serde(default)]
    pub replaces: Option<i64>,
}

fn bot_statements_in_conn(
    conn: &Connection,
    scope_key: &str,
    after_seq: i64,
    up_to_seq: i64,
) -> Result<Vec<BotStatement>, rusqlite::Error> {
    // A follow-up bubble has no reply target of its own; it belongs to the reply before it.
    let mut stmt = conn.prepare(
        "SELECT e.seq, e.event_id, e.ts, e.text_content,
                CASE WHEN e.event_type = 'bot_followup' THEN (
                  SELECT r.reply_to_id FROM events r
                  WHERE r.scope = e.scope AND r.event_type = 'bot_reply' AND r.seq < e.seq
                  ORDER BY r.seq DESC LIMIT 1
                ) ELSE e.reply_to_id END
         FROM events e
         WHERE e.scope = ?1 AND e.seq > ?2 AND e.seq <= ?3
           AND e.event_type IN ('bot_reply', 'bot_followup')
           AND e.recalled_at IS NULL
           AND e.text_content IS NOT NULL
           AND e.text_content NOT LIKE '<sticker%'
         ORDER BY e.seq DESC LIMIT 24",
    )?;
    let rows: Vec<BotStatement> = stmt
        .query_map(params![scope_key, after_seq, up_to_seq], |r| {
            Ok(BotStatement {
                seq: r.get(0)?,
                event_id: r.get(1)?,
                ts: r.get(2)?,
                text: r.get(3)?,
                prompt_event_id: r.get(4)?,
                prompt_text: None,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;

    let mut out = Vec::with_capacity(rows.len());
    for mut row in rows.into_iter().rev() {
        if let Some(prompt_id) = row.prompt_event_id.as_deref().filter(|p| !p.is_empty()) {
            let prompt: Option<(Option<String>, String, Option<i64>)> = conn
                .query_row(
                    "SELECT text_content, trust_tier, recalled_at FROM events
                     WHERE scope = ?1 AND event_id = ?2",
                    params![scope_key, prompt_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            // Skip answers to recalled messages, and to people the bot has no reason to trust.
            match prompt {
                Some((text, tier, None)) if parse_trust_tier(&tier) >= TrustTier::Member => {
                    row.prompt_text = text;
                }
                _ => continue,
            }
        }
        out.push(row);
    }
    Ok(out)
}

/// Removes claims made in, or in answer to, a recalled message.
pub(super) fn forget_self_claims_for_event_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope_key: &str,
    event_id: &str,
) -> Result<usize, rusqlite::Error> {
    tx.execute(
        "DELETE FROM self_claims
         WHERE scope = ?1 AND (bot_event_id = ?2 OR prompt_event_id = ?2)",
        params![scope_key, event_id],
    )
}

/// The level after this check, or `None` to leave it. Moves one step at a time: up at most once a
/// week, down at most once a month.
fn next_closeness(level: u8, changed_at: i64, target: u8, now_ts: i64) -> Option<u8> {
    let since = now_ts.saturating_sub(changed_at);
    if target > level && since >= CLOSENESS_RISE_MS {
        Some(level + 1)
    } else if target < level && since >= CLOSENESS_FADE_MS {
        Some(level - 1)
    } else {
        None
    }
}

impl ScopedMemoryStore {
    /// What the bot said in `scope` after `after_seq`, up to and including `up_to_seq`.
    pub fn load_bot_statements(
        &self,
        scope: &ActiveScope,
        after_seq: i64,
        up_to_seq: i64,
    ) -> Result<Vec<BotStatement>, MemoryError> {
        Ok(bot_statements_in_conn(
            &self.lock_conn(),
            &scope.to_key(),
            after_seq,
            up_to_seq,
        )?)
    }

    /// Stores claims whose evidence is one of the bot's own, unrecalled messages in the given range.
    /// Returns how many were stored or refreshed.
    pub fn apply_self_claims(
        &self,
        scope: &ActiveScope,
        after_seq: i64,
        up_to_seq: i64,
        claims: &[SelfClaimInput],
        forbidden_terms: &[String],
    ) -> Result<usize, MemoryError> {
        let scope_key = scope.to_key();
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let statements = bot_statements_in_conn(&tx, &scope_key, after_seq, up_to_seq)?;
        let mut stored = 0;
        for input in claims.iter().take(MAX_CLAIMS_PER_BATCH) {
            let Some(said) = statements.iter().find(|s| s.seq == input.evidence_seq) else {
                continue;
            };
            let claim: String = sanitize_for_markdown_prompt(&input.claim)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(MAX_CLAIM_CHARS)
                .collect();
            if claim.is_empty()
                || crate::persona::is_persona_override_directive(&claim)
                || crate::persona::text_hits_forbidden_terms(&claim, forbidden_terms)
            {
                continue;
            }
            if let Some(old) = input.replaces {
                tx.execute(
                    "DELETE FROM self_claims WHERE scope = ?1 AND claim_id = ?2",
                    params![scope_key, old],
                )?;
            }
            tx.execute(
                "DELETE FROM self_claims WHERE scope = ?1 AND LOWER(claim) = LOWER(?2)",
                params![scope_key, claim],
            )?;
            tx.execute(
                "INSERT INTO self_claims (scope, claim, bot_event_id, prompt_event_id, seq, said_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    scope_key,
                    claim,
                    said.event_id,
                    said.prompt_event_id,
                    said.seq,
                    said.ts
                ],
            )?;
            stored += 1;
        }
        tx.execute(
            "DELETE FROM self_claims
             WHERE scope = ?1 AND claim_id NOT IN (
               SELECT claim_id FROM self_claims WHERE scope = ?1
               ORDER BY said_at DESC, claim_id DESC LIMIT ?2
             )",
            params![scope_key, MAX_CLAIMS_PER_SCOPE],
        )?;
        tx.commit()?;
        Ok(stored)
    }

    /// Claims made in exactly this scope, newest first. `as_of_seq` hides later ones in replays.
    pub fn list_self_claims(
        &self,
        scope: &ActiveScope,
        as_of_seq: Option<i64>,
    ) -> Result<Vec<SelfClaim>, MemoryError> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT claim_id, claim, said_at FROM self_claims
             WHERE scope = ?1 AND seq <= ?2
             ORDER BY said_at DESC, claim_id DESC",
        )?;
        let rows = stmt
            .query_map(
                params![scope.to_key(), as_of_seq.unwrap_or(i64::MAX)],
                |r| {
                    Ok(SelfClaim {
                        claim_id: r.get(0)?,
                        claim: r.get(1)?,
                        said_at: r.get(2)?,
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Closeness (`1..=3`) of the given people in `scope`. People at level 0 are left out.
    pub fn load_closeness(
        &self,
        scope: &ActiveScope,
        actor_ids: &[String],
    ) -> Result<HashMap<String, u8>, MemoryError> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare(
            "SELECT level FROM actor_closeness WHERE scope = ?1 AND actor_id = ?2 AND level > 0",
        )?;
        let mut out = HashMap::new();
        for id in actor_ids {
            if let Some(level) = stmt
                .query_row(params![scope.to_key(), id], |r| r.get::<_, u8>(0))
                .optional()?
            {
                out.insert(id.clone(), level);
            }
        }
        Ok(out)
    }

    /// The closest anyone in `scope` is. In a private chat that is the person it is with.
    pub fn highest_closeness(&self, scope: &ActiveScope) -> Result<u8, MemoryError> {
        Ok(self.lock_conn().query_row(
            "SELECT COALESCE(MAX(level), 0) FROM actor_closeness WHERE scope = ?1",
            params![scope.to_key()],
            |r| r.get(0),
        )?)
    }

    pub fn list_closeness_scopes(&self) -> Result<Vec<ActiveScope>, MemoryError> {
        let conn = self.lock_conn();
        let mut stmt = conn.prepare("SELECT DISTINCT scope FROM actor_closeness")?;
        let keys = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(keys
            .into_iter()
            .filter_map(|k| ActiveScope::try_from(k).ok())
            .collect())
    }

    /// Re-reads how many days the bot and each person talked lately and moves their closeness one
    /// step where it is due. Returns how many levels changed.
    pub fn refresh_closeness(
        &self,
        scope: &ActiveScope,
        now_ts: i64,
    ) -> Result<usize, MemoryError> {
        let scope_key = scope.to_key();
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        let mut days: HashMap<String, i64> = {
            let mut stmt = tx.prepare(
                "SELECT m.actor_id, COUNT(DISTINCT r.ts / 86400000)
                 FROM events r
                 JOIN events m ON m.scope = r.scope AND m.event_id = r.reply_to_id
                 WHERE r.scope = ?1 AND r.event_type = 'bot_reply' AND r.ts >= ?2
                   AND r.recalled_at IS NULL
                   AND m.recalled_at IS NULL
                   AND m.event_type = 'message'
                   AND m.trust_tier IN ('OWNER', 'TRUSTED', 'MEMBER')
                 GROUP BY m.actor_id",
            )?;
            stmt.query_map(
                params![scope_key, now_ts - CLOSENESS_WINDOW_DAYS * DAY_MS],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?
            .collect::<Result<_, _>>()?
        };
        let known: HashMap<String, (u8, i64)> = {
            let mut stmt = tx.prepare(
                "SELECT actor_id, level, updated_ts FROM actor_closeness WHERE scope = ?1",
            )?;
            stmt.query_map(params![scope_key], |r| {
                Ok((r.get(0)?, (r.get(1)?, r.get(2)?)))
            })?
            .collect::<Result<_, _>>()?
        };
        for actor in known.keys() {
            days.entry(actor.clone()).or_insert(0);
        }

        let mut changed = 0;
        for (actor, active_days) in days {
            let Some(&(level, changed_at)) = known.get(&actor) else {
                tx.execute(
                    "INSERT INTO actor_closeness (scope, actor_id, level, updated_ts)
                     VALUES (?1, ?2, 0, ?3)",
                    params![scope_key, actor, now_ts],
                )?;
                continue;
            };
            let mut target = CLOSENESS_DAYS
                .iter()
                .filter(|&&needed| active_days >= needed)
                .count() as u8;
            let friction: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM actor_stance
                 WHERE scope = ?1 AND actor_id = ?2 AND tag IN ('annoyed', 'guarded')
                   AND level > 0 AND updated_ts >= ?3)",
                params![scope_key, actor, now_ts - FRICTION_MEMORY_MS],
                |r| r.get(0),
            )?;
            if friction {
                target = target.min(1);
            }
            if let Some(next) = next_closeness(level, changed_at, target, now_ts) {
                tx.execute(
                    "UPDATE actor_closeness SET level = ?3, updated_ts = ?4
                     WHERE scope = ?1 AND actor_id = ?2",
                    params![scope_key, actor, next, now_ts],
                )?;
                changed += 1;
            } else if level == 0 && active_days == 0 {
                tx.execute(
                    "DELETE FROM actor_closeness WHERE scope = ?1 AND actor_id = ?2",
                    params![scope_key, actor],
                )?;
            }
        }
        tx.commit()?;
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{InboundEvent, InboundEventKind};
    use crate::harness::firewall::ScopeFirewall;

    fn store() -> (tempfile::TempDir, ScopedMemoryStore) {
        let dir = tempfile::tempdir().unwrap();
        let store =
            ScopedMemoryStore::open_in_memory(dir.path(), ScopeFirewall::default()).unwrap();
        (dir, store)
    }

    fn say(store: &ScopedMemoryStore, scope: &ActiveScope, id: &str, tier: TrustTier, ts: i64) {
        let event = InboundEvent {
            event_id: id.into(),
            seq: None,
            ts,
            platform: "qq".into(),
            scope: scope.clone(),
            channel_id: "1".into(),
            actor_id: "u1".into(),
            actor_name: "Ann".into(),
            trust_tier: tier,
            kind: InboundEventKind::Message,
            text: Some("do you have pets?".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: vec![],
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        store.append_inbound_event(&event, 0.5).unwrap();
    }

    fn claim(text: &str, evidence_seq: i64, replaces: Option<i64>) -> SelfClaimInput {
        SelfClaimInput {
            claim: text.into(),
            evidence_seq,
            replaces,
        }
    }

    #[test]
    fn self_claims_need_the_bots_own_words_and_vanish_with_them() {
        let (_dir, store) = store();
        let group = ActiveScope::group("qq", "1").unwrap();
        let dm = ActiveScope::private("qq", "u1").unwrap();
        let reply = |scope: &ActiveScope, to: &str, id: &str, ts| {
            store
                .append_bot_reply_with_id(scope, "1", Some(to), Some(id), "i have a cat", ts)
                .unwrap()
        };
        let apply = |scope: &ActiveScope, claims: &[SelfClaimInput]| {
            store
                .apply_self_claims(scope, 0, i64::MAX, claims, &["taboo".into()])
                .unwrap()
        };
        let texts = |scope: &ActiveScope| -> Vec<String> {
            let claims = store.list_self_claims(scope, None).unwrap();
            claims.into_iter().map(|c| c.claim).collect()
        };

        say(&store, &group, "q1", TrustTier::Member, 1_000);
        say(&store, &group, "q2", TrustTier::Unknown, 1_100);
        let cat = reply(&group, "q1", "b1", 1_200);
        let bubble = store
            .append_bot_followup_with_id(&group, "1", Some("b2"), "she's called Miso", 1_300)
            .unwrap();
        let to_stranger = reply(&group, "q2", "b3", 1_400);
        let to_stranger_too = store
            .append_bot_followup_with_id(&group, "1", Some("b4"), "she's called Miso", 1_500)
            .unwrap();
        // The person's own message, an answer to a stranger, a made-up seq and banned text.
        assert_eq!(
            apply(
                &group,
                &[
                    claim("has a cat", cat - 2, None),
                    claim("has a cat", to_stranger, None),
                    claim("has a cat", to_stranger_too, None),
                    claim("has a cat", 999, None),
                    claim("taboo", cat, None),
                ]
            ),
            0
        );
        assert_eq!(apply(&group, &[claim("has a cat", cat, None)]), 1);
        assert_eq!(apply(&group, &[claim("Has a cat", cat, None)]), 1);
        assert_eq!(
            texts(&group),
            ["Has a cat"],
            "a repeat isn't a second claim"
        );
        assert!(texts(&dm).is_empty(), "claims stay where they were made");

        let old = store.list_self_claims(&group, None).unwrap()[0].claim_id;
        apply(&dm, &[claim("hijack", cat, Some(old))]);
        assert_eq!(
            texts(&group),
            ["Has a cat"],
            "another scope can't replace it"
        );
        apply(&group, &[claim("has a cat called Miso", cat, Some(old))]);
        assert_eq!(texts(&group), ["has a cat called Miso"]);

        // Bot messages still can't back a fact about anyone.
        for subject in ["@u1", "self", "entity:cat"] {
            let op = FactOpInput {
                op: FactOpKind::Assert,
                subject: subject.into(),
                predicate: "has_pet".into(),
                object_entity: None,
                object_value: "cat".into(),
                cardinality: FactCardinality::Multi,
                valid_from_ms: None,
                valid_from_iso: None,
                valid_to_ms: None,
                valid_to_iso: None,
                evidence_seqs: vec![cat, bubble],
                evidence_event_ids: vec!["b1".into()],
                confidence: 0.9,
            };
            let summary = store
                .apply_fact_ops_batch(&group, &[op], &[], &[], 2_000)
                .unwrap();
            assert_eq!((summary.asserted, summary.contested), (0, 0), "{subject}");
        }

        // Recalling the question removes the answer, also when it came in a second bubble.
        assert_eq!(
            apply(&group, &[claim("the cat sleeps a lot", bubble, None)]),
            1
        );
        assert_eq!(texts(&group).len(), 2);
        store
            .tombstone_recall(&group, "q1", "u1", TrustTier::Member, 3_000)
            .unwrap();
        assert!(texts(&group).is_empty());
        assert_eq!(apply(&group, &[claim("has a cat", cat, None)]), 0);
    }

    #[test]
    fn closeness_grows_by_the_week_and_fades_by_the_month() {
        let (_dir, store) = store();
        let scope = ActiveScope::group("qq", "1").unwrap();
        let ids = ["u1".to_string()];
        let level = || {
            store
                .load_closeness(&scope, &ids)
                .unwrap()
                .get("u1")
                .copied()
                .unwrap_or(0)
        };
        let start = 1_700_000_000_000;
        let mut history = Vec::new();
        // A chat every day for 30 days.
        for day in 0..30 {
            let ts = start + day * DAY_MS;
            say(&store, &scope, &format!("m{day}"), TrustTier::Member, ts);
            store
                .append_bot_reply_with_id(
                    &scope,
                    "1",
                    Some(&format!("m{day}")),
                    Some(&format!("b{day}")),
                    "hey",
                    ts + 1,
                )
                .unwrap();
            store.refresh_closeness(&scope, ts + 2).unwrap();
            // Running Dreaming more often doesn't speed it up.
            assert_eq!(store.refresh_closeness(&scope, ts + 3).unwrap(), 0);
            history.push(level());
        }
        assert_eq!((history[6], history[7], history[29]), (0, 1, 3));
        assert!(history.windows(2).all(|w| w[1] - w[0] <= 1));

        // Then silence.
        let mut faded_after = None;
        for day in 30..400 {
            store
                .refresh_closeness(&scope, start + day * DAY_MS)
                .unwrap();
            if level() == 0 {
                faded_after = Some(day - 30);
                break;
            }
        }
        assert!((90..240).contains(&faded_after.unwrap()), "{faded_after:?}");
    }

    #[test]
    fn strangers_and_friction_hold_closeness_back() {
        assert_eq!(next_closeness(1, 0, 3, CLOSENESS_RISE_MS), Some(2));
        assert_eq!(next_closeness(1, 0, 3, CLOSENESS_RISE_MS - 1), None);
        assert_eq!(next_closeness(2, 0, 1, CLOSENESS_FADE_MS - 1), None);
        assert_eq!(next_closeness(2, 0, 0, CLOSENESS_FADE_MS), Some(1));
        assert_eq!(next_closeness(2, 0, 2, i64::MAX), None);

        let (_dir, store) = store();
        let scope = ActiveScope::group("qq", "1").unwrap();
        say(&store, &scope, "m1", TrustTier::Unknown, 1_000);
        store
            .append_bot_reply_with_id(&scope, "1", Some("m1"), Some("b1"), "hey", 1_001)
            .unwrap();
        store.refresh_closeness(&scope, 2_000).unwrap();
        assert!(store.list_closeness_scopes().unwrap().is_empty());
    }

    #[test]
    fn recalled_user_messages_do_not_count_toward_closeness() {
        let (_dir, store) = store();
        let scope = ActiveScope::group("qq", "1").unwrap();
        let ids = ["u1".to_string()];
        let start = 1_700_000_000_000;
        for day in 0..10 {
            let ts = start + day * DAY_MS;
            let msg_id = format!("m{day}");
            say(&store, &scope, &msg_id, TrustTier::Member, ts);
            store
                .append_bot_reply_with_id(
                    &scope,
                    "1",
                    Some(&msg_id),
                    Some(&format!("b{day}")),
                    "hey",
                    ts + 1,
                )
                .unwrap();
            store
                .tombstone_recall(&scope, &msg_id, "u1", TrustTier::Member, ts + 2)
                .unwrap();
            store.refresh_closeness(&scope, ts + 3).unwrap();
        }
        assert!(store.load_closeness(&scope, &ids).unwrap().is_empty());
        assert!(store.list_closeness_scopes().unwrap().is_empty());
    }
}
