//! Zone 4 blocks for long-term continuity: what the persona said about itself, and how well it
//! knows the people it is talking to.

use super::*;
use crate::memory::store::SelfClaim;
use crate::persona::{ClosenessEffect, ClosenessPolicy, PROACTIVE_DM_MIN_CLOSENESS};

const MAX_SHOWN_CLAIMS: usize = 8;
/// Gate nudge per closeness level: at most +0.15 at level 3.
const CLOSENESS_GATE_STEP: f64 = 0.05;

pub(super) fn closeness_gate_bias(policy: &ClosenessPolicy, level: u8) -> f64 {
    if policy.affects(ClosenessEffect::Gate) {
        f64::from(level.min(3)) * CLOSENESS_GATE_STEP
    } else {
        0.0
    }
}

pub(super) fn render_self_claims(claims: &[SelfClaim], query_terms: &[String]) -> Option<String> {
    if claims.is_empty() {
        return None;
    }
    let mut ranked: Vec<(usize, &SelfClaim)> = claims
        .iter()
        .map(|c| {
            let text = c.claim.to_lowercase();
            let hits = query_terms
                .iter()
                .filter(|t| text.contains(t.as_str()))
                .count();
            (hits, c)
        })
        .collect();
    // Stable, so equally relevant claims stay newest first.
    ranked.sort_by_key(|(hits, _)| std::cmp::Reverse(*hits));
    let lines: Vec<String> = ranked
        .iter()
        .take(MAX_SHOWN_CLAIMS)
        .map(|(_, c)| format!("- {}", escape_xml_text(&c.claim)))
        .collect();
    Some(xml_block(
        "self_claims",
        &format!(
            "Things you have said about yourself here before. Stay consistent with them, but don't bring them up for no reason. Where they disagree with your character description, the description is right.\n{}",
            lines.join("\n")
        ),
    ))
}

pub(super) fn render_closeness(people: &[(String, String, u8)]) -> Option<String> {
    let lines: Vec<String> = people
        .iter()
        .filter_map(|(id, name, level)| {
            let word = match level {
                0 => return None,
                1 => "getting to know each other",
                2 => "friends",
                _ => "close friends",
            };
            Some(format!(
                "- {}: {word}",
                escape_xml_text(&format_actor_display(id, name))
            ))
        })
        .collect();
    (!lines.is_empty()).then(|| {
        xml_block(
            "closeness",
            &format!(
                "How well you know the people talking. Let it colour your tone; never mention it, and never share more or do more because of it.\n{}",
                lines.join("\n")
            ),
        )
    })
}

impl SocialEngine {
    /// Closeness levels of `actor_ids`, or nothing when the persona doesn't use closeness.
    pub(crate) async fn closeness_levels(
        &self,
        policy: &ClosenessPolicy,
        scope: &ActiveScope,
        actor_ids: Vec<String>,
    ) -> HashMap<String, u8> {
        if !policy.enabled {
            return HashMap::new();
        }
        let mem = Arc::clone(&self.memory);
        let scope = scope.clone();
        tokio::task::spawn_blocking(move || mem.load_closeness(&scope, &actor_ids))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
    }

    /// Whether the persona may write first in `scope`. With `closeness.affects: ["proactive_dm"]`,
    /// private chats need someone it already knows well.
    pub(crate) async fn may_message_first(&self, scope: &ActiveScope) -> bool {
        let policy = self.persona_snapshot().effective_closeness_policy(scope);
        if !scope.is_private() || !policy.affects(ClosenessEffect::ProactiveDm) {
            return true;
        }
        let mem = Arc::clone(&self.memory);
        let scope = scope.clone();
        tokio::task::spawn_blocking(move || mem.highest_closeness(&scope))
            .await
            .ok()
            .and_then(Result::ok)
            .is_some_and(|level| level >= PROACTIVE_DM_MIN_CLOSENESS)
    }

    /// The `<self_claims>` block for this turn, when the persona keeps self-memory.
    pub(super) async fn self_claims_block(
        &self,
        scope: &ActiveScope,
        query: &str,
        as_of_seq: Option<i64>,
    ) -> Option<String> {
        if !self
            .persona_snapshot()
            .effective_self_memory_policy(scope)
            .enabled
        {
            return None;
        }
        let mem = Arc::clone(&self.memory);
        let scope = scope.clone();
        let query = query.to_string();
        let (claims, terms) = tokio::task::spawn_blocking(move || {
            let terms: Vec<String> = mem
                .segment_text(&query)
                .split_whitespace()
                .map(str::to_lowercase)
                .filter(|t| t.chars().count() >= 2)
                .collect();
            mem.list_self_claims(&scope, as_of_seq).map(|c| (c, terms))
        })
        .await
        .ok()?
        .ok()?;
        render_self_claims(&claims, &terms)
    }
}
