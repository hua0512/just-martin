//! Deterministic Discrete Affective State Machine (`RoomTempo` + `ActorStance`).
//!
//! Design invariants:
//!  - Zero floating-point PAD math, zero global cross-scope mood leakage.
//!  - `RoomTempo` NEVER contains `annoyed` (eliminates intra-group collateral damage).
//!  - `somber` grants POSITIVE gate bias (never ghosts grief) while suppressing stickers.
//!  - Pure lazy dual-clock decay (no background timers -> 100% Replay deterministic).
//!  - Hysteresis damping prevents single-message flip-flops and 90-min stuck states.
//!  - Speaking fatigue penalty breaks `lively:3` self-exciting spam loops.

use crate::core::types::{
    ActorStance, ActorStanceTag, AffectLevel, GateModulation, RoomTempoTag, StanceDelta,
    TempoDelta, TempoState, TrustTier,
};

fn stance_sign(tag: ActorStanceTag) -> i8 {
    match tag {
        ActorStanceTag::Warm | ActorStanceTag::Playful => 1,
        ActorStanceTag::Neutral | ActorStanceTag::Somber => 0,
        ActorStanceTag::Guarded | ActorStanceTag::Annoyed => -1,
    }
}

fn tempo_weight(tag: RoomTempoTag) -> f64 {
    match tag {
        RoomTempoTag::Lively => 0.25,
        RoomTempoTag::Warm | RoomTempoTag::Somber => 0.15,
        RoomTempoTag::Neutral => 0.0,
        RoomTempoTag::Quiet => -0.25,
    }
}

fn stance_weight(tag: ActorStanceTag) -> f64 {
    match tag {
        ActorStanceTag::Warm => 0.30,
        ActorStanceTag::Playful => 0.25,
        ActorStanceTag::Neutral => 0.0,
        ActorStanceTag::Somber => 0.40,
        ActorStanceTag::Guarded => -0.45,
        ActorStanceTag::Annoyed => -0.75,
    }
}

/// 1. Pure dual-clock lazy decay (Group: max(30m, 25 turns); DM: 6h wall-clock).
pub fn decay_level(
    level: AffectLevel,
    is_group: bool,
    elapsed_ms: i64,
    elapsed_turns: i64,
) -> AffectLevel {
    if level.value() == 0 {
        return AffectLevel::ZERO;
    }
    let safe_ms = elapsed_ms.max(0);
    let safe_turns = elapsed_turns.max(0);
    let time_unit = if is_group { 30 * 60_000 } else { 6 * 3_600_000 };
    let time_drop = safe_ms / time_unit;
    let turn_drop = if is_group { safe_turns / 25 } else { 0 };
    AffectLevel::clamped(level.value() as i64 - time_drop.max(turn_drop))
}

/// Pure read-time projection applying dual-clock lazy decay to `TempoState`
/// using an explicit per-scope `elapsed_turns` count (avoiding cross-scope global `seq` contamination).
pub fn decay_room_tempo_with_turns(
    prev: &TempoState,
    is_group: bool,
    now_ts: i64,
    elapsed_turns: i64,
) -> TempoState {
    let cur_lv = decay_level(
        prev.level,
        is_group,
        now_ts - prev.updated_ts,
        elapsed_turns,
    );
    let cur_tag = if cur_lv.value() == 0 {
        RoomTempoTag::Neutral
    } else {
        prev.tag
    };
    TempoState {
        tag: cur_tag,
        level: cur_lv,
        updated_ts: prev.updated_ts,
        updated_seq: prev.updated_seq,
    }
}

/// Pure read-time projection applying dual-clock lazy decay to `TempoState`
/// so stale atmosphere automatically cools down even when subsequent messages are neutral.
pub fn decay_room_tempo(
    prev: &TempoState,
    is_group: bool,
    now_ts: i64,
    now_seq: i64,
) -> TempoState {
    decay_room_tempo_with_turns(prev, is_group, now_ts, now_seq - prev.updated_seq)
}

/// Pure read-time projection applying dual-clock lazy decay to `ActorStance`
/// using an explicit per-scope `elapsed_turns` count.
pub fn decay_actor_stance_with_turns(
    prev: &ActorStance,
    is_group: bool,
    now_ts: i64,
    elapsed_turns: i64,
) -> ActorStance {
    let cur_lv = decay_level(
        prev.level,
        is_group,
        now_ts - prev.updated_ts,
        elapsed_turns,
    );
    let mut decayed = prev.clone();
    decayed.level = cur_lv;
    if cur_lv.value() == 0 {
        decayed.tag = ActorStanceTag::Neutral;
    }
    decayed
}

/// Pure read-time projection applying dual-clock lazy decay to `ActorStance`
/// so expired stances automatically cool back to `Neutral(0)` on read without background timers.
pub fn decay_actor_stance(
    prev: &ActorStance,
    is_group: bool,
    now_ts: i64,
    now_seq: i64,
) -> ActorStance {
    decay_actor_stance_with_turns(prev, is_group, now_ts, now_seq - prev.updated_seq)
}

/// 2. Room atmosphere transition (strips `annoyed`, ignores UNKNOWN/BOT, dampens flips)
///    using an explicit per-scope `elapsed_turns` count.
pub fn next_room_tempo_with_turns(
    prev: &TempoState,
    signal: &TempoDelta,
    tier: TrustTier,
    is_group: bool,
    now_ts: i64,
    now_seq: i64,
    elapsed_turns: i64,
) -> TempoState {
    let cur_lv = decay_level(
        prev.level,
        is_group,
        now_ts - prev.updated_ts,
        elapsed_turns,
    );
    let cur_tag = if cur_lv.value() == 0 {
        RoomTempoTag::Neutral
    } else {
        prev.tag
    };

    if matches!(tier, TrustTier::Unknown | TrustTier::Bot) || signal.tag == RoomTempoTag::Neutral {
        return TempoState {
            tag: cur_tag,
            level: cur_lv,
            updated_ts: prev.updated_ts,
            updated_seq: prev.updated_seq,
        };
    }

    let step = if is_group && tier == TrustTier::Member {
        1
    } else {
        signal.step.clamp(1, 2)
    };
    let same_or_neutral = cur_tag == RoomTempoTag::Neutral || cur_tag == signal.tag;
    let next_lv = if same_or_neutral {
        AffectLevel::clamped(cur_lv.value() as i64 + step as i64)
    } else {
        AffectLevel::clamped(cur_lv.value() as i64 - 1)
    };
    let next_tag = if next_lv.value() == 0 {
        RoomTempoTag::Neutral
    } else if same_or_neutral {
        signal.tag
    } else {
        cur_tag
    };

    TempoState {
        tag: next_tag,
        level: next_lv,
        updated_ts: now_ts,
        updated_seq: now_seq,
    }
}

/// 2. Room atmosphere transition (convenience wrapper using `now_seq - prev.updated_seq`).
pub fn next_room_tempo(
    prev: &TempoState,
    signal: &TempoDelta,
    tier: TrustTier,
    is_group: bool,
    now_ts: i64,
    now_seq: i64,
) -> TempoState {
    next_room_tempo_with_turns(
        prev,
        signal,
        tier,
        is_group,
        now_ts,
        now_seq,
        now_seq - prev.updated_seq,
    )
}

/// 3. Directed per-actor stance transition using an explicit per-scope `elapsed_turns` count.
#[allow(clippy::too_many_arguments)]
pub fn next_actor_stance_with_turns(
    prev: Option<&ActorStance>,
    signal: &StanceDelta,
    tier: TrustTier,
    is_group: bool,
    now_ts: i64,
    now_seq: i64,
    elapsed_turns: i64,
    event_id: &str,
    raw_text: &str,
) -> ActorStance {
    let cur_lv = prev
        .map(|p| decay_level(p.level, is_group, now_ts - p.updated_ts, elapsed_turns))
        .unwrap_or(AffectLevel::ZERO);
    let cur_tag = if cur_lv.value() == 0 {
        ActorStanceTag::Neutral
    } else {
        prev.map(|p| p.tag).unwrap_or(ActorStanceTag::Neutral)
    };

    let target_tag = if tier == TrustTier::Unknown && signal.tag == ActorStanceTag::Annoyed {
        ActorStanceTag::Guarded
    } else {
        signal.tag
    };
    let cap: i64 = if tier == TrustTier::Unknown && stance_sign(target_tag) < 0 {
        2
    } else {
        3
    };
    let step = signal.step.clamp(1, 2) as i64;

    let (next_tag, next_lv) = if cur_tag == ActorStanceTag::Neutral || cur_tag == target_tag {
        (
            target_tag,
            AffectLevel::clamped((cur_lv.value() as i64 + step).min(cap)),
        )
    } else if (cur_tag == ActorStanceTag::Somber && stance_sign(target_tag) > 0)
        || stance_sign(cur_tag) * stance_sign(target_tag) == -1
    {
        let lv = AffectLevel::clamped(cur_lv.value() as i64 - 1);
        let tag = if lv.value() == 0 {
            ActorStanceTag::Neutral
        } else {
            cur_tag
        };
        (tag, lv)
    } else {
        (target_tag, AffectLevel::clamped(step.max(1).min(cap)))
    };

    let snippet: String = raw_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(24)
        .collect();

    ActorStance {
        tag: if next_lv.value() == 0 {
            ActorStanceTag::Neutral
        } else {
            next_tag
        },
        level: next_lv,
        reason: signal.reason,
        snippet,
        event_id: event_id.to_string(),
        updated_ts: now_ts,
        updated_seq: now_seq,
    }
}

/// 3. Directed per-actor stance transition (convenience wrapper using `now_seq - prev.updated_seq`).
#[allow(clippy::too_many_arguments)]
pub fn next_actor_stance(
    prev: Option<&ActorStance>,
    signal: &StanceDelta,
    tier: TrustTier,
    is_group: bool,
    now_ts: i64,
    now_seq: i64,
    event_id: &str,
    raw_text: &str,
) -> ActorStance {
    let elapsed_turns = prev.map(|p| now_seq - p.updated_seq).unwrap_or(0);
    next_actor_stance_with_turns(
        prev,
        signal,
        tier,
        is_group,
        now_ts,
        now_seq,
        elapsed_turns,
        event_id,
        raw_text,
    )
}

/// 4. Log-Odds gate modulation (best non-hostile speaker edge + speaking fatigue penalty).
pub fn compute_gate_modulation(
    tempo: &TempoState,
    frame_speaker_stances: &[ActorStance],
    highest_tier: TrustTier,
    mentions_bot: bool,
    is_urgent_or_task: bool,
    bot_replies_in_last_3m: u32,
) -> GateModulation {
    let best_stance_bias = frame_speaker_stances
        .iter()
        .map(|s| stance_weight(s.tag) * (s.level.value() as f64 / 3.0))
        .fold(f64::NEG_INFINITY, f64::max);
    let best_stance_bias = if best_stance_bias.is_finite() {
        best_stance_bias
    } else {
        0.0
    };

    let all_hostile = !frame_speaker_stances.is_empty()
        && frame_speaker_stances
            .iter()
            .all(|s| stance_sign(s.tag) < 0 && s.level.value() >= 2);

    if (highest_tier == TrustTier::Owner && mentions_bot) || (is_urgent_or_task && !all_hostile) {
        return GateModulation {
            bypass_suppression: true,
            gate_bias: 1.5,
        };
    }

    let fatigue = bot_replies_in_last_3m.saturating_sub(2) as f64 * 0.65;
    let raw_bias =
        tempo_weight(tempo.tag) * (tempo.level.value() as f64 / 3.0) + best_stance_bias - fatigue;

    GateModulation {
        bypass_suppression: false,
        gate_bias: raw_bias.clamp(-1.8, 1.0),
    }
}

/// 5. Zero-cost Zone 4 transient framing (max 3 active non-neutral speakers).
pub fn format_affect_tail(tempo: &TempoState, active_speakers: &[(String, ActorStance)]) -> String {
    let mut lines = Vec::new();
    if tempo.level.value() > 0 && tempo.tag != RoomTempoTag::Neutral {
        let somber_guard = if tempo.tag == RoomTempoTag::Somber {
            " (somber room tempo: stay sincere and restrained; no jokes or stickers)"
        } else {
            ""
        };
        lines.push(format!(
            "[room_tempo: {}({}){}]",
            tempo.tag.as_str(),
            tempo.level.value(),
            somber_guard
        ));
    }

    for (actor_name, stance) in active_speakers
        .iter()
        .filter(|(_, s)| s.level.value() > 0 && s.tag != ActorStanceTag::Neutral)
        .take(3)
    {
        let safe_name: String = actor_name
            .chars()
            .filter(|c| !matches!(c, '\r' | '\n' | '<' | '>' | '[' | ']'))
            .take(20)
            .collect();
        lines.push(format!(
            "[stance toward {}: {}({})/{} (reason: \"{}\") -- adjust tone only for this speaker, never spill onto others]",
            safe_name,
            stance.tag.as_str(),
            stance.level.value(),
            stance.reason.as_str(),
            stance.snippet
        ));
    }

    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::StanceReason;

    #[test]
    fn grief_somber_never_ghosts_and_blocks_jokes_with_hysteresis() {
        let somber = next_actor_stance(
            None,
            &StanceDelta {
                tag: ActorStanceTag::Somber,
                step: 2,
                reason: StanceReason::Grief,
            },
            TrustTier::Trusted,
            false,
            1_000,
            10,
            "ev-1",
            "我爷爷刚刚走了",
        );
        assert_eq!(somber.tag, ActorStanceTag::Somber);
        assert_eq!(somber.level, AffectLevel::TWO);

        let tempo = TempoState {
            tag: RoomTempoTag::Somber,
            level: AffectLevel::TWO,
            updated_ts: 1_000,
            updated_seq: 10,
        };
        let modulation = compute_gate_modulation(
            &tempo,
            std::slice::from_ref(&somber),
            TrustTier::Trusted,
            false,
            false,
            0,
        );
        assert!(modulation.gate_bias > 0.3, "somber must give positive bias");

        // A playful message only softens somber by 1 step (hysteresis)
        let after_joke = next_actor_stance(
            Some(&somber),
            &StanceDelta {
                tag: ActorStanceTag::Playful,
                step: 2,
                reason: StanceReason::Banter,
            },
            TrustTier::Trusted,
            false,
            2_000,
            11,
            "ev-2",
            "哈哈发个表情包",
        );
        assert_eq!(after_joke.tag, ActorStanceTag::Somber);
        assert_eq!(after_joke.level, AffectLevel::ONE);
    }

    #[test]
    fn hostile_troll_cannot_bypass_with_task_or_drag_down_innocent_friend() {
        let hostile_a = ActorStance {
            tag: ActorStanceTag::Annoyed,
            level: AffectLevel::THREE,
            reason: StanceReason::Troll,
            snippet: "抬杠".to_string(),
            event_id: "ev-a".to_string(),
            updated_ts: 1_000,
            updated_seq: 10,
        };
        let neutral_b = ActorStance {
            tag: ActorStanceTag::Warm,
            level: AffectLevel::ONE,
            reason: StanceReason::Support,
            snippet: "拿offer了".to_string(),
            event_id: "ev-b".to_string(),
            updated_ts: 1_000,
            updated_seq: 11,
        };
        let tempo = TempoState::neutral(1_000, 10);

        // Hostile troll alone trying task bypass -> blocked!
        let m_troll = compute_gate_modulation(
            &tempo,
            std::slice::from_ref(&hostile_a),
            TrustTier::Member,
            false,
            true,
            0,
        );
        assert!(!m_troll.bypass_suppression);
        assert!(m_troll.gate_bias < -0.5);

        // Mixed frame (troll A + innocent friend B) -> picks best non-hostile edge!
        let m_mixed = compute_gate_modulation(
            &tempo,
            &[hostile_a, neutral_b],
            TrustTier::Member,
            false,
            false,
            0,
        );
        assert!(m_mixed.gate_bias >= 0.0);
    }

    #[test]
    fn dual_clock_decay_and_speaking_fatigue_work() {
        // Group decays on 25 turns even if only 5 minutes passed
        assert_eq!(
            decay_level(AffectLevel::THREE, true, 5 * 60_000, 50),
            AffectLevel::ONE
        );
        // DM keeps afterglow across 5 hours
        assert_eq!(
            decay_level(AffectLevel::THREE, false, 5 * 3_600_000, 100),
            AffectLevel::THREE
        );
        // Speaking > 2 times in 3 minutes applies strong fatigue penalty against lively:3 spam
        let lively = TempoState {
            tag: RoomTempoTag::Lively,
            level: AffectLevel::THREE,
            updated_ts: 0,
            updated_seq: 0,
        };
        let m_spam = compute_gate_modulation(&lively, &[], TrustTier::Member, false, false, 5);
        assert!(m_spam.gate_bias < -1.0);
    }

    #[test]
    fn read_time_lazy_decay_cools_stale_tempo_and_stance_without_new_delta() {
        let stale_tempo = TempoState {
            tag: RoomTempoTag::Somber,
            level: AffectLevel::TWO,
            updated_ts: 1_000,
            updated_seq: 10,
        };
        // 65 minutes later in a group -> 2 steps decayed -> Neutral(0)
        let cooled = decay_room_tempo(&stale_tempo, true, 1_000 + 65 * 60_000, 12);
        assert_eq!(cooled.tag, RoomTempoTag::Neutral);
        assert_eq!(cooled.level, AffectLevel::ZERO);

        let stale_stance = ActorStance {
            tag: ActorStanceTag::Annoyed,
            level: AffectLevel::THREE,
            reason: StanceReason::Troll,
            snippet: "抬杠".to_string(),
            event_id: "ev-1".to_string(),
            updated_ts: 1_000,
            updated_seq: 10,
        };
        // 50 turns later in a group -> drops 2 levels to Annoyed(1); 75 turns later -> Neutral(0)
        let cooled_mid = decay_actor_stance(&stale_stance, true, 5_000, 60);
        assert_eq!(cooled_mid.tag, ActorStanceTag::Annoyed);
        assert_eq!(cooled_mid.level, AffectLevel::ONE);

        let cooled_done = decay_actor_stance(&stale_stance, true, 5_000, 85);
        assert_eq!(cooled_done.tag, ActorStanceTag::Neutral);
        assert_eq!(cooled_done.level, AffectLevel::ZERO);
        assert!(format_affect_tail(&cooled, &[("troll".into(), cooled_done)]).is_empty());
    }
}
