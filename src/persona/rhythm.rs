//! Opt-in reply pacing (`rhythmPolicy`). With no settings a reply goes out as soon as it is ready.

use serde::{Deserialize, Serialize};

/// How quickly a persona answers. The default adds no wait at all; every field is opt-in pacing.
/// Ranges are `[min, max]` milliseconds and are drawn at random for each message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RhythmPolicy {
    /// Extra wait before the first message.
    pub reply_delay_ms: [u64; 2],
    /// Pause between bubbles of one reply.
    pub bubble_pause_ms: [u64; 2],
    /// Daily `[start, end)` hours in the scope's timezone; may wrap past midnight. `None` is always on.
    pub active_hours: Option<[u8; 2]>,
    /// Extra wait outside `active_hours`, on top of `reply_delay_ms`.
    pub off_hours_delay_ms: [u64; 2],
}

impl Default for RhythmPolicy {
    fn default() -> Self {
        Self {
            reply_delay_ms: [0, 0],
            bubble_pause_ms: [250, 600],
            active_hours: None,
            off_hours_delay_ms: [0, 0],
        }
    }
}

/// Bounds for one bubble pause. The runtime clamps to the same range before sleeping.
pub const MIN_BUBBLE_PAUSE_MS: u64 = 200;
pub const MAX_BUBBLE_PAUSE_MS: u64 = 10_000;
const MAX_REPLY_DELAY_MS: u64 = 60_000;
const MAX_OFF_HOURS_DELAY_MS: u64 = 15 * 60_000;

impl RhythmPolicy {
    /// Orders each range and caps it, so a typo cannot park a reply for hours.
    pub fn sanitized(&self) -> Self {
        let range = |r: [u64; 2], lo: u64, hi: u64| {
            let (a, b) = (r[0].min(r[1]), r[0].max(r[1]));
            [a.clamp(lo, hi), b.clamp(lo, hi)]
        };
        Self {
            reply_delay_ms: range(self.reply_delay_ms, 0, MAX_REPLY_DELAY_MS),
            bubble_pause_ms: range(
                self.bubble_pause_ms,
                MIN_BUBBLE_PAUSE_MS,
                MAX_BUBBLE_PAUSE_MS,
            ),
            active_hours: self.active_hours.filter(|[start, end]| {
                *start <= 24 && *end <= 24 && start != end && !(*start == 0 && *end == 24)
            }),
            off_hours_delay_ms: range(self.off_hours_delay_ms, 0, MAX_OFF_HOURS_DELAY_MS),
        }
    }

    /// Whether `local_hour` (`0..=23`) falls inside `active_hours`.
    pub fn is_active_hour(&self, local_hour: u8) -> bool {
        match self.active_hours {
            None => true,
            Some([start, end]) if start < end => (start..end).contains(&local_hour),
            Some([start, end]) => local_hour >= start || local_hour < end,
        }
    }

    /// Wait before the first message of a reply at `local_hour`. Zero with default settings.
    pub fn sample_reply_delay_ms(&self, local_hour: u8) -> u64 {
        let mut total = sample_range_ms(self.reply_delay_ms);
        if !self.is_active_hour(local_hour) {
            total += sample_range_ms(self.off_hours_delay_ms);
        }
        total
    }

    pub fn sample_bubble_pause_ms(&self) -> u64 {
        sample_range_ms(self.bubble_pause_ms)
    }

    /// `true` when some reply could be held back, i.e. the persona opted into slower pacing.
    pub fn may_delay_replies(&self) -> bool {
        self.reply_delay_ms[1] > 0
            || (self.active_hours.is_some() && self.off_hours_delay_ms[1] > 0)
    }

    pub(super) fn apply_override(&mut self, ov: &ScopeRhythmPolicyOverride) {
        if let Some(v) = ov.reply_delay_ms {
            self.reply_delay_ms = v;
        }
        if let Some(v) = ov.bubble_pause_ms {
            self.bubble_pause_ms = v;
        }
        if let Some(v) = ov.active_hours {
            self.active_hours = Some(v);
        }
        if let Some(v) = ov.off_hours_delay_ms {
            self.off_hours_delay_ms = v;
        }
    }
}

/// Uniform sample from an inclusive millisecond range.
pub fn sample_range_ms([lo, hi]: [u64; 2]) -> u64 {
    if hi <= lo {
        return lo;
    }
    let roll = uuid::Uuid::new_v4().as_u128() % u128::from(hi - lo + 1);
    lo + roll as u64
}

/// Per-scope rhythm overrides; unset fields inherit. `"activeHours": [0, 24]` turns off an
/// inherited window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ScopeRhythmPolicyOverride {
    pub reply_delay_ms: Option<[u64; 2]>,
    pub bubble_pause_ms: Option<[u64; 2]>,
    pub active_hours: Option<[u8; 2]>,
    pub off_hours_delay_ms: Option<[u64; 2]>,
}

impl ScopeRhythmPolicyOverride {
    pub(super) fn merge_from(&mut self, child: &Self) {
        self.reply_delay_ms = child.reply_delay_ms.or(self.reply_delay_ms);
        self.bubble_pause_ms = child.bubble_pause_ms.or(self.bubble_pause_ms);
        self.active_hours = child.active_hours.or(self.active_hours);
        self.off_hours_delay_ms = child.off_hours_delay_ms.or(self.off_hours_delay_ms);
    }
}
