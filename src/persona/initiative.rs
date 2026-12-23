//! How much a persona does on its own (`initiativePolicy`): when it joins in unasked, whether it
//! brings up memories, and whether it starts conversations. Everything defaults to today's
//! neutral behaviour; personas and scope masks opt in.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SocialPosture {
    /// Rarely joins in unasked (work groups, utility bots).
    Quiet,
    #[default]
    Balanced,
    /// Joins in on banter and openings that suit it.
    Lively,
}

impl SocialPosture {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Balanced => "balanced",
            Self::Lively => "lively",
        }
    }

    /// Default nudge on the Stage 1 gate. `Balanced` is exactly zero.
    pub fn gate_bias(self) -> f64 {
        match self {
            Self::Quiet => -0.25,
            Self::Balanced => 0.0,
            Self::Lively => 0.25,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRecallMode {
    /// Recall only when the message refers to past events or facts.
    #[default]
    Reactive,
    /// Also recall when the topic could naturally connect to something known.
    Associative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProactiveMode {
    /// Ask how something went after an event someone mentioned.
    Followup,
    /// Say something after a long quiet spell.
    IdleCheckin,
}

/// `None` fields use the runtime's `PROACTIVE_*` settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ProactivePolicy {
    pub enabled: Option<bool>,
    pub modes: Vec<ProactiveMode>,
    pub min_idle_secs: Option<u64>,
    pub cooldown_secs: Option<u64>,
    pub quiet_start_hour: Option<u8>,
    pub quiet_end_hour: Option<u8>,
}

/// Written by hand: a derived default would leave `modes` empty and silently switch off idle
/// check-ins for deployments that already run with `PROACTIVE_ENABLED`.
impl Default for ProactivePolicy {
    fn default() -> Self {
        Self {
            enabled: None,
            modes: vec![ProactiveMode::IdleCheckin],
            min_idle_secs: None,
            cooldown_secs: None,
            quiet_start_hour: None,
            quiet_end_hour: None,
        }
    }
}

impl ProactivePolicy {
    pub fn allows(&self, mode: ProactiveMode) -> bool {
        self.modes.contains(&mode)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct InitiativePolicy {
    pub social_posture: SocialPosture,
    pub memory_recall_mode: MemoryRecallMode,
    /// Emoji put on the message when a background task starts without a spoken "on it".
    pub working_reaction: Option<String>,
    /// Deliver scheduled workflow results in the persona's own voice instead of as raw summaries.
    pub voice_workflows: bool,
    pub proactive: ProactivePolicy,
}

pub const MIN_PROACTIVE_IDLE_SECS: u64 = 300;
pub const MIN_PROACTIVE_COOLDOWN_SECS: u64 = 600;
const MAX_WORKING_REACTION_CHARS: usize = 8;

impl InitiativePolicy {
    pub(super) fn apply_override(&mut self, ov: &ScopeInitiativePolicyOverride) {
        if let Some(v) = ov.social_posture {
            self.social_posture = v;
        }
        if let Some(v) = ov.memory_recall_mode {
            self.memory_recall_mode = v;
        }
        if let Some(v) = &ov.working_reaction {
            self.working_reaction = Some(v.clone());
        }
        if let Some(v) = ov.voice_workflows {
            self.voice_workflows = v;
        }
        let (dst, src) = (&mut self.proactive, &ov.proactive);
        dst.enabled = src.enabled.or(dst.enabled);
        if let Some(modes) = &src.modes {
            dst.modes = modes.clone();
        }
        dst.min_idle_secs = src.min_idle_secs.or(dst.min_idle_secs);
        dst.cooldown_secs = src.cooldown_secs.or(dst.cooldown_secs);
        dst.quiet_start_hour = src.quiet_start_hour.or(dst.quiet_start_hour);
        dst.quiet_end_hour = src.quiet_end_hour.or(dst.quiet_end_hour);
    }

    /// Clamps numbers to safe ranges and drops a reaction that isn't a single emoji.
    pub(super) fn sanitized(mut self) -> Self {
        self.working_reaction = self
            .working_reaction
            .as_deref()
            .and_then(sanitize_reaction_emoji);
        let p = &mut self.proactive;
        p.min_idle_secs = p.min_idle_secs.map(|v| v.max(MIN_PROACTIVE_IDLE_SECS));
        p.cooldown_secs = p.cooldown_secs.map(|v| v.max(MIN_PROACTIVE_COOLDOWN_SECS));
        p.quiet_start_hour = p.quiet_start_hour.map(|h| h.min(23));
        p.quiet_end_hour = p.quiet_end_hour.map(|h| h.min(23));
        self
    }
}

fn sanitize_reaction_emoji(raw: &str) -> Option<String> {
    let emoji = raw.trim();
    let ok = !emoji.is_empty()
        && emoji.chars().count() <= MAX_WORKING_REACTION_CHARS
        && !emoji
            .chars()
            .any(|c| c.is_ascii() || c.is_control() || c.is_whitespace() || c.is_alphabetic());
    ok.then(|| emoji.to_string())
}

/// Per-scope overrides; unset fields inherit. An empty `workingReaction` turns off an inherited
/// one, and `"modes": []` switches off every proactive mode.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ScopeInitiativePolicyOverride {
    pub social_posture: Option<SocialPosture>,
    pub memory_recall_mode: Option<MemoryRecallMode>,
    pub working_reaction: Option<String>,
    pub voice_workflows: Option<bool>,
    pub proactive: ScopeProactivePolicyOverride,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ScopeProactivePolicyOverride {
    pub enabled: Option<bool>,
    pub modes: Option<Vec<ProactiveMode>>,
    pub min_idle_secs: Option<u64>,
    pub cooldown_secs: Option<u64>,
    pub quiet_start_hour: Option<u8>,
    pub quiet_end_hour: Option<u8>,
}

impl ScopeInitiativePolicyOverride {
    pub(super) fn merge_from(&mut self, child: &Self) {
        self.social_posture = child.social_posture.or(self.social_posture);
        self.memory_recall_mode = child.memory_recall_mode.or(self.memory_recall_mode);
        if child.working_reaction.is_some() {
            self.working_reaction.clone_from(&child.working_reaction);
        }
        self.voice_workflows = child.voice_workflows.or(self.voice_workflows);
        let (dst, src) = (&mut self.proactive, &child.proactive);
        dst.enabled = src.enabled.or(dst.enabled);
        if src.modes.is_some() {
            dst.modes.clone_from(&src.modes);
        }
        dst.min_idle_secs = src.min_idle_secs.or(dst.min_idle_secs);
        dst.cooldown_secs = src.cooldown_secs.or(dst.cooldown_secs);
        dst.quiet_start_hour = src.quiet_start_hour.or(dst.quiet_start_hour);
        dst.quiet_end_hour = src.quiet_end_hour.or(dst.quiet_end_hour);
    }
}
