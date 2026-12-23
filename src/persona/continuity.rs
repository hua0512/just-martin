//! Opt-in long-term continuity: remembering what the character said about itself (`selfMemory`)
//! and how well it knows people (`closeness`). Both are off by default.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SelfMemoryPolicy {
    pub enabled: bool,
}

/// What closeness may influence. Nothing here touches trust tiers, tool access or privacy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosenessEffect {
    /// Tell the persona how well it knows each speaker.
    Tone,
    /// Join in slightly more often with people it knows well (at most +0.15).
    Gate,
    /// Start private conversations only with friends.
    ProactiveDm,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ClosenessPolicy {
    pub enabled: bool,
    pub affects: Vec<ClosenessEffect>,
}

impl Default for ClosenessPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            affects: vec![ClosenessEffect::Tone],
        }
    }
}

impl ClosenessPolicy {
    pub fn affects(&self, effect: ClosenessEffect) -> bool {
        self.enabled && self.affects.contains(&effect)
    }
}

/// Level from which `proactive_dm` lets the bot write first.
pub const PROACTIVE_DM_MIN_CLOSENESS: u8 = 2;

/// Per-scope overrides for both settings; unset fields inherit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ScopeSelfMemoryOverride {
    pub enabled: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ScopeClosenessOverride {
    pub enabled: Option<bool>,
    pub affects: Option<Vec<ClosenessEffect>>,
}

impl ScopeClosenessOverride {
    pub(super) fn merge_from(&mut self, child: &Self) {
        self.enabled = child.enabled.or(self.enabled);
        if child.affects.is_some() {
            self.affects.clone_from(&child.affects);
        }
    }
}
