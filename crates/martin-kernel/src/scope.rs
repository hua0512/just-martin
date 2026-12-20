//! Scope identifiers and ordered trust tiers enforced by System 0.

use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// Validation error when parsing or constructing a scope identifier.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScopeError {
    #[error("invalid scope format: {0}")]
    InvalidFormat(String),
    #[error("invalid identifier segment (must match [a-zA-Z0-9_-]{{1,64}}): {0}")]
    InvalidSegment(String),
}

/// Checks whether an identifier segment conforms to `[a-zA-Z0-9_-]{1,64}`.
pub fn is_safe_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Active conversation scope (`group/<platform>/<safe_id>` or `private/<platform>/<safe_id>`).
///
/// Guaranteed filesystem-safe on both Windows and POSIX and collision-proof across platforms.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ActiveScope {
    Group { platform: String, id: String },
    Private { platform: String, id: String },
}

impl ActiveScope {
    pub fn group(platform: impl Into<String>, id: impl Into<String>) -> Result<Self, ScopeError> {
        let platform = platform.into();
        let id = id.into();
        if !is_safe_segment(&platform) {
            return Err(ScopeError::InvalidSegment(platform));
        }
        if !is_safe_segment(&id) {
            return Err(ScopeError::InvalidSegment(id));
        }
        Ok(Self::Group { platform, id })
    }

    pub fn private(platform: impl Into<String>, id: impl Into<String>) -> Result<Self, ScopeError> {
        let platform = platform.into();
        let id = id.into();
        if !is_safe_segment(&platform) {
            return Err(ScopeError::InvalidSegment(platform));
        }
        if !is_safe_segment(&id) {
            return Err(ScopeError::InvalidSegment(id));
        }
        Ok(Self::Private { platform, id })
    }

    pub fn is_group(&self) -> bool {
        matches!(self, Self::Group { .. })
    }

    pub fn is_private(&self) -> bool {
        matches!(self, Self::Private { .. })
    }

    pub fn platform(&self) -> &str {
        match self {
            Self::Group { platform, .. } | Self::Private { platform, .. } => platform,
        }
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Group { id, .. } | Self::Private { id, .. } => id,
        }
    }

    pub fn as_memory_scope(&self) -> MemoryScope {
        MemoryScope::Active(self.clone())
    }

    pub fn to_key(&self) -> String {
        match self {
            Self::Group { platform, id } => format!("group/{platform}/{id}"),
            Self::Private { platform, id } => format!("private/{platform}/{id}"),
        }
    }
}

impl fmt::Display for ActiveScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_key())
    }
}

impl From<ActiveScope> for String {
    fn from(value: ActiveScope) -> Self {
        value.to_key()
    }
}

impl TryFrom<String> for ActiveScope {
    type Error = ScopeError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        let parts: Vec<&str> = value.split('/').collect();
        if parts.len() != 3 {
            return Err(ScopeError::InvalidFormat(value));
        }
        match parts[0] {
            "group" => Self::group(parts[1], parts[2]),
            "private" => Self::private(parts[1], parts[2]),
            _ => Err(ScopeError::InvalidFormat(value)),
        }
    }
}

/// Physical privacy and isolation boundary (`self` | `owner/canonical` | `ActiveScope`).
///
/// `OwnerCanonical` is authorized strictly for verified Owner `private/*` scopes to share
/// distilled facts, `timeline.md`, `SKILL.md` skills, and cross-platform reminders while keeping
/// raw `events`, `ChannelScheduler`, and Zone 3 strictly per-platform (`ActiveScope`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum MemoryScope {
    SelfPublic,
    OwnerCanonical,
    Active(ActiveScope),
}

impl MemoryScope {
    pub fn to_key(&self) -> String {
        match self {
            Self::SelfPublic => "self".to_string(),
            Self::OwnerCanonical => "owner/canonical".to_string(),
            Self::Active(active) => active.to_key(),
        }
    }

    pub fn is_owner_canonical(&self) -> bool {
        matches!(self, Self::OwnerCanonical)
    }
}

impl fmt::Display for MemoryScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_key())
    }
}

impl From<MemoryScope> for String {
    fn from(value: MemoryScope) -> Self {
        value.to_key()
    }
}

impl TryFrom<String> for MemoryScope {
    type Error = ScopeError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value == "self" {
            Ok(Self::SelfPublic)
        } else if value == "owner/canonical" {
            Ok(Self::OwnerCanonical)
        } else {
            Ok(Self::Active(ActiveScope::try_from(value)?))
        }
    }
}

/// Ordered trust tiers: `Bot < Unknown < Member < Trusted < Owner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TrustTier {
    Bot = 0,
    Unknown = 1,
    Member = 2,
    Trusted = 3,
    Owner = 4,
}

impl TrustTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bot => "BOT",
            Self::Unknown => "UNKNOWN",
            Self::Member => "MEMBER",
            Self::Trusted => "TRUSTED",
            Self::Owner => "OWNER",
        }
    }

    pub fn from_db_str(s: &str) -> Self {
        match s {
            "BOT" => Self::Bot,
            "MEMBER" => Self::Member,
            "TRUSTED" => Self::Trusted,
            "OWNER" => Self::Owner,
            _ => Self::Unknown,
        }
    }
}
