//! Compile-time Capability Security (`ScopeCap`, `ReadCap`, `WriteCap`).
//!
//! System 0 Information Flow Control (IFC) is enforced by unforgeable capability tokens
//! minted exclusively by [`ScopeAuthority`]. Neither external callers nor plugins can construct
//! these tokens directly without passing the channel privilege ceiling and cross-scope IFC checks.

use crate::scope::{ActiveScope, MemoryScope, TrustTier};
use std::collections::HashMap;
use thiserror::Error;

/// System 0 security violation returned when an IFC, privilege, or Anti-SSRF check fails.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SecurityError {
    #[error("read denied: active scope `{active}` cannot read `{target}`")]
    ReadDenied { active: String, target: String },
    #[error("write denied (IFC): `{source_scope}` (tier {tier:?}) cannot write `{target}`")]
    WriteDenied {
        source_scope: String,
        tier: TrustTier,
        target: String,
    },
    #[error("url blocked by Anti-SSRF policy: {0}")]
    SsrfBlocked(String),
}

/// Unforgeable proof that an [`ActiveScope`] and its effective [`TrustTier`] were resolved
/// through System 0 privilege ceiling rules (`Group <= Trusted`, `Private <= Owner`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeCap {
    scope: ActiveScope,
    effective_tier: TrustTier,
    _seal: (),
}

impl ScopeCap {
    /// Returns the active conversation scope bound to this capability.
    pub fn scope(&self) -> &ActiveScope {
        &self.scope
    }

    /// Returns the ceiling-clamped effective trust tier for this scope.
    pub fn effective_tier(&self) -> TrustTier {
        self.effective_tier
    }

    /// Returns the exact set of [`MemoryScope`]s readable from this active scope (`['self', active]`).
    pub fn allowed_read_scopes(&self) -> [MemoryScope; 2] {
        [MemoryScope::SelfPublic, self.scope.as_memory_scope()]
    }

    /// Mints an unforgeable [`ReadCap`] if `target` is readable under System 0 IFC.
    pub fn authorize_read(&self, target: &MemoryScope) -> Result<ReadCap, SecurityError> {
        let is_allowed = match target {
            MemoryScope::SelfPublic => true,
            MemoryScope::Active(active) => active == &self.scope,
        };
        if is_allowed {
            Ok(ReadCap {
                active: self.scope.clone(),
                target: target.clone(),
                _seal: (),
            })
        } else {
            Err(SecurityError::ReadDenied {
                active: self.scope.to_key(),
                target: target.to_key(),
            })
        }
    }

    /// Mints an unforgeable [`WriteCap`] if `target` is writable by `(scope, effective_tier)`.
    ///
    /// Rules (RFC-0001 §3.2):
    /// - `MemoryScope::SelfPublic`: writable **only** from a `Private` scope by `TrustTier::Owner`
    ///   (because group scopes clamp `effective_tier` to `Trusted`, even `Owner` in a group cannot mint this).
    /// - `MemoryScope::Active(s)`: writable only when `s == self.scope` and `effective_tier >= Member`.
    pub fn authorize_write(&self, target: &MemoryScope) -> Result<WriteCap, SecurityError> {
        let allowed = match target {
            MemoryScope::SelfPublic => {
                self.scope.is_private() && self.effective_tier == TrustTier::Owner
            }
            MemoryScope::Active(s) => s == &self.scope && self.effective_tier >= TrustTier::Member,
        };
        if allowed {
            Ok(WriteCap {
                active: self.scope.clone(),
                target: target.clone(),
                tier: self.effective_tier,
                _seal: (),
            })
        } else {
            Err(SecurityError::WriteDenied {
                source_scope: self.scope.to_key(),
                tier: self.effective_tier,
                target: target.to_key(),
            })
        }
    }
}

/// Unforgeable proof that `target` was authorized for reading from `active`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadCap {
    active: ActiveScope,
    target: MemoryScope,
    _seal: (),
}

impl ReadCap {
    pub fn active_scope(&self) -> &ActiveScope {
        &self.active
    }

    pub fn target_scope(&self) -> &MemoryScope {
        &self.target
    }
}

/// Unforgeable proof that `target` was authorized for writing from `active` at `tier`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteCap {
    active: ActiveScope,
    target: MemoryScope,
    tier: TrustTier,
    _seal: (),
}

impl WriteCap {
    pub fn active_scope(&self) -> &ActiveScope {
        &self.active
    }

    pub fn target_scope(&self) -> &MemoryScope {
        &self.target
    }

    pub fn effective_tier(&self) -> TrustTier {
        self.tier
    }
}

/// Non-pluggable System 0 authority that resolves effective trust tiers and mints [`ScopeCap`]s.
#[derive(Debug, Clone, Default)]
pub struct ScopeAuthority {
    owners: HashMap<String, Vec<String>>,
    trusted: HashMap<String, Vec<String>>,
}

impl ScopeAuthority {
    pub fn new(
        owners: HashMap<String, Vec<String>>,
        trusted: HashMap<String, Vec<String>>,
    ) -> Self {
        Self { owners, trusted }
    }

    pub fn owners(&self) -> &HashMap<String, Vec<String>> {
        &self.owners
    }

    pub fn trusted(&self) -> &HashMap<String, Vec<String>> {
        &self.trusted
    }

    /// Resolves `effective_tier = min(actor_tier, max_tier_of_scope)`.
    /// Even `Owner` speaking inside a public group is capped at `TrustTier::Trusted`.
    pub fn resolve_effective_tier(
        &self,
        platform: &str,
        actor_id: &str,
        declared_tier: TrustTier,
        scope: &ActiveScope,
    ) -> TrustTier {
        let base_tier = if self
            .owners
            .get(platform)
            .is_some_and(|list| list.iter().any(|id| id == actor_id))
        {
            TrustTier::Owner
        } else if self
            .trusted
            .get(platform)
            .is_some_and(|list| list.iter().any(|id| id == actor_id))
        {
            TrustTier::Trusted
        } else {
            declared_tier
        };

        let ceiling = match scope {
            ActiveScope::Group { .. } => TrustTier::Trusted,
            ActiveScope::Private { .. } => TrustTier::Owner,
        };
        base_tier.min(ceiling)
    }

    /// Mints an unforgeable [`ScopeCap`] for `(actor_id, declared_tier)` acting inside `scope`.
    pub fn authorize(
        &self,
        scope: ActiveScope,
        actor_id: &str,
        declared_tier: TrustTier,
    ) -> ScopeCap {
        let effective_tier =
            self.resolve_effective_tier(scope.platform(), actor_id, declared_tier, &scope);
        ScopeCap {
            scope,
            effective_tier,
            _seal: (),
        }
    }

    /// Mints a scope-bound maintenance capability (capped at the scope's own ceiling, never bypassing
    /// group `SelfPublic` write blocks).
    pub fn scope_maintenance_cap(&self, scope: ActiveScope) -> ScopeCap {
        let effective_tier = match &scope {
            ActiveScope::Group { .. } => TrustTier::Trusted,
            ActiveScope::Private { .. } => TrustTier::Trusted,
        };
        ScopeCap {
            scope,
            effective_tier,
            _seal: (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_authority() -> ScopeAuthority {
        let mut owners = HashMap::new();
        owners.insert("telegram".to_string(), vec!["owner_1".to_string()]);
        let mut trusted = HashMap::new();
        trusted.insert("telegram".to_string(), vec!["mod_1".to_string()]);
        ScopeAuthority::new(owners, trusted)
    }

    #[test]
    fn group_clamps_owner_and_blocks_self_write() {
        let auth = sample_authority();
        let group_a = ActiveScope::group("telegram", "grp_a").unwrap();
        let group_b = ActiveScope::group("telegram", "grp_b").unwrap();

        let cap = auth.authorize(group_a.clone(), "owner_1", TrustTier::Member);
        assert_eq!(cap.effective_tier(), TrustTier::Trusted);

        // Reading `self` and `group_a` succeeds; reading `group_b` fails closed.
        assert!(cap.authorize_read(&MemoryScope::SelfPublic).is_ok());
        assert!(cap.authorize_read(&group_a.as_memory_scope()).is_ok());
        assert!(matches!(
            cap.authorize_read(&group_b.as_memory_scope()),
            Err(SecurityError::ReadDenied { .. })
        ));

        // Writing `group_a` succeeds, but writing `self` or `group_b` fails closed!
        assert!(cap.authorize_write(&group_a.as_memory_scope()).is_ok());
        assert!(matches!(
            cap.authorize_write(&MemoryScope::SelfPublic),
            Err(SecurityError::WriteDenied { .. })
        ));
        assert!(matches!(
            cap.authorize_write(&group_b.as_memory_scope()),
            Err(SecurityError::WriteDenied { .. })
        ));
    }

    #[test]
    fn private_owner_can_write_self_but_member_cannot() {
        let auth = sample_authority();
        let owner_dm = ActiveScope::private("telegram", "owner_1").unwrap();
        let guest_dm = ActiveScope::private("telegram", "guest_9").unwrap();

        let owner_cap = auth.authorize(owner_dm, "owner_1", TrustTier::Member);
        assert_eq!(owner_cap.effective_tier(), TrustTier::Owner);
        assert!(owner_cap.authorize_write(&MemoryScope::SelfPublic).is_ok());

        let guest_cap = auth.authorize(guest_dm.clone(), "guest_9", TrustTier::Unknown);
        assert_eq!(guest_cap.effective_tier(), TrustTier::Unknown);
        assert!(
            guest_cap
                .authorize_write(&guest_dm.as_memory_scope())
                .is_err()
        );
        assert!(guest_cap.authorize_write(&MemoryScope::SelfPublic).is_err());
    }
}
