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
    owner_canonical_allowed: bool,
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

    /// Returns true iff this capability represents a verified `Owner` inside a configured Owner
    /// `private/*` DM (or embedded `private/webui/owner`), authorizing access to cross-platform
    /// [`MemoryScope::OwnerCanonical`] distilled memory. Every `group/*` scope and every
    /// non-Owner guest DM returns `false` forever.
    pub fn can_access_owner_canonical(&self) -> bool {
        self.owner_canonical_allowed
    }

    /// Returns the base [`MemoryScope`]s readable from this active scope (`['self', active]`).
    pub fn allowed_read_scopes(&self) -> [MemoryScope; 2] {
        [MemoryScope::SelfPublic, self.scope.as_memory_scope()]
    }

    /// Returns all readable [`MemoryScope`]s including [`MemoryScope::OwnerCanonical`] when this
    /// capability is a verified Owner `private/*` DM.
    pub fn allowed_read_scopes_with_owner(&self) -> Vec<MemoryScope> {
        let mut out = vec![MemoryScope::SelfPublic, self.scope.as_memory_scope()];
        if self.can_access_owner_canonical() {
            out.push(MemoryScope::OwnerCanonical);
        }
        out
    }

    /// Mints an unforgeable [`ReadCap`] if `target` is readable under System 0 IFC.
    pub fn authorize_read(&self, target: &MemoryScope) -> Result<ReadCap, SecurityError> {
        let is_allowed = match target {
            MemoryScope::SelfPublic => true,
            MemoryScope::OwnerCanonical => self.can_access_owner_canonical(),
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
    /// Rules (RFC-0001 §3.2 & RFC-0005 §6.1):
    /// - `MemoryScope::SelfPublic`: writable **only** from a `Private` scope by `TrustTier::Owner`
    ///   (because group scopes clamp `effective_tier` to `Trusted`, even `Owner` in a group cannot mint this).
    /// - `MemoryScope::OwnerCanonical`: readable & writable **only** from a `Private` scope by `TrustTier::Owner`.
    /// - `MemoryScope::Active(s)`: writable only when `s == self.scope` and `effective_tier >= Member`.
    pub fn authorize_write(&self, target: &MemoryScope) -> Result<WriteCap, SecurityError> {
        let allowed = match target {
            MemoryScope::SelfPublic => {
                self.scope.is_private() && self.effective_tier == TrustTier::Owner
            }
            MemoryScope::OwnerCanonical => self.can_access_owner_canonical(),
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

    /// Returns true iff `(platform, actor_id)` is an explicitly configured Owner (or the local
    /// embedded WebUI `"webui"` / `"owner"` actor).
    pub fn is_verified_owner_actor(&self, platform: &str, actor_id: &str) -> bool {
        (platform == "webui" && actor_id == "owner")
            || self
                .owners
                .get(platform)
                .is_some_and(|list| list.iter().any(|id| id == actor_id))
    }

    /// Returns true iff `scope` is a verified Owner's `private/*` DM (or embedded `private/webui/owner`).
    /// Every `group/*` scope and every non-Owner guest DM returns `false` forever.
    pub fn is_verified_owner_private_scope(&self, scope: &ActiveScope) -> bool {
        matches!(
            scope,
            ActiveScope::Private { platform, id } if self.is_verified_owner_actor(platform, id)
        )
    }

    /// Resolves `effective_tier = min(actor_tier, max_tier_of_scope)`.
    /// Even `Owner` speaking inside a public group is capped at `TrustTier::Trusted`.
    /// Unverified `declared_tier == TrustTier::Owner` claims are clamped to `TrustTier::Trusted`
    /// unless `(platform, actor_id)` is a verified Owner.
    pub fn resolve_effective_tier(
        &self,
        platform: &str,
        actor_id: &str,
        declared_tier: TrustTier,
        scope: &ActiveScope,
    ) -> TrustTier {
        let base_tier = if self.is_verified_owner_actor(platform, actor_id) {
            TrustTier::Owner
        } else if self
            .trusted
            .get(platform)
            .is_some_and(|list| list.iter().any(|id| id == actor_id))
            || declared_tier == TrustTier::Owner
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
        let owner_canonical_allowed =
            self.is_verified_owner_private_scope(&scope) && effective_tier == TrustTier::Owner;
        ScopeCap {
            scope,
            effective_tier,
            owner_canonical_allowed,
            _seal: (),
        }
    }

    /// Mints a scope-bound maintenance capability (capped at the scope's own ceiling, never bypassing
    /// group `SelfPublic` write blocks or granting `OwnerCanonical` access).
    pub fn scope_maintenance_cap(&self, scope: ActiveScope) -> ScopeCap {
        let effective_tier = match &scope {
            ActiveScope::Group { .. } => TrustTier::Trusted,
            ActiveScope::Private { .. } => TrustTier::Trusted,
        };
        ScopeCap {
            scope,
            effective_tier,
            owner_canonical_allowed: false,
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
        assert!(
            guest_cap
                .authorize_read(&MemoryScope::OwnerCanonical)
                .is_err()
        );
        assert!(
            guest_cap
                .authorize_write(&MemoryScope::OwnerCanonical)
                .is_err()
        );
    }

    #[test]
    fn owner_canonical_is_strictly_restricted_to_private_owner() {
        let auth = sample_authority();
        let owner_dm = ActiveScope::private("telegram", "owner_1").unwrap();
        let group_a = ActiveScope::group("telegram", "grp_a").unwrap();

        let owner_dm_cap = auth.authorize(owner_dm, "owner_1", TrustTier::Member);
        assert!(owner_dm_cap.can_access_owner_canonical());
        assert!(
            owner_dm_cap
                .authorize_read(&MemoryScope::OwnerCanonical)
                .is_ok()
        );
        assert!(
            owner_dm_cap
                .authorize_write(&MemoryScope::OwnerCanonical)
                .is_ok()
        );
        assert!(
            owner_dm_cap
                .allowed_read_scopes_with_owner()
                .contains(&MemoryScope::OwnerCanonical)
        );

        // Even the Owner speaking inside a group/* scope is physically blocked!
        let owner_in_group = auth.authorize(group_a, "owner_1", TrustTier::Owner);
        assert!(!owner_in_group.can_access_owner_canonical());
        assert!(
            owner_in_group
                .authorize_read(&MemoryScope::OwnerCanonical)
                .is_err()
        );
        assert!(
            owner_in_group
                .authorize_write(&MemoryScope::OwnerCanonical)
                .is_err()
        );

        // Non-Owner guest DM is physically blocked even if adapter spoofs declared_tier=Owner
        // OR even if an Owner actor_id somehow interacts in a non-Owner DM scope!
        let guest_dm = ActiveScope::private("telegram", "guest_9").unwrap();
        let spoofed_guest = auth.authorize(guest_dm.clone(), "guest_9", TrustTier::Owner);
        assert_eq!(spoofed_guest.effective_tier(), TrustTier::Trusted);
        assert!(!spoofed_guest.can_access_owner_canonical());
        assert!(
            spoofed_guest
                .authorize_read(&MemoryScope::OwnerCanonical)
                .is_err()
        );
        assert!(
            spoofed_guest
                .authorize_write(&MemoryScope::OwnerCanonical)
                .is_err()
        );

        let owner_in_guest_dm = auth.authorize(guest_dm, "owner_1", TrustTier::Member);
        assert!(!owner_in_guest_dm.can_access_owner_canonical());
        assert!(
            owner_in_guest_dm
                .authorize_read(&MemoryScope::OwnerCanonical)
                .is_err()
        );
        assert!(
            owner_in_guest_dm
                .authorize_write(&MemoryScope::OwnerCanonical)
                .is_err()
        );

        // Embedded local WebChat `private/webui/owner` IS authorized.
        let webui_owner = ActiveScope::private("webui", "owner").unwrap();
        let webui_cap = auth.authorize(webui_owner, "owner", TrustTier::Member);
        assert_eq!(webui_cap.effective_tier(), TrustTier::Owner);
        assert!(webui_cap.can_access_owner_canonical());
        assert!(
            webui_cap
                .authorize_read(&MemoryScope::OwnerCanonical)
                .is_ok()
        );
        assert!(
            webui_cap
                .authorize_write(&MemoryScope::OwnerCanonical)
                .is_ok()
        );
    }
}
