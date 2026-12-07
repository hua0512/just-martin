use crate::core::types::{ActiveScope, InboundEvent, MemoryScope, TrustTier};
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;
use thiserror::Error;
use url::Url;

#[derive(Debug, Error)]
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

/// Verified public URL together with its pinned DNS resolutions (prevents DNS Rebinding TOCTOU).
#[derive(Debug, Clone)]
pub struct SafeResolvedUrl {
    pub url: Url,
    pub host: String,
    pub pinned_addrs: Vec<SocketAddr>,
}

/// System 0 Hard-Baked Scope Firewall & Trust Policy (NON-PLUGGABLE).
#[derive(Debug, Clone, Default)]
pub struct ScopeFirewall {
    owners: HashMap<String, Vec<String>>,
    trusted: HashMap<String, Vec<String>>,
}

impl ScopeFirewall {
    pub fn new(
        owners: HashMap<String, Vec<String>>,
        trusted: HashMap<String, Vec<String>>,
    ) -> Self {
        Self { owners, trusted }
    }

    /// Channel privilege ceiling:
    /// `effective_tier = min(actor_tier, max_tier_of_scope)`.
    /// Even OWNER in public groups is capped at TRUSTED read-only capabilities.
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

    pub fn allowed_read_scopes(&self, active: &ActiveScope) -> Vec<MemoryScope> {
        vec![MemoryScope::SelfPublic, active.as_memory_scope()]
    }

    pub fn assert_read_allowed(
        &self,
        active: &ActiveScope,
        target: &MemoryScope,
    ) -> Result<(), SecurityError> {
        let allowed = self.allowed_read_scopes(active);
        if allowed.contains(target) {
            Ok(())
        } else {
            Err(SecurityError::ReadDenied {
                active: active.to_key(),
                target: target.to_key(),
            })
        }
    }

    /// Bidirectional Information Flow Control (IFC):
    /// - Neither `group/*` nor `private/*` routine Dreaming may auto-write `self/*`.
    /// - Writing `self/*` requires `explicit_owner_public_update == true` + `TrustTier::Owner`.
    pub fn assert_write_allowed(
        &self,
        source: &MemoryScope,
        actor_tier: TrustTier,
        target: &MemoryScope,
        explicit_owner_public_update: bool,
    ) -> Result<(), SecurityError> {
        match target {
            MemoryScope::SelfPublic => {
                if explicit_owner_public_update && actor_tier == TrustTier::Owner {
                    Ok(())
                } else {
                    Err(SecurityError::WriteDenied {
                        source_scope: source.to_key(),
                        tier: actor_tier,
                        target: target.to_key(),
                    })
                }
            }
            MemoryScope::Active(_) => {
                if source == target {
                    Ok(())
                } else {
                    Err(SecurityError::WriteDenied {
                        source_scope: source.to_key(),
                        tier: actor_tier,
                        target: target.to_key(),
                    })
                }
            }
        }
    }

    /// Anti-SSRF validator returning pinned public SocketAddrs.
    /// Blocks non-http(s), embedded credentials, localhost/FQDN trailing-dot bypasses,
    /// and all non-public IPv4 / non-global-unicast IPv6 ranges (including transition prefixes).
    pub async fn assert_url_safe(&self, raw_url: &str) -> Result<SafeResolvedUrl, SecurityError> {
        let url = Url::parse(raw_url).map_err(|e| SecurityError::SsrfBlocked(e.to_string()))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(SecurityError::SsrfBlocked(format!(
                "unsupported scheme `{}`",
                url.scheme()
            )));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(SecurityError::SsrfBlocked(
                "embedded URL credentials are forbidden".to_string(),
            ));
        }
        let host = url
            .host_str()
            .ok_or_else(|| SecurityError::SsrfBlocked("missing host".to_string()))?
            .to_string();
        if host.is_empty() || host.ends_with('.') {
            return Err(SecurityError::SsrfBlocked(format!(
                "forbidden host `{host}`"
            )));
        }
        let lower = host.to_ascii_lowercase();
        if lower == "localhost"
            || lower.ends_with(".localhost")
            || lower.ends_with(".local")
            || lower.ends_with(".internal")
        {
            return Err(SecurityError::SsrfBlocked(format!(
                "forbidden host `{host}`"
            )));
        }
        let port = url.port_or_known_default().unwrap_or(443);

        if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
            if is_non_public_ip(ip) {
                return Err(SecurityError::SsrfBlocked(format!(
                    "non-public literal IP `{ip}`"
                )));
            }
            return Ok(SafeResolvedUrl {
                url,
                host,
                pinned_addrs: vec![SocketAddr::new(ip, port)],
            });
        }

        let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
            .await
            .map_err(|e| SecurityError::SsrfBlocked(format!("dns lookup failed: {e}")))?
            .collect();
        if addrs.is_empty() {
            return Err(SecurityError::SsrfBlocked(format!(
                "no addresses resolved for `{host}`"
            )));
        }
        for addr in &addrs {
            if is_non_public_ip(addr.ip()) {
                return Err(SecurityError::SsrfBlocked(format!(
                    "resolved non-public IP `{}` for `{host}`",
                    addr.ip()
                )));
            }
        }
        Ok(SafeResolvedUrl {
            url,
            host,
            pinned_addrs: addrs,
        })
    }

    /// Builds a `reqwest::Client` that pins the verified public IPs, disables HTTP redirects,
    /// and disables system proxy env vars (`no_proxy`) so `HTTP_PROXY` cannot bypass IP pinning.
    pub fn build_pinned_http_client(
        &self,
        resolved: &SafeResolvedUrl,
    ) -> Result<reqwest::Client, SecurityError> {
        reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15))
            .resolve_to_addrs(&resolved.host, &resolved.pinned_addrs)
            .build()
            .map_err(|e| SecurityError::SsrfBlocked(e.to_string()))
    }
}

pub fn is_non_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_non_public_v4(v4),
        IpAddr::V6(v6) => is_non_public_v6(v6),
    }
}

fn is_non_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_multicast()
        || a == 0                                        // 0.0.0.0/8 ("this network", routes to loopback on Linux)
        || (a == 100 && (64..=127).contains(&b))         // CGNAT 100.64.0.0/10
        || (a == 192 && b == 0 && c == 0)                // IETF Protocol Assignments 192.0.0.0/24
        || (a == 192 && b == 0 && c == 2)                // TEST-NET-1 192.0.2.0/24
        || (a == 198 && (b == 18 || b == 19))            // Benchmarking 198.18.0.0/15
        || (a == 198 && b == 51 && c == 100)             // TEST-NET-2 198.51.100.0/24
        || (a == 203 && b == 0 && c == 113)              // TEST-NET-3 203.0.113.0/24
        || a >= 240 // Reserved / future use
}

fn is_non_public_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_non_public_v4(v4);
    }
    if let Some(v4) = ip.to_ipv4() {
        return is_non_public_v4(v4);
    }
    let seg = ip.segments();
    // Strict allowlist: ONLY global unicast 2000::/3 may pass, excluding transition/special ranges.
    // Automatically rejects ::/128, ::1, ::ffff:0:0/96 (SIIT), 64:ff9b::/96 (NAT64), 100::/64 (Discard),
    // fc00::/7 (ULA), fe80::/10 (Link-local), fec0::/10 (Site-local), ff00::/8 (Multicast).
    let is_global_unicast = (seg[0] & 0xe000) == 0x2000;
    if !is_global_unicast {
        return true;
    }
    let is_6to4 = seg[0] == 0x2002; // 2002::/16
    let is_ietf_special = seg[0] == 0x2001 && seg[1] < 0x0200; // 2001::/23 (Teredo, Benchmarking, ORCHID)
    let is_documentation = seg[0] == 0x2001 && seg[1] == 0x0db8; // 2001:db8::/32
    is_6to4 || is_ietf_special || is_documentation
}

/// Safe Barge-in rule:
/// - Low-trust (`Unknown`/`Member`/`Bot`) can NEVER cancel an in-flight reply to `Owner`/`Trusted`.
/// - Only same-speaker follow-up or explicit reply-to-bot may trigger barge-in.
pub fn can_barge_in(
    in_flight_requester_id: &str,
    in_flight_requester_tier: TrustTier,
    incoming: &InboundEvent,
) -> bool {
    if in_flight_requester_tier >= TrustTier::Trusted && incoming.trust_tier < TrustTier::Trusted {
        return false;
    }
    incoming.actor_id == in_flight_requester_id || incoming.mentions_bot
}

/// Escapes XML special characters to prevent boundary tag breakouts in Zone 3 & Zone 4.
pub fn escape_xml_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Escapes untrusted group message into structured XML tag to block nickname spoofing & injection.
pub fn format_escaped_msg_tag(ev: &InboundEvent) -> String {
    let name: String = ev
        .actor_name
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n'))
        .take(32)
        .collect();
    let body = ev.text.as_deref().unwrap_or("");
    format!(
        "<msg id=\"{}\" uid=\"{}:{}\" tier=\"{}\" name=\"{}\">{}</msg>",
        escape_xml_text(&ev.event_id),
        escape_xml_text(&ev.platform),
        escape_xml_text(&ev.actor_id),
        ev.trust_tier.as_str(),
        escape_xml_text(&name),
        escape_xml_text(body),
    )
}

/// Breaks unlabeled Bot-to-Bot infinite loops in BOTH groups and non-Owner DMs without penalizing ignored self-talk:
/// - `observe_speaker`: resets streak when a different speaker intervenes, while preserving active cooldowns
///   against low-trust/bystander chatter (`now_ts < entry.2` is preserved unless a `>= Member` human speaks in a separate turn).
/// - `is_cooled_down`: checks backoff before replying (exempts `Owner` in private DMs).
/// - `record_bot_reply_to`: ONLY increments streak when the Bot ACTUALLY delivers a reply!
#[derive(Debug, Default)]
pub struct SingleActorLoopGuard {
    state: HashMap<String, (String, u32, i64)>, // scope -> (last_replied_actor, consecutive_replies, cooldown_until_ts)
}

const MAX_GUARD_ENTRIES: usize = 4_096;

impl SingleActorLoopGuard {
    /// Returns `true` when this speaker cleared a live streak or cooldown, i.e. when the
    /// persisted mirror of this scope's entry is now stale and must be dropped.
    pub fn observe_speaker(
        &mut self,
        scope: &ActiveScope,
        actor_id: &str,
        speaker_tier: TrustTier,
        now_ts: i64,
    ) -> bool {
        if let Some(entry) = self.state.get_mut(&scope.to_key())
            && entry.0 != actor_id
        {
            // Never let an active cooldown be wiped by an Unknown/Bot bystander!
            if now_ts < entry.2 && speaker_tier < TrustTier::Member {
                return false;
            }
            let cleared = entry.1 > 0 || entry.2 > 0;
            entry.0 = actor_id.to_string();
            entry.1 = 0;
            entry.2 = 0;
            return cleared;
        }
        false
    }

    /// Current `(last_replied_actor, consecutive_replies, cooldown_until_ts)` for `scope`.
    pub fn entry(&self, scope: &ActiveScope) -> Option<(String, u32, i64)> {
        self.state.get(&scope.to_key()).cloned()
    }

    /// Reinstates one entry loaded from SQLite at startup.
    pub fn restore_entry(
        &mut self,
        scope_key: String,
        actor_id: String,
        streak: u32,
        cooldown_until: i64,
    ) {
        if self.state.len() < MAX_GUARD_ENTRIES {
            self.state
                .insert(scope_key, (actor_id, streak, cooldown_until));
        }
    }

    pub fn is_cooled_down(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        actor_tier: TrustTier,
        now_ts: i64,
    ) -> bool {
        if scope.is_private() && actor_tier == TrustTier::Owner {
            return false;
        }
        self.state
            .get(&scope.to_key())
            .is_some_and(|(last, _, until)| last == actor_id && now_ts < *until)
    }

    pub fn record_bot_reply_to(
        &mut self,
        scope: &ActiveScope,
        actor_id: &str,
        actor_tier: TrustTier,
        now_ts: i64,
    ) {
        if scope.is_private() && actor_tier == TrustTier::Owner {
            return;
        }
        let scope_key = scope.to_key();
        if self.state.len() >= MAX_GUARD_ENTRIES && !self.state.contains_key(&scope_key) {
            // Evict expired/zero-streak entries first before dropping any active cooldowns
            self.state
                .retain(|_, (_, streak, until)| *streak > 0 && *until > now_ts);
            if self.state.len() >= MAX_GUARD_ENTRIES {
                let oldest_key = self
                    .state
                    .iter()
                    .min_by_key(|(_, (_, _, until))| *until)
                    .map(|(k, _)| k.clone());
                if let Some(k) = oldest_key {
                    self.state.remove(&k);
                }
            }
        }
        let entry = self
            .state
            .entry(scope_key)
            .or_insert_with(|| (actor_id.to_string(), 0, 0));
        if entry.0 != actor_id {
            entry.0 = actor_id.to_string();
            entry.1 = 1;
            entry.2 = 0;
            return;
        }
        entry.1 += 1;
        if entry.1 >= 4 {
            let backoff_ms = 60_000_i64 * (1_i64 << (entry.1 - 4).min(4));
            entry.2 = now_ts + backoff_ms;
        }
    }
}

/// Dual-layer Slow-Brain Budget Guard (blocks single-account AND multi-alt-account flooding):
/// - Max 1 concurrent running slow task per scope;
/// - Per-scope sliding window cap (default: 4 slow tasks / 10 min);
/// - Per-actor sliding window cap (default: 2 slow tasks / 10 min).
#[derive(Debug)]
pub struct SlowBrainBudgetGuard {
    window_ms: i64,
    max_per_scope: usize,
    max_per_actor: usize,
    running_scopes: HashSet<String>,
    scope_hits: HashMap<String, VecDeque<i64>>,
    actor_hits: HashMap<String, VecDeque<i64>>,
}

impl Default for SlowBrainBudgetGuard {
    fn default() -> Self {
        Self::new(10 * 60_000, 4, 2)
    }
}

impl SlowBrainBudgetGuard {
    pub fn new(window_ms: i64, max_per_scope: usize, max_per_actor: usize) -> Self {
        Self {
            window_ms,
            max_per_scope,
            max_per_actor,
            running_scopes: HashSet::new(),
            scope_hits: HashMap::new(),
            actor_hits: HashMap::new(),
        }
    }

    /// Read-only budget check used for side-effect-free eval / dry-run replays.
    pub fn can_acquire(
        &self,
        scope: &ActiveScope,
        actor_id: &str,
        effective_tier: TrustTier,
        now_ts: i64,
    ) -> Result<(), &'static str> {
        if effective_tier < TrustTier::Member {
            return Err("tier below MEMBER denied slow brain");
        }
        let scope_key = scope.to_key();
        if self.running_scopes.contains(&scope_key) {
            return Err("scope already has an active slow task");
        }
        let cutoff = now_ts - self.window_ms;
        if effective_tier < TrustTier::Owner {
            let scope_active = self
                .scope_hits
                .get(&scope_key)
                .map(|q| q.iter().filter(|&&t| t >= cutoff).count())
                .unwrap_or(0);
            if scope_active >= self.max_per_scope {
                return Err("per-scope slow brain budget exhausted");
            }
            let actor_key = format!("{scope_key}::{actor_id}");
            let actor_active = self
                .actor_hits
                .get(&actor_key)
                .map(|q| q.iter().filter(|&&t| t >= cutoff).count())
                .unwrap_or(0);
            if actor_active >= self.max_per_actor {
                return Err("per-actor slow brain budget exhausted");
            }
        }
        Ok(())
    }

    pub fn try_acquire(
        &mut self,
        scope: &ActiveScope,
        actor_id: &str,
        effective_tier: TrustTier,
        now_ts: i64,
    ) -> Result<(), &'static str> {
        if effective_tier < TrustTier::Member {
            return Err("tier below MEMBER denied slow brain");
        }
        let scope_key = scope.to_key();
        if self.running_scopes.contains(&scope_key) {
            return Err("scope already has an active slow task");
        }

        let cutoff = now_ts - self.window_ms;
        if self.scope_hits.len() >= MAX_GUARD_ENTRIES || self.actor_hits.len() >= MAX_GUARD_ENTRIES
        {
            self.prune_expired(cutoff);
        }

        let s_hist = self.scope_hits.entry(scope_key.clone()).or_default();
        while s_hist.front().is_some_and(|&t| t < cutoff) {
            s_hist.pop_front();
        }
        if effective_tier < TrustTier::Owner && s_hist.len() >= self.max_per_scope {
            return Err("per-scope slow brain budget exhausted");
        }

        let actor_key = format!("{scope_key}::{actor_id}");
        let a_hist = self.actor_hits.entry(actor_key).or_default();
        while a_hist.front().is_some_and(|&t| t < cutoff) {
            a_hist.pop_front();
        }
        if effective_tier < TrustTier::Owner && a_hist.len() >= self.max_per_actor {
            return Err("per-actor slow brain budget exhausted");
        }

        s_hist.push_back(now_ts);
        a_hist.push_back(now_ts);
        self.running_scopes.insert(scope_key);
        Ok(())
    }

    fn prune_expired(&mut self, cutoff: i64) {
        self.scope_hits.retain(|_, q| {
            while q.front().is_some_and(|&t| t < cutoff) {
                q.pop_front();
            }
            !q.is_empty()
        });
        self.actor_hits.retain(|_, q| {
            while q.front().is_some_and(|&t| t < cutoff) {
                q.pop_front();
            }
            !q.is_empty()
        });
    }

    pub fn release(&mut self, scope: &ActiveScope) {
        self.running_scopes.remove(&scope.to_key());
    }

    pub fn window_ms(&self) -> i64 {
        self.window_ms
    }

    /// Replays one historical slow-task start (oldest first) loaded from `worker_tasks` at startup.
    /// Never marks the scope as running: tasks interrupted by a restart are already failed.
    pub fn restore_hit(&mut self, scope_key: &str, actor_id: &str, ts: i64) {
        if self.scope_hits.len() >= MAX_GUARD_ENTRIES || self.actor_hits.len() >= MAX_GUARD_ENTRIES
        {
            return;
        }
        self.scope_hits
            .entry(scope_key.to_string())
            .or_default()
            .push_back(ts);
        self.actor_hits
            .entry(format!("{scope_key}::{actor_id}"))
            .or_default()
            .push_back(ts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_firewall_blocks_cross_scope_reads_and_self_writes() {
        let mut owners = HashMap::new();
        owners.insert("qq".to_string(), vec!["owner1".to_string()]);
        let fw = ScopeFirewall::new(owners, HashMap::new());

        let group_a = ActiveScope::group("qq", "1001").unwrap();
        let group_b = ActiveScope::group("qq", "1002").unwrap();
        let dm_owner = ActiveScope::private("qq", "owner1").unwrap();

        assert!(
            fw.assert_read_allowed(&group_a, &MemoryScope::SelfPublic)
                .is_ok()
        );
        assert!(
            fw.assert_read_allowed(&group_a, &group_a.as_memory_scope())
                .is_ok()
        );
        assert!(
            fw.assert_read_allowed(&group_a, &group_b.as_memory_scope())
                .is_err()
        );
        assert!(
            fw.assert_read_allowed(&group_a, &dm_owner.as_memory_scope())
                .is_err()
        );

        assert!(
            fw.assert_write_allowed(
                &group_a.as_memory_scope(),
                TrustTier::Owner,
                &MemoryScope::SelfPublic,
                false
            )
            .is_err()
        );
        assert!(
            fw.assert_write_allowed(
                &dm_owner.as_memory_scope(),
                TrustTier::Owner,
                &MemoryScope::SelfPublic,
                false
            )
            .is_err()
        );
        assert!(
            fw.assert_write_allowed(
                &dm_owner.as_memory_scope(),
                TrustTier::Owner,
                &MemoryScope::SelfPublic,
                true
            )
            .is_ok()
        );

        assert_eq!(
            fw.resolve_effective_tier("qq", "owner1", TrustTier::Member, &group_a),
            TrustTier::Trusted
        );
        assert_eq!(
            fw.resolve_effective_tier("qq", "owner1", TrustTier::Member, &dm_owner),
            TrustTier::Owner
        );
    }

    #[tokio::test]
    async fn anti_ssrf_blocks_local_napcat_benchmark_zero_net_and_nat64() {
        let fw = ScopeFirewall::default();
        assert!(
            fw.assert_url_safe("http://127.0.0.1:3000/get_msg")
                .await
                .is_err()
        );
        assert!(fw.assert_url_safe("http://0.1.2.3:3000/").await.is_err());
        assert!(fw.assert_url_safe("http://198.18.0.1/").await.is_err());
        assert!(
            fw.assert_url_safe("http://[64:ff9b::127.0.0.1]/")
                .await
                .is_err()
        );
        assert!(fw.assert_url_safe("http://[::127.0.0.1]/").await.is_err());
        assert!(
            fw.assert_url_safe("http://[::ffff:0:127.0.0.1]/")
                .await
                .is_err()
        );
        assert!(
            fw.assert_url_safe("http://[2002:7f00:0001::1]/")
                .await
                .is_err()
        );
        assert!(fw.assert_url_safe("http://[fec0::1]/").await.is_err());
        assert!(fw.assert_url_safe("http://localhost:8080").await.is_err());
        assert!(fw.assert_url_safe("http://localhost.:8080").await.is_err());
        assert!(
            fw.assert_url_safe("http://svc.internal./api")
                .await
                .is_err()
        );
        assert!(
            fw.assert_url_safe("http://user:pass@93.184.216.34/")
                .await
                .is_err()
        );
        assert!(
            fw.assert_url_safe("http://192.168.1.1/admin")
                .await
                .is_err()
        );
        assert!(
            fw.assert_url_safe("http://169.254.169.254/latest/meta-data")
                .await
                .is_err()
        );
        assert!(fw.assert_url_safe("file:///etc/passwd").await.is_err());
    }

    #[test]
    fn single_actor_loop_guard_ignores_self_talk_and_blocks_actual_bot_pingpong() {
        let mut guard = SingleActorLoopGuard::default();
        let group = ActiveScope::group("qq", "999").unwrap();
        let dm_stranger = ActiveScope::private("qq", "stranger").unwrap();
        let dm_owner = ActiveScope::private("qq", "owner").unwrap();

        // User sends 5 ignored messages -> NEVER cooled down!
        for _ in 0..5 {
            guard.observe_speaker(&group, "alice", TrustTier::Member, 1_000);
            assert!(!guard.is_cooled_down(&group, "alice", TrustTier::Member, 1_000));
        }

        // Actual 4 consecutive Bot replies to bot_b trigger backoff
        for i in 0..4 {
            guard.record_bot_reply_to(&group, "bot_b", TrustTier::Bot, 2_000 + i * 1_000);
        }
        assert!(guard.is_cooled_down(&group, "bot_b", TrustTier::Bot, 6_000));

        // Unknown bystander MUST NOT wipe active bot_b cooldown!
        guard.observe_speaker(&group, "troll_alt", TrustTier::Unknown, 6_500);
        assert!(guard.is_cooled_down(&group, "bot_b", TrustTier::Bot, 6_600));

        // Intervening Member human resets streak
        guard.observe_speaker(&group, "human_c", TrustTier::Member, 7_000);
        assert!(!guard.is_cooled_down(&group, "bot_b", TrustTier::Bot, 7_000));

        // Non-Owner DM userbot ping-pong ALSO triggers backoff; Owner DM is exempt!
        for i in 0..4 {
            guard.record_bot_reply_to(
                &dm_stranger,
                "stranger",
                TrustTier::Unknown,
                2_000 + i * 1_000,
            );
            guard.record_bot_reply_to(&dm_owner, "owner", TrustTier::Owner, 2_000 + i * 1_000);
        }
        assert!(guard.is_cooled_down(&dm_stranger, "stranger", TrustTier::Unknown, 6_000));
        assert!(!guard.is_cooled_down(&dm_owner, "owner", TrustTier::Owner, 6_000));
    }

    #[test]
    fn slow_brain_budget_guard_blocks_two_alt_account_flooding() {
        let mut budget = SlowBrainBudgetGuard::new(600_000, 3, 2);
        let group = ActiveScope::group("qq", "1001").unwrap();

        assert!(
            budget
                .try_acquire(&group, "alt1", TrustTier::Member, 1_000)
                .is_ok()
        );
        // Concurrent second task in same scope blocked!
        assert!(
            budget
                .try_acquire(&group, "alt2", TrustTier::Member, 1_100)
                .is_err()
        );
        budget.release(&group);

        assert!(
            budget
                .try_acquire(&group, "alt1", TrustTier::Member, 2_000)
                .is_ok()
        );
        budget.release(&group);
        // alt1 hits per-actor limit (2)
        assert!(
            budget
                .try_acquire(&group, "alt1", TrustTier::Member, 3_000)
                .is_err()
        );

        // alt2 takes the 3rd per-scope slot
        assert!(
            budget
                .try_acquire(&group, "alt2", TrustTier::Member, 4_000)
                .is_ok()
        );
        budget.release(&group);
        // alt2 is now blocked by per-scope limit (3), defeating 2-alt rotation!
        assert!(
            budget
                .try_acquire(&group, "alt2", TrustTier::Member, 5_000)
                .is_err()
        );
    }
}
