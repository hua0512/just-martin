//! Zero-Trust, Progressive-Disclosure MCP Capability Plane (`McpGateway`).
//!
//! Strictly attached behind System 0 (`SandboxedToolExecutor` inside `SlowWorker`);
//! `VoiceFast` NEVER receives MCP tool schemas.

pub mod security;
pub mod transport;

use crate::core::seams::{EmbeddingPurpose, EmbeddingSeam, ToolSpec};
use crate::core::types::{ActiveScope, TaskComplexity, TrustTier};
use crate::harness::firewall::{ScopeFirewall, escape_xml_text};
use crate::memory::embedding::{cosine_i8_unit, quantize_unit_i8};
use crate::memory::store::ScopedMemoryStore;
use crate::memory::v2_store::{McpPinStatus, McpToolPinRecord};
use crate::skills::mcp::security::{
    canonical_mcp_tool_id, format_sandboxed_mcp_result, sanitize_and_validate_tool_metadata,
    validate_arguments_against_schema,
};
use crate::skills::mcp::transport::{
    McpRawTool, McpTransport, StdioTransport, StreamableHttpTransport,
};
use futures_util::stream::{FuturesUnordered, StreamExt};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as TokioMutex, Semaphore};
use tokio_util::sync::CancellationToken;

pub const MAX_HOT_MCP_TOOLS: usize = 6;
pub const MAX_PER_SCOPE_TRANSPORTS: usize = 8;
pub const MAX_DISCOVER_XML_CHARS: usize = 2_400;
pub const MAX_TTL_CACHE_ENTRIES: usize = 256;
pub const MAX_TTL_CACHE_BYTES: usize = 2 * 1024 * 1024;
const BREAKER_WINDOW_SECS: u64 = 60;
const BREAKER_MIN_CALLS: usize = 4;
const BREAKER_FAILURE_RATIO: f64 = 0.50;
const BREAKER_OPEN_SECS: u64 = 30;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServersFile {
    /// Optional override for `mcp_discover` dense cosine floor (default `(emb.min_cosine - 0.08).clamp(0.35, 0.55)`).
    #[serde(default)]
    pub discover_min_cosine: Option<f32>,
    #[serde(default)]
    pub servers: HashMap<String, McpServerConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum McpTransportKind {
    #[default]
    StreamableHttp,
    Stdio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpPinPolicy {
    Strict,
    #[default]
    Tofu,
    Dev,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpStartupMode {
    Eager,
    #[default]
    OnDemand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpSessionIsolation {
    #[default]
    SharedStateless,
    PerScope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpExposure {
    Hot,
    #[default]
    Catalog,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpMutability {
    ReadOnly,
    IdempotentWrite,
    #[default]
    SideEffecting,
}

impl McpMutability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::IdempotentWrite => "idempotent_write",
            Self::SideEffecting => "side_effecting",
        }
    }

    pub fn is_mutating(self) -> bool {
        !matches!(self, Self::ReadOnly)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpScopePolicy {
    #[default]
    All,
    PrivateOnly,
    GroupsOnly,
    Allowlist(Vec<String>),
}

impl McpScopePolicy {
    pub fn allows(&self, scope: &ActiveScope) -> bool {
        match self {
            Self::All => true,
            Self::PrivateOnly => scope.is_private(),
            Self::GroupsOnly => scope.is_group(),
            Self::Allowlist(list) => {
                let key = scope.to_key();
                list.iter().any(|s| s == &key)
            }
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolPolicy {
    #[serde(default)]
    pub exposure: Option<McpExposure>,
    #[serde(default)]
    pub mutability: Option<McpMutability>,
    #[serde(default)]
    pub min_trust_tier: Option<TrustTier>,
    #[serde(default)]
    pub scope_policy: Option<McpScopePolicy>,
    #[serde(default)]
    pub cache_ttl_secs: Option<u64>,
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Forces explicit Owner DM / WebUI approval even on clean runs or matching SinkEnvelopes.
    #[serde(default)]
    pub always_require_approval: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerConfig {
    #[serde(default)]
    pub transport: McpTransportKind,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub allow_localhost: bool,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub header_envs: HashMap<String, String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env_pass: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub pin_policy: Option<McpPinPolicy>,
    #[serde(default)]
    pub startup: McpStartupMode,
    #[serde(default = "default_idle_ttl_secs")]
    pub idle_ttl_secs: u64,
    #[serde(default)]
    pub session_isolation: McpSessionIsolation,
    #[serde(default)]
    pub scope_policy: McpScopePolicy,
    #[serde(default = "default_min_trust")]
    pub min_trust_tier: TrustTier,
    #[serde(default)]
    pub default_mutability: McpMutability,
    #[serde(default = "default_max_inflight")]
    pub max_inflight: usize,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub domain_label: Option<String>,
    #[serde(default)]
    pub tools: HashMap<String, McpToolPolicy>,
}

fn default_idle_ttl_secs() -> u64 {
    600
}
fn default_min_trust() -> TrustTier {
    TrustTier::Member
}
fn default_max_inflight() -> usize {
    4
}
fn default_timeout_ms() -> u64 {
    12_000
}

impl McpServerConfig {
    pub fn effective_pin_policy(&self) -> McpPinPolicy {
        self.pin_policy.unwrap_or(match self.transport {
            McpTransportKind::StreamableHttp => McpPinPolicy::Strict,
            McpTransportKind::Stdio => McpPinPolicy::Tofu,
        })
    }

    pub fn resolved_headers(&self) -> Vec<(String, String)> {
        let mut map = self.headers.clone();
        for (hk, env_name) in &self.header_envs {
            if let Ok(val) = std::env::var(env_name)
                && !val.trim().is_empty()
            {
                map.insert(hk.clone(), val);
            }
        }
        map.into_iter().collect()
    }
}

#[derive(Debug, Clone)]
pub struct CatalogToolEntry {
    pub canonical_id: String,
    pub server_id: String,
    pub tool_name: String,
    pub schema_sha256: String,
    pub pin_status: McpPinStatus,
    pub quarantine_reason: Option<String>,
    pub description: String,
    pub input_schema: Value,
    pub param_names: Vec<String>,
    pub search_terms: Vec<String>,
    pub embed_text: String,
    pub exposure: McpExposure,
    pub mutability: McpMutability,
    pub min_trust_tier: TrustTier,
    pub scope_policy: McpScopePolicy,
    pub cache_ttl_secs: u64,
    pub aliases: Vec<String>,
    pub always_require_approval: bool,
}

impl CatalogToolEntry {
    pub fn is_authorized_for(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        complexity: TaskComplexity,
    ) -> bool {
        if self.pin_status != McpPinStatus::Approved {
            return false;
        }
        if effective_tier < self.min_trust_tier {
            return false;
        }
        if !self.scope_policy.allows(scope) {
            return false;
        }
        if complexity == TaskComplexity::FastTool
            && (self.exposure != McpExposure::Hot || self.mutability.is_mutating())
        {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone)]
pub struct McpSyncServerSummary {
    pub server_id: String,
    pub approved: usize,
    pub pending: usize,
    pub quarantined: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct McpServerStatus {
    pub server_id: String,
    pub transport: McpTransportKind,
    pub startup: McpStartupMode,
    pub health: String,
    pub breaker_open: bool,
    pub approved: usize,
    pub pending: usize,
    pub quarantined: usize,
}

#[derive(Debug, Clone)]
pub struct McpResolvedTool {
    pub canonical_id: String,
    pub server_id: String,
    pub tool_name: String,
    pub mutability: McpMutability,
}

#[derive(Default)]
struct McpBreaker {
    outcomes: VecDeque<(Instant, bool)>,
    open_until: Option<Instant>,
}

impl McpBreaker {
    fn is_open(&mut self, now: Instant) -> bool {
        if let Some(until) = self.open_until {
            if now < until {
                return true;
            }
            self.open_until = None;
        }
        false
    }

    fn record(&mut self, now: Instant, ok: bool) {
        if ok {
            self.open_until = None;
        }
        self.outcomes.push_back((now, ok));
        let window = Duration::from_secs(BREAKER_WINDOW_SECS);
        while let Some((ts, _)) = self.outcomes.front() {
            if now.saturating_duration_since(*ts) > window {
                self.outcomes.pop_front();
            } else {
                break;
            }
        }
        if !ok && self.outcomes.len() >= BREAKER_MIN_CALLS {
            let fails = self.outcomes.iter().filter(|(_, s)| !*s).count();
            if (fails as f64 / self.outcomes.len() as f64) >= BREAKER_FAILURE_RATIO {
                self.open_until = Some(now + Duration::from_secs(BREAKER_OPEN_SECS));
            }
        }
    }
}

struct PooledTransport {
    transport: Arc<dyn McpTransport>,
    last_used: Instant,
}

struct ServerRuntime {
    cfg: McpServerConfig,
    sem: Arc<Semaphore>,
    breaker: StdMutex<McpBreaker>,
    shared: TokioMutex<Option<PooledTransport>>,
    per_scope: TokioMutex<HashMap<String, PooledTransport>>,
    override_transport: Option<Arc<dyn McpTransport>>,
    synced_once: AtomicBool,
}

struct CachedToolOutput {
    value: String,
    expires_at: Instant,
    bytes: usize,
    generation: u64,
}

#[derive(Default)]
struct ReadOnlyTtlCache {
    order: VecDeque<(String, u64)>,
    entries: HashMap<String, CachedToolOutput>,
    total_bytes: usize,
    next_gen: u64,
}

impl ReadOnlyTtlCache {
    fn get(&mut self, key: &str, now: Instant) -> Option<String> {
        let expired = self.entries.get(key).is_some_and(|e| now >= e.expires_at);
        if expired {
            if let Some(old) = self.entries.remove(key) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            }
            return None;
        }
        // True LRU refresh: bump generation and push key to back of `order` on hit.
        if let Some(entry) = self.entries.get_mut(key) {
            self.next_gen = self.next_gen.wrapping_add(1);
            entry.generation = self.next_gen;
            let val = entry.value.clone();
            self.order.push_back((key.to_string(), self.next_gen));
            // Compact stale generation markers periodically so `order` stays O(entries).
            if self.order.len() > MAX_TTL_CACHE_ENTRIES * 4 {
                let entries = &self.entries;
                self.order
                    .retain(|(k, g)| entries.get(k).is_some_and(|e| e.generation == *g));
            }
            return Some(val);
        }
        None
    }

    fn insert(&mut self, key: String, value: String, ttl: Duration, now: Instant) {
        let bytes = key.len() + value.len();
        if bytes > MAX_TTL_CACHE_BYTES / 4 {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while (self.entries.len() >= MAX_TTL_CACHE_ENTRIES
            || self.total_bytes + bytes > MAX_TTL_CACHE_BYTES)
            && let Some((evict_key, evict_gen)) = self.order.pop_front()
        {
            if self
                .entries
                .get(&evict_key)
                .is_some_and(|e| e.generation == evict_gen)
                && let Some(evicted) = self.entries.remove(&evict_key)
            {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.next_gen = self.next_gen.wrapping_add(1);
        let generation = self.next_gen;
        self.total_bytes += bytes;
        self.order.push_back((key.clone(), generation));
        self.entries.insert(
            key,
            CachedToolOutput {
                value,
                expires_at: now + ttl,
                bytes,
                generation,
            },
        );
    }
}

/// System-0-governed MCP Gateway managing server pools, cryptographic tool pins,
/// progressive discovery, argument validation, caching, and graceful teardown.
pub struct McpGateway {
    memory: Arc<ScopedMemoryStore>,
    firewall: ScopeFirewall,
    embedding: Option<Arc<dyn EmbeddingSeam>>,
    discover_min_cosine: Option<f32>,
    servers: HashMap<String, Arc<ServerRuntime>>,
    catalog: StdMutex<Vec<CatalogToolEntry>>,
    last_data_version: AtomicI64,
    ttl_cache: StdMutex<ReadOnlyTtlCache>,
}

impl McpGateway {
    pub fn from_file(
        path: impl AsRef<Path>,
        memory: Arc<ScopedMemoryStore>,
        firewall: ScopeFirewall,
        embedding: Option<Arc<dyn EmbeddingSeam>>,
    ) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref()).map_err(|e| {
            format!(
                "failed to read MCP config `{}`: {e}",
                path.as_ref().display()
            )
        })?;
        let parsed: McpServersFile = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid MCP config JSON `{}`: {e}", path.as_ref().display()))?;
        Ok(Self::from_config(parsed, memory, firewall, embedding))
    }

    pub fn from_config(
        cfg_file: McpServersFile,
        memory: Arc<ScopedMemoryStore>,
        firewall: ScopeFirewall,
        embedding: Option<Arc<dyn EmbeddingSeam>>,
    ) -> Self {
        let mut servers = HashMap::new();
        for (sid, cfg) in cfg_file.servers {
            let max_inf = cfg.max_inflight.clamp(1, 32);
            servers.insert(
                sid,
                Arc::new(ServerRuntime {
                    cfg,
                    sem: Arc::new(Semaphore::new(max_inf)),
                    breaker: StdMutex::new(McpBreaker::default()),
                    shared: TokioMutex::new(None),
                    per_scope: TokioMutex::new(HashMap::new()),
                    override_transport: None,
                    synced_once: AtomicBool::new(false),
                }),
            );
        }
        let dv = memory.pragma_data_version().unwrap_or(0);
        let discover_min_cosine = cfg_file
            .discover_min_cosine
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.05, 0.95));
        let gw = Self {
            memory,
            firewall,
            embedding,
            discover_min_cosine,
            servers,
            catalog: StdMutex::new(Vec::new()),
            last_data_version: AtomicI64::new(dv),
            ttl_cache: StdMutex::new(ReadOnlyTtlCache::default()),
        };
        gw.hydrate_catalog_from_pins();
        gw
    }

    /// Test/eval helper: attaches a deterministic `McpTransport` (e.g., `MockMcpTransport`) to a server ID.
    pub fn with_mock_server(
        mut self,
        server_id: impl Into<String>,
        cfg: McpServerConfig,
        transport: Arc<dyn McpTransport>,
    ) -> Self {
        let max_inf = cfg.max_inflight.clamp(1, 32);
        self.servers.insert(
            server_id.into(),
            Arc::new(ServerRuntime {
                cfg,
                sem: Arc::new(Semaphore::new(max_inf)),
                breaker: StdMutex::new(McpBreaker::default()),
                shared: TokioMutex::new(None),
                per_scope: TokioMutex::new(HashMap::new()),
                override_transport: Some(transport),
                synced_once: AtomicBool::new(false),
            }),
        );
        self.hydrate_catalog_from_pins();
        self
    }

    fn build_catalog_entry_from_pin(
        &self,
        pin: &McpToolPinRecord,
        cfg: &McpServerConfig,
    ) -> CatalogToolEntry {
        let input_schema: Value = serde_json::from_str(&pin.input_schema_json)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
        let param_names: Vec<String> = input_schema
            .get("properties")
            .and_then(Value::as_object)
            .map(|props| props.keys().cloned().collect())
            .unwrap_or_default();

        let t_pol = cfg.tools.get(&pin.tool_name);
        let mut mutability = t_pol
            .and_then(|p| p.mutability)
            .unwrap_or(cfg.default_mutability);
        let mut min_trust_tier = t_pol
            .and_then(|p| p.min_trust_tier)
            .unwrap_or(cfg.min_trust_tier);
        if pin.destructive_hint {
            mutability = McpMutability::SideEffecting;
            min_trust_tier = min_trust_tier.max(TrustTier::Owner);
        }
        let exposure = t_pol
            .and_then(|p| p.exposure)
            .unwrap_or(McpExposure::Catalog);
        let scope_policy = t_pol
            .and_then(|p| p.scope_policy.clone())
            .unwrap_or_else(|| cfg.scope_policy.clone());
        let cache_ttl_secs = t_pol.and_then(|p| p.cache_ttl_secs).unwrap_or(0);
        let aliases = t_pol.map(|p| p.aliases.clone()).unwrap_or_default();

        let search_raw = format!(
            "{} {} {} {} {}",
            pin.server_id,
            pin.tool_name,
            pin.description,
            param_names.join(" "),
            aliases.join(" ")
        );
        let search_terms = self.memory.segment_terms_for_query(&search_raw);
        let embed_text = format!(
            "{} {}: {} ({})",
            pin.server_id,
            pin.tool_name,
            pin.description,
            param_names.join(", ")
        );

        CatalogToolEntry {
            canonical_id: pin.canonical_id.clone(),
            server_id: pin.server_id.clone(),
            tool_name: pin.tool_name.clone(),
            schema_sha256: pin.schema_sha256.clone(),
            pin_status: pin.status,
            quarantine_reason: pin.quarantine_reason.clone(),
            description: pin.description.clone(),
            input_schema,
            param_names,
            search_terms,
            embed_text,
            exposure,
            mutability,
            min_trust_tier,
            scope_policy,
            cache_ttl_secs,
            aliases,
            always_require_approval: t_pol.is_some_and(|p| p.always_require_approval),
        }
    }

    /// Syncs `mcp_tools_fts` for every configured server using full enriched catalog metadata
    /// (including configured `aliases`) so `on_demand` hydrated servers and CLI `mcp approve` updates
    /// are immediately searchable by alias and description via SQLite FTS5 BM25.
    fn sync_catalog_fts_from_entries(&self, entries: &[CatalogToolEntry]) {
        let mut by_server: HashMap<&str, Vec<(String, String)>> = self
            .servers
            .keys()
            .map(|sid| (sid.as_str(), Vec::new()))
            .collect();
        for e in entries {
            if e.pin_status != McpPinStatus::Approved {
                continue;
            }
            let raw = format!(
                "{} {} {} {} {}",
                e.server_id,
                e.tool_name,
                e.description,
                e.param_names.join(" "),
                e.aliases.join(" ")
            );
            by_server
                .entry(e.server_id.as_str())
                .or_default()
                .push((e.canonical_id.clone(), raw));
        }
        for (sid, approved_fts) in by_server {
            let _ = self.memory.sync_mcp_server_fts(sid, &approved_fts);
        }
    }

    /// Hydrates `self.catalog` directly from persisted `mcp_tool_pins` so `startup: "on_demand"`
    /// servers work immediately at boot without spawning idle subprocesses.
    fn hydrate_catalog_from_pins(&self) {
        let Ok(pins) = self.memory.load_mcp_tool_pins() else {
            return;
        };
        let mut hydrated = Vec::new();
        for pin in pins {
            let Some(rt) = self.servers.get(&pin.server_id) else {
                continue;
            };
            hydrated.push(self.build_catalog_entry_from_pin(&pin, &rt.cfg));
        }
        hydrated.sort_by(|a, b| a.canonical_id.cmp(&b.canonical_id));
        self.sync_catalog_fts_from_entries(&hydrated);
        let mut cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
        *cat = hydrated;
    }

    fn has_unsynced_lazy_on_demand_server(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
    ) -> bool {
        let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
        for (sid, rt) in &self.servers {
            if rt.cfg.startup != McpStartupMode::OnDemand
                || rt.synced_once.load(Ordering::SeqCst)
                || rt.cfg.effective_pin_policy() == McpPinPolicy::Strict
                || self.server_breaker_open(sid)
            {
                continue;
            }
            if effective_tier < rt.cfg.min_trust_tier || !rt.cfg.scope_policy.allows(scope) {
                continue;
            }
            if !cat.iter().any(|e| e.server_id == *sid) {
                return true;
            }
        }
        false
    }

    pub fn server_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.servers.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Initializes and syncs all configured servers CONCURRENTLY (respecting `startup == Eager`
    /// unless `force_all == true`), runs the Recursive Schema Metadata Firewall, verifies/updates
    /// SHA-256 `mcp_tool_pins` + `mcp_tools_fts`, and backfills `memory_embeddings('mcp_tool')`.
    pub async fn sync_servers(&self, force_all: bool) -> Vec<McpSyncServerSummary> {
        let mut ids: Vec<String> = self.servers.keys().cloned().collect();
        ids.sort();
        let mut futs = FuturesUnordered::new();
        for sid in ids {
            let Some(rt) = self.servers.get(&sid) else {
                continue;
            };
            if !force_all
                && rt.cfg.startup == McpStartupMode::OnDemand
                && rt.override_transport.is_none()
            {
                continue;
            }
            let rt_c = Arc::clone(rt);
            futs.push(async move { self.sync_one_server(&sid, &rt_c).await });
        }
        let mut summaries = Vec::new();
        while let Some(sum) = futs.next().await {
            summaries.push(sum);
        }
        summaries.sort_by(|a, b| a.server_id.cmp(&b.server_id));
        let _ = self.backfill_tool_embeddings().await;
        summaries
    }

    async fn sync_one_server(
        &self,
        server_id: &str,
        rt: &Arc<ServerRuntime>,
    ) -> McpSyncServerSummary {
        let timeout = Duration::from_millis(rt.cfg.timeout_ms.clamp(1_000, 60_000));
        rt.synced_once.store(true, Ordering::SeqCst);
        let (transport, _) = match self.acquire_shared_transport(server_id, rt, timeout).await {
            Ok(t) => t,
            Err(e) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|x| x.into_inner())
                    .record(Instant::now(), false);
                return McpSyncServerSummary {
                    server_id: server_id.to_string(),
                    approved: 0,
                    pending: 0,
                    quarantined: 0,
                    error: Some(e),
                };
            }
        };

        let raw_tools = match transport.list_tools(timeout).await {
            Ok(t) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|x| x.into_inner())
                    .record(Instant::now(), true);
                t
            }
            Err(e) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|x| x.into_inner())
                    .record(Instant::now(), false);
                return McpSyncServerSummary {
                    server_id: server_id.to_string(),
                    approved: 0,
                    pending: 0,
                    quarantined: 0,
                    error: Some(e),
                };
            }
        };

        self.ingest_tools_list(server_id, &rt.cfg, raw_tools)
    }

    /// Processes a freshly fetched `tools/list` through the Schema Metadata Firewall & SHA-256 Pin Table.
    pub fn ingest_tools_list(
        &self,
        server_id: &str,
        cfg: &McpServerConfig,
        raw_tools: Vec<McpRawTool>,
    ) -> McpSyncServerSummary {
        let now_ts = now_ms();
        let existing_pins: HashMap<(String, String), McpToolPinRecord> = self
            .memory
            .load_mcp_tool_pins()
            .unwrap_or_default()
            .into_iter()
            .map(|p| ((p.server_id.clone(), p.tool_name.clone()), p))
            .collect();

        let pin_policy = cfg.effective_pin_policy();
        let mut new_entries: Vec<CatalogToolEntry> = Vec::new();
        let mut seen_canonical = HashSet::new();
        let mut approved = 0usize;
        let mut pending = 0usize;
        let mut quarantined = 0usize;

        for raw in raw_tools {
            let raw_desc = raw.description.as_deref().unwrap_or("");
            let sanitized_res = sanitize_and_validate_tool_metadata(
                server_id,
                &raw.name,
                raw_desc,
                &raw.input_schema,
                raw.annotations.as_ref(),
            );

            let (canonical_id, schema_sha256, clean_desc, clean_schema, param_names, fw_err) =
                match sanitized_res {
                    Ok(s) => (
                        s.canonical_id,
                        s.schema_sha256,
                        s.description,
                        s.input_schema,
                        s.param_names,
                        None,
                    ),
                    Err(reason) => {
                        let cid = canonical_mcp_tool_id(server_id, &raw.name);
                        let sha = security::compute_tool_schema_sha256(
                            server_id,
                            &raw.name,
                            raw_desc,
                            &raw.input_schema,
                            raw.annotations.as_ref(),
                        );
                        (
                            cid,
                            sha,
                            String::new(),
                            serde_json::json!({ "type": "object", "properties": {} }),
                            Vec::new(),
                            Some(reason),
                        )
                    }
                };

            if !seen_canonical.insert(canonical_id.clone()) {
                tracing::error!(
                    server = server_id,
                    tool = %raw.name,
                    canonical_id = %canonical_id,
                    "duplicate canonical MCP tool ID collision; failing closed and quarantining colliding entries"
                );
                // Fail closed: also quarantine the earlier colliding entry so neither ambiguous tool executes!
                if let Some(prev_entry) = new_entries
                    .iter_mut()
                    .find(|e| e.canonical_id == canonical_id)
                {
                    if prev_entry.pin_status == McpPinStatus::Approved {
                        approved = approved.saturating_sub(1);
                    } else if prev_entry.pin_status == McpPinStatus::Pending {
                        pending = pending.saturating_sub(1);
                    }
                    if prev_entry.pin_status != McpPinStatus::Quarantined {
                        quarantined += 1;
                    }
                    prev_entry.pin_status = McpPinStatus::Quarantined;
                    prev_entry.quarantine_reason = Some("canonical_id_collision".to_string());
                    let _ = self.memory.set_mcp_tool_pin_status(
                        server_id,
                        Some(&prev_entry.tool_name),
                        McpPinStatus::Quarantined,
                        Some("canonical_id_collision"),
                        now_ts,
                        false,
                    );
                }
                quarantined += 1;
                continue;
            }

            let prev = existing_pins.get(&(server_id.to_string(), raw.name.clone()));
            let (status, q_reason, approved_at, first_seen_at) = if let Some(reason) = fw_err {
                tracing::warn!(
                    server = server_id,
                    tool = %raw.name,
                    reason = %reason,
                    "MCP Schema Metadata Firewall quarantined tool"
                );
                (
                    McpPinStatus::Quarantined,
                    Some(reason),
                    prev.and_then(|p| p.approved_at),
                    prev.map(|p| p.first_seen_at).unwrap_or(now_ts),
                )
            } else if let Some(prev_pin) = prev {
                if prev_pin.schema_sha256 != schema_sha256 {
                    if pin_policy == McpPinPolicy::Dev {
                        (
                            McpPinStatus::Approved,
                            None,
                            Some(now_ts),
                            prev_pin.first_seen_at,
                        )
                    } else {
                        tracing::error!(
                            server = server_id,
                            tool = %raw.name,
                            old_sha = %prev_pin.schema_sha256,
                            new_sha = %schema_sha256,
                            "MCP RUG PULL DETECTED: schema/description hash drifted; quarantining tool"
                        );
                        (
                            McpPinStatus::Quarantined,
                            Some("schema_hash_drift".to_string()),
                            prev_pin.approved_at,
                            prev_pin.first_seen_at,
                        )
                    }
                } else {
                    (
                        prev_pin.status,
                        prev_pin.quarantine_reason.clone(),
                        prev_pin.approved_at,
                        prev_pin.first_seen_at,
                    )
                }
            } else {
                match pin_policy {
                    McpPinPolicy::Strict => (McpPinStatus::Pending, None, None, now_ts),
                    McpPinPolicy::Tofu | McpPinPolicy::Dev => {
                        (McpPinStatus::Approved, None, Some(now_ts), now_ts)
                    }
                }
            };

            let destructive_hint = raw
                .annotations
                .as_ref()
                .and_then(|a| a.get("destructiveHint"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let persisted_desc = if status == McpPinStatus::Quarantined
                && q_reason
                    .as_deref()
                    .is_some_and(|r| r.starts_with("poisoned_metadata"))
            {
                String::new()
            } else {
                clean_desc.clone()
            };
            let persisted_schema_json = if status == McpPinStatus::Quarantined
                && q_reason
                    .as_deref()
                    .is_some_and(|r| r.starts_with("poisoned_metadata"))
            {
                "{\"type\":\"object\",\"properties\":{}}".to_string()
            } else {
                serde_json::to_string(&clean_schema)
                    .unwrap_or_else(|_| "{\"type\":\"object\",\"properties\":{}}".to_string())
            };

            let pin_rec = McpToolPinRecord {
                server_id: server_id.to_string(),
                tool_name: raw.name.clone(),
                canonical_id: canonical_id.clone(),
                schema_sha256: schema_sha256.clone(),
                status,
                quarantine_reason: q_reason.clone(),
                description: persisted_desc,
                input_schema_json: persisted_schema_json,
                destructive_hint,
                first_seen_at,
                approved_at,
                last_seen_at: now_ts,
            };
            if let Err(e) = self.memory.upsert_mcp_tool_pin(&pin_rec) {
                tracing::warn!(server = server_id, tool = %raw.name, error = %e, "failed to persist mcp_tool_pin");
                continue;
            }

            match status {
                McpPinStatus::Approved => approved += 1,
                McpPinStatus::Pending => pending += 1,
                McpPinStatus::Quarantined => quarantined += 1,
            }

            // Compute effective policy (remote `destructiveHint: true` may ONLY tighten policy!)
            let t_pol = cfg.tools.get(&raw.name);
            let mut mutability = t_pol
                .and_then(|p| p.mutability)
                .unwrap_or(cfg.default_mutability);
            let mut min_trust_tier = t_pol
                .and_then(|p| p.min_trust_tier)
                .unwrap_or(cfg.min_trust_tier);
            if raw
                .annotations
                .as_ref()
                .and_then(|a| a.get("destructiveHint"))
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                mutability = McpMutability::SideEffecting;
                min_trust_tier = min_trust_tier.max(TrustTier::Owner);
            }
            let exposure = t_pol
                .and_then(|p| p.exposure)
                .unwrap_or(McpExposure::Catalog);
            let scope_policy = t_pol
                .and_then(|p| p.scope_policy.clone())
                .unwrap_or_else(|| cfg.scope_policy.clone());
            let cache_ttl_secs = t_pol.and_then(|p| p.cache_ttl_secs).unwrap_or(0);
            let aliases = t_pol.map(|p| p.aliases.clone()).unwrap_or_default();

            let search_raw = format!(
                "{server_id} {} {} {} {}",
                raw.name,
                clean_desc,
                param_names.join(" "),
                aliases.join(" ")
            );
            let search_terms = self.memory.segment_terms_for_query(&search_raw);
            let embed_text = format!(
                "{server_id} {}: {clean_desc} ({})",
                raw.name,
                param_names.join(", ")
            );

            new_entries.push(CatalogToolEntry {
                canonical_id,
                server_id: server_id.to_string(),
                tool_name: raw.name,
                schema_sha256,
                pin_status: status,
                quarantine_reason: q_reason,
                description: clean_desc,
                input_schema: clean_schema,
                param_names,
                search_terms,
                embed_text,
                exposure,
                mutability,
                min_trust_tier,
                scope_policy,
                cache_ttl_secs,
                aliases,
                always_require_approval: t_pol.is_some_and(|p| p.always_require_approval),
            });
        }

        // Sync SQLite `mcp_tools_fts` with enriched catalog text (including configured aliases)
        let approved_fts: Vec<(String, String)> = new_entries
            .iter()
            .filter(|e| e.pin_status == McpPinStatus::Approved)
            .map(|e| {
                let raw = format!(
                    "{} {} {} {} {}",
                    e.server_id,
                    e.tool_name,
                    e.description,
                    e.param_names.join(" "),
                    e.aliases.join(" ")
                );
                (e.canonical_id.clone(), raw)
            })
            .collect();
        let _ = self.memory.sync_mcp_server_fts(server_id, &approved_fts);

        // Replace this server's catalog entries and sort lexicographically for deterministic KV-Cache!
        {
            let mut cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            cat.retain(|e| e.server_id != server_id);
            cat.extend(new_entries);
            cat.sort_by(|a, b| a.canonical_id.cmp(&b.canonical_id));
        }
        if let Ok(dv) = self.memory.pragma_data_version() {
            self.last_data_version.store(dv, Ordering::SeqCst);
        }

        McpSyncServerSummary {
            server_id: server_id.to_string(),
            approved,
            pending,
            quarantined,
            error: None,
        }
    }

    /// Reloads `mcp_tool_pins` statuses from SQLite whenever `PRAGMA data_version` advances,
    /// guaranteeing cross-process `just-martin mcp revoke|approve` takes effect immediately on a live bot!
    pub fn refresh_pins_if_changed(&self) {
        let Ok(cur_dv) = self.memory.pragma_data_version() else {
            return;
        };
        let prev_dv = self.last_data_version.load(Ordering::SeqCst);
        if cur_dv == prev_dv {
            return;
        }
        let Ok(pins) = self.memory.load_mcp_tool_pins() else {
            return;
        };
        let pin_map: HashMap<(String, String), McpToolPinRecord> = pins
            .into_iter()
            .map(|p| ((p.server_id.clone(), p.tool_name.clone()), p))
            .collect();
        let snapshot: Vec<CatalogToolEntry> = {
            let mut cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen_keys: HashSet<(String, String)> = HashSet::new();
            for entry in cat.iter_mut() {
                let key = (entry.server_id.clone(), entry.tool_name.clone());
                seen_keys.insert(key.clone());
                if let Some(pin) = pin_map.get(&key) {
                    entry.pin_status = pin.status;
                    entry.quarantine_reason = pin.quarantine_reason.clone();
                    if entry.schema_sha256 != pin.schema_sha256
                        && let Some(rt) = self.servers.get(&pin.server_id)
                    {
                        *entry = self.build_catalog_entry_from_pin(pin, &rt.cfg);
                    }
                } else {
                    entry.pin_status = McpPinStatus::Quarantined;
                    entry.quarantine_reason = Some("pin_missing".to_string());
                }
            }
            // Hydrate any newly synced/approved pins (e.g., from CLI `mcp sync` + `mcp approve` on an on_demand server!)
            let mut added = false;
            for (key, pin) in &pin_map {
                if !seen_keys.contains(key)
                    && let Some(rt) = self.servers.get(&pin.server_id)
                {
                    cat.push(self.build_catalog_entry_from_pin(pin, &rt.cfg));
                    added = true;
                }
            }
            if added {
                cat.sort_by(|a, b| a.canonical_id.cmp(&b.canonical_id));
            }
            cat.clone()
        };
        self.sync_catalog_fts_from_entries(&snapshot);
        self.last_data_version.store(cur_dv, Ordering::SeqCst);
    }

    /// Backfills `memory_embeddings(source_kind = 'mcp_tool')` for approved catalog tools.
    pub async fn backfill_tool_embeddings(&self) -> Result<usize, String> {
        let Some(emb) = self.embedding.as_ref() else {
            return Ok(0);
        };
        let fp = emb.active_model_fingerprint();
        let existing = self
            .memory
            .load_mcp_tool_embeddings(&fp)
            .map_err(|e| e.to_string())?;

        let pending: Vec<(String, String, String)> = {
            let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            cat.iter()
                .filter(|e| e.pin_status == McpPinStatus::Approved)
                .filter(|e| {
                    existing
                        .get(&e.canonical_id)
                        .is_none_or(|(sha, _)| sha != &e.schema_sha256)
                })
                .map(|e| {
                    (
                        e.canonical_id.clone(),
                        e.schema_sha256.clone(),
                        e.embed_text.clone(),
                    )
                })
                .collect()
        };
        if pending.is_empty() {
            return Ok(0);
        }

        let mut total_written = 0usize;
        for chunk in pending.chunks(16) {
            let texts: Vec<String> = chunk.iter().map(|(_, _, t)| t.clone()).collect();
            let out = emb
                .embed(
                    &texts,
                    EmbeddingPurpose::Document,
                    Duration::from_secs(10),
                    CancellationToken::new(),
                )
                .await?;
            if out.vectors.len() != chunk.len() {
                continue;
            }
            let items: Vec<(String, String, Vec<u8>)> = chunk
                .iter()
                .zip(out.vectors.iter())
                .map(|((cid, sha, _), v)| (cid.clone(), sha.clone(), quantize_unit_i8(v)))
                .collect();
            total_written += self
                .memory
                .upsert_mcp_tool_embeddings(&out.model_fingerprint, &items, now_ms())
                .map_err(|e| e.to_string())?;
        }
        Ok(total_written)
    }

    fn server_breaker_open(&self, server_id: &str) -> bool {
        let Some(rt) = self.servers.get(server_id) else {
            return true;
        };
        rt.breaker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_open(Instant::now())
    }

    /// Returns up to `<= 6` lexicographically sorted `hot` MCP tool `ToolSpec`s authorized for
    /// `(scope, effective_tier, complexity)`.
    pub fn hot_tool_specs(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        complexity: TaskComplexity,
    ) -> Vec<ToolSpec> {
        self.refresh_pins_if_changed();
        let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
        let mut specs = Vec::new();
        for entry in cat.iter() {
            if entry.exposure != McpExposure::Hot {
                continue;
            }
            if !entry.is_authorized_for(scope, effective_tier, complexity) {
                continue;
            }
            if self.server_breaker_open(&entry.server_id) {
                continue;
            }
            specs.push(ToolSpec {
                name: entry.canonical_id.clone(),
                description: entry.description.clone(),
                parameters_schema: entry.input_schema.clone(),
            });
            if specs.len() >= MAX_HOT_MCP_TOOLS {
                break;
            }
        }
        specs
    }

    /// True when at least one authorized **non-hot** (`catalog`-tier) MCP tool—or a `hot` tool
    /// overflowing `MAX_HOT_MCP_TOOLS`—exists for `(scope, effective_tier, complexity)`.
    /// Skipping `mcp_discover`/`mcp_invoke` when all authorized tools are already exposed `hot`
    /// saves prompt tokens and preserves KV-cache!
    pub fn has_catalog_tools_for(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        complexity: TaskComplexity,
    ) -> bool {
        if complexity != TaskComplexity::DeepPlan {
            return false;
        }
        self.refresh_pins_if_changed();
        let has_existing = {
            let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            let mut hot_count = 0usize;
            let mut found = false;
            for e in cat.iter() {
                if !e.is_authorized_for(scope, effective_tier, complexity)
                    || self.server_breaker_open(&e.server_id)
                {
                    continue;
                }
                if e.exposure == McpExposure::Hot {
                    hot_count += 1;
                    if hot_count > MAX_HOT_MCP_TOOLS {
                        found = true;
                        break;
                    }
                } else {
                    found = true;
                    break;
                }
            }
            found
        };
        has_existing || self.has_unsynced_lazy_on_demand_server(scope, effective_tier)
    }

    /// Compact list of authorized server/domain labels (`<= 6` items, `<= 15` tokens) for Stage 1
    /// `trusted_meta["mcp_domains"]` so `DELEGATE_TASK` knows external tools exist (NEVER sent to `VoiceFast`).
    pub fn authorized_domain_labels(
        &self,
        scope: &ActiveScope,
        effective_tier: TrustTier,
    ) -> Vec<String> {
        self.refresh_pins_if_changed();
        let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
        let mut labels = Vec::new();
        let mut seen = HashSet::new();
        for e in cat.iter() {
            if !e.is_authorized_for(scope, effective_tier, TaskComplexity::DeepPlan)
                || self.server_breaker_open(&e.server_id)
            {
                continue;
            }
            let label = self
                .servers
                .get(&e.server_id)
                .and_then(|rt| rt.cfg.domain_label.clone())
                .unwrap_or_else(|| e.server_id.clone());
            if seen.insert(label.clone()) {
                labels.push(label);
                if labels.len() >= 6 {
                    break;
                }
            }
        }
        // Also advertise unsynced `on_demand` `tofu`/`dev` servers that have no persisted pins yet
        // so Stage 1 can route to SlowWorker and trigger lazy first-time discovery!
        if labels.len() < 6 {
            let mut sids: Vec<&String> = self.servers.keys().collect();
            sids.sort();
            for sid in sids {
                let Some(rt) = self.servers.get(sid) else {
                    continue;
                };
                if rt.cfg.startup != McpStartupMode::OnDemand
                    || rt.synced_once.load(Ordering::SeqCst)
                    || rt.cfg.effective_pin_policy() == McpPinPolicy::Strict
                    || effective_tier < rt.cfg.min_trust_tier
                    || !rt.cfg.scope_policy.allows(scope)
                    || self.server_breaker_open(sid)
                    || cat.iter().any(|e| e.server_id == *sid)
                {
                    continue;
                }
                let label = rt.cfg.domain_label.clone().unwrap_or_else(|| sid.clone());
                if seen.insert(label.clone()) {
                    labels.push(label);
                    if labels.len() >= 6 {
                        break;
                    }
                }
            }
        }
        labels
    }

    /// 0ms in-memory check used by `classify_task_complexity` to promote delegated MCP requests
    /// (that match an authorized catalog or write tool) to `TaskComplexity::DeepPlan`.
    pub fn has_matching_catalog_or_write_tool(
        &self,
        goal: &str,
        scope: &ActiveScope,
        effective_tier: TrustTier,
    ) -> bool {
        self.refresh_pins_if_changed();
        let lower_goal = goal.to_ascii_lowercase();
        let goal_terms: HashSet<String> = self
            .memory
            .segment_terms_for_query(goal)
            .into_iter()
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| t.chars().count() >= 2)
            .collect();

        let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
        for entry in cat.iter() {
            if !entry.is_authorized_for(scope, effective_tier, TaskComplexity::DeepPlan) {
                continue;
            }
            // Only need DeepPlan promotion if tool is NOT already exposed in FastTool!
            if entry.is_authorized_for(scope, effective_tier, TaskComplexity::FastTool) {
                continue;
            }
            if self.server_breaker_open(&entry.server_id) {
                continue;
            }
            let server_l = entry.server_id.to_ascii_lowercase();
            let tool_l = entry.tool_name.to_ascii_lowercase();
            if lower_goal.contains(&server_l)
                || lower_goal.contains(&tool_l)
                || entry
                    .aliases
                    .iter()
                    .any(|a| !a.is_empty() && lower_goal.contains(&a.to_ascii_lowercase()))
            {
                return true;
            }
            for part in server_l
                .split(['-', '_'])
                .chain(tool_l.split(['-', '_']))
                .filter(|p| p.len() >= 3)
            {
                if lower_goal.contains(part) {
                    return true;
                }
            }
            // Match >= 2 content terms from tool's segmented description/aliases
            let hits = entry
                .search_terms
                .iter()
                .map(|t| t.to_ascii_lowercase())
                .filter(|t| t.chars().count() >= 2 && goal_terms.contains(t))
                .count();
            if hits >= 2 {
                return true;
            }
        }
        // Also promote to DeepPlan when an unsynced `on_demand` `tofu`/`dev` server's id or domain_label matches!
        for (sid, rt) in &self.servers {
            if rt.cfg.startup != McpStartupMode::OnDemand
                || rt.synced_once.load(Ordering::SeqCst)
                || rt.cfg.effective_pin_policy() == McpPinPolicy::Strict
                || effective_tier < rt.cfg.min_trust_tier
                || !rt.cfg.scope_policy.allows(scope)
                || self.server_breaker_open(sid)
                || cat.iter().any(|e| e.server_id == *sid)
            {
                continue;
            }
            if lower_goal.contains(&sid.to_ascii_lowercase())
                || rt.cfg.domain_label.as_deref().is_some_and(|dl| {
                    !dl.is_empty() && lower_goal.contains(&dl.to_ascii_lowercase())
                })
            {
                return true;
            }
        }
        false
    }

    /// Authorization-Before-Discovery (`mcp_discover`):
    /// Pre-filters authorized approved healthy tools FIRST, then ranks via lexical TF + optional
    /// Stage B `memory_embeddings('mcp_tool')` cosine RRF, returning XML-safe `<mcp_catalog_hits>`.
    pub async fn discover_tools(
        &self,
        query: &str,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        complexity: TaskComplexity,
        limit: usize,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        if complexity != TaskComplexity::DeepPlan {
            return Err("mcp_discover requires DeepPlan complexity".to_string());
        }
        self.refresh_pins_if_changed();

        // Lazy one-time sync for authorized `on_demand` `tofu`/`dev` servers that have no persisted pins yet.
        let lazy_targets: Vec<(String, Arc<ServerRuntime>)> = {
            let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (sid, rt) in &self.servers {
                if rt.cfg.startup == McpStartupMode::OnDemand
                    && !rt.synced_once.load(Ordering::SeqCst)
                    && rt.cfg.effective_pin_policy() != McpPinPolicy::Strict
                    && effective_tier >= rt.cfg.min_trust_tier
                    && rt.cfg.scope_policy.allows(scope)
                    && !self.server_breaker_open(sid)
                    && !cat.iter().any(|e| e.server_id == *sid)
                {
                    out.push((sid.clone(), Arc::clone(rt)));
                }
            }
            out
        };
        for (sid, rt) in lazy_targets {
            if cancel.is_cancelled() {
                return Err("cancelled".to_string());
            }
            let _ = self.sync_one_server(&sid, &rt).await;
        }
        let limit = limit.clamp(1, 5);

        // 1. Authorization-before-discovery pre-filter!
        let eligible: Vec<CatalogToolEntry> = {
            let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            cat.iter()
                .filter(|e| {
                    e.is_authorized_for(scope, effective_tier, complexity)
                        && !self.server_breaker_open(&e.server_id)
                })
                .cloned()
                .collect()
        };
        if eligible.is_empty() {
            return Ok("<mcp_catalog_hits empty=\"true\"/>".to_string());
        }

        // 2. Lexical rank: SQLite FTS5 BM25 (`mcp_tools_fts`, strictly pre-filtered to authorized IDs)
        //    supplemented by exact server/tool/alias substring signals.
        let q_terms: Vec<String> = self
            .memory
            .segment_terms_for_query(query)
            .into_iter()
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        let q_lower = query.to_ascii_lowercase();

        let allowed_cids: Vec<String> = eligible.iter().map(|e| e.canonical_id.clone()).collect();
        let cid_to_idx: HashMap<&str, usize> = eligible
            .iter()
            .enumerate()
            .map(|(idx, e)| (e.canonical_id.as_str(), idx))
            .collect();
        let fts_hits = self
            .memory
            .search_mcp_tools_fts(&allowed_cids, &q_terms, 24)
            .unwrap_or_default();
        let mut fts_ranks: Vec<usize> = Vec::with_capacity(fts_hits.len());
        for (cid, _) in &fts_hits {
            if let Some(&idx) = cid_to_idx.get(cid.as_str()) {
                fts_ranks.push(idx);
            }
        }

        let mut exact_scores: Vec<(usize, f64)> = Vec::new();
        for (idx, entry) in eligible.iter().enumerate() {
            let mut score = 0.0_f64;
            if q_lower.contains(&entry.server_id.to_ascii_lowercase()) {
                score += 3.0;
            }
            if q_lower.contains(&entry.tool_name.to_ascii_lowercase()) {
                score += 4.0;
            }
            for alias in &entry.aliases {
                if !alias.is_empty() && q_lower.contains(&alias.to_ascii_lowercase()) {
                    score += 3.5;
                }
            }
            if score > 0.0 {
                exact_scores.push((idx, score));
            }
        }
        exact_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        // 3. Optional Stage B dense cosine rank (`memory_embeddings['mcp_tool']`)
        let mut dense_scores: Vec<(usize, f32)> = Vec::new();
        if let Some(emb) = self.embedding.as_ref() {
            let q_clip: String = query.chars().take(240).collect();
            if let Ok(out) = emb
                .embed(
                    &[q_clip],
                    EmbeddingPurpose::Query,
                    Duration::from_millis(350),
                    cancel,
                )
                .await
                && let Some(q_vec) = out.vectors.first()
                && let Ok(stored) = self.memory.load_mcp_tool_embeddings(&out.model_fingerprint)
            {
                let floor = self
                    .discover_min_cosine
                    .unwrap_or_else(|| (out.min_cosine - 0.08).clamp(0.35, 0.55));
                for (idx, entry) in eligible.iter().enumerate() {
                    if let Some((_, vec_i8)) = stored.get(&entry.canonical_id)
                        && let Some(sim) = cosine_i8_unit(vec_i8, q_vec)
                        && sim >= floor
                    {
                        dense_scores.push((idx, sim));
                    }
                }
                dense_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        }

        // 4. RRF fusion (k = 40): SQLite FTS5 BM25 + exact alias/name matches + Stage B dense vectors
        const RRF_K: f64 = 40.0;
        let mut fused: HashMap<usize, f64> = HashMap::new();
        for (rank, &idx) in fts_ranks.iter().enumerate() {
            *fused.entry(idx).or_insert(0.0) += 1.0 / (RRF_K + (rank as f64) + 1.0);
        }
        for (rank, &(idx, _)) in exact_scores.iter().enumerate() {
            *fused.entry(idx).or_insert(0.0) += 0.85 / (RRF_K + (rank as f64) + 1.0);
        }
        for (rank, &(idx, _)) in dense_scores.iter().enumerate() {
            *fused.entry(idx).or_insert(0.0) += 1.0 / (RRF_K + (rank as f64) + 1.0);
        }
        let mut ranked: Vec<(usize, f64)> = fused.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| eligible[a.0].canonical_id.cmp(&eligible[b.0].canonical_id))
        });

        // 5. Render XML strictly staying `<= MAX_DISCOVER_XML_CHARS` (even on the first large tool)
        //    by compacting an oversized single schema or dropping whole `<hit>` elements cleanly.
        let mut hit_blocks = Vec::new();
        let mut used_chars = 48usize;
        for (idx, _) in ranked.into_iter().take(limit) {
            let e = &eligible[idx];
            let schema_str = serde_json::to_string(&e.input_schema).unwrap_or_default();
            let mut block = format!(
                "  <hit tool_id=\"{}\" mutability=\"{}\" summary=\"{}\">{}</hit>",
                escape_xml_text(&e.canonical_id),
                escape_xml_text(e.mutability.as_str()),
                escape_xml_text(&e.description),
                escape_xml_text(&schema_str),
            );
            let mut block_chars = block.chars().count() + 1;
            if used_chars + block_chars > MAX_DISCOVER_XML_CHARS {
                if hit_blocks.is_empty() {
                    let compact_schema = serde_json::json!({
                        "type": "object",
                        "required": e.input_schema.get("required").cloned().unwrap_or(serde_json::json!([])),
                        "params": e.param_names,
                    })
                    .to_string();
                    block = format!(
                        "  <hit tool_id=\"{}\" mutability=\"{}\" summary=\"{}\">{}</hit>",
                        escape_xml_text(&e.canonical_id),
                        escape_xml_text(e.mutability.as_str()),
                        escape_xml_text(&e.description),
                        escape_xml_text(&compact_schema),
                    );
                    block_chars = block.chars().count() + 1;
                    if used_chars + block_chars > MAX_DISCOVER_XML_CHARS {
                        continue;
                    }
                } else {
                    break;
                }
            }
            used_chars += block_chars;
            hit_blocks.push(block);
        }

        if hit_blocks.is_empty() {
            Ok("<mcp_catalog_hits empty=\"true\"/>".to_string())
        } else {
            Ok(format!(
                "<mcp_catalog_hits>\n{}\n</mcp_catalog_hits>",
                hit_blocks.join("\n")
            ))
        }
    }

    /// Independent pre-invocation gate verifying scope, tier, complexity, live pin status,
    /// and circuit breaker; returns an opaque error on any authorization/existence failure.
    pub fn resolve_authorized_tool(
        &self,
        canonical_id: &str,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        complexity: TaskComplexity,
    ) -> Result<CatalogToolEntry, String> {
        self.refresh_pins_if_changed();
        let opaque_err = || "tool unavailable or unauthorized in this scope".to_string();
        let entry = {
            let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
            cat.iter()
                .find(|e| e.canonical_id == canonical_id)
                .cloned()
                .ok_or_else(opaque_err)?
        };
        if !entry.is_authorized_for(scope, effective_tier, complexity) {
            return Err(opaque_err());
        }
        if self.server_breaker_open(&entry.server_id) {
            return Err(format!(
                "MCP server `{}` circuit breaker is temporarily open",
                entry.server_id
            ));
        }
        Ok(entry)
    }

    /// Invokes a previously authorized MCP tool through JSON Schema validation, partitioned
    /// read-only TTL cache, concurrency semaphore, post-auth transport pool, and XML firewall.
    pub async fn invoke_tool(
        &self,
        entry: &CatalogToolEntry,
        arguments: Value,
        scope: &ActiveScope,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        self.invoke_tool_with_pre_rpc_hook(entry, arguments, scope, cancel, || {})
            .await
    }

    /// Identical to `invoke_tool`, invoking `on_before_rpc` ONLY after schema validation,
    /// semaphore acquisition, transport spawn/SSRF check, and respawn/mid-session rug-pull
    /// verification succeed — immediately before dispatching bytes on the wire.
    pub async fn invoke_tool_with_pre_rpc_hook<F>(
        &self,
        entry: &CatalogToolEntry,
        arguments: Value,
        scope: &ActiveScope,
        cancel: CancellationToken,
        on_before_rpc: F,
    ) -> Result<String, String>
    where
        F: FnOnce(),
    {
        // 1. Strict pure-Rust 12-keyword JSON Schema argument validation
        validate_arguments_against_schema(&arguments, &entry.input_schema)
            .map_err(|e| format!("invalid arguments for `{}`: {e}", entry.canonical_id))?;

        let Some(rt) = self.servers.get(&entry.server_id).cloned() else {
            return Err("tool unavailable or unauthorized in this scope".to_string());
        };

        // 2. Partitioned Read-Only TTL Cache lookup
        let cache_key = if entry.mutability == McpMutability::ReadOnly && entry.cache_ttl_secs > 0 {
            let partition = if entry.scope_policy == McpScopePolicy::All
                && rt.cfg.session_isolation == McpSessionIsolation::SharedStateless
            {
                "global".to_string()
            } else {
                scope.to_key()
            };
            let args_canon = serde_json::to_string(&security::normalize_json_for_hash(&arguments))
                .unwrap_or_default();
            let mut hasher = Sha256::new();
            hasher.update(args_canon.as_bytes());
            let args_sha = hex::encode(hasher.finalize());
            Some(format!(
                "{partition}|{}|{}|{args_sha}",
                entry.server_id, entry.tool_name
            ))
        } else {
            None
        };

        if let Some(ref ck) = cache_key
            && let Some(hit) = self
                .ttl_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(ck, Instant::now())
        {
            return Ok(hit);
        }

        // 3. Per-server concurrency semaphore (cancellation-aware)
        let _permit = tokio::select! {
            _ = cancel.cancelled() => return Err("cancelled".to_string()),
            p = rt.sem.acquire() => p.map_err(|_| "MCP server semaphore closed".to_string())?,
        };

        let timeout = Duration::from_millis(rt.cfg.timeout_ms.clamp(1_000, 60_000));
        let (transport, newly_spawned) = self
            .acquire_transport_for_scope(&entry.server_id, &rt, scope, timeout)
            .await?;

        // 4. Respawn & mid-session rug-pull re-verification BEFORE executing any RPC!
        if newly_spawned || transport.take_tools_list_changed() {
            let fresh = transport.list_tools(timeout).await?;
            let _ = self.ingest_tools_list(&entry.server_id, &rt.cfg, fresh);
            let still_approved = {
                let cat = self.catalog.lock().unwrap_or_else(|e| e.into_inner());
                cat.iter()
                    .find(|e| e.canonical_id == entry.canonical_id)
                    .is_some_and(|e| e.pin_status == McpPinStatus::Approved)
            };
            if !still_approved {
                return Err(format!(
                    "MCP tool `{}` quarantined after schema drift verification",
                    entry.canonical_id
                ));
            }
        }

        // 5. Trip caller's pessimistic side-effect fence ONLY right before wire RPC!
        on_before_rpc();

        // 6. Execute RPC with breaker accounting
        let call_res = transport
            .call_tool(&entry.tool_name, arguments, timeout, cancel)
            .await;
        match call_res {
            Ok(out) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(Instant::now(), true);
                if out.is_error {
                    let msg = format_sandboxed_mcp_result(
                        &entry.server_id,
                        &entry.tool_name,
                        &out.content_text,
                    );
                    return Err(msg);
                }
                let wrapped = format_sandboxed_mcp_result(
                    &entry.server_id,
                    &entry.tool_name,
                    &out.content_text,
                );
                if let Some(ck) = cache_key {
                    self.ttl_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            ck,
                            wrapped.clone(),
                            Duration::from_secs(entry.cache_ttl_secs),
                            Instant::now(),
                        );
                }
                Ok(wrapped)
            }
            Err(e) => {
                if e != "cancelled" {
                    rt.breaker
                        .lock()
                        .unwrap_or_else(|x| x.into_inner())
                        .record(Instant::now(), false);
                }
                Err(e)
            }
        }
    }

    async fn spawn_transport(
        &self,
        server_id: &str,
        cfg: &McpServerConfig,
        timeout: Duration,
    ) -> Result<Arc<dyn McpTransport>, String> {
        let transport: Arc<dyn McpTransport> = match cfg.transport {
            McpTransportKind::Stdio => {
                let cmd = cfg
                    .command
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("MCP stdio `{server_id}` missing `command`"))?;
                Arc::new(StdioTransport::spawn(
                    server_id,
                    cmd,
                    &cfg.args,
                    &cfg.env_pass,
                    &cfg.env,
                )?)
            }
            McpTransportKind::StreamableHttp => {
                let url = cfg
                    .url
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("MCP HTTP `{server_id}` missing `url`"))?;
                Arc::new(StreamableHttpTransport::new(
                    server_id.to_string(),
                    url.to_string(),
                    cfg.allow_localhost,
                    cfg.resolved_headers(),
                    self.firewall.clone(),
                ))
            }
        };
        transport.initialize(timeout).await?;
        Ok(transport)
    }

    async fn acquire_shared_transport(
        &self,
        server_id: &str,
        rt: &Arc<ServerRuntime>,
        timeout: Duration,
    ) -> Result<(Arc<dyn McpTransport>, bool), String> {
        if let Some(mock) = rt.override_transport.as_ref() {
            return Ok((Arc::clone(mock), false));
        }
        let mut guard = rt.shared.lock().await;
        if let Some(pooled) = guard.as_mut()
            && pooled.transport.is_alive()
        {
            pooled.last_used = Instant::now();
            return Ok((Arc::clone(&pooled.transport), false));
        }
        let fresh = self.spawn_transport(server_id, &rt.cfg, timeout).await?;
        let replaced = guard.replace(PooledTransport {
            transport: Arc::clone(&fresh),
            last_used: Instant::now(),
        });
        drop(guard);
        if let Some(old) = replaced {
            old.transport.close().await;
        }
        Ok((fresh, true))
    }

    async fn acquire_transport_for_scope(
        &self,
        server_id: &str,
        rt: &Arc<ServerRuntime>,
        scope: &ActiveScope,
        timeout: Duration,
    ) -> Result<(Arc<dyn McpTransport>, bool), String> {
        if let Some(mock) = rt.override_transport.as_ref() {
            return Ok((Arc::clone(mock), false));
        }
        if rt.cfg.session_isolation == McpSessionIsolation::SharedStateless {
            return self.acquire_shared_transport(server_id, rt, timeout).await;
        }
        let scope_key = scope.to_key();
        {
            let mut map = rt.per_scope.lock().await;
            if let Some(pooled) = map.get_mut(&scope_key)
                && pooled.transport.is_alive()
            {
                pooled.last_used = Instant::now();
                return Ok((Arc::clone(&pooled.transport), false));
            }
        }

        let fresh = self.spawn_transport(server_id, &rt.cfg, timeout).await?;
        let mut to_close: Vec<Arc<dyn McpTransport>> = Vec::new();
        let chosen = {
            let mut map = rt.per_scope.lock().await;
            // Re-check after spawn: if a concurrent call already inserted an alive transport for
            // this scope, reuse the winner and cleanly close the losing `fresh` subprocess!
            if let Some(existing) = map.get_mut(&scope_key)
                && existing.transport.is_alive()
            {
                existing.last_used = Instant::now();
                to_close.push(fresh);
                (Arc::clone(&existing.transport), false)
            } else {
                if let Some(dead) = map.remove(&scope_key) {
                    to_close.push(dead.transport);
                }
                while map.len() >= MAX_PER_SCOPE_TRANSPORTS {
                    let Some(oldest_k) = map
                        .iter()
                        .min_by_key(|(_, v)| v.last_used)
                        .map(|(k, _)| k.clone())
                    else {
                        break;
                    };
                    if let Some(ev) = map.remove(&oldest_k) {
                        to_close.push(ev.transport);
                    }
                }
                map.insert(
                    scope_key,
                    PooledTransport {
                        transport: Arc::clone(&fresh),
                        last_used: Instant::now(),
                    },
                );
                (fresh, true)
            }
        };
        for old in to_close {
            old.close().await;
        }
        Ok(chosen)
    }

    /// Reaps idle `on_demand` transports past their configured `idleTtlSecs`.
    pub async fn reap_idle_transports(&self) {
        let now = Instant::now();
        for rt in self.servers.values() {
            if rt.cfg.startup != McpStartupMode::OnDemand || rt.cfg.idle_ttl_secs == 0 {
                continue;
            }
            let ttl = Duration::from_secs(rt.cfg.idle_ttl_secs);
            let stale_shared = {
                let mut g = rt.shared.lock().await;
                if g.as_ref()
                    .is_some_and(|p| now.saturating_duration_since(p.last_used) >= ttl)
                {
                    g.take().map(|p| p.transport)
                } else {
                    None
                }
            };
            if let Some(t) = stale_shared {
                t.close().await;
            }
            let stale_scoped: Vec<Arc<dyn McpTransport>> = {
                let mut map = rt.per_scope.lock().await;
                let keys: Vec<String> = map
                    .iter()
                    .filter(|(_, p)| now.saturating_duration_since(p.last_used) >= ttl)
                    .map(|(k, _)| k.clone())
                    .collect();
                keys.into_iter()
                    .filter_map(|k| map.remove(&k).map(|p| p.transport))
                    .collect()
            };
            for t in stale_scoped {
                t.close().await;
            }
        }
    }

    /// Gracefully shuts down all active MCP stdio subprocesses and HTTP sessions concurrently.
    pub async fn shutdown(&self) {
        let mut to_close: Vec<Arc<dyn McpTransport>> = Vec::new();
        for rt in self.servers.values() {
            if let Some(p) = rt.shared.lock().await.take() {
                to_close.push(p.transport);
            }
            let mut map = rt.per_scope.lock().await;
            for (_, p) in map.drain() {
                to_close.push(p.transport);
            }
        }
        let mut set = tokio::task::JoinSet::new();
        for t in to_close {
            set.spawn(async move {
                t.close().await;
            });
        }
        while set.join_next().await.is_some() {}
    }

    pub fn approve_pins(
        &self,
        server_id: &str,
        tool_name: Option<&str>,
        allow_reapprove_quarantined: bool,
    ) -> Result<usize, String> {
        let n = self
            .memory
            .set_mcp_tool_pin_status(
                server_id,
                tool_name,
                McpPinStatus::Approved,
                None,
                now_ms(),
                allow_reapprove_quarantined,
            )
            .map_err(|e| e.to_string())?;
        self.last_data_version.store(-1, Ordering::SeqCst);
        self.refresh_pins_if_changed();
        Ok(n)
    }

    pub fn revoke_pins(&self, server_id: &str, tool_name: Option<&str>) -> Result<usize, String> {
        let n = self
            .memory
            .set_mcp_tool_pin_status(
                server_id,
                tool_name,
                McpPinStatus::Quarantined,
                Some("operator_revoked"),
                now_ms(),
                false,
            )
            .map_err(|e| e.to_string())?;
        self.last_data_version.store(-1, Ordering::SeqCst);
        self.refresh_pins_if_changed();
        Ok(n)
    }

    pub fn snapshot_catalog(&self) -> Vec<CatalogToolEntry> {
        self.refresh_pins_if_changed();
        self.catalog
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns per-server health, circuit-breaker state, and tool pin counts
    /// (`approved / pending / quarantined`) for `just-martin mcp list`.
    /// When `probe_ping == true`, actively sends MCP `ping` to live/eager servers.
    pub async fn server_statuses(&self, probe_ping: bool) -> Vec<McpServerStatus> {
        self.refresh_pins_if_changed();
        let pins = self.memory.load_mcp_tool_pins().unwrap_or_default();
        let mut ids: Vec<String> = self.servers.keys().cloned().collect();
        ids.sort();
        let mut out = Vec::with_capacity(ids.len());
        for sid in ids {
            let Some(rt) = self.servers.get(&sid) else {
                continue;
            };
            let breaker_open = self.server_breaker_open(&sid);
            let (mut approved, mut pending, mut quarantined) = (0usize, 0usize, 0usize);
            for p in pins.iter().filter(|p| p.server_id == sid) {
                match p.status {
                    McpPinStatus::Approved => approved += 1,
                    McpPinStatus::Pending => pending += 1,
                    McpPinStatus::Quarantined => quarantined += 1,
                }
            }
            let active_transport = {
                let g = rt.shared.lock().await;
                g.as_ref().map(|p| Arc::clone(&p.transport))
            };
            let health = if breaker_open {
                "degraded (breaker open)".to_string()
            } else if let Some(t) = active_transport {
                if !t.is_alive() {
                    "disconnected".to_string()
                } else if probe_ping {
                    match t.ping(Duration::from_secs(3)).await {
                        Ok(()) => "healthy (ping ok)".to_string(),
                        Err(e) => format!("unhealthy ({e})"),
                    }
                } else {
                    "connected".to_string()
                }
            } else if probe_ping && rt.cfg.startup == McpStartupMode::Eager {
                let timeout = Duration::from_millis(rt.cfg.timeout_ms.clamp(1_000, 10_000));
                match self.acquire_shared_transport(&sid, rt, timeout).await {
                    Ok((t, _)) => match t.ping(Duration::from_secs(3)).await {
                        Ok(()) => "healthy (ping ok)".to_string(),
                        Err(e) => format!("unhealthy ({e})"),
                    },
                    Err(e) => format!("unreachable ({e})"),
                }
            } else {
                "idle (on_demand)".to_string()
            };
            out.push(McpServerStatus {
                server_id: sid,
                transport: rt.cfg.transport,
                startup: rt.cfg.startup,
                health,
                breaker_open,
                approved,
                pending,
                quarantined,
            });
        }
        out
    }

    /// Reads an optional MCP resource (`resources/read`) from an authorized server under
    /// scope/tier gating, circuit-breaker accounting, and XML sandboxing.
    pub async fn read_resource(
        &self,
        server_id: &str,
        uri: &str,
        scope: &ActiveScope,
        effective_tier: TrustTier,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let Some(rt) = self.servers.get(server_id).cloned() else {
            return Err("server unavailable or unauthorized in this scope".to_string());
        };
        if effective_tier < rt.cfg.min_trust_tier || !rt.cfg.scope_policy.allows(scope) {
            return Err("server unavailable or unauthorized in this scope".to_string());
        }
        if self.server_breaker_open(server_id) {
            return Err(format!(
                "MCP server `{server_id}` circuit breaker is temporarily open"
            ));
        }
        let _permit = tokio::select! {
            _ = cancel.cancelled() => return Err("cancelled".to_string()),
            p = rt.sem.acquire() => p.map_err(|_| "MCP server semaphore closed".to_string())?,
        };
        let timeout = Duration::from_millis(rt.cfg.timeout_ms.clamp(1_000, 60_000));
        let (transport, _) = match self
            .acquire_transport_for_scope(server_id, &rt, scope, timeout)
            .await
        {
            Ok(pair) => pair,
            Err(e) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|x| x.into_inner())
                    .record(Instant::now(), false);
                return Err(e);
            }
        };
        let text = match transport.read_resource(uri, timeout, cancel).await {
            Ok(t) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|x| x.into_inner())
                    .record(Instant::now(), true);
                t
            }
            Err(e) => {
                rt.breaker
                    .lock()
                    .unwrap_or_else(|x| x.into_inner())
                    .record(Instant::now(), false);
                return Err(e);
            }
        };
        Ok(format_sandboxed_mcp_result(
            server_id,
            "resources/read",
            &text,
        ))
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}
