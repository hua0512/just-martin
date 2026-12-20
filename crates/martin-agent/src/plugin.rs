//! Typed, reversible plugin host (`Plugin`, `PluginContext`, `PluginHost`), inspired by
//! DeepSeek DSH / Cordis and idiomatic Rust (`axum` / `bevy_app`).
//!
//! Each plugin declares explicit dependencies, injects or consumes typed services, registers
//! modular [`SqlMigration`]s and [`OutboundAuditor`]s, and spawns background daemons onto its
//! own isolated [`EffectScope`] that unwinds cleanly in reverse dependency order on shutdown.

use crate::event::{AgentEvent, AuditOutcome, EventBus};
use async_trait::async_trait;
use martin_kernel::{EffectScope, MigrationError, MigrationRegistry, ScopeCap, SqlMigration};
use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;

/// Error raised during plugin dependency resolution, installation, or migration.
#[derive(Debug, Error)]
pub enum PluginError {
    #[error("duplicate plugin registration `{0}`")]
    DuplicatePlugin(&'static str),
    #[error("plugin `{plugin}` depends on missing plugin `{missing}`")]
    MissingDependency {
        plugin: &'static str,
        missing: &'static str,
    },
    #[error("cyclic plugin dependency detected involving `{0}`")]
    DependencyCycle(&'static str),
    #[error("plugin `{plugin}` failed during install: {message}")]
    InstallFailed {
        plugin: &'static str,
        message: String,
    },
    #[error(transparent)]
    Migration(#[from] MigrationError),
}

/// Decision returned by an [`OutboundAuditor`] inspecting a candidate outbound text draft.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditDecision {
    Pass,
    Rewrite(String),
    Drop { reason: String },
}

/// Composable outbound draft auditor registered by plugins (for example, canary/taboo defense,
/// somber sticker stripping, or style drift monitoring).
#[async_trait]
pub trait OutboundAuditor: Send + Sync {
    fn id(&self) -> &'static str;

    async fn audit(&self, scope_cap: &ScopeCap, draft: &str) -> AuditDecision;
}

/// Typed service container supporting Cordis's three-role seam pattern
/// (*Service Definition* via Rust types/traits, *Provider* via `provide`, *Consumer* via `get`).
#[derive(Default)]
pub struct ServiceContainer {
    services: HashMap<TypeId, Arc<dyn Any + Send + Sync>>,
}

impl ServiceContainer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a typed singleton service (for example, `Provide<Arc<dyn SearchService>>` or a concrete store).
    pub fn provide<T: Send + Sync + 'static>(&mut self, service: T) {
        self.services.insert(TypeId::of::<T>(), Arc::new(service));
    }

    /// Retrieves a clone of a previously provided `Arc<T>` service.
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.services
            .get(&TypeId::of::<T>())
            .and_then(|any| Arc::clone(any).downcast::<T>().ok())
    }

    pub fn contains<T: Send + Sync + 'static>(&self) -> bool {
        self.services.contains_key(&TypeId::of::<T>())
    }
}

/// Installation context passed to [`Plugin::install`].
pub struct PluginContext<'a> {
    plugin_id: &'static str,
    services: &'a mut ServiceContainer,
    migrations: &'a mut MigrationRegistry,
    outbound_auditors: &'a mut Vec<Arc<dyn OutboundAuditor>>,
    events: &'a EventBus,
    plugin_effects: EffectScope,
}

impl<'a> PluginContext<'a> {
    pub fn plugin_id(&self) -> &'static str {
        self.plugin_id
    }

    /// Provides a typed service to downstream plugins and the host runtime.
    pub fn provide_service<T: Send + Sync + 'static>(&mut self, service: T) {
        self.services.provide(service);
    }

    /// Consumes a typed service provided by the kernel or an upstream dependency plugin.
    pub fn service<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.services.get::<T>()
    }

    /// Registers a versioned SQLite migration owned by this plugin.
    pub fn register_migration(&mut self, migration: SqlMigration) -> Result<(), PluginError> {
        self.migrations.register(migration)?;
        Ok(())
    }

    /// Appends an [`OutboundAuditor`] to the outbound defense pipeline.
    pub fn register_outbound_auditor(&mut self, auditor: Arc<dyn OutboundAuditor>) {
        self.outbound_auditors.push(auditor);
    }

    /// Accesses the shared reactive [`EventBus`].
    pub fn events(&self) -> &EventBus {
        self.events
    }

    /// Returns this plugin's isolated, reversible [`EffectScope`].
    /// Background daemons and cleanup callbacks registered here unwind automatically in LIFO order.
    pub fn effects(&self) -> &EffectScope {
        &self.plugin_effects
    }
}

/// Modular capability extension mounted onto a [`PluginHost`].
#[async_trait]
pub trait Plugin: Send + Sync {
    /// Unique static identifier (e.g., `"social.persona"`, `"social.stickers"`, `"social.mcp"`).
    fn id(&self) -> &'static str;

    /// IDs of plugins that must be installed before this plugin.
    fn dependencies(&self) -> &'static [&'static str] {
        &[]
    }

    /// Mounts services, migrations, outbound auditors, event listeners, and reversible daemons.
    async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError>;
}

/// Builder assembling and topologically sorting [`Plugin`]s into a running [`PluginHost`].
pub struct PluginHostBuilder {
    plugins: Vec<Box<dyn Plugin>>,
    services: ServiceContainer,
    migrations: MigrationRegistry,
    events: EventBus,
    root_effects: EffectScope,
}

impl Default for PluginHostBuilder {
    fn default() -> Self {
        Self::new(EventBus::default())
    }
}

impl PluginHostBuilder {
    pub fn new(events: EventBus) -> Self {
        Self {
            plugins: Vec::new(),
            services: ServiceContainer::new(),
            migrations: MigrationRegistry::new(),
            events,
            root_effects: EffectScope::new("plugin-host"),
        }
    }

    /// Seeds a kernel/foundational service prior to plugin installation.
    pub fn with_service<T: Send + Sync + 'static>(mut self, service: T) -> Self {
        self.services.provide(service);
        self
    }

    /// Adds a [`Plugin`] to the host assembly.
    pub fn with_plugin<P: Plugin + 'static>(mut self, plugin: P) -> Self {
        self.plugins.push(Box::new(plugin));
        self
    }

    /// Adds a boxed [`Plugin`] dynamically.
    pub fn add_boxed_plugin(&mut self, plugin: Box<dyn Plugin>) {
        self.plugins.push(plugin);
    }

    /// Validates dependencies, topologically orders plugins, and installs them into a [`PluginHost`].
    pub async fn build(mut self) -> Result<PluginHost, PluginError> {
        let order = topological_sort(&self.plugins)?;
        let mut outbound_auditors = Vec::new();
        let mut installed_ids = Vec::with_capacity(order.len());
        let mut plugin_scopes = HashMap::new();

        for idx in order {
            let plugin = &self.plugins[idx];
            let pid = plugin.id();
            let plugin_effects = self.root_effects.child(pid);
            let mut ctx = PluginContext {
                plugin_id: pid,
                services: &mut self.services,
                migrations: &mut self.migrations,
                outbound_auditors: &mut outbound_auditors,
                events: &self.events,
                plugin_effects: plugin_effects.clone(),
            };
            if let Err(err) = plugin.install(&mut ctx).await {
                // Roll back already-installed plugins cleanly before returning!
                self.root_effects.unwind(Duration::from_secs(2)).await;
                return Err(err);
            }
            installed_ids.push(pid);
            plugin_scopes.insert(pid, plugin_effects);
        }

        Ok(PluginHost {
            installed_ids,
            services: self.services,
            migrations: self.migrations,
            outbound_auditors,
            events: self.events,
            root_effects: self.root_effects,
            plugin_scopes,
        })
    }
}

/// Active host holding installed plugins, typed services, outbound auditors, and reversible effects.
pub struct PluginHost {
    installed_ids: Vec<&'static str>,
    services: ServiceContainer,
    migrations: MigrationRegistry,
    outbound_auditors: Vec<Arc<dyn OutboundAuditor>>,
    events: EventBus,
    root_effects: EffectScope,
    plugin_scopes: HashMap<&'static str, EffectScope>,
}

impl PluginHost {
    pub fn builder(events: EventBus) -> PluginHostBuilder {
        PluginHostBuilder::new(events)
    }

    /// Installed plugin IDs in topological installation order.
    pub fn installed_plugins(&self) -> &[&'static str] {
        &self.installed_ids
    }

    pub fn has_plugin(&self, id: &str) -> bool {
        self.installed_ids.contains(&id)
    }

    pub fn service<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.services.get::<T>()
    }

    pub fn migrations(&self) -> &MigrationRegistry {
        &self.migrations
    }

    pub fn events(&self) -> &EventBus {
        &self.events
    }

    pub fn root_effects(&self) -> &EffectScope {
        &self.root_effects
    }

    /// Unwinds a single plugin's [`EffectScope`] dynamically without tearing down the rest of the host.
    pub async fn unmount_plugin_effects(&self, plugin_id: &str, drain_timeout: Duration) -> bool {
        if let Some(scope) = self.plugin_scopes.get(plugin_id) {
            scope.unwind(drain_timeout).await;
            true
        } else {
            false
        }
    }

    /// Runs a candidate outbound reply through all registered [`OutboundAuditor`]s,
    /// emitting an [`AgentEvent::OutboundAudited`] trace.
    pub async fn audit_outbound(
        &self,
        run_id: &str,
        scope_cap: &ScopeCap,
        draft: String,
    ) -> Option<String> {
        let mut current = draft;
        let mut last_rewriter: Option<String> = None;

        for auditor in &self.outbound_auditors {
            match auditor.audit(scope_cap, &current).await {
                AuditDecision::Pass => {}
                AuditDecision::Rewrite(next) => {
                    current = next;
                    last_rewriter = Some(auditor.id().to_string());
                }
                AuditDecision::Drop { reason } => {
                    self.events.emit(AgentEvent::OutboundAudited {
                        run_id: run_id.to_string(),
                        outcome: AuditOutcome::Dropped {
                            auditor: auditor.id().to_string(),
                            reason,
                        },
                    });
                    return None;
                }
            }
        }

        let outcome = match last_rewriter {
            Some(auditor) => AuditOutcome::Rewritten { auditor },
            None => AuditOutcome::Passed,
        };
        self.events.emit(AgentEvent::OutboundAudited {
            run_id: run_id.to_string(),
            outcome,
        });
        Some(current)
    }

    /// Gracefully unwinds all plugin daemons and cleanup hooks in LIFO (reverse dependency) order.
    pub async fn shutdown(&self, drain_timeout: Duration) {
        self.root_effects.unwind(drain_timeout).await;
    }
}

fn topological_sort(plugins: &[Box<dyn Plugin>]) -> Result<Vec<usize>, PluginError> {
    let mut id_to_idx: HashMap<&'static str, usize> = HashMap::with_capacity(plugins.len());
    for (idx, p) in plugins.iter().enumerate() {
        if id_to_idx.insert(p.id(), idx).is_some() {
            return Err(PluginError::DuplicatePlugin(p.id()));
        }
    }

    for p in plugins {
        for &dep in p.dependencies() {
            if !id_to_idx.contains_key(dep) {
                return Err(PluginError::MissingDependency {
                    plugin: p.id(),
                    missing: dep,
                });
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum VisitState {
        Unvisited,
        Visiting,
        Visited,
    }

    fn dfs(
        idx: usize,
        plugins: &[Box<dyn Plugin>],
        id_to_idx: &HashMap<&'static str, usize>,
        state: &mut [VisitState],
        order: &mut Vec<usize>,
    ) -> Result<(), PluginError> {
        match state[idx] {
            VisitState::Visited => return Ok(()),
            VisitState::Visiting => return Err(PluginError::DependencyCycle(plugins[idx].id())),
            VisitState::Unvisited => {}
        }
        state[idx] = VisitState::Visiting;
        for &dep in plugins[idx].dependencies() {
            let dep_idx = id_to_idx[dep];
            dfs(dep_idx, plugins, id_to_idx, state, order)?;
        }
        state[idx] = VisitState::Visited;
        order.push(idx);
        Ok(())
    }

    let mut state = vec![VisitState::Unvisited; plugins.len()];
    let mut order = Vec::with_capacity(plugins.len());
    let mut seen = HashSet::new();
    for idx in 0..plugins.len() {
        dfs(idx, plugins, &id_to_idx, &mut state, &mut order)?;
    }
    order.retain(|i| seen.insert(*i));
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use martin_kernel::{ActiveScope, ScopeAuthority, TrustTier};
    use std::sync::Mutex;

    #[derive(Debug, PartialEq, Eq)]
    struct GreetingConfig(&'static str);

    struct BasePlugin {
        trace: Arc<Mutex<Vec<&'static str>>>,
    }

    #[async_trait]
    impl Plugin for BasePlugin {
        fn id(&self) -> &'static str {
            "core.base"
        }

        async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
            ctx.provide_service(GreetingConfig("hello"));
            let trace = self.trace.clone();
            ctx.effects().on_unwind("base-cleanup", move || {
                trace.lock().unwrap().push("unwind:base")
            });
            self.trace.lock().unwrap().push("install:base");
            Ok(())
        }
    }

    struct DependentGuardPlugin {
        trace: Arc<Mutex<Vec<&'static str>>>,
    }

    struct TabooAuditor;

    #[async_trait]
    impl OutboundAuditor for TabooAuditor {
        fn id(&self) -> &'static str {
            "guard.taboo"
        }

        async fn audit(&self, _scope_cap: &ScopeCap, draft: &str) -> AuditDecision {
            if draft.contains("SECRET") {
                AuditDecision::Drop {
                    reason: "canary hit".to_string(),
                }
            } else {
                AuditDecision::Pass
            }
        }
    }

    #[async_trait]
    impl Plugin for DependentGuardPlugin {
        fn id(&self) -> &'static str {
            "social.guard"
        }

        fn dependencies(&self) -> &'static [&'static str] {
            &["core.base"]
        }

        async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
            assert_eq!(ctx.service::<GreetingConfig>().unwrap().0, "hello");
            ctx.register_outbound_auditor(Arc::new(TabooAuditor));
            let trace = self.trace.clone();
            ctx.effects().on_unwind("guard-cleanup", move || {
                trace.lock().unwrap().push("unwind:guard")
            });
            self.trace.lock().unwrap().push("install:guard");
            Ok(())
        }
    }

    #[tokio::test]
    async fn sorts_dependencies_audits_outbound_and_unwinds_reverse_order() {
        let trace = Arc::new(Mutex::new(Vec::new()));
        // Register dependent plugin BEFORE base plugin to verify topological sorting!
        let host = PluginHost::builder(EventBus::default())
            .with_plugin(DependentGuardPlugin {
                trace: trace.clone(),
            })
            .with_plugin(BasePlugin {
                trace: trace.clone(),
            })
            .build()
            .await
            .unwrap();

        assert_eq!(host.installed_plugins(), &["core.base", "social.guard"]);

        let cap = ScopeAuthority::default().authorize(
            ActiveScope::group("telegram", "g1").unwrap(),
            "u1",
            TrustTier::Member,
        );
        assert_eq!(
            host.audit_outbound("r1", &cap, "hi there".to_string())
                .await,
            Some("hi there".to_string())
        );
        assert_eq!(
            host.audit_outbound("r2", &cap, "leaked SECRET".to_string())
                .await,
            None
        );

        host.shutdown(Duration::from_secs(1)).await;
        let recorded = trace.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "install:base",
                "install:guard",
                "unwind:guard",
                "unwind:base"
            ]
        );
    }
}
