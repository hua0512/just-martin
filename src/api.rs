//! Ergonomic Public Library Facade (`Harness`, `HarnessBuilder`, `SessionHandle`, `StorageMode`).
//!
//! Synthesizes `pi-agent-core`'s reactive event stream & embedding ergonomics with DeepSeek DSH's
//! composable plugin lifecycle and `martin-kernel`'s compile-time [`ScopeCap`] security tokens.

use crate::bootstrap::{
    DEFAULT_PERSONA, ModelSuite, build_firewall_from_env, build_runtime_config_from_env,
    env_non_empty,
};
use crate::cognition::{DispatchOptions, SocialEngine, TurnOutcome};
use crate::config::ContentLimits;
use crate::core::seams::{AdapterSeam, LlmSeam};
use crate::core::types::{
    ActiveScope, EventFrame, InboundEvent, InboundEventKind, LlmTier, TrustTier,
};
use crate::harness::firewall::ScopeFirewall;
use crate::memory::dreaming::DreamingRunner;
use crate::memory::store::{MemoryError, ScopedMemoryStore};
use crate::persona::PersonaRegistry;
use crate::plugins::{CanaryList, KernelServices};
use crate::runtime::{AgentRuntime, LiveAdapter, RuntimeConfig, RuntimeHandle};
use crate::skills::mcp::McpGateway;
use crate::stickers::StickerEngine;
use crate::telemetry::TelemetrySink;
use martin_agent::{
    AgentEvent, EventBus, EventRecorder, Plugin, PluginError, PluginHost, PluginHostBuilder,
};
use martin_ai::{ChatModel, ModelRouter};
use martin_kernel::ScopeCap;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Unified error returned when building or interacting with a [`Harness`].
#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("memory store error: {0}")]
    Memory(#[from] MemoryError),
    #[error("plugin error: {0}")]
    Plugin(#[from] PluginError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("turn dispatch error: {0}")]
    Dispatch(String),
}

/// Persistence strategy for a [`Harness`] instance.
#[derive(Debug, Clone)]
pub enum StorageMode {
    /// Production on-disk SQLite event log + scoped Markdown wiki directory.
    Persistent {
        db_path: PathBuf,
        memory_root: PathBuf,
        knowledge_root: Option<PathBuf>,
    },
    /// Isolated in-memory SQLite + temporary wiki directory (automatically removed on drop).
    Ephemeral,
}

impl Default for StorageMode {
    fn default() -> Self {
        Self::Persistent {
            db_path: PathBuf::from("data/events.db"),
            memory_root: PathBuf::from("data/memory"),
            knowledge_root: env_non_empty("KNOWLEDGE_ROOT").map(PathBuf::from),
        }
    }
}

struct EphemeralDirGuard(PathBuf);

impl Drop for EphemeralDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

type LlmWrapper = Box<dyn FnOnce(Arc<dyn LlmSeam>) -> Arc<dyn LlmSeam> + Send>;

/// Fluent builder for assembling a [`Harness`] runtime.
pub struct HarnessBuilder {
    storage: StorageMode,
    firewall: Option<ScopeFirewall>,
    extra_owners: HashMap<String, Vec<String>>,
    extra_trusted: HashMap<String, Vec<String>>,
    models: Option<ModelSuite>,
    custom_chat_model: Option<Arc<dyn ChatModel>>,
    custom_model_router: Option<ModelRouter>,
    llm_wrapper: Option<LlmWrapper>,
    persona_override: Option<PersonaRegistry>,
    limits_override: Option<ContentLimits>,
    outbound_review: Option<bool>,
    runtime_config: Option<RuntimeConfig>,
    events: EventBus,
    plugins: Vec<Box<dyn Plugin>>,
}

impl Default for HarnessBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl HarnessBuilder {
    pub fn new() -> Self {
        Self {
            storage: StorageMode::default(),
            firewall: None,
            extra_owners: HashMap::new(),
            extra_trusted: HashMap::new(),
            models: None,
            custom_chat_model: None,
            custom_model_router: None,
            llm_wrapper: None,
            persona_override: None,
            limits_override: None,
            outbound_review: None,
            runtime_config: None,
            events: EventBus::default(),
            plugins: Vec::new(),
        }
    }

    /// Configures persistent SQLite and Markdown wiki paths under `data_root`.
    pub fn data_dir(mut self, data_root: impl AsRef<Path>) -> Self {
        let root = data_root.as_ref();
        self.storage = StorageMode::Persistent {
            db_path: root.join("events.db"),
            memory_root: root.join("memory"),
            knowledge_root: env_non_empty("KNOWLEDGE_ROOT").map(PathBuf::from),
        };
        self
    }

    /// Configures explicit storage mode ([`StorageMode::Persistent`] or [`StorageMode::Ephemeral`]).
    pub fn storage(mut self, storage: StorageMode) -> Self {
        self.storage = storage;
        self
    }

    /// Uses an isolated in-memory SQLite database and auto-cleaned temp wiki folder.
    pub fn ephemeral(mut self) -> Self {
        self.storage = StorageMode::Ephemeral;
        self
    }

    /// Sets an explicit System 0 [`ScopeFirewall`].
    pub fn firewall(mut self, firewall: ScopeFirewall) -> Self {
        self.firewall = Some(firewall);
        self
    }

    /// Grants `TrustTier::Owner` to `actor_ids` on `platform` (subject to group privilege ceilings).
    pub fn owners<I, S>(mut self, platform: impl Into<String>, actor_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_owners
            .entry(platform.into())
            .or_default()
            .extend(actor_ids.into_iter().map(Into::into));
        self
    }

    /// Grants `TrustTier::Trusted` to `actor_ids` on `platform`.
    pub fn trusted<I, S>(mut self, platform: impl Into<String>, actor_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_trusted
            .entry(platform.into())
            .or_default()
            .extend(actor_ids.into_iter().map(Into::into));
        self
    }

    /// Supplies a pre-configured [`ModelSuite`].
    pub fn models(mut self, models: ModelSuite) -> Self {
        self.models = Some(models);
        self
    }

    /// Plugs in any [`martin_ai::ChatModel`] directly (OpenAI, Anthropic, Mock, or custom).
    pub fn chat_model(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.custom_chat_model = Some(model);
        self
    }

    /// Plugs in a multi-role [`martin_ai::ModelRouter`] directly.
    pub fn model_router(mut self, router: ModelRouter) -> Self {
        self.custom_model_router = Some(router);
        self
    }

    /// Configures offline deterministic mock models (`System0RulesProvider` + `MockFastLlm`).
    pub fn offline_mock(mut self) -> Self {
        self.models = Some(ModelSuite::offline_mock());
        self
    }

    /// Wraps the resolved [`LlmSeam`] (used by evaluation prompt recorders or custom middleware).
    pub fn wrap_llm<F>(mut self, wrapper: F) -> Self
    where
        F: FnOnce(Arc<dyn LlmSeam>) -> Arc<dyn LlmSeam> + Send + 'static,
    {
        self.llm_wrapper = Some(Box::new(wrapper));
        self
    }

    /// Overrides the [`PersonaRegistry`] directly.
    pub fn persona(mut self, persona: PersonaRegistry) -> Self {
        self.persona_override = Some(persona);
        self
    }

    /// Overrides global [`ContentLimits`].
    pub fn limits(mut self, limits: ContentLimits) -> Self {
        self.limits_override = Some(limits);
        self
    }

    /// Enables or disables isolated Stage 1 outbound review on group replies.
    pub fn outbound_review(mut self, enabled: bool) -> Self {
        self.outbound_review = Some(enabled);
        self
    }

    /// Overrides [`RuntimeConfig`] (debounce, proactive polling, shadow mode, concurrency).
    pub fn runtime_config(mut self, cfg: RuntimeConfig) -> Self {
        self.runtime_config = Some(cfg);
        self
    }

    /// Enables observe-only shadow mode (`Stage 0 + Stage 1` classification without speaking).
    pub fn shadow(mut self, shadow: bool) -> Self {
        let mut cfg = self
            .runtime_config
            .take()
            .unwrap_or_else(|| build_runtime_config_from_env(shadow));
        cfg.shadow = shadow;
        self.runtime_config = Some(cfg);
        self
    }

    /// Attaches a custom [`EventBus`] instance.
    pub fn event_bus(mut self, events: EventBus) -> Self {
        self.events = events;
        self
    }

    /// Mounts a modular [`Plugin`] (such as [`crate::plugins::PersonaPlugin`],
    /// [`crate::plugins::StickerPlugin`], [`crate::plugins::McpPlugin`], or user plugins).
    pub fn plugin<P: Plugin + 'static>(mut self, plugin: P) -> Self {
        self.plugins.push(Box::new(plugin));
        self
    }

    /// Builds and initializes the [`Harness`], installing all registered plugins in dependency order.
    pub async fn build(mut self) -> Result<Harness, HarnessError> {
        let firewall = match self.firewall.take() {
            Some(fw) => fw,
            None if self.extra_owners.is_empty() && self.extra_trusted.is_empty() => {
                build_firewall_from_env()
            }
            None => {
                let base = build_firewall_from_env();
                let mut owners = base.authority().owners().clone();
                for (k, v) in self.extra_owners {
                    owners.entry(k).or_default().extend(v);
                }
                let mut trusted = base.authority().trusted().clone();
                for (k, v) in self.extra_trusted {
                    trusted.entry(k).or_default().extend(v);
                }
                ScopeFirewall::new(owners, trusted)
            }
        };

        let is_ephemeral = matches!(self.storage, StorageMode::Ephemeral);
        let (memory, skills_root, temp_guard) = match self.storage {
            StorageMode::Ephemeral => {
                let tmp_dir =
                    std::env::temp_dir().join(format!("just-martin-harness-{}", Uuid::new_v4()));
                let self_src = Path::new("data/memory/self/INDEX.md");
                if self_src.exists() {
                    let dst = tmp_dir.join("self");
                    std::fs::create_dir_all(&dst)?;
                    std::fs::copy(self_src, dst.join("INDEX.md"))?;
                } else {
                    std::fs::create_dir_all(&tmp_dir)?;
                }
                let store = Arc::new(ScopedMemoryStore::open_in_memory(
                    &tmp_dir,
                    firewall.clone(),
                )?);
                let sk_root = tmp_dir.join("skills");
                (store, sk_root, Some(Arc::new(EphemeralDirGuard(tmp_dir))))
            }
            StorageMode::Persistent {
                db_path,
                memory_root,
                knowledge_root,
            } => {
                let sk_root = memory_root
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.join("skills"))
                    .unwrap_or_else(|| memory_root.join("skills"));
                let mut raw = ScopedMemoryStore::open(db_path, memory_root, firewall.clone())?;
                if let Some(kb) = knowledge_root {
                    raw = raw.with_knowledge_root(kb);
                }
                let store = Arc::new(raw);
                let now = now_epoch_ms();
                if let Ok(recovered) = store.recover_stuck_worker_tasks(now)
                    && recovered > 0
                {
                    tracing::warn!(
                        recovered,
                        "recovered stale RUNNING worker_tasks from prior crash"
                    );
                }
                (store, sk_root, None)
            }
        };

        let mut models = if let Some(router) = self.custom_model_router.take() {
            ModelSuite::from_model_router(router, self.events.clone(), firewall.authority().clone())
        } else if let Some(chat_model) = self.custom_chat_model.take() {
            ModelSuite::from_chat_model(
                chat_model,
                self.events.clone(),
                firewall.authority().clone(),
            )
        } else {
            self.models.take().unwrap_or_else(ModelSuite::from_env)
        };

        if let Some(wrap) = self.llm_wrapper.take() {
            models.llm = wrap(models.llm);
        }

        let limits = self.limits_override.take().unwrap_or_else(|| {
            models
                .quirks_config
                .as_ref()
                .map(|c| c.limits.clone())
                .unwrap_or_default()
                .with_env_overrides()
                .sanitized()
        });

        let telemetry_cancel = CancellationToken::new();
        let telemetry_config = models.telemetry_config.clone().sanitized();
        let telemetry = TelemetrySink::spawn(
            Arc::clone(&memory),
            telemetry_config.clone(),
            telemetry_cancel.clone(),
        );
        if let Some(router) = models.role_router.as_ref() {
            router.attach_telemetry(Arc::clone(&telemetry));
        } else {
            models.llm = Arc::new(crate::cognition::router::MeteredLlmWrapper::new(
                Arc::clone(&models.llm),
                if models.live_llm { "direct" } else { "mock" },
                if models.live_llm {
                    "direct"
                } else {
                    "mock-fast"
                },
                None,
                Arc::clone(&telemetry),
            ));
        }

        let engine_slot: Arc<std::sync::RwLock<Option<Arc<SocialEngine>>>> =
            Arc::new(std::sync::RwLock::new(None));
        let reloader_slot: Arc<std::sync::RwLock<Option<Arc<crate::bootstrap::HotReloader>>>> =
            Arc::new(std::sync::RwLock::new(None));
        let persona_dir_path =
            env_non_empty("PERSONA_DIR").unwrap_or_else(|| "data/persona".to_string());

        // Assemble and install plugins in topological order via `PluginHost`.
        let kernel_services = KernelServices {
            firewall: firewall.clone(),
            memory: Arc::clone(&memory),
            llm: Arc::clone(&models.llm),
            embedding: models.embedding.clone(),
            telemetry: Arc::clone(&telemetry),
            quirks_config: models.quirks_config.clone().map(Arc::new),
            role_router: models.role_router.clone(),
            limits: limits.clone(),
            telemetry_config,
            engine_slot: Arc::clone(&engine_slot),
            reloader_slot: Arc::clone(&reloader_slot),
        };
        let mut host_builder =
            PluginHostBuilder::new(self.events.clone()).with_service(kernel_services);
        for p in self.plugins {
            host_builder.add_boxed_plugin(p);
        }
        let plugin_host = Arc::new(host_builder.build().await?);

        // Apply any modular SQLite migrations registered by plugins onto `memory`.
        if !plugin_host.migrations().migrations().is_empty() {
            memory.apply_plugin_migrations(plugin_host.migrations())?;
        }

        let persona = if let Some(p) = self.persona_override.take() {
            p
        } else if let Some(p_arc) = plugin_host.service::<PersonaRegistry>() {
            (*p_arc).clone()
        } else {
            let dir = env_non_empty("PERSONA_DIR").unwrap_or_else(|| "data/persona".to_string());
            PersonaRegistry::load_or_fallback(&dir, DEFAULT_PERSONA)
        };

        let outbound_review = self.outbound_review.unwrap_or_else(|| {
            env_non_empty("OUTBOUND_REVIEW_ENABLED").is_some_and(|v| {
                matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
            })
        });

        let mcp_gateway = plugin_host.service::<McpGateway>();
        let sticker_engine = plugin_host.service::<StickerEngine>();
        let canaries = plugin_host
            .service::<CanaryList>()
            .map(|c| c.0.clone())
            .unwrap_or_default();

        let mut engine = SocialEngine::new(
            firewall.clone(),
            Arc::clone(&memory),
            Arc::clone(&models.decision_router),
            Arc::clone(&models.llm),
            DEFAULT_PERSONA.to_string(),
        )
        .with_persona(persona)
        .with_canaries(canaries)
        .with_content_limits(limits)
        .with_search_seam(models.search.clone())
        .with_embedding_seam(models.embedding.clone())
        .with_tts_seam(models.tts.clone())
        .with_sandbox_seam(models.sandbox.clone())
        .with_skill_registry(crate::skills::registry::SkillRegistry::new(skills_root))
        .with_mcp_gateway(mcp_gateway)
        .with_sticker_engine(sticker_engine)
        .with_outbound_review(outbound_review)
        .with_event_bus(self.events.clone())
        .with_plugin_host(Some(Arc::clone(&plugin_host)))
        .with_telemetry(Some(Arc::clone(&telemetry)));

        if let Some(cfg) = models.quirks_config.as_ref() {
            engine = engine
                .with_provider_slow_gate_thresholds(cfg.provider_slow_gate_thresholds())
                .with_provider_vision_thresholds(cfg.provider_vision_thresholds());
            if let Some(primary_profile) = cfg.profiles.get(&cfg.decision_router.primary) {
                let (min_prob, max_ent) = primary_profile.slow_gate_thresholds();
                engine = engine.with_slow_gate_thresholds(min_prob, max_ent);
            }
        }

        if let Some(router) = models.role_router.as_ref() {
            engine = engine.with_role_router(Arc::clone(router));
            if let Some(max_out) = router
                .active_primary_for(LlmTier::Fast)
                .and_then(|b| b.max_output_tokens)
            {
                engine = engine.with_fast_max_output_tokens(max_out);
            }
            if let Some(vision_out) = router
                .active_primary_for(LlmTier::Vision)
                .and_then(|b| b.max_output_tokens)
            {
                engine = engine.with_voiced_max_output_tokens(vision_out);
            }
            if let Some(fast_steps) = router
                .active_primary_for(LlmTier::FastTools)
                .and_then(|b| b.max_tool_steps)
            {
                engine = engine.with_fast_tool_max_steps(fast_steps);
            }
            if let Some(strong_steps) = router
                .active_primary_for(LlmTier::Strong)
                .and_then(|b| b.max_tool_steps)
            {
                engine = engine.with_max_tool_steps(strong_steps);
            }
        }

        if !is_ephemeral && let Err(e) = engine.restore_guard_state(now_epoch_ms()) {
            tracing::warn!(error = %e, "failed to restore System 0 guard state from SQLite");
        }

        let runtime_config = self
            .runtime_config
            .unwrap_or_else(|| build_runtime_config_from_env(false));

        let engine = Arc::new(engine);
        let reloader = Arc::new(crate::bootstrap::HotReloader::new(
            Arc::clone(&engine),
            models.role_router.clone(),
            persona_dir_path,
            DEFAULT_PERSONA,
        ));
        *engine_slot.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&engine));
        *reloader_slot.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&reloader));

        Ok(Harness {
            engine,
            reloader,
            models,
            plugin_host,
            events: self.events,
            runtime_config,
            telemetry,
            _telemetry_drop_guard: telemetry_cancel.clone().drop_guard(),
            telemetry_cancel,
            _ephemeral_guard: temp_guard,
        })
    }
}

/// Top-level Just-Martin Agent Harness runtime facade.
///
/// ## Example
/// ```
/// use just_martin::prelude::*;
/// use martin_ai::{ChatResponse, MockChatModel};
/// use std::sync::Arc;
///
/// # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
/// let model = Arc::new(MockChatModel::from_responses(
///     "demo-fast",
///     [ChatResponse::from_text("demo-fast", "收到，没问题！")],
/// ));
///
/// let harness = Harness::builder()
///     .ephemeral()
///     .owners("telegram", ["u_owner"])
///     .chat_model(model)
///     .build()
///     .await
///     .unwrap();
///
/// let recorder = harness.record_events();
/// let dm = ActiveScope::private("telegram", "u_owner").unwrap();
/// let outcome = harness
///     .session(dm)
///     .send_text("u_owner", "Alice", TrustTier::Owner, "在吗？帮我看个事")
///     .await
///     .unwrap();
///
/// assert!(outcome.outbound.is_some());
/// assert!(!recorder.is_empty());
/// harness.shutdown().await;
/// # });
/// ```
pub struct Harness {
    engine: Arc<SocialEngine>,
    reloader: Arc<crate::bootstrap::HotReloader>,
    models: ModelSuite,
    plugin_host: Arc<PluginHost>,
    events: EventBus,
    runtime_config: RuntimeConfig,
    telemetry: Arc<crate::telemetry::TelemetrySink>,
    telemetry_cancel: CancellationToken,
    _telemetry_drop_guard: tokio_util::sync::DropGuard,
    _ephemeral_guard: Option<Arc<EphemeralDirGuard>>,
}

impl Harness {
    /// Starts configuring a new [`Harness`] instance.
    pub fn builder() -> HarnessBuilder {
        HarnessBuilder::new()
    }

    /// Subscribes an async receiver to live [`AgentEvent`] lifecycle broadcasts.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    /// Attaches a zero-drop synchronous [`EventRecorder`] for testing or evaluation assertions.
    pub fn record_events(&self) -> EventRecorder {
        self.events.record()
    }

    /// Returns the underlying [`EventBus`].
    pub fn event_bus(&self) -> &EventBus {
        &self.events
    }

    /// Returns the active [`PluginHost`].
    pub fn plugin_host(&self) -> &Arc<PluginHost> {
        &self.plugin_host
    }

    /// Returns the underlying [`SocialEngine`].
    pub fn engine(&self) -> &Arc<SocialEngine> {
        &self.engine
    }

    /// Returns the zero-downtime [`crate::bootstrap::HotReloader`] handle.
    pub fn reloader(&self) -> &Arc<crate::bootstrap::HotReloader> {
        &self.reloader
    }

    /// Returns the System 0 [`ScopeFirewall`].
    pub fn firewall(&self) -> &ScopeFirewall {
        &self.engine.firewall
    }

    /// Returns the [`ScopedMemoryStore`].
    pub fn memory(&self) -> &Arc<ScopedMemoryStore> {
        &self.engine.memory
    }

    /// Returns the active [`ModelSuite`].
    pub fn models(&self) -> &ModelSuite {
        &self.models
    }

    /// Returns the configured [`RuntimeConfig`].
    pub fn runtime_config(&self) -> &RuntimeConfig {
        &self.runtime_config
    }

    /// Returns the live non-blocking [`crate::telemetry::TelemetrySink`].
    pub fn telemetry(&self) -> &Arc<crate::telemetry::TelemetrySink> {
        &self.telemetry
    }

    /// Mints an unforgeable [`ScopeCap`] proving `(actor_id, declared_tier)` passed System 0 ceiling rules.
    pub fn authorize_scope(
        &self,
        scope: ActiveScope,
        actor_id: &str,
        declared_tier: TrustTier,
    ) -> ScopeCap {
        self.engine
            .firewall
            .authorize_scope(scope, actor_id, declared_tier)
    }

    /// Opens a scope-bound [`SessionHandle`] for programmatic turn execution and capability checks.
    pub fn session(&self, scope: ActiveScope) -> SessionHandle {
        SessionHandle {
            scope,
            engine: Arc::clone(&self.engine),
        }
    }

    /// Creates an offline [`DreamingRunner`] bound to this harness's memory store and model suite.
    pub fn dreaming_runner(&self) -> DreamingRunner {
        DreamingRunner::new(
            Arc::clone(&self.engine.memory),
            Arc::clone(&self.models.llm),
        )
        .with_persona(Some(self.engine.persona_snapshot()))
        .with_proactive_default(crate::bootstrap::proactive_enabled_from_env())
        .with_telemetry(Some(Arc::clone(&self.telemetry)))
    }

    /// Spawns a manual [`AgentRuntime`] pair `(AgentRuntime, RuntimeHandle)` for custom ingress loops.
    pub fn create_runtime(&self, adapter: Arc<dyn AdapterSeam>) -> (AgentRuntime, RuntimeHandle) {
        AgentRuntime::new(
            Arc::clone(&self.engine),
            adapter,
            self.runtime_config.clone(),
        )
    }

    /// Spawns a multi-adapter [`AgentRuntime`] sharing one `SocialEngine`, `ChannelScheduler`,
    /// SQLite WAL, and `WakeupBus` across multiple chat platforms simultaneously.
    pub fn create_multi_runtime(
        &self,
        adapters: Vec<Arc<dyn AdapterSeam>>,
    ) -> (AgentRuntime, RuntimeHandle) {
        AgentRuntime::new_multi(
            Arc::clone(&self.engine),
            adapters,
            self.runtime_config.clone(),
        )
    }

    /// Runs a live platform adapter until `Ctrl-C` is received, draining in-flight turns and plugins cleanly.
    pub async fn serve<A: LiveAdapter + 'static>(
        &self,
        adapter: Arc<A>,
    ) -> Result<(), HarnessError> {
        let live: Arc<dyn LiveAdapter> = adapter;
        self.serve_all(vec![live]).await
    }

    /// Runs one or more live platform adapters concurrently inside a single Rust process until
    /// `Ctrl-C` (`just-martin serve --all`, RFC-0005 §6.1).
    pub async fn serve_all(&self, adapters: Vec<Arc<dyn LiveAdapter>>) -> Result<(), HarnessError> {
        let shutdown = CancellationToken::new();
        let sig_cancel = shutdown.clone();
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                tracing::info!("received Ctrl-C, shutting down Harness cleanly...");
                sig_cancel.cancel();
            }
        });
        self.serve_all_with_shutdown(adapters, shutdown).await
    }

    /// Runs a live platform adapter with an explicit [`CancellationToken`].
    pub async fn serve_with_shutdown<A: LiveAdapter + 'static>(
        &self,
        adapter: Arc<A>,
        shutdown: CancellationToken,
    ) -> Result<(), HarnessError> {
        let live: Arc<dyn LiveAdapter> = adapter;
        self.serve_all_with_shutdown(vec![live], shutdown).await
    }

    /// Runs multiple live platform adapters concurrently with an explicit [`CancellationToken`].
    pub async fn serve_all_with_shutdown(
        &self,
        adapters: Vec<Arc<dyn LiveAdapter>>,
        shutdown: CancellationToken,
    ) -> Result<(), HarnessError> {
        let seams: Vec<Arc<dyn AdapterSeam>> = adapters
            .iter()
            .map(|a| Arc::clone(a) as Arc<dyn AdapterSeam>)
            .collect();
        let (runtime, handle) =
            AgentRuntime::new_multi(Arc::clone(&self.engine), seams, self.runtime_config.clone());
        self.reloader
            .attach_live_allow_scopes(runtime.live_allow_scopes_handle());

        #[cfg(unix)]
        {
            let reloader = Arc::clone(&self.reloader);
            let sighup_cancel = shutdown.clone();
            tokio::spawn(async move {
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) {
                    Ok(mut stream) => loop {
                        tokio::select! {
                            _ = sighup_cancel.cancelled() => break,
                            _ = stream.recv() => {
                                if let Err(err) = reloader.reload() {
                                    tracing::warn!(error = %err, "SIGHUP hot-reload failed");
                                }
                            }
                        }
                    },
                    Err(err) => {
                        tracing::debug!(error = %err, "failed to install SIGHUP hot-reload handler");
                    }
                }
            });
        }

        let single_adapter = adapters.len() <= 1;
        let mut ingress_tasks = Vec::with_capacity(adapters.len());
        for adapter in adapters {
            let h = handle.clone();
            let ingress_shutdown = shutdown.clone();
            let plat = adapter.platform().to_string();
            ingress_tasks.push(tokio::spawn(async move {
                if let Err(err) = adapter.run_ingress(h, ingress_shutdown.clone()).await {
                    tracing::error!(platform = %plat, error = %err, "live adapter ingress loop exited with error");
                    if single_adapter {
                        ingress_shutdown.cancel();
                    }
                }
            }));
        }
        runtime.run(shutdown).await;
        for t in ingress_tasks {
            let _ = t.await;
        }
        Ok(())
    }

    /// Gracefully shuts down MCP connections, flushes pending telemetry records, and unwinds all
    /// plugin [`martin_kernel::EffectScope`]s in LIFO order.
    pub async fn shutdown(&self) {
        self.engine.shutdown_all(Duration::from_secs(5)).await;
        self.telemetry.flush().await;
        self.telemetry_cancel.cancel();
    }
}

/// Capability-aware programmatic session handle bound to a single [`ActiveScope`].
#[derive(Clone)]
pub struct SessionHandle {
    scope: ActiveScope,
    engine: Arc<SocialEngine>,
}

impl SessionHandle {
    pub fn scope(&self) -> &ActiveScope {
        &self.scope
    }

    /// Mints a System 0 [`ScopeCap`] for `(actor_id, declared_tier)` in this session's scope.
    pub fn authorize(&self, actor_id: &str, declared_tier: TrustTier) -> ScopeCap {
        self.engine
            .firewall
            .authorize_scope(self.scope.clone(), actor_id, declared_tier)
    }

    /// Dispatches a single user text message inline and returns the [`TurnOutcome`].
    pub async fn send_text(
        &self,
        actor_id: impl Into<String>,
        actor_name: impl Into<String>,
        declared_tier: TrustTier,
        text: impl Into<String>,
    ) -> Result<TurnOutcome, HarnessError> {
        let now = now_epoch_ms();
        let ev_id = format!("ev_{}", Uuid::new_v4().simple());
        let channel_id = self.scope.id().to_string();
        let platform = self.scope.platform().to_string();
        let event = InboundEvent {
            event_id: ev_id.clone(),
            seq: None,
            platform: platform.clone(),
            scope: self.scope.clone(),
            channel_id: channel_id.clone(),
            kind: InboundEventKind::Message,
            actor_id: actor_id.into(),
            actor_name: actor_name.into(),
            trust_tier: declared_tier,
            ts: now,
            text: Some(text.into()),
            mentions_bot: self.scope.is_private(),
            target_event_id: None,
            reply_to_event_id: None,
            reply_context: None,
            forward_context: None,
            attachments: Vec::new(),
            media_group_id: None,
        };
        let frame = EventFrame {
            frame_id: format!("frame_{ev_id}"),
            scope: self.scope.clone(),
            platform,
            channel_id,
            events: vec![event],
            started_at: now,
            closed_at: now,
        };
        self.dispatch_frame(&frame).await
    }

    /// Dispatches a pre-built [`EventFrame`] inline (persisting events and committing outbounds).
    pub async fn dispatch_frame(&self, frame: &EventFrame) -> Result<TurnOutcome, HarnessError> {
        self.engine
            .handle_frame(frame, None, true, CancellationToken::new())
            .await
            .map_err(|e| HarnessError::Dispatch(e.to_string()))
    }

    /// Evaluates a frame in observe-only shadow mode (logging Stage 1 decisions without speaking).
    pub async fn dispatch_shadow(&self, frame: &EventFrame) -> Result<TurnOutcome, HarnessError> {
        self.engine
            .handle_frame_dispatch(
                frame,
                DispatchOptions::inline(None, true).with_shadow(true),
                CancellationToken::new(),
            )
            .await
            .map_err(|e| HarnessError::Dispatch(e.to_string()))
    }
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::OutboundAction;
    use crate::plugins::OutboundGuardPlugin;
    use martin_agent::{AuditDecision, AuditOutcome};
    use martin_ai::{ChatResponse, MockChatModel};

    #[tokio::test]
    async fn harness_builder_executes_turn_emits_events_and_runs_plugin_guards() {
        let model = Arc::new(MockChatModel::from_responses(
            "test-fast",
            [
                ChatResponse::from_text("test-fast", "正常口语回复"),
                ChatResponse::from_text("test-fast", "包含 FORBIDDEN_WORD 的草稿"),
            ],
        ));

        let harness = Harness::builder()
            .ephemeral()
            .owners("telegram", ["owner_42"])
            .chat_model(model)
            .plugin(OutboundGuardPlugin::new("custom.blocker", |_cap, draft| {
                if draft.contains("FORBIDDEN_WORD") {
                    AuditDecision::Drop {
                        reason: "custom plugin policy".to_string(),
                    }
                } else {
                    AuditDecision::Pass
                }
            }))
            .build()
            .await
            .unwrap();

        assert!(harness.plugin_host().has_plugin("custom.blocker"));
        let recorder = harness.record_events();

        let dm = ActiveScope::private("telegram", "owner_42").unwrap();
        let session = harness.session(dm.clone());
        assert_eq!(
            session
                .authorize("owner_42", TrustTier::Member)
                .effective_tier(),
            TrustTier::Owner
        );

        let first = session
            .send_text("owner_42", "Bob", TrustTier::Owner, "你好马丁")
            .await
            .unwrap();
        assert!(matches!(
            first.outbound,
            Some(OutboundAction::Text { ref text, .. }) if text == "正常口语回复"
        ));

        let second = session
            .send_text("owner_42", "Bob", TrustTier::Owner, "再来一句")
            .await
            .unwrap();
        assert!(second.outbound.is_none());

        let events = recorder.snapshot();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::RunStart { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::StageDecision { .. }))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::OutboundAudited {
                outcome: AuditOutcome::Dropped { auditor, .. },
                ..
            } if auditor == "custom.blocker"
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::RunEnd { .. }))
        );

        harness.shutdown().await;
    }
}
