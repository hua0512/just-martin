//! Modular, reversible social capability plugins mounted via [`crate::api::HarnessBuilder::plugin`].
//!
//! Built on [`martin_agent::Plugin`], each plugin declares its dependencies, provides or consumes
//! typed services through [`martin_agent::PluginContext`], registers outbound safety auditors, and
//! binds background lifecycles to an isolated [`martin_kernel::EffectScope`].

use crate::bootstrap::{DEFAULT_PERSONA, build_sticker_config_from_env, env_non_empty};
use crate::cognition::RoleLlmRouter;
use crate::config::{ContentLimits, ModelQuirksConfig, TelemetryBudgetConfig};
use crate::core::seams::{EmbeddingSeam, LlmSeam};
use crate::harness::firewall::ScopeFirewall;
use crate::memory::store::ScopedMemoryStore;
use crate::persona::PersonaRegistry;
use crate::skills::mcp::McpGateway;
use crate::stickers::{StickerEngine, StickerEngineConfig};
use crate::telemetry::TelemetrySink;
use async_trait::async_trait;
use martin_agent::{AuditDecision, OutboundAuditor, Plugin, PluginContext, PluginError};
use martin_kernel::ScopeCap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Kernel foundation resources injected into [`PluginContext`] prior to installing plugins.
#[derive(Clone)]
pub struct KernelServices {
    pub firewall: ScopeFirewall,
    pub memory: Arc<ScopedMemoryStore>,
    pub llm: Arc<dyn LlmSeam>,
    pub embedding: Option<Arc<dyn EmbeddingSeam>>,
    pub telemetry: Arc<TelemetrySink>,
    pub quirks_config: Option<Arc<ModelQuirksConfig>>,
    pub role_router: Option<Arc<RoleLlmRouter>>,
    pub limits: ContentLimits,
    pub telemetry_config: TelemetryBudgetConfig,
    /// Populated by [`crate::api::HarnessBuilder::build`] immediately after `SocialEngine` construction
    /// so plugins like `WebConsolePlugin` can serve embedded WebChat without circular init.
    pub engine_slot: Arc<std::sync::RwLock<Option<Arc<crate::cognition::SocialEngine>>>>,
    /// Populated alongside `engine_slot` for `POST /api/admin/reload` and 1-Key Setup Wizard.
    pub reloader_slot: Arc<std::sync::RwLock<Option<Arc<crate::bootstrap::HotReloader>>>>,
}

/// Configured canary terms provided by [`PersonaPlugin`].
#[derive(Debug, Clone, Default)]
pub struct CanaryList(pub Vec<String>);

/// Read-only Persona & Outbound Canary Plugin (`"social.persona"`).
#[derive(Debug, Clone)]
pub struct PersonaPlugin {
    persona_dir: PathBuf,
    fallback_persona: String,
    canaries: Vec<String>,
}

impl Default for PersonaPlugin {
    fn default() -> Self {
        Self::from_env()
    }
}

impl PersonaPlugin {
    pub fn from_env() -> Self {
        let dir = env_non_empty("PERSONA_DIR").unwrap_or_else(|| "data/persona".to_string());
        Self {
            persona_dir: PathBuf::from(dir),
            fallback_persona: DEFAULT_PERSONA.to_string(),
            canaries: Vec::new(),
        }
    }

    pub fn from_dir(dir: impl AsRef<Path>) -> Self {
        Self {
            persona_dir: dir.as_ref().to_path_buf(),
            fallback_persona: DEFAULT_PERSONA.to_string(),
            canaries: Vec::new(),
        }
    }

    pub fn with_fallback(mut self, fallback: impl Into<String>) -> Self {
        self.fallback_persona = fallback.into();
        self
    }

    pub fn with_canaries(mut self, canaries: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.canaries = canaries.into_iter().map(Into::into).collect();
        self
    }
}

#[async_trait]
impl Plugin for PersonaPlugin {
    fn id(&self) -> &'static str {
        "social.persona"
    }

    async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
        let registry = PersonaRegistry::load_or_fallback(&self.persona_dir, &self.fallback_persona);
        ctx.provide_service(registry);
        if !self.canaries.is_empty() {
            ctx.provide_service(CanaryList(self.canaries.clone()));
        }
        Ok(())
    }
}

/// Group-Isolated Sticker & Three-Tier Media Cache Plugin (`"social.stickers"`).
#[derive(Debug, Clone)]
pub struct StickerPlugin {
    config: StickerEngineConfig,
}

impl Default for StickerPlugin {
    fn default() -> Self {
        Self::from_env()
    }
}

impl StickerPlugin {
    pub fn from_env() -> Self {
        Self {
            config: build_sticker_config_from_env(),
        }
    }

    pub fn new(config: StickerEngineConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &StickerEngineConfig {
        &self.config
    }
}

#[async_trait]
impl Plugin for StickerPlugin {
    fn id(&self) -> &'static str {
        "social.stickers"
    }

    async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
        let kernel = ctx
            .service::<KernelServices>()
            .ok_or_else(|| PluginError::InstallFailed {
                plugin: self.id(),
                message: "missing `KernelServices` in PluginContext".to_string(),
            })?;
        let engine = StickerEngine::new(
            self.config.clone(),
            Arc::clone(&kernel.memory),
            kernel.firewall.clone(),
            Arc::clone(&kernel.llm),
            kernel.embedding.clone(),
        )
        .with_telemetry(Some(Arc::clone(&kernel.telemetry)));
        ctx.provide_service(engine);
        Ok(())
    }
}

/// Zero-Trust Progressive-Disclosure MCP Plugin (`"social.mcp"`).
#[derive(Debug, Clone)]
pub struct McpPlugin {
    config_path: Option<PathBuf>,
    eager_sync: bool,
    strict_config: bool,
}

impl Default for McpPlugin {
    fn default() -> Self {
        Self::from_env()
    }
}

impl McpPlugin {
    /// Auto-discovers `JUST_MARTIN_MCP_CONFIG` or `config/mcp-servers.json` if present on disk.
    pub fn from_env() -> Self {
        let path = env_non_empty("JUST_MARTIN_MCP_CONFIG")
            .map(PathBuf::from)
            .or_else(|| {
                let p = PathBuf::from("config/mcp-servers.json");
                p.exists().then_some(p)
            });
        Self {
            config_path: path,
            eager_sync: true,
            strict_config: false,
        }
    }

    /// Loads MCP servers from an explicit JSON file path (failing installation if invalid).
    pub fn from_file(path: impl AsRef<Path>) -> Self {
        Self {
            config_path: Some(path.as_ref().to_path_buf()),
            eager_sync: true,
            strict_config: true,
        }
    }

    pub fn with_eager_sync(mut self, eager: bool) -> Self {
        self.eager_sync = eager;
        self
    }
}

#[async_trait]
impl Plugin for McpPlugin {
    fn id(&self) -> &'static str {
        "social.mcp"
    }

    async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
        let Some(ref path) = self.config_path else {
            return Ok(());
        };
        let kernel = ctx
            .service::<KernelServices>()
            .ok_or_else(|| PluginError::InstallFailed {
                plugin: self.id(),
                message: "missing `KernelServices` in PluginContext".to_string(),
            })?;

        match McpGateway::from_file(
            path,
            Arc::clone(&kernel.memory),
            kernel.firewall.clone(),
            kernel.embedding.clone(),
        ) {
            Ok(gw) => {
                ctx.provide_service(gw);
                let gw_arc = ctx
                    .service::<McpGateway>()
                    .expect("McpGateway was just provided");
                if self.eager_sync {
                    let gw_init = Arc::clone(&gw_arc);
                    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
                    ctx.effects()
                        .spawn_daemon("mcp.eager_sync", move |_cancel| async move {
                            let _ = gw_init.sync_servers(false).await;
                            let _ = tx.send(());
                        });
                    let _ = tokio::time::timeout(Duration::from_secs(2), rx).await;
                }
                tracing::info!(
                    path = %path.display(),
                    servers = ?gw_arc.server_ids(),
                    "installed McpPlugin"
                );
                Ok(())
            }
            Err(err) if self.strict_config => Err(PluginError::InstallFailed {
                plugin: self.id(),
                message: format!("{}: {err}", path.display()),
            }),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to load optional MCP config; continuing without MCP"
                );
                Ok(())
            }
        }
    }
}

type GuardClosure = Arc<dyn Fn(&ScopeCap, &str) -> AuditDecision + Send + Sync>;

struct ClosureAuditor {
    id: &'static str,
    func: GuardClosure,
}

#[async_trait]
impl OutboundAuditor for ClosureAuditor {
    fn id(&self) -> &'static str {
        self.id
    }

    async fn audit(&self, scope_cap: &ScopeCap, draft: &str) -> AuditDecision {
        (self.func)(scope_cap, draft)
    }
}

/// Lightweight plugin mounting a custom [`OutboundAuditor`] function onto the outbound defense chain.
pub struct OutboundGuardPlugin {
    id: &'static str,
    auditor: Arc<dyn OutboundAuditor>,
}

impl OutboundGuardPlugin {
    pub fn new<F>(id: &'static str, guard_fn: F) -> Self
    where
        F: Fn(&ScopeCap, &str) -> AuditDecision + Send + Sync + 'static,
    {
        Self {
            id,
            auditor: Arc::new(ClosureAuditor {
                id,
                func: Arc::new(guard_fn),
            }),
        }
    }
}

#[async_trait]
impl Plugin for OutboundGuardPlugin {
    fn id(&self) -> &'static str {
        self.id
    }

    async fn install(&self, ctx: &mut PluginContext<'_>) -> Result<(), PluginError> {
        ctx.register_outbound_auditor(Arc::clone(&self.auditor));
        Ok(())
    }
}
