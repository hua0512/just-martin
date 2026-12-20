//! Declarative multi-model capability router (`RoleLlmRouter`).
//!
//! Routes each `LlmTier` / `ModelRole` (`Fast`, `FastTools`, `Strong`, `Vision`, `Dreaming`)
//! through an ordered `primary -> fallbackChain` of heterogeneous `LlmSeam` backends
//! (OpenAI-compatible, Anthropic Messages API, custom relays/gateways, local vLLM/Ollama)
//! with automatic failover on transient provider/rate-limit/timeout errors — while refusing
//! to replay a tool loop from step 0 once a side-effecting tool (such as `schedule_reminder`)
//! has already committed.

use crate::config::ModelPricingConfig;
use crate::core::seams::{
    GenerateTextInput, GenerateTextOutput, LlmSeam, SeamError, ToolLoopInput, ToolLoopOutput,
};
use crate::core::types::LlmTier;
use crate::telemetry::{LlmUsageRecord, TelemetrySink, current_call_attribution};
use async_trait::async_trait;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[derive(Clone)]
pub struct RoleBackend {
    pub profile_id: String,
    pub model_label: String,
    pub llm: Arc<dyn LlmSeam>,
    pub max_output_tokens: Option<u32>,
    pub max_tool_steps: Option<usize>,
    pub pricing: Option<ModelPricingConfig>,
}

impl RoleBackend {
    pub fn new(
        profile_id: impl Into<String>,
        model_label: impl Into<String>,
        llm: Arc<dyn LlmSeam>,
    ) -> Self {
        Self {
            profile_id: profile_id.into(),
            model_label: model_label.into(),
            llm,
            max_output_tokens: None,
            max_tool_steps: None,
            pricing: None,
        }
    }

    pub fn with_limits(
        mut self,
        max_output_tokens: Option<u32>,
        max_tool_steps: Option<usize>,
    ) -> Self {
        self.max_output_tokens = max_output_tokens;
        self.max_tool_steps = max_tool_steps;
        self
    }

    pub fn with_pricing(mut self, pricing: Option<ModelPricingConfig>) -> Self {
        self.pricing = pricing;
        self
    }
}

/// Capability-aware multi-provider `LlmSeam` router.
///
/// Each `LlmTier` resolves its own configured `primary + fallbackChain` first; if a role has no
/// explicit chain configured, it falls back across compatible roles (`tier.fallback_roles()`)
/// while deduplicating by `profile_id` so the same failing backend is never retried twice.
pub struct RoleLlmRouter {
    role_chains: RwLock<HashMap<LlmTier, Vec<RoleBackend>>>,
    all_profiles: RwLock<HashMap<String, RoleBackend>>,
    fallback_llm: Option<Arc<dyn LlmSeam>>,
    telemetry: Mutex<Option<Arc<TelemetrySink>>>,
}

impl RoleLlmRouter {
    pub fn new(role_chains: HashMap<LlmTier, Vec<RoleBackend>>) -> Self {
        let mut all_profiles = HashMap::new();
        for chain in role_chains.values() {
            for b in chain {
                all_profiles
                    .entry(b.profile_id.clone())
                    .or_insert_with(|| b.clone());
            }
        }
        Self {
            role_chains: RwLock::new(role_chains),
            all_profiles: RwLock::new(all_profiles),
            fallback_llm: None,
            telemetry: Mutex::new(None),
        }
    }

    pub fn with_fallback_llm(mut self, fallback: Arc<dyn LlmSeam>) -> Self {
        self.fallback_llm = Some(fallback);
        self
    }

    pub fn with_profile_catalog(self, catalog: HashMap<String, RoleBackend>) -> Self {
        {
            let mut map = self.all_profiles.write().unwrap_or_else(|e| e.into_inner());
            for (k, v) in catalog {
                map.insert(k, v);
            }
        }
        self
    }

    /// Atomically replaces active role chains (used by SIGHUP / WebUI hot-reload & 1-Key Setup Wizard).
    pub fn swap_role_chains(
        &self,
        new_chains: HashMap<LlmTier, Vec<RoleBackend>>,
        extra_catalog: HashMap<String, RoleBackend>,
    ) {
        let mut catalog = extra_catalog;
        for chain in new_chains.values() {
            for b in chain {
                catalog
                    .entry(b.profile_id.clone())
                    .or_insert_with(|| b.clone());
            }
        }
        *self.role_chains.write().unwrap_or_else(|e| e.into_inner()) = new_chains;
        *self.all_profiles.write().unwrap_or_else(|e| e.into_inner()) = catalog;
    }

    /// Switches `tier`'s primary profile to a known configured `profile_id` (used by `/model <role> <profile>`).
    pub fn switch_role_primary(&self, tier: LlmTier, profile_id: &str) -> Result<String, String> {
        let target = {
            let catalog = self.all_profiles.read().unwrap_or_else(|e| e.into_inner());
            catalog.get(profile_id).cloned()
        }
        .ok_or_else(|| format!("unknown configured profile `{profile_id}`"))?;

        let label = format!("{}({})", target.profile_id, target.model_label);
        let mut chains = self.role_chains.write().unwrap_or_else(|e| e.into_inner());
        let entry = chains.entry(tier).or_default();
        entry.retain(|b| b.profile_id != target.profile_id);
        entry.insert(0, target);
        Ok(label)
    }

    /// Lists all known configured profile IDs available for hot-switching.
    pub fn known_profile_ids(&self) -> Vec<String> {
        let catalog = self.all_profiles.read().unwrap_or_else(|e| e.into_inner());
        let mut ids: Vec<String> = catalog.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn from_tiers(fast: RoleBackend, strong: RoleBackend, vision: RoleBackend) -> Self {
        let mut map = HashMap::new();
        map.insert(LlmTier::Fast, vec![fast.clone()]);
        map.insert(LlmTier::FastTools, vec![strong.clone(), fast.clone()]);
        map.insert(LlmTier::Strong, vec![strong.clone()]);
        map.insert(LlmTier::Vision, vec![vision]);
        map.insert(LlmTier::Dreaming, vec![strong, fast]);
        Self::new(map)
    }

    pub fn attach_telemetry(&self, sink: Arc<TelemetrySink>) {
        *self.telemetry.lock().unwrap_or_else(|e| e.into_inner()) = Some(sink);
    }

    pub fn telemetry(&self) -> Option<Arc<TelemetrySink>> {
        self.telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn active_role_chains(&self) -> Vec<(String, Vec<(String, String)>)> {
        let ordered = [
            LlmTier::Fast,
            LlmTier::FastTools,
            LlmTier::Strong,
            LlmTier::Vision,
            LlmTier::Dreaming,
        ];
        let mut out = Vec::new();
        for role in ordered {
            let chain = self.candidates_for(role);
            if chain.is_empty() {
                continue;
            }
            let items = chain
                .into_iter()
                .map(|b| (b.profile_id, b.model_label))
                .collect();
            out.push((role.as_str().to_string(), items));
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.role_chains
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .all(Vec::is_empty)
    }

    /// Returns the first active backend that will handle `tier` (used to pull active `maxOutputTokens`
    /// and `maxToolSteps` instead of inspecting an unconfigured primary profile).
    pub fn active_primary_for(&self, tier: LlmTier) -> Option<RoleBackend> {
        self.candidates_for(tier).into_iter().next()
    }

    /// Returns the resolved primary `profile_id` for `tier` (used for per-profile Zone 3 cache epochs).
    pub fn active_profile_id_for(&self, tier: LlmTier) -> Option<String> {
        self.active_primary_for(tier).map(|b| b.profile_id)
    }

    /// Returns a concise human-readable summary of active role -> profile(model) chains for startup logs.
    pub fn describe_roles(&self) -> String {
        let ordered = [
            LlmTier::Fast,
            LlmTier::FastTools,
            LlmTier::Strong,
            LlmTier::Vision,
            LlmTier::Dreaming,
        ];
        let mut parts = Vec::new();
        for role in ordered {
            let chain = self.candidates_for(role);
            if chain.is_empty() {
                continue;
            }
            let labels: Vec<String> = chain
                .iter()
                .map(|b| format!("{}({})", b.profile_id, b.model_label))
                .collect();
            parts.push(format!("{}={}", role.as_str(), labels.join("->")));
        }
        parts.join(", ")
    }

    fn candidates_for(&self, tier: LlmTier) -> Vec<RoleBackend> {
        let chains = self.role_chains.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        if let Some(primary_chain) = chains.get(&tier) {
            for b in primary_chain {
                if seen.insert(b.profile_id.clone()) {
                    out.push(b.clone());
                }
            }
        }
        // Only pull cross-role fallbacks if the role has NO dedicated chain configured;
        // for `Vision`, cross-role fallback stops at `Strong` (never silently dropping media to text-only `Fast`,
        // letting `SocialEngine::generate_voice_reply` explicitly retry text-only instead).
        if out.is_empty() {
            for &fb_role in tier.fallback_roles() {
                if let Some(fb_chain) = chains.get(&fb_role) {
                    for b in fb_chain {
                        if seen.insert(b.profile_id.clone()) {
                            out.push(b.clone());
                        }
                    }
                }
            }
        }
        out
    }
}

#[async_trait]
impl LlmSeam for RoleLlmRouter {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let candidates = self.candidates_for(input.tier);
        if candidates.is_empty() {
            if let Some(ref fb) = self.fallback_llm {
                return fb.generate_text(input).await;
            }
            return Err(SeamError::Llm(format!(
                "no LLM backend configured for role `{}`",
                input.tier.as_str()
            )));
        }

        let sink = self.telemetry();
        let attr = current_call_attribution();
        let mut last_err: Option<SeamError> = None;
        for (idx, backend) in candidates.iter().enumerate() {
            if input.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
            let started = Instant::now();
            match backend.llm.generate_text(input.clone()).await {
                Ok(out) => {
                    if let Some(ref s) = sink {
                        s.record(LlmUsageRecord::build(
                            now_epoch_ms(),
                            attr.clone(),
                            input.tier.as_str(),
                            &backend.profile_id,
                            &backend.model_label,
                            out.usage.input_tokens,
                            out.usage.cached_tokens,
                            0,
                            out.usage.output_tokens,
                            started.elapsed().as_millis() as u64,
                            backend.pricing.as_ref(),
                            "ok",
                        ));
                    }
                    return Ok(out);
                }
                Err(SeamError::Cancelled) => {
                    if let Some(ref s) = sink {
                        s.record(LlmUsageRecord::build(
                            now_epoch_ms(),
                            attr.clone(),
                            input.tier.as_str(),
                            &backend.profile_id,
                            &backend.model_label,
                            0,
                            0,
                            0,
                            0,
                            started.elapsed().as_millis() as u64,
                            backend.pricing.as_ref(),
                            "cancelled",
                        ));
                    }
                    return Err(SeamError::Cancelled);
                }
                Err(err) => {
                    if let Some(ref s) = sink {
                        s.record(LlmUsageRecord::build(
                            now_epoch_ms(),
                            attr.clone(),
                            input.tier.as_str(),
                            &backend.profile_id,
                            &backend.model_label,
                            0,
                            0,
                            0,
                            0,
                            started.elapsed().as_millis() as u64,
                            backend.pricing.as_ref(),
                            "error",
                        ));
                    }
                    if idx + 1 < candidates.len() {
                        tracing::warn!(
                            role = input.tier.as_str(),
                            failed_profile = %backend.profile_id,
                            next_profile = %candidates[idx + 1].profile_id,
                            error = %err,
                            "LLM backend failed; failing over to next profile in role chain"
                        );
                    }
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| SeamError::Llm("all role backends failed".to_string())))
    }

    async fn stream_text(
        &self,
        input: GenerateTextInput,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<GenerateTextOutput, SeamError> {
        let candidates = self.candidates_for(input.tier);
        let Some(first) = candidates.into_iter().next() else {
            if let Some(ref fb) = self.fallback_llm {
                return fb.stream_text(input, delta_tx).await;
            }
            return Err(SeamError::Llm(format!(
                "no LLM backend configured for role `{}`",
                input.tier.as_str()
            )));
        };
        let sink = self.telemetry();
        let attr = current_call_attribution();
        let started = Instant::now();
        let res = first.llm.stream_text(input.clone(), delta_tx).await;
        if let Some(ref s) = sink {
            match &res {
                Ok(out) => s.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    input.tier.as_str(),
                    &first.profile_id,
                    &first.model_label,
                    out.usage.input_tokens,
                    out.usage.cached_tokens,
                    0,
                    out.usage.output_tokens,
                    started.elapsed().as_millis() as u64,
                    first.pricing.as_ref(),
                    "ok",
                )),
                Err(SeamError::Cancelled) => s.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    input.tier.as_str(),
                    &first.profile_id,
                    &first.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    first.pricing.as_ref(),
                    "cancelled",
                )),
                Err(_) => s.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    input.tier.as_str(),
                    &first.profile_id,
                    &first.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    first.pricing.as_ref(),
                    "error",
                )),
            }
        }
        res
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        let candidates = self.candidates_for(input.tier);
        if candidates.is_empty() {
            if let Some(ref fb) = self.fallback_llm {
                return fb.run_tool_loop(input).await;
            }
            return Err(SeamError::Llm(format!(
                "no tool-loop LLM backend configured for role `{}`",
                input.tier.as_str()
            )));
        }

        let sink = self.telemetry();
        let attr = current_call_attribution();
        let mut last_err: Option<SeamError> = None;
        for (idx, backend) in candidates.iter().enumerate() {
            if input.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
            let started = Instant::now();
            match backend.llm.run_tool_loop(input.clone()).await {
                Ok(out) => {
                    if let Some(ref s) = sink {
                        s.record(LlmUsageRecord::build(
                            now_epoch_ms(),
                            attr.clone(),
                            input.tier.as_str(),
                            &backend.profile_id,
                            &backend.model_label,
                            out.usage.input_tokens,
                            out.usage.cached_tokens,
                            0,
                            out.usage.output_tokens,
                            started.elapsed().as_millis() as u64,
                            backend.pricing.as_ref(),
                            "ok",
                        ));
                    }
                    return Ok(out);
                }
                Err(SeamError::Cancelled) => {
                    if let Some(ref s) = sink {
                        s.record(LlmUsageRecord::build(
                            now_epoch_ms(),
                            attr.clone(),
                            input.tier.as_str(),
                            &backend.profile_id,
                            &backend.model_label,
                            0,
                            0,
                            0,
                            0,
                            started.elapsed().as_millis() as u64,
                            backend.pricing.as_ref(),
                            "cancelled",
                        ));
                    }
                    return Err(SeamError::Cancelled);
                }
                Err(err) => {
                    if let Some(ref s) = sink {
                        s.record(LlmUsageRecord::build(
                            now_epoch_ms(),
                            attr.clone(),
                            input.tier.as_str(),
                            &backend.profile_id,
                            &backend.model_label,
                            0,
                            0,
                            0,
                            0,
                            started.elapsed().as_millis() as u64,
                            backend.pricing.as_ref(),
                            "error",
                        ));
                    }
                    // Never replay a tool loop from step 0 on a fallback backend once a mutating
                    // tool (e.g. `schedule_reminder`) has already committed side effects!
                    if input.executor.has_committed_side_effects() {
                        tracing::warn!(
                            role = input.tier.as_str(),
                            failed_profile = %backend.profile_id,
                            error = %err,
                            "tool-loop failed after mutating tool committed; aborting failover to prevent duplicate side effects or split-brain"
                        );
                        return Err(err);
                    }
                    if idx + 1 < candidates.len() {
                        tracing::warn!(
                            role = input.tier.as_str(),
                            failed_profile = %backend.profile_id,
                            next_profile = %candidates[idx + 1].profile_id,
                            error = %err,
                            "tool-loop LLM backend failed before side effects; failing over to next profile"
                        );
                    }
                    last_err = Some(err);
                }
            }
        }
        Err(last_err
            .unwrap_or_else(|| SeamError::Llm("all tool-loop role backends failed".to_string())))
    }
}

/// Lightweight metering wrapper for harnesses constructed without a [`RoleLlmRouter`]
/// (e.g. `offline_mock()`, custom `ChatModel` adapters, or test seams).
pub struct MeteredLlmWrapper {
    inner: Arc<dyn LlmSeam>,
    profile_id: String,
    model_label: String,
    pricing: Option<ModelPricingConfig>,
    telemetry: Arc<TelemetrySink>,
}

impl MeteredLlmWrapper {
    pub fn new(
        inner: Arc<dyn LlmSeam>,
        profile_id: impl Into<String>,
        model_label: impl Into<String>,
        pricing: Option<ModelPricingConfig>,
        telemetry: Arc<TelemetrySink>,
    ) -> Self {
        Self {
            inner,
            profile_id: profile_id.into(),
            model_label: model_label.into(),
            pricing,
            telemetry,
        }
    }
}

#[async_trait]
impl LlmSeam for MeteredLlmWrapper {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        let tier = input.tier;
        let attr = current_call_attribution();
        let started = Instant::now();
        match self.inner.generate_text(input).await {
            Ok(out) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    out.usage.input_tokens,
                    out.usage.cached_tokens,
                    0,
                    out.usage.output_tokens,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "ok",
                ));
                Ok(out)
            }
            Err(SeamError::Cancelled) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "cancelled",
                ));
                Err(SeamError::Cancelled)
            }
            Err(err) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "error",
                ));
                Err(err)
            }
        }
    }

    async fn stream_text(
        &self,
        input: GenerateTextInput,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<GenerateTextOutput, SeamError> {
        let tier = input.tier;
        let attr = current_call_attribution();
        let started = Instant::now();
        match self.inner.stream_text(input, delta_tx).await {
            Ok(out) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    out.usage.input_tokens,
                    out.usage.cached_tokens,
                    0,
                    out.usage.output_tokens,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "ok",
                ));
                Ok(out)
            }
            Err(SeamError::Cancelled) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "cancelled",
                ));
                Err(SeamError::Cancelled)
            }
            Err(err) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "error",
                ));
                Err(err)
            }
        }
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        let tier = input.tier;
        let attr = current_call_attribution();
        let started = Instant::now();
        match self.inner.run_tool_loop(input).await {
            Ok(out) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    out.usage.input_tokens,
                    out.usage.cached_tokens,
                    0,
                    out.usage.output_tokens,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "ok",
                ));
                Ok(out)
            }
            Err(SeamError::Cancelled) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "cancelled",
                ));
                Err(SeamError::Cancelled)
            }
            Err(err) => {
                self.telemetry.record(LlmUsageRecord::build(
                    now_epoch_ms(),
                    attr,
                    tier.as_str(),
                    &self.profile_id,
                    &self.model_label,
                    0,
                    0,
                    0,
                    0,
                    started.elapsed().as_millis() as u64,
                    self.pricing.as_ref(),
                    "error",
                ));
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::seams::{SearchDepth, ToolCallContext, ToolExecutor, ToolSpec};
    use crate::core::types::{ActiveScope, FourZonePrompt, TokenUsage, TrustTier};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio_util::sync::CancellationToken;

    struct StubLlm {
        label: &'static str,
        fail: bool,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl LlmSeam for StubLlm {
        async fn generate_text(
            &self,
            _input: GenerateTextInput,
        ) -> Result<GenerateTextOutput, SeamError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(SeamError::Llm(format!("{} unavailable", self.label)))
            } else {
                Ok(GenerateTextOutput {
                    text: self.label.to_string(),
                    usage: TokenUsage::default(),
                })
            }
        }

        async fn run_tool_loop(&self, _input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(SeamError::Llm(format!("{} tool failed", self.label)))
            } else {
                Ok(ToolLoopOutput {
                    text: format!("tool:{}", self.label),
                    steps_used: 1,
                    tools_called: vec![],
                    usage: TokenUsage::default(),
                    final_taint: martin_kernel::TaintFlags::CLEAN,
                    pending_approval: None,
                })
            }
        }
    }

    struct EmptyTools;
    #[async_trait]
    impl ToolExecutor for EmptyTools {
        fn definitions(&self, _effective_tier: TrustTier) -> Vec<ToolSpec> {
            vec![]
        }
        async fn execute(
            &self,
            _tool_name: &str,
            _arguments: serde_json::Value,
            _ctx: &ToolCallContext,
            _cancel: CancellationToken,
        ) -> Result<String, String> {
            Ok(String::new())
        }
    }

    fn dummy_prompt() -> FourZonePrompt {
        FourZonePrompt {
            static_prefix: "sys".into(),
            low_freq_memory_block: String::new(),
            transcript_turns: vec![],
            transient_tail: String::new(),
        }
    }

    #[tokio::test]
    async fn role_router_dispatches_per_role_and_fails_over_within_chain() {
        let c_fast = Arc::new(AtomicUsize::new(0));
        let c_tools_bad = Arc::new(AtomicUsize::new(0));
        let c_tools_ok = Arc::new(AtomicUsize::new(0));
        let c_strong = Arc::new(AtomicUsize::new(0));
        let c_dream = Arc::new(AtomicUsize::new(0));

        let mut chains = HashMap::new();
        chains.insert(
            LlmTier::Fast,
            vec![RoleBackend::new(
                "chat-fast",
                "deepseek-flash",
                Arc::new(StubLlm {
                    label: "fast",
                    fail: false,
                    calls: Arc::clone(&c_fast),
                }),
            )],
        );
        chains.insert(
            LlmTier::FastTools,
            vec![
                RoleBackend::new(
                    "tools-bad",
                    "gemini-3.8-flash",
                    Arc::new(StubLlm {
                        label: "tools-bad",
                        fail: true,
                        calls: Arc::clone(&c_tools_bad),
                    }),
                ),
                RoleBackend::new(
                    "tools-ok",
                    "claude-haiku-5-5",
                    Arc::new(StubLlm {
                        label: "tools-ok",
                        fail: false,
                        calls: Arc::clone(&c_tools_ok),
                    }),
                ),
            ],
        );
        chains.insert(
            LlmTier::Strong,
            vec![RoleBackend::new(
                "agent-strong",
                "claude-sonnet-5-5",
                Arc::new(StubLlm {
                    label: "strong",
                    fail: false,
                    calls: Arc::clone(&c_strong),
                }),
            )],
        );
        chains.insert(
            LlmTier::Dreaming,
            vec![RoleBackend::new(
                "dream-batch",
                "deepseek-flash",
                Arc::new(StubLlm {
                    label: "dream",
                    fail: false,
                    calls: Arc::clone(&c_dream),
                }),
            )],
        );

        let router = RoleLlmRouter::new(chains);
        assert!(
            router
                .describe_roles()
                .contains("voice_fast=chat-fast(deepseek-flash)")
        );

        // 1. VoiceFast hits `chat-fast`
        let out = router
            .generate_text(GenerateTextInput {
                tier: LlmTier::Fast,
                prompt: dummy_prompt(),
                max_tokens: 64,
                media: vec![],
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(out.text, "fast");

        // 2. Dreaming hits dedicated `dream-batch`
        let d_out = router
            .generate_text(GenerateTextInput {
                tier: LlmTier::Dreaming,
                prompt: dummy_prompt(),
                max_tokens: 64,
                media: vec![],
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(d_out.text, "dream");

        // 3. FastTools tool loop fails primary (`tools-bad`) BEFORE side effects -> fails over to `tools-ok`
        let t_out = router
            .run_tool_loop(ToolLoopInput {
                tier: LlmTier::FastTools,
                active_scope: ActiveScope::group("qq", "100").unwrap(),
                channel_id: "100".into(),
                trigger_event_id: "e1".into(),
                source_event_ids: vec!["e1".into()],
                requester_id: "u1".into(),
                effective_tier: TrustTier::Member,
                search_depth: SearchDepth::Basic,
                system_prompt: "sys".into(),
                goal: "remind me".into(),
                initial_messages: None,
                media: vec![],
                max_steps: 2,
                max_tokens: 128,
                executor: Arc::new(EmptyTools),
                controller: None,
                initial_taint: martin_kernel::TaintFlags::CLEAN,
                sink_envelope: martin_kernel::SinkEnvelope::empty(),
                scope_cap: None,
                resume_state: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(t_out.text, "tool:tools-ok");
        assert_eq!(c_tools_bad.load(Ordering::SeqCst), 1);
        assert_eq!(c_tools_ok.load(Ordering::SeqCst), 1);

        // 4. Unconfigured Vision role falls back to Strong (never text-only Fast)
        let v_out = router
            .generate_text(GenerateTextInput {
                tier: LlmTier::Vision,
                prompt: dummy_prompt(),
                max_tokens: 64,
                media: vec![],
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(v_out.text, "strong");
        assert_eq!(c_strong.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn role_router_blocks_tool_loop_failover_after_mutating_side_effect_commits() {
        struct SideEffectTool {
            committed: AtomicBool,
        }
        #[async_trait]
        impl ToolExecutor for SideEffectTool {
            fn definitions(&self, _effective_tier: TrustTier) -> Vec<ToolSpec> {
                vec![]
            }
            async fn execute(
                &self,
                _tool_name: &str,
                _arguments: serde_json::Value,
                _ctx: &ToolCallContext,
                _cancel: CancellationToken,
            ) -> Result<String, String> {
                self.committed.store(true, Ordering::SeqCst);
                Ok("committed".into())
            }
            fn has_committed_side_effects(&self) -> bool {
                self.committed.load(Ordering::SeqCst)
            }
        }

        struct CommitThenFailLlm;
        #[async_trait]
        impl LlmSeam for CommitThenFailLlm {
            async fn generate_text(
                &self,
                _input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                unreachable!()
            }
            async fn run_tool_loop(
                &self,
                input: ToolLoopInput,
            ) -> Result<ToolLoopOutput, SeamError> {
                let ctx = ToolCallContext {
                    active_scope: input.active_scope,
                    channel_id: input.channel_id,
                    trigger_event_id: input.trigger_event_id,
                    source_event_ids: input.source_event_ids,
                    requester_id: input.requester_id,
                    effective_tier: input.effective_tier,
                    search_depth: input.search_depth,
                };
                let _ = input
                    .executor
                    .execute(
                        "schedule_reminder",
                        serde_json::json!({}),
                        &ctx,
                        input.cancel,
                    )
                    .await;
                Err(SeamError::Llm("HTTP 503 after step 0 commit".into()))
            }
        }

        let fallback_calls = Arc::new(AtomicUsize::new(0));
        let mut chains = HashMap::new();
        chains.insert(
            LlmTier::FastTools,
            vec![
                RoleBackend::new("primary-mut", "m1", Arc::new(CommitThenFailLlm)),
                RoleBackend::new(
                    "backup",
                    "m2",
                    Arc::new(StubLlm {
                        label: "backup",
                        fail: false,
                        calls: Arc::clone(&fallback_calls),
                    }),
                ),
            ],
        );
        let router = RoleLlmRouter::new(chains);
        let res = router
            .run_tool_loop(ToolLoopInput {
                tier: LlmTier::FastTools,
                active_scope: ActiveScope::group("qq", "100").unwrap(),
                channel_id: "100".into(),
                trigger_event_id: "e1".into(),
                source_event_ids: vec!["e1".into()],
                requester_id: "u1".into(),
                effective_tier: TrustTier::Member,
                search_depth: SearchDepth::Basic,
                system_prompt: "sys".into(),
                goal: "remind me".into(),
                initial_messages: None,
                media: vec![],
                max_steps: 2,
                max_tokens: 128,
                executor: Arc::new(SideEffectTool {
                    committed: AtomicBool::new(false),
                }),
                controller: None,
                initial_taint: martin_kernel::TaintFlags::CLEAN,
                sink_envelope: martin_kernel::SinkEnvelope::empty(),
                scope_cap: None,
                resume_state: None,
                cancel: CancellationToken::new(),
            })
            .await;

        assert!(
            res.is_err(),
            "must abort instead of replaying committed tool loop"
        );
        assert_eq!(
            fallback_calls.load(Ordering::SeqCst),
            0,
            "fallback backend must NOT be invoked after a mutating tool already committed"
        );
    }
}
