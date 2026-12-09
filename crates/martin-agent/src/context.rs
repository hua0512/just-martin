//! Two-stage context engineering pipeline (`transform_context` → `convert_to_llm`).
//!
//! Keeps rich domain messages (carrying trust tiers, recall tombstones, artifact stubs, and
//! scoped memory metadata) intact during [`ContextTransform`] stages, lowering them to
//! canonical [`martin_ai::ModelMessage`]s (with [`martin_ai::CacheControl`] breakpoints) only
//! at the LLM boundary via [`LlmLowering`].

use async_trait::async_trait;
use martin_ai::{ModelMessage, SystemBlock};
use martin_kernel::ScopeCap;
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

/// Error returned during context transformation or lowering.
#[derive(Debug, Error)]
pub enum ContextError {
    #[error("context stage `{stage}` failed: {message}")]
    StageFailed {
        stage: &'static str,
        message: String,
    },
    #[error("context transformation cancelled")]
    Cancelled,
}

/// Mutable envelope passed through [`ContextTransform`] stages before [`LlmLowering`].
#[derive(Debug, Clone)]
pub struct ContextEnvelope<M> {
    pub scope_cap: ScopeCap,
    pub system_blocks: Vec<SystemBlock>,
    pub items: Vec<M>,
    pub annotations: HashMap<String, serde_json::Value>,
}

impl<M> ContextEnvelope<M> {
    pub fn new(scope_cap: ScopeCap, items: Vec<M>) -> Self {
        Self {
            scope_cap,
            system_blocks: Vec::new(),
            items,
            annotations: HashMap::new(),
        }
    }

    pub fn push_system_block(&mut self, block: SystemBlock) {
        if !block.text.trim().is_empty() {
            self.system_blocks.push(block);
        }
    }
}

/// Modular transformation stage (`transformContext` in `pi-agent-core`).
#[async_trait]
pub trait ContextTransform<M>: Send + Sync {
    fn name(&self) -> &'static str;

    async fn transform(
        &self,
        envelope: &mut ContextEnvelope<M>,
        cancel: &CancellationToken,
    ) -> Result<(), ContextError>;
}

/// Final lowering bridge (`convertToLlm` in `pi-agent-core`) mapping a transformed
/// [`ContextEnvelope<M>`] down to canonical [`ModelMessage`]s.
pub trait LlmLowering<M>: Send + Sync {
    fn convert_to_llm(
        &self,
        envelope: &ContextEnvelope<M>,
    ) -> Result<Vec<ModelMessage>, ContextError>;
}

/// Composable context pipeline combining ordered [`ContextTransform`] stages with [`LlmLowering`].
pub struct ContextPipeline<M> {
    stages: Vec<Arc<dyn ContextTransform<M>>>,
    lowering: Arc<dyn LlmLowering<M>>,
}

impl<M> ContextPipeline<M> {
    pub fn new(lowering: Arc<dyn LlmLowering<M>>) -> Self {
        Self {
            stages: Vec::new(),
            lowering,
        }
    }

    pub fn with_stage(mut self, stage: Arc<dyn ContextTransform<M>>) -> Self {
        self.stages.push(stage);
        self
    }

    pub fn add_stage(&mut self, stage: Arc<dyn ContextTransform<M>>) {
        self.stages.push(stage);
    }

    /// Runs all [`ContextTransform`] stages sequentially and lowers the result to [`ModelMessage`]s.
    pub async fn build_messages(
        &self,
        mut envelope: ContextEnvelope<M>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelMessage>, ContextError> {
        for stage in &self.stages {
            if cancel.is_cancelled() {
                return Err(ContextError::Cancelled);
            }
            stage.transform(&mut envelope, cancel).await?;
        }
        self.lowering.convert_to_llm(&envelope)
    }
}

/// Passthrough lowering when `M` is already [`ModelMessage`].
pub struct IdentityModelLowering;

impl LlmLowering<ModelMessage> for IdentityModelLowering {
    fn convert_to_llm(
        &self,
        envelope: &ContextEnvelope<ModelMessage>,
    ) -> Result<Vec<ModelMessage>, ContextError> {
        let mut out = Vec::with_capacity(envelope.items.len() + 1);
        if !envelope.system_blocks.is_empty() {
            out.push(ModelMessage::system_blocks(envelope.system_blocks.clone()));
        }
        out.extend(envelope.items.iter().cloned());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use martin_ai::CacheControl;
    use martin_kernel::{ActiveScope, ScopeAuthority, TrustTier};

    struct ZoneInjector;

    #[async_trait]
    impl ContextTransform<ModelMessage> for ZoneInjector {
        fn name(&self) -> &'static str {
            "zone_injector"
        }

        async fn transform(
            &self,
            envelope: &mut ContextEnvelope<ModelMessage>,
            _cancel: &CancellationToken,
        ) -> Result<(), ContextError> {
            envelope.push_system_block(SystemBlock::cached("Zone 1 Persona"));
            envelope.push_system_block(SystemBlock::cached("Zone 2 Index"));
            Ok(())
        }
    }

    #[tokio::test]
    async fn transforms_and_lowers_with_cache_breakpoints() {
        let auth = ScopeAuthority::default();
        let scope = ActiveScope::group("telegram", "g1").unwrap();
        let cap = auth.authorize(scope, "u1", TrustTier::Member);

        let pipeline = ContextPipeline::new(Arc::new(IdentityModelLowering))
            .with_stage(Arc::new(ZoneInjector));

        let env = ContextEnvelope::new(cap, vec![ModelMessage::user_text("hello")]);
        let msgs = pipeline
            .build_messages(env, &CancellationToken::new())
            .await
            .unwrap();

        assert_eq!(msgs.len(), 2);
        match &msgs[0] {
            ModelMessage::System { blocks } => {
                assert_eq!(blocks.len(), 2);
                assert_eq!(blocks[0].cache_control, Some(CacheControl::Ephemeral));
            }
            _ => panic!("expected system message"),
        }
    }
}
