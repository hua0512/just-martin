//! Capability-role multi-provider [`ModelRouter`] with automatic failover.

use crate::model::{AiError, ChatModel, ChatRequest, ChatResponse};
use crate::stream::ModelStream;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Logical capability tier requested by an agent turn or background job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityRole {
    Fast,
    FastTools,
    Strong,
    Vision,
    Dreaming,
}

impl CapabilityRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::FastTools => "fast_tools",
            Self::Strong => "strong",
            Self::Vision => "vision",
            Self::Dreaming => "dreaming",
        }
    }

    /// Compatible fallback roles when a secondary tier is not explicitly configured.
    pub fn fallback_roles(&self) -> &'static [CapabilityRole] {
        match self {
            Self::Fast => &[Self::FastTools, Self::Strong],
            Self::FastTools => &[Self::Strong, Self::Fast],
            Self::Strong => &[Self::FastTools, Self::Fast],
            Self::Vision => &[Self::Strong, Self::Fast],
            Self::Dreaming => &[Self::Strong, Self::Fast],
        }
    }
}

/// One registered model profile inside a [`ModelRouter`].
#[derive(Clone)]
pub struct ModelRouteEntry {
    pub profile_id: String,
    pub model: Arc<dyn ChatModel>,
    pub max_output_tokens: Option<u32>,
    pub max_tool_steps: Option<usize>,
}

impl ModelRouteEntry {
    pub fn new(profile_id: impl Into<String>, model: Arc<dyn ChatModel>) -> Self {
        Self {
            profile_id: profile_id.into(),
            model,
            max_output_tokens: None,
            max_tool_steps: None,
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
}

/// Declarative multi-provider [`ChatModel`] router keyed by [`CapabilityRole`].
#[derive(Clone, Default)]
pub struct ModelRouter {
    chains: HashMap<CapabilityRole, Vec<ModelRouteEntry>>,
}

impl ModelRouter {
    pub fn new(chains: HashMap<CapabilityRole, Vec<ModelRouteEntry>>) -> Self {
        Self { chains }
    }

    /// Convenience constructor registering a single [`ChatModel`] across all capability roles.
    pub fn uniform(profile_id: impl Into<String>, model: Arc<dyn ChatModel>) -> Self {
        let entry = ModelRouteEntry::new(profile_id, model);
        let mut chains = HashMap::new();
        chains.insert(CapabilityRole::Fast, vec![entry.clone()]);
        chains.insert(CapabilityRole::FastTools, vec![entry.clone()]);
        chains.insert(CapabilityRole::Strong, vec![entry.clone()]);
        chains.insert(CapabilityRole::Vision, vec![entry.clone()]);
        chains.insert(CapabilityRole::Dreaming, vec![entry]);
        Self { chains }
    }

    pub fn with_role(
        mut self,
        role: CapabilityRole,
        entries: impl IntoIterator<Item = ModelRouteEntry>,
    ) -> Self {
        self.chains.insert(role, entries.into_iter().collect());
        self
    }

    pub fn is_empty(&self) -> bool {
        self.chains.values().all(Vec::is_empty)
    }

    /// Ordered, profile-deduplicated candidate backends for `role`.
    pub fn candidates_for(&self, role: CapabilityRole) -> Vec<&ModelRouteEntry> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        if let Some(primary) = self.chains.get(&role) {
            for entry in primary {
                if seen.insert(entry.profile_id.as_str()) {
                    out.push(entry);
                }
            }
        }
        for fb_role in role.fallback_roles() {
            if let Some(chain) = self.chains.get(fb_role) {
                for entry in chain {
                    if seen.insert(entry.profile_id.as_str()) {
                        out.push(entry);
                    }
                }
            }
        }
        out
    }

    pub fn primary_for(&self, role: CapabilityRole) -> Option<&ModelRouteEntry> {
        self.candidates_for(role).into_iter().next()
    }

    /// Executes [`ChatModel::complete`] with automatic failover across the role's candidate chain.
    pub async fn complete_for_role(
        &self,
        role: CapabilityRole,
        req: ChatRequest,
    ) -> Result<ChatResponse, AiError> {
        let candidates = self.candidates_for(role);
        if candidates.is_empty() {
            return Err(AiError::Provider {
                provider: "router".to_string(),
                status: None,
                message: format!("no model configured for role `{}`", role.as_str()),
            });
        }

        let mut last_err = None;
        for entry in candidates {
            let mut attempt_req = req.clone();
            if let Some(cap) = entry.max_output_tokens {
                attempt_req.max_tokens = attempt_req.max_tokens.min(cap);
            }
            match entry.model.complete(attempt_req).await {
                Ok(resp) => return Ok(resp),
                Err(err) if !err.is_retriable() => return Err(err),
                Err(err) => {
                    tracing::warn!(
                        role = role.as_str(),
                        profile = %entry.profile_id,
                        error = %err,
                        "model candidate failed; trying next fallback"
                    );
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap())
    }

    /// Executes [`ChatModel::stream`] with automatic connection-time failover across candidates.
    pub async fn stream_for_role(
        &self,
        role: CapabilityRole,
        req: ChatRequest,
    ) -> Result<ModelStream, AiError> {
        let candidates = self.candidates_for(role);
        if candidates.is_empty() {
            return Err(AiError::Provider {
                provider: "router".to_string(),
                status: None,
                message: format!("no model configured for role `{}`", role.as_str()),
            });
        }

        let mut last_err = None;
        for entry in candidates {
            let mut attempt_req = req.clone();
            if let Some(cap) = entry.max_output_tokens {
                attempt_req.max_tokens = attempt_req.max_tokens.min(cap);
            }
            match entry.model.stream(attempt_req).await {
                Ok(stream) => return Ok(stream),
                Err(err) if !err.is_retriable() => return Err(err),
                Err(err) => {
                    tracing::warn!(
                        role = role.as_str(),
                        profile = %entry.profile_id,
                        error = %err,
                        "model stream candidate failed; trying next fallback"
                    );
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MockChatModel;

    #[tokio::test]
    async fn fails_over_when_primary_rate_limits() {
        let failing = Arc::new(MockChatModel::from_fn("gpt-primary", |_| {
            Err(AiError::RateLimit {
                provider: "primary".to_string(),
                message: "429".to_string(),
            })
        }));
        let backup = Arc::new(MockChatModel::from_responses(
            "claude-backup",
            [ChatResponse::from_text("claude-backup", "recovered!")],
        ));

        let router = ModelRouter::default().with_role(
            CapabilityRole::Fast,
            [
                ModelRouteEntry::new("p1", failing),
                ModelRouteEntry::new("p2", backup),
            ],
        );

        let resp = router
            .complete_for_role(
                CapabilityRole::Fast,
                ChatRequest::new(vec![crate::ModelMessage::user_text("ping")], 64),
            )
            .await
            .unwrap();
        assert_eq!(resp.text(), "recovered!");
    }
}
