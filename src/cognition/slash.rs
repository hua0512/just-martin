//! System 0 Chat Slash Operations (`/status`, `/mute`, `/unmute`, `/model`, `/dream`, `/approve`, `/reject`).
//!
//! - Executed deterministically in System 0 at `$0` LLM cost before Stage 1 / Stage 2.
//! - RBAC:
//!   - `/approve <id>` and `/reject <id>` are locked strictly to verified `TrustTier::Owner` inside
//!     `private/*` DMs (NEVER allowed in `group/*`, where even Owner is clamped to `Trusted`).
//!   - `/status`, `/mute <minutes>`, `/unmute`, `/model <role> <profile>`, `/dream` require
//!     `effective_tier >= TrustTier::Trusted` in the active scope.
//!   - Sub-Trusted actors (`Member`, `Unknown`, `Bot`) NEVER execute slash ops and receive no admin
//!     metadata leakage.

use crate::cognition::SocialEngine;
use crate::core::types::{ActiveScope, LlmTier, OutboundAction, TrustTier};
use crate::memory::dreaming::DreamingRunner;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Parsed System 0 chat slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Status,
    Mute { minutes: u64 },
    Unmute,
    Model { role: String, profile: String },
    Dream,
    Approve { id: String },
    Reject { id: String },
}

/// Callback hook allowing Phase 2+ runtime approval handlers to resolve `/approve` and `/reject`
/// cleanly through System 0 slash commands without circular coupling.
pub type ApprovalSlashHandler =
    Arc<dyn Fn(&ActiveScope, &str, bool, &str) -> Result<String, String> + Send + Sync>;

/// Parses a single-line slash command from trimmed inbound text (optionally prefixed with `@bot`).
pub fn parse_slash_command(raw: &str) -> Option<SlashCommand> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    // Allow `@martin /status` or leading single mention token before `/cmd`
    if s.starts_with('@')
        && let Some(idx) = s.find(char::is_whitespace)
    {
        s = s[idx..].trim_start();
    }
    if !s.starts_with('/') {
        return None;
    }
    let mut parts = s.split_whitespace();
    let head = parts.next()?.to_ascii_lowercase();
    // Strip optional Telegram `@botname` suffix from `/cmd@botname`
    let cmd = head.split('@').next().unwrap_or(&head);

    match cmd {
        "/status" => Some(SlashCommand::Status),
        "/mute" => {
            let minutes = parts
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(30)
                .clamp(1, 1_440);
            Some(SlashCommand::Mute { minutes })
        }
        "/unmute" => Some(SlashCommand::Unmute),
        "/model" => {
            let role = parts.next()?.trim().to_string();
            let profile = parts.next()?.trim().to_string();
            if role.is_empty() || profile.is_empty() {
                return None;
            }
            Some(SlashCommand::Model { role, profile })
        }
        "/dream" => Some(SlashCommand::Dream),
        "/approve" => {
            let id = parts.next().unwrap_or("").trim().to_string();
            Some(SlashCommand::Approve { id })
        }
        "/reject" => {
            let id = parts.next().unwrap_or("").trim().to_string();
            Some(SlashCommand::Reject { id })
        }
        _ => None,
    }
}

fn parse_role_tier(raw: &str) -> Option<LlmTier> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fast" | "voice" | "voice_fast" | "voicefast" => Some(LlmTier::Fast),
        "fast_tools" | "fasttools" | "tools" => Some(LlmTier::FastTools),
        "strong" | "planner" | "planner_strong" | "plannerstrong" => Some(LlmTier::Strong),
        "vision" | "vlm" => Some(LlmTier::Vision),
        "dream" | "dreaming" => Some(LlmTier::Dreaming),
        _ => None,
    }
}

impl SocialEngine {
    /// Attempts to execute a System 0 slash command on behalf of `(actor_id, effective_tier)` in `scope`.
    ///
    /// Returns:
    /// - `Ok(None)` when the text is not a slash command OR the speaker lacks authority for non-approval ops
    ///   (so normal group chatter like `"/status lol"` from a `Member` never leaks admin surfaces).
    /// - `Ok(Some(OutboundAction::Text { .. }))` when System 0 handled (or explicitly denied an Owner-only
    ///   `/approve` or `/reject` attempt).
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_handle_slash_command(
        &self,
        scope: &ActiveScope,
        channel_id: &str,
        primary_event_id: &str,
        actor_id: &str,
        effective_tier: TrustTier,
        text: &str,
        now_ts: i64,
        persist_events: bool,
        cancel: CancellationToken,
    ) -> Result<Option<OutboundAction>, Box<dyn std::error::Error + Send + Sync>> {
        let Some(cmd) = parse_slash_command(text) else {
            return Ok(None);
        };

        // `/approve` and `/reject` are strictly locked to verified Owner in `private/*` DMs!
        if matches!(
            cmd,
            SlashCommand::Approve { .. } | SlashCommand::Reject { .. }
        ) {
            if !scope.is_private() || effective_tier != TrustTier::Owner {
                tracing::warn!(
                    scope = %scope,
                    actor_id,
                    tier = ?effective_tier,
                    "blocked /approve or /reject outside verified private Owner DM"
                );
                // Do not spam public groups when an unauthorized user tries `/approve`; only emit
                // a clear policy notice to Trusted+ or in private DMs.
                if effective_tier >= TrustTier::Trusted || scope.is_private() {
                    return Ok(Some(OutboundAction::Text {
                        scope: scope.clone(),
                        channel_id: channel_id.to_string(),
                        text: "Approval commands (/approve, /reject) are restricted strictly to verified Owner in a private DM.".to_string(),
                        reply_to_event_id: Some(primary_event_id.to_string()),
                        typing_delay_ms: None,
                        mentions: Vec::new(),
                    }));
                }
                return Ok(None);
            }
            let (approve, id) = match cmd {
                SlashCommand::Approve { id } => (true, id),
                SlashCommand::Reject { id } => (false, id),
                _ => unreachable!(),
            };
            let reply = if id.is_empty() {
                format!(
                    "Usage: /{} <8-hex-approval-id>",
                    if approve { "approve" } else { "reject" }
                )
            } else if let Some(handler) = self.approval_slash_handler() {
                match handler(scope, &id, approve, actor_id) {
                    Ok(msg) => msg,
                    Err(err) => format!("Approval error: {err}"),
                }
            } else {
                let mem = Arc::clone(&self.memory);
                let id_owned = id.clone();
                let actor_owned = actor_id.to_string();
                match tokio::task::spawn_blocking(move || {
                    crate::runtime::wakeup::claim_and_enqueue_approval_resolution(
                        &mem,
                        &id_owned,
                        &actor_owned,
                        approve,
                        now_ts,
                    )
                })
                .await
                {
                    Ok(Ok(res)) => res.message,
                    Ok(Err(err)) => format!("Approval error: {err}"),
                    Err(err) => format!("Approval error: {err}"),
                }
            };
            return Ok(Some(OutboundAction::Text {
                scope: scope.clone(),
                channel_id: channel_id.to_string(),
                text: reply,
                reply_to_event_id: Some(primary_event_id.to_string()),
                typing_delay_ms: None,
                mentions: Vec::new(),
            }));
        }

        // All other ops (`/status`, `/mute`, `/unmute`, `/model`, `/dream`) require `Trusted+`.
        if effective_tier < TrustTier::Trusted {
            return Ok(None);
        }

        let reply = match cmd {
            SlashCommand::Status => {
                let mem = Arc::clone(&self.memory);
                let sc = scope.clone();
                let mute_until =
                    tokio::task::spawn_blocking(move || mem.get_scope_mute_until(&sc, now_ts))
                        .await??;
                let mute_str = match mute_until {
                    Some(until) => {
                        let rem_min = ((until - now_ts).max(0) + 59_999) / 60_000;
                        format!("muted (~{rem_min}m remaining)")
                    }
                    None => "active".to_string(),
                };
                let roles_str = self
                    .role_router
                    .as_ref()
                    .map(|r| r.describe_roles())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "direct/mock".to_string());
                let budget_str = self
                    .telemetry
                    .as_ref()
                    .map(|t| {
                        let st = t.live_status();
                        format!(
                            "${:.4}/day (exceeded={})",
                            st.global_spend_micro_usd as f64 / 1_000_000.0,
                            st.global_exceeded
                        )
                    })
                    .unwrap_or_else(|| "metering-off".to_string());
                let adapters = self.adapters.platforms();
                let adapters_str = if adapters.is_empty() {
                    "none".to_string()
                } else {
                    adapters.join(",")
                };
                format!(
                    "[status] scope={} | state={} | adapters=[{}] | spend={} | roles={}",
                    scope.to_key(),
                    mute_str,
                    adapters_str,
                    budget_str,
                    roles_str
                )
            }
            SlashCommand::Mute { minutes } => {
                if persist_events {
                    let until = now_ts.saturating_add((minutes as i64).saturating_mul(60_000));
                    let mem = Arc::clone(&self.memory);
                    let sc = scope.clone();
                    let by = actor_id.to_string();
                    tokio::task::spawn_blocking(move || {
                        mem.set_scope_mute(&sc, until, &by, now_ts)
                    })
                    .await??;
                }
                format!(
                    "[mute] Scope {} muted for {} minute(s). Use /unmute to resume early.",
                    scope.to_key(),
                    minutes
                )
            }
            SlashCommand::Unmute => {
                let cleared = if persist_events {
                    let mem = Arc::clone(&self.memory);
                    let sc = scope.clone();
                    tokio::task::spawn_blocking(move || mem.clear_scope_mute(&sc)).await??
                } else {
                    false
                };
                if cleared {
                    format!("[unmute] Scope {} is active again.", scope.to_key())
                } else {
                    format!("[unmute] Scope {} was not muted.", scope.to_key())
                }
            }
            SlashCommand::Model { role, profile } => {
                let Some(tier) = parse_role_tier(&role) else {
                    return Ok(Some(OutboundAction::Text {
                        scope: scope.clone(),
                        channel_id: channel_id.to_string(),
                        text: format!(
                            "[model] Unknown role `{role}`. Expected: voice_fast, fast_tools, planner_strong, vision, dreaming."
                        ),
                        reply_to_event_id: Some(primary_event_id.to_string()),
                        typing_delay_ms: None,
                        mentions: Vec::new(),
                    }));
                };
                if let Some(router) = self.role_router.as_ref() {
                    match router.switch_role_primary(tier, &profile) {
                        Ok(active_label) => format!(
                            "[model] Switched role `{}` primary to {}",
                            tier.as_str(),
                            active_label
                        ),
                        Err(err) => format!(
                            "[model] Failed: {err}. Available profiles: {}",
                            router.known_profile_ids().join(", ")
                        ),
                    }
                } else {
                    "[model] Dynamic role switching requires a configured RoleLlmRouter."
                        .to_string()
                }
            }
            SlashCommand::Dream => {
                if !persist_events {
                    "[dream] Skipped in replay mode.".to_string()
                } else {
                    let runner =
                        DreamingRunner::new(Arc::clone(&self.memory), Arc::clone(&self.llm))
                            .with_persona(Some(self.persona_snapshot()))
                            .with_proactive_default(crate::bootstrap::proactive_enabled_from_env())
                            .with_telemetry(self.telemetry());
                    match runner
                        .run_once(Some(std::slice::from_ref(scope)), cancel)
                        .await
                    {
                        Ok(out) => format!(
                            "[dream] Completed for {} (updated={}, jargon+={}, cas_conflicts={})",
                            scope.to_key(),
                            out.scopes_updated.len(),
                            out.jargon_accepted,
                            out.cas_conflicts.len()
                        ),
                        Err(err) => format!("[dream] Failed for {}: {err}", scope.to_key()),
                    }
                }
            }
            SlashCommand::Approve { .. } | SlashCommand::Reject { .. } => unreachable!(),
        };

        Ok(Some(OutboundAction::Text {
            scope: scope.clone(),
            channel_id: channel_id.to_string(),
            text: reply,
            reply_to_event_id: Some(primary_event_id.to_string()),
            typing_delay_ms: None,
            mentions: Vec::new(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_slash_commands_with_optional_mention_and_bot_suffix() {
        assert_eq!(parse_slash_command("/status"), Some(SlashCommand::Status));
        assert_eq!(
            parse_slash_command("@martin /mute 15"),
            Some(SlashCommand::Mute { minutes: 15 })
        );
        assert_eq!(
            parse_slash_command("/mute 99999"),
            Some(SlashCommand::Mute { minutes: 1_440 })
        );
        assert_eq!(
            parse_slash_command("/unmute@my_bot"),
            Some(SlashCommand::Unmute)
        );
        assert_eq!(
            parse_slash_command("/model voice_fast deepseek-chat"),
            Some(SlashCommand::Model {
                role: "voice_fast".into(),
                profile: "deepseek-chat".into()
            })
        );
        assert_eq!(parse_slash_command("/dream"), Some(SlashCommand::Dream));
        assert_eq!(
            parse_slash_command("/approve a1b2c3d4"),
            Some(SlashCommand::Approve {
                id: "a1b2c3d4".into()
            })
        );
        assert_eq!(
            parse_slash_command("/reject a1b2c3d4"),
            Some(SlashCommand::Reject {
                id: "a1b2c3d4".into()
            })
        );
        assert_eq!(parse_slash_command("hello world"), None);
        assert_eq!(parse_slash_command("/unknown"), None);
    }
}
