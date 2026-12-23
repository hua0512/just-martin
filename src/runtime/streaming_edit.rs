//! Optional Progressive Streaming `editMessage` for Long `private/*` DMs (RFC-0005 §6.3).
//!
//! Hard Invariants:
//! - Strictly enabled ONLY for `private/*` DMs on platforms supporting in-place edit
//!   (`Telegram`, `Discord`, and `WebChat` via SSE); **UNCONDITIONALLY DISABLED** on ALL
//!   `group/*` scopes and on QQ (`qq` / `onebot`)!
//! - Enforces a `>= 600ms` debounce interval between edits to stay well under Telegram/Discord
//!   rate limits while giving crisp progressive feedback on long DM responses.
//! - Interim drafts strip internal tags (`<delegate>`, `<sticker>`, `<at>`) and suppress any
//!   chunk containing secrets/canaries so untrusted drafts can never bypass System 0 outbound audit.

use crate::core::seams::{AdapterSeam, SeamError};
use crate::core::types::{ActiveScope, OutboundAction};
use crate::persona::PersonaRegistry;
use crate::skills::contains_outbound_secret_or_canary;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Default minimum interval between consecutive `editMessage` updates (`600ms`, RFC-0005 §6.3).
pub const DM_STREAMING_EDIT_DEBOUNCE_MS: u64 = 600;
/// Minimum buffered characters before sending the initial editable draft bubble.
const MIN_INITIAL_DRAFT_CHARS: usize = 24;

/// Returns true iff `scope` + `adapter` are legally allowed to perform progressive `editMessage`.
/// Strictly rejects ALL `group/*` scopes, QQ/OneBot, and adapters without `supports_streaming_edit()`.
pub fn is_streaming_edit_allowed(scope: &ActiveScope, adapter: &dyn AdapterSeam) -> bool {
    if !scope.is_private() {
        return false;
    }
    let plat = scope.platform().to_ascii_lowercase();
    if plat == "qq" || plat == "onebot" {
        return false;
    }
    adapter.supports_streaming_edit()
}

/// Strips internal control markup (`<sticker .../>`, `<at .../>`, `<quote .../>`, paired forms,
/// and any trailing unclosed `<...` fragment) so raw XML control tags never flash in interim edits.
fn strip_internal_control_tags(raw: &str) -> String {
    let mut s = crate::persona::strip_thought_blocks(raw, true);
    s = crate::cognition::voice::strip_delegate_tags(&s);
    // Strip paired tags first (`<sticker>...</sticker>`, `<at>...</at>`, `<quote>...</quote>`),
    // then self-closing / opening tag spans (`<sticker .../>`, `<at .../>`, `<quote .../>`).
    for tag in ["sticker", "at", "quote"] {
        let open_prefix = format!("<{tag}");
        let close_tag = format!("</{tag}>");
        let mut search_from = 0usize;
        while search_from < s.len() {
            let lower = s.to_ascii_lowercase();
            let Some(rel_start) = lower[search_from..].find(&open_prefix) else {
                break;
            };
            let start = search_from + rel_start;
            let after_name = start + open_prefix.len();
            let next_ch = lower[after_name..].chars().next();
            if !matches!(
                next_ch,
                None | Some(' ') | Some('>') | Some('/') | Some('\t') | Some('\n')
            ) {
                search_from = after_name;
                continue;
            }
            let Some(rel_end) = lower[after_name..].find('>') else {
                // Unclosed internal tag at tail -> truncate from `<` so partial tag never flashes.
                s.truncate(start);
                break;
            };
            let tag_close_idx = after_name + rel_end + 1;
            let is_self_closing = s[start..tag_close_idx].trim_end().ends_with("/>");
            if is_self_closing {
                s.replace_range(start..tag_close_idx, "");
            } else if let Some(rel_close) = lower[tag_close_idx..].find(&close_tag) {
                s.replace_range(start..tag_close_idx + rel_close + close_tag.len(), "");
            } else {
                s.replace_range(start..tag_close_idx, "");
            }
        }
    }
    // Hold back any trailing unclosed `<...` fragment (e.g. partial `<stick` or `<del`).
    if let Some(lt) = s.rfind('<')
        && !s[lt..].contains('>')
    {
        s.truncate(lt);
    }
    s
}

/// Sanitizes an interim streaming draft so internal control tags, forbidden terms, persona/soul
/// leaks, or secrets never flash in chat.
fn sanitize_interim_draft(
    raw: &str,
    scope: &ActiveScope,
    forbidden_terms: &[String],
    canaries: &[String],
    persona: Option<&PersonaRegistry>,
) -> Option<String> {
    if raw.contains("<delegate") || raw.contains("</delegate") {
        // Hold back interim edits whenever a `<delegate>` tag is forming; final audit handles it.
        return None;
    }
    if contains_outbound_secret_or_canary(raw) {
        return None;
    }
    if let Some(p) = persona
        && p.violates_outbound_policy(raw, scope, canaries)
    {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    for term in forbidden_terms {
        let t = term.trim().to_ascii_lowercase();
        if !t.is_empty() && lower.contains(&t) {
            return None;
        }
    }
    for canary in canaries {
        let c = canary.trim().to_ascii_lowercase();
        if !c.is_empty() && lower.contains(&c) {
            return None;
        }
    }
    let cleaned = strip_internal_control_tags(raw).trim().to_string();
    if cleaned.is_empty() || contains_outbound_secret_or_canary(&cleaned) {
        return None;
    }
    if let Some(p) = persona
        && p.violates_outbound_policy(&cleaned, scope, canaries)
    {
        return None;
    }
    Some(cleaned)
}

/// Stateful progressive `editMessage` controller enforcing the `600ms` debounce window on
/// long `private/*` DM replies.
pub struct DmStreamingEditSession {
    scope: ActiveScope,
    channel_id: String,
    reply_to_event_id: Option<String>,
    adapter: Arc<dyn AdapterSeam>,
    debounce: Duration,
    forbidden_terms: Vec<String>,
    canaries: Vec<String>,
    persona: Option<Arc<PersonaRegistry>>,
    buffer: String,
    sent_message_id: Option<String>,
    last_published_text: String,
    last_edit_at: Option<Instant>,
    edit_count: usize,
}

impl DmStreamingEditSession {
    /// Creates a new progressive DM edit session if and only if `is_streaming_edit_allowed` holds.
    pub fn try_new(
        scope: ActiveScope,
        channel_id: String,
        reply_to_event_id: Option<String>,
        adapter: Arc<dyn AdapterSeam>,
        debounce: Duration,
    ) -> Result<Self, String> {
        if !is_streaming_edit_allowed(&scope, adapter.as_ref()) {
            return Err(format!(
                "streaming editMessage is disabled for scope `{}` on platform `{}`",
                scope.to_key(),
                adapter.platform()
            ));
        }
        Ok(Self {
            scope,
            channel_id,
            reply_to_event_id,
            adapter,
            debounce,
            forbidden_terms: Vec::new(),
            canaries: Vec::new(),
            persona: None,
            buffer: String::new(),
            sent_message_id: None,
            last_published_text: String::new(),
            last_edit_at: None,
            edit_count: 0,
        })
    }

    pub fn with_forbidden_terms(mut self, terms: Vec<String>) -> Self {
        self.forbidden_terms = terms;
        self
    }

    pub fn with_persona_guard(
        mut self,
        persona: Arc<PersonaRegistry>,
        canaries: Vec<String>,
    ) -> Self {
        self.persona = Some(persona);
        self.canaries = canaries;
        self
    }

    /// Creates a session using the RFC-0005 §6.3 default `600ms` debounce interval.
    pub fn try_new_default(
        scope: ActiveScope,
        channel_id: String,
        reply_to_event_id: Option<String>,
        adapter: Arc<dyn AdapterSeam>,
    ) -> Result<Self, String> {
        Self::try_new(
            scope,
            channel_id,
            reply_to_event_id,
            adapter,
            Duration::from_millis(DM_STREAMING_EDIT_DEBOUNCE_MS),
        )
    }

    pub fn message_id(&self) -> Option<&str> {
        self.sent_message_id.as_deref()
    }

    pub fn edit_count(&self) -> usize {
        self.edit_count
    }

    /// Pushes a streamed token delta; emits an initial message or debounced `edit_message` only
    /// when `debounce` (`600ms`) has elapsed since the previous network send/edit.
    pub async fn push_delta(&mut self, delta: &str) -> Result<bool, SeamError> {
        if delta.is_empty() {
            return Ok(false);
        }
        if delta == crate::cognition::voice::VOICE_STREAM_RESET_SENTINEL {
            self.buffer.clear();
            return Ok(false);
        }
        self.buffer.push_str(delta);
        let Some(candidate) = sanitize_interim_draft(
            &self.buffer,
            &self.scope,
            &self.forbidden_terms,
            &self.canaries,
            self.persona.as_deref(),
        ) else {
            return Ok(false);
        };
        if candidate == self.last_published_text {
            return Ok(false);
        }

        let now = Instant::now();
        if let Some(ref mid) = self.sent_message_id {
            if let Some(prev) = self.last_edit_at
                && now.duration_since(prev) < self.debounce
            {
                return Ok(false);
            }
            self.adapter
                .edit_message(&self.channel_id, mid, &candidate)
                .await?;
            self.last_published_text = candidate;
            self.last_edit_at = Some(now);
            self.edit_count += 1;
            Ok(true)
        } else {
            if candidate.chars().count() < MIN_INITIAL_DRAFT_CHARS {
                return Ok(false);
            }
            let receipt = self
                .adapter
                .send_with_receipt(OutboundAction::Text {
                    scope: self.scope.clone(),
                    channel_id: self.channel_id.clone(),
                    text: candidate.clone(),
                    reply_to_event_id: self.reply_to_event_id.clone(),
                    typing_delay_ms: None,
                    mentions: Vec::new(),
                })
                .await?;
            self.sent_message_id = receipt.message_id;
            self.last_published_text = candidate;
            self.last_edit_at = Some(now);
            Ok(true)
        }
    }

    /// Performs the final System 0-audited delivery: edits the existing draft bubble in place
    /// (bypassing debounce so final text is never truncated), or sends a fresh message if no
    /// interim draft was published yet. Returns the final platform `message_id`.
    pub async fn finish_with_audited_text(
        &mut self,
        audited_final_text: &str,
    ) -> Result<Option<String>, SeamError> {
        let final_clean = audited_final_text.trim();
        if final_clean.is_empty() {
            return Ok(self.sent_message_id.clone());
        }
        if let Some(ref mid) = self.sent_message_id {
            if final_clean != self.last_published_text {
                self.adapter
                    .edit_message(&self.channel_id, mid, final_clean)
                    .await?;
                self.last_published_text = final_clean.to_string();
                self.edit_count += 1;
            }
            Ok(Some(mid.clone()))
        } else {
            let receipt = self
                .adapter
                .send_with_receipt(OutboundAction::Text {
                    scope: self.scope.clone(),
                    channel_id: self.channel_id.clone(),
                    text: final_clean.to_string(),
                    reply_to_event_id: self.reply_to_event_id.clone(),
                    typing_delay_ms: None,
                    mentions: Vec::new(),
                })
                .await?;
            self.sent_message_id = receipt.message_id.clone();
            self.last_published_text = final_clean.to_string();
            Ok(receipt.message_id)
        }
    }
}
