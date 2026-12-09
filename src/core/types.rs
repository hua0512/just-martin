use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ScopeError {
    #[error("invalid scope format: {0}")]
    InvalidFormat(String),
    #[error("invalid identifier segment (must match [a-zA-Z0-9_-]{{1,64}}): {0}")]
    InvalidSegment(String),
}

fn is_safe_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Active conversation scope (`group/<platform>/<safe_id>` or `private/<platform>/<safe_id>`).
/// Guaranteed filesystem-safe on Windows/POSIX and collision-proof across platforms.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ActiveScope {
    Group { platform: String, id: String },
    Private { platform: String, id: String },
}

impl ActiveScope {
    pub fn group(platform: impl Into<String>, id: impl Into<String>) -> Result<Self, ScopeError> {
        let platform = platform.into();
        let id = id.into();
        if !is_safe_segment(&platform) {
            return Err(ScopeError::InvalidSegment(platform));
        }
        if !is_safe_segment(&id) {
            return Err(ScopeError::InvalidSegment(id));
        }
        Ok(Self::Group { platform, id })
    }

    pub fn private(platform: impl Into<String>, id: impl Into<String>) -> Result<Self, ScopeError> {
        let platform = platform.into();
        let id = id.into();
        if !is_safe_segment(&platform) {
            return Err(ScopeError::InvalidSegment(platform));
        }
        if !is_safe_segment(&id) {
            return Err(ScopeError::InvalidSegment(id));
        }
        Ok(Self::Private { platform, id })
    }

    pub fn is_group(&self) -> bool {
        matches!(self, Self::Group { .. })
    }

    pub fn is_private(&self) -> bool {
        matches!(self, Self::Private { .. })
    }

    pub fn platform(&self) -> &str {
        match self {
            Self::Group { platform, .. } | Self::Private { platform, .. } => platform,
        }
    }

    pub fn as_memory_scope(&self) -> MemoryScope {
        MemoryScope::Active(self.clone())
    }

    pub fn to_key(&self) -> String {
        match self {
            Self::Group { platform, id } => format!("group/{platform}/{id}"),
            Self::Private { platform, id } => format!("private/{platform}/{id}"),
        }
    }
}

impl fmt::Display for ActiveScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_key())
    }
}

impl From<ActiveScope> for String {
    fn from(value: ActiveScope) -> Self {
        value.to_key()
    }
}

impl TryFrom<String> for ActiveScope {
    type Error = ScopeError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        let parts: Vec<&str> = value.split('/').collect();
        if parts.len() != 3 {
            return Err(ScopeError::InvalidFormat(value));
        }
        match parts[0] {
            "group" => Self::group(parts[1], parts[2]),
            "private" => Self::private(parts[1], parts[2]),
            _ => Err(ScopeError::InvalidFormat(value)),
        }
    }
}

/// Physical privacy & isolation boundary (`self` | `ActiveScope`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum MemoryScope {
    SelfPublic,
    Active(ActiveScope),
}

impl MemoryScope {
    pub fn to_key(&self) -> String {
        match self {
            Self::SelfPublic => "self".to_string(),
            Self::Active(active) => active.to_key(),
        }
    }
}

impl fmt::Display for MemoryScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_key())
    }
}

impl From<MemoryScope> for String {
    fn from(value: MemoryScope) -> Self {
        value.to_key()
    }
}

impl TryFrom<String> for MemoryScope {
    type Error = ScopeError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value == "self" {
            Ok(Self::SelfPublic)
        } else {
            Ok(Self::Active(ActiveScope::try_from(value)?))
        }
    }
}

/// Ordered trust tiers: BOT < UNKNOWN < MEMBER < TRUSTED < OWNER.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TrustTier {
    Bot = 0,
    Unknown = 1,
    Member = 2,
    Trusted = 3,
    Owner = 4,
}

impl TrustTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bot => "BOT",
            Self::Unknown => "UNKNOWN",
            Self::Member => "MEMBER",
            Self::Trusted => "TRUSTED",
            Self::Owner => "OWNER",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    Image,
    Sticker,
    Voice,
    Audio,
    Video,
    Animation,
    File,
    Link,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentRef {
    pub kind: AttachmentKind,
    pub local_path: Option<String>,
    pub url: Option<String>,
    pub phash: Option<String>,
    pub mime_type: Option<String>,
    pub caption: Option<String>,
    /// Platform-stable deduplication key (e.g. Telegram `file_unique_id` or QQ `emoji_id`).
    #[serde(default)]
    pub file_unique_id: Option<String>,
    #[serde(default)]
    pub file_name: Option<String>,
    #[serde(default)]
    pub file_size: Option<u64>,
    #[serde(default)]
    pub duration_secs: Option<u32>,
    /// Static preview thumbnail (`data:image/...;base64,...` or platform file_id before hydration).
    #[serde(default)]
    pub thumbnail_url: Option<String>,
    /// Verified STT transcript (for Voice/Audio), sticker label, or share-card title/summary.
    #[serde(default)]
    pub summary: Option<String>,
    /// True for animated/video stickers (`.tgs` / `.webm`) that cannot be sent raw to static VLMs.
    #[serde(default)]
    pub is_animated: bool,
}

impl AttachmentRef {
    pub fn new(kind: AttachmentKind) -> Self {
        Self {
            kind,
            local_path: None,
            url: None,
            phash: None,
            mime_type: None,
            caption: None,
            file_unique_id: None,
            file_name: None,
            file_size: None,
            duration_secs: None,
            thumbnail_url: None,
            summary: None,
            is_animated: false,
        }
    }

    /// Short machine-readable tag for Stage 1 `UntrustedEventSummary` (e.g. `"image"`, `"voice:12s"`).
    pub fn short_tag(&self) -> String {
        match self.kind {
            AttachmentKind::Image => "image".to_string(),
            AttachmentKind::Sticker => {
                if self.is_animated {
                    "sticker:animated".to_string()
                } else {
                    "sticker".to_string()
                }
            }
            AttachmentKind::Voice => match self.duration_secs {
                Some(d) => format!("voice:{d}s"),
                None => "voice".to_string(),
            },
            AttachmentKind::Audio => match self.duration_secs {
                Some(d) => format!("audio:{d}s"),
                None => "audio".to_string(),
            },
            AttachmentKind::Video => match self.duration_secs {
                Some(d) => format!("video:{d}s"),
                None => "video".to_string(),
            },
            AttachmentKind::Animation => "animation".to_string(),
            AttachmentKind::File => "file".to_string(),
            AttachmentKind::Link => "share_card".to_string(),
        }
    }

    /// Human- and LLM-readable inline placeholder rendered into Zone 3 & Stage 1 so pure non-text
    /// messages are never invisible even when Vision/STT/video decoding is unavailable.
    pub fn render_placeholder(&self) -> String {
        let dur = self
            .duration_secs
            .map(|d| format!(" {d}s"))
            .unwrap_or_default();
        let size = self.file_size.map(format_compact_bytes).unwrap_or_default();
        match self.kind {
            AttachmentKind::Image => {
                let summary = self
                    .summary
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let name = self
                    .file_name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match (name, summary) {
                    (Some(n), Some(s)) => format!("[图片({n}): {s}]"),
                    (None, Some(s)) => format!("[图片: {s}]"),
                    (Some(n), None) => format!("[图片: {n}]"),
                    (None, None) => "[图片]".to_string(),
                }
            }
            AttachmentKind::Sticker => {
                let label = self
                    .summary
                    .as_deref()
                    .or(self.caption.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match (self.is_animated, label) {
                    (true, Some(l)) => format!("[动态表情: {l}]"),
                    (true, None) => "[动态表情]".to_string(),
                    (false, Some(l)) => format!("[表情: {l}]"),
                    (false, None) => "[表情]".to_string(),
                }
            }
            AttachmentKind::Voice => match self
                .summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(tx) => format!("[语音转文字{dur}: {tx}]"),
                None => format!("[语音消息{dur}，未开启语音转文字]"),
            },
            AttachmentKind::Audio => {
                let name = self
                    .file_name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match (
                    self.summary
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                    name,
                ) {
                    (Some(tx), _) => format!("[音频转文字{dur}: {tx}]"),
                    (None, Some(n)) => format!("[音频: {n}{dur}{size}]"),
                    (None, None) => format!("[音频{dur}{size}]"),
                }
            }
            AttachmentKind::Video => {
                let has_thumb = self.thumbnail_url.as_deref().is_some_and(|u| {
                    let t = u.trim();
                    !t.is_empty() && t != "[inline_data_uri_redacted]"
                });
                let suffix = if has_thumb {
                    "，仅可见封面缩略图"
                } else {
                    "，暂无法播放视频"
                };
                match self
                    .file_name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(n) => format!("[视频: {n}{dur}{size}{suffix}]"),
                    None => format!("[视频{dur}{size}{suffix}]"),
                }
            }
            AttachmentKind::Animation => {
                if let Some(s) = self
                    .summary
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    format!("[动图/GIF{dur}: {s}]")
                } else {
                    let has_thumb = self.thumbnail_url.as_deref().is_some_and(|u| {
                        let t = u.trim();
                        !t.is_empty() && t != "[inline_data_uri_redacted]"
                    });
                    if has_thumb {
                        format!("[动图/GIF{dur}，仅可见封面缩略图]")
                    } else {
                        format!("[动图/GIF{dur}]")
                    }
                }
            }
            AttachmentKind::File => {
                let name = self
                    .file_name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("未命名文件");
                format!("[文件: {name}{size}]")
            }
            AttachmentKind::Link => {
                let title = self
                    .summary
                    .as_deref()
                    .or(self.caption.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("分享卡片");
                match self
                    .url
                    .as_deref()
                    .map(str::trim)
                    .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                {
                    Some(u) => format!("[分享卡片: {title} ({u})]"),
                    None => format!("[分享卡片: {title}]"),
                }
            }
        }
    }
}

fn format_compact_bytes(bytes: u64) -> String {
    if bytes == 0 {
        String::new()
    } else if bytes >= 1024 * 1024 {
        format!(" {:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!(" {}KB", bytes / 1024)
    } else {
        format!(" {bytes}B")
    }
}

/// Structured context for a quoted / replied-to message (unifying Telegram `reply_to_message` /
/// `quote` / `external_reply`, QQ `reply` + `get_msg`, and local recall-safe SQLite lookup).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplyContext {
    pub target_event_id: String,
    #[serde(default)]
    pub author_id: Option<String>,
    #[serde(default)]
    pub author_name: Option<String>,
    #[serde(default)]
    pub author_tier: Option<TrustTier>,
    /// Partial highlighted quote (`msg.quote.text` on Telegram) — takes precedence over full snippet.
    #[serde(default)]
    pub quote_text: Option<String>,
    /// Compact snippet of the replied-to message body.
    #[serde(default)]
    pub snippet: Option<String>,
    /// True when replying to a message from another chat or forum topic (`external_reply`).
    #[serde(default)]
    pub is_external: bool,
    /// True when the target was recalled (tombstoned) or unavailable; text/media MUST stay empty.
    #[serde(default)]
    pub unavailable_or_recalled: bool,
    /// Attachments on the replied-to message (enables inspecting quoted photos/stickers).
    #[serde(default)]
    pub media: Vec<AttachmentRef>,
}

/// One entry inside a merged/multi-message forward (e.g. QQ OneBot `get_forward_msg`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ForwardedItem {
    pub author_name: String,
    #[serde(default)]
    pub author_id: Option<String>,
    #[serde(default)]
    pub ts: Option<i64>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub attachments: Vec<AttachmentRef>,
}

/// Structured provenance for forwarded messages (Telegram `forward_origin` / `is_automatic_forward`
/// and QQ OneBot `forward` merged chat records).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ForwardContext {
    /// Human-readable origin label (e.g. `"Alice"`, `"channel:Rust Weekly"`, `"合并转发(4条)"`).
    pub origin_label: String,
    /// Origin kind: `"user"` | `"hidden_user"` | `"chat"` | `"channel"` | `"merged_forward"`.
    #[serde(default)]
    pub origin_kind: String,
    /// True for Telegram `is_automatic_forward` (linked channel posts synced to discussion groups).
    #[serde(default)]
    pub is_automatic_forward: bool,
    /// True if nested/oversized forward expansion hit safety caps or was skipped.
    #[serde(default)]
    pub truncated: bool,
    /// Optional platform forward resource ID (e.g. OneBot `forward.data.id`) used for async expansion.
    #[serde(default)]
    pub forward_id: Option<String>,
    /// Flattened bounded entries for merged forwards (`items.is_empty()` for single-message Telegram forwards).
    #[serde(default)]
    pub items: Vec<ForwardedItem>,
}

impl ForwardContext {
    /// Returns true if an attachment is a truncated QQ `com.tencent.multimsg` preview card stub
    /// that becomes redundant once the merged forward is expanded via `get_forward_msg`.
    pub fn is_preview_stub(att: &AttachmentRef) -> bool {
        att.kind == AttachmentKind::Link
            && att
                .summary
                .as_deref()
                .is_some_and(|s| s.starts_with("聊天记录预览:"))
    }

    /// Summarizes expanded merged-forward items into a bounded single-line snippet and collects
    /// up to `max_media` real media attachments for quoted-reply context and Vision.
    pub fn extract_reply_summary_and_media(
        &self,
        max_chars: usize,
        max_media: usize,
    ) -> (Option<String>, Vec<AttachmentRef>) {
        if self.items.is_empty() {
            return (None, Vec::new());
        }
        let mut text_lines = Vec::new();
        let mut media = Vec::new();
        for item in &self.items {
            if let Some(t) = item
                .text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let compact = t.split_whitespace().collect::<Vec<_>>().join(" ");
                if !compact.is_empty() {
                    text_lines.push(format!("{}: {}", item.author_name, compact));
                }
            }
            for att in &item.attachments {
                if media.len() < max_media
                    && matches!(
                        att.kind,
                        AttachmentKind::Image
                            | AttachmentKind::Sticker
                            | AttachmentKind::Voice
                            | AttachmentKind::Video
                            | AttachmentKind::File
                    )
                {
                    media.push(att.clone());
                }
            }
        }
        let snippet = if !text_lines.is_empty() {
            let mut body = format!(
                "[合并转发({}条)] {}",
                self.items.len(),
                text_lines.join(" | ")
            );
            if self.truncated {
                body.push_str(" ...");
            }
            if body.chars().count() > max_chars {
                let mut clipped: String = body.chars().take(max_chars).collect();
                clipped.push('…');
                Some(clipped)
            } else {
                Some(body)
            }
        } else {
            None
        };
        (snippet, media)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InboundEventKind {
    Message,
    Edit,
    Recall,
    Reaction,
    MemberJoin,
    Poke,
}

impl InboundEventKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::Edit => "edit",
            Self::Recall => "recall",
            Self::Reaction => "reaction",
            Self::MemberJoin => "member_join",
            Self::Poke => "poke",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InboundEvent {
    pub event_id: String,
    pub seq: Option<i64>,
    pub ts: i64,
    pub platform: String,
    pub scope: ActiveScope,
    pub channel_id: String,
    pub actor_id: String,
    pub actor_name: String,
    pub trust_tier: TrustTier,
    pub kind: InboundEventKind,
    pub text: Option<String>,
    pub reply_to_event_id: Option<String>,
    pub target_event_id: Option<String>,
    pub mentions_bot: bool,
    pub attachments: Vec<AttachmentRef>,
    #[serde(default)]
    pub reply_context: Option<ReplyContext>,
    #[serde(default)]
    pub forward_context: Option<ForwardContext>,
    #[serde(default)]
    pub media_group_id: Option<String>,
}

impl InboundEvent {
    pub fn is_forwarded(&self) -> bool {
        self.forward_context.is_some()
    }

    pub fn is_automatic_forward(&self) -> bool {
        self.forward_context
            .as_ref()
            .is_some_and(|f| f.is_automatic_forward)
    }

    /// True when this event is a single-message forward (Telegram `forward_origin`) where `self.text`
    /// itself is third-party forwarded content rather than a direct comment typed by the forwarder.
    pub fn is_single_message_forward(&self) -> bool {
        self.forward_context
            .as_ref()
            .is_some_and(|f| f.origin_kind != "merged_forward" && f.items.is_empty())
    }
}

/// Aggregated burst frame produced after deterministic Debounce.
/// Preserves every child event's independent `(actor_id, trust_tier)` — never flattens privilege.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventFrame {
    pub frame_id: String,
    pub scope: ActiveScope,
    pub platform: String,
    pub channel_id: String,
    pub events: Vec<InboundEvent>,
    pub started_at: i64,
    pub closed_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OutboundAction {
    Text {
        scope: ActiveScope,
        channel_id: String,
        text: String,
        reply_to_event_id: Option<String>,
        typing_delay_ms: Option<u64>,
    },
    Reaction {
        scope: ActiveScope,
        channel_id: String,
        target_event_id: String,
        emoji: String,
    },
    Sticker {
        scope: ActiveScope,
        channel_id: String,
        phash: String,
        sticker_scope: String,
        file_path: String,
        platform_ref: Option<String>,
        media_kind: String,
        mime_type: String,
        is_animated: bool,
        vibe_label: Option<String>,
        reply_to_event_id: Option<String>,
        /// Triggering event ID used by adapters (e.g. Telegram Forum topics) to preserve topic routing
        /// even when `reply_to_event_id` is `None` for natural paired follow-up stickers.
        topic_anchor_event_id: Option<String>,
        delay_before_ms: Option<u64>,
    },
}

// ============================================================================
// System 1: Provider-Agnostic Batched Multimodal Decision Primitives
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Locality {
    InProcess,
    LocalRpc,
    Cloud,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionCapabilities {
    pub supports_native_batch: bool,
    pub max_batch_questions: usize,
    pub supports_vision: bool,
    pub supports_structured_input: bool,
    pub locality: Locality,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionMediaPart {
    pub phash: String,
    pub mime_type: String,
    /// System-0 Anti-SSRF verified, magic-byte checked (`<= 4 MiB`) base64 `data:image/...` URI or candidate URL.
    pub data_or_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UntrustedEventSummary {
    pub event_id: String,
    pub actor_id: String,
    pub trust_tier: TrustTier,
    pub mentions_bot: bool,
    pub reply_to_bot: bool,
    pub text: Option<String>,
    #[serde(default)]
    pub has_media: bool,
    #[serde(default)]
    pub attachment_tags: Vec<String>,
    #[serde(default)]
    pub is_forwarded: bool,
    #[serde(default)]
    pub is_automatic_forward: bool,
    #[serde(default)]
    pub reply_summary: Option<String>,
}

/// Trust-partitioned shared context for `DecisionSeam::evaluate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionContext {
    pub scope: ActiveScope,
    pub trusted_meta: HashMap<String, serde_json::Value>,
    pub untrusted_events: Vec<UntrustedEventSummary>,
    pub media: Vec<DecisionMediaPart>,
    /// Isolated outbound draft slot (never combined with raw untrusted user instructions).
    pub candidate_draft: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrdinalLevel {
    pub id: String,
    pub label: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DecisionQuestion {
    Predicate {
        name: String,
        condition: String,
        calibration_key: Option<String>,
    },
    Choice {
        name: String,
        instruction: String,
        options: Vec<String>,
        option_descriptions: HashMap<String, String>,
        calibration_key: Option<String>,
    },
    Score {
        name: String,
        rubric: String,
        levels: Vec<OrdinalLevel>,
        calibration_key: Option<String>,
    },
}

impl DecisionQuestion {
    pub fn name(&self) -> &str {
        match self {
            Self::Predicate { name, .. } | Self::Choice { name, .. } | Self::Score { name, .. } => {
                name
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerStatus {
    Ok,
    Refused,
    Degraded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DecisionAnswer {
    Predicate {
        status: AnswerStatus,
        raw_probability: f64,
        calibrated_probability: f64,
        unassigned_mass: Option<f64>,
    },
    Choice {
        status: AnswerStatus,
        choice: String,
        raw_probabilities: HashMap<String, f64>,
        calibrated_probabilities: HashMap<String, f64>,
        entropy: f64,
    },
    Score {
        status: AnswerStatus,
        score: f64,
        level_probabilities: HashMap<String, f64>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GateAction {
    Ignore,
    ReactEmoji,
    ReplyFast,
    DelegateTask,
    DelegateArtifact,
}

impl GateAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ignore => "IGNORE",
            Self::ReactEmoji => "REACT_EMOJI",
            Self::ReplyFast => "REPLY_FAST",
            Self::DelegateTask => "DELEGATE_TASK",
            Self::DelegateArtifact => "DELEGATE_ARTIFACT",
        }
    }

    pub fn from_option(s: &str) -> Self {
        match s {
            "REACT_EMOJI" => Self::ReactEmoji,
            "REPLY_FAST" => Self::ReplyFast,
            "DELEGATE_TASK" | "DELEGATE_SLOW" => Self::DelegateTask,
            "DELEGATE_ARTIFACT" => Self::DelegateArtifact,
            _ => Self::Ignore,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldedTaskResult {
    pub conclusion: String,
    /// Exact URLs, versions, CLI flags, or numbers that VoiceFast MUST preserve verbatim.
    pub exact_anchors: Vec<String>,
}

// ============================================================================
// Memory Recall & Wiki Projection Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WikiFilename {
    #[serde(rename = "INDEX.md")]
    Index,
    #[serde(rename = "lore.md")]
    Lore,
    #[serde(rename = "timeline.md")]
    Timeline,
    #[serde(rename = "people.md")]
    People,
}

impl WikiFilename {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Index => "INDEX.md",
            Self::Lore => "lore.md",
            Self::Timeline => "timeline.md",
            Self::People => "people.md",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "INDEX.md" => Some(Self::Index),
            "lore.md" => Some(Self::Lore),
            "timeline.md" => Some(Self::Timeline),
            "people.md" => Some(Self::People),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntradayHighlight {
    pub seq: i64,
    pub ts: i64,
    #[serde(default)]
    pub actor_id: String,
    pub actor_name: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InjectedMemoryContext {
    pub self_index: String,
    pub scope_index: String,
    #[serde(default)]
    pub custom_knowledge_always: String,
    pub active_speaker_cards: Vec<String>,
    pub intraday_highlights: Vec<IntradayHighlight>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WikiChunkHit {
    pub filename: String,
    pub heading: String,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptHit {
    pub seq: i64,
    pub event_id: String,
    pub ts: i64,
    #[serde(default)]
    pub actor_id: String,
    pub actor_name: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecallResult {
    pub wiki_chunks: Vec<WikiChunkHit>,
    pub transcript_excerpts: Vec<TranscriptHit>,
}

// ============================================================================
// Deterministic Discrete Affective State (RoomTempo + ActorStance)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoomTempoTag {
    Lively,
    Warm,
    Neutral,
    Somber,
    Quiet,
}

impl RoomTempoTag {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lively => "lively",
            Self::Warm => "warm",
            Self::Neutral => "neutral",
            Self::Somber => "somber",
            Self::Quiet => "quiet",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "lively" => Self::Lively,
            "warm" => Self::Warm,
            "somber" => Self::Somber,
            "quiet" => Self::Quiet,
            _ => Self::Neutral,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorStanceTag {
    Warm,
    Playful,
    Neutral,
    Somber,
    Guarded,
    Annoyed,
}

impl ActorStanceTag {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Playful => "playful",
            Self::Neutral => "neutral",
            Self::Somber => "somber",
            Self::Guarded => "guarded",
            Self::Annoyed => "annoyed",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "warm" => Self::Warm,
            "playful" => Self::Playful,
            "somber" => Self::Somber,
            "guarded" => Self::Guarded,
            "annoyed" => Self::Annoyed,
            _ => Self::Neutral,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StanceReason {
    Banter,
    Support,
    Grief,
    Conflict,
    Troll,
    Task,
}

impl StanceReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Banter => "banter",
            Self::Support => "support",
            Self::Grief => "grief",
            Self::Conflict => "conflict",
            Self::Troll => "troll",
            Self::Task => "task",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "support" => Self::Support,
            "grief" => Self::Grief,
            "conflict" => Self::Conflict,
            "troll" => Self::Troll,
            "task" => Self::Task,
            _ => Self::Banter,
        }
    }
}

/// Discrete intensity level constrained strictly to 0..=3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AffectLevel(u8);

impl AffectLevel {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const TWO: Self = Self(2);
    pub const THREE: Self = Self(3);

    pub fn clamped(v: i64) -> Self {
        Self(v.clamp(0, 3) as u8)
    }

    pub fn value(&self) -> u8 {
        self.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TempoState {
    pub tag: RoomTempoTag,
    pub level: AffectLevel,
    pub updated_ts: i64,
    pub updated_seq: i64,
}

impl TempoState {
    pub fn neutral(ts: i64, seq: i64) -> Self {
        Self {
            tag: RoomTempoTag::Neutral,
            level: AffectLevel::ZERO,
            updated_ts: ts,
            updated_seq: seq,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorStance {
    pub tag: ActorStanceTag,
    pub level: AffectLevel,
    pub reason: StanceReason,
    pub snippet: String,
    pub event_id: String,
    pub updated_ts: i64,
    pub updated_seq: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TempoDelta {
    pub tag: RoomTempoTag,
    pub step: u8, // 1 or 2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StanceDelta {
    pub tag: ActorStanceTag,
    pub step: u8, // 1 or 2
    pub reason: StanceReason,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppraisalOutput {
    pub tempo_delta: Option<TempoDelta>,
    pub stance_delta: Option<StanceDelta>,
    /// Orthogonal salience: 0.1 | 0.5 | 0.9 | 1.0 (explicit remember)
    pub salience: f64,
    pub is_urgent_or_task: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GateModulation {
    pub bypass_suppression: bool,
    pub gate_bias: f64,
}

// ============================================================================
// System 2 Four-Zone Prompt & Single-Turn Eval Snapshot
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmTier {
    /// Daily conversational persona (`VoiceFast`, zero tools, natural tone, KV-cache optimized).
    Fast,
    /// Lightweight 1–3 step tool calling (`FastTools`: reminders, memory_recall, quick search/read).
    FastTools,
    /// Deep multi-step planning, research, and exact artifacts (`PlannerStrong`).
    Strong,
    /// Multimodal image/sticker/video-thumbnail understanding (`Vision`).
    Vision,
    /// Offline batch memory distillation (`Dreaming`, decoupled from live SLA).
    Dreaming,
}

/// Alias emphasizing capability-based model routing (`voiceFast`, `fastTools`, `plannerStrong`, `vision`, `dreaming`).
pub type ModelRole = LlmTier;

impl LlmTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "voice_fast",
            Self::FastTools => "fast_tools",
            Self::Strong => "planner_strong",
            Self::Vision => "vision",
            Self::Dreaming => "dreaming",
        }
    }

    /// Ordered cross-role fallback preferences when a role has no explicitly configured provider.
    /// Note: `Vision` deliberately does NOT fall back to `Fast` here so callers can retry text-only cleanly.
    pub fn fallback_roles(self) -> &'static [Self] {
        match self {
            Self::Fast => &[Self::FastTools, Self::Strong],
            Self::FastTools => &[Self::Strong, Self::Fast],
            Self::Strong => &[Self::FastTools, Self::Fast],
            Self::Vision => &[Self::Strong],
            Self::Dreaming => &[Self::Strong, Self::Fast],
        }
    }
}

/// Task complexity tier used by `SlowWorker` to route lightweight 1–3 step tool calls (`FastTool`)
/// separately from multi-step research/planning/code-artifact jobs (`DeepPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskComplexity {
    /// 1–3 step quick tools (`schedule_reminder`, `memory_recall`, single `web_search` / `web_read`).
    FastTool,
    /// Multi-step deep research, media analysis, or runnable code/config artifacts (`DELEGATE_ARTIFACT`).
    #[default]
    DeepPlan,
}

impl TaskComplexity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FastTool => "fast_tool",
            Self::DeepPlan => "deep_plan",
        }
    }

    pub fn llm_tier(self) -> LlmTier {
        match self {
            Self::FastTool => LlmTier::FastTools,
            Self::DeepPlan => LlmTier::Strong,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTurn {
    pub role: String, // "user" | "assistant"
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FourZonePrompt {
    pub static_prefix: String,
    pub low_freq_memory_block: String,
    pub transcript_turns: Vec<ChatTurn>,
    pub transient_tail: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u32,
    pub cached_tokens: u32,
    pub output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleTurnEvalSnapshot {
    pub id: String,
    pub description: String,
    pub scope: ActiveScope,
    pub as_of_seq: i64,
    pub frame: EventFrame,
    pub expected_gate: Option<GateAction>,
    pub forbidden_leak_substrings: Vec<String>,
}

/// Resolved platform-level identity of the bot itself for a specific scope.
/// Populated from trusted platform APIs (`get_login_info`, `get_group_member_info`, `getMe`)
/// and injected into Stage 1 `trusted_meta` and Stage 2 Zone 4 (`<runtime_context_readonly>`)
/// so the bot recognizes its own QQ/Telegram ID, global nickname, and per-group card
/// without mutating or busting the Zone 1 KV-cache prefix.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotSelfIdentity {
    pub platform: String,
    pub self_id: Option<String>,
    pub username: Option<String>,
    pub nickname: Option<String>,
    pub group_card: Option<String>,
}

impl BotSelfIdentity {
    pub fn is_empty(&self) -> bool {
        self.self_id.is_none()
            && self.username.is_none()
            && self.nickname.is_none()
            && self.group_card.is_none()
    }
}

/// Sanitize a mutable platform display name (nickname / group card) before storing or injecting
/// into prompts: strip control chars/newlines and clamp length to prevent prompt-framing abuse.
fn sanitize_platform_label(raw: &str, max_chars: usize) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.is_empty() {
        return None;
    }
    let truncated: String = trimmed.chars().take(max_chars).collect();
    Some(truncated)
}

#[derive(Debug, Clone, Default)]
struct PlatformSelfEntry {
    self_id: Option<String>,
    username: Option<String>,
    nickname: Option<String>,
}

#[derive(Debug, Clone)]
struct ScopeCardEntry {
    card: Option<String>,
    refreshed_at: std::time::Instant,
}

const MAX_TRACKED_SCOPE_CARDS: usize = 512;

/// Thread-safe runtime cache of the bot's own platform identity (`self_id`, `username`, global
/// `nickname`, and per-group `card` with TTL). Shared between platform adapters and `SocialEngine`.
#[derive(Debug, Default)]
pub struct BotIdentityStore {
    platform_self: std::sync::Mutex<HashMap<String, PlatformSelfEntry>>,
    scope_cards: std::sync::Mutex<HashMap<String, ScopeCardEntry>>,
}

impl BotIdentityStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Merges non-empty platform-level identity fields (`self_id`, `username`, `nickname`)
    /// for `platform` (normalized to lowercase, e.g. `"qq"`, `"telegram"`).
    pub fn set_platform_identity(
        &self,
        platform: &str,
        self_id: Option<&str>,
        username: Option<&str>,
        nickname: Option<&str>,
    ) {
        let key = platform.trim().to_ascii_lowercase();
        if key.is_empty() {
            return;
        }
        let mut map = self.platform_self.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(key).or_default();
        if let Some(id) = self_id.and_then(|s| sanitize_platform_label(s, 64)) {
            entry.self_id = Some(id);
        }
        if let Some(u) = username
            .map(|s| s.trim().trim_start_matches('@'))
            .and_then(|s| sanitize_platform_label(s, 64))
        {
            entry.username = Some(u);
        }
        if let Some(nick) = nickname.and_then(|s| sanitize_platform_label(s, 64)) {
            entry.nickname = Some(nick);
        }
    }

    /// Returns the currently known `self_id` for `platform`, if any.
    pub fn platform_self_id(&self, platform: &str) -> Option<String> {
        let key = platform.trim().to_ascii_lowercase();
        let map = self.platform_self.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&key).and_then(|e| e.self_id.clone())
    }

    /// Records the bot's group card for `scope` (`None` or empty string clears the card while still
    /// caching the negative lookup so we don't re-query on every message before TTL expires).
    pub fn set_scope_card(&self, scope: &ActiveScope, card: Option<&str>) {
        let scope_key = scope.to_key();
        let sanitized = card.and_then(|c| sanitize_platform_label(c, 64));
        let mut cards = self.scope_cards.lock().unwrap_or_else(|e| e.into_inner());
        if cards.len() >= MAX_TRACKED_SCOPE_CARDS
            && !cards.contains_key(&scope_key)
            && let Some(oldest_key) = cards
                .iter()
                .min_by_key(|(_, v)| v.refreshed_at)
                .map(|(k, _)| k.clone())
        {
            cards.remove(&oldest_key);
        }
        cards.insert(
            scope_key,
            ScopeCardEntry {
                card: sanitized,
                refreshed_at: std::time::Instant::now(),
            },
        );
    }

    /// Returns `true` when no card lookup is cached for `scope` or the cached entry is older than `ttl`.
    pub fn needs_scope_card_refresh(&self, scope: &ActiveScope, ttl: std::time::Duration) -> bool {
        let scope_key = scope.to_key();
        let cards = self.scope_cards.lock().unwrap_or_else(|e| e.into_inner());
        match cards.get(&scope_key) {
            Some(entry) => entry.refreshed_at.elapsed() >= ttl,
            None => true,
        }
    }

    /// Returns the merged `BotSelfIdentity` snapshot for `scope`, or `None` if nothing is known yet.
    pub fn snapshot_for_scope(&self, scope: &ActiveScope) -> Option<BotSelfIdentity> {
        let platform = scope.platform().to_ascii_lowercase();
        let plat_entry = {
            let map = self.platform_self.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&platform).cloned().unwrap_or_default()
        };
        let group_card = if scope.is_group() {
            let cards = self.scope_cards.lock().unwrap_or_else(|e| e.into_inner());
            cards.get(&scope.to_key()).and_then(|e| e.card.clone())
        } else {
            None
        };
        let snap = BotSelfIdentity {
            platform,
            self_id: plat_entry.self_id,
            username: plat_entry.username,
            nickname: plat_entry.nickname,
            group_card,
        };
        if snap.is_empty() { None } else { Some(snap) }
    }

    /// Returns dynamic platform display aliases (`username`, `nickname`, `group_card`) for `scope`
    /// so `@<current_group_card>` / `@<nickname>` mentions are recognized automatically.
    pub fn dynamic_aliases_for_scope(&self, scope: &ActiveScope) -> Vec<String> {
        let Some(snap) = self.snapshot_for_scope(scope) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for cand in [snap.username, snap.nickname, snap.group_card]
            .into_iter()
            .flatten()
        {
            if !out
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(&cand))
            {
                out.push(cand);
            }
        }
        out
    }
}
