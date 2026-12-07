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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    Image,
    Sticker,
    Audio,
    Video,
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
        file_path: String,
        reply_to_event_id: Option<String>,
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
    /// Resized <= 512px URL or base64 data URI.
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntradayHighlight {
    pub seq: i64,
    pub ts: i64,
    pub actor_name: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InjectedMemoryContext {
    pub self_index: String,
    pub scope_index: String,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmTier {
    Fast,
    Strong,
    Vision,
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
