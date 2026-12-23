use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

pub const DEFAULT_FORWARD_MAX_DEPTH: usize = 2;
pub const DEFAULT_FORWARD_MAX_ITEMS: usize = 20;
pub const DEFAULT_FORWARD_MAX_NODE_CHARS: usize = 900;
pub const DEFAULT_FORWARD_MAX_TOTAL_CHARS: usize = 3_000;
pub const DEFAULT_REPLY_FORWARD_SNIPPET_MAX_CHARS: usize = 1_200;
pub const DEFAULT_REPLY_STORED_FORWARD_SNIPPET_MAX_CHARS: usize = 480;
pub const DEFAULT_VISION_MAX_IMAGES: usize = 4;
pub const DEFAULT_VISION_MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_LOOP_GUARD_ENABLED: bool = true;
pub const DEFAULT_LOOP_GUARD_STREAK_THRESHOLD: u32 = 6;
pub const DEFAULT_LOOP_GUARD_WINDOW_SECS: u64 = 60;
pub const DEFAULT_LOOP_GUARD_BASE_BACKOFF_SECS: u64 = 30;
pub const DEFAULT_LOOP_GUARD_EXEMPT_TRUSTED: bool = true;
pub const DEFAULT_SLOW_BUDGET_WINDOW_SECS: u64 = 600;
pub const DEFAULT_SLOW_BUDGET_MAX_PER_SCOPE: usize = 4;
pub const DEFAULT_SLOW_BUDGET_MAX_PER_ACTOR: usize = 2;
pub const DEFAULT_MENTION_BARE_ALIASES: bool = false;
pub const DEFAULT_TIME_GAP_DIVIDER_SECS: u64 = 1_800;
pub const DEFAULT_DYNAMIC_QUOTE_REPLY: bool = true;
pub const DEFAULT_MEDIA_CAPTION_ENABLED: bool = true;
pub const DEFAULT_MEDIA_CAPTION_AMBIENT: bool = false;
pub const DEFAULT_MEDIA_CAPTION_MAX_CHARS: usize = 60;
pub const DEFAULT_ZONE3_STEP_CAP: usize = 60;
pub const DEFAULT_REMINDER_MAX_PER_SCOPE: usize = 16;
pub const DEFAULT_REMINDER_MAX_PER_ACTOR: usize = 3;
pub const DEFAULT_REMINDER_MAX_CRON_PER_SCOPE: usize = 6;
pub const DEFAULT_REMINDER_MAX_CRON_PER_ACTOR: usize = 2;
pub const DEFAULT_REMINDER_MIN_CRON_INTERVAL_SECS: u64 = 900;
pub const DEFAULT_REMINDER_MAX_CRON_FIRES: u32 = 90;
pub const DEFAULT_REMINDER_MAX_HORIZON_DAYS: u32 = 180;
pub const DEFAULT_REMINDER_MAX_STALENESS_SECS: u64 = 1_800;
pub const DEFAULT_OUTBOUND_MAX_MENTIONS: usize = 2;
pub const DEFAULT_POKE_COOLDOWN_SECS: u64 = 60;
pub const DEFAULT_JARGON_ENABLED: bool = true;
pub const DEFAULT_ATTACHMENT_MAX_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_VIDEO_STORYBOARD_ENABLED: bool = true;
pub const DEFAULT_VIDEO_MAX_DURATION_SECS: u32 = 45;
pub const DEFAULT_VIDEO_MAX_BYTES: usize = 12 * 1024 * 1024;
pub const DEFAULT_AMBIENT_SLOW_MIN_PROB: f64 = 0.78;
pub const DEFAULT_AMBIENT_SLOW_MAX_ENTROPY: f64 = 0.55;
pub const DEFAULT_ADDRESSED_SLOW_MIN_PROB: f64 = 0.50;
pub const DEFAULT_ADDRESSED_SLOW_MAX_ENTROPY: f64 = 0.75;
pub const DEFAULT_CACHE_WARM_WINDOW_SECS: u64 = 270;
pub const DEFAULT_ZONE3_COLD_STEP_CAP: usize = 24;
pub const DEFAULT_DM_DIRECT_TOOLS_ENABLED: bool = false;
pub const DEFAULT_WORKFLOW_MAX_PER_SCOPE: usize = 4;
pub const DEFAULT_WORKFLOW_MIN_INTERVAL_SECS: u64 = 1_800;
pub const DEFAULT_WORKFLOW_DAILY_RUNS_CAP: usize = 24;

pub const HARD_CAP_FORWARD_MAX_DEPTH: usize = 6;
pub const HARD_CAP_FORWARD_MAX_ITEMS: usize = 200;
pub const HARD_CAP_FORWARD_MAX_NODE_CHARS: usize = 16_000;
pub const HARD_CAP_FORWARD_MAX_TOTAL_CHARS: usize = 60_000;
pub const HARD_CAP_REPLY_FORWARD_SNIPPET_MAX_CHARS: usize = 16_000;
pub const HARD_CAP_REPLY_STORED_FORWARD_SNIPPET_MAX_CHARS: usize = 8_000;
pub const HARD_CAP_VISION_MAX_IMAGES: usize = 20;
pub const HARD_CAP_VISION_MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
pub const HARD_CAP_LOOP_GUARD_STREAK_THRESHOLD: u32 = 100;
pub const HARD_CAP_LOOP_GUARD_WINDOW_SECS: u64 = 3_600;
pub const HARD_CAP_LOOP_GUARD_BASE_BACKOFF_SECS: u64 = 600;
pub const HARD_CAP_SLOW_BUDGET_WINDOW_SECS: u64 = 3_600;
pub const HARD_CAP_SLOW_BUDGET_MAX_PER_SCOPE: usize = 100;
pub const HARD_CAP_SLOW_BUDGET_MAX_PER_ACTOR: usize = 50;
pub const HARD_CAP_TIME_GAP_DIVIDER_SECS: u64 = 86_400;
pub const HARD_CAP_MEDIA_CAPTION_MAX_CHARS: usize = 200;
pub const HARD_CAP_ZONE3_STEP_CAP: usize = 240;
pub const HARD_CAP_REMINDER_MAX_PER_SCOPE: usize = 100;
pub const HARD_CAP_REMINDER_MAX_PER_ACTOR: usize = 20;
pub const HARD_CAP_REMINDER_MAX_CRON_PER_SCOPE: usize = 50;
pub const HARD_CAP_REMINDER_MAX_CRON_PER_ACTOR: usize = 10;
pub const HARD_MIN_REMINDER_CRON_INTERVAL_SECS: u64 = 300;
pub const HARD_CAP_REMINDER_MIN_CRON_INTERVAL_SECS: u64 = 86_400;
pub const HARD_CAP_REMINDER_MAX_CRON_FIRES: u32 = 365;
pub const HARD_CAP_REMINDER_MAX_HORIZON_DAYS: u32 = 365;
pub const HARD_CAP_REMINDER_MAX_STALENESS_SECS: u64 = 86_400;
pub const HARD_CAP_OUTBOUND_MAX_MENTIONS: usize = 5;
pub const HARD_CAP_POKE_COOLDOWN_SECS: u64 = 3_600;
pub const HARD_CAP_ATTACHMENT_MAX_BYTES: usize = 20 * 1024 * 1024;
pub const HARD_CAP_VIDEO_MAX_DURATION_SECS: u32 = 120;
pub const HARD_CAP_VIDEO_MAX_BYTES: usize = 25 * 1024 * 1024;
pub const HARD_CAP_CACHE_WARM_WINDOW_SECS: u64 = 3_600;
pub const HARD_CAP_WORKFLOW_MAX_PER_SCOPE: usize = 16;
pub const HARD_MIN_WORKFLOW_INTERVAL_SECS: u64 = 300;
pub const HARD_CAP_WORKFLOW_INTERVAL_SECS: u64 = 86_400;
pub const HARD_CAP_WORKFLOW_DAILY_RUNS: usize = 120;

fn default_forward_max_depth() -> usize {
    DEFAULT_FORWARD_MAX_DEPTH
}
fn default_forward_max_items() -> usize {
    DEFAULT_FORWARD_MAX_ITEMS
}
fn default_forward_max_node_chars() -> usize {
    DEFAULT_FORWARD_MAX_NODE_CHARS
}
fn default_forward_max_total_chars() -> usize {
    DEFAULT_FORWARD_MAX_TOTAL_CHARS
}
fn default_reply_forward_snippet_max_chars() -> usize {
    DEFAULT_REPLY_FORWARD_SNIPPET_MAX_CHARS
}
fn default_reply_stored_forward_snippet_max_chars() -> usize {
    DEFAULT_REPLY_STORED_FORWARD_SNIPPET_MAX_CHARS
}
fn default_vision_max_images() -> usize {
    DEFAULT_VISION_MAX_IMAGES
}
fn default_vision_max_image_bytes() -> usize {
    DEFAULT_VISION_MAX_IMAGE_BYTES
}
fn default_loop_guard_enabled() -> bool {
    DEFAULT_LOOP_GUARD_ENABLED
}
fn default_loop_guard_streak_threshold() -> u32 {
    DEFAULT_LOOP_GUARD_STREAK_THRESHOLD
}
fn default_loop_guard_window_secs() -> u64 {
    DEFAULT_LOOP_GUARD_WINDOW_SECS
}
fn default_loop_guard_base_backoff_secs() -> u64 {
    DEFAULT_LOOP_GUARD_BASE_BACKOFF_SECS
}
fn default_loop_guard_exempt_trusted() -> bool {
    DEFAULT_LOOP_GUARD_EXEMPT_TRUSTED
}
fn default_slow_budget_window_secs() -> u64 {
    DEFAULT_SLOW_BUDGET_WINDOW_SECS
}
fn default_slow_budget_max_per_scope() -> usize {
    DEFAULT_SLOW_BUDGET_MAX_PER_SCOPE
}
fn default_slow_budget_max_per_actor() -> usize {
    DEFAULT_SLOW_BUDGET_MAX_PER_ACTOR
}
fn default_mention_bare_aliases() -> bool {
    DEFAULT_MENTION_BARE_ALIASES
}
fn default_time_gap_divider_secs() -> u64 {
    DEFAULT_TIME_GAP_DIVIDER_SECS
}
fn default_dynamic_quote_reply() -> bool {
    DEFAULT_DYNAMIC_QUOTE_REPLY
}
fn default_media_caption_enabled() -> bool {
    DEFAULT_MEDIA_CAPTION_ENABLED
}
fn default_media_caption_ambient() -> bool {
    DEFAULT_MEDIA_CAPTION_AMBIENT
}
fn default_media_caption_max_chars() -> usize {
    DEFAULT_MEDIA_CAPTION_MAX_CHARS
}
fn default_zone3_step_cap() -> usize {
    DEFAULT_ZONE3_STEP_CAP
}
fn default_reminder_max_per_scope() -> usize {
    DEFAULT_REMINDER_MAX_PER_SCOPE
}
fn default_reminder_max_per_actor() -> usize {
    DEFAULT_REMINDER_MAX_PER_ACTOR
}
fn default_reminder_max_cron_per_scope() -> usize {
    DEFAULT_REMINDER_MAX_CRON_PER_SCOPE
}
fn default_reminder_max_cron_per_actor() -> usize {
    DEFAULT_REMINDER_MAX_CRON_PER_ACTOR
}
fn default_reminder_min_cron_interval_secs() -> u64 {
    DEFAULT_REMINDER_MIN_CRON_INTERVAL_SECS
}
fn default_reminder_max_cron_fires() -> u32 {
    DEFAULT_REMINDER_MAX_CRON_FIRES
}
fn default_reminder_max_horizon_days() -> u32 {
    DEFAULT_REMINDER_MAX_HORIZON_DAYS
}
fn default_reminder_max_staleness_secs() -> u64 {
    DEFAULT_REMINDER_MAX_STALENESS_SECS
}
fn default_outbound_max_mentions() -> usize {
    DEFAULT_OUTBOUND_MAX_MENTIONS
}
fn default_poke_cooldown_secs() -> u64 {
    DEFAULT_POKE_COOLDOWN_SECS
}
fn default_jargon_enabled() -> bool {
    DEFAULT_JARGON_ENABLED
}
fn default_attachment_max_bytes() -> usize {
    DEFAULT_ATTACHMENT_MAX_BYTES
}
fn default_video_storyboard_enabled() -> bool {
    DEFAULT_VIDEO_STORYBOARD_ENABLED
}
fn default_video_max_duration_secs() -> u32 {
    DEFAULT_VIDEO_MAX_DURATION_SECS
}
fn default_video_max_bytes() -> usize {
    DEFAULT_VIDEO_MAX_BYTES
}
fn default_ambient_slow_min_prob() -> f64 {
    DEFAULT_AMBIENT_SLOW_MIN_PROB
}
fn default_ambient_slow_max_entropy() -> f64 {
    DEFAULT_AMBIENT_SLOW_MAX_ENTROPY
}
fn default_addressed_slow_min_prob() -> f64 {
    DEFAULT_ADDRESSED_SLOW_MIN_PROB
}
fn default_addressed_slow_max_entropy() -> f64 {
    DEFAULT_ADDRESSED_SLOW_MAX_ENTROPY
}
fn default_cache_warm_window_secs() -> u64 {
    DEFAULT_CACHE_WARM_WINDOW_SECS
}
fn default_zone3_cold_step_cap() -> usize {
    DEFAULT_ZONE3_COLD_STEP_CAP
}
fn default_dm_direct_tools_enabled() -> bool {
    DEFAULT_DM_DIRECT_TOOLS_ENABLED
}
fn default_workflow_max_per_scope() -> usize {
    DEFAULT_WORKFLOW_MAX_PER_SCOPE
}
fn default_workflow_min_interval_secs() -> u64 {
    DEFAULT_WORKFLOW_MIN_INTERVAL_SECS
}
fn default_workflow_daily_runs_cap() -> usize {
    DEFAULT_WORKFLOW_DAILY_RUNS_CAP
}

/// Validates and normalizes `webuiPublicBaseUrl`, rejecting loopback/private-only defaults so chat
/// replies NEVER emit dead `http://127.0.0.1:...` URLs (RFC-0005 §4.4).
pub fn sanitize_public_base_url(raw: Option<&str>) -> Option<String> {
    let trimmed = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let parsed = url::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host = parsed.host_str()?.to_ascii_lowercase();
    if host == "localhost"
        || host == "127.0.0.1"
        || host == "::1"
        || host == "[::1]"
        || host == "0.0.0.0"
        || host.ends_with(".local")
    {
        return None;
    }
    Some(trimmed.trim_end_matches('/').to_string())
}

/// How System 0 / Stage 1 handles inbound platform `Poke` nudges directed at the bot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PokeReplyMode {
    Off,
    #[default]
    ReciprocalOnly,
    ReciprocalOrVoice,
}

impl PokeReplyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::ReciprocalOnly => "reciprocal_only",
            Self::ReciprocalOrVoice => "reciprocal_or_voice",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(Self::Off),
            "reciprocal_only" | "reciprocal" | "poke" => Some(Self::ReciprocalOnly),
            "reciprocal_or_voice" | "voice" | "both" => Some(Self::ReciprocalOrVoice),
            _ => None,
        }
    }
}

/// Rendering format for Zone 3 conversation transcript history:
/// - `Compact` (default): single outer `<messages>...</messages>` firewall fence per contiguous untrusted run,
///   with day-boundary `<day>MM-DD</day>` markers, `[HH:MM|#seq|...|@uid name]` headers (system fields
///   strictly before sanitized display name), and indented continuation lines for multi-line / quote / forward blocks.
/// - `Xml`: legacy per-message `<msg id="..." t="MM-DD HH:MM" uid="..." tier="..." name="...">...</msg>` tags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Zone3Format {
    Xml,
    #[default]
    Compact,
}

impl Zone3Format {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xml => "xml",
            Self::Compact => "compact",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "xml" => Some(Self::Xml),
            "compact" => Some(Self::Compact),
            _ => None,
        }
    }
}

/// Configurable content, merged-forward, and Vision media budgets.
/// Can be set globally in `config/model-quirks.json` (`"limits"`), overridden via
/// `JUST_MARTIN_*` env vars, and hot-overridden per scope in `data/persona/masks/*.json`
/// (including inherited presets).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContentLimits {
    /// Max recursive expansion depth for nested merged forwards (`1..=6`, default `2`).
    #[serde(default = "default_forward_max_depth")]
    pub forward_max_depth: usize,
    /// Max flattened items extracted from a merged forward (`1..=200`, default `20`).
    #[serde(default = "default_forward_max_items")]
    pub forward_max_items: usize,
    /// Max characters kept per single node inside a merged forward (`100..=16000`, default `900`).
    #[serde(default = "default_forward_max_node_chars")]
    pub forward_max_node_chars: usize,
    /// Max total characters across all nodes of one merged forward (`300..=60000`, default `3000`).
    #[serde(default = "default_forward_max_total_chars")]
    pub forward_max_total_chars: usize,
    /// Max snippet chars when quoting an unstored/legacy merged forward (`120..=16000`, default `1200`).
    #[serde(default = "default_reply_forward_snippet_max_chars")]
    pub reply_forward_snippet_max_chars: usize,
    /// Tighter snippet chars when quoting a merged forward already stored in Zone 3 (`120..=8000`, default `480`).
    #[serde(default = "default_reply_stored_forward_snippet_max_chars")]
    pub reply_stored_forward_snippet_max_chars: usize,
    /// Max real images per frame hydrated and sent to Stage 2 Vision (`0..=20`, default `4`).
    #[serde(default = "default_vision_max_images")]
    pub vision_max_images: usize,
    /// Optional cap on inline images sent to Stage 1 decision gate (`0..=20`; `None` follows `vision_max_images`,
    /// always clamped to `<= vision_max_images`). Useful to keep Stage 1 fast when Stage 2 allows 9+ images.
    #[serde(default)]
    pub decision_max_images: Option<usize>,
    /// Max raw bytes per downloaded/hydrated Vision image (`262144..=16777216`, default `4194304` = 4 MiB).
    #[serde(default = "default_vision_max_image_bytes")]
    pub vision_max_image_bytes: usize,
    /// Whether `SingleActorLoopGuard` rapid-ping-pong cooldown is active (default `true`).
    #[serde(default = "default_loop_guard_enabled")]
    pub loop_guard_enabled: bool,
    /// Consecutive rapid replies to the same actor within `loop_guard_window_secs` before backoff triggers (`2..=100`, default `6`).
    #[serde(default = "default_loop_guard_streak_threshold")]
    pub loop_guard_streak_threshold: u32,
    /// Gap (in seconds) after which an actor's reply streak naturally resets (`5..=3600`, default `60`).
    #[serde(default = "default_loop_guard_window_secs")]
    pub loop_guard_window_secs: u64,
    /// Initial exponential backoff duration in seconds once `loop_guard_streak_threshold` is reached (`5..=600`, default `30`).
    #[serde(default = "default_loop_guard_base_backoff_secs")]
    pub loop_guard_base_backoff_secs: u64,
    /// Whether `Trusted` / `Owner` actors are exempt from loop-guard cooldown even in public groups (default `true`).
    #[serde(default = "default_loop_guard_exempt_trusted")]
    pub loop_guard_exempt_trusted: bool,
    /// Sliding window in seconds for `SlowBrainBudgetGuard` (`30..=3600`, default `600`).
    #[serde(default = "default_slow_budget_window_secs")]
    pub slow_budget_window_secs: u64,
    /// Max slow-brain tasks per scope inside `slow_budget_window_secs` (`1..=100`, default `4`).
    #[serde(default = "default_slow_budget_max_per_scope")]
    pub slow_budget_max_per_scope: usize,
    /// Max slow-brain tasks per actor inside `slow_budget_window_secs` (`1..=50`, default `2`).
    #[serde(default = "default_slow_budget_max_per_actor")]
    pub slow_budget_max_per_actor: usize,
    /// Optional: when `true`, non-forwarded messages mentioning a bot alias (`>= 2` chars, word-bounded
    /// for ASCII) without leading `@` also set `mentions_bot = true` (default `false`, opt-in globally or per scope).
    #[serde(default = "default_mention_bare_aliases")]
    pub mention_bare_aliases: bool,
    /// Elapsed-time threshold (in seconds) between consecutive Zone 3 messages to emit an immutable
    /// append-only `<time_gap>` divider (`0` disables; non-zero clamped to `60..=86400`, default `1800` = 30m).
    #[serde(default = "default_time_gap_divider_secs")]
    pub time_gap_divider_secs: u64,
    /// When `true`, suppresses redundant platform quote-reply boxes at send time if the trigger message
    /// is still the latest visible event in the scope, keeping quotes whenever intervening messages arrived
    /// or targeting a non-latest burst event (default `true`).
    #[serde(default = "default_dynamic_quote_reply")]
    pub dynamic_quote_reply: bool,
    /// When `true`, asynchronously generates terse visual captions (cached by `(scope, sha256)` + `dHash`)
    /// after Vision turns and injects recent missing captions read-only into Zone 4 without mutating Zone 3
    /// (default `true`).
    #[serde(default = "default_media_caption_enabled")]
    pub media_caption_enabled: bool,
    /// Optional: when `true` (and `media_caption_enabled` is `true`), also runs low-cost background visual
    /// captioning on unaddressed ignored group images from `>= Member` actors (default `false`, opt-in).
    #[serde(default = "default_media_caption_ambient")]
    pub media_caption_ambient: bool,
    /// Max characters kept for each hash-cached short visual caption (`20..=200`, default `60`).
    #[serde(default = "default_media_caption_max_chars")]
    pub media_caption_max_chars: usize,
    /// Max visible events kept in the Zone 3 chunked step-compaction window (`12..=240`, default `60`;
    /// step stride is `2/3 * zone3_step_cap`, so `120` slides every 80 events for busy high-frequency groups).
    #[serde(default = "default_zone3_step_cap", alias = "zone3WarmStepCap")]
    pub zone3_step_cap: usize,
    /// Rendering format for Zone 3 transcript messages (`"compact"` default | `"xml"` legacy per-message XML).
    #[serde(default)]
    pub zone3_format: Zone3Format,
    /// Max active scheduled reminders (once + cron) per scope (`0..=100`, default `16`).
    #[serde(default = "default_reminder_max_per_scope")]
    pub reminder_max_per_scope: usize,
    /// Max active scheduled reminders (once + cron) per actor per scope (`0..=20`, default `3`).
    #[serde(default = "default_reminder_max_per_actor")]
    pub reminder_max_per_actor: usize,
    /// Max active recurring cron reminders per scope (`0..=50`, default `6`).
    #[serde(default = "default_reminder_max_cron_per_scope")]
    pub reminder_max_cron_per_scope: usize,
    /// Max active recurring cron reminders per actor per scope (`0..=10`, default `2`).
    #[serde(default = "default_reminder_max_cron_per_actor")]
    pub reminder_max_cron_per_actor: usize,
    /// Minimum allowed interval between consecutive cron firings (`300..=86400`, default `900`s = 15m).
    #[serde(default = "default_reminder_min_cron_interval_secs")]
    pub reminder_min_cron_interval_secs: u64,
    /// Max total firings for a single recurring cron reminder (`1..=365`, default `90`).
    #[serde(default = "default_reminder_max_cron_fires")]
    pub reminder_max_cron_fires: u32,
    /// Max days into the future a reminder or cron expiry may extend (`1..=365`, default `180`).
    #[serde(default = "default_reminder_max_horizon_days")]
    pub reminder_max_horizon_days: u32,
    /// Downtime staleness threshold (`60..=86400`, default `1800`s = 30m): overdue cron reminders older
    /// than this skip catch-up spam and advance to the next future slot.
    #[serde(default = "default_reminder_max_staleness_secs")]
    pub reminder_max_staleness_secs: u64,
    /// Max structured wire `@` mentions allowed per outbound message (`0..=5`, default `2`).
    #[serde(default = "default_outbound_max_mentions")]
    pub outbound_max_mentions: usize,
    /// Reciprocal behavior for inbound `Poke` nudges (`off` | `reciprocal_only` | `reciprocal_or_voice`).
    #[serde(default)]
    pub poke_reply_mode: PokeReplyMode,
    /// Per-actor cooldown in seconds between reciprocal pokes (`5..=3600`, default `60`).
    #[serde(default = "default_poke_cooldown_secs")]
    pub poke_cooldown_secs: u64,
    /// Enables `<0.2ms` `aho-corasick` Zone 4 group jargon glossary injection (default `true`).
    #[serde(default = "default_jargon_enabled")]
    pub jargon_enabled: bool,
    /// Maximum on-demand `read_attachment` download size in bytes (`256 KiB..=20 MiB`, default `8 MiB`).
    #[serde(default = "default_attachment_max_bytes")]
    pub attachment_max_bytes: usize,
    /// Enables optional sandboxed `ffmpeg` short-video 2×2 storyboard extraction (graceful cover fallback if absent).
    #[serde(default = "default_video_storyboard_enabled")]
    pub video_storyboard_enabled: bool,
    /// Maximum video duration eligible for storyboard extraction (`5..=120` secs, default `45`).
    #[serde(default = "default_video_max_duration_secs")]
    pub video_max_duration_secs: u32,
    /// Maximum video download size for storyboard extraction (`1 MiB..=25 MiB`, default `12 MiB`).
    #[serde(default = "default_video_max_bytes")]
    pub video_max_bytes: usize,
    /// Minimum Stage 1 probability for unaddressed ambient group slow-task delegation (`0.30..=0.98`, default `0.78`).
    #[serde(default = "default_ambient_slow_min_prob")]
    pub ambient_slow_min_prob: f64,
    /// Maximum Stage 1 entropy for unaddressed ambient group slow-task delegation (`0.10..=1.50`, default `0.55`).
    #[serde(default = "default_ambient_slow_max_entropy")]
    pub ambient_slow_max_entropy: f64,
    /// Minimum Stage 1 probability for explicitly addressed (`@bot` or `private/*`) slow-task delegation (`0.20..=0.95`, default `0.50`).
    #[serde(default = "default_addressed_slow_min_prob")]
    pub addressed_slow_min_prob: f64,
    /// Maximum Stage 1 entropy for explicitly addressed (`@bot` or `private/*`) slow-task delegation (`0.15..=1.50`, default `0.75`).
    #[serde(default = "default_addressed_slow_max_entropy")]
    pub addressed_slow_max_entropy: f64,
    /// Warm KV-Cache window in seconds for prefix-safe adaptive Zone 3 (`0` disables cold shrink; default `270`).
    #[serde(default = "default_cache_warm_window_secs")]
    pub cache_warm_window_secs: u64,
    /// Cold-start Zone 3 window size in messages (`8..=zone3_step_cap`, default `24`).
    #[serde(default = "default_zone3_cold_step_cap")]
    pub zone3_cold_step_cap: usize,
    /// Opt-in single-pass native tool loop strictly for `private/*` DMs (never `group/*`; default `false`).
    #[serde(default = "default_dm_direct_tools_enabled")]
    pub dm_direct_tools_enabled: bool,
    /// Maximum active `AgentWorkflow` cron jobs per scope (RFC-0005 §4.3; default `4`).
    #[serde(default = "default_workflow_max_per_scope")]
    pub workflow_max_per_scope: usize,
    /// Minimum interval between consecutive ticks of an `AgentWorkflow` cron (default `1800`s = 30m).
    #[serde(default = "default_workflow_min_interval_secs")]
    pub workflow_min_interval_secs: u64,
    /// Global rolling 24h cap on `AgentWorkflow` executions (default `24`).
    #[serde(default = "default_workflow_daily_runs_cap")]
    pub workflow_daily_runs_cap: usize,
    /// Optional public HTTPS/HTTP base URL for clickable `/a/:slug` artifact links in chat.
    /// When `None` (default), chat replies NEVER emit dead loopback `127.0.0.1` URLs!
    #[serde(default)]
    pub webui_public_base_url: Option<String>,
}

impl Default for ContentLimits {
    fn default() -> Self {
        Self {
            forward_max_depth: DEFAULT_FORWARD_MAX_DEPTH,
            forward_max_items: DEFAULT_FORWARD_MAX_ITEMS,
            forward_max_node_chars: DEFAULT_FORWARD_MAX_NODE_CHARS,
            forward_max_total_chars: DEFAULT_FORWARD_MAX_TOTAL_CHARS,
            reply_forward_snippet_max_chars: DEFAULT_REPLY_FORWARD_SNIPPET_MAX_CHARS,
            reply_stored_forward_snippet_max_chars: DEFAULT_REPLY_STORED_FORWARD_SNIPPET_MAX_CHARS,
            vision_max_images: DEFAULT_VISION_MAX_IMAGES,
            decision_max_images: None,
            vision_max_image_bytes: DEFAULT_VISION_MAX_IMAGE_BYTES,
            loop_guard_enabled: DEFAULT_LOOP_GUARD_ENABLED,
            loop_guard_streak_threshold: DEFAULT_LOOP_GUARD_STREAK_THRESHOLD,
            loop_guard_window_secs: DEFAULT_LOOP_GUARD_WINDOW_SECS,
            loop_guard_base_backoff_secs: DEFAULT_LOOP_GUARD_BASE_BACKOFF_SECS,
            loop_guard_exempt_trusted: DEFAULT_LOOP_GUARD_EXEMPT_TRUSTED,
            slow_budget_window_secs: DEFAULT_SLOW_BUDGET_WINDOW_SECS,
            slow_budget_max_per_scope: DEFAULT_SLOW_BUDGET_MAX_PER_SCOPE,
            slow_budget_max_per_actor: DEFAULT_SLOW_BUDGET_MAX_PER_ACTOR,
            mention_bare_aliases: DEFAULT_MENTION_BARE_ALIASES,
            time_gap_divider_secs: DEFAULT_TIME_GAP_DIVIDER_SECS,
            dynamic_quote_reply: DEFAULT_DYNAMIC_QUOTE_REPLY,
            media_caption_enabled: DEFAULT_MEDIA_CAPTION_ENABLED,
            media_caption_ambient: DEFAULT_MEDIA_CAPTION_AMBIENT,
            media_caption_max_chars: DEFAULT_MEDIA_CAPTION_MAX_CHARS,
            zone3_step_cap: DEFAULT_ZONE3_STEP_CAP,
            zone3_format: Zone3Format::Compact,
            reminder_max_per_scope: DEFAULT_REMINDER_MAX_PER_SCOPE,
            reminder_max_per_actor: DEFAULT_REMINDER_MAX_PER_ACTOR,
            reminder_max_cron_per_scope: DEFAULT_REMINDER_MAX_CRON_PER_SCOPE,
            reminder_max_cron_per_actor: DEFAULT_REMINDER_MAX_CRON_PER_ACTOR,
            reminder_min_cron_interval_secs: DEFAULT_REMINDER_MIN_CRON_INTERVAL_SECS,
            reminder_max_cron_fires: DEFAULT_REMINDER_MAX_CRON_FIRES,
            reminder_max_horizon_days: DEFAULT_REMINDER_MAX_HORIZON_DAYS,
            reminder_max_staleness_secs: DEFAULT_REMINDER_MAX_STALENESS_SECS,
            outbound_max_mentions: DEFAULT_OUTBOUND_MAX_MENTIONS,
            poke_reply_mode: PokeReplyMode::ReciprocalOnly,
            poke_cooldown_secs: DEFAULT_POKE_COOLDOWN_SECS,
            jargon_enabled: DEFAULT_JARGON_ENABLED,
            attachment_max_bytes: DEFAULT_ATTACHMENT_MAX_BYTES,
            video_storyboard_enabled: DEFAULT_VIDEO_STORYBOARD_ENABLED,
            video_max_duration_secs: DEFAULT_VIDEO_MAX_DURATION_SECS,
            video_max_bytes: DEFAULT_VIDEO_MAX_BYTES,
            ambient_slow_min_prob: DEFAULT_AMBIENT_SLOW_MIN_PROB,
            ambient_slow_max_entropy: DEFAULT_AMBIENT_SLOW_MAX_ENTROPY,
            addressed_slow_min_prob: DEFAULT_ADDRESSED_SLOW_MIN_PROB,
            addressed_slow_max_entropy: DEFAULT_ADDRESSED_SLOW_MAX_ENTROPY,
            cache_warm_window_secs: DEFAULT_CACHE_WARM_WINDOW_SECS,
            zone3_cold_step_cap: DEFAULT_ZONE3_COLD_STEP_CAP,
            dm_direct_tools_enabled: DEFAULT_DM_DIRECT_TOOLS_ENABLED,
            workflow_max_per_scope: DEFAULT_WORKFLOW_MAX_PER_SCOPE,
            workflow_min_interval_secs: DEFAULT_WORKFLOW_MIN_INTERVAL_SECS,
            workflow_daily_runs_cap: DEFAULT_WORKFLOW_DAILY_RUNS_CAP,
            webui_public_base_url: None,
        }
    }
}

/// Partial per-scope or preset override for `ContentLimits`. Any `Some(...)` field overrides
/// the parent preset or global default.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContentLimitsOverride {
    #[serde(default)]
    pub forward_max_depth: Option<usize>,
    #[serde(default)]
    pub forward_max_items: Option<usize>,
    #[serde(default)]
    pub forward_max_node_chars: Option<usize>,
    #[serde(default)]
    pub forward_max_total_chars: Option<usize>,
    #[serde(default)]
    pub reply_forward_snippet_max_chars: Option<usize>,
    #[serde(default)]
    pub reply_stored_forward_snippet_max_chars: Option<usize>,
    #[serde(default)]
    pub vision_max_images: Option<usize>,
    #[serde(default)]
    pub decision_max_images: Option<usize>,
    #[serde(default)]
    pub vision_max_image_bytes: Option<usize>,
    #[serde(default)]
    pub loop_guard_enabled: Option<bool>,
    #[serde(default)]
    pub loop_guard_streak_threshold: Option<u32>,
    #[serde(default)]
    pub loop_guard_window_secs: Option<u64>,
    #[serde(default)]
    pub loop_guard_base_backoff_secs: Option<u64>,
    #[serde(default)]
    pub loop_guard_exempt_trusted: Option<bool>,
    #[serde(default)]
    pub slow_budget_window_secs: Option<u64>,
    #[serde(default)]
    pub slow_budget_max_per_scope: Option<usize>,
    #[serde(default)]
    pub slow_budget_max_per_actor: Option<usize>,
    #[serde(default)]
    pub mention_bare_aliases: Option<bool>,
    #[serde(default)]
    pub time_gap_divider_secs: Option<u64>,
    #[serde(default)]
    pub dynamic_quote_reply: Option<bool>,
    #[serde(default)]
    pub media_caption_enabled: Option<bool>,
    #[serde(default)]
    pub media_caption_ambient: Option<bool>,
    #[serde(default)]
    pub media_caption_max_chars: Option<usize>,
    #[serde(default, alias = "zone3WarmStepCap")]
    pub zone3_step_cap: Option<usize>,
    #[serde(default)]
    pub zone3_format: Option<Zone3Format>,
    #[serde(default)]
    pub reminder_max_per_scope: Option<usize>,
    #[serde(default)]
    pub reminder_max_per_actor: Option<usize>,
    #[serde(default)]
    pub reminder_max_cron_per_scope: Option<usize>,
    #[serde(default)]
    pub reminder_max_cron_per_actor: Option<usize>,
    #[serde(default)]
    pub reminder_min_cron_interval_secs: Option<u64>,
    #[serde(default)]
    pub reminder_max_cron_fires: Option<u32>,
    #[serde(default)]
    pub reminder_max_horizon_days: Option<u32>,
    #[serde(default)]
    pub reminder_max_staleness_secs: Option<u64>,
    #[serde(default)]
    pub outbound_max_mentions: Option<usize>,
    #[serde(default)]
    pub poke_reply_mode: Option<PokeReplyMode>,
    #[serde(default)]
    pub poke_cooldown_secs: Option<u64>,
    #[serde(default)]
    pub jargon_enabled: Option<bool>,
    #[serde(default)]
    pub attachment_max_bytes: Option<usize>,
    #[serde(default)]
    pub video_storyboard_enabled: Option<bool>,
    #[serde(default)]
    pub video_max_duration_secs: Option<u32>,
    #[serde(default)]
    pub video_max_bytes: Option<usize>,
    #[serde(default)]
    pub ambient_slow_min_prob: Option<f64>,
    #[serde(default)]
    pub ambient_slow_max_entropy: Option<f64>,
    #[serde(default)]
    pub addressed_slow_min_prob: Option<f64>,
    #[serde(default)]
    pub addressed_slow_max_entropy: Option<f64>,
    #[serde(default)]
    pub cache_warm_window_secs: Option<u64>,
    #[serde(default)]
    pub zone3_cold_step_cap: Option<usize>,
    #[serde(default)]
    pub dm_direct_tools_enabled: Option<bool>,
    #[serde(default)]
    pub workflow_max_per_scope: Option<usize>,
    #[serde(default)]
    pub workflow_min_interval_secs: Option<u64>,
    #[serde(default)]
    pub workflow_daily_runs_cap: Option<usize>,
    #[serde(default)]
    pub webui_public_base_url: Option<String>,
}

impl ContentLimitsOverride {
    pub fn merge_from(&mut self, child: &Self) {
        if child.forward_max_depth.is_some() {
            self.forward_max_depth = child.forward_max_depth;
        }
        if child.forward_max_items.is_some() {
            self.forward_max_items = child.forward_max_items;
        }
        if child.forward_max_node_chars.is_some() {
            self.forward_max_node_chars = child.forward_max_node_chars;
        }
        if child.forward_max_total_chars.is_some() {
            self.forward_max_total_chars = child.forward_max_total_chars;
        }
        if child.reply_forward_snippet_max_chars.is_some() {
            self.reply_forward_snippet_max_chars = child.reply_forward_snippet_max_chars;
        }
        if child.reply_stored_forward_snippet_max_chars.is_some() {
            self.reply_stored_forward_snippet_max_chars =
                child.reply_stored_forward_snippet_max_chars;
        }
        if child.vision_max_images.is_some() {
            self.vision_max_images = child.vision_max_images;
        }
        if child.decision_max_images.is_some() {
            self.decision_max_images = child.decision_max_images;
        }
        if child.vision_max_image_bytes.is_some() {
            self.vision_max_image_bytes = child.vision_max_image_bytes;
        }
        if child.loop_guard_enabled.is_some() {
            self.loop_guard_enabled = child.loop_guard_enabled;
        }
        if child.loop_guard_streak_threshold.is_some() {
            self.loop_guard_streak_threshold = child.loop_guard_streak_threshold;
        }
        if child.loop_guard_window_secs.is_some() {
            self.loop_guard_window_secs = child.loop_guard_window_secs;
        }
        if child.loop_guard_base_backoff_secs.is_some() {
            self.loop_guard_base_backoff_secs = child.loop_guard_base_backoff_secs;
        }
        if child.loop_guard_exempt_trusted.is_some() {
            self.loop_guard_exempt_trusted = child.loop_guard_exempt_trusted;
        }
        if child.slow_budget_window_secs.is_some() {
            self.slow_budget_window_secs = child.slow_budget_window_secs;
        }
        if child.slow_budget_max_per_scope.is_some() {
            self.slow_budget_max_per_scope = child.slow_budget_max_per_scope;
        }
        if child.slow_budget_max_per_actor.is_some() {
            self.slow_budget_max_per_actor = child.slow_budget_max_per_actor;
        }
        if child.mention_bare_aliases.is_some() {
            self.mention_bare_aliases = child.mention_bare_aliases;
        }
        if child.time_gap_divider_secs.is_some() {
            self.time_gap_divider_secs = child.time_gap_divider_secs;
        }
        if child.dynamic_quote_reply.is_some() {
            self.dynamic_quote_reply = child.dynamic_quote_reply;
        }
        if child.media_caption_enabled.is_some() {
            self.media_caption_enabled = child.media_caption_enabled;
        }
        if child.media_caption_ambient.is_some() {
            self.media_caption_ambient = child.media_caption_ambient;
        }
        if child.media_caption_max_chars.is_some() {
            self.media_caption_max_chars = child.media_caption_max_chars;
        }
        if child.zone3_step_cap.is_some() {
            self.zone3_step_cap = child.zone3_step_cap;
        }
        if child.zone3_format.is_some() {
            self.zone3_format = child.zone3_format;
        }
        if child.reminder_max_per_scope.is_some() {
            self.reminder_max_per_scope = child.reminder_max_per_scope;
        }
        if child.reminder_max_per_actor.is_some() {
            self.reminder_max_per_actor = child.reminder_max_per_actor;
        }
        if child.reminder_max_cron_per_scope.is_some() {
            self.reminder_max_cron_per_scope = child.reminder_max_cron_per_scope;
        }
        if child.reminder_max_cron_per_actor.is_some() {
            self.reminder_max_cron_per_actor = child.reminder_max_cron_per_actor;
        }
        if child.reminder_min_cron_interval_secs.is_some() {
            self.reminder_min_cron_interval_secs = child.reminder_min_cron_interval_secs;
        }
        if child.reminder_max_cron_fires.is_some() {
            self.reminder_max_cron_fires = child.reminder_max_cron_fires;
        }
        if child.reminder_max_horizon_days.is_some() {
            self.reminder_max_horizon_days = child.reminder_max_horizon_days;
        }
        if child.reminder_max_staleness_secs.is_some() {
            self.reminder_max_staleness_secs = child.reminder_max_staleness_secs;
        }
        if child.outbound_max_mentions.is_some() {
            self.outbound_max_mentions = child.outbound_max_mentions;
        }
        if child.poke_reply_mode.is_some() {
            self.poke_reply_mode = child.poke_reply_mode;
        }
        if child.poke_cooldown_secs.is_some() {
            self.poke_cooldown_secs = child.poke_cooldown_secs;
        }
        if child.jargon_enabled.is_some() {
            self.jargon_enabled = child.jargon_enabled;
        }
        if child.attachment_max_bytes.is_some() {
            self.attachment_max_bytes = child.attachment_max_bytes;
        }
        if child.video_storyboard_enabled.is_some() {
            self.video_storyboard_enabled = child.video_storyboard_enabled;
        }
        if child.video_max_duration_secs.is_some() {
            self.video_max_duration_secs = child.video_max_duration_secs;
        }
        if child.video_max_bytes.is_some() {
            self.video_max_bytes = child.video_max_bytes;
        }
        if child.ambient_slow_min_prob.is_some() {
            self.ambient_slow_min_prob = child.ambient_slow_min_prob;
        }
        if child.ambient_slow_max_entropy.is_some() {
            self.ambient_slow_max_entropy = child.ambient_slow_max_entropy;
        }
        if child.addressed_slow_min_prob.is_some() {
            self.addressed_slow_min_prob = child.addressed_slow_min_prob;
        }
        if child.addressed_slow_max_entropy.is_some() {
            self.addressed_slow_max_entropy = child.addressed_slow_max_entropy;
        }
        if child.cache_warm_window_secs.is_some() {
            self.cache_warm_window_secs = child.cache_warm_window_secs;
        }
        if child.zone3_cold_step_cap.is_some() {
            self.zone3_cold_step_cap = child.zone3_cold_step_cap;
        }
        if child.dm_direct_tools_enabled.is_some() {
            self.dm_direct_tools_enabled = child.dm_direct_tools_enabled;
        }
        if child.workflow_max_per_scope.is_some() {
            self.workflow_max_per_scope = child.workflow_max_per_scope;
        }
        if child.workflow_min_interval_secs.is_some() {
            self.workflow_min_interval_secs = child.workflow_min_interval_secs;
        }
        if child.workflow_daily_runs_cap.is_some() {
            self.workflow_daily_runs_cap = child.workflow_daily_runs_cap;
        }
        if child.webui_public_base_url.is_some() {
            self.webui_public_base_url = child.webui_public_base_url.clone();
        }
    }
}

impl ContentLimits {
    /// Clamps every field within safe operational bounds so typos cannot trigger OOM or runaway recursion.
    pub fn sanitized(&self) -> Self {
        let zone3_step_cap = self.zone3_step_cap.clamp(12, HARD_CAP_ZONE3_STEP_CAP);
        let clamp_f = |v: f64, lo: f64, hi: f64, fallback: f64| -> f64 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let ambient_slow_min_prob = clamp_f(
            self.ambient_slow_min_prob,
            0.30,
            0.98,
            DEFAULT_AMBIENT_SLOW_MIN_PROB,
        );
        let ambient_slow_max_entropy = clamp_f(
            self.ambient_slow_max_entropy,
            0.10,
            1.50,
            DEFAULT_AMBIENT_SLOW_MAX_ENTROPY,
        );
        let addressed_slow_min_prob = clamp_f(
            self.addressed_slow_min_prob,
            0.20,
            0.95,
            DEFAULT_ADDRESSED_SLOW_MIN_PROB,
        );
        let addressed_slow_max_entropy = clamp_f(
            self.addressed_slow_max_entropy,
            0.15,
            1.50,
            DEFAULT_ADDRESSED_SLOW_MAX_ENTROPY,
        );
        let vision_max_images = self.vision_max_images.min(HARD_CAP_VISION_MAX_IMAGES);
        Self {
            forward_max_depth: self.forward_max_depth.clamp(1, HARD_CAP_FORWARD_MAX_DEPTH),
            forward_max_items: self.forward_max_items.clamp(1, HARD_CAP_FORWARD_MAX_ITEMS),
            forward_max_node_chars: self
                .forward_max_node_chars
                .clamp(100, HARD_CAP_FORWARD_MAX_NODE_CHARS),
            forward_max_total_chars: self
                .forward_max_total_chars
                .clamp(300, HARD_CAP_FORWARD_MAX_TOTAL_CHARS),
            reply_forward_snippet_max_chars: self
                .reply_forward_snippet_max_chars
                .clamp(120, HARD_CAP_REPLY_FORWARD_SNIPPET_MAX_CHARS),
            reply_stored_forward_snippet_max_chars: self
                .reply_stored_forward_snippet_max_chars
                .clamp(120, HARD_CAP_REPLY_STORED_FORWARD_SNIPPET_MAX_CHARS),
            vision_max_images,
            decision_max_images: self
                .decision_max_images
                .map(|n| n.min(HARD_CAP_VISION_MAX_IMAGES)),
            vision_max_image_bytes: self
                .vision_max_image_bytes
                .clamp(256 * 1024, HARD_CAP_VISION_MAX_IMAGE_BYTES),
            loop_guard_enabled: self.loop_guard_enabled,
            loop_guard_streak_threshold: self
                .loop_guard_streak_threshold
                .clamp(2, HARD_CAP_LOOP_GUARD_STREAK_THRESHOLD),
            loop_guard_window_secs: self
                .loop_guard_window_secs
                .clamp(5, HARD_CAP_LOOP_GUARD_WINDOW_SECS),
            loop_guard_base_backoff_secs: self
                .loop_guard_base_backoff_secs
                .clamp(5, HARD_CAP_LOOP_GUARD_BASE_BACKOFF_SECS),
            loop_guard_exempt_trusted: self.loop_guard_exempt_trusted,
            slow_budget_window_secs: self
                .slow_budget_window_secs
                .clamp(30, HARD_CAP_SLOW_BUDGET_WINDOW_SECS),
            slow_budget_max_per_scope: self
                .slow_budget_max_per_scope
                .clamp(1, HARD_CAP_SLOW_BUDGET_MAX_PER_SCOPE),
            slow_budget_max_per_actor: self
                .slow_budget_max_per_actor
                .clamp(1, HARD_CAP_SLOW_BUDGET_MAX_PER_ACTOR),
            mention_bare_aliases: self.mention_bare_aliases,
            time_gap_divider_secs: if self.time_gap_divider_secs == 0 {
                0
            } else {
                self.time_gap_divider_secs
                    .clamp(60, HARD_CAP_TIME_GAP_DIVIDER_SECS)
            },
            dynamic_quote_reply: self.dynamic_quote_reply,
            media_caption_enabled: self.media_caption_enabled,
            media_caption_ambient: self.media_caption_ambient,
            media_caption_max_chars: self
                .media_caption_max_chars
                .clamp(20, HARD_CAP_MEDIA_CAPTION_MAX_CHARS),
            zone3_step_cap,
            zone3_format: self.zone3_format,
            reminder_max_per_scope: self
                .reminder_max_per_scope
                .min(HARD_CAP_REMINDER_MAX_PER_SCOPE),
            reminder_max_per_actor: self
                .reminder_max_per_actor
                .min(HARD_CAP_REMINDER_MAX_PER_ACTOR),
            reminder_max_cron_per_scope: self
                .reminder_max_cron_per_scope
                .min(HARD_CAP_REMINDER_MAX_CRON_PER_SCOPE),
            reminder_max_cron_per_actor: self
                .reminder_max_cron_per_actor
                .min(HARD_CAP_REMINDER_MAX_CRON_PER_ACTOR),
            reminder_min_cron_interval_secs: self.reminder_min_cron_interval_secs.clamp(
                HARD_MIN_REMINDER_CRON_INTERVAL_SECS,
                HARD_CAP_REMINDER_MIN_CRON_INTERVAL_SECS,
            ),
            reminder_max_cron_fires: self
                .reminder_max_cron_fires
                .clamp(1, HARD_CAP_REMINDER_MAX_CRON_FIRES),
            reminder_max_horizon_days: self
                .reminder_max_horizon_days
                .clamp(1, HARD_CAP_REMINDER_MAX_HORIZON_DAYS),
            reminder_max_staleness_secs: self
                .reminder_max_staleness_secs
                .clamp(60, HARD_CAP_REMINDER_MAX_STALENESS_SECS),
            outbound_max_mentions: self
                .outbound_max_mentions
                .min(HARD_CAP_OUTBOUND_MAX_MENTIONS),
            poke_reply_mode: self.poke_reply_mode,
            poke_cooldown_secs: self
                .poke_cooldown_secs
                .clamp(5, HARD_CAP_POKE_COOLDOWN_SECS),
            jargon_enabled: self.jargon_enabled,
            attachment_max_bytes: self
                .attachment_max_bytes
                .clamp(256 * 1024, HARD_CAP_ATTACHMENT_MAX_BYTES),
            video_storyboard_enabled: self.video_storyboard_enabled,
            video_max_duration_secs: self
                .video_max_duration_secs
                .clamp(5, HARD_CAP_VIDEO_MAX_DURATION_SECS),
            video_max_bytes: self
                .video_max_bytes
                .clamp(1024 * 1024, HARD_CAP_VIDEO_MAX_BYTES),
            ambient_slow_min_prob,
            ambient_slow_max_entropy,
            addressed_slow_min_prob,
            addressed_slow_max_entropy,
            cache_warm_window_secs: self
                .cache_warm_window_secs
                .min(HARD_CAP_CACHE_WARM_WINDOW_SECS),
            zone3_cold_step_cap: self.zone3_cold_step_cap.clamp(8, zone3_step_cap),
            dm_direct_tools_enabled: self.dm_direct_tools_enabled,
            workflow_max_per_scope: self
                .workflow_max_per_scope
                .clamp(1, HARD_CAP_WORKFLOW_MAX_PER_SCOPE),
            workflow_min_interval_secs: self.workflow_min_interval_secs.clamp(
                HARD_MIN_WORKFLOW_INTERVAL_SECS,
                HARD_CAP_WORKFLOW_INTERVAL_SECS,
            ),
            workflow_daily_runs_cap: self
                .workflow_daily_runs_cap
                .clamp(1, HARD_CAP_WORKFLOW_DAILY_RUNS),
            webui_public_base_url: sanitize_public_base_url(self.webui_public_base_url.as_deref()),
        }
    }

    pub fn apply_override(&self, ov: &ContentLimitsOverride) -> Self {
        let mut next = self.clone();
        if let Some(v) = ov.forward_max_depth {
            next.forward_max_depth = v;
        }
        if let Some(v) = ov.forward_max_items {
            next.forward_max_items = v;
        }
        if let Some(v) = ov.forward_max_node_chars {
            next.forward_max_node_chars = v;
        }
        if let Some(v) = ov.forward_max_total_chars {
            next.forward_max_total_chars = v;
        }
        if let Some(v) = ov.reply_forward_snippet_max_chars {
            next.reply_forward_snippet_max_chars = v;
        }
        if let Some(v) = ov.reply_stored_forward_snippet_max_chars {
            next.reply_stored_forward_snippet_max_chars = v;
        }
        if let Some(v) = ov.vision_max_images {
            next.vision_max_images = v;
        }
        if let Some(v) = ov.decision_max_images {
            next.decision_max_images = Some(v);
        }
        if let Some(v) = ov.vision_max_image_bytes {
            next.vision_max_image_bytes = v;
        }
        if let Some(v) = ov.loop_guard_enabled {
            next.loop_guard_enabled = v;
        }
        if let Some(v) = ov.loop_guard_streak_threshold {
            next.loop_guard_streak_threshold = v;
        }
        if let Some(v) = ov.loop_guard_window_secs {
            next.loop_guard_window_secs = v;
        }
        if let Some(v) = ov.loop_guard_base_backoff_secs {
            next.loop_guard_base_backoff_secs = v;
        }
        if let Some(v) = ov.loop_guard_exempt_trusted {
            next.loop_guard_exempt_trusted = v;
        }
        if let Some(v) = ov.slow_budget_window_secs {
            next.slow_budget_window_secs = v;
        }
        if let Some(v) = ov.slow_budget_max_per_scope {
            next.slow_budget_max_per_scope = v;
        }
        if let Some(v) = ov.slow_budget_max_per_actor {
            next.slow_budget_max_per_actor = v;
        }
        if let Some(v) = ov.mention_bare_aliases {
            next.mention_bare_aliases = v;
        }
        if let Some(v) = ov.time_gap_divider_secs {
            next.time_gap_divider_secs = v;
        }
        if let Some(v) = ov.dynamic_quote_reply {
            next.dynamic_quote_reply = v;
        }
        if let Some(v) = ov.media_caption_enabled {
            next.media_caption_enabled = v;
        }
        if let Some(v) = ov.media_caption_ambient {
            next.media_caption_ambient = v;
        }
        if let Some(v) = ov.media_caption_max_chars {
            next.media_caption_max_chars = v;
        }
        if let Some(v) = ov.zone3_step_cap {
            next.zone3_step_cap = v;
        }
        if let Some(v) = ov.zone3_format {
            next.zone3_format = v;
        }
        if let Some(v) = ov.reminder_max_per_scope {
            next.reminder_max_per_scope = v;
        }
        if let Some(v) = ov.reminder_max_per_actor {
            next.reminder_max_per_actor = v;
        }
        if let Some(v) = ov.reminder_max_cron_per_scope {
            next.reminder_max_cron_per_scope = v;
        }
        if let Some(v) = ov.reminder_max_cron_per_actor {
            next.reminder_max_cron_per_actor = v;
        }
        if let Some(v) = ov.reminder_min_cron_interval_secs {
            next.reminder_min_cron_interval_secs = v;
        }
        if let Some(v) = ov.reminder_max_cron_fires {
            next.reminder_max_cron_fires = v;
        }
        if let Some(v) = ov.reminder_max_horizon_days {
            next.reminder_max_horizon_days = v;
        }
        if let Some(v) = ov.reminder_max_staleness_secs {
            next.reminder_max_staleness_secs = v;
        }
        if let Some(v) = ov.outbound_max_mentions {
            next.outbound_max_mentions = v;
        }
        if let Some(v) = ov.poke_reply_mode {
            next.poke_reply_mode = v;
        }
        if let Some(v) = ov.poke_cooldown_secs {
            next.poke_cooldown_secs = v;
        }
        if let Some(v) = ov.jargon_enabled {
            next.jargon_enabled = v;
        }
        if let Some(v) = ov.attachment_max_bytes {
            next.attachment_max_bytes = v;
        }
        if let Some(v) = ov.video_storyboard_enabled {
            next.video_storyboard_enabled = v;
        }
        if let Some(v) = ov.video_max_duration_secs {
            next.video_max_duration_secs = v;
        }
        if let Some(v) = ov.video_max_bytes {
            next.video_max_bytes = v;
        }
        if let Some(v) = ov.ambient_slow_min_prob {
            next.ambient_slow_min_prob = v;
        }
        if let Some(v) = ov.ambient_slow_max_entropy {
            next.ambient_slow_max_entropy = v;
        }
        if let Some(v) = ov.addressed_slow_min_prob {
            next.addressed_slow_min_prob = v;
        }
        if let Some(v) = ov.addressed_slow_max_entropy {
            next.addressed_slow_max_entropy = v;
        }
        if let Some(v) = ov.cache_warm_window_secs {
            next.cache_warm_window_secs = v;
        }
        if let Some(v) = ov.zone3_cold_step_cap {
            next.zone3_cold_step_cap = v;
        }
        if let Some(v) = ov.dm_direct_tools_enabled {
            next.dm_direct_tools_enabled = v;
        }
        if let Some(v) = ov.workflow_max_per_scope {
            next.workflow_max_per_scope = v;
        }
        if let Some(v) = ov.workflow_min_interval_secs {
            next.workflow_min_interval_secs = v;
        }
        if let Some(v) = ov.workflow_daily_runs_cap {
            next.workflow_daily_runs_cap = v;
        }
        if let Some(ref v) = ov.webui_public_base_url {
            next.webui_public_base_url = Some(v.clone());
        }
        next.sanitized()
    }

    pub fn with_env_overrides(&self) -> Self {
        self.with_env_overrides_using(|k| env::var(k).ok())
    }

    pub fn with_env_overrides_using<F>(&self, get_env: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let parse_usize = |key: &str| -> Option<usize> {
            get_env(key)
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|s| s.parse::<usize>().ok())
        };
        let parse_u32 = |key: &str| -> Option<u32> {
            get_env(key)
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|s| s.parse::<u32>().ok())
        };
        let parse_u64 = |key: &str| -> Option<u64> {
            get_env(key)
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|s| s.parse::<u64>().ok())
        };
        let parse_f64 = |key: &str| -> Option<f64> {
            get_env(key)
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
        };
        let parse_bool = |key: &str| -> Option<bool> {
            match get_env(key)
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("1" | "true" | "yes" | "on") => Some(true),
                Some("0" | "false" | "no" | "off") => Some(false),
                _ => None,
            }
        };
        let ov = ContentLimitsOverride {
            forward_max_depth: parse_usize("JUST_MARTIN_FORWARD_MAX_DEPTH"),
            forward_max_items: parse_usize("JUST_MARTIN_FORWARD_MAX_ITEMS"),
            forward_max_node_chars: parse_usize("JUST_MARTIN_FORWARD_MAX_NODE_CHARS"),
            forward_max_total_chars: parse_usize("JUST_MARTIN_FORWARD_MAX_TOTAL_CHARS"),
            reply_forward_snippet_max_chars: parse_usize(
                "JUST_MARTIN_REPLY_FORWARD_SNIPPET_MAX_CHARS",
            ),
            reply_stored_forward_snippet_max_chars: parse_usize(
                "JUST_MARTIN_REPLY_STORED_FORWARD_SNIPPET_MAX_CHARS",
            ),
            vision_max_images: parse_usize("JUST_MARTIN_VISION_MAX_IMAGES"),
            decision_max_images: parse_usize("JUST_MARTIN_DECISION_MAX_IMAGES"),
            vision_max_image_bytes: parse_usize("JUST_MARTIN_VISION_MAX_IMAGE_BYTES"),
            loop_guard_enabled: parse_bool("JUST_MARTIN_LOOP_GUARD_ENABLED"),
            loop_guard_streak_threshold: parse_u32("JUST_MARTIN_LOOP_GUARD_STREAK_THRESHOLD"),
            loop_guard_window_secs: parse_u64("JUST_MARTIN_LOOP_GUARD_WINDOW_SECS"),
            loop_guard_base_backoff_secs: parse_u64("JUST_MARTIN_LOOP_GUARD_BASE_BACKOFF_SECS"),
            loop_guard_exempt_trusted: parse_bool("JUST_MARTIN_LOOP_GUARD_EXEMPT_TRUSTED"),
            slow_budget_window_secs: parse_u64("JUST_MARTIN_SLOW_BUDGET_WINDOW_SECS"),
            slow_budget_max_per_scope: parse_usize("JUST_MARTIN_SLOW_BUDGET_MAX_PER_SCOPE"),
            slow_budget_max_per_actor: parse_usize("JUST_MARTIN_SLOW_BUDGET_MAX_PER_ACTOR"),
            mention_bare_aliases: parse_bool("JUST_MARTIN_MENTION_BARE_ALIASES"),
            time_gap_divider_secs: parse_u64("JUST_MARTIN_TIME_GAP_DIVIDER_SECS"),
            dynamic_quote_reply: parse_bool("JUST_MARTIN_DYNAMIC_QUOTE_REPLY"),
            media_caption_enabled: parse_bool("JUST_MARTIN_MEDIA_CAPTION_ENABLED"),
            media_caption_ambient: parse_bool("JUST_MARTIN_MEDIA_CAPTION_AMBIENT"),
            media_caption_max_chars: parse_usize("JUST_MARTIN_MEDIA_CAPTION_MAX_CHARS"),
            zone3_step_cap: parse_usize("JUST_MARTIN_ZONE3_STEP_CAP"),
            zone3_format: get_env("JUST_MARTIN_ZONE3_FORMAT")
                .as_deref()
                .and_then(Zone3Format::parse),
            reminder_max_per_scope: parse_usize("JUST_MARTIN_REMINDER_MAX_PER_SCOPE"),
            reminder_max_per_actor: parse_usize("JUST_MARTIN_REMINDER_MAX_PER_ACTOR"),
            reminder_max_cron_per_scope: parse_usize("JUST_MARTIN_REMINDER_MAX_CRON_PER_SCOPE"),
            reminder_max_cron_per_actor: parse_usize("JUST_MARTIN_REMINDER_MAX_CRON_PER_ACTOR"),
            reminder_min_cron_interval_secs: parse_u64(
                "JUST_MARTIN_REMINDER_MIN_CRON_INTERVAL_SECS",
            ),
            reminder_max_cron_fires: parse_u32("JUST_MARTIN_REMINDER_MAX_CRON_FIRES"),
            reminder_max_horizon_days: parse_u32("JUST_MARTIN_REMINDER_MAX_HORIZON_DAYS"),
            reminder_max_staleness_secs: parse_u64("JUST_MARTIN_REMINDER_MAX_STALENESS_SECS"),
            outbound_max_mentions: parse_usize("JUST_MARTIN_OUTBOUND_MAX_MENTIONS"),
            poke_reply_mode: get_env("JUST_MARTIN_POKE_REPLY_MODE")
                .as_deref()
                .and_then(PokeReplyMode::parse),
            poke_cooldown_secs: parse_u64("JUST_MARTIN_POKE_COOLDOWN_SECS"),
            jargon_enabled: parse_bool("JUST_MARTIN_JARGON_ENABLED"),
            attachment_max_bytes: parse_usize("JUST_MARTIN_ATTACHMENT_MAX_BYTES"),
            video_storyboard_enabled: parse_bool("JUST_MARTIN_VIDEO_STORYBOARD_ENABLED"),
            video_max_duration_secs: parse_u32("JUST_MARTIN_VIDEO_MAX_DURATION_SECS"),
            video_max_bytes: parse_usize("JUST_MARTIN_VIDEO_MAX_BYTES"),
            ambient_slow_min_prob: parse_f64("JUST_MARTIN_AMBIENT_SLOW_MIN_PROB"),
            ambient_slow_max_entropy: parse_f64("JUST_MARTIN_AMBIENT_SLOW_MAX_ENTROPY"),
            addressed_slow_min_prob: parse_f64("JUST_MARTIN_ADDRESSED_SLOW_MIN_PROB"),
            addressed_slow_max_entropy: parse_f64("JUST_MARTIN_ADDRESSED_SLOW_MAX_ENTROPY"),
            cache_warm_window_secs: parse_u64("JUST_MARTIN_CACHE_WARM_WINDOW_SECS"),
            zone3_cold_step_cap: parse_usize("JUST_MARTIN_ZONE3_COLD_STEP_CAP"),
            dm_direct_tools_enabled: parse_bool("JUST_MARTIN_DM_DIRECT_TOOLS_ENABLED"),
            workflow_max_per_scope: parse_usize("JUST_MARTIN_WORKFLOW_MAX_PER_SCOPE"),
            workflow_min_interval_secs: parse_u64("JUST_MARTIN_WORKFLOW_MIN_INTERVAL_SECS"),
            workflow_daily_runs_cap: parse_usize("JUST_MARTIN_WORKFLOW_DAILY_RUNS_CAP"),
            webui_public_base_url: get_env("JUST_MARTIN_WEBUI_PUBLIC_BASE_URL")
                .or_else(|| get_env("WEBUI_PUBLIC_BASE_URL"))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        };
        self.apply_override(&ov)
    }

    /// Effective number of inline images sent to Stage 1 decision gate (`<= vision_max_images`).
    pub fn effective_decision_max_images(&self) -> usize {
        self.decision_max_images
            .unwrap_or(self.vision_max_images)
            .min(self.vision_max_images)
    }

    /// Max allowed length of a base64 `data:image/...;base64,...` URI matching `vision_max_image_bytes`.
    pub fn max_data_uri_len(&self) -> usize {
        self.vision_max_image_bytes
            .div_ceil(3)
            .saturating_mul(4)
            .saturating_add(512)
    }
}

/// Token pricing metadata ($ per 1,000,000 tokens) attached to a model profile for
/// integer micro-USD cost telemetry (`$1.00 = 1_000_000 micro-USD`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPricingConfig {
    #[serde(default)]
    pub input_per_1m_usd: f64,
    #[serde(default)]
    pub cached_input_per_1m_usd: f64,
    #[serde(default)]
    pub cache_write_per_1m_usd: f64,
    #[serde(default)]
    pub output_per_1m_usd: f64,
}

impl ModelPricingConfig {
    /// Estimates cost in integer micro-USD (`$1 = 1_000_000`), treating `cached_tokens` as a subset
    /// of `input_tokens` so uncached prompt tokens are never double-billed.
    pub fn estimate_cost_micro_usd(
        &self,
        input_tokens: u32,
        cached_tokens: u32,
        cache_write_tokens: u32,
        output_tokens: u32,
    ) -> i64 {
        let clamped_cached = cached_tokens.min(input_tokens);
        let uncached_input = input_tokens.saturating_sub(clamped_cached);
        let in_rate = self.input_per_1m_usd.max(0.0);
        let cached_rate = self.cached_input_per_1m_usd.max(0.0);
        let write_rate = self.cache_write_per_1m_usd.max(0.0);
        let out_rate = self.output_per_1m_usd.max(0.0);
        // Since 1 USD = 1_000_000 micro-USD, `$rate / 1_000_000 tokens == rate micro-USD / token`!
        let total = (f64::from(uncached_input) * in_rate)
            + (f64::from(clamped_cached) * cached_rate)
            + (f64::from(cache_write_tokens) * write_rate)
            + (f64::from(output_tokens) * out_rate);
        if !total.is_finite() || total <= 0.0 {
            0
        } else {
            total.round().min(i64::MAX as f64) as i64
        }
    }
}

/// Action taken when daily estimated spend exceeds configured `TelemetryBudgetConfig` caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetExceededPolicy {
    #[default]
    AlertOnly,
    ShedBackgroundAndSlow,
}

impl BudgetExceededPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "alert_only" | "alert" => Some(Self::AlertOnly),
            "shed_background_and_slow" | "shed" => Some(Self::ShedBackgroundAndSlow),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AlertOnly => "alert_only",
            Self::ShedBackgroundAndSlow => "shed_background_and_slow",
        }
    }
}

fn default_alert_cache_hit_floor_pct() -> f64 {
    40.0
}
fn default_raw_log_retention_days() -> u32 {
    30
}
fn default_rollup_retention_days() -> u32 {
    90
}

/// Telemetry retention, cache-hit alert floor, and daily USD spend guardrails (RFC-0004 Pillar 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetryBudgetConfig {
    #[serde(default)]
    pub global_daily_usd: Option<f64>,
    #[serde(default)]
    pub per_scope_daily_usd: Option<f64>,
    #[serde(default = "default_alert_cache_hit_floor_pct")]
    pub alert_cache_hit_floor_pct: f64,
    #[serde(default)]
    pub on_budget_exceeded: BudgetExceededPolicy,
    #[serde(default = "default_raw_log_retention_days")]
    pub raw_log_retention_days: u32,
    #[serde(default = "default_rollup_retention_days")]
    pub rollup_retention_days: u32,
}

impl Default for TelemetryBudgetConfig {
    fn default() -> Self {
        Self {
            global_daily_usd: None,
            per_scope_daily_usd: None,
            alert_cache_hit_floor_pct: default_alert_cache_hit_floor_pct(),
            on_budget_exceeded: BudgetExceededPolicy::AlertOnly,
            raw_log_retention_days: default_raw_log_retention_days(),
            rollup_retention_days: default_rollup_retention_days(),
        }
    }
}

impl TelemetryBudgetConfig {
    pub fn sanitized(&self) -> Self {
        let clamp_usd = |v: Option<f64>| {
            v.filter(|x| x.is_finite() && *x > 0.0)
                .map(|x| x.min(10_000.0))
        };
        Self {
            global_daily_usd: clamp_usd(self.global_daily_usd),
            per_scope_daily_usd: clamp_usd(self.per_scope_daily_usd),
            alert_cache_hit_floor_pct: if self.alert_cache_hit_floor_pct.is_finite() {
                self.alert_cache_hit_floor_pct.clamp(0.0, 99.0)
            } else {
                default_alert_cache_hit_floor_pct()
            },
            on_budget_exceeded: self.on_budget_exceeded,
            raw_log_retention_days: self.raw_log_retention_days.clamp(1, 365),
            rollup_retention_days: self.rollup_retention_days.clamp(7, 730),
        }
    }

    pub fn with_env_overrides(&self) -> Self {
        self.with_env_overrides_using(|k| env::var(k).ok())
    }

    pub fn with_env_overrides_using<F>(&self, get_env: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut next = self.clone();
        if let Some(v) =
            get_env("JUST_MARTIN_DAILY_BUDGET_USD").and_then(|s| s.trim().parse::<f64>().ok())
        {
            next.global_daily_usd = if v <= 0.0 { None } else { Some(v) };
        }
        if let Some(v) =
            get_env("JUST_MARTIN_SCOPE_DAILY_BUDGET_USD").and_then(|s| s.trim().parse::<f64>().ok())
        {
            next.per_scope_daily_usd = if v <= 0.0 { None } else { Some(v) };
        }
        if let Some(v) =
            get_env("JUST_MARTIN_CACHE_ALERT_FLOOR_PCT").and_then(|s| s.trim().parse::<f64>().ok())
        {
            next.alert_cache_hit_floor_pct = v;
        }
        if let Some(pol) = get_env("JUST_MARTIN_BUDGET_POLICY")
            .as_deref()
            .and_then(BudgetExceededPolicy::parse)
        {
            next.on_budget_exceeded = pol;
        }
        next.sanitized()
    }

    pub fn global_daily_micro_usd(&self) -> Option<i64> {
        self.global_daily_usd
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| (v * 1_000_000.0).round() as i64)
    }

    pub fn per_scope_daily_micro_usd(&self) -> Option<i64> {
        self.per_scope_daily_usd
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| (v * 1_000_000.0).round() as i64)
    }
}

/// Optional isolated compute sandbox configuration (`SandboxSeam`, RFC-0005 §5.1; disabled by default).
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Backend kind: `"docker"`, `"e2b"`, or `"daytona"`.
    #[serde(default)]
    pub backend: Option<String>,
    /// Cloud sandbox HTTP API endpoint (required for `"e2b"` / `"daytona"`).
    #[serde(default)]
    pub endpoint: Option<String>,
    /// Env var supplying API key for `"e2b"` / `"daytona"`.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Container image (Docker, e.g. `"python:3.12-slim"`) or template ID (E2B / Daytona).
    #[serde(default)]
    pub image_or_template: Option<String>,
    /// Base directory for per-scope local sandbox workspaces (default `"data/sandboxes"`).
    #[serde(default)]
    pub workspace_root: Option<String>,
    #[serde(default = "default_sandbox_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_sandbox_memory_mb")]
    pub memory_mb: u32,
    #[serde(default = "default_sandbox_cpus")]
    pub cpus: f32,
    #[serde(default = "default_sandbox_pids_limit")]
    pub pids_limit: u32,
    /// When true, Owner private DMs may explicitly request `--network=bridge` under CaMeL control.
    #[serde(default)]
    pub allow_owner_network_egress: bool,
}

fn default_sandbox_timeout_secs() -> u64 {
    30
}
fn default_sandbox_memory_mb() -> u32 {
    256
}
fn default_sandbox_cpus() -> f32 {
    1.0
}
fn default_sandbox_pids_limit() -> u32 {
    64
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: None,
            endpoint: None,
            api_key_env: None,
            image_or_template: None,
            workspace_root: None,
            timeout_secs: default_sandbox_timeout_secs(),
            memory_mb: default_sandbox_memory_mb(),
            cpus: default_sandbox_cpus(),
            pids_limit: default_sandbox_pids_limit(),
            allow_owner_network_egress: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelQuirksConfig {
    pub decision_router: DecisionRouterConfig,
    /// Global default content, merged-forward, and Vision media budgets (overridable via env vars
    /// and per-scope mask JSON files).
    #[serde(default)]
    pub limits: ContentLimits,
    /// Optional telemetry retention, cache-hit alert floor, and daily USD budget guardrails (RFC-0004 Pillar 2).
    #[serde(default)]
    pub telemetry: TelemetryBudgetConfig,
    /// Optional isolated compute sandbox (`SandboxSeam`, RFC-0005 §5.1; disabled by default).
    #[serde(default)]
    pub sandbox: SandboxConfig,
    /// Reusable custom gateway definitions (One API / New API / OpenRouter / LiteLLM / local vLLM & Ollama).
    #[serde(default)]
    pub gateways: HashMap<String, GatewayConfig>,
    #[serde(default)]
    pub roles: RoleRoutingConfig,
    pub profiles: HashMap<String, ProfileConfig>,
}

/// Reusable upstream gateway / relay configuration shared by any number of profiles.
/// Secrets stay in environment variables via `apiKeyEnv` and `headerEnvs`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GatewayConfig {
    /// Default wire protocol (`openai-compatible`, `anthropic-compatible`, `openai-transcribe`,
    /// `chat-audio`, `openai-embeddings`, `tavily`, `brave`, `searxng`, `perplexity-agent`).
    #[serde(default)]
    pub protocol: Option<String>,
    /// Base URL (e.g. `https://openrouter.ai/api/v1` or `http://127.0.0.1:11434/v1`).
    /// Standard protocol paths (`/chat/completions`, `/messages`, `/audio/transcriptions`, `/search`)
    /// are appended automatically unless already present.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional env var supplying `base_url` (e.g. `CUSTOM_GATEWAY_BASE_URL`, `LOCAL_VLLM_BASE_URL`).
    #[serde(default)]
    pub base_url_env: Option<String>,
    /// Optional env var supplying the API key / Bearer token.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// When `true` (e.g. local Ollama / vLLM), profiles activate even if `apiKeyEnv` is unset.
    #[serde(default)]
    pub auth_optional: bool,
    /// Static custom HTTP headers (e.g. `HTTP-Referer`, `X-Title`, `anthropic-beta`).
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Env-backed custom HTTP headers (`headerName -> ENV_VAR_NAME`, e.g. Azure `api-key`).
    #[serde(default)]
    pub header_envs: HashMap<String, String>,
    /// Extra top-level JSON fields merged into outbound LLM request bodies (e.g. `provider`, `reasoning_effort`).
    #[serde(default)]
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoleBinding {
    pub primary: String,
    #[serde(default)]
    pub fallback_chain: Vec<String>,
}

impl RoleBinding {
    pub fn ordered_profile_ids(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + self.fallback_chain.len());
        if !self.primary.trim().is_empty() {
            out.push(self.primary.clone());
        }
        for id in &self.fallback_chain {
            if !id.trim().is_empty() && !out.contains(id) {
                out.push(id.clone());
            }
        }
        out
    }
}

/// Declarative per-capability model & external-service bindings.
/// Each role resolves an ordered `primary + fallbackChain` against `ModelQuirksConfig::profiles`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoleRoutingConfig {
    pub voice_fast: Option<RoleBinding>,
    pub fast_tools: Option<RoleBinding>,
    pub planner_strong: Option<RoleBinding>,
    pub vision: Option<RoleBinding>,
    pub dreaming: Option<RoleBinding>,
    pub asr: Option<RoleBinding>,
    pub search: Option<RoleBinding>,
    pub embedding: Option<RoleBinding>,
    pub tts: Option<RoleBinding>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionRouterConfig {
    pub primary: String,
    #[serde(default)]
    pub fallback_chain: Vec<String>,
    #[serde(default = "default_deadline_ms")]
    pub live_deadline_ms: u64,
    #[serde(default)]
    pub circuit_breaker: CircuitBreakerConfig,
}

fn default_deadline_ms() -> u64 {
    300
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CircuitBreakerConfig {
    #[serde(default = "default_failure_ratio")]
    pub failure_ratio_threshold: f64,
    #[serde(default = "default_window_seconds")]
    pub window_seconds: u64,
    #[serde(default = "default_open_duration_ms")]
    pub open_duration_ms: u64,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_ratio_threshold: default_failure_ratio(),
            window_seconds: default_window_seconds(),
            open_duration_ms: default_open_duration_ms(),
        }
    }
}

fn default_failure_ratio() -> f64 {
    0.3
}
fn default_window_seconds() -> u64 {
    20
}
fn default_open_duration_ms() -> u64 {
    30_000
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationEntry {
    pub method: Option<String>,
    #[serde(default = "default_one")]
    pub a: f64,
    #[serde(default)]
    pub b: f64,
    pub target_fpr_threshold: Option<f64>,
    pub max_entropy: Option<f64>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfileConfig {
    /// Wire protocol; optional when inheriting `protocol` from a named `gateway`.
    #[serde(default)]
    pub kind: String,
    /// Optional reference into `ModelQuirksConfig::gateways` to inherit `protocol`, `baseUrl`, `apiKeyEnv`, `headers`, `extraBody`.
    #[serde(default)]
    pub gateway: Option<String>,
    /// Explicit full endpoint URL (overrides `baseUrl` / `gateway.baseUrl`).
    pub endpoint: Option<String>,
    /// Optional env var supplying the full endpoint URL (e.g. `SEARXNG_ENDPOINT`).
    #[serde(default)]
    pub endpoint_env: Option<String>,
    /// Optional base URL (standard protocol path appended automatically).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional env var supplying `base_url`.
    #[serde(default)]
    pub base_url_env: Option<String>,
    /// Env var supplying the provider API key (secrets never live in JSON files).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// When `true`, profile activates even if `apiKeyEnv` is unset (e.g. local Ollama / vLLM).
    #[serde(default)]
    pub auth_optional: bool,
    pub model: Option<String>,
    /// Optional env var overriding `model` (e.g. `MODEL_VOICE_FAST`, `LOCAL_DECISION_MODEL`).
    #[serde(default)]
    pub model_env: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub header_envs: HashMap<String, String>,
    #[serde(default)]
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub supports_native_batch: bool,
    #[serde(default = "default_batch")]
    pub max_batch_questions: usize,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub disable_thinking: bool,
    #[serde(default = "default_one")]
    pub request_temperature: f64,
    #[serde(default = "default_one")]
    pub logit_temperature: f64,
    #[serde(default = "default_top_logprobs")]
    pub top_logprobs: u8,
    #[serde(default = "default_max_unassigned")]
    pub max_unassigned_mass: f64,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub supports_prefix_caching: bool,
    #[serde(default)]
    pub cache_control_breakpoints: Vec<String>,
    #[serde(default)]
    pub max_tool_steps: Option<usize>,
    /// Optional ISO-639-1 language hint for ASR profiles (e.g. `"zh"`, `"en"`).
    #[serde(default)]
    pub language: Option<String>,
    /// For `chat-audio` ASR profiles: also request compact tone/emotion tag alongside transcript.
    #[serde(default)]
    pub extract_tone: bool,
    /// For search profiles (e.g. Tavily): `"basic"` or `"advanced"`.
    #[serde(default)]
    pub search_depth: Option<String>,
    /// Optional MRL output vector dimension for `openai-embeddings` profiles (clamped to `64..=1536`, e.g. `512`).
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// Per-profile minimum cosine similarity threshold for hybrid vector recall (candidates below are discarded before fusion).
    #[serde(default)]
    pub min_cosine: Option<f32>,
    /// Optional instruction prefix prepended to queries for asymmetric embedding models (e.g. `Qwen3-Embedding`).
    #[serde(default)]
    pub query_prefix: Option<String>,
    /// Optional instruction prefix prepended to wiki documents when embedding.
    #[serde(default)]
    pub document_prefix: Option<String>,
    /// Optional per-profile request timeout override in milliseconds.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Optional token pricing ($ per 1M tokens) for exact micro-USD telemetry cost estimation (RFC-0004 Pillar 2).
    #[serde(default)]
    pub pricing: Option<ModelPricingConfig>,
    #[serde(default)]
    pub calibration: HashMap<String, CalibrationEntry>,
}

/// Fully resolved profile after merging inherited `GatewayConfig` defaults and environment lookups.
#[derive(Debug, Clone)]
pub struct ResolvedProfile {
    pub profile_id: String,
    pub kind: String,
    pub endpoint: String,
    pub api_key: String,
    pub api_key_env: Option<String>,
    pub model: Option<String>,
    pub headers: Vec<(String, String)>,
    pub extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub timeout_ms: Option<u64>,
}

/// Joins a gateway `base_url` with the protocol's standard API path unless `base_url` already
/// targets that path (or another explicit API endpoint suffix).
pub fn join_protocol_url(base_url: &str, protocol: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    let already_endpoint = [
        "/chat/completions",
        "/messages",
        "/audio/transcriptions",
        "/audio/speech",
        "/embeddings",
        "/decisions",
        "/systemone",
        "/decide",
        "/agent",
        "/search",
        "/llm/context",
    ]
    .iter()
    .any(|suffix| lower.ends_with(suffix));
    if already_endpoint {
        return trimmed.to_string();
    }
    match protocol {
        "openai-compatible" | "chat-audio" | "llm-as-jev" => format!("{trimmed}/chat/completions"),
        "anthropic-compatible" => format!("{trimmed}/messages"),
        "openai-transcribe" => format!("{trimmed}/audio/transcriptions"),
        "openai-tts" => format!("{trimmed}/audio/speech"),
        "openai-embeddings" => format!("{trimmed}/embeddings"),
        "openai-decisions" => format!("{trimmed}/decisions"),
        "systemone" => format!("{trimmed}/systemone"),
        "jev-api" => format!("{trimmed}/decide"),
        "perplexity-agent" => format!("{trimmed}/agent"),
        "searxng" => format!("{trimmed}/search"),
        _ => trimmed.to_string(),
    }
}

fn default_batch() -> usize {
    16
}
fn default_top_logprobs() -> u8 {
    16
}
fn default_max_unassigned() -> f64 {
    0.25
}

impl ProfileConfig {
    pub fn default_platt(&self) -> (f64, f64) {
        self.calibration
            .get("default")
            .map(|c| (c.a, c.b))
            .unwrap_or((1.0, 0.0))
    }

    pub fn platt_for(&self, key: Option<&str>) -> (f64, f64) {
        if let Some(k) = key
            && let Some(entry) = self.calibration.get(k)
        {
            return (entry.a, entry.b);
        }
        self.default_platt()
    }

    pub fn slow_gate_thresholds(&self) -> (f64, f64) {
        let entry = self
            .calibration
            .get("gate.action")
            .or_else(|| self.calibration.get("gate.delegate_slow"));
        let min_prob = entry.and_then(|e| e.target_fpr_threshold).unwrap_or(0.78);
        let max_ent = entry.and_then(|e| e.max_entropy).unwrap_or(0.55);
        (min_prob, max_ent)
    }

    pub fn vision_threshold(&self) -> f64 {
        self.calibration
            .get("gate.inspect_vision")
            .and_then(|e| e.target_fpr_threshold)
            .unwrap_or(0.78)
    }

    /// Resolves the per-profile cosine similarity floor (defaulting to `0.58` for higher-anisotropy
    /// Chinese/multilingual embeddings like `Qwen3-Embedding` / `BGE-M3` / `text-embedding-v4`,
    /// and `0.45` for OpenAI `text-embedding-3-*` / general models).
    pub fn effective_min_cosine(&self, model: Option<&str>) -> f32 {
        if let Some(c) = self.min_cosine
            && c.is_finite()
        {
            return c.clamp(0.05, 0.98);
        }
        let m = model
            .or(self.model.as_deref())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if m.contains("qwen")
            || m.contains("bge")
            || m.contains("text-embedding-v")
            || m.contains("gte")
            || m.contains("m3e")
        {
            0.58
        } else {
            0.45
        }
    }
}

impl ModelQuirksConfig {
    /// Resolves a profile against its optional `gateway` and environment lookup function.
    /// Returns `None` if no endpoint can be resolved, or if an `apiKeyEnv` is required (`!authOptional`)
    /// and unset/empty in the environment.
    pub fn resolve_profile_with_env<F>(
        &self,
        profile_id: &str,
        get_env: F,
    ) -> Option<ResolvedProfile>
    where
        F: Fn(&str) -> Option<String>,
    {
        self.resolve_profile_with_protocol_hint(profile_id, None, get_env)
    }

    /// Resolves an embedding profile (`roles.embedding`), ensuring that a profile inheriting a shared
    /// `"openai-compatible"` gateway (such as `local-vllm` or `custom-gateway`) automatically uses
    /// `"openai-embeddings"` (`/embeddings`) instead of `/chat/completions`.
    pub fn resolve_embedding_profile_with_env<F>(
        &self,
        profile_id: &str,
        get_env: F,
    ) -> Option<ResolvedProfile>
    where
        F: Fn(&str) -> Option<String>,
    {
        self.resolve_profile_with_protocol_hint(profile_id, Some("openai-embeddings"), get_env)
    }

    fn resolve_profile_with_protocol_hint<F>(
        &self,
        profile_id: &str,
        protocol_hint: Option<&str>,
        get_env: F,
    ) -> Option<ResolvedProfile>
    where
        F: Fn(&str) -> Option<String>,
    {
        let profile = self.profiles.get(profile_id)?;
        let gw = profile
            .gateway
            .as_deref()
            .and_then(|g| self.gateways.get(g));

        let non_empty_env = |name: &str| {
            get_env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };

        let kind = if !profile.kind.trim().is_empty() {
            let k = profile.kind.trim();
            if protocol_hint == Some("openai-embeddings") && k == "openai-compatible" {
                "openai-embeddings".to_string()
            } else {
                k.to_string()
            }
        } else if let Some(hint) = protocol_hint {
            hint.to_string()
        } else if let Some(p) = gw.and_then(|g| g.protocol.as_deref()).map(str::trim)
            && !p.is_empty()
        {
            p.to_string()
        } else {
            return None;
        };

        let explicit_endpoint = profile
            .endpoint_env
            .as_deref()
            .and_then(non_empty_env)
            .or_else(|| {
                profile
                    .endpoint
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        let resolved_base_url = profile
            .base_url_env
            .as_deref()
            .and_then(non_empty_env)
            .or_else(|| {
                profile
                    .base_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .or_else(|| {
                gw.and_then(|g| g.base_url_env.as_deref())
                    .and_then(non_empty_env)
            })
            .or_else(|| {
                gw.and_then(|g| g.base_url.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        let endpoint = match (explicit_endpoint, resolved_base_url) {
            (Some(ep), _) => ep,
            (None, Some(base)) => join_protocol_url(&base, &kind),
            (None, None) => return None,
        };

        let api_key_env = profile
            .api_key_env
            .as_deref()
            .or_else(|| gw.and_then(|g| g.api_key_env.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let auth_optional = profile.auth_optional || gw.is_some_and(|g| g.auth_optional);

        let api_key = match api_key_env.as_deref() {
            Some(env_name) => match non_empty_env(env_name) {
                Some(key) => key,
                None if auth_optional => String::new(),
                None => return None,
            },
            None => String::new(),
        };

        let model = profile
            .model_env
            .as_deref()
            .and_then(non_empty_env)
            .or_else(|| {
                profile
                    .model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });

        let mut merged_headers: HashMap<String, String> = HashMap::new();
        if let Some(g) = gw {
            for (k, v) in &g.headers {
                merged_headers.insert(k.clone(), v.clone());
            }
            for (k, env_name) in &g.header_envs {
                if let Some(val) = non_empty_env(env_name) {
                    merged_headers.insert(k.clone(), val);
                }
            }
        }
        for (k, v) in &profile.headers {
            merged_headers.insert(k.clone(), v.clone());
        }
        for (k, env_name) in &profile.header_envs {
            if let Some(val) = non_empty_env(env_name) {
                merged_headers.insert(k.clone(), val);
            }
        }
        let mut headers: Vec<(String, String)> = merged_headers.into_iter().collect();
        headers.sort_by(|a, b| a.0.cmp(&b.0));

        let extra_body = match (
            gw.and_then(|g| g.extra_body.as_ref()),
            profile.extra_body.as_ref(),
        ) {
            (None, None) => None,
            (Some(gb), None) => Some(gb.clone()),
            (None, Some(pb)) => Some(pb.clone()),
            (Some(gb), Some(pb)) => {
                let mut merged = gb.clone();
                for (k, v) in pb {
                    merged.insert(k.clone(), v.clone());
                }
                Some(merged)
            }
        };

        let timeout_ms = profile.timeout_ms.or_else(|| gw.and_then(|g| g.timeout_ms));

        Some(ResolvedProfile {
            profile_id: profile_id.to_string(),
            kind,
            endpoint,
            api_key,
            api_key_env,
            model,
            headers,
            extra_body,
            timeout_ms,
        })
    }

    /// Collects calibrated `(min_prob, max_entropy)` slow-gate thresholds keyed by profile/provider ID
    /// so `SocialEngine` applies the exact thresholds of whichever provider actually served Stage 1.
    pub fn provider_slow_gate_thresholds(&self) -> HashMap<String, (f64, f64)> {
        self.profiles
            .iter()
            .map(|(id, profile)| (id.clone(), profile.slow_gate_thresholds()))
            .collect()
    }

    /// Collects calibrated `inspect_vision` thresholds keyed by profile/provider ID.
    pub fn provider_vision_thresholds(&self) -> HashMap<String, f64> {
        self.profiles
            .iter()
            .map(|(id, profile)| (id.clone(), profile.vision_threshold()))
            .collect()
    }

    pub fn load_from_file(
        path: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let raw = fs::read_to_string(path)?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    /// Loads config along with `is_example_fallback` (`true` only when falling back to the checked-in
    /// `config/model-quirks.example.json` rather than an operator-supplied config file).
    /// Respects `JUST_MARTIN_MODEL_CONFIG` / `MODEL_CONFIG_PATH` overrides.
    pub fn load_with_source() -> Option<(Self, bool)> {
        for env_key in ["JUST_MARTIN_MODEL_CONFIG", "MODEL_CONFIG_PATH"] {
            if let Ok(path) = env::var(env_key)
                && !path.trim().is_empty()
                && Path::new(path.trim()).exists()
                && let Ok(cfg) = Self::load_from_file(path.trim())
            {
                return Some((cfg, false));
            }
        }
        if Path::new("config/model-quirks.json").exists()
            && let Ok(cfg) = Self::load_from_file("config/model-quirks.json")
        {
            return Some((cfg, false));
        }
        if Path::new("config/model-quirks.example.json").exists()
            && let Ok(cfg) = Self::load_from_file("config/model-quirks.example.json")
        {
            return Some((cfg, true));
        }
        None
    }

    pub fn load_default_or_example() -> Option<Self> {
        Self::load_with_source().map(|(c, _)| c)
    }
}

/// Declarative per-platform toggle inside `config/adapters.json` for `just-martin serve --all`
/// (RFC-0005 §6.1). Secrets ALWAYS remain environment-backed (never plaintext in JSON).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelegramAdapterConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub token_env: Option<String>,
    #[serde(default)]
    pub api_base: Option<String>,
    #[serde(default)]
    pub bot_username: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OneBotAdapterConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub ws_url_env: Option<String>,
    #[serde(default)]
    pub http_url_env: Option<String>,
    #[serde(default)]
    pub access_token_env: Option<String>,
    #[serde(default)]
    pub self_id_env: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscordAdapterConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub token_env: Option<String>,
    #[serde(default)]
    pub api_base: Option<String>,
    #[serde(default)]
    pub gateway_url: Option<String>,
    #[serde(default)]
    pub bot_id_env: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebChatAdapterConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub bind: Option<String>,
}

/// Single-process multi-adapter gateway configuration (`config/adapters.json`, RFC-0005 §6.1).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdaptersConfig {
    #[serde(default)]
    pub dm_streaming_edit: bool,
    #[serde(default)]
    pub telegram: TelegramAdapterConfig,
    #[serde(default)]
    pub onebot: OneBotAdapterConfig,
    #[serde(default)]
    pub discord: DiscordAdapterConfig,
    #[serde(default)]
    pub webchat: WebChatAdapterConfig,
}

impl AdaptersConfig {
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref()).map_err(|e| {
            format!(
                "failed to read adapters config {}: {e}",
                path.as_ref().display()
            )
        })?;
        serde_json::from_str::<Self>(&raw).map_err(|e| {
            format!(
                "invalid adapters config JSON {}: {e}",
                path.as_ref().display()
            )
        })
    }

    /// Loads `explicit_path` -> `JUST_MARTIN_ADAPTERS_CONFIG` -> `config/adapters.json`, or falls
    /// back to auto-detecting configured platforms directly from standard environment variables!
    pub fn load_or_detect_from_env(explicit_path: Option<&str>) -> Result<Self, String> {
        if let Some(p) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
            return Self::load_from_file(p);
        }
        if let Ok(p) = env::var("JUST_MARTIN_ADAPTERS_CONFIG")
            && !p.trim().is_empty()
        {
            return Self::load_from_file(p.trim());
        }
        if Path::new("config/adapters.json").exists() {
            return Self::load_from_file("config/adapters.json");
        }
        Ok(Self::detect_from_env(|k| env::var(k).ok()))
    }

    /// Pure env-reader auto-detection for `serve --all` when no `config/adapters.json` exists.
    pub fn detect_from_env<F>(get_env: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let non_empty = |k: &str| {
            get_env(k)
                .map(|v| v.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let dm_streaming_edit = non_empty("JUST_MARTIN_DM_STREAMING_EDIT").is_some_and(|v| {
            matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
        });
        Self {
            dm_streaming_edit,
            telegram: TelegramAdapterConfig {
                enabled: non_empty("TELEGRAM_BOT_TOKEN").is_some(),
                ..Default::default()
            },
            onebot: OneBotAdapterConfig {
                enabled: non_empty("ONEBOT_WS_URL").is_some()
                    || non_empty("ONEBOT_HTTP_URL").is_some(),
                ..Default::default()
            },
            discord: DiscordAdapterConfig {
                enabled: non_empty("DISCORD_BOT_TOKEN").is_some(),
                ..Default::default()
            },
            webchat: WebChatAdapterConfig {
                enabled: non_empty("JUST_MARTIN_WEBUI_ENABLED").is_some_and(|v| {
                    matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
                }),
                bind: non_empty("JUST_MARTIN_WEBUI_BIND"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_example_model_quirks_json() {
        let cfg = ModelQuirksConfig::load_from_file("config/model-quirks.example.json").unwrap();
        assert_eq!(cfg.decision_router.primary, "decision-openai-luna");
        assert!(cfg.profiles.contains_key("decision-jev"));
        assert!(cfg.profiles.contains_key("decision-local-logprobs"));
        assert!(cfg.gateways.contains_key("custom-gateway"));
        assert!(cfg.gateways.contains_key("openrouter"));
        assert!(cfg.gateways.contains_key("local-vllm"));
        let local = &cfg.profiles["decision-local-logprobs"];
        assert!(local.disable_thinking);
        assert!((local.request_temperature - 1.0).abs() < 1e-6);
        assert!((local.logit_temperature - 1.75).abs() < 1e-6);
        assert_eq!(
            cfg.roles.voice_fast.as_ref().map(|r| r.primary.as_str()),
            Some("chat-fast")
        );
        assert_eq!(
            cfg.roles.fast_tools.as_ref().map(|r| r.primary.as_str()),
            Some("tools-fast")
        );
        assert_eq!(
            cfg.roles
                .planner_strong
                .as_ref()
                .map(|r| r.primary.as_str()),
            Some("agent-strong")
        );
        assert_eq!(
            cfg.roles.vision.as_ref().map(|r| r.primary.as_str()),
            Some("vision-qwen-vl")
        );
        assert_eq!(
            cfg.roles.asr.as_ref().map(|r| r.primary.as_str()),
            Some("asr-qwen3-flash")
        );
        assert_eq!(
            cfg.roles.search.as_ref().map(|r| r.primary.as_str()),
            Some("search-searxng")
        );
        assert_eq!(
            cfg.roles.embedding.as_ref().map(|r| r.primary.as_str()),
            Some("embed-local-qwen3")
        );
    }

    #[test]
    fn resolves_custom_gateway_base_url_headers_extra_body_and_keyless_local_vllm() {
        let raw = r#"{
          "decisionRouter": { "primary": "decision-system0-rules" },
          "gateways": {
            "my-relay": {
              "protocol": "openai-compatible",
              "baseUrlEnv": "RELAY_URL",
              "apiKeyEnv": "RELAY_KEY",
              "headers": { "X-Title": "just-martin" },
              "headerEnvs": { "X-Tenant": "RELAY_TENANT" },
              "extraBody": { "reasoning_effort": "medium" }
            },
            "local-ollama": {
              "protocol": "openai-compatible",
              "baseUrl": "http://127.0.0.1:11434/v1",
              "authOptional": true
            }
          },
          "profiles": {
            "custom-strong": {
              "gateway": "my-relay",
              "modelEnv": "CUSTOM_STRONG_MODEL",
              "model": "default-model",
              "extraBody": { "max_reasoning_tokens": 2048 }
            },
            "local-fast": {
              "gateway": "local-ollama",
              "model": "qwen3.5:14b"
            }
          }
        }"#;
        let cfg: ModelQuirksConfig = serde_json::from_str(raw).unwrap();

        let env_map = HashMap::from([
            ("RELAY_URL", "https://relay.example.com/v1/"),
            ("RELAY_KEY", "sk-relay-123"),
            ("RELAY_TENANT", "team-alpha"),
            ("CUSTOM_STRONG_MODEL", "anthropic/claude-sonnet-5-5"),
        ]);
        let lookup = |k: &str| env_map.get(k).map(|v| (*v).to_string());

        let resolved = cfg
            .resolve_profile_with_env("custom-strong", lookup)
            .expect("custom-strong resolves");
        assert_eq!(resolved.kind, "openai-compatible");
        assert_eq!(
            resolved.endpoint,
            "https://relay.example.com/v1/chat/completions"
        );
        assert_eq!(resolved.api_key, "sk-relay-123");
        assert_eq!(
            resolved.model.as_deref(),
            Some("anthropic/claude-sonnet-5-5")
        );
        assert!(
            resolved
                .headers
                .contains(&("X-Title".to_string(), "just-martin".to_string()))
        );
        assert!(
            resolved
                .headers
                .contains(&("X-Tenant".to_string(), "team-alpha".to_string()))
        );
        let eb = resolved.extra_body.as_ref().unwrap();
        assert_eq!(eb["reasoning_effort"], "medium");
        assert_eq!(eb["max_reasoning_tokens"], 2048);

        // Keyless local gateway activates cleanly without any API key!
        let local = cfg
            .resolve_profile_with_env("local-fast", |_| None)
            .expect("keyless local-fast resolves");
        assert_eq!(local.endpoint, "http://127.0.0.1:11434/v1/chat/completions");
        assert!(local.api_key.is_empty());
        assert_eq!(local.model.as_deref(), Some("qwen3.5:14b"));

        // Protocol URL join is idempotent when full endpoint is already provided
        assert_eq!(
            join_protocol_url(
                "https://relay.example.com/v1/messages",
                "anthropic-compatible"
            ),
            "https://relay.example.com/v1/messages"
        );
        assert_eq!(
            join_protocol_url("https://relay.example.com/v1", "anthropic-compatible"),
            "https://relay.example.com/v1/messages"
        );
        assert_eq!(
            join_protocol_url("https://relay.example.com/v1", "openai-embeddings"),
            "https://relay.example.com/v1/embeddings"
        );
        assert_eq!(
            join_protocol_url(
                "https://relay.example.com/v1/embeddings",
                "openai-embeddings"
            ),
            "https://relay.example.com/v1/embeddings"
        );
    }

    #[test]
    fn embedding_profile_inheriting_openai_compatible_gateway_joins_embeddings_endpoint() {
        let raw = r#"{
          "decisionRouter": { "primary": "decision-system0-rules" },
          "gateways": {
            "local-vllm": {
              "protocol": "openai-compatible",
              "baseUrl": "http://127.0.0.1:11434/v1",
              "authOptional": true
            }
          },
          "roles": {
            "embedding": { "primary": "local-embed" }
          },
          "profiles": {
            "local-embed": {
              "gateway": "local-vllm",
              "model": "Qwen3-Embedding-0.6B",
              "dimensions": 512
            },
            "openai-embed": {
              "kind": "openai-embeddings",
              "endpoint": "https://api.openai.com/v1/embeddings",
              "model": "text-embedding-3-small"
            }
          }
        }"#;
        let cfg: ModelQuirksConfig = serde_json::from_str(raw).unwrap();
        let resolved = cfg
            .resolve_embedding_profile_with_env("local-embed", |_| None)
            .expect("keyless local embedding profile resolves");
        assert_eq!(resolved.kind, "openai-embeddings");
        assert_eq!(resolved.endpoint, "http://127.0.0.1:11434/v1/embeddings");
        assert!((cfg.profiles["local-embed"].effective_min_cosine(None) - 0.58).abs() < 1e-6);
        assert!((cfg.profiles["openai-embed"].effective_min_cosine(None) - 0.45).abs() < 1e-6);
    }

    #[test]
    fn content_limits_supports_json_env_override_and_clamping() {
        let raw = r#"{
          "decisionRouter": { "primary": "decision-system0-rules" },
          "limits": {
            "forwardMaxNodeChars": 2000,
            "forwardMaxTotalChars": 6000,
            "visionMaxImages": 9,
            "decisionMaxImages": 3,
            "loopGuardStreakThreshold": 8,
            "loopGuardWindowSecs": 45
          },
          "profiles": {}
        }"#;
        let cfg: ModelQuirksConfig = serde_json::from_str(raw).unwrap();
        assert_eq!(cfg.limits.forward_max_node_chars, 2000);
        assert_eq!(cfg.limits.forward_max_total_chars, 6000);
        assert_eq!(cfg.limits.vision_max_images, 9);
        assert_eq!(cfg.limits.effective_decision_max_images(), 3);
        assert_eq!(cfg.limits.loop_guard_streak_threshold, 8);
        assert_eq!(cfg.limits.loop_guard_window_secs, 45);
        // Unspecified fields keep safe defaults
        assert_eq!(cfg.limits.forward_max_depth, DEFAULT_FORWARD_MAX_DEPTH);
        assert_eq!(cfg.limits.forward_max_items, DEFAULT_FORWARD_MAX_ITEMS);

        // Env overrides + hard-cap clamping
        let overridden = cfg.limits.with_env_overrides_using(|k| match k {
            "JUST_MARTIN_VISION_MAX_IMAGES" => Some("999".to_string()),
            "JUST_MARTIN_LOOP_GUARD_ENABLED" => Some("false".to_string()),
            "JUST_MARTIN_SLOW_BUDGET_MAX_PER_ACTOR" => Some("6".to_string()),
            "JUST_MARTIN_TIME_GAP_DIVIDER_SECS" => Some("0".to_string()),
            "JUST_MARTIN_DYNAMIC_QUOTE_REPLY" => Some("false".to_string()),
            "JUST_MARTIN_MEDIA_CAPTION_AMBIENT" => Some("true".to_string()),
            "JUST_MARTIN_MEDIA_CAPTION_MAX_CHARS" => Some("999".to_string()),
            "JUST_MARTIN_ZONE3_STEP_CAP" => Some("500".to_string()),
            "JUST_MARTIN_ZONE3_FORMAT" => Some("xml".to_string()),
            "JUST_MARTIN_REMINDER_MAX_PER_SCOPE" => Some("999".to_string()),
            "JUST_MARTIN_REMINDER_MAX_PER_ACTOR" => Some("99".to_string()),
            "JUST_MARTIN_REMINDER_MIN_CRON_INTERVAL_SECS" => Some("10".to_string()),
            "JUST_MARTIN_OUTBOUND_MAX_MENTIONS" => Some("50".to_string()),
            "JUST_MARTIN_POKE_REPLY_MODE" => Some("reciprocal_or_voice".to_string()),
            "JUST_MARTIN_POKE_COOLDOWN_SECS" => Some("1".to_string()),
            _ => None,
        });
        assert_eq!(overridden.vision_max_images, HARD_CAP_VISION_MAX_IMAGES);
        assert!(!overridden.loop_guard_enabled);
        assert_eq!(overridden.slow_budget_max_per_actor, 6);
        assert_eq!(overridden.effective_decision_max_images(), 3);
        assert_eq!(overridden.time_gap_divider_secs, 0);
        assert!(!overridden.dynamic_quote_reply);
        assert!(overridden.media_caption_enabled);
        assert!(overridden.media_caption_ambient);
        assert_eq!(
            overridden.media_caption_max_chars,
            HARD_CAP_MEDIA_CAPTION_MAX_CHARS
        );
        assert_eq!(overridden.zone3_step_cap, HARD_CAP_ZONE3_STEP_CAP);
        assert_eq!(overridden.zone3_format, Zone3Format::Xml);
        assert_eq!(
            overridden.reminder_max_per_scope,
            HARD_CAP_REMINDER_MAX_PER_SCOPE
        );
        assert_eq!(
            overridden.reminder_max_per_actor,
            HARD_CAP_REMINDER_MAX_PER_ACTOR
        );
        assert_eq!(
            overridden.reminder_min_cron_interval_secs,
            HARD_MIN_REMINDER_CRON_INTERVAL_SECS
        );
        assert_eq!(
            overridden.outbound_max_mentions,
            HARD_CAP_OUTBOUND_MAX_MENTIONS
        );
        assert_eq!(overridden.poke_reply_mode, PokeReplyMode::ReciprocalOrVoice);
        assert_eq!(overridden.poke_cooldown_secs, 5);

        // When decisionMaxImages exceeds visionMaxImages, effective_decision_max_images clamps to visionMaxImages
        let scope_ov = ContentLimitsOverride {
            vision_max_images: Some(2),
            time_gap_divider_secs: Some(30),
            dynamic_quote_reply: Some(true),
            media_caption_max_chars: Some(10),
            zone3_step_cap: Some(4),
            zone3_format: Some(Zone3Format::Compact),
            outbound_max_mentions: Some(0),
            poke_reply_mode: Some(PokeReplyMode::Off),
            ..Default::default()
        };
        let applied = overridden.apply_override(&scope_ov);
        assert_eq!(applied.vision_max_images, 2);
        assert_eq!(applied.effective_decision_max_images(), 2);
        assert_eq!(applied.time_gap_divider_secs, 60);
        assert!(applied.dynamic_quote_reply);
        assert_eq!(applied.media_caption_max_chars, 20);
        assert_eq!(applied.zone3_step_cap, 12);
        assert_eq!(applied.zone3_format, Zone3Format::Compact);
        assert_eq!(applied.outbound_max_mentions, 0);
        assert_eq!(applied.poke_reply_mode, PokeReplyMode::Off);
    }

    #[test]
    fn model_pricing_and_telemetry_budget_config_math() {
        let pricing = ModelPricingConfig {
            input_per_1m_usd: 0.28,
            cached_input_per_1m_usd: 0.028,
            cache_write_per_1m_usd: 0.35,
            output_per_1m_usd: 0.42,
        };
        // 1,000,000 input with 800,000 cached + 100,000 output:
        // uncached = 200k * 0.28 = $0.056 (56,000 micro-USD)
        // cached   = 800k * 0.028 = $0.0224 (22,400 micro-USD)
        // output   = 100k * 0.42 = $0.042 (42,000 micro-USD)
        // total    = $0.1204 = 120,400 micro-USD
        let micro = pricing.estimate_cost_micro_usd(1_000_000, 800_000, 0, 100_000);
        assert_eq!(micro, 120_400);

        // Cached tokens > input tokens must clamp safely without underflow.
        let clamped = pricing.estimate_cost_micro_usd(500, 999, 0, 0);
        assert!(clamped >= 0);

        let budget = TelemetryBudgetConfig {
            global_daily_usd: Some(5.0),
            per_scope_daily_usd: Some(1.5),
            alert_cache_hit_floor_pct: 45.0,
            on_budget_exceeded: BudgetExceededPolicy::ShedBackgroundAndSlow,
            raw_log_retention_days: 0,
            rollup_retention_days: 9999,
        }
        .sanitized();
        assert_eq!(budget.global_daily_micro_usd(), Some(5_000_000));
        assert_eq!(budget.per_scope_daily_micro_usd(), Some(1_500_000));
        assert_eq!(budget.raw_log_retention_days, 1);
        assert_eq!(budget.rollup_retention_days, 730);
    }
}
