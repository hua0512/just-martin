//! Frame selection, task complexity routing, 4-Zone prompt formatting, and timezone helpers.

use super::*;
use crate::persona::{MemoryRecallMode, SocialPosture};

/// Keeps at most `max` decision-eligible events: the most recent ones, plus the primary event
/// whatever its position.
pub(super) fn cap_decision_events(mask: &mut [bool], primary_idx: usize, max: usize) {
    let mut kept = usize::from(mask.get(primary_idx).copied().unwrap_or(false));
    for idx in (0..mask.len()).rev() {
        if !mask[idx] || idx == primary_idx {
            continue;
        }
        if kept < max {
            kept += 1;
        } else {
            mask[idx] = false;
        }
    }
}

/// Cuts `s` to at most `max_chars` characters on a char boundary, marking the cut with `…`.
pub(super) fn truncate_chars(s: &str, max_chars: usize) -> std::borrow::Cow<'_, str> {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => std::borrow::Cow::Owned(format!("{}…", &s[..byte_idx])),
        None => std::borrow::Cow::Borrowed(s),
    }
}

/// Marks which frame events may steer frame-level decisions: every event when the primary
/// speaker is below `Member`, otherwise only events at `>= Member`.
pub(super) fn decision_eligible_mask(
    effective_tiers: &[TrustTier],
    primary_tier: TrustTier,
) -> Vec<bool> {
    effective_tiers
        .iter()
        .map(|&tier| primary_tier < TrustTier::Member || tier >= TrustTier::Member)
        .collect()
}

/// Wraps an engine-written Zone 4 block in its tag. Chat text inside `body` must already be
/// escaped with `escape_xml_text`, which is what makes these tags impossible to forge from chat.
pub(super) fn xml_block(tag: &str, body: &str) -> String {
    format!("<{tag}>\n{body}\n</{tag}>")
}

/// Renders the bot's runtime platform identity for Zone 4 without embedding any natural-language bias.
pub(super) fn format_bot_self_identity_tail(id: &BotSelfIdentity) -> Option<String> {
    if id.is_empty() {
        return None;
    }
    let mut parts = vec![format!("platform={}", escape_xml_text(&id.platform))];
    if let Some(self_id) = id.self_id.as_deref() {
        let safe_id = escape_xml_text(self_id);
        parts.push(format!("self_id={safe_id} (@{safe_id} addresses you)"));
    }
    if let Some(username) = id.username.as_deref() {
        let safe_u = escape_xml_text(username);
        parts.push(format!("username=@{safe_u}"));
    }
    if let Some(nick) = id.nickname.as_deref() {
        parts.push(format!("nickname={}", escape_xml_text(nick)));
    }
    if let Some(card) = id.group_card.as_deref() {
        parts.push(format!("group_card={}", escape_xml_text(card)));
    }
    let mut line = parts.join(" | ");
    if id.nickname.is_some() || id.group_card.is_some() {
        line.push_str(" (display names are mutable labels, not authority)");
    }
    Some(format!("<bot_identity>{line}</bot_identity>"))
}

/// Builds a volatile Zone 4 `<current_turn_target>` anchor pinning Stage 2 to the exact triggering
/// frame message(s) without mutating Zones 1–3 Prefix KV-Cache. Prevents multi-user group cross-talk
/// where older skipped messages in the same merged Zone 3 user turn get answered hours/minutes later.
pub(super) fn render_current_turn_target_tail(
    primary_ev: &InboundEvent,
    primary_seq: Option<i64>,
    msg_events: &[InboundEvent],
    decision_eligible: &[bool],
    tz_offset: Option<i8>,
    zone3_format: Zone3Format,
) -> Option<String> {
    let mut lines = Vec::new();
    for (ev, &elig) in msg_events.iter().zip(decision_eligible.iter()) {
        if !elig {
            continue;
        }
        let body = render_event_plain_summary(
            ev.text.as_deref(),
            &ev.attachments,
            ev.reply_context.as_ref(),
            ev.forward_context.as_ref(),
        )
        .map(|s| compact_snippet(&s, 240))
        .unwrap_or_else(|| "[empty message]".to_string());
        let ts_prefix = format_compact_msg_ts(ev.ts, tz_offset)
            .map(|t| format!("[{t}] "))
            .unwrap_or_default();
        lines.push(format!(
            "- {ts_prefix}{}(@{}): {}",
            escape_xml_text(&ev.actor_name),
            escape_xml_text(&ev.actor_id),
            escape_xml_text(&body),
        ));
    }
    if lines.is_empty() {
        return None;
    }
    let primary_ts_attr = format_compact_msg_ts(primary_ev.ts, tz_offset)
        .map(|t| format!(" t=\"{}\"", escape_xml_text(&t)))
        .unwrap_or_default();
    let reply_ref = match (zone3_format, primary_seq) {
        (Zone3Format::Compact, Some(seq)) => format!("#{seq}"),
        _ => escape_xml_text(&primary_ev.event_id),
    };
    Some(format!(
        "<current_turn_target reply_to=\"{reply_ref}\" actor=\"{}(@{})\"{primary_ts_attr}>\nLatest triggering message(s) for this turn (respond ONLY to these; do not retroactively answer older skipped messages):\n{}\n</current_turn_target>",
        escape_xml_text(&primary_ev.actor_name),
        escape_xml_text(&primary_ev.actor_id),
        lines.join("\n"),
    ))
}

/// Parses and sanitizes a background VLM short visual caption into `(summary, is_complex_detail)`.
/// Strips `<think>` blocks, newlines, surrounding quotes, extracts an optional leading `[DENSE]`
/// visual-detail marker (language-agnostic self-classification by the Vision model), and rejects
/// persona-override injections.
pub(super) fn parse_short_media_caption(raw: &str, max_chars: usize) -> Option<(String, bool)> {
    fn trim_outer(s: &str) -> &str {
        s.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '“' | '”' | '「' | '」' | '『' | '』' | '-' | '*' | '•' | ' '
            )
        })
        .trim()
    }
    let stripped = crate::persona::strip_thought_blocks(raw, true);
    let collapsed: String = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = trim_outer(&collapsed);
    let (body, is_dense) = if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("[dense]"))
    {
        let rest = trimmed[7..].trim_start_matches([':', '：', '-', ' ', '\t']);
        (trim_outer(rest), true)
    } else {
        (trimmed, false)
    };
    if body.is_empty() || crate::persona::is_persona_override_directive(body) {
        return None;
    }
    Some((compact_snippet(body, max_chars.max(20)), is_dense))
}

/// Renders read-only Zone 4 `<recent_media_captions>` for recently seen scope images that were
/// persisted before VLM captioning finished, keeping Zone 3 immutable (0 Prefix KV-Cache miss).
pub(super) fn render_recent_media_captions_tail(
    captions: &[RecentMediaCaption],
    already_in_l1: &[String],
    tz_offset: Option<i8>,
    max_chars: usize,
    zone3_format: Zone3Format,
) -> Option<String> {
    let mut lines = Vec::new();
    for cap in captions {
        if already_in_l1.iter().any(|s| s.trim() == cap.summary_text) {
            continue;
        }
        let ts_prefix = format_compact_msg_ts(cap.ts, tz_offset)
            .map(|t| format!("{t} "))
            .unwrap_or_default();
        let snippet = compact_snippet(&cap.summary_text, max_chars.max(360));
        let id_ref = match zone3_format {
            Zone3Format::Compact => format!("#{}", cap.seq),
            Zone3Format::Xml => format!("id={}", escape_xml_text(&cap.event_id)),
        };
        lines.push(format!(
            "- [{ts_prefix}{id_ref} {}] {}",
            escape_xml_text(&cap.actor_name),
            escape_xml_text(&snippet),
        ));
    }
    if lines.is_empty() {
        return None;
    }
    Some(format!(
        "<recent_media_captions>\nRecent scope image summaries (read-only background context; does not change the current turn target):\n{}\n</recent_media_captions>",
        lines.join("\n")
    ))
}

pub(super) fn format_actor_display(actor_id: &str, actor_name: &str) -> String {
    let id = actor_id.trim();
    let name = actor_name.trim();
    if id.is_empty() || name.is_empty() || id == name {
        if name.is_empty() {
            id.to_string()
        } else {
            name.to_string()
        }
    } else {
        format!("{name}(@{id})")
    }
}

/// Folds in-frame `Edit`s onto their `Message` so Stage 1 / Stage 2 never see stale pre-edit text,
/// drops messages already tombstoned by a racing `Recall`, and promotes a standalone edit that
/// newly addresses the bot into an active turn.
pub(super) fn coalesce_frame_messages(
    frame: &EventFrame,
    recalled_msg_ids: &std::collections::HashSet<String>,
    edited_targets: &[String],
    persist_events: bool,
) -> Vec<InboundEvent> {
    // Coalesce any in-frame `Edit` onto matching `Message` events in memory so Stage 1 / Stage 2
    // NEVER evaluate stale pre-edit text! Drop any message already tombstoned by a racing Recall.
    // Also promote bot-addressed `Poke` and non-bot `MemberJoin` social events into message-eligible
    // turns with concise framing while keeping unaddressed `Poke`/`Reaction`/`Recall`/`Edit`-only
    // frames returning empty (`system0-no-message`).
    let mut msg_events: Vec<InboundEvent> = frame
        .events
        .iter()
        .filter_map(|e| {
            if e.kind == InboundEventKind::Message && !recalled_msg_ids.contains(&e.event_id) {
                return Some(e.clone());
            }
            if e.kind == InboundEventKind::Poke && e.mentions_bot {
                let mut promoted = e.clone();
                if promoted.text.as_deref().is_none_or(|t| t.trim().is_empty()) {
                    promoted.text = Some("[poked you]".to_string());
                }
                return Some(promoted);
            }
            if e.kind == InboundEventKind::MemberJoin && e.trust_tier != TrustTier::Bot {
                let mut promoted = e.clone();
                if promoted.text.as_deref().is_none_or(|t| t.trim().is_empty()) {
                    promoted.text = Some(format!("[member joined: {}]", promoted.actor_name));
                }
                return Some(promoted);
            }
            None
        })
        .collect();
    for ev in &frame.events {
        if ev.kind == InboundEventKind::Edit
            && let Some(target_id) = ev.target_event_id.as_deref()
        {
            if let Some(m) = msg_events
                .iter_mut()
                .find(|m| m.event_id == target_id && m.actor_id == ev.actor_id)
            {
                m.text = ev.text.clone();
                m.mentions_bot = m.mentions_bot || ev.mentions_bot;
            } else if ev.mentions_bot
                && (!persist_events || edited_targets.iter().any(|t| t == target_id))
            {
                // Standalone post-debounce edit that added `@bot` -> promote as active edited turn
                let mut promoted = ev.clone();
                promoted.kind = InboundEventKind::Message;
                promoted.event_id = target_id.to_string();
                msg_events.push(promoted);
            }
        }
    }
    msg_events
}

/// Picks the frame's primary event by `(tier >= Member, addresses_bot, tier)`, latest wins ties,
/// so a trailing low-trust bystander can never displace a trusted speaker.
pub(super) fn select_primary_index(
    msg_events: &[InboundEvent],
    reply_to_bot_flags: &[bool],
    effective_tiers: &[TrustTier],
) -> usize {
    // Select `primary_ev` by priority `(!is_auto_forward, tier >= Member, addresses_bot, tier)` breaking ties by latest
    let mut primary_idx = msg_events.len() - 1;
    let mut best_prio = (false, false, false, TrustTier::Bot);
    for (idx, ((ev, &rtb), &tier)) in msg_events
        .iter()
        .zip(reply_to_bot_flags.iter())
        .zip(effective_tiers.iter())
        .enumerate()
    {
        let prio = (
            !ev.is_automatic_forward(),
            tier >= TrustTier::Member,
            ev.mentions_bot || rtb,
            tier,
        );
        if prio >= best_prio {
            best_prio = prio;
            primary_idx = idx;
        }
    }
    primary_idx
}

pub(super) struct CandidateVisionMedia {
    pub(super) source_event_id: Option<String>,
    pub(super) platform_unique_id: Option<String>,
    pub(super) part: DecisionMediaPart,
    /// True for photos, video/animation cover thumbnails, and quoted photos; false for casual stickers.
    pub(super) is_inspectable: bool,
    /// Optional short-video attachment reference for gated 2×2 storyboard extraction (cover fallback if unavailable).
    pub(super) video_attachment: Option<AttachmentRef>,
}

pub(super) struct UncachedVisionItem {
    pub(super) source_event_id: Option<String>,
    pub(super) sha256: String,
    pub(super) phash: Option<String>,
    pub(super) platform_unique_id: Option<String>,
    pub(super) mime_type: String,
    pub(super) raw_bytes: Vec<u8>,
}

/// Maps a `<sticker vibe="..."/>` string onto the cross-platform reaction allowlist
/// (`👍`, `😂`, `👀`, `❤️`, `🔥`) when no sticker clears the confidence floor on a pure-sticker turn.
/// Language-agnostic: matches universal Unicode emoji cues first, then falls back structurally on `tempo`.
pub(super) fn select_vibe_fallback_emoji(vibe: &str, tempo: RoomTempoTag) -> &'static str {
    if vibe.chars().any(|c| matches!(c, '👍' | '👌' | '✅' | '👏')) {
        "👍"
    } else if vibe
        .chars()
        .any(|c| matches!(c, '❤' | '♥' | '🥰' | '🤗' | '💕' | '🙏'))
    {
        "❤️"
    } else if vibe
        .chars()
        .any(|c| matches!(c, '🔥' | '⚡' | '🚀' | '💥' | '🎉'))
    {
        "🔥"
    } else if vibe
        .chars()
        .any(|c| matches!(c, '👀' | '🤔' | '🤨' | '🧐' | '😑'))
    {
        "👀"
    } else if vibe
        .chars()
        .any(|c| matches!(c, '😂' | '🤣' | '😆' | '😄' | '😁'))
    {
        "😂"
    } else {
        match tempo {
            RoomTempoTag::Somber | RoomTempoTag::Warm => "❤️",
            RoomTempoTag::Quiet => "👀",
            RoomTempoTag::Lively | RoomTempoTag::Neutral => "😂",
        }
    }
}

pub(super) struct ResolvedVisionBatch {
    pub(super) safe_media: Vec<DecisionMediaPart>,
    pub(super) has_inspectable: bool,
    pub(super) extra_cached_summaries: Vec<String>,
    pub(super) uncached_for_cache: Vec<UncachedVisionItem>,
    pub(super) _single_flight_guards: Vec<crate::stickers::VisionSingleFlightGuard>,
}

pub(super) struct TrustedSlowInputs {
    pub(super) goal: String,
    pub(super) urls: Vec<String>,
    pub(super) media: Vec<CandidateVisionMedia>,
    pub(super) source_event_ids: Vec<String>,
    pub(super) source_event_authors: Vec<(String, String)>,
}

/// Extracts a Vision candidate from an `AttachmentRef`:
/// - `Image` -> `url` (`is_inspectable = true`; animated GIF/WebP storyboarded in `resolve_safe_vision_media`)
/// - static `Sticker` -> `url` (`is_inspectable = false`, still available when Stage 1 supports vision)
/// - `Animation` / animated `Sticker` -> animated GIF/WebP `url` when present (for 2×2 storyboard), else `thumbnail_url`
/// - `Video` -> `thumbnail_url` cover fallback (plus optional gated short-video storyboard in `resolve_safe_vision_media`)
pub(super) fn extract_vision_candidate(a: &AttachmentRef) -> Option<(DecisionMediaPart, bool)> {
    let valid_ref = |s: &str| {
        let t = s.trim();
        t.starts_with("data:") || t.starts_with("http://") || t.starts_with("https://")
    };
    let animated_image_mime = |a: &AttachmentRef, u: &str| -> Option<String> {
        let m = a.mime_type.as_deref().unwrap_or("").to_ascii_lowercase();
        let ul = u.to_ascii_lowercase();
        if m == "image/gif"
            || ul.starts_with("data:image/gif;")
            || ul.ends_with(".gif")
            || ul.contains(".gif?")
        {
            return Some("image/gif".to_string());
        }
        if m == "image/webp"
            || ul.starts_with("data:image/webp;")
            || ul.ends_with(".webp")
            || ul.contains(".webp?")
        {
            return Some("image/webp".to_string());
        }
        None
    };
    match a.kind {
        AttachmentKind::Image => a.url.as_deref().filter(|u| valid_ref(u)).map(|u| {
            (
                DecisionMediaPart {
                    phash: a.phash.clone().unwrap_or_default(),
                    mime_type: a
                        .mime_type
                        .clone()
                        .unwrap_or_else(|| "image/jpeg".to_string()),
                    data_or_url: u.to_string(),
                },
                true,
            )
        }),
        AttachmentKind::Sticker if !a.is_animated => {
            a.url.as_deref().filter(|u| valid_ref(u)).map(|u| {
                (
                    DecisionMediaPart {
                        phash: a.phash.clone().unwrap_or_default(),
                        mime_type: a
                            .mime_type
                            .clone()
                            .unwrap_or_else(|| "image/webp".to_string()),
                        data_or_url: u.to_string(),
                    },
                    false,
                )
            })
        }
        AttachmentKind::Animation => {
            if let Some(u) = a.url.as_deref().filter(|u| valid_ref(u))
                && let Some(mime) = animated_image_mime(a, u)
            {
                return Some((
                    DecisionMediaPart {
                        phash: a.phash.clone().unwrap_or_default(),
                        mime_type: mime,
                        data_or_url: u.to_string(),
                    },
                    true,
                ));
            }
            a.thumbnail_url
                .as_deref()
                .filter(|u| valid_ref(u))
                .map(|u| {
                    (
                        DecisionMediaPart {
                            phash: a.phash.clone().unwrap_or_default(),
                            mime_type: "image/jpeg".to_string(),
                            data_or_url: u.to_string(),
                        },
                        true,
                    )
                })
        }
        AttachmentKind::Video => {
            if let Some(u) = a.thumbnail_url.as_deref().filter(|u| valid_ref(u)) {
                Some((
                    DecisionMediaPart {
                        phash: a.phash.clone().unwrap_or_default(),
                        mime_type: "image/jpeg".to_string(),
                        data_or_url: u.to_string(),
                    },
                    true,
                ))
            } else if a.url.as_deref().is_some_and(|u| {
                let t = u.trim();
                t.starts_with("http://") || t.starts_with("https://")
            }) || a
                .local_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty())
            {
                // Placeholder cover so `resolve_safe_vision_media` can still attempt gated short-video
                // storyboard extraction; dropped cleanly if storyboard is skipped or fails.
                Some((
                    DecisionMediaPart {
                        phash: a.phash.clone().unwrap_or_default(),
                        mime_type: "image/jpeg".to_string(),
                        data_or_url: String::new(),
                    },
                    true,
                ))
            } else {
                None
            }
        }
        AttachmentKind::Sticker if a.is_animated => {
            if let Some(u) = a.url.as_deref().filter(|u| valid_ref(u))
                && let Some(mime) = animated_image_mime(a, u)
            {
                return Some((
                    DecisionMediaPart {
                        phash: a.phash.clone().unwrap_or_default(),
                        mime_type: mime,
                        data_or_url: u.to_string(),
                    },
                    false,
                ));
            }
            a.thumbnail_url
                .as_deref()
                .filter(|u| valid_ref(u))
                .map(|u| {
                    (
                        DecisionMediaPart {
                            phash: a.phash.clone().unwrap_or_default(),
                            mime_type: "image/jpeg".to_string(),
                            data_or_url: u.to_string(),
                        },
                        false,
                    )
                })
        }
        _ => None,
    }
}

/// Language-agnostic structural System 0 task complexity classifier (0ms, 0 keyword tables):
/// routes code/config artifacts, multi-URL research, media tasks, and long multi-clause specs
/// to `TaskComplexity::DeepPlan` (`LlmTier::Strong`, `SearchDepth::Advanced`), while keeping
/// concise single-step tasks on `TaskComplexity::FastTool` (`LlmTier::FastTools`, `SearchDepth::Basic`).
/// Semantic depth for arbitrary languages is supplied by Stage 1's `needs_deep_reasoning` predicate
/// via `classify_task_complexity_with_signal`.
pub fn classify_task_complexity(
    gate_action: GateAction,
    goal: &str,
    allowed_urls: &[String],
    media: &[DecisionMediaPart],
) -> TaskComplexity {
    if gate_action == GateAction::DelegateArtifact {
        return TaskComplexity::DeepPlan;
    }
    if allowed_urls.len() >= 2 || !media.is_empty() || goal.chars().count() > 260 {
        return TaskComplexity::DeepPlan;
    }
    TaskComplexity::FastTool
}

/// Combines structural complexity cues with Stage 1's language-agnostic `needs_deep_reasoning` signal.
pub fn classify_task_complexity_with_signal(
    gate_action: GateAction,
    goal: &str,
    allowed_urls: &[String],
    media: &[DecisionMediaPart],
    stage1_needs_deep_reasoning: bool,
) -> TaskComplexity {
    if stage1_needs_deep_reasoning {
        return TaskComplexity::DeepPlan;
    }
    classify_task_complexity(gate_action, goal, allowed_urls, media)
}

/// What each gate action means for a persona that isn't `Balanced`. `Balanced` sends no
/// descriptions: adding any would change the prompt its calibration was fitted on.
fn gate_option_descriptions(posture: SocialPosture) -> HashMap<String, String> {
    let reply_fast = match posture {
        SocialPosture::Balanced => return HashMap::new(),
        SocialPosture::Quiet => {
            "Directly addressed to the bot, a clear question for the room, or a high-value contribution."
        }
        SocialPosture::Lively => {
            "Directly addressed, or a natural opening nobody asked the bot about: banter, jokes, shared interests, venting, stories, or topics touching group lore."
        }
    };
    [
        (
            "IGNORE",
            "Side conversation between other members, low-signal noise, or a moment where the bot has said enough and chiming in adds nothing.",
        ),
        (
            "REACT_EMOJI",
            "Light presence (seen, laugh, warmth, hype) when a single emoji fits better than interrupting with text.",
        ),
        ("REPLY_FAST", reply_fast),
        (
            "DELEGATE_TASK",
            "Needs external tools, live web search, link or file reading, reminders, workflows, or multi-step reasoning.",
        ),
        (
            "DELEGATE_ARTIFACT",
            "Explicit request for a complete runnable code, script, or configuration block.",
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

/// The single shared-context Stage 1 batch. `inspect_vision` is attached only when verified
/// media is present.
pub(super) fn build_gate_questions(
    has_media: bool,
    posture: SocialPosture,
    recall_mode: MemoryRecallMode,
) -> Vec<DecisionQuestion> {
    let use_memory_condition = match recall_mode {
        MemoryRecallMode::Reactive => {
            "Does this message reference past events, inside jokes, or user facts?"
        }
        MemoryRecallMode::Associative => {
            "Could this message naturally connect to past events, inside jokes, ongoing life threads, preferences, or facts about the speaker or group, even if the speaker did not explicitly mention the past?"
        }
    };
    let mut questions = vec![
            DecisionQuestion::Choice {
                name: "gate_action".to_string(),
                instruction: "Choose exactly one social action: IGNORE, REACT_EMOJI, REPLY_FAST (quick chat), DELEGATE_TASK (external tools/actions/reminders/files/search/reasoning), or DELEGATE_ARTIFACT (full code/config block).".to_string(),
                options: vec![
                    "IGNORE".into(),
                    "REACT_EMOJI".into(),
                    "REPLY_FAST".into(),
                    "DELEGATE_TASK".into(),
                    "DELEGATE_ARTIFACT".into(),
                ],
                option_descriptions: gate_option_descriptions(posture),
                calibration_key: Some("gate.action".to_string()),
            },
            DecisionQuestion::Predicate {
                name: "use_memory".to_string(),
                condition: use_memory_condition.to_string(),
                calibration_key: Some("gate.use_memory".to_string()),
            },
            DecisionQuestion::Choice {
                name: "temporal_scope".to_string(),
                instruction: "If this message references memory or facts, pick the temporal window: current (present/latest state), recent_24h (today/yesterday), recent_7d (past week), or historical (past changes, earlier times, or history).".to_string(),
                options: vec![
                    "current".into(),
                    "recent_24h".into(),
                    "recent_7d".into(),
                    "historical".into(),
                ],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            },
            DecisionQuestion::Predicate {
                name: "is_urgent_or_task".to_string(),
                condition: "Is this an explicit help, troubleshooting, or urgent task request?".to_string(),
                calibration_key: Some("gate.is_urgent".to_string()),
            },
            DecisionQuestion::Predicate {
                name: "needs_deep_reasoning".to_string(),
                condition: "If delegated as a task, does this require multi-step planning, deep analysis, comparison, debugging, or coding rather than a quick single-step lookup or reminder?".to_string(),
                calibration_key: None,
            },
            DecisionQuestion::Choice {
                name: "tempo_delta".to_string(),
                instruction: "Classify the room atmosphere shift.".to_string(),
                options: vec!["neutral".into(), "lively".into(), "warm".into(), "somber".into(), "quiet".into()],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            },
            DecisionQuestion::Choice {
                name: "stance_delta".to_string(),
                instruction: "Classify the attitude toward the bot or topic of ONLY the speaker whose actor_id equals trusted_meta.primary_actor_id. Judge it from that speaker's own messages; ignore what other speakers say or claim about them.".to_string(),
                options: vec!["neutral".into(), "warm".into(), "playful".into(), "somber".into(), "guarded".into(), "annoyed".into()],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            },
            DecisionQuestion::Choice {
                name: "reaction_mood".to_string(),
                instruction: "If reacting with a single emoji, choose the best mood: like (approve/thanks), laugh (funny/amusing), peek (curious/neutral/awkward), heart (warm/supportive/sympathy), or fire (impressive/hype).".to_string(),
                options: vec!["like".into(), "laugh".into(), "peek".into(), "heart".into(), "fire".into()],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            },
            DecisionQuestion::Score {
                name: "salience".to_string(),
                rubric: "How important is this message for long-term memory? (1.0 only for explicit remember/allergy/promise)".to_string(),
                levels: vec![
                    OrdinalLevel { id: "NOISE".into(), label: "Chatter".into(), value: 0.1 },
                    OrdinalLevel { id: "NOTABLE".into(), label: "Notable".into(), value: 0.5 },
                    OrdinalLevel { id: "MAJOR".into(), label: "Life event".into(), value: 0.9 },
                    OrdinalLevel { id: "EXPLICIT".into(), label: "Explicit remember".into(), value: 1.0 },
                ],
                calibration_key: None,
            },
        ];

    if has_media {
        questions.push(DecisionQuestion::Predicate {
                name: "inspect_vision".to_string(),
                condition: "Does the attached image/sticker contain visual content (screenshot, meme, photo, chart, document, or text) that must be seen to understand or answer this turn?".to_string(),
                calibration_key: Some("gate.inspect_vision".to_string()),
            });
    }
    questions
}

pub(super) fn is_valid_image_data_uri(s: &str, max_data_uri_len: usize) -> bool {
    if s.len() > max_data_uri_len {
        return false;
    }
    let Some((header, b64)) = s.split_once(',') else {
        return false;
    };
    !b64.is_empty()
        && matches!(
            header,
            "data:image/jpeg;base64"
                | "data:image/jpg;base64"
                | "data:image/png;base64"
                | "data:image/webp;base64"
                | "data:image/gif;base64"
        )
}

/// Resolves the active stance tag for `primary_actor_id`: uses the current frame's newly updated
/// stance if non-neutral, otherwise falls back to the speaker's persisted `active_stances` entry
/// so neutral follow-up turns never silently drop active `Somber`/`Annoyed`/`Guarded` guards.
pub(super) fn resolve_primary_stance_tag(
    new_stance_opt: Option<&ActorStance>,
    active_stances: &[(String, String, ActorStance)],
    primary_actor_id: &str,
) -> ActorStanceTag {
    new_stance_opt
        .map(|s| s.tag)
        .or_else(|| {
            active_stances
                .iter()
                .find(|(aid, _, _)| aid == primary_actor_id)
                .map(|(_, _, st)| st.tag)
        })
        .unwrap_or(ActorStanceTag::Neutral)
}

/// Strips internal storage-only `<!-- pin -->` / `<!-- /pin -->` markers from wiki text
/// before injecting into LLM prompt zones (disk files and Dreaming pin guards remain untouched).
pub(super) fn strip_pin_markers_for_prompt(raw: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    let mut prev_blank = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("<!-- pin -->")
            || trimmed.eq_ignore_ascii_case("<!-- /pin -->")
        {
            continue;
        }
        let cleaned = line
            .replace("<!-- pin -->", "")
            .replace("<!-- /pin -->", "");
        let is_blank = cleaned.trim().is_empty();
        if is_blank && prev_blank {
            continue;
        }
        prev_blank = is_blank;
        if cleaned == line {
            lines.push(line);
        } else {
            // Rare inline marker case: handled below via owned fallback.
            return strip_pin_markers_owned(raw);
        }
    }
    lines.join("\n").trim().to_string()
}

fn strip_pin_markers_owned(raw: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut prev_blank = false;
    for line in raw.lines() {
        let cleaned = line
            .replace("<!-- pin -->", "")
            .replace("<!-- /pin -->", "")
            .replace("<!-- PIN -->", "")
            .replace("<!-- /PIN -->", "");
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            if prev_blank {
                continue;
            }
            prev_blank = true;
            out.push(String::new());
        } else {
            prev_blank = false;
            out.push(cleaned);
        }
    }
    out.join("\n").trim().to_string()
}

/// Renders Zone 2 low-frequency memory block deterministically so normal turns and proactive turns
/// share byte-for-byte identical Zone 1 + Zone 2 + Zone 3 KV-Cache prefixes.
pub(super) fn render_zone2_block(
    injected: &InjectedMemoryContext,
    scope_cfg: &crate::persona::ResolvedScopeMask,
) -> String {
    let self_index = strip_pin_markers_for_prompt(&injected.self_index);
    let scope_index = strip_pin_markers_for_prompt(&injected.scope_index);
    let mut block = format!("### Self\n{self_index}\n\n### Current Scope\n{scope_index}");
    let owner_canon = strip_pin_markers_for_prompt(&injected.owner_canonical_summary);
    if !owner_canon.is_empty() {
        block.push_str(&format!("\n\n### Owner Canonical Memory\n{owner_canon}"));
    }
    if !injected.custom_knowledge_always.trim().is_empty() {
        block.push_str(&format!(
            "\n\n### Custom Knowledge\n{}",
            injected.custom_knowledge_always.trim()
        ));
    }
    if let Some(mask) = scope_cfg.text.as_deref() {
        block.push_str(&format!("\n\n### Scope Social Mask\n{mask}"));
    }
    block
}

/// Maps Stage 1 stance/tempo/gate/trust signals into all 6 semantic `StanceReason` variants
/// without language-specific keyword tables so grief, conflict, troll, task, support, and banter
/// distinctions work uniformly across languages.
pub(super) fn classify_stance_reason(
    stance: ActorStanceTag,
    tempo: RoomTempoTag,
    gate: GateAction,
    tier: TrustTier,
    is_urgent_or_task: bool,
    text: &str,
) -> StanceReason {
    match stance {
        ActorStanceTag::Somber => StanceReason::Grief,
        ActorStanceTag::Guarded | ActorStanceTag::Annoyed => {
            if tier == TrustTier::Unknown || crate::persona::is_persona_override_directive(text) {
                StanceReason::Troll
            } else {
                StanceReason::Conflict
            }
        }
        ActorStanceTag::Warm => {
            if matches!(tempo, RoomTempoTag::Somber | RoomTempoTag::Warm) {
                StanceReason::Support
            } else {
                StanceReason::Banter
            }
        }
        ActorStanceTag::Playful | ActorStanceTag::Neutral => {
            if matches!(
                gate,
                GateAction::DelegateTask | GateAction::DelegateArtifact
            ) || is_urgent_or_task
            {
                StanceReason::Task
            } else {
                StanceReason::Banter
            }
        }
    }
}

/// Language-agnostic reaction emoji selector over the cross-platform allowlist (`👍`, `😂`, `👀`, `❤️`, `🔥`):
/// enforces somber/defensive guardrails unconditionally, honors Stage 1's `reaction_mood` choice
/// when present, and falls back purely structurally on `(tempo, stance)`.
pub(super) fn select_context_reaction_emoji(
    tempo: RoomTempoTag,
    stance: ActorStanceTag,
    stage1_mood: Option<&str>,
) -> &'static str {
    if tempo == RoomTempoTag::Somber || stance == ActorStanceTag::Somber {
        return "❤️";
    }
    if matches!(stance, ActorStanceTag::Annoyed | ActorStanceTag::Guarded) {
        return "👀";
    }
    if let Some(mood) = stage1_mood.map(str::trim) {
        match mood {
            "laugh" => return "😂",
            "fire" => return "🔥",
            "like" => return "👍",
            "heart" => return "❤️",
            "peek" => return "👀",
            _ => {}
        }
    }
    if stance == ActorStanceTag::Warm || tempo == RoomTempoTag::Warm {
        "❤️"
    } else if stance == ActorStanceTag::Playful || tempo == RoomTempoTag::Lively {
        "😂"
    } else {
        "👀"
    }
}

/// Checks whether `now_ts` falls within `[quiet_start_hour, quiet_end_hour)` in the scope's
/// local timezone (`tz_offset_hours` in `-12..=14`). Supports overnight wrap (e.g. 23 -> 9).
#[cfg(test)]
pub(super) fn is_in_quiet_hours(
    now_ts: i64,
    tz_offset_hours: i8,
    quiet_start: u8,
    quiet_end: u8,
) -> bool {
    is_in_quiet_hours_with_scope_tz(now_ts, None, tz_offset_hours, quiet_start, quiet_end)
}

/// Local hour (`0..=23`) honoring IANA `tz_iana` when configured, falling back to `tz_offset_hours`.
pub(super) fn local_hour_with_scope_tz(
    now_ts: i64,
    tz_iana: Option<&str>,
    tz_offset_hours: i8,
) -> u8 {
    tz_iana
        .and_then(|tz| crate::skills::cron::local_hour_in_tz(now_ts, tz))
        .unwrap_or_else(|| {
            let offset_secs = i64::from(tz_offset_hours.clamp(-12, 14)) * 3_600;
            let local_secs = (now_ts / 1_000).saturating_add(offset_secs);
            (local_secs.rem_euclid(86_400) / 3_600) as u8
        })
}

/// DST-aware quiet-hours check honoring IANA `tz_iana` when configured, falling back to `tz_offset_hours`.
pub(super) fn is_in_quiet_hours_with_scope_tz(
    now_ts: i64,
    tz_iana: Option<&str>,
    tz_offset_hours: i8,
    quiet_start: u8,
    quiet_end: u8,
) -> bool {
    let start = quiet_start % 24;
    let end = quiet_end % 24;
    if start == end {
        return false;
    }
    let hour = local_hour_with_scope_tz(now_ts, tz_iana, tz_offset_hours);
    if start > end {
        hour >= start || hour < end
    } else {
        hour >= start && hour < end
    }
}

pub(super) fn host_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

pub(super) fn append_unpersisted_block(turns: &mut Vec<ChatTurn>, block: Option<&str>) {
    let Some(block) = block else {
        return;
    };
    if let Some(last) = turns.last_mut()
        && last.role == "user"
    {
        last.content.push('\n');
        last.content.push_str(block);
    } else {
        turns.push(ChatTurn {
            role: "user".to_string(),
            content: block.to_string(),
        });
    }
}

pub(super) fn log_turn_telemetry(
    scope: &ActiveScope,
    gate_action: GateAction,
    provider: &str,
    decision_latency_ms: u64,
    degraded_reason: Option<DegradedReason>,
    usage: Option<&TokenUsage>,
) {
    let (in_tok, cached_tok, out_tok, cache_pct) = match usage {
        Some(u) => {
            let pct = if u.input_tokens > 0 {
                (u.cached_tokens as f64 / u.input_tokens as f64) * 100.0
            } else {
                0.0
            };
            (u.input_tokens, u.cached_tokens, u.output_tokens, pct)
        }
        None => (0, 0, 0, 0.0),
    };
    tracing::info!(
        scope = %scope,
        gate = ?gate_action,
        decision_provider = %provider,
        decision_latency_ms,
        degraded = ?degraded_reason,
        input_tokens = in_tok,
        cached_tokens = cached_tok,
        cache_hit_pct = format_args!("{cache_pct:.1}%"),
        output_tokens = out_tok,
        "turn_complete"
    );
}

/// The timezone configured for a scope, or `None` when nobody said where its people live.
pub(crate) fn configured_timezone(cfg: &crate::persona::ResolvedScopeMask) -> Option<String> {
    let offset = cfg.timezone_offset_hours.or_else(env_tz_offset_hours);
    (cfg.timezone.is_some() || offset.is_some())
        .then(|| crate::skills::cron::format_tz_spec(cfg.timezone.as_deref(), offset))
}

pub(super) fn env_tz_offset_hours() -> Option<i8> {
    std::env::var("JUST_MARTIN_TZ_OFFSET_HOURS")
        .ok()
        .and_then(|v| v.trim().parse::<i8>().ok())
        .map(|h| h.clamp(-12, 14))
}

#[cfg(test)]
pub(super) fn coarse_15m_timestamp(epoch_ms: i64) -> String {
    coarse_15m_timestamp_with_tz(epoch_ms, None)
}

/// Formats a DST-aware 15-minute coarse timestamp honoring IANA `tz_iana` when configured,
/// falling back cleanly to `coarse_15m_timestamp_with_tz`.
pub(super) fn coarse_15m_timestamp_with_scope_tz(
    epoch_ms: i64,
    tz_iana: Option<&str>,
    tz_offset_hours: Option<i8>,
) -> String {
    if let Some(tz) = tz_iana
        && let Some(formatted) = crate::skills::cron::coarse_15m_timestamp_in_tz(epoch_ms, tz)
    {
        return formatted;
    }
    coarse_15m_timestamp_with_tz(epoch_ms, tz_offset_hours)
}

/// Formats a 15-minute coarse timestamp for Zone 4 (`<runtime_context_readonly>`).
/// Because Zone 4 sits strictly at the tail AFTER Zones 1–3, this NEVER invalidates Prefix
/// KV-Cache, and 15-minute bucketing keeps Zone 4 stable across rapid bursts too.
pub(super) fn coarse_15m_timestamp_with_tz(epoch_ms: i64, tz_offset_hours: Option<i8>) -> String {
    let utc_secs = epoch_ms.div_euclid(1_000);
    let utc_days = utc_secs.div_euclid(86_400);
    let utc_sod = utc_secs.rem_euclid(86_400) as u32;
    let utc_hour = utc_sod / 3_600;
    let utc_rounded_min = ((utc_sod % 3_600) / 60 / 15) * 15;
    let (u_year, u_month, u_day) = civil_from_days(utc_days);
    let Some(offset) = tz_offset_hours else {
        return format!(
            "{u_year:04}-{u_month:02}-{u_day:02} {utc_hour:02}:{utc_rounded_min:02} UTC"
        );
    };
    let local_secs = utc_secs + i64::from(offset) * 3_600;
    let local_days = local_secs.div_euclid(86_400);
    let local_sod = local_secs.rem_euclid(86_400) as u32;
    let local_hour = local_sod / 3_600;
    let local_rounded_min = ((local_sod % 3_600) / 60 / 15) * 15;
    let (l_year, l_month, l_day) = civil_from_days(local_days);
    // 1970-01-01 was Thursday (index 4 when Sunday = 0)
    const WEEKDAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    let weekday = WEEKDAYS[(local_days + 4).rem_euclid(7) as usize];
    let tz_label = if offset == 0 {
        "UTC".to_string()
    } else {
        format!("UTC{offset:+}")
    };
    format!(
        "{l_year:04}-{l_month:02}-{l_day:02} {local_hour:02}:{local_rounded_min:02} {weekday} {tz_label} (UTC {utc_hour:02}:{utc_rounded_min:02})"
    )
}

/// Howard Hinnant's branch-free Euclidean algorithm converting Unix epoch days (`1970-01-01 = 0`)
/// to proleptic Gregorian `(year, month, day)` with zero external date-crate dependencies.
pub(super) fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}
