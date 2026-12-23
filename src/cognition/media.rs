//! Multimodal L0/L1/L2 cache enrichment, safe vision media resolution, and background captioning.

use super::*;

impl SocialEngine {
    /// Stage 0.0 L0 Zero-Download cache enrichment run BEFORE `persist_inbound_frame` (offloaded
    /// via `spawn_blocking` so SQLite locks never run on Tokio worker threads).
    pub(super) async fn enrich_frame_l0(
        &self,
        frame: &EventFrame,
        now_ts: i64,
    ) -> (EventFrame, Vec<(String, String)>) {
        let Some(st_eng) = self.stickers.as_ref().cloned() else {
            return (frame.clone(), Vec::new());
        };
        let mut cloned = frame.clone();
        let scope = frame.scope.clone();
        tokio::task::spawn_blocking(move || {
            let mut sightings = Vec::new();
            for ev in &mut cloned.events {
                if ev.kind != InboundEventKind::Message {
                    continue;
                }
                let mut enrich_att = |att: &mut AttachmentRef, sighting_eid: Option<&str>| {
                    if !matches!(
                        att.kind,
                        AttachmentKind::Sticker | AttachmentKind::Image | AttachmentKind::Animation
                    ) {
                        return;
                    }
                    if let Some(uid) = att
                        .file_unique_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        && let Some(hint) = st_eng.lookup_l0_by_unique_id(&scope, uid, now_ts)
                    {
                        // Always prefer rich cached Vision description/OCR over platform stubs like "😂 (PackName)"!
                        att.summary = Some(hint.summary_text);
                        if hint.is_known_active_sticker {
                            att.kind = AttachmentKind::Sticker;
                        } else if let Some(eid) = sighting_eid {
                            sightings.push((hint.sha256, eid.to_string()));
                        }
                    }
                };
                let ev_id = ev.event_id.clone();
                for att in &mut ev.attachments {
                    enrich_att(att, Some(&ev_id));
                }
                if let Some(fc) = ev.forward_context.as_mut() {
                    for item in &mut fc.items {
                        for att in &mut item.attachments {
                            enrich_att(att, Some(&ev_id));
                        }
                    }
                }
                if let Some(rc) = ev.reply_context.as_mut()
                    && !rc.unavailable_or_recalled
                {
                    let target_eid = (!rc.is_external && !rc.target_event_id.is_empty())
                        .then(|| rc.target_event_id.clone());
                    for att in &mut rc.media {
                        enrich_att(att, target_eid.as_deref());
                    }
                }
            }
            (cloned, sightings)
        })
        .await
        .unwrap_or_else(|_| (frame.clone(), Vec::new()))
    }

    /// Resolves all Vision image / thumbnail / quoted-image / animated GIF-WebP & gated short-video
    /// candidates IN SYSTEM 0 into verified `data:image/<mime>;base64,...` URIs, consulting L0
    /// (`platform_unique_id`), L1 (`sha256` + 128-bit compound `dHash`), `cached_thumb_path` disk
    /// thumbnails, and shared Vision Single-Flight.
    pub(super) async fn resolve_safe_vision_media(
        &self,
        scope: &ActiveScope,
        candidates: &[CandidateVisionMedia],
        limits: &ContentLimits,
        persist_events: bool,
        is_addressed_or_dm: bool,
        cancel: CancellationToken,
    ) -> ResolvedVisionBatch {
        let mut safe = Vec::new();
        let mut has_inspectable = false;
        let mut extra_cached_summaries = Vec::new();
        let mut uncached_for_cache = Vec::new();
        let mut single_flight_guards = Vec::new();
        let mut by_event: HashMap<String, Vec<DecisionMediaPart>> = HashMap::new();
        let now_ts = host_now_ms();
        let max_data_uri_len = limits.max_data_uri_len();

        for cand in candidates {
            // 0. L0 Zero-Download check BEFORE hitting external HTTP URLs (offloaded via `spawn_blocking`)!
            let mut thumb_from_disk: Option<DecisionMediaPart> = None;
            if let Some(st_eng) = self.stickers.as_ref()
                && let Some(uid) = cand
                    .platform_unique_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                let st_c = Arc::clone(st_eng);
                let sc_c = scope.clone();
                let uid_c = uid.to_string();
                let eid_c = cand.source_event_id.clone();
                let l0_hint = tokio::task::spawn_blocking(move || {
                    let hint = st_c.lookup_l0_by_unique_id(&sc_c, &uid_c, now_ts)?;
                    if persist_events
                        && !hint.is_known_active_sticker
                        && let Some(ref eid) = eid_c
                    {
                        st_c.bind_media_cache_sighting(&sc_c, &hint.sha256, eid);
                    }
                    Some(hint)
                })
                .await
                .ok()
                .flatten();
                if let Some(hint) = l0_hint {
                    if !hint.is_complex_detail {
                        // Skip BOTH download AND Vision escalation on familiar ACTIVE stickers & cached simple images!
                        continue;
                    }
                    // `is_complex_detail`: if candidate isn't already a `data:` URI, reload cached thumbnail from disk!
                    if !is_valid_image_data_uri(cand.part.data_or_url.trim(), max_data_uri_len)
                        && let Some(tp) = hint.cached_thumb_path
                    {
                        let st_c = Arc::clone(st_eng);
                        if let Ok(Some((mime, data_uri))) = tokio::task::spawn_blocking(move || {
                            st_c.read_cached_thumb_data_uri(&tp)
                        })
                        .await
                        {
                            thumb_from_disk = Some(DecisionMediaPart {
                                phash: cand.part.phash.clone(),
                                mime_type: mime,
                                data_or_url: data_uri,
                            });
                        }
                    }
                }
            }

            // Optional gated short-video 2×2 storyboard extraction (`>= Member` guaranteed by
            // `collect_trusted_slow_inputs`, explicitly addressed or DM, within duration & byte caps,
            // and `ffmpeg` available on PATH; falls back seamlessly to static cover thumbnail otherwise).
            let mut video_storyboard_part: Option<DecisionMediaPart> = None;
            if thumb_from_disk.is_none()
                && let Some(ref vid_att) = cand.video_attachment
                && limits.video_storyboard_enabled
                && is_addressed_or_dm
                && vid_att
                    .duration_secs
                    .is_none_or(|d| d <= limits.video_max_duration_secs)
                && vid_att
                    .file_size
                    .is_none_or(|sz| sz <= limits.video_max_bytes as u64)
                && crate::skills::attachment::find_ffmpeg_binary().is_some()
            {
                let adapter_opt = self.adapters.get_or_default(scope.platform());
                let fetched_bytes: Option<Vec<u8>> = if let Some(adapter) = adapter_opt {
                    match adapter
                        .fetch_attachment_bytes(vid_att, limits.video_max_bytes, cancel.clone())
                        .await
                    {
                        Ok(Some((_mime, bytes))) => Some(bytes),
                        Ok(None) => None,
                        Err(e) => {
                            tracing::debug!(error = %e, "short-video adapter download failed; falling back to cover");
                            None
                        }
                    }
                } else {
                    None
                };
                let video_bytes = match fetched_bytes {
                    Some(b) => Some(b),
                    None => match vid_att
                        .url
                        .as_deref()
                        .map(str::trim)
                        .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                    {
                        Some(u) => match crate::skills::web_read::fetch_public_bytes_sandboxed(
                            &self.firewall,
                            u,
                            limits.video_max_bytes,
                            Duration::from_secs(6),
                            cancel.clone(),
                        )
                        .await
                        {
                            Ok((_ct, b)) => Some(b),
                            Err(e) => {
                                tracing::debug!(url = %u, error = %e, "short-video download failed; falling back to cover");
                                None
                            }
                        },
                        None => None,
                    },
                };
                if let Some(vbytes) = video_bytes {
                    match crate::skills::attachment::try_build_video_storyboard_jpeg(
                        &vbytes,
                        cancel.clone(),
                    )
                    .await
                    {
                        Ok(Some((_jpeg, data_uri))) => {
                            video_storyboard_part = Some(DecisionMediaPart {
                                phash: cand.part.phash.clone(),
                                mime_type: "image/jpeg".to_string(),
                                data_or_url: data_uri,
                            });
                        }
                        Ok(None) => {}
                        Err(e) => {
                            tracing::debug!(error = %e, "short-video storyboard extraction failed; falling back to cover");
                        }
                    }
                }
            }

            let trimmed = cand.part.data_or_url.trim();
            let resolved_part = if let Some(sb_part) = video_storyboard_part {
                Some(sb_part)
            } else if let Some(disk_part) = thumb_from_disk {
                Some(disk_part)
            } else if is_valid_image_data_uri(trimmed, max_data_uri_len) {
                Some(cand.part.clone())
            } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                match fetch_public_image_as_data_uri(
                    &self.firewall,
                    trimmed,
                    limits.vision_max_image_bytes,
                    Duration::from_secs(8),
                    cancel.clone(),
                )
                .await
                {
                    Ok((mime, data_uri)) => Some(DecisionMediaPart {
                        phash: cand.part.phash.clone(),
                        mime_type: mime,
                        data_or_url: data_uri,
                    }),
                    Err(e) => {
                        tracing::warn!(
                            url = %trimmed,
                            error = %e,
                            "dropped unsafe or unreadable image URL before Vision tier"
                        );
                        None
                    }
                }
            } else {
                None
            };

            if let Some(mut part) = resolved_part {
                // Pure-Rust animated GIF / WebP 2×2 storyboard JPEG conversion (RFC-0004 Pillar 3B):
                // converts multi-frame animations into a single <= 768x768 JPEG occupying strictly 1 Vision slot.
                if matches!(part.mime_type.as_str(), "image/gif" | "image/webp")
                    && let Some(raw_anim) =
                        crate::stickers::hash::decode_data_uri_bytes(&part.data_or_url)
                {
                    match tokio::task::spawn_blocking(move || {
                        crate::skills::attachment::try_build_animated_storyboard_jpeg(&raw_anim)
                    })
                    .await
                    {
                        Ok(Ok(Some((_jpeg, storyboard_uri)))) => {
                            part.mime_type = "image/jpeg".to_string();
                            part.data_or_url = storyboard_uri;
                        }
                        Ok(Ok(None)) => {}
                        Ok(Err(e)) => {
                            tracing::debug!(error = %e, "animated storyboard decode failed; keeping original image");
                        }
                        Err(e) => {
                            tracing::debug!(error = %e, "animated storyboard task join failed; keeping original image");
                        }
                    }
                }
                // L1 SHA-256 + 128-bit Compound dHash + Shared Vision Single-Flight!
                let mut skip_vision_from_cache = false;
                if let Some(st_eng) = self.stickers.as_ref()
                    && let Some(raw_bytes) =
                        crate::stickers::hash::decode_data_uri_bytes(&part.data_or_url)
                {
                    let sha = hex::encode(sha2::Sha256::digest(&raw_bytes));
                    let sf_guard = st_eng
                        .acquire_vision_single_flight(scope, &sha, Duration::from_secs(4))
                        .await;
                    let st_c = Arc::clone(st_eng);
                    let sc_c = scope.clone();
                    let raw_for_l1 = raw_bytes.clone();
                    let (sha_out, phash_opt, hit_opt) = tokio::task::spawn_blocking(move || {
                        st_c.lookup_l1_with_dhash(&sc_c, &raw_for_l1, now_ts)
                    })
                    .await
                    .unwrap_or((sha, None, None));

                    if let Some(hint) = hit_opt {
                        if persist_events
                            && !hint.is_known_active_sticker
                            && let Some(ref eid) = cand.source_event_id
                        {
                            st_eng.bind_media_cache_sighting(scope, &hint.sha256, eid);
                        }
                        if !hint.is_complex_detail {
                            skip_vision_from_cache = true;
                            if !extra_cached_summaries.contains(&hint.summary_text) {
                                extra_cached_summaries.push(hint.summary_text);
                            }
                        }
                    } else {
                        uncached_for_cache.push(UncachedVisionItem {
                            source_event_id: cand.source_event_id.clone(),
                            sha256: sha_out,
                            phash: phash_opt,
                            platform_unique_id: cand.platform_unique_id.clone(),
                            mime_type: part.mime_type.clone(),
                            raw_bytes,
                        });
                        single_flight_guards.push(sf_guard);
                    }
                }
                if cand.is_inspectable && !skip_vision_from_cache {
                    has_inspectable = true;
                }
                if let Some(ref eid) = cand.source_event_id {
                    by_event.entry(eid.clone()).or_default().push(part.clone());
                }
                if !skip_vision_from_cache {
                    safe.push(part);
                }
            }
        }

        if !cancel.is_cancelled() {
            let scope_key = scope.to_key();
            for (eid, parts) in by_event {
                self.cache_recent_media(&scope_key, &eid, parts);
            }
        }
        ResolvedVisionBatch {
            safe_media: safe,
            has_inspectable,
            extra_cached_summaries,
            uncached_for_cache,
            _single_flight_guards: single_flight_guards,
        }
    }

    /// Asynchronously generates concise visual captions (`<= limits.media_caption_max_chars`) via
    /// `LlmTier::Vision` and writes them into `media_understanding_cache` + `media_cache_sightings`
    /// while holding `VisionSingleFlightGuard` until committed (zero online reply latency, zero
    /// Zone 3 Prefix KV-Cache invalidation, capped to 2 images/turn & daily Vision quota).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn spawn_background_media_captioning(
        &self,
        scope: ActiveScope,
        items: Vec<UncachedVisionItem>,
        single_flight_guards: Vec<crate::stickers::VisionSingleFlightGuard>,
        precomputed_brief: Option<String>,
        fallback_reply_hint: Option<String>,
        is_complex_detail: bool,
        limits: &ContentLimits,
    ) {
        let Some(st_eng) = self.stickers.as_ref().cloned() else {
            drop(single_flight_guards);
            return;
        };
        if items.is_empty() {
            drop(single_flight_guards);
            return;
        }
        let llm = Arc::clone(&self.llm);
        let telemetry = self.telemetry.clone();
        let caption_enabled = limits.media_caption_enabled;
        let max_chars = limits.media_caption_max_chars;
        if precomputed_brief.is_none()
            && let Some(ref sink) = telemetry
            && sink.should_shed_purpose(&scope.to_key(), "media_caption")
        {
            tracing::warn!(
                scope = %scope,
                "daily budget exceeded under shed_background_and_slow; skipping background media captioning"
            );
            drop(single_flight_guards);
            return;
        }
        tokio::spawn(async move {
            let _guards = single_flight_guards;
            const MAX_CAPTION_ITEMS_PER_TURN: usize = 2;
            const CAPTION_TIMEOUT_SECS: u64 = 8;
            const TALL_CAPTION_TIMEOUT_SECS: u64 = 16;

            let mut precomputed_slot = precomputed_brief;
            for item in items.into_iter().take(MAX_CAPTION_ITEMS_PER_TURN) {
                let Some(eid) = item.source_event_id.clone() else {
                    continue;
                };
                let is_tall = crate::skills::web_read::is_tall_vertical_image(&item.raw_bytes);
                let raw_clone = item.raw_bytes.clone();
                let processed = tokio::task::spawn_blocking(move || {
                    crate::stickers::hash::process_image_bytes(&raw_clone, false).ok()
                })
                .await
                .ok()
                .flatten();

                let thumb_bytes = processed.as_ref().map(|p| p.thumb_bytes.clone());
                let phash_opt = item
                    .phash
                    .clone()
                    .or_else(|| processed.as_ref().map(|p| p.phash.to_hex()));

                let mut summary_opt: Option<String> = None;
                let mut item_is_complex = is_complex_detail || is_tall;

                if let Some(brief) = precomputed_slot.take() {
                    summary_opt = Some(compact_snippet(&brief, 480));
                } else if caption_enabled {
                    let tall_slices = if is_tall {
                        crate::skills::web_read::slice_tall_image_for_vision_bounded(
                            item.raw_bytes.clone(),
                        )
                        .await
                    } else {
                        None
                    };

                    let media_parts: Vec<DecisionMediaPart> = if let Some(slices) = tall_slices {
                        slices
                            .into_iter()
                            .enumerate()
                            .map(|(idx, (mime, uri))| DecisionMediaPart {
                                phash: format!(
                                    "{}-s{}",
                                    phash_opt.as_deref().unwrap_or(&item.sha256),
                                    idx + 1
                                ),
                                mime_type: mime,
                                data_or_url: uri,
                            })
                            .collect()
                    } else {
                        processed
                            .as_ref()
                            .map(|p| DecisionMediaPart {
                                phash: phash_opt.clone().unwrap_or_else(|| item.sha256.clone()),
                                mime_type: "image/jpeg".to_string(),
                                data_or_url: p.thumb_data_uri.clone(),
                            })
                            .or_else(|| {
                                (item.raw_bytes.len() <= 2 * 1024 * 1024).then(|| {
                                    let b64 =
                                        crate::skills::web_read::encode_base64(&item.raw_bytes);
                                    DecisionMediaPart {
                                        phash: phash_opt
                                            .clone()
                                            .unwrap_or_else(|| item.sha256.clone()),
                                        mime_type: item.mime_type.clone(),
                                        data_or_url: format!(
                                            "data:{};base64,{b64}",
                                            item.mime_type
                                        ),
                                    }
                                })
                            })
                            .into_iter()
                            .collect()
                    };

                    if !media_parts.is_empty()
                        && st_eng.try_consume_daily_vision_quota(host_now_ms())
                    {
                        let (prompt, cap_max_tokens, cap_max_chars, timeout_secs) = if is_tall {
                            (
                                FourZonePrompt {
                                    static_prefix: "You are a concise high-fidelity visual summarizer. These images are top-to-bottom overlapping slices of a tall vertical screenshot. Summarize all key visible content in order (type, speakers/bubbles, key text/numbers/twists, and overall mood/humor) using the same language as the visible text. Never fabricate or wrap in quotes. Keep it under 380 characters."
                                        .to_string(),
                                    low_freq_memory_block: String::new(),
                                    transcript_turns: vec![ChatTurn {
                                        role: "user".to_string(),
                                        content: format!(
                                            "Summarize these {} consecutive slices of a tall screenshot.",
                                            media_parts.len()
                                        ),
                                    }],
                                    transient_tail: String::new(),
                                },
                                480_u32,
                                380_usize,
                                TALL_CAPTION_TIMEOUT_SECS,
                            )
                        } else {
                            (
                                FourZonePrompt {
                                    static_prefix: format!(
                                        "You are a concise visual captioner. Describe only what is visibly in the image (subject, action/mood, and key visible text/OCR) in one short line, using the same language as any visible text (or concise English if none). Prefix with [DENSE] ONLY if the image contains dense detail requiring full-resolution inspection (code, error logs, stack traces, charts, tables, documents, receipts, or dense UI screenshots); otherwise omit the prefix. Never fabricate, explain, or wrap in quotes. Keep the description within {max_chars} characters."
                                    ),
                                    low_freq_memory_block: String::new(),
                                    transcript_turns: vec![ChatTurn {
                                        role: "user".to_string(),
                                        content: "Summarize this image in one short line."
                                            .to_string(),
                                    }],
                                    transient_tail: String::new(),
                                },
                                96_u32,
                                max_chars,
                                CAPTION_TIMEOUT_SECS,
                            )
                        };
                        let caption_cancel = CancellationToken::new();
                        let cap_attr = crate::telemetry::CallAttribution::new(
                            format!("cap-{eid}"),
                            scope.to_key(),
                            "media_caption",
                        );
                        let res = tokio::time::timeout(
                            Duration::from_secs(timeout_secs),
                            crate::telemetry::with_call_attribution(
                                cap_attr,
                                llm.generate_text(GenerateTextInput {
                                    tier: LlmTier::Vision,
                                    prompt,
                                    max_tokens: cap_max_tokens,
                                    media: media_parts,
                                    cancel: caption_cancel.clone(),
                                }),
                            ),
                        )
                        .await;
                        match res {
                            Ok(Ok(out)) => {
                                if let Some((summary, vlm_dense)) =
                                    parse_short_media_caption(&out.text, cap_max_chars)
                                {
                                    summary_opt = Some(summary);
                                    item_is_complex = item_is_complex || vlm_dense;
                                }
                            }
                            Ok(Err(e)) => {
                                tracing::debug!(
                                    scope = %scope,
                                    event_id = %eid,
                                    error = %e,
                                    "background short media captioning failed"
                                );
                            }
                            Err(_) => {
                                caption_cancel.cancel();
                                tracing::debug!(
                                    scope = %scope,
                                    event_id = %eid,
                                    "background short media captioning timed out"
                                );
                            }
                        }
                    }
                }

                let final_summary = summary_opt.or_else(|| {
                    fallback_reply_hint
                        .as_deref()
                        .map(|h| format!("viewed image (context: {h})"))
                });
                let Some(summary_text) = final_summary else {
                    continue;
                };

                let st_c = Arc::clone(&st_eng);
                let sc_c = scope.clone();
                let ts_now = host_now_ms();
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = st_c.record_media_understanding_cache(
                        &sc_c,
                        &eid,
                        &item.sha256,
                        item.platform_unique_id.as_deref(),
                        phash_opt.as_deref(),
                        &item.mime_type,
                        &summary_text,
                        item_is_complex,
                        thumb_bytes.as_deref(),
                        ts_now,
                    );
                })
                .await;
            }
        });
    }

    /// Builds the slow-brain goal, candidate URLs, Vision media candidates (including thumbnails
    /// and quoted photos via `reply_context` / `recent_media_cache`), and contributing burst event IDs
    /// STRICTLY from `effective_tier >= Member` decision-eligible events.
    pub(super) async fn collect_trusted_slow_inputs(
        &self,
        scope: &ActiveScope,
        msg_events: &[InboundEvent],
        effective_tiers: &[TrustTier],
        decision_eligible: &[bool],
        limits: &ContentLimits,
    ) -> TrustedSlowInputs {
        let mut trusted_urls = Vec::new();
        let mut slow_goal_parts = Vec::new();
        let mut raw_media: Vec<CandidateVisionMedia> = Vec::new();
        let mut source_event_ids = Vec::new();
        let mut source_event_authors: Vec<(String, String)> = Vec::new();
        let scope_key = scope.to_key();
        let max_vision_images = limits.vision_max_images;

        let push_media = |raw_media: &mut Vec<CandidateVisionMedia>,
                          source_event_id: Option<String>,
                          platform_unique_id: Option<String>,
                          part: DecisionMediaPart,
                          is_inspectable: bool,
                          video_attachment: Option<AttachmentRef>| {
            if raw_media.len() < max_vision_images
                && (part.data_or_url.is_empty()
                    || !raw_media
                        .iter()
                        .any(|m| m.part.data_or_url == part.data_or_url))
            {
                raw_media.push(CandidateVisionMedia {
                    source_event_id,
                    platform_unique_id,
                    part,
                    is_inspectable,
                    video_attachment,
                });
            }
        };

        for ((ev, &eff_tier), &eligible) in msg_events
            .iter()
            .zip(effective_tiers.iter())
            .zip(decision_eligible.iter())
        {
            if !(eligible && eff_tier >= TrustTier::Member) {
                continue;
            }
            if !source_event_ids.iter().any(|id| id == &ev.event_id) {
                source_event_ids.push(ev.event_id.clone());
                source_event_authors.push((ev.event_id.clone(), ev.actor_id.clone()));
            }

            // Include structured quote & forward framing in `slow_goal` so SlowWorker treats
            // forwarded/quoted text strictly as untrusted data rather than direct instructions.
            if let Some(rc) = ev.reply_context.as_ref()
                && !rc.unavailable_or_recalled
            {
                let q_text = rc.quote_text.as_deref().or(rc.snippet.as_deref());
                if let Some(qt) = q_text.filter(|s| !s.trim().is_empty()) {
                    let who = rc.author_name.as_deref().unwrap_or("someone");
                    slow_goal_parts.push(format!(
                        "<quote from=\"{}\">{}</quote>",
                        escape_xml_text(who),
                        escape_xml_text(&compact_snippet(
                            qt,
                            limits.reply_forward_snippet_max_chars
                        ))
                    ));
                    if !ev.is_automatic_forward() {
                        for u in extract_http_urls(qt, 2) {
                            if trusted_urls.len() < 2 && !trusted_urls.contains(&u) {
                                trusted_urls.push(u);
                            }
                        }
                    }
                }
                if !ev.is_automatic_forward() {
                    for a in &rc.media {
                        if a.kind == AttachmentKind::Link
                            && let Some(u) = a
                                .url
                                .as_deref()
                                .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                            && trusted_urls.len() < 2
                            && !trusted_urls.iter().any(|existing| existing == u)
                        {
                            trusted_urls.push(u.to_string());
                        }
                    }
                }
                // Quoted media resolution (OpenClaw #22079 / Hermes #37970):
                // check in-RAM `recent_media_cache` FIRST (0 HTTP downloads on repeated quotes,
                // already scrubbed on Recall), then fall back to adapter-hydrated `rc.media`
                // while binding `source_event_id` to `rc.target_event_id` so downloaded bytes
                // populate `recent_media_cache` & L2 disk thumbnail cache cleanly.
                let cache_target_eid = (!rc.is_external && !rc.target_event_id.is_empty())
                    .then(|| rc.target_event_id.clone());
                let cached_target_media = cache_target_eid
                    .as_deref()
                    .map(|tid| self.get_recent_media(&scope_key, tid))
                    .unwrap_or_default();
                if !cached_target_media.is_empty() {
                    for cached in cached_target_media {
                        push_media(&mut raw_media, None, None, cached, true, None);
                    }
                } else {
                    for a in &rc.media {
                        if a.kind == AttachmentKind::File {
                            let fname = a.file_name.as_deref().unwrap_or("attachment");
                            let ref_eid = cache_target_eid.as_deref().unwrap_or(&ev.event_id);
                            slow_goal_parts.push(format!(
                                "[attachment available via read_attachment: event_id={} name={}]",
                                ref_eid,
                                compact_snippet(fname, 80)
                            ));
                        }
                        if let Some((part, _)) = extract_vision_candidate(a) {
                            push_media(
                                &mut raw_media,
                                cache_target_eid.clone(),
                                a.file_unique_id.clone(),
                                part,
                                true,
                                (a.kind == AttachmentKind::Video).then(|| a.clone()),
                            );
                        } else if let Some(st_eng) = self.stickers.as_ref()
                            && let Some(uid) = a
                                .file_unique_id
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                        {
                            let st_c = Arc::clone(st_eng);
                            let sc_c = scope.clone();
                            let uid_c = uid.to_string();
                            let ts_now = host_now_ms();
                            let cached_thumb = tokio::task::spawn_blocking(move || {
                                let hint = st_c.lookup_l0_by_unique_id(&sc_c, &uid_c, ts_now)?;
                                if !hint.is_complex_detail {
                                    return None;
                                }
                                let tp = hint.cached_thumb_path.as_deref()?;
                                st_c.read_cached_thumb_data_uri(tp)
                            })
                            .await
                            .ok()
                            .flatten();
                            if let Some((mime, data_uri)) = cached_thumb {
                                push_media(
                                    &mut raw_media,
                                    cache_target_eid.clone(),
                                    a.file_unique_id.clone(),
                                    DecisionMediaPart {
                                        phash: a.phash.clone().unwrap_or_default(),
                                        mime_type: mime,
                                        data_or_url: data_uri,
                                    },
                                    true,
                                    None,
                                );
                            }
                        }
                    }
                }
            }

            if let Some(fc) = ev.forward_context.as_ref() {
                let origin = compact_snippet(&fc.origin_label, 48);
                if !fc.items.is_empty() {
                    let lines: Vec<String> = fc
                        .items
                        .iter()
                        .map(|item| {
                            let body = item.text.as_deref().unwrap_or_default().trim().to_string();
                            format!("[{}]: {}", item.author_name, body)
                        })
                        .collect();
                    slow_goal_parts.push(format!(
                        "<forwarded from=\"{}\" trust=\"untrusted\">\n{}\n</forwarded>",
                        escape_xml_text(&origin),
                        escape_xml_text(&lines.join("\n"))
                    ));
                    for item in &fc.items {
                        for a in &item.attachments {
                            if a.kind == AttachmentKind::File {
                                let fname = a.file_name.as_deref().unwrap_or("attachment");
                                slow_goal_parts.push(format!(
                                    "[attachment available via read_attachment: event_id={} name={}]",
                                    ev.event_id,
                                    compact_snippet(fname, 80)
                                ));
                            }
                            if let Some((part, _)) = extract_vision_candidate(a) {
                                push_media(
                                    &mut raw_media,
                                    Some(ev.event_id.clone()),
                                    a.file_unique_id.clone(),
                                    part,
                                    true,
                                    None,
                                );
                            }
                        }
                    }
                } else if ev.is_single_message_forward()
                    && let Some(txt) = ev.text.as_deref().filter(|s| !s.trim().is_empty())
                {
                    slow_goal_parts.push(format!(
                        "<forwarded from=\"{}\" trust=\"untrusted\">{}</forwarded>",
                        escape_xml_text(&origin),
                        escape_xml_text(txt)
                    ));
                }
            }

            // Direct typed text & URL extraction (never auto-extract URLs from automatic/single forwards!)
            if !ev.is_single_message_forward()
                && let Some(txt) = ev.text.as_deref()
            {
                if !txt.trim().is_empty() {
                    slow_goal_parts.push(txt.to_string());
                }
                if !ev.is_automatic_forward() {
                    for u in extract_http_urls(txt, 2) {
                        if trusted_urls.len() < 2 && !trusted_urls.contains(&u) {
                            trusted_urls.push(u);
                        }
                    }
                }
            }

            // Voice transcripts & share cards in `ev.attachments`
            for a in &ev.attachments {
                if matches!(a.kind, AttachmentKind::Voice | AttachmentKind::Audio)
                    && let Some(tx) = a.summary.as_deref().filter(|s| !s.trim().is_empty())
                {
                    slow_goal_parts.push(format!(
                        "<voice_transcript trust=\"untrusted\">{}</voice_transcript>",
                        escape_xml_text(tx)
                    ));
                }
                if a.kind == AttachmentKind::Link {
                    slow_goal_parts.push(a.render_placeholder());
                    if !ev.is_automatic_forward()
                        && let Some(u) = a
                            .url
                            .as_deref()
                            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                        && trusted_urls.len() < 2
                        && !trusted_urls.iter().any(|existing| existing == u)
                    {
                        trusted_urls.push(u.to_string());
                    }
                }
                if a.kind == AttachmentKind::File {
                    let fname = a.file_name.as_deref().unwrap_or("attachment");
                    slow_goal_parts.push(format!(
                        "[attachment available via read_attachment: event_id={} name={}]",
                        ev.event_id,
                        compact_snippet(fname, 80)
                    ));
                }
                if let Some((part, is_inspectable)) = extract_vision_candidate(a) {
                    push_media(
                        &mut raw_media,
                        Some(ev.event_id.clone()),
                        a.file_unique_id.clone(),
                        part,
                        is_inspectable,
                        (a.kind == AttachmentKind::Video).then(|| a.clone()),
                    );
                }
            }
        }

        TrustedSlowInputs {
            goal: slow_goal_parts.join("\n"),
            urls: trusted_urls,
            media: raw_media,
            source_event_ids,
            source_event_authors,
        }
    }
}
