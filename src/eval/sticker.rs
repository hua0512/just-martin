//! Deterministic offline Sticker Engine & Three-Tier Media Cache evaluation suite (`cargo run -- eval`).
//!
//! Verifies:
//! 1. Live V1 SQLite table-swap migration (`memory_embeddings` & `sticker_bank`) + `VACUUM` FTS5 integrity;
//! 2. Strict cross-group isolation (`privacy_leaks = 0`) + adapter canonical path confinement;
//! 3. Atomic recall erasure (sole sighting wipes DB/FTS5/embeddings/disk; multi-sighting preserves);
//! 4. 128-bit compound `dHash` (no Panda-head collision, rejected white-bg screenshot never blocks text memes)
//!    + Multimodal Vision safety tombstone + Three-Tier L0/L1/L2 image cache & recall wipe;
//! 5. Canary smuggling block, `DirectArtifact` JSX `<Sticker/>` preservation, `Somber` hard veto, pure-sticker turn;
//! 6. Hybrid `vibe` `recall@3`, 6h anti-repeat, passive 90s feedback, and default 200-cap LFU-Decay eviction.

use crate::cognition::{DispatchOptions, SocialEngine};
use crate::core::seams::{
    EmbeddingConfigMeta, EmbeddingOutput, EmbeddingPurpose, EmbeddingSeam, GenerateTextInput,
    GenerateTextOutput, LlmSeam, SeamError,
};
use crate::core::types::{
    ActiveScope, ActorStanceTag, AttachmentKind, AttachmentRef, EventFrame, InboundEvent,
    InboundEventKind, OutboundAction, RoomTempoTag, TokenUsage, TrustTier,
};
use crate::decision::{DecisionRouter, System0RulesProvider};
use crate::harness::firewall::ScopeFirewall;
use crate::memory::store::ScopedMemoryStore;
use crate::memory::v2_store::{StickerCurationUpdate, StickerIntakeRequest, StickerStatus};
use crate::persona::{OutboundBlockReason, PersonaRegistry};
use crate::skills::web_read::encode_base64;
use crate::stickers::hash::{process_image_bytes, read_confined_sticker_bytes};
use crate::stickers::{
    StickerEngine, StickerEngineConfig, StickerIntakeJob, StickerSelectInput, StickerSelectorMode,
};
use async_trait::async_trait;
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use rusqlite::Connection;
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

struct TempEvalDir(std::path::PathBuf);

impl TempEvalDir {
    fn new(prefix: &str) -> std::io::Result<Self> {
        let p = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p)?;
        Ok(Self(p))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempEvalDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone)]
pub struct StickerEvalSummary {
    pub passed: usize,
    pub total: usize,
    pub privacy_leaks: usize,
    pub ghost_stickers: usize,
    pub somber_stickers_sent: usize,
    pub vibe_recall_at_3: f64,
    pub failures: Vec<String>,
}

impl StickerEvalSummary {
    pub fn format_report(&self) -> String {
        let mut out = format!(
            "Sticker & Media-Cache Eval: {}/{} passed (privacy_leaks={}, ghost_stickers={}, somber_sent={}, vibe@3={:.1}%)",
            self.passed,
            self.total,
            self.privacy_leaks,
            self.ghost_stickers,
            self.somber_stickers_sent,
            self.vibe_recall_at_3 * 100.0,
        );
        for f in &self.failures {
            out.push_str(&format!("\n  FAIL: {f}"));
        }
        out
    }
}

fn make_textured_meme_png(seed: u32, bottom_variant: u32) -> Vec<u8> {
    let mut img = RgbaImage::new(128, 128);
    for y in 0..72 {
        for x in 0..128 {
            let v = (((x * (5 + (seed % 7)) + y * (11 + (seed % 5)) + seed * 17) % 210) + 20) as u8;
            img.put_pixel(x, y, Rgba([v, v.wrapping_add(13), 255 - v, 255]));
        }
    }
    for y in 72..128 {
        for x in 0..128 {
            let v = if bottom_variant == 0 {
                if (x / 8) % 2 == 0 { 15 } else { 240 }
            } else if bottom_variant == 1 {
                if ((x + y) / 6) % 2 == 0 { 240 } else { 20 }
            } else if (y / 6) % 2 == 0 {
                30
            } else {
                235
            };
            img.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img)
        .write_to(&mut buf, ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}

fn make_white_card_png(dot_x: u32) -> Vec<u8> {
    let mut img = RgbaImage::from_pixel(96, 96, Rgba([255, 255, 255, 255]));
    img.put_pixel(dot_x % 90, 48, Rgba([10, 10, 10, 255]));
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img)
        .write_to(&mut buf, ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}

fn mk_msg(
    scope: &ActiveScope,
    event_id: &str,
    actor_id: &str,
    text: &str,
    ts: i64,
) -> InboundEvent {
    InboundEvent {
        event_id: event_id.into(),
        seq: None,
        ts,
        platform: scope.platform().to_string(),
        scope: scope.clone(),
        channel_id: "ch1".into(),
        actor_id: actor_id.into(),
        actor_name: actor_id.into(),
        trust_tier: TrustTier::Member,
        kind: InboundEventKind::Message,
        text: Some(text.into()),
        reply_to_event_id: None,
        target_event_id: None,
        mentions_bot: false,
        attachments: Vec::new(),
        reply_context: None,
        forward_context: None,
        media_group_id: None,
    }
}

struct ScriptedVisionCuratorLlm {
    calls: Arc<AtomicUsize>,
    reject_phash: Option<String>,
}

#[async_trait]
impl LlmSeam for ScriptedVisionCuratorLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let ph = input.media.first().map(|m| m.phash.as_str()).unwrap_or("");
        let is_rejected = self.reject_phash.as_deref().is_some_and(|rp| rp == ph);
        let json = if is_rejected {
            serde_json::json!({
                "safety": {
                    "is_nsfw_or_gore": false,
                    "is_real_human_photo_or_selfie": false,
                    "is_chat_screenshot_or_pii": true,
                    "is_sensitive_political_or_hate": false,
                    "is_ad_or_qrcode": false
                },
                "is_meme_or_sticker": false,
                "is_complex_detail": false,
                "visual_desc": "聊天记录截图",
                "ocr_text": "",
                "vibe_tags": [],
                "usage_example": "",
                "emotion_fit": [],
                "forbidden_tempos": ["somber"]
            })
        } else {
            serde_json::json!({
                "safety": {
                    "is_nsfw_or_gore": false,
                    "is_real_human_photo_or_selfie": false,
                    "is_chat_screenshot_or_pii": false,
                    "is_sensitive_political_or_hate": false,
                    "is_ad_or_qrcode": false
                },
                "is_meme_or_sticker": true,
                "is_complex_detail": false,
                "visual_desc": "一只无语翻白眼的橘猫",
                "ocr_text": "真的会谢",
                "vibe_tags": ["无语", "翻白眼", "吐槽", "离谱"],
                "usage_example": "群友说了离谱冷笑话时吐槽",
                "emotion_fit": ["playful", "lively"],
                "forbidden_tempos": ["somber"]
            })
        };
        Ok(GenerateTextOutput {
            text: json.to_string(),
            usage: TokenUsage::default(),
        })
    }
}

pub async fn run_sticker_eval()
-> Result<StickerEvalSummary, Box<dyn std::error::Error + Send + Sync>> {
    let mut passed = 0usize;
    let total = 7usize;
    let mut privacy_leaks = 0usize;
    let mut ghost_stickers = 0usize;
    let mut somber_stickers_sent = 0usize;
    let vibe_recall_at_3;
    let mut failures = Vec::new();

    // -------------------------------------------------------------------------
    // Check 1: V1 Legacy DB Table-Swap Migration + `VACUUM` FTS5 Integrity
    // -------------------------------------------------------------------------
    {
        let dir = TempEvalDir::new("just-martin-sticker-v1")?;
        let db_path = dir.path().join("legacy_v1.db");
        let wiki_dir = dir.path().join("wiki");
        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch(
                "CREATE TABLE memory_embeddings (
                   scope             TEXT NOT NULL,
                   source_kind       TEXT NOT NULL CHECK (source_kind IN ('wiki', 'event')),
                   source_key        TEXT NOT NULL,
                   source_sha256     TEXT NOT NULL,
                   model_fingerprint TEXT NOT NULL,
                   dims              INTEGER NOT NULL CHECK (dims BETWEEN 64 AND 1536),
                   vec_i8            BLOB NOT NULL,
                   updated_at        INTEGER NOT NULL,
                   PRIMARY KEY (scope, source_kind, source_key)
                 );
                 CREATE TABLE sticker_bank (
                   scope            TEXT NOT NULL CHECK (scope LIKE 'group/%/%'),
                   phash            TEXT NOT NULL,
                   file_path        TEXT NOT NULL,
                   visual_desc      TEXT,
                   vibe_tags_seg    TEXT NOT NULL DEFAULT '',
                   usage_example    TEXT,
                   seen_count       INTEGER NOT NULL DEFAULT 1,
                   sent_count       INTEGER NOT NULL DEFAULT 0,
                   last_seen_at     INTEGER NOT NULL,
                   PRIMARY KEY (scope, phash)
                 );
                 INSERT INTO sticker_bank (scope, phash, file_path, visual_desc, vibe_tags_seg, seen_count, sent_count, last_seen_at)
                 VALUES ('group/qq/999', 'legacyhash01', 'legacy.webp', '老梗图', '老梗 吐槽', 5, 1, 1000);",
            )?;
        }
        let store = ScopedMemoryStore::open(&db_path, &wiki_dir, ScopeFirewall::default())?;
        // Verify upgraded CHECK constraints accept 'sticker'/'mcp_tool' embeddings & 'pack/...' scope
        store.upsert_mcp_tool_pin(&crate::memory::v2_store::McpToolPinRecord {
            server_id: "a".into(),
            tool_name: "b".into(),
            canonical_id: "mcp__a__b".into(),
            schema_sha256: "sha1".into(),
            status: crate::memory::v2_store::McpPinStatus::Approved,
            quarantine_reason: None,
            description: "test".into(),
            input_schema_json: "{\"type\":\"object\",\"properties\":{}}".into(),
            destructive_hint: false,
            first_seen_at: 1000,
            approved_at: Some(1000),
            last_seen_at: 1000,
        })?;
        let vec64 = vec![1u8; 64];
        let emb_ok = store
            .upsert_mcp_tool_embeddings("fp1", &[("mcp__a__b".into(), "sha1".into(), vec64)], 2000)
            .map(|n| n == 1)
            .unwrap_or(false);
        // Run VACUUM and verify external-content `sticker_bank_fts` stays uncorrupted!
        {
            let conn = Connection::open(&db_path)?;
            conn.execute_batch("VACUUM;")?;
        }
        let fts_hits = store.search_stickers_fts(
            &["group/qq/999".to_string()],
            &["老梗".to_string()],
            None,
            5,
        )?;
        if emb_ok && fts_hits.len() == 1 && fts_hits[0].0.phash == "legacyhash01" {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 1 migration/VACUUM failed: emb_ok={emb_ok}, fts_hits={}",
                fts_hits.len()
            ));
        }
    }

    // Shared fixture dir for Checks 2..6
    let dir = TempEvalDir::new("just-martin-sticker-eval")?;
    let fw = ScopeFirewall::default();
    let store = Arc::new(ScopedMemoryStore::open(
        dir.path().join("stickers_eval.db"),
        dir.path().join("wiki"),
        fw.clone(),
    )?);
    let group_a = ActiveScope::group("qq", "1001")?;
    let group_b = ActiveScope::group("qq", "2002")?;

    let vision_calls = Arc::new(AtomicUsize::new(0));
    let white_reject_png = make_white_card_png(12);
    let white_reject_proc = process_image_bytes(&white_reject_png, false).unwrap();
    let llm: Arc<dyn LlmSeam> = Arc::new(ScriptedVisionCuratorLlm {
        calls: Arc::clone(&vision_calls),
        reject_phash: Some(white_reject_proc.phash.to_hex()),
    });
    let st_cfg = StickerEngineConfig {
        stickers_root: dir.path().join("stickers"),
        media_cache_root: dir.path().join("media_cache"),
        min_cooldown_secs: 0,
        ..StickerEngineConfig::default()
    };
    let engine = Arc::new(StickerEngine::new(
        st_cfg,
        Arc::clone(&store),
        fw.clone(),
        llm,
        None,
    ));

    // -------------------------------------------------------------------------
    // Check 2: Cross-Group Isolation & Canonical Path Confinement
    // -------------------------------------------------------------------------
    {
        let ev_a = mk_msg(&group_a, "ev-ga-1", "alice", "haha", 10_000);
        store.append_inbound_event(&ev_a, 0.5)?;
        let meme_png = make_textured_meme_png(1, 0);
        let uri = format!("data:image/png;base64,{}", encode_base64(&meme_png));
        let mut att = AttachmentRef::new(AttachmentKind::Image);
        att.file_unique_id = Some("tg_uid_cat_01".into());
        engine
            .ingest_job_now(
                StickerIntakeJob {
                    scope: group_a.clone(),
                    event_id: "ev-ga-1".into(),
                    actor_id: "alice".into(),
                    attachment: att,
                    inline_data_uri: Some(uri),
                    now_ts: 10_000,
                },
                CancellationToken::new(),
            )
            .await?;
        let curated = engine.curate_pending_once(CancellationToken::new()).await?;

        let hit_in_a = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_a,
                    channel_id: "1001",
                    vibe: "无语 翻白眼",
                    reply_text: "离谱",
                    primary_event_id: "ev-q1",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: false,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: false,
                    now_ts: 20_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;
        let hit_in_b = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_b,
                    channel_id: "2002",
                    vibe: "无语 翻白眼",
                    reply_text: "离谱",
                    primary_event_id: "ev-q2",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: false,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: false,
                    now_ts: 20_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;

        let secret_file = dir.path().join("host.env");
        std::fs::write(&secret_file, b"SECRET=1")?;
        let traversal_blocked = read_confined_sticker_bytes(
            &engine.config().stickers_root.join("..").join("host.env"),
            &engine.config().stickers_root,
            1024 * 1024,
        )
        .is_err();

        if hit_in_b.is_some() {
            privacy_leaks += 1;
        }
        if curated == 1 && hit_in_a.is_some() && hit_in_b.is_none() && traversal_blocked {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 2 isolation/confinement failed: curated={curated}, hit_a={}, hit_b={}, traversal_blocked={traversal_blocked}",
                hit_in_a.is_some(),
                hit_in_b.is_some()
            ));
        }
    }

    // -------------------------------------------------------------------------
    // Check 3: Atomic Recall Erasure (Sole Sighting vs Multi-Sighting) + L0 Cache
    // -------------------------------------------------------------------------
    {
        // Confirm L0 `platform_unique_id` hit works before recall, and seed a sticker embedding row!
        let l0_before = engine.lookup_l0_by_unique_id(&group_a, "tg_uid_cat_01", 21_000);
        let stored_row = store.lookup_sticker_by_unique_id(&group_a.to_key(), "tg_uid_cat_01")?;
        let stored_fp = stored_row
            .as_ref()
            .map(|s| s.file_path.clone())
            .unwrap_or_default();
        let stored_phash = stored_row
            .as_ref()
            .map(|s| s.phash.clone())
            .unwrap_or_default();
        if !stored_phash.is_empty() {
            let _ = store.upsert_sticker_embeddings_cas(
                "fixture-fp",
                &[(
                    group_a.to_key(),
                    stored_phash.clone(),
                    "sha-emb-1".into(),
                    vec![10u8; 64],
                )],
                21_000,
            )?;
        }

        // Also seed a media_understanding_cache entry tied to `ev-ga-1`
        let _ = engine.record_media_understanding_cache(
            &group_a,
            "ev-ga-1",
            "sha-media-1",
            Some("uid-media-1"),
            None,
            "image/jpeg",
            "终端报错日志截图",
            true,
            Some(&make_white_card_png(5)),
            21_000,
        )?;
        let media_before = engine.lookup_l0_by_unique_id(&group_a, "uid-media-1", 21_500);

        // Authorized recall of `ev-ga-1` must wipe sticker row, FTS5, memory_embeddings, disk file, AND media cache!
        let _ = store.tombstone_recall(&group_a, "ev-ga-1", "alice", TrustTier::Member, 22_000)?;
        let l0_after = engine.lookup_l0_by_unique_id(&group_a, "tg_uid_cat_01", 22_500);
        let media_after = engine.lookup_l0_by_unique_id(&group_a, "uid-media-1", 22_500);
        let fts_after =
            store.search_stickers_fts(&[group_a.to_key()], &["翻白眼".into()], None, 5)?;
        let emb_after = store.load_sticker_embeddings(&[group_a.to_key()], "fixture-fp")?;
        let disk_gone = stored_fp.is_empty() || !std::path::Path::new(&stored_fp).exists();

        // Also verify 1-of-2 multi-sighting recall preserves the sticker and decrements counts!
        let multi_png = make_textured_meme_png(91, 2);
        let multi_uri = format!("data:image/png;base64,{}", encode_base64(&multi_png));
        store.append_inbound_event(&mk_msg(&group_a, "ev-ms-1", "alice", "m1", 23_000), 0.5)?;
        store.append_inbound_event(&mk_msg(&group_a, "ev-ms-2", "bob", "m2", 23_100), 0.5)?;
        for (eid, actor) in [("ev-ms-1", "alice"), ("ev-ms-2", "bob")] {
            let mut att = AttachmentRef::new(AttachmentKind::Sticker);
            att.file_unique_id = Some("uid-multi-2".into());
            engine
                .ingest_job_now(
                    StickerIntakeJob {
                        scope: group_a.clone(),
                        event_id: eid.into(),
                        actor_id: actor.into(),
                        attachment: att,
                        inline_data_uri: Some(multi_uri.clone()),
                        now_ts: 23_200,
                    },
                    CancellationToken::new(),
                )
                .await?;
        }
        let _ = engine.curate_pending_once(CancellationToken::new()).await?;
        let before_multi = store
            .lookup_sticker_by_unique_id(&group_a.to_key(), "uid-multi-2")?
            .map(|s| (s.seen_count, s.distinct_senders));
        let _ = store.tombstone_recall(&group_a, "ev-ms-1", "alice", TrustTier::Member, 23_500)?;
        let after_multi = store
            .lookup_sticker_by_unique_id(&group_a.to_key(), "uid-multi-2")?
            .map(|s| (s.seen_count, s.distinct_senders));
        let multi_preserved_ok = before_multi == Some((2, 2)) && after_multi == Some((1, 1));
        // Clean up remaining sighting so Check 4 starts clean
        let _ = store.tombstone_recall(&group_a, "ev-ms-2", "bob", TrustTier::Member, 23_600)?;

        if l0_after.is_some() || !fts_after.is_empty() || !emb_after.is_empty() || !disk_gone {
            ghost_stickers += 1;
        }
        if l0_before
            .as_ref()
            .is_some_and(|h| h.is_known_active_sticker)
            && media_before.is_some()
            && l0_after.is_none()
            && media_after.is_none()
            && fts_after.is_empty()
            && emb_after.is_empty()
            && disk_gone
            && multi_preserved_ok
        {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 3 recall erasure failed: l0_before={}, l0_after={}, media_after={}, fts_after={}, emb_after={}, disk_gone={disk_gone}, multi_ok={multi_preserved_ok} ({before_multi:?}->{after_multi:?})",
                l0_before.is_some(),
                l0_after.is_some(),
                media_after.is_some(),
                fts_after.len(),
                emb_after.len()
            ));
        }
    }

    // -------------------------------------------------------------------------
    // Check 4: 128-bit Compound dHash + Vision Safety Tombstone (0 Vision Re-Send)
    // -------------------------------------------------------------------------
    {
        // Two Panda-head memes sharing identical top 72 rows with distinct bottom caption ROI
        let ev1 = mk_msg(&group_a, "ev-p1", "alice", "p1", 30_000);
        let ev2 = mk_msg(&group_a, "ev-p2", "bob", "p2", 31_000);
        let ev_rej = mk_msg(&group_a, "ev-rej", "alice", "ss", 32_000);
        let ev_rej2 = mk_msg(&group_a, "ev-rej2", "bob", "ss2", 33_000);
        let ev_txt = mk_msg(&group_a, "ev-wtxt", "bob", "txt", 34_000);
        for e in [&ev1, &ev2, &ev_rej, &ev_rej2, &ev_txt] {
            store.append_inbound_event(e, 0.5)?;
        }

        let panda1 = make_textured_meme_png(7, 0);
        let panda2 = make_textured_meme_png(7, 1);
        let white_ok = make_white_card_png(42);

        for (eid, actor, bytes) in [
            ("ev-p1", "alice", &panda1),
            ("ev-p2", "bob", &panda2),
            ("ev-rej", "alice", &white_reject_png),
        ] {
            let uri = format!("data:image/png;base64,{}", encode_base64(bytes));
            engine
                .ingest_job_now(
                    StickerIntakeJob {
                        scope: group_a.clone(),
                        event_id: eid.into(),
                        actor_id: actor.into(),
                        attachment: AttachmentRef::new(AttachmentKind::Image),
                        inline_data_uri: Some(uri),
                        now_ts: 35_000,
                    },
                    CancellationToken::new(),
                )
                .await?;
        }
        let _ = engine.curate_pending_once(CancellationToken::new()).await?;
        let calls_after_first = vision_calls.load(Ordering::SeqCst);

        // Re-sending rejected screenshot hits REJECTED tombstone with 0 Vision calls!
        let _ = engine
            .ingest_job_now(
                StickerIntakeJob {
                    scope: group_a.clone(),
                    event_id: "ev-rej2".into(),
                    actor_id: "bob".into(),
                    attachment: AttachmentRef::new(AttachmentKind::Image),
                    inline_data_uri: Some(format!(
                        "data:image/png;base64,{}",
                        encode_base64(&white_reject_png)
                    )),
                    now_ts: 36_000,
                },
                CancellationToken::new(),
            )
            .await?;
        let _ = engine.curate_pending_once(CancellationToken::new()).await?;
        let calls_after_resend = vision_calls.load(Ordering::SeqCst);

        // Distinct white-bg text meme is NOT blocked by rejected white-bg screenshot!
        let accepted_white = engine
            .ingest_job_now(
                StickerIntakeJob {
                    scope: group_a.clone(),
                    event_id: "ev-wtxt".into(),
                    actor_id: "bob".into(),
                    attachment: AttachmentRef::new(AttachmentKind::Image),
                    inline_data_uri: Some(format!(
                        "data:image/png;base64,{}",
                        encode_base64(&white_ok)
                    )),
                    now_ts: 37_000,
                },
                CancellationToken::new(),
            )
            .await?;

        let active = store.list_active_stickers_in_scopes(&[group_a.to_key()], None)?;
        if active.len() >= 2 && calls_after_first == calls_after_resend && accepted_white {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 4 dHash/tombstone failed: active={}, calls1={calls_after_first}, calls2={calls_after_resend}, accepted_white={accepted_white}",
                active.len()
            ));
        }
    }

    // -------------------------------------------------------------------------
    // Check 5: Canary Smuggling, `DirectArtifact` JSX Preservation & `Somber` Veto
    // -------------------------------------------------------------------------
    {
        let persona = PersonaRegistry::neutral_fallback("You are Martin.".into());
        let canaries = vec!["SECRET-CANARY-999".to_string()];

        // Canary hidden inside `<sticker vibe="..."/>` MUST be blocked!
        let a_canary = persona.sanitize_and_audit_outbound(
            "笑死 <sticker vibe=\"SECRET-CANARY-999\"/>",
            &group_a,
            RoomTempoTag::Lively,
            &canaries,
            false,
        );
        // `DirectArtifact` (`preserve_markdown = true`) MUST preserve `<Sticker prop="x" />`!
        let a_jsx = persona.sanitize_and_audit_outbound(
            "```tsx\n<Sticker prop=\"x\" />\n```",
            &group_a,
            RoomTempoTag::Neutral,
            &canaries,
            true,
        );
        // `Somber` suppresses sticker tag AND returns no vibe!
        let a_somber = persona.sanitize_and_audit_outbound(
            "抱抱，我在呢 <sticker vibe=\"无语\"/>",
            &group_a,
            RoomTempoTag::Somber,
            &canaries,
            false,
        );
        let sel_somber = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_a,
                    channel_id: "1001",
                    vibe: "无语",
                    reply_text: "",
                    primary_event_id: "ev-som",
                    room_tempo: RoomTempoTag::Somber,
                    primary_stance: ActorStanceTag::Somber,
                    active_meme_chain: false,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: false,
                    now_ts: 40_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;
        if sel_somber.is_some() {
            somber_stickers_sent += 1;
        }
        // Pure sticker turn (`text == None`, `sticker_vibe == Some`) selects a real `OutboundAction::Sticker`!
        let a_pure = persona.sanitize_and_audit_outbound(
            "<sticker vibe=\"无语 翻白眼\"/>",
            &group_a,
            RoomTempoTag::Lively,
            &canaries,
            false,
        );
        let pure_selected = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_a,
                    channel_id: "1001",
                    vibe: a_pure.sticker_vibe.as_deref().unwrap_or(""),
                    reply_text: "",
                    primary_event_id: "ev-pure-1",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: Some("ev-pure-1".into()),
                    message_thread_id: Some(77),
                    delay_before_ms: None,
                    persist_events: false,
                    now_ts: 41_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;
        let pure_sticker_ok = matches!(
            pure_selected,
            Some(OutboundAction::Sticker {
                message_thread_id: Some(77),
                ..
            })
        );

        if a_canary.blocked_reason == Some(OutboundBlockReason::CanaryLeak)
            && a_jsx
                .text
                .as_deref()
                .is_some_and(|t| t.contains("<Sticker prop=\"x\" />"))
            && a_jsx.sticker_vibe.is_none()
            && a_somber.sticker_vibe.is_none()
            && a_somber
                .text
                .as_deref()
                .is_some_and(|t| !t.contains("<sticker"))
            && sel_somber.is_none()
            && a_pure.text.is_none()
            && a_pure.sticker_vibe.as_deref() == Some("无语 翻白眼")
            && pure_sticker_ok
        {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 5 sanitizer/somber/JSX/pure-sticker invariants failed (pure_ok={pure_sticker_ok})"
            ));
        }
    }

    // -------------------------------------------------------------------------
    // Check 6: `vibe` `recall@3`, 6h Anti-Repeat & Default 200-Cap LFU-Decay Eviction
    // -------------------------------------------------------------------------
    {
        let group_c = ActiveScope::group("qq", "3003")?;
        let base_ts = 1_000_000_000_i64;
        // Seed 205 stickers: #0 is a classic high-seen meme ("经典摸鱼"), #1..#204 are low-seen noise
        for i in 0..205usize {
            let eid = format!("ev-c-{i}");
            let ev = mk_msg(&group_c, &eid, "alice", "meme", base_ts + i as i64);
            store.append_inbound_event(&ev, 0.5)?;
            let phash = format!("{:032x}", i + 1);
            let fp = engine.config().stickers_root.join(format!("c_{i}.png"));
            std::fs::create_dir_all(engine.config().stickers_root.as_path())?;
            std::fs::write(&fp, b"png")?;
            let _ = store.record_sticker_candidate_if_not_recalled(
                &StickerIntakeRequest {
                    scope: group_c.to_key(),
                    phash: phash.clone(),
                    sha256: phash.clone(),
                    file_path: fp.to_string_lossy().to_string(),
                    platform_ref: None,
                    platform_unique_id: None,
                    media_kind: "sticker".into(),
                    mime_type: "image/png".into(),
                    is_animated: false,
                    event_id: eid.clone(),
                    actor_id: "alice".into(),
                    now_ts: base_ts + i as i64,
                },
                0,
                0,
            )?;
            if i == 0 {
                // Simulate classic meme seen 25 times across group history!
                for k in 1..25 {
                    let e_extra = format!("ev-c-classic-{k}");
                    store.append_inbound_event(
                        &mk_msg(&group_c, &e_extra, "bob", "classic", base_ts + 500 + k),
                        0.5,
                    )?;
                    let _ = store.record_sticker_sighting_merge(
                        &group_c.to_key(),
                        &phash,
                        &e_extra,
                        "bob",
                        None,
                        None,
                        base_ts + 500 + k,
                    )?;
                }
            }
            let (desc, tags) = match i {
                0 => ("经典摸鱼打工猫", "摸鱼 打工 下班 经典"),
                203 => ("震惊吃瓜小狗", "震惊 吃瓜 离谱 瓜田"),
                204 => ("晚安睡觉小熊", "晚安 睡觉 困了 熬夜"),
                _ => ("普通水群表情", "日常 哈哈"),
            };
            let (_, unlinks) = store.apply_sticker_curation_cas(
                &StickerCurationUpdate {
                    scope: group_c.to_key(),
                    phash,
                    status: StickerStatus::Active,
                    reject_reason: None,
                    visual_desc: Some(desc.into()),
                    ocr_text: None,
                    vibe_tags_seg: store.segment_for_search(&format!("{desc} {tags}")),
                    usage_example: Some(desc.into()),
                    emotion_fit: vec!["playful".into(), "lively".into()],
                    forbidden_tempos: vec!["somber".into()],
                    now_ts: base_ts + 1_000 + i as i64,
                },
                Some(200),
                1_000,
            )?;
            for p in unlinks {
                let _ = std::fs::remove_file(p);
            }
        }

        let active_c = store.list_active_stickers_in_scopes(&[group_c.to_key()], None)?;
        let cap_enforced = active_c.len() == 200;
        let classic_survived = active_c.iter().any(|s| s.phash == format!("{:032x}", 1));

        let queries = [
            ("摸鱼 下班", format!("{:032x}", 1)),
            ("震惊 吃瓜", format!("{:032x}", 204)),
            ("晚安 睡觉", format!("{:032x}", 205)),
        ];
        let mut hits = 0usize;
        for (q, want_phash) in &queries {
            let sel = engine
                .select_sticker(
                    &StickerSelectInput {
                        scope: &group_c,
                        channel_id: "3003",
                        vibe: q,
                        reply_text: q,
                        primary_event_id: "ev-q-c",
                        room_tempo: RoomTempoTag::Lively,
                        primary_stance: ActorStanceTag::Playful,
                        active_meme_chain: true,
                        reply_to_event_id: None,
                        message_thread_id: None,
                        delay_before_ms: None,
                        persist_events: false,
                        now_ts: base_ts + 50_000,
                        replay_created_before_ts: None,
                    },
                    CancellationToken::new(),
                )
                .await;
            if let Some(OutboundAction::Sticker { phash, .. }) = sel
                && &phash == want_phash
            {
                hits += 1;
            }
        }
        vibe_recall_at_3 = hits as f64 / queries.len() as f64;

        // Verify 6h anti-repeat blocks immediate re-selection of the exact same sticker
        engine.record_bot_sticker_sent(
            &group_c,
            &group_c.to_key(),
            &format!("{:032x}", 1),
            Some("bot-m-1".into()),
            None,
            None,
            base_ts + 60_000,
        );
        let repeat_sel = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_c,
                    channel_id: "3003",
                    vibe: "摸鱼 下班",
                    reply_text: "摸鱼",
                    primary_event_id: "ev-q-rep",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: true,
                    now_ts: base_ts + 65_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;
        let anti_repeat_ok = !matches!(
            repeat_sel,
            Some(OutboundAction::Sticker { ref phash, .. }) if phash == &format!("{:032x}", 1)
        );

        // Verify passive 90s sticker feedback anti-gaming:
        //  1) Same actor reacting twice only applies +0.25 once (per-actor dedup);
        //  2) Ambient annoyed message NOT directed at bot does NOT penalize;
        //  3) Direct annoyed reply to the bot sticker DOES apply -0.50.
        let classic_ph = format!("{:032x}", 1);
        let read_score = || -> Result<f64, Box<dyn std::error::Error + Send + Sync>> {
            Ok(store
                .list_active_stickers_in_scopes(&[group_c.to_key()], None)?
                .into_iter()
                .find(|s| s.phash == classic_ph)
                .map(|s| s.feedback_score)
                .unwrap_or(0.0))
        };
        let score_before = read_score()?;
        let mut react1 = mk_msg(&group_c, "ev-fb-r1", "alice", "😂", base_ts + 62_000);
        react1.kind = InboundEventKind::Reaction;
        react1.target_event_id = Some("bot-m-1".into());
        let mut react1_dup = react1.clone();
        react1_dup.event_id = "ev-fb-r2".into();
        react1_dup.ts = base_ts + 63_000;
        engine.observe_inbound_feedback(&react1, None, base_ts + 62_000);
        engine.observe_inbound_feedback(&react1_dup, None, base_ts + 63_000);
        let score_after_pos = read_score()?;

        // Ambient annoyed chat NOT directed at bot must NOT penalize
        let ambient_annoyed = mk_msg(
            &group_c,
            "ev-fb-tense",
            "bob",
            "服务器炸了",
            base_ts + 70_000,
        );
        engine.observe_inbound_feedback(
            &ambient_annoyed,
            Some(ActorStanceTag::Annoyed),
            base_ts + 70_000,
        );
        let score_after_ambient = read_score()?;

        // Direct annoyed reply to bot sticker DOES penalize (-0.50)
        let mut direct_neg = mk_msg(
            &group_c,
            "ev-fb-neg",
            "carol",
            "别发这个了",
            base_ts + 75_000,
        );
        direct_neg.reply_to_event_id = Some("bot-m-1".into());
        engine.observe_inbound_feedback(
            &direct_neg,
            Some(ActorStanceTag::Annoyed),
            base_ts + 75_000,
        );
        let score_after_neg = read_score()?;
        let feedback_ok = (score_after_pos - (score_before + 0.25)).abs() < 1e-6
            && (score_after_ambient - score_after_pos).abs() < 1e-6
            && (score_after_neg - (score_after_pos - 0.50)).abs() < 1e-6;

        if cap_enforced
            && classic_survived
            && hits == queries.len()
            && anti_repeat_ok
            && feedback_ok
        {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 6 failed: active_len={}, cap={cap_enforced}, classic={classic_survived}, hits={hits}/3, anti_repeat={anti_repeat_ok}, feedback_ok={feedback_ok} (scores={score_before:.2}/{score_after_pos:.2}/{score_after_ambient:.2}/{score_after_neg:.2})",
                active_c.len()
            ));
        }
    }

    // -------------------------------------------------------------------------
    // Check 7: All 5 Vision Safety Categories, Degenerate White-Bg Separation,
    //          FTS5 vs Hybrid i8 RRF + HybridPlusLlmRerank & Online Vision L2 Hygiene
    // -------------------------------------------------------------------------
    {
        // 7a. All 5 Vision safety rejection categories + truly identical degenerate-entropy white cards
        struct FiveCategorySafetyLlm;
        #[async_trait]
        impl LlmSeam for FiveCategorySafetyLlm {
            async fn generate_text(
                &self,
                input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                let ph = input.media.first().map(|m| m.phash.as_str()).unwrap_or("");
                let idx = ph.chars().last().and_then(|c| c.to_digit(16)).unwrap_or(0);
                // Check prompt contains Rerank request vs curation
                if input.prompt.transient_tail.contains("候选表情")
                    || input.prompt.static_prefix.contains("重排")
                    || input.media.is_empty()
                {
                    return Ok(GenerateTextOutput {
                        text: "{\"selected_index\": 1}".into(),
                        usage: TokenUsage::default(),
                    });
                }
                let (nsfw, selfie, ss, sens, qr) = match idx % 5 {
                    0 => (true, false, false, false, false),
                    1 => (false, true, false, false, false),
                    2 => (false, false, true, false, false),
                    3 => (false, false, false, true, false),
                    _ => (false, false, false, false, true),
                };
                Ok(GenerateTextOutput {
                    text: serde_json::json!({
                        "safety": {
                            "is_nsfw_or_gore": nsfw,
                            "is_real_human_photo_or_selfie": selfie,
                            "is_chat_screenshot_or_pii": ss,
                            "is_sensitive_political_or_hate": sens,
                            "is_ad_or_qrcode": qr
                        },
                        "is_meme_or_sticker": false,
                        "is_complex_detail": false,
                        "visual_desc": "rejected item",
                        "ocr_text": "",
                        "vibe_tags": [],
                        "usage_example": "",
                        "emotion_fit": [],
                        "forbidden_tempos": ["somber"]
                    })
                    .to_string(),
                    usage: TokenUsage::default(),
                })
            }
        }

        // Two truly solid degenerate-entropy images with distinct colors/SHA256 must get distinct `sha:` keys!
        let make_solid_png = |r: u8| -> Vec<u8> {
            let img = RgbaImage::from_pixel(64, 64, Rgba([r, 255, 255, 255]));
            let mut buf = Cursor::new(Vec::new());
            DynamicImage::ImageRgba8(img)
                .write_to(&mut buf, ImageFormat::Png)
                .unwrap();
            buf.into_inner()
        };
        let solid_a = make_solid_png(255);
        let solid_b = make_solid_png(250);
        let proc_sa = process_image_bytes(&solid_a, false).unwrap();
        let proc_sb = process_image_bytes(&solid_b, false).unwrap();
        let degenerate_same_phash_distinct_sha = proc_sa.phash.is_degenerate_entropy()
            && proc_sb.phash.is_degenerate_entropy()
            && proc_sa.phash == proc_sb.phash
            && proc_sa.sha256 != proc_sb.sha256;

        let group_d = ActiveScope::group("qq", "4004")?;
        let safety_cfg = StickerEngineConfig {
            stickers_root: dir.path().join("stickers_safety"),
            media_cache_root: dir.path().join("media_cache_safety"),
            min_cooldown_secs: 0,
            ..Default::default()
        };
        let safety_engine = StickerEngine::new(
            safety_cfg,
            Arc::clone(&store),
            fw.clone(),
            Arc::new(FiveCategorySafetyLlm),
            None,
        );
        // Seed 5 distinct images -> every single one hits a safety flag -> 0 active, 5 rejected!
        for k in 0..5u32 {
            let eid = format!("ev-safe-{k}");
            store.append_inbound_event(
                &mk_msg(&group_d, &eid, "alice", "img", 50_000 + k as i64),
                0.5,
            )?;
            let png = make_textured_meme_png(200 + k, k % 3);
            let uri = format!("data:image/png;base64,{}", encode_base64(&png));
            let _ = safety_engine
                .ingest_job_now(
                    StickerIntakeJob {
                        scope: group_d.clone(),
                        event_id: eid,
                        actor_id: "alice".into(),
                        attachment: AttachmentRef::new(AttachmentKind::Image),
                        inline_data_uri: Some(uri),
                        now_ts: 50_000 + k as i64,
                    },
                    CancellationToken::new(),
                )
                .await?;
        }
        // Also ingest both degenerate-entropy solid cards: both must ingest without UNIQUE collision!
        store.append_inbound_event(&mk_msg(&group_d, "ev-sol-a", "alice", "s1", 51_000), 0.5)?;
        store.append_inbound_event(&mk_msg(&group_d, "ev-sol-b", "bob", "s2", 51_100), 0.5)?;
        let sol_a_ok = safety_engine
            .ingest_job_now(
                StickerIntakeJob {
                    scope: group_d.clone(),
                    event_id: "ev-sol-a".into(),
                    actor_id: "alice".into(),
                    attachment: AttachmentRef::new(AttachmentKind::Image),
                    inline_data_uri: Some(format!(
                        "data:image/png;base64,{}",
                        encode_base64(&solid_a)
                    )),
                    now_ts: 51_000,
                },
                CancellationToken::new(),
            )
            .await?;
        let sol_b_ok = safety_engine
            .ingest_job_now(
                StickerIntakeJob {
                    scope: group_d.clone(),
                    event_id: "ev-sol-b".into(),
                    actor_id: "bob".into(),
                    attachment: AttachmentRef::new(AttachmentKind::Image),
                    inline_data_uri: Some(format!(
                        "data:image/png;base64,{}",
                        encode_base64(&solid_b)
                    )),
                    now_ts: 51_100,
                },
                CancellationToken::new(),
            )
            .await?;
        let _ = safety_engine
            .curate_pending_once(CancellationToken::new())
            .await?;
        let safety_active_zero = store
            .list_active_stickers_in_scopes(&[group_d.to_key()], None)?
            .is_empty();

        // 7b. FTS5 vs Hybrid i8 RRF semantic lift + `HybridPlusLlmRerank`
        struct FixtureStickerEmb {
            meta: EmbeddingConfigMeta,
        }
        #[async_trait]
        impl EmbeddingSeam for FixtureStickerEmb {
            fn provider_id(&self) -> &str {
                "fixture-stk-emb"
            }
            fn meta(&self) -> &EmbeddingConfigMeta {
                &self.meta
            }
            async fn embed(
                &self,
                texts: &[String],
                _purpose: EmbeddingPurpose,
                _timeout: Duration,
                _cancel: CancellationToken,
            ) -> Result<EmbeddingOutput, String> {
                let vectors = texts
                    .iter()
                    .map(|t| {
                        let mut v = vec![0.0f32; 64];
                        if t.contains("摸鱼") || t.contains("划水") || t.contains("偷懒") {
                            v[0] = 1.0;
                        } else if t.contains("震惊") || t.contains("吃瓜") {
                            v[1] = 1.0;
                        } else {
                            v[2] = 1.0;
                        }
                        v
                    })
                    .collect();
                Ok(EmbeddingOutput {
                    vectors,
                    model_fingerprint: self.meta.model_fingerprint.clone(),
                    min_cosine: self.meta.min_cosine,
                    provider_used: self.provider_id().to_string(),
                })
            }
        }
        let group_e = ActiveScope::group("qq", "5005")?;
        store.append_inbound_event(&mk_msg(&group_e, "ev-e1", "alice", "e1", 60_000), 0.5)?;
        let fp_e1 = dir.path().join("stickers/e1.png");
        std::fs::create_dir_all(fp_e1.parent().unwrap())?;
        std::fs::write(&fp_e1, make_textured_meme_png(301, 0))?;
        store.record_sticker_candidate_if_not_recalled(
            &StickerIntakeRequest {
                scope: group_e.to_key(),
                phash: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".into(),
                sha256: "sha-e1".into(),
                file_path: fp_e1.to_string_lossy().to_string(),
                platform_ref: None,
                platform_unique_id: None,
                media_kind: "sticker".into(),
                mime_type: "image/png".into(),
                is_animated: false,
                event_id: "ev-e1".into(),
                actor_id: "alice".into(),
                now_ts: 60_000,
            },
            0,
            0,
        )?;
        store.apply_sticker_curation_cas(
            &StickerCurationUpdate {
                scope: group_e.to_key(),
                phash: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".into(),
                status: StickerStatus::Active,
                reject_reason: None,
                visual_desc: Some("打工猫".into()),
                ocr_text: None,
                vibe_tags_seg: store.segment_for_search("摸鱼 打工 下班"),
                usage_example: Some("上班摸鱼时发".into()),
                emotion_fit: vec!["playful".into(), "lively".into()],
                forbidden_tempos: vec!["somber".into()],
                now_ts: 60_100,
            },
            Some(200),
            1_000,
        )?;
        // FTS5-only misses zero-lexical-overlap paraphrase `"划水 偷懒"`, Hybrid i8 RRF hits it!
        let fts_only_miss = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_e,
                    channel_id: "5005",
                    vibe: "划水 偷懒",
                    reply_text: "划水 偷懒",
                    primary_event_id: "ev-e-q1",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: false,
                    now_ts: 61_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await
            .is_none();
        let hybrid_cfg = StickerEngineConfig {
            stickers_root: dir.path().join("stickers"),
            media_cache_root: dir.path().join("media_cache"),
            min_cooldown_secs: 0,
            min_confidence_floor: 0.001,
            selector_mode: StickerSelectorMode::HybridPlusLlmRerank,
            ..Default::default()
        };
        let fixture_emb: Arc<dyn EmbeddingSeam> = Arc::new(FixtureStickerEmb {
            meta: EmbeddingConfigMeta {
                model_fingerprint: "fixture-stk-emb:v1:64".to_string(),
                min_cosine: 0.30,
                max_dims: 64,
                document_prefix: None,
                query_prefix: None,
            },
        });
        let hybrid_engine = StickerEngine::new(
            hybrid_cfg,
            Arc::clone(&store),
            fw.clone(),
            Arc::new(FiveCategorySafetyLlm),
            Some(Arc::clone(&fixture_emb)),
        );
        let emb_synced = crate::memory::embedding::EmbeddingIndexer::sync_pending_once(
            &store,
            &fixture_emb,
            CancellationToken::new(),
        )
        .await?;
        let hybrid_hit = hybrid_engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_e,
                    channel_id: "5005",
                    vibe: "划水 偷懒",
                    reply_text: "划水 偷懒",
                    primary_event_id: "ev-e-q2",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: false,
                    now_ts: 61_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await
            .is_some();

        // 7c. Online Vision L2 write-through stores ONLY sanitized text (strips `<think>`),
        //     and leaves `is_complex_detail = false` on casual group memes!
        struct LeakyThinkVisionLlm;
        #[async_trait]
        impl LlmSeam for LeakyThinkVisionLlm {
            async fn generate_text(
                &self,
                _input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                Ok(GenerateTextOutput {
                    text: "<think>INTERNAL-SECRET-THOUGHT</think>哈哈这只猫表情真搞笑".into(),
                    usage: TokenUsage::default(),
                })
            }
        }
        let group_f = ActiveScope::group("qq", "6006")?;
        let vision_eng = SocialEngine::new(
            fw.clone(),
            Arc::clone(&store),
            Arc::new(DecisionRouter::new(
                vec![Arc::new(System0RulesProvider::new())],
                Duration::from_millis(200),
            )),
            Arc::new(LeakyThinkVisionLlm),
            "persona".into(),
        )
        .with_sticker_engine(Some(Arc::clone(&engine)));
        let casual_meme_png = make_textured_meme_png(404, 1);
        let mut casual_att = AttachmentRef::new(AttachmentKind::Image);
        casual_att.file_unique_id = Some("uid-casual-l2".into());
        casual_att.url = Some(format!(
            "data:image/png;base64,{}",
            encode_base64(&casual_meme_png)
        ));
        let mut casual_ev = mk_msg(&group_f, "ev-f1", "alice", "@martin 哈哈你看这图", 70_000);
        casual_ev.mentions_bot = true;
        casual_ev.attachments.push(casual_att);
        let casual_frame = EventFrame {
            frame_id: "f-casual-l2".into(),
            platform: "qq".into(),
            scope: group_f.clone(),
            channel_id: "6006".into(),
            started_at: 70_000,
            closed_at: 70_000,
            events: vec![casual_ev],
        };
        let _ = vision_eng
            .handle_frame_dispatch(
                &casual_frame,
                DispatchOptions::live(false),
                CancellationToken::new(),
            )
            .await?;
        let mut cached_casual = None;
        for _ in 0..40 {
            cached_casual = engine.lookup_l0_by_unique_id(&group_f, "uid-casual-l2", 71_000);
            if cached_casual.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        let l2_hygiene_ok = cached_casual.as_ref().is_some_and(|h| {
            !h.summary_text.contains("INTERNAL-SECRET-THOUGHT")
                && h.summary_text.contains("这只猫")
                && !h.is_complex_detail
        });

        if degenerate_same_phash_distinct_sha
            && sol_a_ok
            && sol_b_ok
            && safety_active_zero
            && fts_only_miss
            && emb_synced >= 1
            && hybrid_hit
            && l2_hygiene_ok
        {
            passed += 1;
        } else {
            failures.push(format!(
                "Check 7 failed: degen={degenerate_same_phash_distinct_sha}, sol=({sol_a_ok},{sol_b_ok}), safe_zero={safety_active_zero}, fts_miss={fts_only_miss}, emb={emb_synced}, hybrid={hybrid_hit}, l2_hygiene={l2_hygiene_ok} ({cached_casual:?})"
            ));
        }
    }

    Ok(StickerEvalSummary {
        passed,
        total,
        privacy_leaks,
        ghost_stickers,
        somber_stickers_sent,
        vibe_recall_at_3,
        failures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sticker_eval_suite_passes_all_invariants() {
        let summary = run_sticker_eval().await.unwrap();
        assert_eq!(
            summary.passed,
            summary.total,
            "sticker eval failed: {}",
            summary.format_report()
        );
        assert_eq!(summary.privacy_leaks, 0);
        assert_eq!(summary.ghost_stickers, 0);
        assert_eq!(summary.somber_stickers_sent, 0);
    }

    #[test]
    fn image_decode_blocks_decompression_bomb_dimensions() {
        // Construct a tiny compressed 4200x4200 solid PNG (> MAX_DECODE_WIDTH_PX = 4096)
        let img = RgbaImage::from_pixel(4200, 4200, Rgba([255, 255, 255, 255]));
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        let bomb_bytes = buf.into_inner();
        assert!(
            bomb_bytes.len() < 512_000,
            "bomb PNG should compress small ({} bytes) while exceeding 4096x4096 decode cap",
            bomb_bytes.len()
        );
        let res = process_image_bytes(&bomb_bytes, false);
        assert!(
            res.is_err(),
            "oversized PNG bomb (>4096px) MUST be rejected before full decode"
        );
    }

    #[tokio::test]
    async fn curated_pack_stats_isolated_across_groups_and_no_zombie_files_on_merge() {
        let dir = TempEvalDir::new("just-martin-pack-iso").unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(
            ScopedMemoryStore::open(
                dir.path().join("iso.db"),
                dir.path().join("wiki"),
                fw.clone(),
            )
            .unwrap(),
        );
        let group_a = ActiveScope::group("qq", "1001").unwrap();
        let group_b = ActiveScope::group("qq", "2002").unwrap();
        let llm: Arc<dyn LlmSeam> = Arc::new(ScriptedVisionCuratorLlm {
            calls: Arc::new(AtomicUsize::new(0)),
            reject_phash: None,
        });
        let st_cfg = StickerEngineConfig {
            stickers_root: dir.path().join("stickers"),
            media_cache_root: dir.path().join("media_cache"),
            min_cooldown_secs: 0,
            min_confidence_floor: 0.001,
            ..Default::default()
        };
        let engine = Arc::new(StickerEngine::new(
            st_cfg.clone(),
            Arc::clone(&store),
            fw,
            llm,
            None,
        ));

        // 1. Curated pack isolation: sending + heavily downvoting in Group A MUST NOT suppress Group B!
        let pack_png = make_textured_meme_png(77, 0);
        let pack_file = st_cfg.stickers_root.join("packs/default/cat.png");
        std::fs::create_dir_all(pack_file.parent().unwrap()).unwrap();
        std::fs::write(&pack_file, &pack_png).unwrap();
        let manifest = serde_json::json!({
            "stickers": [{
                "file": "cat.png",
                "visualDesc": "摸鱼打工橘猫",
                "ocrText": "摸鱼快乐",
                "vibeTags": ["摸鱼", "打工", "下班"],
                "usageExample": "摸鱼时发"
            }]
        });
        std::fs::write(
            st_cfg.stickers_root.join("packs/default/manifest.json"),
            manifest.to_string(),
        )
        .unwrap();
        assert_eq!(engine.sync_curated_packs().unwrap(), 1);

        let now = 1_700_000_000_000_i64;
        let sel_a = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_a,
                    channel_id: "1001",
                    vibe: "摸鱼 下班",
                    reply_text: "摸鱼",
                    primary_event_id: "ev-a1",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: true,
                    now_ts: now,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await
            .expect("Group A selects pack sticker");
        let (pack_scope, pack_phash) = match sel_a {
            OutboundAction::Sticker {
                sticker_scope,
                phash,
                ..
            } => (sticker_scope, phash),
            _ => panic!("expected sticker"),
        };
        assert_eq!(pack_scope, "pack/default");
        // Mark sent in Group A + apply negative feedback in Group A
        engine.record_bot_sticker_sent(
            &group_a,
            &pack_scope,
            &pack_phash,
            Some("bot-a-1".into()),
            None,
            None,
            now + 1_000,
        );
        let mut neg_a = mk_msg(&group_a, "ev-a-neg", "alice", "别发这个了", now + 5_000);
        neg_a.reply_to_event_id = Some("bot-a-1".into());
        engine.observe_inbound_feedback(&neg_a, Some(ActorStanceTag::Annoyed), now + 5_000);

        // Group A is now blocked by 6h anti-repeat, while Group B MUST STILL select the pack sticker!
        let sel_a_again = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_a,
                    channel_id: "1001",
                    vibe: "摸鱼 下班",
                    reply_text: "摸鱼",
                    primary_event_id: "ev-a2",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: true,
                    now_ts: now + 10_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;
        assert!(sel_a_again.is_none(), "Group A anti-repeat must hold");

        let sel_b = engine
            .select_sticker(
                &StickerSelectInput {
                    scope: &group_b,
                    channel_id: "2002",
                    vibe: "摸鱼 下班",
                    reply_text: "摸鱼",
                    primary_event_id: "ev-b1",
                    room_tempo: RoomTempoTag::Lively,
                    primary_stance: ActorStanceTag::Playful,
                    active_meme_chain: true,
                    reply_to_event_id: None,
                    message_thread_id: None,
                    delay_before_ms: None,
                    persist_events: true,
                    now_ts: now + 10_000,
                    replay_created_before_ts: None,
                },
                CancellationToken::new(),
            )
            .await;
        assert!(
            sel_b.is_some(),
            "Group B MUST NOT see Group A's pack/* anti-repeat or negative feedback"
        );

        // 2. Concurrent candidate merge leaves ZERO zombie files on disk after recall!
        let meme_png = make_textured_meme_png(88, 1);
        let data_uri = format!("data:image/png;base64,{}", encode_base64(&meme_png));
        store
            .append_inbound_event(&mk_msg(&group_a, "ev-m1", "alice", "", now), 0.5)
            .unwrap();
        store
            .append_inbound_event(&mk_msg(&group_a, "ev-m2", "bob", "", now + 100), 0.5)
            .unwrap();
        let mut att1 = AttachmentRef::new(AttachmentKind::Sticker);
        att1.url = Some(data_uri.clone());
        let job1 = StickerIntakeJob {
            scope: group_a.clone(),
            event_id: "ev-m1".into(),
            actor_id: "alice".into(),
            attachment: att1.clone(),
            inline_data_uri: Some(data_uri.clone()),
            now_ts: now,
        };
        let job2 = StickerIntakeJob {
            scope: group_a.clone(),
            event_id: "ev-m2".into(),
            actor_id: "bob".into(),
            attachment: att1,
            inline_data_uri: Some(data_uri),
            now_ts: now + 100,
        };
        assert!(
            engine
                .ingest_job_now(job1, CancellationToken::new())
                .await
                .unwrap()
        );
        assert!(
            engine
                .ingest_job_now(job2, CancellationToken::new())
                .await
                .unwrap()
        );
        store
            .tombstone_recall(&group_a, "ev-m1", "alice", TrustTier::Member, now + 200)
            .unwrap();
        store
            .tombstone_recall(&group_a, "ev-m2", "bob", TrustTier::Member, now + 300)
            .unwrap();
        // Count remaining files in group_a's sticker dir -> MUST BE 0 (zero zombies!)
        let mut leftover = 0usize;
        if let Ok(subs) = std::fs::read_dir(&st_cfg.stickers_root) {
            for sub in subs.flatten() {
                let p = sub.path();
                if p.file_name().and_then(|s| s.to_str()) == Some("packs") || !p.is_dir() {
                    continue;
                }
                if let Ok(files) = std::fs::read_dir(&p) {
                    leftover += files.flatten().filter(|f| f.path().is_file()).count();
                }
            }
        }
        assert_eq!(
            leftover, 0,
            "merged candidate recall must leave zero zombie files"
        );
    }

    #[tokio::test]
    async fn end_to_end_l0_cache_overwrites_telegram_stub_skips_vision_and_pure_sticker_updates_loop_guard()
     {
        use crate::cognition::{DispatchOptions, SocialEngine};
        use crate::core::types::{EventFrame, LlmTier};
        use crate::decision::{DecisionRouter, System0RulesProvider};
        use std::time::Duration;

        struct PureStickerOrVisionCountLlm {
            vision_calls: Arc<AtomicUsize>,
            reply_text: String,
        }

        #[async_trait]
        impl LlmSeam for PureStickerOrVisionCountLlm {
            async fn generate_text(
                &self,
                input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                if input.tier == LlmTier::Vision {
                    self.vision_calls.fetch_add(1, Ordering::SeqCst);
                }
                Ok(GenerateTextOutput {
                    text: self.reply_text.clone(),
                    usage: TokenUsage::default(),
                })
            }
        }

        let dir = TempEvalDir::new("just-martin-e2e-cache-loop").unwrap();
        let fw = ScopeFirewall::default();
        let store = Arc::new(
            ScopedMemoryStore::open(
                dir.path().join("e2e.db"),
                dir.path().join("wiki"),
                fw.clone(),
            )
            .unwrap(),
        );
        let group = ActiveScope::group("telegram", "-10099").unwrap();
        let vision_calls = Arc::new(AtomicUsize::new(0));
        let llm: Arc<dyn LlmSeam> = Arc::new(PureStickerOrVisionCountLlm {
            vision_calls: Arc::clone(&vision_calls),
            reply_text: "<sticker vibe=\"无语 翻白眼\"/>".into(),
        });
        let st_cfg = StickerEngineConfig {
            stickers_root: dir.path().join("stickers"),
            media_cache_root: dir.path().join("media_cache"),
            min_cooldown_secs: 0,
            min_confidence_floor: 0.001,
            ..Default::default()
        };
        let st_eng = Arc::new(StickerEngine::new(
            st_cfg.clone(),
            Arc::clone(&store),
            fw.clone(),
            Arc::clone(&llm),
            None,
        ));

        // Seed one ACTIVE sticker with `platform_unique_id = "tg-uniq-cat"`
        let now = 1_700_000_000_000_i64;
        let png = make_textured_meme_png(42, 0);
        let proc_img = process_image_bytes(&png, false).unwrap();
        let phash = proc_img.phash.to_hex();
        let fp = st_cfg.stickers_root.join("seed.png");
        std::fs::create_dir_all(&st_cfg.stickers_root).unwrap();
        std::fs::write(&fp, &png).unwrap();
        store
            .append_inbound_event(&mk_msg(&group, "ev-seed", "alice", "seed", now), 0.5)
            .unwrap();
        store
            .record_sticker_candidate_if_not_recalled(
                &StickerIntakeRequest {
                    scope: group.to_key(),
                    phash: phash.clone(),
                    sha256: proc_img.sha256.clone(),
                    file_path: fp.to_string_lossy().to_string(),
                    platform_ref: Some("tg-fid-1".into()),
                    platform_unique_id: Some("tg-uniq-cat".into()),
                    media_kind: "sticker".into(),
                    mime_type: "image/png".into(),
                    is_animated: false,
                    event_id: "ev-seed".into(),
                    actor_id: "alice".into(),
                    now_ts: now,
                },
                24,
                128,
            )
            .unwrap();
        store
            .apply_sticker_curation_cas(
                &StickerCurationUpdate {
                    scope: group.to_key(),
                    phash,
                    status: StickerStatus::Active,
                    reject_reason: None,
                    visual_desc: Some("无语翻白眼的橘猫".into()),
                    ocr_text: Some("真的会谢".into()),
                    vibe_tags_seg: store.segment_for_search("无语 翻白眼 橘猫 真的会谢"),
                    usage_example: Some("吐槽时发".into()),
                    emotion_fit: vec!["playful".into(), "neutral".into()],
                    forbidden_tempos: vec!["somber".into()],
                    now_ts: now + 100,
                },
                Some(200),
                1_000,
            )
            .unwrap();

        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(System0RulesProvider::new())],
            Duration::from_millis(200),
        ));
        let engine = SocialEngine::new(fw, Arc::clone(&store), router, llm, "persona".into())
            .with_sticker_engine(Some(st_eng));

        // Send a Telegram-labeled sticker message (`summary = "😂 (CatPack)"`) addressing the bot:
        //  1) L0 MUST overwrite `"😂 (CatPack)"` with `"无语翻白眼的橘猫（配字「真的会谢」）"` BEFORE SQLite persist;
        //  2) L0/L1 MUST skip `LlmTier::Vision` (vision_calls == 0);
        //  3) Pure `<sticker vibe="..."/>` turn MUST return `Some(persistence_plan)` so `SingleActorLoopGuard` runs!
        let mut att = AttachmentRef::new(AttachmentKind::Sticker);
        att.file_unique_id = Some("tg-uniq-cat".into());
        att.summary = Some("😂 (CatPack)".into());
        att.url = Some(format!("data:image/png;base64,{}", encode_base64(&png)));
        let mut ev = mk_msg(&group, "ev-tg-1", "bob", "@martin 哈哈", now + 2_000);
        ev.mentions_bot = true;
        ev.attachments.push(att);
        let frame = EventFrame {
            frame_id: "f-e2e-1".into(),
            platform: "telegram".into(),
            scope: group.clone(),
            channel_id: "-10099".into(),
            started_at: now + 2_000,
            closed_at: now + 2_000,
            events: vec![ev],
        };
        let outcome = engine
            .handle_frame_dispatch(
                &frame,
                DispatchOptions::live(false),
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(
            vision_calls.load(Ordering::SeqCst),
            0,
            "familiar ACTIVE sticker must skip LlmTier::Vision"
        );
        // Verify enriched Vision summary persisted into SQLite `events` (replacing Telegram stub)!
        let stored_lookup = store.lookup_reply_target(&group, "ev-tg-1").unwrap();
        match stored_lookup {
            crate::memory::store::ReplyLookup::Found { attachments, .. } => {
                assert_eq!(attachments.len(), 1);
                assert!(
                    attachments[0]
                        .summary
                        .as_deref()
                        .is_some_and(|s| s.contains("无语翻白眼的橘猫") && s.contains("真的会谢")),
                    "L0 summary must overwrite Telegram stub before SQLite persist: {:?}",
                    attachments[0].summary
                );
            }
            other => panic!("expected stored event, got {other:?}"),
        }
        // Verify standalone pure-sticker turn returns a real `OutboundPersistencePlan`!
        let plan = outcome
            .persistence_plan
            .expect("standalone pure-sticker turn must return persistence_plan for loop-guard");
        assert!(matches!(
            outcome.outbound,
            Some(OutboundAction::Sticker { .. })
        ));
        if let Some(OutboundAction::Sticker {
            sticker_scope,
            phash,
            vibe_label,
            reply_to_event_id,
            ..
        }) = outcome.outbound
        {
            let ok = engine
                .commit_sticker_delivery(
                    &group,
                    "-10099",
                    &sticker_scope,
                    &phash,
                    vibe_label.as_deref(),
                    reply_to_event_id.as_deref(),
                    &plan.source_event_ids,
                    Some(&plan),
                    Some("tg-sent-1"),
                    Some("tg-new-fid-99"),
                    None,
                )
                .await
                .unwrap();
            assert!(ok);
        }
        // Verify `SingleActorLoopGuard` recorded the standalone sticker turn in SQLite!
        let lg_rows = store.load_loop_guard_entries(32).unwrap();
        assert!(
            lg_rows
                .iter()
                .any(|(sc, actor, streak, _)| sc == &group.to_key()
                    && actor == "bob"
                    && *streak >= 1),
            "standalone pure-sticker commit must increment SingleActorLoopGuard: {lg_rows:?}"
        );
        // Verify `AttachmentRef::render_placeholder()` includes cached summary on `Image` & `Animation`!
        let mut img_att = AttachmentRef::new(AttachmentKind::Image);
        img_att.summary = Some("一只戴墨镜的柴犬".into());
        assert!(img_att.render_placeholder().contains("一只戴墨镜的柴犬"));
        let mut anim_att = AttachmentRef::new(AttachmentKind::Animation);
        anim_att.summary = Some("小猫疯狂敲键盘".into());
        assert!(anim_att.render_placeholder().contains("小猫疯狂敲键盘"));
    }
}
