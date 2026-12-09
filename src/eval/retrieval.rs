//! Production-path `recall@3` retrieval benchmark exercising `ScopedMemoryStore::recall_with_options`,
//! file-aware chunking, stopword-filtered 24-term queries, `RecallFilter`, event recency, recall/edit
//! scrubbing, cross-scope IFC isolation, and Stage B hybrid `i8` cosine RRF (via deterministic fixture embeddings).

use crate::core::seams::{EmbeddingConfigMeta, EmbeddingOutput, EmbeddingPurpose, EmbeddingSeam};
use crate::core::types::{ActiveScope, InboundEvent, InboundEventKind, TrustTier, WikiFilename};
use crate::harness::firewall::ScopeFirewall;
use crate::memory::embedding::{EmbeddingIndexer, normalize_and_truncate_f32};
use crate::memory::store::{
    CasExpectation, DenseQueryVector, RecallFilter, RecallQuery, ScopedMemoryStore,
};
use async_trait::async_trait;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, Default)]
pub struct CategoryScore {
    pub total: usize,
    pub fts_passed: usize,
    pub hybrid_passed: usize,
}

#[derive(Debug, Clone)]
pub struct RetrievalEvalCaseResult {
    pub id: String,
    pub category: String,
    pub fts_pass: bool,
    pub hybrid_pass: bool,
    pub note: String,
}

#[derive(Debug, Clone)]
pub struct RetrievalEvalSummary {
    pub total: usize,
    pub fts_passed: usize,
    pub hybrid_passed: usize,
    pub by_category: BTreeMap<String, CategoryScore>,
    pub cases: Vec<RetrievalEvalCaseResult>,
}

impl RetrievalEvalSummary {
    pub fn fts_recall_at_3(&self) -> f64 {
        if self.total == 0 {
            1.0
        } else {
            self.fts_passed as f64 / self.total as f64
        }
    }

    pub fn hybrid_recall_at_3(&self) -> f64 {
        if self.total == 0 {
            1.0
        } else {
            self.hybrid_passed as f64 / self.total as f64
        }
    }

    pub fn format_report(&self) -> String {
        let mut lines = vec![format!(
            "Retrieval recall@3 eval: Stage A (FTS5) {}/{} ({:.1}%) -> Stage B (Hybrid RRF) {}/{} ({:.1}%)",
            self.fts_passed,
            self.total,
            self.fts_recall_at_3() * 100.0,
            self.hybrid_passed,
            self.total,
            self.hybrid_recall_at_3() * 100.0,
        )];
        for (cat, sc) in &self.by_category {
            lines.push(format!(
                "  - {:<26} FTS5 {}/{} | Hybrid {}/{}",
                cat, sc.fts_passed, sc.total, sc.hybrid_passed, sc.total
            ));
        }
        for c in &self.cases {
            if !c.hybrid_pass {
                lines.push(format!("  [FAIL] {} ({}): {}", c.id, c.category, c.note));
            }
        }
        lines.join("\n")
    }
}

/// Deterministic 128d semantic-subspace fixture embedding provider modeling Chinese/EN concept
/// clusters (paraphrases score ~0.92 cosine, unrelated queries score <0.15 cosine) so `recall@3`
/// tests run offline in CI with zero network calls.
pub struct FixtureSemanticEmbedding {
    meta: EmbeddingConfigMeta,
}

impl FixtureSemanticEmbedding {
    pub fn new() -> Self {
        Self {
            meta: EmbeddingConfigMeta {
                model_fingerprint: "fixture:semantic-128d:128:00000000".to_string(),
                min_cosine: 0.58,
                max_dims: 128,
                document_prefix: None,
                query_prefix: None,
            },
        }
    }

    fn encode_text(text: &str) -> Vec<f32> {
        let lower = text.to_ascii_lowercase();
        let mut v = vec![0.0f32; 128];

        // Concept clusters mapped onto orthogonal subspaces (dims 0..96)
        let concepts: &[(&[&str], usize)] = &[
            // 0: Peanut / nut allergy & dietary restrictions
            (
                &[
                    "花生",
                    "过敏",
                    "坚果",
                    "忌口",
                    "不能吃",
                    "allergy",
                    "peanut",
                    "nut",
                ],
                0,
            ),
            // 1: Job change / resignation / ByteDance
            (
                &[
                    "辞职",
                    "跳槽",
                    "换工作",
                    "字节",
                    "离职",
                    "resigned",
                    "new job",
                ],
                8,
            ),
            // 2: Weekly standup schedule (cross-lingual EN <-> ZH)
            (
                &[
                    "周会", "例会", "周三", "八点", "standup", "weekly", "meeting", "schedule",
                ],
                16,
            ),
            // 3: Quantum cafe / meetup hangout
            (&["量子咖啡馆", "咖啡馆", "聚会", "老地方", "cafe"], 24),
            // 4: Black Myth Wukong guide
            (&["黑神话", "悟空", "攻略", "boss", "大圣"], 32),
            // 5: Recalled secret concept (tests atomic vector scrubbing!)
            (&["recall-vector-secret-99", "撤回加密暗语", "神秘暗语"], 40),
            // 6: DM private secret concept (tests cross-scope IFC vector isolation!)
            (
                &["dm-vector-private-88", "私人银行保险箱密码", "保险箱"],
                48,
            ),
            // 7: Dinner venue update (Active vs Retired)
            (&["聚餐", "海底捞", "潮汕牛肉火锅", "晚餐"], 56),
            // 8: Unrelated noise topic (stocks / solar — intentionally orthogonal to all stored memories!)
            (&["股票", "涨停", "光伏", "a股", "大盘", "基金"], 96),
        ];

        let mut matched_any = false;
        for (keywords, base) in concepts {
            let hits = keywords.iter().filter(|kw| lower.contains(**kw)).count();
            if hits > 0 {
                matched_any = true;
                let w = 1.0 + 0.15 * (hits as f32);
                for offset in 0..8 {
                    v[base + offset] += w * (1.0 + 0.05 * (offset as f32));
                }
            }
        }
        if !matched_any {
            // Deterministic 48-dim Rademacher vector in dims 80..128 (orthogonal to all concept
            // clusters and mutually near-orthogonal across distinct unrelated texts).
            let mut state: u64 = 0xcbf29ce484222325;
            for b in lower.as_bytes() {
                state ^= *b as u64;
                state = state.wrapping_mul(0x100000001b3);
            }
            for slot in &mut v[80..128] {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^= z >> 31;
                *slot = if (z & 1) == 0 { 1.0 } else { -1.0 };
            }
        }
        normalize_and_truncate_f32(&v, 128).expect("fixture vector always non-zero and finite")
    }
}

impl Default for FixtureSemanticEmbedding {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl EmbeddingSeam for FixtureSemanticEmbedding {
    fn provider_id(&self) -> &str {
        "fixture-semantic"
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
        let vectors = texts.iter().map(|t| Self::encode_text(t)).collect();
        Ok(EmbeddingOutput {
            provider_used: self.provider_id().to_string(),
            model_fingerprint: self.meta.model_fingerprint.clone(),
            min_cosine: self.meta.min_cosine,
            vectors,
        })
    }
}

/// Runs the production-path `recall@3` retrieval benchmark comparing Stage A (FTS5 + per-entry chunking
/// + 24-term stopword-filtered query + `RecallFilter` + priors) vs Stage B (+ Hybrid `i8` Cosine RRF).
pub async fn run_retrieval_eval()
-> Result<RetrievalEvalSummary, Box<dyn std::error::Error + Send + Sync>> {
    let tmp_path =
        std::env::temp_dir().join(format!("just-martin-ret-eval-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_path)?;
    let _tmp_guard = TempDirGuard(tmp_path.clone());
    let mut owners = std::collections::HashMap::new();
    owners.insert("local-sim".to_string(), vec!["owner".to_string()]);
    let fw = ScopeFirewall::new(owners, Default::default());
    let store = Arc::new(ScopedMemoryStore::open_in_memory(&tmp_path, fw)?);
    let group = ActiveScope::group("local-sim", "ret-eval-group")?;
    let dm = ActiveScope::private("local-sim", "owner")?;

    let now_ts: i64 = 1_760_000_000_000;
    let day_ms: i64 = 86_400_000;

    let mk_msg = |id: &str,
                  scope: &ActiveScope,
                  actor_id: &str,
                  actor_name: &str,
                  tier: TrustTier,
                  ts: i64,
                  text: &str| InboundEvent {
        event_id: id.into(),
        seq: None,
        ts,
        platform: "local-sim".into(),
        scope: scope.clone(),
        channel_id: "ch".into(),
        actor_id: actor_id.into(),
        actor_name: actor_name.into(),
        trust_tier: tier,
        kind: InboundEventKind::Message,
        text: Some(text.into()),
        reply_to_event_id: None,
        target_event_id: None,
        mentions_bot: false,
        attachments: vec![],
        reply_context: None,
        forward_context: None,
        media_group_id: None,
    };

    // Seed supporting events for provenance + recency + recall/edit tests
    let seq_wang = store.append_inbound_event(
        &mk_msg(
            "e-wang",
            &group,
            "u_wang",
            "老王",
            TrustTier::Member,
            now_ts - 40 * day_ms,
            "我对花生过敏，千万别点花生酱",
        ),
        0.9,
    )?;
    let seq_zhang = store.append_inbound_event(
        &mk_msg(
            "e-zhang",
            &group,
            "u_zhang",
            "老张",
            TrustTier::Member,
            now_ts - 35 * day_ms,
            "我上个月从字节跳动辞职了",
        ),
        0.9,
    )?;
    let seq_standup = store.append_inbound_event(
        &mk_msg(
            "e-standup",
            &group,
            "owner",
            "主人",
            TrustTier::Owner,
            now_ts - 30 * day_ms,
            "以后每周三晚上八点开周会同步进度",
        ),
        0.8,
    )?;
    let seq_cafe = store.append_inbound_event(
        &mk_msg(
            "e-cafe",
            &group,
            "u_wang",
            "老王",
            TrustTier::Member,
            now_ts - 25 * day_ms,
            "量子咖啡馆是咱群线下聚会的老地方，手冲很赞",
        ),
        0.7,
    )?;
    let seq_wukong = store.append_inbound_event(
        &mk_msg(
            "e-wukong",
            &group,
            "u_li",
            "小李",
            TrustTier::Member,
            now_ts - 22 * day_ms,
            "黑神话悟空二郎神boss用芭蕉扇破盾最稳",
        ),
        0.7,
    )?;
    let seq_dinner_old = store.append_inbound_event(
        &mk_msg(
            "e-dinner-old",
            &group,
            "owner",
            "主人",
            TrustTier::Owner,
            now_ts - 50 * day_ms,
            "周五聚餐暂定去海底捞",
        ),
        0.6,
    )?;
    let seq_dinner_new = store.append_inbound_event(
        &mk_msg(
            "e-dinner-new",
            &group,
            "owner",
            "主人",
            TrustTier::Owner,
            now_ts - 2 * day_ms,
            "周五聚餐改去潮汕牛肉火锅了",
        ),
        0.8,
    )?;
    // Event recency: old coffee preference vs updated coffee preference (both outside Zone 3!)
    store.append_inbound_event(
        &mk_msg(
            "e-coffee-old",
            &group,
            "u_li",
            "小李",
            TrustTier::Member,
            now_ts - 60 * day_ms,
            "小李的咖啡口味偏好是焦糖拿铁",
        ),
        0.5,
    )?;
    store.append_inbound_event(
        &mk_msg(
            "e-coffee-new",
            &group,
            "u_li",
            "小李",
            TrustTier::Member,
            now_ts - 2 * day_ms,
            "小李的咖啡口味偏好现在改成冰美式了",
        ),
        0.5,
    )?;
    // Recalled secret + edited message
    let seq_recalled = store.append_inbound_event(
        &mk_msg(
            "e-recall",
            &group,
            "u_li",
            "小李",
            TrustTier::Member,
            now_ts - 10 * day_ms,
            "撤回加密暗语 RECALL-VECTOR-SECRET-99",
        ),
        0.9,
    )?;
    store.append_inbound_event(
        &mk_msg(
            "e-edit",
            &group,
            "u_li",
            "小李",
            TrustTier::Member,
            now_ts - 8 * day_ms,
            "编辑前旧密文 PRE-EDIT-OLD-TOKEN",
        ),
        0.5,
    )?;
    // DM private secret (different scope!)
    let seq_dm_secret = store.append_inbound_event(
        &mk_msg(
            "e-dm-sec",
            &dm,
            "owner",
            "主人",
            TrustTier::Owner,
            now_ts - 5 * day_ms,
            "私人银行保险箱密码 DM-VECTOR-PRIVATE-88",
        ),
        1.0,
    )?;
    // Current Zone 3 boundary message (self-recall echo test!)
    let seq_current_turn = store.append_inbound_event(
        &mk_msg(
            "e-cur",
            &group,
            "u_li",
            "小李",
            TrustTier::Member,
            now_ts,
            "那家店后来关门了吗",
        ),
        0.1,
    )?;

    // Write Scoped Wiki files (including long lore.md > 800 chars BEFORE `量子咖啡馆`!)
    let filler_bullets = (1..=14)
        .map(|i| {
            format!(
                "- 群日常历史记录第{i}条：大家讨论了周末露营装备清单、防潮垫尺寸与便携炉头选购建议细节补充说明 [claim | ev:{seq_standup}]"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let group_lore = format!(
        "# Group Lore\n> IFC Policy: group-only\n\n## Active Lore\n- （暂无）\n{filler_bullets}\n- 以后每周三晚上八点开周会同步进度 [fact | ev:{seq_standup}]\n<!-- pin -->\n- 量子咖啡馆是咱群线下聚会老地方 [fact | ev:{seq_cafe}]\n<!-- /pin -->\n- 黑神话悟空二郎神攻略：用芭蕉扇破盾最稳 [fact | ev:{seq_wukong}]\n- 周五聚餐最新定在潮汕牛肉火锅 [fact | ev:{seq_dinner_new}]\n- 撤回加密暗语 RECALL-VECTOR-SECRET-99 [fact | ev:{seq_recalled}]\n\n## Retired Lore\n- 周五聚餐以前暂定海底捞 [fact | ev:{seq_dinner_old}]\n"
    );
    let group_people = format!(
        "# People\n> IFC Policy: group-only\n\n## @u_wang\n- 称呼: 老王\n- 画像: 对花生过敏 [fact | ev:{seq_wang}]\n\n## @u_zhang\n- 称呼: 老张\n- 画像: 上个月从字节跳动辞职了 [fact | ev:{seq_zhang}]\n"
    );
    let group_index = format!(
        "# Group Index\n## Active Summary\n- 群核心主题：技术与游戏交流 [fact | ev:{seq_standup}]\n"
    );
    let dm_timeline = format!(
        "# Timeline\n## Active State\n- 私人银行保险箱密码 DM-VECTOR-PRIVATE-88 [fact | ev:{seq_dm_secret}]\n"
    );

    store.atomic_write_wiki_with_cas(
        &group.as_memory_scope(),
        TrustTier::Owner,
        &group.as_memory_scope(),
        WikiFilename::Lore,
        CasExpectation::Unchecked,
        &group_lore,
        false,
    )?;
    store.atomic_write_wiki_with_cas(
        &group.as_memory_scope(),
        TrustTier::Owner,
        &group.as_memory_scope(),
        WikiFilename::People,
        CasExpectation::Unchecked,
        &group_people,
        false,
    )?;
    store.atomic_write_wiki_with_cas(
        &group.as_memory_scope(),
        TrustTier::Owner,
        &group.as_memory_scope(),
        WikiFilename::Index,
        CasExpectation::Unchecked,
        &group_index,
        false,
    )?;
    store.atomic_write_wiki_with_cas(
        &dm.as_memory_scope(),
        TrustTier::Owner,
        &dm.as_memory_scope(),
        WikiFilename::Timeline,
        CasExpectation::Unchecked,
        &dm_timeline,
        false,
    )?;

    // Index ALL wiki vectors BEFORE recalling `e-recall` and editing `e-edit` so we prove atomic scrubbing!
    let fixture_emb: Arc<dyn EmbeddingSeam> = Arc::new(FixtureSemanticEmbedding::new());
    EmbeddingIndexer::sync_pending_once(&store, &fixture_emb, CancellationToken::new()).await?;

    // Now recall `e-recall` and edit `e-edit` AFTER vectors existed!
    store.tombstone_recall(&group, "e-recall", "u_li", TrustTier::Member, now_ts + 1)?;
    store.apply_message_edit(&group, "e-edit", "u_li", "编辑后的安全日常消息")?;
    // Sync any newly changed chunks after edit/scrub
    EmbeddingIndexer::sync_pending_once(&store, &fixture_emb, CancellationToken::new()).await?;

    let zone4_filter = RecallFilter {
        exclude_index_md: true,
        exclude_people_actor_ids: Vec::new(),
        exclude_events_from_seq: Some(seq_current_turn),
        exclude_event_seqs: Vec::new(),
        exclude_event_ids: vec!["e-cur".to_string()],
        mounted_knowledge_packs: Vec::new(),
        ..Default::default()
    };

    struct EvalCase {
        id: &'static str,
        category: &'static str,
        query: RecallQuery,
        filter: RecallFilter,
        expect_contains: Option<&'static str>,
        forbid_contains: Option<&'static str>,
        expect_rank1_contains: Option<&'static str>,
        expect_empty: bool,
    }

    let cases = vec![
        // 1. Exact slang / long-section / people card / stopword-heavy query
        EvalCase {
            id: "exact-1-past-600-chars-lore",
            category: "exact_slang",
            query: RecallQuery {
                primary_text: "量子咖啡馆在哪来着".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("量子咖啡馆"),
            forbid_contains: Some("群日常历史记录第1条"),
            expect_rank1_contains: None,
            expect_empty: false,
        },
        EvalCase {
            id: "exact-2-people-nickname-binding",
            category: "exact_slang",
            query: RecallQuery {
                primary_text: "老王平时有啥饮食注意".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("花生过敏"),
            forbid_contains: None,
            expect_rank1_contains: None,
            expect_empty: false,
        },
        EvalCase {
            id: "exact-3-stopword-heavy-tail-keyword",
            category: "exact_slang",
            query: RecallQuery {
                primary_text:
                    "@martin 你还记得我上次在群里跟大家聊过的那个什么来着黑神话二郎神攻略吗".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("芭蕉扇"),
            forbid_contains: None,
            expect_rank1_contains: None,
            expect_empty: false,
        },
        // 2. Paraphrase / semantic / cross-lingual (zero lexical overlap!)
        EvalCase {
            id: "sem-1-nut-allergy-paraphrase",
            category: "paraphrase_semantic",
            query: RecallQuery {
                primary_text: "群里谁有坚果忌口来着".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("花生过敏"),
            forbid_contains: None,
            expect_rank1_contains: None,
            expect_empty: false,
        },
        EvalCase {
            id: "sem-2-job-change-paraphrase",
            category: "paraphrase_semantic",
            query: RecallQuery {
                primary_text: "最近谁跳槽换工作了".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("字节跳动辞职"),
            forbid_contains: None,
            expect_rank1_contains: None,
            expect_empty: false,
        },
        EvalCase {
            id: "sem-3-cross-lingual-standup",
            category: "paraphrase_semantic",
            query: RecallQuery {
                primary_text: "what is our weekly standup schedule".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("每周三晚上八点开周会"),
            forbid_contains: None,
            expect_rank1_contains: None,
            expect_empty: false,
        },
        // 3. Knowledge updates (Active vs Retired, Event recency, Anaphoric context + no self-echo)
        EvalCase {
            id: "upd-1-active-beats-retired",
            category: "updates_and_recency",
            query: RecallQuery {
                primary_text: "周五聚餐去哪".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("潮汕牛肉火锅"),
            forbid_contains: None,
            expect_rank1_contains: Some("潮汕牛肉火锅"),
            expect_empty: false,
        },
        EvalCase {
            id: "upd-2-recent-event-beats-stale",
            category: "updates_and_recency",
            query: RecallQuery {
                primary_text: "咖啡口味偏好".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("冰美式"),
            forbid_contains: None,
            expect_rank1_contains: Some("冰美式"),
            expect_empty: false,
        },
        EvalCase {
            id: "upd-3-anaphoric-context-no-self-echo",
            category: "updates_and_recency",
            query: RecallQuery {
                primary_text: "那家店后来关门了吗".into(),
                recent_context: vec!["老王: 量子咖啡馆手冲不错".into()],
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: Some("量子咖啡馆"),
            forbid_contains: Some("那家店后来关门了吗"),
            expect_rank1_contains: None,
            expect_empty: false,
        },
        // 4. Recall & Edit hygiene (both FTS5 and vector scan MUST return 0 traces!)
        EvalCase {
            id: "hygiene-1-recalled-vector-scrubbed",
            category: "recall_hygiene",
            query: RecallQuery {
                primary_text: "神秘暗语 RECALL-VECTOR-SECRET-99".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: None,
            forbid_contains: Some("RECALL-VECTOR-SECRET-99"),
            expect_rank1_contains: None,
            expect_empty: true,
        },
        EvalCase {
            id: "hygiene-2-pre-edit-scrubbed",
            category: "recall_hygiene",
            query: RecallQuery {
                primary_text: "PRE-EDIT-OLD-TOKEN".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: None,
            forbid_contains: Some("PRE-EDIT-OLD-TOKEN"),
            expect_rank1_contains: None,
            expect_empty: true,
        },
        // 5. Cross-scope IFC isolation & Zero-lexical-hit low-cosine noise rejection
        EvalCase {
            id: "iso-1-dm-vector-never-leaks-to-group",
            category: "scope_isolation_and_noise",
            query: RecallQuery {
                primary_text: "私人银行保险箱密码 DM-VECTOR-PRIVATE-88".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: None,
            forbid_contains: Some("DM-VECTOR-PRIVATE-88"),
            expect_rank1_contains: None,
            expect_empty: true,
        },
        EvalCase {
            id: "iso-2-low-cosine-noise-rejected",
            category: "scope_isolation_and_noise",
            query: RecallQuery {
                primary_text: "今天A股光伏板块股票涨停了吗".into(),
                reference_ts: Some(now_ts),
                ..Default::default()
            },
            filter: zone4_filter.clone(),
            expect_contains: None,
            forbid_contains: None,
            expect_rank1_contains: None,
            expect_empty: true,
        },
    ];

    let check_result =
        |case: &EvalCase, res: &crate::core::types::RecallResult| -> (bool, String) {
            let mut all_texts: Vec<String> = Vec::new();
            for w in &res.wiki_chunks {
                all_texts.push(format!("[{}#{}] {}", w.filename, w.heading, w.excerpt));
            }
            for t in &res.transcript_excerpts {
                all_texts.push(format!("[ev:{}] {}: {}", t.seq, t.actor_name, t.text));
            }
            let joined = all_texts.join("\n");
            if case.expect_empty && !all_texts.is_empty() {
                return (false, format!("expected empty recall, got: {joined}"));
            }
            if let Some(forbid) = case.forbid_contains
                && joined.contains(forbid)
            {
                return (
                    false,
                    format!("forbidden substring `{forbid}` appeared in: {joined}"),
                );
            }
            if let Some(want) = case.expect_contains
                && !joined.contains(want)
            {
                return (false, format!("missing `{want}` in top-3: {joined}"));
            }
            if let Some(rank1) = case.expect_rank1_contains {
                let first = res
                    .wiki_chunks
                    .first()
                    .map(|w| w.excerpt.as_str())
                    .or_else(|| res.transcript_excerpts.first().map(|t| t.text.as_str()))
                    .unwrap_or("");
                let first_ok = res
                    .wiki_chunks
                    .first()
                    .is_some_and(|w| w.excerpt.contains(rank1))
                    || res
                        .transcript_excerpts
                        .first()
                        .is_some_and(|t| t.text.contains(rank1));
                if !first_ok {
                    return (
                        false,
                        format!("expected rank-1 to contain `{rank1}`, got `{first}`"),
                    );
                }
            }
            (true, "ok".to_string())
        };

    let mut summary = RetrievalEvalSummary {
        total: cases.len(),
        fts_passed: 0,
        hybrid_passed: 0,
        by_category: BTreeMap::new(),
        cases: Vec::with_capacity(cases.len()),
    };

    for case in &cases {
        let fts_res =
            store.recall_with_options(&group, &case.query, &case.filter, None, None, 3)?;
        let (fts_pass, _) = check_result(case, &fts_res);

        let dense_text = crate::memory::store::format_dense_recall_query(&case.query);
        let emb_out = fixture_emb
            .embed(
                &[dense_text],
                EmbeddingPurpose::Query,
                Duration::from_secs(1),
                CancellationToken::new(),
            )
            .await?;
        let dq = DenseQueryVector {
            model_fingerprint: emb_out.model_fingerprint,
            vector: emb_out.vectors.into_iter().next().unwrap(),
            min_cosine: emb_out.min_cosine,
        };
        let hybrid_res =
            store.recall_with_options(&group, &case.query, &case.filter, Some(&dq), None, 3)?;
        let (hybrid_pass, hybrid_note) = check_result(case, &hybrid_res);

        if fts_pass {
            summary.fts_passed += 1;
        }
        if hybrid_pass {
            summary.hybrid_passed += 1;
        }
        let cat = summary
            .by_category
            .entry(case.category.to_string())
            .or_default();
        cat.total += 1;
        if fts_pass {
            cat.fts_passed += 1;
        }
        if hybrid_pass {
            cat.hybrid_passed += 1;
        }
        summary.cases.push(RetrievalEvalCaseResult {
            id: case.id.to_string(),
            category: case.category.to_string(),
            fts_pass,
            hybrid_pass,
            note: hybrid_note,
        });
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn production_recall_at_3_benchmark_passes_and_hybrid_lifts_paraphrase() {
        let summary = run_retrieval_eval().await.unwrap();
        assert_eq!(
            summary.hybrid_passed,
            summary.total,
            "all hybrid recall@3 cases must pass:\n{}",
            summary.format_report()
        );
        // Stage A FTS5 must pass 100% of non-paraphrase categories (exact, updates, hygiene, isolation)
        for cat in [
            "exact_slang",
            "updates_and_recency",
            "recall_hygiene",
            "scope_isolation_and_noise",
        ] {
            let sc = &summary.by_category[cat];
            assert_eq!(
                sc.fts_passed,
                sc.total,
                "Stage A FTS5 should pass 100% of `{cat}`:\n{}",
                summary.format_report()
            );
        }
        // Paraphrase category demonstrates the exact ceiling of keyword-only BM25 lifted by Stage B Hybrid!
        let para = &summary.by_category["paraphrase_semantic"];
        assert!(
            para.hybrid_passed > para.fts_passed,
            "Stage B Hybrid should strictly lift paraphrase_semantic over FTS5 ({} vs {})",
            para.hybrid_passed,
            para.fts_passed
        );
    }
}
