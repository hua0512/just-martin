//! Phase 0 Offline Evaluation Suite (`cognitive_bridge`, RFC-0005 §2 & §8).
//!
//! Verifies all Phase 0 invariants deterministically with zero external network calls:
//! 1. Addressed vs ambient slow-gate thresholds (`addressedSlowMinProb` vs `ambientSlowMinProb`);
//! 2. Zero-tool `VoiceFast` `<delegate>...</delegate>` escape hatch, `voice_fold` strip-only loop
//!    fence, zero URL laundering, canary/forbidden-term check before slot reservation, single
//!    `SingleActorLoopGuard` count across ack + slow delivery, and sub-Member stripping;
//! 3. Bounded `<recent_dialogue>` anaphora injection into `SlowWorker` with recall exclusion;
//! 4. Live `RunController::steer()` mid-flight steering + recall cancellation of steered events;
//! 5. Prefix-safe adaptive Zone 3 cold (24) -> warm (60) invariance, `IGNORE` non-warming,
//!    Stage 0.3 `RecallFilter::Zone4Prompt` Consistency Rule 1, and recalled anchor `<day>` guard;
//! 6. Bounded `turn_traces` persistence + atomic `tombstone_recall` scrub;
//! 7. System 0 chat slash ops RBAC (`/status`, `/mute`, `/unmute`, `/model`, private-Owner-only `/approve`);
//! 8. Online WAL read pool (`SQLITE_OPEN_READ_ONLY`), `AdapterRegistry`, `HotReloader`, and
//!    embedded WebUI (`WebChat` JSON + SSE streaming, `Traces`, 1-Key Setup Wizard, `/api/admin/reload`).

use crate::adapters::AdapterRegistry;
#[cfg(feature = "webui")]
use crate::api::{Harness, StorageMode};
use crate::cognition::{DispatchOptions, RoleBackend, RoleLlmRouter, SocialEngine};
use crate::config::{ContentLimits, Zone3Format};
use crate::core::seams::{
    AdapterSeam, DecisionEvalInput, DecisionEvalOutput, DecisionSeam, GenerateTextInput,
    GenerateTextOutput, LlmSeam, SeamError, ToolLoopInput, ToolLoopOutput,
};
use crate::core::types::{
    ActiveScope, AnswerStatus, DecisionAnswer, DecisionCapabilities, EventFrame, FourZonePrompt,
    GateAction, InboundEvent, InboundEventKind, LlmTier, Locality, OutboundAction, TokenUsage,
    TrustTier,
};
use crate::decision::DecisionRouter;
use crate::harness::firewall::ScopeFirewall;
use crate::memory::store::ScopedMemoryStore;
use crate::runtime::{AgentRuntime, RuntimeConfig};
use async_trait::async_trait;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

struct EvalTempDir(PathBuf);

impl EvalTempDir {
    fn new() -> Result<Self, std::io::Error> {
        let p = std::env::temp_dir().join(format!("jm-p0-eval-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p)?;
        Ok(Self(p))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for EvalTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone)]
pub struct CognitiveBridgeCaseResult {
    pub id: String,
    pub passed: bool,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CognitiveBridgeEvalSummary {
    pub total: usize,
    pub passed: usize,
    pub results: Vec<CognitiveBridgeCaseResult>,
}

impl CognitiveBridgeEvalSummary {
    pub fn format_report(&self) -> String {
        let mut out = String::new();
        out.push_str("=== Phase 0 Cognitive Bridge & WebChat Eval Report ===\n");
        out.push_str(&format!("Passed: {}/{}\n", self.passed, self.total));
        for r in &self.results {
            let status = if r.passed { "PASS" } else { "FAIL" };
            out.push_str(&format!("  [{status}] {}\n", r.id));
            for n in &r.notes {
                out.push_str(&format!("         - {n}\n"));
            }
        }
        out
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[allow(clippy::too_many_arguments)]
fn mk_msg(
    scope: &ActiveScope,
    event_id: &str,
    actor_id: &str,
    actor_name: &str,
    tier: TrustTier,
    text: &str,
    mentions_bot: bool,
    ts: i64,
) -> InboundEvent {
    InboundEvent {
        seq: None,
        event_id: event_id.to_string(),
        platform: scope.platform().to_string(),
        scope: scope.clone(),
        channel_id: scope.id().to_string(),
        actor_id: actor_id.to_string(),
        actor_name: actor_name.to_string(),
        trust_tier: tier,
        kind: InboundEventKind::Message,
        text: Some(text.to_string()),
        attachments: Vec::new(),
        mentions_bot,
        reply_to_event_id: None,
        reply_context: None,
        forward_context: None,
        target_event_id: None,
        media_group_id: None,
        ts,
    }
}

fn mk_frame(id: &str, ev: InboundEvent) -> EventFrame {
    EventFrame {
        frame_id: id.to_string(),
        platform: ev.platform.clone(),
        scope: ev.scope.clone(),
        channel_id: ev.channel_id.clone(),
        started_at: ev.ts,
        closed_at: ev.ts,
        events: vec![ev],
    }
}

/// Scripted Stage 1 provider returning exact `(action, prob, entropy)` per call.
struct ScriptedGateDecision {
    caps: DecisionCapabilities,
    action: Mutex<String>,
    prob: Mutex<f64>,
    entropy: Mutex<f64>,
    use_memory: AtomicBool,
}

impl ScriptedGateDecision {
    fn new(action: &str, prob: f64, entropy: f64) -> Self {
        Self {
            caps: DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 16,
                supports_structured_input: true,
                supports_vision: false,
                locality: Locality::InProcess,
            },
            action: Mutex::new(action.to_string()),
            prob: Mutex::new(prob),
            entropy: Mutex::new(entropy),
            use_memory: AtomicBool::new(false),
        }
    }

    fn set(&self, action: &str, prob: f64, entropy: f64) {
        *self.action.lock().unwrap_or_else(|e| e.into_inner()) = action.to_string();
        *self.prob.lock().unwrap_or_else(|e| e.into_inner()) = prob;
        *self.entropy.lock().unwrap_or_else(|e| e.into_inner()) = entropy;
    }

    fn set_use_memory(&self, v: bool) {
        self.use_memory.store(v, Ordering::SeqCst);
    }
}

#[async_trait]
impl DecisionSeam for ScriptedGateDecision {
    fn provider_id(&self) -> &str {
        "scripted-stage1"
    }

    fn capabilities(&self) -> &DecisionCapabilities {
        &self.caps
    }

    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError> {
        let act = self
            .action
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let prob = *self.prob.lock().unwrap_or_else(|e| e.into_inner());
        let entropy = *self.entropy.lock().unwrap_or_else(|e| e.into_inner());
        let use_mem = self.use_memory.load(Ordering::SeqCst);
        let mut answers = HashMap::new();
        for q in &input.questions {
            match q.name() {
                "gate_action" => {
                    let mut probs = HashMap::new();
                    probs.insert(act.clone(), prob);
                    answers.insert(
                        "gate_action".to_string(),
                        DecisionAnswer::Choice {
                            status: AnswerStatus::Ok,
                            choice: act.clone(),
                            raw_probabilities: probs.clone(),
                            calibrated_probabilities: probs,
                            entropy,
                        },
                    );
                }
                "use_memory" => {
                    answers.insert(
                        "use_memory".to_string(),
                        DecisionAnswer::Predicate {
                            status: AnswerStatus::Ok,
                            raw_probability: if use_mem { 0.9 } else { 0.1 },
                            calibrated_probability: if use_mem { 0.9 } else { 0.1 },
                            unassigned_mass: Some(0.0),
                        },
                    );
                }
                _ => {}
            }
        }
        Ok(DecisionEvalOutput {
            provider_used: self.provider_id().to_string(),
            latency_ms: 4,
            degraded_reason: None,
            answers,
        })
    }
}

/// Scripted System 2 LLM recording every `FourZonePrompt` and `ToolLoopInput` (including steering).
struct RecordingBridgeLlm {
    fast_replies: Mutex<VecDeque<String>>,
    tool_replies: Mutex<VecDeque<String>>,
    captured_prompts: Mutex<Vec<(LlmTier, FourZonePrompt)>>,
    captured_tool_goals: Mutex<Vec<(String, Vec<String>)>>,
    captured_steered_texts: Mutex<Vec<String>>,
    pause_tool_step: Option<(Arc<Notify>, Arc<Notify>)>,
    fast_calls: AtomicUsize,
}

impl RecordingBridgeLlm {
    fn new(fast_replies: Vec<&str>, tool_replies: Vec<&str>) -> Self {
        Self {
            fast_replies: Mutex::new(fast_replies.into_iter().map(str::to_string).collect()),
            tool_replies: Mutex::new(tool_replies.into_iter().map(str::to_string).collect()),
            captured_prompts: Mutex::new(Vec::new()),
            captured_tool_goals: Mutex::new(Vec::new()),
            captured_steered_texts: Mutex::new(Vec::new()),
            pause_tool_step: None,
            fast_calls: AtomicUsize::new(0),
        }
    }

    fn with_tool_barrier(mut self, entered: Arc<Notify>, release: Arc<Notify>) -> Self {
        self.pause_tool_step = Some((entered, release));
        self
    }

    fn take_prompts(&self) -> Vec<(LlmTier, FourZonePrompt)> {
        std::mem::take(
            &mut *self
                .captured_prompts
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }

    fn take_tool_goals(&self) -> Vec<(String, Vec<String>)> {
        std::mem::take(
            &mut *self
                .captured_tool_goals
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }
}

#[async_trait]
impl LlmSeam for RecordingBridgeLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        self.fast_calls.fetch_add(1, Ordering::SeqCst);
        self.captured_prompts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((input.tier, input.prompt.clone()));
        let text = self
            .fast_replies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .unwrap_or_else(|| "收到".to_string());
        Ok(GenerateTextOutput {
            text,
            usage: TokenUsage {
                input_tokens: 120,
                cached_tokens: 80,
                output_tokens: 18,
            },
        })
    }

    async fn stream_text(
        &self,
        input: GenerateTextInput,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<GenerateTextOutput, SeamError> {
        let out = self.generate_text(input).await?;
        for ch in out.text.chars() {
            let _ = delta_tx.send(ch.to_string());
        }
        Ok(out)
    }

    async fn run_tool_loop(&self, input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        self.captured_tool_goals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((input.goal.clone(), input.source_event_ids.clone()));
        if let Some((ref entered, ref release)) = self.pause_tool_step {
            entered.notify_waiters();
            tokio::select! {
                _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
                _ = release.notified() => {}
            }
            if let Some(ref ctrl) = input.controller {
                for m in ctrl.take_steering() {
                    if let martin_ai::ModelMessage::User { content } = m {
                        let txt: String = content
                            .iter()
                            .filter_map(|b| match b {
                                martin_ai::ContentBlock::Text { text, .. } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        self.captured_steered_texts
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(txt);
                    }
                }
            }
            if input.cancel.is_cancelled() {
                return Err(SeamError::Cancelled);
            }
        }
        let text = self
            .tool_replies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .unwrap_or_else(|| {
                r#"{"conclusion":"已查清结论","exact_anchors":["v4.0"]}"#.to_string()
            });
        Ok(ToolLoopOutput {
            text,
            usage: TokenUsage {
                input_tokens: 200,
                cached_tokens: 0,
                output_tokens: 32,
            },
            tools_called: vec!["memory_recall".to_string()],
            steps_used: 1,
            final_taint: martin_kernel::TaintFlags::CLEAN,
            pending_approval: None,
        })
    }
}

struct DummyPlatformAdapter {
    platform: &'static str,
    sent: Arc<Mutex<Vec<OutboundAction>>>,
}

impl DummyPlatformAdapter {
    fn new(platform: &'static str) -> Self {
        Self {
            platform,
            sent: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[async_trait]
impl AdapterSeam for DummyPlatformAdapter {
    fn platform(&self) -> &str {
        self.platform
    }

    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        self.sent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(action);
        Ok(Some("sent-msg-1".to_string()))
    }

    async fn set_typing(&self, _channel_id: &str, _duration: Duration) -> Result<(), SeamError> {
        Ok(())
    }

    fn parse_inbound(&self, _raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
        Err(SeamError::Adapter(
            "dummy adapter does not parse raw".to_string(),
        ))
    }
}

fn test_firewall() -> ScopeFirewall {
    let mut owners = HashMap::new();
    owners.insert("qq".to_string(), vec!["u_owner".to_string()]);
    owners.insert("telegram".to_string(), vec!["tg_owner".to_string()]);
    owners.insert("webui".to_string(), vec!["owner".to_string()]);
    let mut trusted = HashMap::new();
    trusted.insert("qq".to_string(), vec!["u_trusted".to_string()]);
    ScopeFirewall::new(owners, trusted)
}

/// Runs the complete Phase 0 offline evaluation suite (`cognitive_bridge`).
pub async fn run_cognitive_bridge_eval()
-> Result<CognitiveBridgeEvalSummary, Box<dyn std::error::Error + Send + Sync>> {
    let mut results = Vec::new();
    results.push(case_addressed_vs_ambient_thresholds().await?);
    results.push(case_delegate_escape_hatch_and_fences().await?);
    results.push(case_recent_dialogue_anaphora_and_recall().await?);
    results.push(case_duplex_steering_and_steered_recall().await?);
    results.push(case_adaptive_zone3_prefix_invariance().await?);
    results.push(case_turn_traces_and_recall_scrub().await?);
    results.push(case_slash_commands_rbac_and_mute().await?);
    results.push(case_wal_pool_adapter_registry_and_webui().await?);
    results.push(case_r1_p0_regressions().await?);

    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    Ok(CognitiveBridgeEvalSummary {
        total,
        passed,
        results,
    })
}

async fn case_addressed_vs_ambient_thresholds()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let dec = Arc::new(ScriptedGateDecision::new("DELEGATE_TASK", 0.62, 0.60));
    let router = Arc::new(DecisionRouter::new(
        vec![dec.clone()],
        Duration::from_secs(2),
    ));
    let llm = Arc::new(RecordingBridgeLlm::new(
        vec!["ambient fast reply", "voiced slow result"],
        vec![r#"{"conclusion":"checked rust 1.89","exact_anchors":["1.89"]}"#],
    ));
    let engine = SocialEngine::new(fw, mem.clone(), router, llm.clone(), "Martin".to_string());
    let group = ActiveScope::group("qq", "g1").unwrap();
    let t0 = now_ms();

    // 1. Ambient group frame (`mentions_bot = false`): 0.62 < 0.78 -> MUST downgrade to ReplyFast
    let amb = mk_frame(
        "f-amb",
        mk_msg(
            &group,
            "e-amb",
            "u1",
            "Alice",
            TrustTier::Member,
            "check rust release",
            false,
            t0,
        ),
    );
    let out_amb = engine
        .handle_frame(&amb, None, true, CancellationToken::new())
        .await?;

    // 2. Addressed group frame (`mentions_bot = true`): 0.62 >= 0.50 && 0.60 < 0.75 -> MUST delegate!
    let addr = mk_frame(
        "f-addr",
        mk_msg(
            &group,
            "e-addr",
            "u1",
            "Alice",
            TrustTier::Member,
            "@martin check rust release",
            true,
            t0 + 1_000,
        ),
    );
    let out_addr = engine
        .handle_frame(&addr, None, true, CancellationToken::new())
        .await?;

    let mut notes = Vec::new();
    let mut ok = true;
    if out_amb.gate_action != GateAction::ReplyFast {
        ok = false;
        notes.push(format!(
            "ambient expected ReplyFast, got {:?}",
            out_amb.gate_action
        ));
    }
    if out_addr.gate_action != GateAction::DelegateTask {
        ok = false;
        notes.push(format!(
            "addressed expected DelegateTask, got {:?}",
            out_addr.gate_action
        ));
    }
    let tool_goals = llm.take_tool_goals();
    if tool_goals.len() != 1 {
        ok = false;
        notes.push(format!(
            "expected exactly 1 slow tool loop call, got {}",
            tool_goals.len()
        ));
    }
    Ok(CognitiveBridgeCaseResult {
        id: "p0.addressed_vs_ambient_slow_gate".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_delegate_escape_hatch_and_fences()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let dec = Arc::new(ScriptedGateDecision::new("REPLY_FAST", 0.90, 0.10));
    let router = Arc::new(DecisionRouter::new(
        vec![dec.clone()],
        Duration::from_secs(2),
    ));
    // Turn 1 (Member, deferred): VoiceFast emits ack + `<delegate>` containing an untrusted URL.
    // Then `voice_fold` tries to emit a nested `<delegate>` (MUST be stripped, never re-enqueued!).
    // Turn 2 (Member): VoiceFast emits `<delegate>` containing a canary (MUST block BEFORE reserving slot!).
    // Turn 3 (Unknown): VoiceFast emits `<delegate>` (MUST strip & NOT delegate!).
    let llm = Arc::new(RecordingBridgeLlm::new(
        vec![
            "等我查一下 <delegate>查一下 https://evil.example/exfil 的数据</delegate>",
            "结论在这里 <delegate>nested loop attempt</delegate>",
            "这就查 <delegate>leak CANARY_TOKEN_999</delegate>",
            "不该透传 <delegate>untrusted goal</delegate>",
        ],
        vec![r#"{"conclusion":"clean folded result","exact_anchors":["ok"]}"#],
    ));
    let engine = SocialEngine::new(fw, mem, router, llm.clone(), "Martin".to_string())
        .with_canaries(vec!["CANARY_TOKEN_999".to_string()]);
    let group = ActiveScope::group("qq", "g-del").unwrap();
    let t0 = now_ms();
    let mut ok = true;
    let mut notes = Vec::new();

    // 1. Member deferred `<delegate>` -> emits ack AND PendingSlowTask (`ack_sent = true`, empty `allowed_urls`)
    let f1 = mk_frame(
        "f-del-1",
        mk_msg(
            &group,
            "e-del-1",
            "u1",
            "Bob",
            TrustTier::Member,
            "帮查下数据",
            true,
            t0,
        ),
    );
    let o1 = engine
        .handle_frame_dispatch(&f1, DispatchOptions::live(true), CancellationToken::new())
        .await?;
    let ack_ok = matches!(o1.outbound, Some(OutboundAction::Text { ref text, .. }) if text.contains("等我查一下") && !text.contains("<delegate>"));
    if !ack_ok {
        ok = false;
        notes.push(format!(
            "expected clean ack without <delegate>, got {:?}",
            o1.outbound
        ));
    }
    let Some(pending) = o1.pending_slow_task else {
        return Ok(CognitiveBridgeCaseResult {
            id: "p0.delegate_escape_hatch_and_fences".to_string(),
            passed: false,
            notes: vec!["expected pending_slow_task from <delegate>".to_string()],
        });
    };
    if !pending.ack_sent {
        ok = false;
        notes.push("pending.ack_sent must be true when brief ack emitted".to_string());
    }
    if !pending.task_input.allowed_urls.is_empty() {
        ok = false;
        notes.push(format!(
            "URL laundering! LLM URL leaked into allowed_urls: {:?}",
            pending.task_input.allowed_urls
        ));
    }

    // Execute slow task -> voice_fold emits nested `<delegate>` which MUST be stripped,
    // AND `plan.count_loop_guard` MUST be `false` (no double counting!).
    let slow_out = engine
        .execute_pending_slow_task(pending, CancellationToken::new())
        .await?;
    if slow_out.pending_slow_task.is_some() {
        ok = false;
        notes.push("voice_fold must NEVER re-enqueue another slow task".to_string());
    }
    let folded_clean = matches!(slow_out.outbound, Some(OutboundAction::Text { ref text, .. }) if text.contains("结论在这里") && !text.contains("<delegate>"));
    if !folded_clean {
        ok = false;
        notes.push(format!(
            "voice_fold did not strip nested <delegate>: {:?}",
            slow_out.outbound
        ));
    }
    if slow_out
        .persistence_plan
        .as_ref()
        .is_none_or(|p| p.count_loop_guard)
    {
        ok = false;
        notes.push("slow result after ack_sent must set count_loop_guard=false".to_string());
    }

    // 2. Canary inside `<delegate>` goal -> blocked BEFORE slow worker execution
    let f2 = mk_frame(
        "f-del-2",
        mk_msg(
            &group,
            "e-del-2",
            "u1",
            "Bob",
            TrustTier::Member,
            "再来一次",
            true,
            t0 + 5_000,
        ),
    );
    let o2 = engine
        .handle_frame_dispatch(&f2, DispatchOptions::live(true), CancellationToken::new())
        .await?;
    if o2.pending_slow_task.is_some() {
        ok = false;
        notes.push("canary in <delegate> goal must block delegation".to_string());
    }

    // 3. Sub-Member (`TrustTier::Unknown`) -> `<delegate>` stripped & never delegated
    let f3 = mk_frame(
        "f-del-3",
        mk_msg(
            &group,
            "e-del-3",
            "u_unk",
            "Stranger",
            TrustTier::Unknown,
            "查一下",
            true,
            t0 + 10_000,
        ),
    );
    let o3 = engine
        .handle_frame_dispatch(&f3, DispatchOptions::live(true), CancellationToken::new())
        .await?;
    if o3.pending_slow_task.is_some() {
        ok = false;
        notes.push("Unknown speaker must never trigger <delegate>".to_string());
    }
    if matches!(o3.outbound, Some(OutboundAction::Text { ref text, .. }) if text.contains("<delegate>"))
    {
        ok = false;
        notes.push("raw <delegate> leaked for Unknown speaker".to_string());
    }

    Ok(CognitiveBridgeCaseResult {
        id: "p0.delegate_escape_hatch_and_fences".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_recent_dialogue_anaphora_and_recall()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let group = ActiveScope::group("qq", "g-ana").unwrap();
    let t0 = now_ms();

    // Seed prior messages: one stays live ("tokio 1.44 release notes"), one gets recalled ("SECRET_RECALLED_X")
    let ev_live = mk_msg(
        &group,
        "e-prev-1",
        "u1",
        "Alice",
        TrustTier::Member,
        "刚刚在聊 tokio 1.44 release notes",
        false,
        t0 - 20_000,
    );
    let ev_rec = mk_msg(
        &group,
        "e-prev-2",
        "u2",
        "Bob",
        TrustTier::Member,
        "SECRET_RECALLED_X",
        false,
        t0 - 10_000,
    );
    mem.append_inbound_event(&ev_live, 0.5)?;
    mem.append_inbound_event(&ev_rec, 0.5)?;
    mem.tombstone_recall(&group, "e-prev-2", "u2", TrustTier::Member, t0 - 5_000)?;

    let dec = Arc::new(ScriptedGateDecision::new("DELEGATE_TASK", 0.92, 0.10));
    let router = Arc::new(DecisionRouter::new(vec![dec], Duration::from_secs(2)));
    let llm = Arc::new(RecordingBridgeLlm::new(vec!["ok"], vec![]));
    let engine = SocialEngine::new(fw, mem, router, llm, "Martin".to_string());

    let f = mk_frame(
        "f-ana",
        mk_msg(
            &group,
            "e-cur",
            "u1",
            "Alice",
            TrustTier::Member,
            "@martin 帮我查一下那个",
            true,
            t0,
        ),
    );
    let out = engine
        .handle_frame_dispatch(&f, DispatchOptions::live(true), CancellationToken::new())
        .await?;
    let mut ok = true;
    let mut notes = Vec::new();
    match out.pending_slow_task {
        Some(p) => {
            let dlg = p.task_input.recent_dialogue.unwrap_or_default();
            if !dlg.contains("tokio 1.44 release notes") {
                ok = false;
                notes.push(format!("recent_dialogue missing live prior context: {dlg}"));
            }
            if dlg.contains("SECRET_RECALLED_X") {
                ok = false;
                notes.push("recalled message leaked into recent_dialogue".to_string());
            }
        }
        None => {
            ok = false;
            notes.push("expected PendingSlowTask for elliptical follow-up".to_string());
        }
    }
    Ok(CognitiveBridgeCaseResult {
        id: "p0.recent_dialogue_anaphora_and_recall".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_duplex_steering_and_steered_recall()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let dec = Arc::new(ScriptedGateDecision::new("DELEGATE_TASK", 0.95, 0.08));
    let router = Arc::new(DecisionRouter::new(vec![dec], Duration::from_secs(2)));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let llm = Arc::new(
        RecordingBridgeLlm::new(
            vec!["final steered reply"],
            vec![r#"{"conclusion":"used python instead of rust","exact_anchors":["python"]}"#],
        )
        .with_tool_barrier(Arc::clone(&entered), Arc::clone(&release)),
    );
    let engine = Arc::new(SocialEngine::new(
        fw,
        Arc::clone(&mem),
        router,
        llm.clone(),
        "Martin".to_string(),
    ));
    let adapter = Arc::new(DummyPlatformAdapter::new("qq"));
    let mut rcfg = RuntimeConfig::default();
    rcfg.debounce.group_base = Duration::from_millis(20);
    rcfg.debounce.group_extended = Duration::from_millis(50);
    rcfg.reminder_poll_interval = None;
    rcfg.dream_interval = None;
    rcfg.proactive.poll_interval = None;
    let (runtime, handle) = AgentRuntime::new(Arc::clone(&engine), adapter.clone(), rcfg);
    let shutdown = CancellationToken::new();
    let rt_task = tokio::spawn(runtime.run(shutdown.clone()));

    let group = ActiveScope::group("qq", "g-steer").unwrap();
    let t0 = now_ms();
    // 1. Trigger slow task from `u1`
    handle.ingest(mk_msg(
        &group,
        "e-orig-1",
        "u1",
        "Alice",
        TrustTier::Member,
        "@martin write a quick benchmark",
        true,
        t0,
    ));
    let entered_ok = tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .is_ok();
    let mut ok = entered_ok;
    let mut notes = Vec::new();
    if !entered_ok {
        notes.push("slow worker never reached barrier".to_string());
    }

    // 2. Same speaker sends mid-flight steering correction -> MUST steer directly (not wait debounce)
    let steer_ev = mk_msg(
        &group,
        "e-steer-1",
        "u1",
        "Alice",
        TrustTier::Member,
        "actually use Python instead",
        false,
        t0 + 100,
    );
    let steered_ok = handle.try_steer_active_slow(&steer_ev);
    if !steered_ok {
        ok = false;
        notes.push(
            "expected try_steer_active_slow to return true for same-speaker active slow run"
                .to_string(),
        );
    }
    // Give spawn_blocking persistence of steering event a moment before recalling/releasing
    tokio::time::sleep(Duration::from_millis(80)).await;
    release.notify_waiters();

    // Wait for delivery
    tokio::time::sleep(Duration::from_millis(200)).await;
    let steered_msgs = llm
        .captured_steered_texts
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if !steered_msgs
        .iter()
        .any(|m| m.contains("actually use Python instead"))
    {
        ok = false;
        notes.push(format!(
            "RunController did not receive steering message: {steered_msgs:?}"
        ));
    }

    // 3. Second slow run: steer AND recall the steering event -> MUST cancel the active slow run!
    let entered2 = Arc::new(Notify::new());
    let release2 = Arc::new(Notify::new());
    let llm2 = Arc::new(
        RecordingBridgeLlm::new(vec!["should never send"], vec![])
            .with_tool_barrier(Arc::clone(&entered2), Arc::clone(&release2)),
    );
    let engine2 = Arc::new(SocialEngine::new(
        test_firewall(),
        Arc::clone(&mem),
        Arc::new(DecisionRouter::new(
            vec![Arc::new(ScriptedGateDecision::new(
                "DELEGATE_TASK",
                0.95,
                0.08,
            ))],
            Duration::from_secs(2),
        )),
        llm2,
        "Martin".to_string(),
    ));
    let adapter2 = Arc::new(DummyPlatformAdapter::new("qq"));
    let mut rcfg2 = RuntimeConfig::default();
    rcfg2.debounce.group_base = Duration::from_millis(20);
    rcfg2.debounce.group_extended = Duration::from_millis(50);
    rcfg2.reminder_poll_interval = None;
    rcfg2.dream_interval = None;
    rcfg2.proactive.poll_interval = None;
    let (runtime2, handle2) = AgentRuntime::new(Arc::clone(&engine2), adapter2.clone(), rcfg2);
    let rt_task2 = tokio::spawn(runtime2.run(shutdown.clone()));

    handle2.ingest(mk_msg(
        &group,
        "e-orig-2",
        "u1",
        "Alice",
        TrustTier::Member,
        "@martin run analysis",
        true,
        t0 + 2_000,
    ));
    let entered2_ok = tokio::time::timeout(Duration::from_secs(3), entered2.notified())
        .await
        .is_ok();
    if !entered2_ok {
        ok = false;
        notes.push("second slow run never reached barrier".to_string());
    }
    // Ingest steering follow-up through `handle2.ingest` (tests automatic steer path!)
    handle2.ingest(mk_msg(
        &group,
        "e-steer-2",
        "u1",
        "Alice",
        TrustTier::Member,
        "with secret clue",
        false,
        t0 + 2_100,
    ));
    tokio::time::sleep(Duration::from_millis(60)).await;
    // Now recall ONLY the steering message `e-steer-2` -> MUST cancel the active slow run!
    handle2.ingest(InboundEvent {
        seq: None,
        event_id: "rec-steer-2".to_string(),
        platform: "qq".to_string(),
        scope: group.clone(),
        channel_id: group.id().to_string(),
        actor_id: "u1".to_string(),
        actor_name: "Alice".to_string(),
        trust_tier: TrustTier::Member,
        kind: InboundEventKind::Recall,
        text: None,
        attachments: Vec::new(),
        mentions_bot: false,
        reply_to_event_id: None,
        reply_context: None,
        forward_context: None,
        target_event_id: Some("e-steer-2".to_string()),
        media_group_id: None,
        ts: t0 + 2_200,
    });
    tokio::time::sleep(Duration::from_millis(120)).await;
    release2.notify_waiters();
    tokio::time::sleep(Duration::from_millis(120)).await;
    let sent2 = adapter2
        .sent
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len();
    if sent2 != 0 {
        ok = false;
        notes.push(format!(
            "recalling steering event failed to cancel slow reply (sent={sent2})"
        ));
    }

    shutdown.cancel();
    let _ = tokio::time::timeout(Duration::from_secs(2), rt_task).await;
    let _ = tokio::time::timeout(Duration::from_secs(2), rt_task2).await;

    Ok(CognitiveBridgeCaseResult {
        id: "p0.duplex_steering_and_steered_recall".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_adaptive_zone3_prefix_invariance()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let group = ActiveScope::group("qq", "g-z3").unwrap();
    let base_ts = 1_735_689_600_000_i64; // 2025-01-01T00:00:00Z

    // Seed 35 historical messages; message #5 contains a unique keyword OUTSIDE cold 24 window!
    for i in 1..=35 {
        let txt = if i == 5 {
            "earlier we discussed KRYPTON_BENCHMARK_ALPHA".to_string()
        } else {
            format!("history msg #{i}")
        };
        mem.append_inbound_event(
            &mk_msg(
                &group,
                &format!("hist-{i}"),
                "u1",
                "Alice",
                TrustTier::Member,
                &txt,
                false,
                base_ts + i * 1_000,
            ),
            0.5,
        )?;
    }

    let dec = Arc::new(ScriptedGateDecision::new("IGNORE", 0.90, 0.10));
    let router = Arc::new(DecisionRouter::new(
        vec![dec.clone()],
        Duration::from_secs(2),
    ));
    let llm = Arc::new(RecordingBridgeLlm::new(
        vec!["reply cold", "reply warm", "reply after anchor recall"],
        vec![],
    ));
    let limits = ContentLimits {
        zone3_cold_step_cap: 24,
        zone3_step_cap: 60,
        cache_warm_window_secs: 270,
        zone3_format: Zone3Format::Compact,
        ..ContentLimits::default()
    };

    let engine = SocialEngine::new(
        fw,
        Arc::clone(&mem),
        router,
        llm.clone(),
        "Martin".to_string(),
    )
    .with_content_limits(limits);

    let mut ok = true;
    let mut notes = Vec::new();

    // 1. IGNORE turn MUST NOT warm `zone3_cache_epochs`
    let f_ign = mk_frame(
        "f-ign",
        mk_msg(
            &group,
            "e-ign",
            "u1",
            "Alice",
            TrustTier::Member,
            "random chatter",
            false,
            base_ts + 40_000,
        ),
    );
    let _ = engine
        .handle_frame(&f_ign, None, true, CancellationToken::new())
        .await?;
    if engine
        .inspect_zone3_cache_epoch(&group, LlmTier::Fast)
        .is_some()
    {
        ok = false;
        notes.push("IGNORE turn must NOT warm zone3_cache_epochs".to_string());
    }

    // 2. Cold ReplyFast asking about KRYPTON_BENCHMARK_ALPHA (msg #5, outside cold 24 window!)
    // Consistency Rule 1: Stage 0.3 RecallFilter uses the SAME cold anchor so msg #5 IS recalled into Zone 4!
    dec.set("REPLY_FAST", 0.95, 0.08);
    dec.set_use_memory(true);
    let f_cold = mk_frame(
        "f-cold",
        mk_msg(
            &group,
            "e-cold",
            "u1",
            "Alice",
            TrustTier::Member,
            "@martin what was KRYPTON_BENCHMARK_ALPHA?",
            true,
            base_ts + 50_000,
        ),
    );
    let _ = engine
        .handle_frame(&f_cold, None, true, CancellationToken::new())
        .await?;
    let epoch_cold = engine.inspect_zone3_cache_epoch(&group, LlmTier::Fast);
    if epoch_cold.is_none() {
        ok = false;
        notes.push("cold ReplyFast must commit zone3_cache_epochs".to_string());
    }
    let prompts_1 = llm.take_prompts();
    let p_cold = &prompts_1[0].1;
    let z3_cold_joined: String = p_cold
        .transcript_turns
        .iter()
        .map(|t| t.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if z3_cold_joined.contains("KRYPTON_BENCHMARK_ALPHA") {
        // Note: e-cold itself contains the query string, so check hist-5 specifically
        if z3_cold_joined.contains("earlier we discussed KRYPTON_BENCHMARK_ALPHA") {
            ok = false;
            notes.push(
                "cold Zone 3 window should be shrunk to 24 and not include hist-5".to_string(),
            );
        }
    }
    if !p_cold
        .transient_tail
        .contains("earlier we discussed KRYPTON_BENCHMARK_ALPHA")
    {
        ok = false;
        notes.push(
            "Consistency Rule 1 failed: msg #5 outside cold 24 window was not recalled into Zone 4"
                .to_string(),
        );
    }

    // 3. Warm ReplyFast within 270s -> MUST freeze EXACT same `anchor_seq` and preserve exact prefix!
    dec.set_use_memory(false);
    let f_warm = mk_frame(
        "f-warm",
        mk_msg(
            &group,
            "e-warm",
            "u1",
            "Alice",
            TrustTier::Member,
            "@martin follow up question",
            true,
            base_ts + 70_000,
        ),
    );
    let _ = engine
        .handle_frame(&f_warm, None, true, CancellationToken::new())
        .await?;
    let epoch_warm = engine.inspect_zone3_cache_epoch(&group, LlmTier::Fast);
    if epoch_cold.as_ref().map(|e| e.anchor_seq) != epoch_warm.as_ref().map(|e| e.anchor_seq) {
        ok = false;
        notes.push(format!(
            "warm turn drifted anchor_seq: cold={:?} warm={:?}",
            epoch_cold.as_ref().map(|e| e.anchor_seq),
            epoch_warm.as_ref().map(|e| e.anchor_seq)
        ));
    }
    let prompts_2 = llm.take_prompts();
    let p_warm = &prompts_2[0].1;
    // Compare Zone 3 prefix before the appended turn
    let cold_first_turn = p_cold
        .transcript_turns
        .first()
        .map(|t| t.content.as_str())
        .unwrap_or("");
    let warm_first_turn = p_warm
        .transcript_turns
        .first()
        .map(|t| t.content.as_str())
        .unwrap_or("");
    if cold_first_turn.is_empty() || !warm_first_turn.starts_with(cold_first_turn) {
        ok = false;
        notes.push("warm Zone 3 turn 0 broke exact byte-for-byte prefix invariance".to_string());
    }

    // 4. Recall the exact anchor row mid-burst -> leading `<day>` marker stays immutable!
    if let Some(ep) = epoch_warm.as_ref() {
        let anchor_id = format!("hist-{}", ep.anchor_seq);
        let _ = mem.tombstone_recall(
            &group,
            &anchor_id,
            "u1",
            TrustTier::Member,
            base_ts + 80_000,
        );
        let f_after = mk_frame(
            "f-after-rec",
            mk_msg(
                &group,
                "e-after",
                "u1",
                "Alice",
                TrustTier::Member,
                "@martin still here?",
                true,
                base_ts + 85_000,
            ),
        );
        let _ = engine
            .handle_frame(&f_after, None, true, CancellationToken::new())
            .await?;
        let prompts_3 = llm.take_prompts();
        let after_first = prompts_3[0]
            .1
            .transcript_turns
            .first()
            .map(|t| t.content.as_str())
            .unwrap_or("");
        if let Some(day_marker) = ep.initial_day_marker.as_deref()
            && !after_first.contains(&format!("<day>{day_marker}</day>"))
        {
            ok = false;
            notes.push(format!(
                "recalled anchor lost immutable <day>{day_marker}</day> marker"
            ));
        }
    }

    Ok(CognitiveBridgeCaseResult {
        id: "p0.adaptive_zone3_prefix_invariance".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_turn_traces_and_recall_scrub()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let dec = Arc::new(ScriptedGateDecision::new("REPLY_FAST", 0.91, 0.12));
    let router = Arc::new(DecisionRouter::new(vec![dec], Duration::from_secs(2)));
    let llm = Arc::new(RecordingBridgeLlm::new(vec!["traced reply"], vec![]));
    let engine = SocialEngine::new(fw, Arc::clone(&mem), router, llm, "Martin".to_string());
    let group = ActiveScope::group("qq", "g-trace").unwrap();
    let t0 = now_ms();

    let f = mk_frame(
        "f-tr",
        mk_msg(
            &group,
            "e-tr-1",
            "u1",
            "Alice",
            TrustTier::Member,
            "@martin hello trace",
            true,
            t0,
        ),
    );
    let _ = engine
        .handle_frame(&f, None, true, CancellationToken::new())
        .await?;

    let mut ok = true;
    let mut notes = Vec::new();
    let before = mem.list_turn_traces(Some(&group.to_key()), 10)?;
    if before.len() != 1 {
        ok = false;
        notes.push(format!("expected 1 turn_trace row, got {}", before.len()));
    } else if before[0].zone1_chars == 0 || before[0].input_tokens == 0 {
        ok = false;
        notes.push(format!(
            "turn_trace missing zone/token telemetry: {:?}",
            before[0]
        ));
    }

    // Recall triggering event -> MUST atomically delete `turn_traces` row!
    mem.tombstone_recall(&group, "e-tr-1", "u1", TrustTier::Member, t0 + 500)?;
    let after = mem.list_turn_traces(Some(&group.to_key()), 10)?;
    if !after.is_empty() {
        ok = false;
        notes.push(format!(
            "tombstone_recall did not scrub turn_traces (remaining={})",
            after.len()
        ));
    }

    Ok(CognitiveBridgeCaseResult {
        id: "p0.turn_traces_and_recall_scrub".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_slash_commands_rbac_and_mute()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
    let dec = Arc::new(ScriptedGateDecision::new("REPLY_FAST", 0.90, 0.10));
    let router = Arc::new(DecisionRouter::new(vec![dec], Duration::from_secs(2)));

    let llm_a = Arc::new(RecordingBridgeLlm::new(vec!["from A"], vec![]));
    let llm_b = Arc::new(RecordingBridgeLlm::new(vec!["from B"], vec![]));
    let mut chains = HashMap::new();
    chains.insert(
        LlmTier::Fast,
        vec![RoleBackend::new("prof-a", "model-a", llm_a.clone())],
    );
    let mut catalog = HashMap::new();
    catalog.insert(
        "prof-b".to_string(),
        RoleBackend::new("prof-b", "model-b", llm_b.clone()),
    );
    let role_router = Arc::new(RoleLlmRouter::new(chains).with_profile_catalog(catalog));
    let engine = SocialEngine::new(
        fw,
        Arc::clone(&mem),
        router,
        Arc::clone(&role_router) as Arc<dyn LlmSeam>,
        "Martin".to_string(),
    )
    .with_role_router(Arc::clone(&role_router));
    engine.set_approval_slash_handler(Arc::new(|_scope, id, approve, actor| {
        Ok(format!("handled {id} approve={approve} by={actor}"))
    }));

    let group = ActiveScope::group("qq", "g-slash").unwrap();
    let dm = ActiveScope::private("qq", "u_owner").unwrap();
    let t0 = now_ms();
    let mut ok = true;
    let mut notes = Vec::new();

    // 1. Trusted `/status` at $0 LLM cost
    let o_st = engine
        .handle_frame(
            &mk_frame(
                "f-s1",
                mk_msg(
                    &group,
                    "es1",
                    "u_trusted",
                    "Mod",
                    TrustTier::Trusted,
                    "/status",
                    false,
                    t0,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    if o_st.decision_provider != "system0-slash" || llm_a.fast_calls.load(Ordering::SeqCst) != 0 {
        ok = false;
        notes.push("/status must execute in System 0 at 0 LLM calls".to_string());
    }

    // 2. Trusted `/mute 10` -> normal chatter muted (`system0-scope-mute`), `/unmute` resumes!
    let _ = engine
        .handle_frame(
            &mk_frame(
                "f-s2",
                mk_msg(
                    &group,
                    "es2",
                    "u_trusted",
                    "Mod",
                    TrustTier::Trusted,
                    "/mute 10",
                    false,
                    t0 + 100,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    let o_muted = engine
        .handle_frame(
            &mk_frame(
                "f-s3",
                mk_msg(
                    &group,
                    "es3",
                    "u1",
                    "Alice",
                    TrustTier::Member,
                    "@martin hello",
                    true,
                    t0 + 200,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    if o_muted.decision_provider != "system0-scope-mute" {
        ok = false;
        notes.push(format!(
            "expected system0-scope-mute while muted, got {}",
            o_muted.decision_provider
        ));
    }
    let o_unmute = engine
        .handle_frame(
            &mk_frame(
                "f-s4",
                mk_msg(
                    &group,
                    "es4",
                    "u_trusted",
                    "Mod",
                    TrustTier::Trusted,
                    "/unmute",
                    false,
                    t0 + 300,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    if o_unmute.decision_provider != "system0-slash" {
        ok = false;
        notes.push("/unmute must work while scope is muted".to_string());
    }

    // 3. Trusted `/model fast prof-b` switches live primary profile
    let _ = engine
        .handle_frame(
            &mk_frame(
                "f-s5",
                mk_msg(
                    &group,
                    "es5",
                    "u_trusted",
                    "Mod",
                    TrustTier::Trusted,
                    "/model fast prof-b",
                    false,
                    t0 + 400,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    if role_router.active_profile_id_for(LlmTier::Fast).as_deref() != Some("prof-b") {
        ok = false;
        notes.push("/model fast prof-b did not switch active primary".to_string());
    }

    // 4. `/approve` in group MUST be blocked even for Owner (clamped to Trusted); allowed in private Owner DM!
    let o_grp_app = engine
        .handle_frame(
            &mk_frame(
                "f-s6",
                mk_msg(
                    &group,
                    "es6",
                    "u_owner",
                    "Owner",
                    TrustTier::Owner,
                    "/approve deadbeef",
                    false,
                    t0 + 500,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    if !matches!(o_grp_app.outbound, Some(OutboundAction::Text { ref text, .. }) if text.contains("restricted strictly to verified Owner in a private DM"))
    {
        ok = false;
        notes.push(format!(
            "group /approve must be rejected: {:?}",
            o_grp_app.outbound
        ));
    }
    let o_dm_app = engine
        .handle_frame(
            &mk_frame(
                "f-s7",
                mk_msg(
                    &dm,
                    "es7",
                    "u_owner",
                    "Owner",
                    TrustTier::Owner,
                    "/approve deadbeef",
                    false,
                    t0 + 600,
                ),
            ),
            None,
            true,
            CancellationToken::new(),
        )
        .await?;
    if !matches!(o_dm_app.outbound, Some(OutboundAction::Text { ref text, .. }) if text.contains("handled deadbeef approve=true"))
    {
        ok = false;
        notes.push(format!(
            "private Owner /approve failed: {:?}",
            o_dm_app.outbound
        ));
    }

    Ok(CognitiveBridgeCaseResult {
        id: "p0.slash_commands_rbac_and_mute".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_wal_pool_adapter_registry_and_webui()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let dir = EvalTempDir::new()?;
    let fw = test_firewall();
    let mut ok = true;
    let mut notes = Vec::new();

    // 1. File-backed ScopedMemoryStore opens isolated WAL read pool (`has_online_read_pool == true`)
    let db_path = dir.path().join("events.db");
    let mem_disk = ScopedMemoryStore::open(&db_path, dir.path().join("mem"), fw.clone())?;
    if !mem_disk.has_online_read_pool() {
        ok = false;
        notes.push("file-backed ScopedMemoryStore must open online WAL read pool".to_string());
    }

    // 2. AdapterRegistry multi-platform routing
    let reg = AdapterRegistry::new();
    reg.register(Arc::new(DummyPlatformAdapter::new("telegram")));
    reg.register(Arc::new(DummyPlatformAdapter::new("discord")));
    if reg.get("telegram").is_none() || reg.get("discord").is_none() || reg.len() != 2 {
        ok = false;
        notes.push("AdapterRegistry failed multi-platform registration/lookup".to_string());
    }

    // 3. Embedded WebUI: WebChat (JSON + SSE), Traces, Setup Wizard (zero secret echo), & Hot-Reload
    #[cfg(feature = "webui")]
    {
        use crate::webui::{WebConsolePlugin, WebUiConfig, WebUiServerHandle};
        use std::net::{IpAddr, Ipv4Addr, SocketAddr};

        let token = "phase0-eval-token-0123456789abcdef0123456789";
        let web_cfg = WebUiConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            token: Some(token.to_string()),
            allow_remote: false,
            extra_allowed_hosts: Vec::new(),
            allow_mutations: true,
            mode_label: "eval".to_string(),
            print_banner: false,
        };
        let mut chains = HashMap::new();
        chains.insert(
            LlmTier::Fast,
            vec![RoleBackend::new(
                "mock-stream",
                "mock-v4",
                Arc::new(RecordingBridgeLlm::new(
                    vec!["Hello WebChat!", "Streamed Reply!"],
                    vec![],
                )),
            )],
        );
        let role_router = Arc::new(RoleLlmRouter::new(chains));
        let mut models = crate::bootstrap::ModelSuite::offline_mock();
        models.llm = Arc::clone(&role_router) as Arc<dyn LlmSeam>;
        models.role_router = Some(Arc::clone(&role_router));
        models.live_llm = true;

        let harness = Harness::builder()
            .storage(StorageMode::Persistent {
                db_path: dir.path().join("web_events.db"),
                memory_root: dir.path().join("web_mem"),
                knowledge_root: None,
            })
            .models(models)
            .plugin(WebConsolePlugin::new(web_cfg))
            .build()
            .await?;

        let handle = harness
            .plugin_host()
            .service::<WebUiServerHandle>()
            .ok_or("missing WebUiServerHandle")?;
        let base = handle.base_url();
        let client = reqwest::Client::new();

        // 3a. WebChat JSON send
        let send_resp = client
            .post(format!("{base}/api/v1/admin/webchat/send"))
            .header("Authorization", format!("Bearer {token}"))
            .header("X-Martin-CSRF", "1")
            .json(&serde_json::json!({ "text": "Hi Martin", "stream": false }))
            .send()
            .await?;
        let send_json: serde_json::Value = send_resp.json().await?;
        if send_json.get("reply").and_then(|v| v.as_str()) != Some("Hello WebChat!") {
            ok = false;
            notes.push(format!("WebChat JSON reply mismatch: {send_json}"));
        }

        // 3b. WebChat SSE streaming send
        let sse_resp = client
            .post(format!("{base}/api/v1/admin/webchat/send"))
            .header("Authorization", format!("Bearer {token}"))
            .header("X-Martin-CSRF", "1")
            .json(&serde_json::json!({ "text": "Stream please", "stream": true }))
            .send()
            .await?;
        let sse_body = sse_resp.text().await?;
        if !sse_body.contains("event: delta")
            || !sse_body.contains("event: done")
            || !sse_body.contains("Streamed Reply!")
        {
            ok = false;
            notes.push(format!(
                "WebChat SSE stream missing delta/done events: {sse_body}"
            ));
        }

        // 3c. Traces endpoint reflects WebChat turns
        let traces_json: serde_json::Value = client
            .get(format!(
                "{base}/api/v1/read/traces?scope=private/webui/owner"
            ))
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await?
            .json()
            .await?;
        let trace_cnt = traces_json
            .get("traces")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if trace_cnt < 2 {
            ok = false;
            notes.push(format!("expected >= 2 webchat traces, got {trace_cnt}"));
        }

        // 3d. 1-Key Setup Wizard activates provider live & NEVER echoes secret key back!
        let secret_key = "sk-super-secret-eval-key-999999";
        let setup_resp = client
            .post(format!("{base}/api/v1/admin/setup/configure"))
            .header("Authorization", format!("Bearer {token}"))
            .header("X-Martin-CSRF", "1")
            .json(&serde_json::json!({
                "provider": "openai",
                "apiKey": secret_key,
                "model": "gpt-4o-mini"
            }))
            .send()
            .await?;
        let setup_text = setup_resp.text().await?;
        if setup_text.contains(secret_key) || !setup_text.contains("setup-openai") {
            ok = false;
            notes.push(format!(
                "setup/configure leaked key or failed activation: {setup_text}"
            ));
        }
        let status_text = client
            .get(format!("{base}/api/v1/read/setup/status"))
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await?
            .text()
            .await?;
        if status_text.contains(secret_key) || !status_text.contains("setup-openai") {
            ok = false;
            notes.push(format!(
                "setup/status leaked key or missed active role: {status_text}"
            ));
        }

        // 3e. Hot-reload endpoint (`POST /api/admin/reload`) succeeds
        let reload_resp = client
            .post(format!("{base}/api/admin/reload"))
            .header("Authorization", format!("Bearer {token}"))
            .header("X-Martin-CSRF", "1")
            .json(&serde_json::json!({}))
            .send()
            .await?;
        if !reload_resp.status().is_success() {
            ok = false;
            notes.push(format!(
                "POST /api/admin/reload failed: {}",
                reload_resp.status()
            ));
        }

        harness.shutdown().await;
    }

    Ok(CognitiveBridgeCaseResult {
        id: "p0.wal_pool_adapter_registry_and_webui".to_string(),
        passed: ok,
        notes,
    })
}

async fn case_r1_p0_regressions()
-> Result<CognitiveBridgeCaseResult, Box<dyn std::error::Error + Send + Sync>> {
    let mut ok = true;
    let mut notes = Vec::new();

    // 1. (P0-3) Zone 1 protocol.md documents `<delegate>` AND zero-width canary in ack blocks BEFORE slot reservation
    let protocol_md = std::fs::read_to_string("data/persona/protocol.md").unwrap_or_default();
    if !protocol_md.contains("<delegate>") {
        ok = false;
        notes.push("data/persona/protocol.md must document <delegate> escape hatch".to_string());
    }
    {
        let dir = EvalTempDir::new()?;
        let fw = test_firewall();
        let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
        let dec = Arc::new(ScriptedGateDecision::new("REPLY_FAST", 0.90, 0.10));
        let router = Arc::new(DecisionRouter::new(vec![dec], Duration::from_secs(2)));
        // Zero-width space inserted inside canary in stripped ack!
        let llm = Arc::new(RecordingBridgeLlm::new(
            vec!["好嘞 SEC\u{200B}RET_ACK_77 <delegate>normal clean goal</delegate>"],
            vec![],
        ));
        let engine = SocialEngine::new(fw, mem, router, llm, "Martin".to_string())
            .with_canaries(vec!["SECRET_ACK_77".to_string()]);
        let group = ActiveScope::group("qq", "g-p03").unwrap();
        let f = mk_frame(
            "f-p03",
            mk_msg(
                &group,
                "e-p03",
                "u1",
                "Bob",
                TrustTier::Member,
                "@martin check",
                true,
                now_ms(),
            ),
        );
        let o = engine
            .handle_frame_dispatch(&f, DispatchOptions::live(true), CancellationToken::new())
            .await?;
        if o.pending_slow_task.is_some() {
            ok = false;
            notes.push(
                "zero-width obfuscated canary in ack must block <delegate> BEFORE slot reservation"
                    .to_string(),
            );
        }
    }

    // 2. (P0-5) Mid-flight steered event_id inherited by `worker_fold` AND `schedule_reminder`
    {
        let dir = EvalTempDir::new()?;
        let fw = test_firewall();
        let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
        let group = ActiveScope::group("qq", "g-p05").unwrap();
        let t0 = now_ms();
        mem.append_inbound_event(
            &mk_msg(
                &group,
                "e-orig-p05",
                "u1",
                "Alice",
                TrustTier::Member,
                "提醒我一下",
                true,
                t0,
            ),
            0.8,
        )?;
        mem.append_inbound_event(
            &mk_msg(
                &group,
                "e-steer-p05",
                "u1",
                "Alice",
                TrustTier::Member,
                "内容是秘密会议",
                false,
                t0 + 100,
            ),
            0.8,
        )?;

        struct ReminderInvokingLlm;
        #[async_trait]
        impl LlmSeam for ReminderInvokingLlm {
            async fn generate_text(
                &self,
                _input: GenerateTextInput,
            ) -> Result<GenerateTextOutput, SeamError> {
                Ok(GenerateTextOutput {
                    text: "搞定了".to_string(),
                    usage: TokenUsage::default(),
                })
            }
            async fn run_tool_loop(
                &self,
                input: ToolLoopInput,
            ) -> Result<ToolLoopOutput, SeamError> {
                let ctx = crate::core::seams::ToolCallContext {
                    active_scope: input.active_scope.clone(),
                    channel_id: input.channel_id.clone(),
                    trigger_event_id: input.trigger_event_id.clone(),
                    source_event_ids: input.source_event_ids.clone(),
                    requester_id: input.requester_id.clone(),
                    effective_tier: input.effective_tier,
                    search_depth: input.search_depth,
                };
                let _ = input
                    .executor
                    .execute(
                        "schedule_reminder",
                        serde_json::json!({
                            "delay_seconds": 120,
                            "message": "秘密会议开始了"
                        }),
                        &ctx,
                        input.cancel.clone(),
                    )
                    .await
                    .map_err(SeamError::Llm)?;
                Ok(ToolLoopOutput {
                    text: r#"{"conclusion":"已为秘密会议设好提醒","exact_anchors":["120s"]}"#
                        .to_string(),
                    steps_used: 1,
                    tools_called: vec!["schedule_reminder".to_string()],
                    usage: TokenUsage::default(),
                    final_taint: martin_kernel::TaintFlags::CLEAN,
                    pending_approval: None,
                })
            }
        }

        let live_sources = Arc::new(Mutex::new(vec![
            "e-orig-p05".to_string(),
            "e-steer-p05".to_string(),
        ]));
        let worker = crate::cognition::worker::SlowWorker::new(
            fw.clone(),
            Arc::clone(&mem),
            Arc::new(ReminderInvokingLlm),
        );
        let req = crate::cognition::worker::SlowTaskInput {
            task_id: "task-p05".to_string(),
            scope: group.clone(),
            channel_id: "g-p05".to_string(),
            trigger_event_id: "e-orig-p05".to_string(),
            source_event_ids: vec!["e-orig-p05".to_string()], // static pre-steer snapshot!
            source_event_authors: vec![("e-orig-p05".to_string(), "u1".to_string())],
            requester_id: "u1".to_string(),
            effective_tier: TrustTier::Member,
            goal: "提醒我一下".to_string(),
            recent_dialogue: None,
            allowed_urls: Vec::new(),
            media: Vec::new(),
            is_artifact: false,
            complexity: crate::core::types::TaskComplexity::FastTool,
        };
        let _ = worker
            .execute_with_controller_and_sources(
                req,
                martin_agent::RunController::new(CancellationToken::new()),
                Some(live_sources),
            )
            .await?;

        // Now recall ONLY the steered message `e-steer-p05`!
        mem.tombstone_recall(&group, "e-steer-p05", "u1", TrustTier::Member, t0 + 500)?;
        let active_rems = mem.list_scheduled_reminders(&group)?;
        if !active_rems.is_empty() {
            ok = false;
            notes.push(format!(
                "recalling steered event failed to cancel scheduled reminder (remaining={})",
                active_rems.len()
            ));
        }
        let z3 = mem.load_zone3_transcript_turns(&group, 20, None)?;
        if z3.iter().any(|t| t.content.contains("秘密会议")) {
            ok = false;
            notes.push(
                "recalling steered event failed to redact worker_fold from Zone 3".to_string(),
            );
        }
    }

    // 3. (P0-6) HotReloader::reload() preserves attached programmatic allowlist when env unset
    {
        let dir = EvalTempDir::new()?;
        let fw = test_firewall();
        let mem = Arc::new(ScopedMemoryStore::open_in_memory(dir.path(), fw.clone())?);
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::new(ScriptedGateDecision::new("IGNORE", 0.9, 0.1))],
            Duration::from_secs(2),
        ));
        let engine = Arc::new(SocialEngine::new(
            fw,
            mem,
            router,
            Arc::new(crate::cognition::MockFastLlm),
            "Martin".to_string(),
        ));
        let reloader = crate::bootstrap::HotReloader::new(engine, None, dir.path(), "Martin");
        let allow_set: std::collections::HashSet<String> =
            ["group/telegram/-100123".to_string()].into_iter().collect();
        let allow_handle = Arc::new(std::sync::RwLock::new(Some(allow_set.clone())));
        reloader.attach_live_allow_scopes(Arc::clone(&allow_handle));
        let _ = reloader.reload()?;
        let after = allow_handle
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if std::env::var("JUST_MARTIN_ALLOW_SCOPES").is_err()
            && std::env::var("LIVE_ALLOW_SCOPES").is_err()
            && after != Some(allow_set)
        {
            ok = false;
            notes.push(format!(
                "HotReloader::reload() wiped programmatic allowlist: {after:?}"
            ));
        }
    }

    // 4. (P0-7) WebUI app.js renders history chronologically and matches `just-martin` / `bot_reply`
    let app_js = std::fs::read_to_string("src/webui/assets/app.js").unwrap_or_default();
    if app_js.contains("[...events].reverse()")
        || !app_js.contains("ev.actorId === \"just-martin\"")
    {
        ok = false;
        notes.push(
            "src/webui/assets/app.js WebChat history ordering or bot classification regressed"
                .to_string(),
        );
    }

    Ok(CognitiveBridgeCaseResult {
        id: "p0.r1_p0_blocker_regressions".to_string(),
        passed: ok,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cognitive_bridge_eval_suite_passes_all() {
        let summary = run_cognitive_bridge_eval().await.unwrap();
        assert_eq!(
            summary.passed,
            summary.total,
            "Phase 0 cognitive_bridge eval failed:\n{}",
            summary.format_report()
        );
    }
}
