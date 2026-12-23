//! Messages nobody asked for just now: voiced workflow results, idle check-ins and follow-ups.

use super::wakeup::process_due_wakeup_jobs_once;
use super::*;
use crate::adapters::AdapterRegistry;
use crate::core::seams::{
    DecisionEvalInput, DecisionEvalOutput, DecisionSeam, GenerateTextInput, GenerateTextOutput,
    LlmSeam, ToolLoopInput, ToolLoopOutput,
};
use crate::core::types::{
    AffectLevel, AnswerStatus, DecisionAnswer, DecisionCapabilities, DecisionQuestion,
    FourZonePrompt, Locality, RoomTempoTag, TempoState, TokenUsage,
};
use crate::decision::DecisionRouter;
use crate::memory::dreaming::DreamingRunner;
use crate::memory::store::{FollowupPlan, NewFollowup, NewWakeupJob, WakeupJobKind, WakeupJobRow};
use crate::persona::PersonaRegistry;
use std::sync::atomic::{AtomicBool, Ordering};

const HOUR: i64 = 3_600_000;

/// `run_tool_loop` returns `findings`; `generate_text` returns `voice`.
#[derive(Default)]
struct ScriptedLlm {
    findings: Mutex<String>,
    voice: Mutex<String>,
    prompts: Mutex<Vec<FourZonePrompt>>,
}

#[async_trait]
impl LlmSeam for ScriptedLlm {
    async fn generate_text(
        &self,
        input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        self.prompts.lock().unwrap().push(input.prompt);
        Ok(GenerateTextOutput {
            text: self.voice.lock().unwrap().clone(),
            usage: TokenUsage::default(),
        })
    }

    async fn run_tool_loop(&self, _input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        Ok(ToolLoopOutput {
            text: self.findings.lock().unwrap().clone(),
            steps_used: 1,
            tools_called: Vec::new(),
            usage: TokenUsage::default(),
            final_taint: martin_kernel::TaintFlags::CLEAN,
            pending_approval: None,
        })
    }
}

/// Answers every choice with `probs`, every yes/no question with `probs["YES"]`, and records the
/// questions.
struct ScriptedStage1 {
    probs: Mutex<HashMap<String, f64>>,
    questions: Mutex<Vec<DecisionQuestion>>,
}

#[async_trait]
impl DecisionSeam for ScriptedStage1 {
    fn provider_id(&self) -> &str {
        "scripted-stage1"
    }
    fn capabilities(&self) -> &DecisionCapabilities {
        static CAPS: DecisionCapabilities = DecisionCapabilities {
            supports_native_batch: true,
            max_batch_questions: 16,
            supports_vision: false,
            supports_structured_input: true,
            locality: Locality::InProcess,
        };
        &CAPS
    }
    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError> {
        let probs = self.probs.lock().unwrap().clone();
        let answers = input
            .questions
            .iter()
            .map(|q| {
                let yes = probs.get("YES").copied().unwrap_or(0.0);
                let answer = match q {
                    DecisionQuestion::Predicate { .. } => DecisionAnswer::Predicate {
                        status: AnswerStatus::Ok,
                        raw_probability: yes,
                        calibrated_probability: yes,
                        unassigned_mass: None,
                    },
                    _ => DecisionAnswer::Choice {
                        status: AnswerStatus::Ok,
                        choice: "SILENT".into(),
                        raw_probabilities: probs.clone(),
                        calibrated_probabilities: probs.clone(),
                        entropy: 1.0,
                    },
                };
                (q.name().to_string(), answer)
            })
            .collect();
        self.questions.lock().unwrap().extend(input.questions);
        Ok(DecisionEvalOutput {
            answers,
            latency_ms: 1,
            provider_used: self.provider_id().into(),
            degraded_reason: None,
        })
    }
}

#[derive(Default)]
struct FlakyAdapter {
    offline: AtomicBool,
    sent: Mutex<Vec<(String, String)>>,
}

#[async_trait]
impl AdapterSeam for FlakyAdapter {
    fn platform(&self) -> &str {
        "test-sim"
    }
    async fn send(&self, action: OutboundAction) -> Result<Option<String>, SeamError> {
        if self.offline.load(Ordering::SeqCst) {
            return Err(SeamError::Adapter("offline".into()));
        }
        if let OutboundAction::Text { scope, text, .. } = action {
            self.sent.lock().unwrap().push((scope.to_key(), text));
        }
        Ok(Some(format!("sent-{}", uuid::Uuid::new_v4())))
    }
    fn parse_inbound(&self, _raw: serde_json::Value) -> Result<InboundEvent, SeamError> {
        Err(SeamError::Adapter("unused".into()))
    }
}

struct Rig {
    _dir: tempfile::TempDir,
    engine: Arc<SocialEngine>,
    store: Arc<ScopedMemoryStore>,
    llm: Arc<ScriptedLlm>,
    stage1: Arc<ScriptedStage1>,
    adapter: Arc<FlakyAdapter>,
}

impl Rig {
    /// A character called June, whose `persona.json` is `persona` and whose masks are `masks`.
    fn new(persona: &str, masks: &[(&str, &str)]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("masks")).unwrap();
        std::fs::write(dir.path().join("persona.json"), persona).unwrap();
        std::fs::write(dir.path().join("soul.md"), "You are {{name}}.").unwrap();
        for (name, body) in masks {
            std::fs::write(dir.path().join("masks").join(name), body).unwrap();
        }
        let fw = ScopeFirewall::default();
        let store = Arc::new(
            ScopedMemoryStore::open_in_memory(dir.path().join("wiki"), fw.clone()).unwrap(),
        );
        let llm = Arc::new(ScriptedLlm::default());
        let stage1 = Arc::new(ScriptedStage1 {
            probs: Mutex::new(HashMap::new()),
            questions: Mutex::new(Vec::new()),
        });
        let router = Arc::new(DecisionRouter::new(
            vec![Arc::clone(&stage1) as Arc<dyn DecisionSeam>],
            Duration::from_millis(500),
        ));
        let engine = Arc::new(
            SocialEngine::new(
                fw,
                Arc::clone(&store),
                router,
                Arc::clone(&llm) as Arc<dyn LlmSeam>,
                "persona".into(),
            )
            .with_persona(PersonaRegistry::load_from_dir(dir.path()).unwrap()),
        );
        Self {
            _dir: dir,
            engine,
            store,
            llm,
            stage1,
            adapter: Arc::new(FlakyAdapter::default()),
        }
    }

    fn say(&self, scope: &ActiveScope, id: &str, text: &str, ts: i64) {
        let event = InboundEvent {
            event_id: id.into(),
            seq: None,
            ts,
            platform: "test-sim".into(),
            scope: scope.clone(),
            channel_id: "c1".into(),
            actor_id: "u1".into(),
            actor_name: "Ann".into(),
            trust_tier: TrustTier::Member,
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
        self.store.append_inbound_event(&event, 0.8).unwrap();
    }

    fn workflow(&self, scope: &ActiveScope) -> WakeupJobRow {
        let job = NewWakeupJob {
            kind: WakeupJobKind::AgentWorkflow,
            scope: scope.to_key(),
            channel_id: "c1".into(),
            requester_id: "u1".into(),
            effective_tier: TrustTier::Trusted,
            schedule_kind: "cron".into(),
            cron_expr: Some("0 * * * *".into()),
            tz_spec: "UTC+00:00".into(),
            run_at: now_ms() - 1_000,
            payload_json: serde_json::json!({ "goal": "watch the release page" }).to_string(),
            source_event_ids: vec![],
            deliver_if_changed: true,
            max_fires: 10,
        };
        self.store.insert_wakeup_job(&job, now_ms()).unwrap()
    }

    /// Ann mentions a job interview, which was `hours_ago`; the follow-up is waiting.
    fn followup(&self, scope: &ActiveScope, hours_ago: i64) -> WakeupJobRow {
        let event_ts = now_ms() - hours_ago * HOUR;
        let source = format!("plan-{}", scope.id());
        self.say(scope, &source, "job interview later!", event_ts - 5 * HOUR);
        let new = NewFollowup {
            channel_id: "c1".into(),
            actor_id: "u1".into(),
            tier: TrustTier::Member,
            plan: FollowupPlan {
                person: "Ann".into(),
                summary: "job <interview>".into(),
                event_ts,
            },
            run_at: event_ts + HOUR,
            tz_spec: "UTC".into(),
            source_event_ids: vec![source],
        };
        assert!(self.store.schedule_followup(scope, &new, now_ms()).unwrap());
        self.store.list_pending_followups(scope).unwrap().remove(0)
    }

    /// Makes `job` due and runs the wakeup bus once.
    async fn fire(&self, job: &WakeupJobRow) {
        self.store
            .requeue_wakeup_job(&job.job_id, now_ms() - 500, now_ms())
            .unwrap();
        process_due_wakeup_jobs_once(
            &self.engine,
            &AdapterRegistry::with_adapter(Arc::clone(&self.adapter) as Arc<dyn AdapterSeam>),
            &Arc::new(Mutex::new(HashMap::new())),
            0,
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    }

    fn job(&self, id: &str) -> WakeupJobRow {
        self.store
            .list_wakeup_jobs(None, None, None, 50)
            .unwrap()
            .into_iter()
            .find(|j| j.job_id == id)
            .unwrap()
    }

    async fn poll_checkins(&self, cfg: &ProactiveConfig) {
        dispatch_proactive_checkins(
            &self.engine,
            &(Arc::clone(&self.adapter) as Arc<dyn AdapterSeam>),
            cfg,
            0,
            None,
            &Arc::new(Mutex::new(HashMap::new())),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    }

    fn take_sent(&self) -> Vec<(String, String)> {
        std::mem::take(&mut *self.adapter.sent.lock().unwrap())
    }

    fn set_probs(&self, probs: &[(&str, f64)]) {
        *self.stage1.probs.lock().unwrap() =
            probs.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    }
}

fn group(id: &str) -> ActiveScope {
    ActiveScope::group("test-sim", id).unwrap()
}

#[tokio::test]
async fn workflow_results_are_voiced_only_when_the_persona_asks_for_it() {
    const FINDINGS: &str = "Version 2.1 is out: https://example.com/r?a=1&b=2";
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" }, "initiativePolicy": { "voiceWorkflows": true } }"#,
        &[(
            "group__test-sim__plain.json",
            r#"{ "initiativePolicy": { "voiceWorkflows": false } }"#,
        )],
    );
    *rig.llm.findings.lock().unwrap() = FINDINGS.into();
    *rig.llm.voice.lock().unwrap() =
        "ooh 2.1 is out https://example.com/r?a=1&amp;b=2 <delegate>search more</delegate>".into();

    let plain = group("plain");
    rig.fire(&rig.workflow(&plain)).await;
    assert_eq!(rig.take_sent(), [(plain.to_key(), FINDINGS.to_string())]);
    assert!(rig.llm.prompts.lock().unwrap().is_empty());

    let voiced = group("voiced");
    rig.say(&voiced, "m1", "morning all", now_ms() - 60_000);
    rig.fire(&rig.workflow(&voiced)).await;
    assert_eq!(
        rig.take_sent(),
        [(
            voiced.to_key(),
            "ooh 2.1 is out https://example.com/r?a=1&b=2".to_string()
        )]
    );
    {
        // Everything new sits at the very end, so the cached prefix stays valid.
        let prompts = rig.llm.prompts.lock().unwrap();
        let persona = rig.engine.persona_snapshot();
        assert_eq!(prompts[0].static_prefix, persona.render_zone1(&voiced));
        assert!(prompts[0].transient_tail.contains("<workflow_findings"));
        assert!(!prompts[0].low_freq_memory_block.contains("2.1"));
    }

    // A voiced version that says nothing, or changes a link, falls back to the plain result.
    for bad in ["", "2.1 is out https://example.com/other"] {
        *rig.llm.voice.lock().unwrap() = bad.into();
        rig.fire(&rig.workflow(&voiced)).await;
        assert_eq!(rig.take_sent(), [(voiced.to_key(), FINDINGS.to_string())]);
    }
}

#[tokio::test]
async fn a_workflow_result_nobody_saw_is_sent_later() {
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" }, "initiativePolicy": { "voiceWorkflows": true } }"#,
        &[],
    );
    *rig.llm.findings.lock().unwrap() = "The price dropped to 40.".into();
    *rig.llm.voice.lock().unwrap() = "it's down to 40!".into();
    let scope = group("g1");
    let job = rig.workflow(&scope);

    // A failed send isn't remembered as delivered.
    rig.adapter.offline.store(true, Ordering::SeqCst);
    rig.fire(&job).await;
    assert_eq!(rig.job(&job.job_id).last_output_sha256, None);
    rig.adapter.offline.store(false, Ordering::SeqCst);

    // Neither is one that came up while the room was grieving.
    let tempo = |tag, level| TempoState {
        tag,
        level,
        updated_ts: now_ms(),
        updated_seq: 0,
    };
    rig.store
        .save_room_tempo(&scope, &tempo(RoomTempoTag::Somber, AffectLevel::THREE))
        .unwrap();
    let fires = rig.job(&job.job_id).fire_count;
    rig.fire(&job).await;
    let waiting = rig.job(&job.job_id);
    assert!(rig.take_sent().is_empty());
    assert_eq!(waiting.fire_count, fires, "waiting doesn't use up a run");
    assert!(waiting.run_at > now_ms() && waiting.run_at <= now_ms() + 30 * 60_000);

    rig.store
        .save_room_tempo(&scope, &tempo(RoomTempoTag::Neutral, AffectLevel::ZERO))
        .unwrap();
    rig.fire(&job).await;
    assert_eq!(rig.take_sent().len(), 1);
    assert!(rig.job(&job.job_id).last_output_sha256.is_some());

    // Now that it was seen, the same result stays quiet.
    rig.fire(&job).await;
    assert!(rig.take_sent().is_empty());
}

#[tokio::test]
async fn idle_checkins_follow_each_scopes_own_settings() {
    const ON: &str = r#"{ "initiativePolicy": { "proactive": { "enabled": true, "minIdleSecs": 3600, "quietStartHour": 0, "quietEndHour": 0 } } }"#;
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" } }"#,
        &[
            ("group__test-sim__on.json", ON),
            (
                "group__test-sim__no-modes.json",
                r#"{ "initiativePolicy": { "proactive": { "enabled": true, "modes": [], "minIdleSecs": 3600, "quietStartHour": 0, "quietEndHour": 0 } } }"#,
            ),
            (
                "group__test-sim__patient.json",
                r#"{ "initiativePolicy": { "proactive": { "enabled": true, "minIdleSecs": 86400, "quietStartHour": 0, "quietEndHour": 0 } } }"#,
            ),
        ],
    );
    *rig.llm.voice.lock().unwrap() = "so did the cake work out?".into();
    // No single reason to speak is likely, but speaking is.
    rig.set_probs(&[("SILENT", 0.2), ("FOLLOW_UP", 0.45), ("SPARK_TOPIC", 0.35)]);
    for id in ["off", "no-modes", "patient", "on"] {
        rig.say(
            &group(id),
            &format!("m-{id}"),
            "baking a cake",
            now_ms() - 2 * HOUR,
        );
    }

    // The runtime default is off and would also want six hours of silence.
    let cfg = ProactiveConfig::default();
    rig.poll_checkins(&cfg).await;
    assert_eq!(
        rig.take_sent(),
        [(
            group("on").to_key(),
            "so did the cake work out?".to_string()
        )]
    );
    rig.poll_checkins(&cfg).await;
    assert!(
        rig.take_sent().is_empty(),
        "one message until someone answers"
    );

    // The engine never calls this character by another name.
    let prompts = rig.llm.prompts.lock().unwrap();
    let asked = serde_json::to_string(&*rig.stage1.questions.lock().unwrap()).unwrap();
    assert!(asked.contains("June") && !asked.contains("Martin"));
    assert!(
        !asked.contains("SELF_SHARE"),
        "June has nothing of her own to share"
    );
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].transient_tail.contains("intent=\"FOLLOW_UP\""));
    for part in [&prompts[0].static_prefix, &prompts[0].transient_tail] {
        assert!(!part.contains("Martin"), "{part}");
    }
}

fn followup_mask(extra: &str) -> String {
    format!(
        r#"{{ "timezone": "UTC", "initiativePolicy": {{ "proactive": {{ "enabled": true, "modes": ["followup"], {extra} }} }} }}"#
    )
}
const ALWAYS_AWAKE: &str = r#""quietStartHour": 0, "quietEndHour": 0"#;

#[tokio::test]
async fn dreaming_schedules_followups_only_where_they_are_allowed() {
    let on = followup_mask(ALWAYS_AWAKE);
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" } }"#,
        &[
            ("group__test-sim__on.json", on.as_str()),
            (
                "group__test-sim__no-timezone.json",
                &on.replace(r#""timezone": "UTC","#, ""),
            ),
            (
                "group__test-sim__idle-only.json",
                &on.replace("followup", "idle_checkin"),
            ),
        ],
    );
    let written = now_ms() - HOUR;
    let event_ts = (now_ms() + 2 * HOUR) / 60_000 * 60_000;
    let at = jiff::Timestamp::from_millisecond(event_ts)
        .unwrap()
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
        .strftime("%Y-%m-%dT%H:%M")
        .to_string();
    let mut answers = Vec::new();
    for id in ["on", "no-timezone", "idle-only", "unset"] {
        let scope = group(id);
        rig.store
            .append_bot_reply_with_id(&scope, "c1", None, None, "any news?", written - 1)
            .unwrap();
        rig.say(
            &scope,
            &format!("m-{id}"),
            "interview at the bank soon!",
            written,
        );
        let lines = rig.store.load_chat_lines(&scope, 0, i64::MAX, 0, 10);
        let seq = lines.unwrap()[1].seq;
        answers.push(format!(
            r#"{{ "summary": "interview", "at": "{at}", "evidence_seqs": [{seq}] }}"#
        ));
    }
    *rig.llm.voice.lock().unwrap() = format!(r#"{{ "plans": [{}] }}"#, answers.join(", "));

    let out = DreamingRunner::new(
        Arc::clone(&rig.store),
        Arc::clone(&rig.llm) as Arc<dyn LlmSeam>,
    )
    .with_persona(Some(rig.engine.persona_snapshot()))
    .run_once(None, CancellationToken::new())
    .await
    .unwrap();
    assert_eq!(out.followups_scheduled, 1, "{:?}", out.scope_errors);
    let jobs = rig.store.list_pending_followups(&group("on")).unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].source_event_ids, ["m-on"]);
    let plan = jobs[0].followup_plan().unwrap();
    assert_eq!((plan.person.as_str(), plan.event_ts), ("Ann", event_ts));
    assert!((HOUR..5 * HOUR).contains(&(jobs[0].run_at - event_ts)));

    let prompts = rig.llm.prompts.lock().unwrap();
    let asked: Vec<_> = prompts
        .iter()
        .filter(|p| p.static_prefix.contains("the plans people mention"))
        .collect();
    assert_eq!(asked.len(), 1, "other scopes don't cost a model call");
    assert!(
        asked[0].transcript_turns[0]
            .content
            .contains("June: any news?")
    );
    assert!(!format!("{asked:?}").contains("Martin"));
}

#[tokio::test]
async fn a_followup_asks_once_and_only_when_welcome() {
    let on = followup_mask(ALWAYS_AWAKE);
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" } }"#,
        &[
            ("group__test-sim__ask.json", on.as_str()),
            ("group__test-sim__told.json", on.as_str()),
            ("group__test-sim__stale.json", on.as_str()),
            ("group__test-sim__recalled.json", on.as_str()),
            (
                "group__test-sim__off.json",
                &on.replace("followup", "idle_checkin"),
            ),
        ],
    );
    *rig.llm.voice.lock().unwrap() = "ann! how was the interview?".into();
    rig.set_probs(&[("YES", 0.8)]);

    let ask = group("ask");
    let job = rig.followup(&ask, 2);
    // A failed send is tried again.
    rig.adapter.offline.store(true, Ordering::SeqCst);
    rig.fire(&job).await;
    rig.adapter.offline.store(false, Ordering::SeqCst);
    assert_eq!(rig.job(&job.job_id).status, "SCHEDULED");
    rig.fire(&job).await;
    assert_eq!(
        rig.take_sent(),
        [(ask.to_key(), "ann! how was the interview?".to_string())]
    );
    assert_eq!(rig.job(&job.job_id).status, "COMPLETED");
    rig.fire(&job).await;
    assert!(rig.take_sent().is_empty(), "asked once");
    {
        let prompts = rig.llm.prompts.lock().unwrap();
        let last = prompts.last().unwrap();
        assert_eq!(
            last.static_prefix,
            rig.engine.persona_snapshot().render_zone1(&ask)
        );
        assert!(
            last.transient_tail
                .contains(r#"mode="followup" person="Ann" plan="job &lt;interview&gt;""#)
        );
        let question = serde_json::to_string(&rig.stage1.questions.lock().unwrap()[0]).unwrap();
        assert!(question.contains("June") && !question.contains("Martin"));
    }

    // Everything here ends the follow-up for good without a word.
    let stale = rig.followup(&group("stale"), 25);
    let off = rig.followup(&group("off"), 2);
    let recalled = rig.followup(&group("recalled"), 2);
    rig.store
        .tombstone_recall(
            &group("recalled"),
            "plan-recalled",
            "u1",
            TrustTier::Member,
            now_ms(),
        )
        .unwrap();
    for job in [&stale, &off, &recalled] {
        rig.fire(job).await;
    }
    rig.set_probs(&[("YES", 0.5)]);
    let told = rig.followup(&group("told"), 2);
    rig.fire(&told).await;
    for job in [&stale, &off, &recalled, &told] {
        assert_eq!(rig.job(&job.job_id).status, "CANCELLED", "{}", job.scope);
    }
    assert_eq!(rig.job(&recalled.job_id).payload_json, "{}");
    assert!(rig.take_sent().is_empty());
}

#[tokio::test]
async fn a_followup_waits_for_a_better_moment() {
    let hour = (now_ms() / HOUR % 24) as u8;
    let asleep = followup_mask(&format!(
        r#""quietStartHour": {hour}, "quietEndHour": {}"#,
        (hour + 3) % 24
    ));
    let on = followup_mask(ALWAYS_AWAKE);
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" } }"#,
        &[
            ("group__test-sim__asleep.json", asleep.as_str()),
            ("group__test-sim__talking.json", on.as_str()),
        ],
    );
    *rig.llm.voice.lock().unwrap() = "how did it go?".into();
    rig.set_probs(&[("YES", 0.9)]);

    let asleep = rig.followup(&group("asleep"), 2);
    rig.fire(&asleep).await;
    let waiting = rig.job(&asleep.job_id);
    assert_eq!(waiting.status, "SCHEDULED");
    // The idle poller only skips a tick for its own kind of job.
    let ticks = rig
        .store
        .list_wakeup_jobs(None, Some(WakeupJobKind::ProactiveCheckin), None, 10);
    assert!(ticks.unwrap().is_empty());
    assert!((HOUR..4 * HOUR).contains(&(waiting.run_at - now_ms())));

    // The bot said something a minute ago.
    let talking = rig.followup(&group("talking"), 2);
    rig.store
        .append_bot_reply_with_id(
            &group("talking"),
            "c1",
            None,
            None,
            "lol",
            now_ms() - 60_000,
        )
        .unwrap();
    rig.fire(&talking).await;
    assert_eq!(rig.job(&talking.job_id).status, "SCHEDULED");
    assert!(rig.job(&talking.job_id).run_at > now_ms());
    assert!(rig.take_sent().is_empty());
    assert!(rig.stage1.questions.lock().unwrap().is_empty());
}

#[tokio::test]
async fn quiet_low_salience_chats_still_extract_plans_and_self_claims_once() {
    let on = followup_mask(ALWAYS_AWAKE);
    let rig = Rig::new(
        r#"{ "identity": { "name": "June" }, "selfMemory": { "enabled": true } }"#,
        &[("private__test-sim__quiet_dm.json", on.as_str())],
    );
    let dm = ActiveScope::private("test-sim", "quiet_dm").unwrap();
    let written = now_ms() - HOUR;
    let event_ts = (now_ms() + 3 * HOUR) / 60_000 * 60_000;
    let at = jiff::Timestamp::from_millisecond(event_ts)
        .unwrap()
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
        .strftime("%Y-%m-%dT%H:%M")
        .to_string();

    // Only 1 low-salience (0.1) user message + 1 bot reply — well below the 12-message
    // unflagged backlog and 0.5 salience threshold for Pass 1/2.
    rig.store
        .append_inbound_event(
            &InboundEvent {
                event_id: "dm-low-1".into(),
                seq: None,
                ts: written,
                platform: "test-sim".into(),
                scope: dm.clone(),
                channel_id: "c-dm".into(),
                actor_id: "u1".into(),
                actor_name: "Ann".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Message,
                text: Some("interview tomorrow at 3pm, wish me luck".into()),
                reply_to_event_id: None,
                target_event_id: None,
                mentions_bot: true,
                attachments: vec![],
                reply_context: None,
                forward_context: None,
                media_group_id: None,
            },
            0.1,
        )
        .unwrap();
    let bot_seq = rig
        .store
        .append_bot_reply_with_id(
            &dm,
            "c-dm",
            Some("dm-low-1"),
            Some("b-low-1"),
            "good luck! i always get nervous before interviews too, my cat helps",
            written + 1000,
        )
        .unwrap();
    let lines = rig.store.load_chat_lines(&dm, 0, i64::MAX, 0, 10).unwrap();
    let user_seq = lines[0].seq;
    *rig.llm.voice.lock().unwrap() = format!(
        r#"{{ "claims": [{{ "claim": "has a cat", "evidence_seq": {bot_seq} }}], "plans": [{{ "summary": "interview", "at": "{at}", "evidence_seqs": [{user_seq}] }}] }}"#
    );

    let runner = DreamingRunner::new(
        Arc::clone(&rig.store),
        Arc::clone(&rig.llm) as Arc<dyn LlmSeam>,
    )
    .with_persona(Some(rig.engine.persona_snapshot()));

    let first = runner
        .run_once(None, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(first.followups_scheduled, 1, "{:?}", first.scope_errors);
    assert_eq!(first.self_claims_stored, 1, "{:?}", first.scope_errors);
    assert_eq!(rig.store.list_pending_followups(&dm).unwrap().len(), 1);
    assert_eq!(rig.store.list_self_claims(&dm, None).unwrap().len(), 1);
    // Pass 1/2 dream cursor must NOT have advanced prematurely on this quiet low-salience chat.
    assert_eq!(rig.store.get_dream_cursor(&dm).unwrap(), 0);
    assert_eq!(
        rig.store.get_continuity_cursors(&dm).unwrap(),
        (bot_seq, bot_seq)
    );
    let calls_after_first = rig.llm.prompts.lock().unwrap().len();
    assert_eq!(calls_after_first, 2);

    // Running Dreaming again with no new messages must make 0 additional LLM calls.
    let second = runner
        .run_once(None, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(second.followups_scheduled, 0);
    assert_eq!(second.self_claims_stored, 0);
    assert_eq!(rig.llm.prompts.lock().unwrap().len(), calls_after_first);
}
