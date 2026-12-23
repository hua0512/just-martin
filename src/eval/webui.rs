//! Deterministic offline evaluation suite for RFC-0004 Pillar 2:
//! Telemetry cost metering, daily budget shedding, isolated WAL read-only pool,
//! and embedded WebUI security (DNS rebinding 421, query `?token=` 400, Cookie auth,
//! CSRF 403, zero secret leak, interactive Gate labelling + `gate-fit`, and SSE `event_recalled`).

use crate::cognition::{RoleBackend, RoleLlmRouter, SocialEngine};
use crate::config::{BudgetExceededPolicy, ModelPricingConfig, TelemetryBudgetConfig};
use crate::core::seams::{
    GenerateTextInput, GenerateTextOutput, LlmSeam, SeamError, ToolLoopInput, ToolLoopOutput,
};
use crate::core::types::{
    ActiveScope, EventFrame, FourZonePrompt, InboundEvent, InboundEventKind, LlmTier, TokenUsage,
    TrustTier,
};
use crate::decision::{DecisionRouter, System0RulesProvider};
use crate::harness::firewall::ScopeFirewall;
use crate::memory::read_pool::WebReadPool;
#[cfg(feature = "webui")]
use crate::memory::store::GateDecisionRecord;
use crate::memory::store::ScopedMemoryStore;
use crate::telemetry::{CallAttribution, TelemetrySink, with_call_attribution};
use async_trait::async_trait;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

struct TempEvalDir(PathBuf);

impl TempEvalDir {
    fn create(prefix: &str) -> std::io::Result<Self> {
        let p = std::env::temp_dir().join(format!("just-martin-{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&p)?;
        Ok(Self(p))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempEvalDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug)]
pub struct WebUiEvalSummary {
    pub total: usize,
    pub passed: usize,
    pub failures: Vec<String>,
}

impl WebUiEvalSummary {
    pub fn format_report(&self) -> String {
        let mut s = format!(
            "WebUI & Telemetry Eval: {}/{} passed",
            self.passed, self.total
        );
        for f in &self.failures {
            s.push_str(&format!("\n  FAIL: {f}"));
        }
        s
    }
}

struct MeteredStubLlm {
    input_tokens: u32,
    cached_tokens: u32,
    output_tokens: u32,
}

#[async_trait]
impl LlmSeam for MeteredStubLlm {
    async fn generate_text(
        &self,
        _input: GenerateTextInput,
    ) -> Result<GenerateTextOutput, SeamError> {
        Ok(GenerateTextOutput {
            text: "测试回复".to_string(),
            usage: TokenUsage {
                input_tokens: self.input_tokens,
                cached_tokens: self.cached_tokens,
                output_tokens: self.output_tokens,
            },
        })
    }

    async fn run_tool_loop(&self, _input: ToolLoopInput) -> Result<ToolLoopOutput, SeamError> {
        Ok(ToolLoopOutput {
            text: "{\"conclusion\":\"ok\",\"exact_anchors\":[]}".to_string(),
            steps_used: 1,
            tools_called: Vec::new(),
            usage: TokenUsage {
                input_tokens: self.input_tokens,
                cached_tokens: self.cached_tokens,
                output_tokens: self.output_tokens,
            },
            final_taint: martin_kernel::TaintFlags::CLEAN,
            pending_approval: None,
        })
    }
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

pub async fn run_webui_eval() -> Result<WebUiEvalSummary, Box<dyn std::error::Error + Send + Sync>>
{
    let mut total = 0usize;
    let mut passed = 0usize;
    let mut failures = Vec::new();

    let mut check = |name: &str, ok: bool, detail: &str| {
        total += 1;
        if ok {
            passed += 1;
        } else {
            failures.push(format!("{name}: {detail}"));
        }
    };

    // -------------------------------------------------------------------------
    // Case 1: Telemetry tap, micro-USD pricing rollup & WAL WebReadPool isolation
    // -------------------------------------------------------------------------
    {
        let dir = TempEvalDir::create("telemetry-eval")?;
        let db_path = dir.path().join("telemetry-eval.db");
        let wiki_root = dir.path().join("wiki");
        let memory = Arc::new(ScopedMemoryStore::open(
            &db_path,
            &wiki_root,
            ScopeFirewall::default(),
        )?);
        let cancel = CancellationToken::new();
        let budget = TelemetryBudgetConfig {
            global_daily_usd: Some(0.10), // 100,000 micro-USD
            per_scope_daily_usd: Some(0.05),
            alert_cache_hit_floor_pct: 50.0,
            on_budget_exceeded: BudgetExceededPolicy::ShedBackgroundAndSlow,
            raw_log_retention_days: 30,
            rollup_retention_days: 365,
        };
        let sink = TelemetrySink::spawn(Arc::clone(&memory), budget, cancel.clone());
        let pricing = ModelPricingConfig {
            input_per_1m_usd: 1.0,
            cached_input_per_1m_usd: 0.1,
            cache_write_per_1m_usd: 0.0,
            output_per_1m_usd: 2.0,
        };
        let mut chains = HashMap::new();
        chains.insert(
            LlmTier::Fast,
            vec![
                RoleBackend::new(
                    "chat-fast",
                    "stub-fast",
                    Arc::new(MeteredStubLlm {
                        input_tokens: 100_000,
                        cached_tokens: 80_000,
                        output_tokens: 10_000,
                    }),
                )
                .with_pricing(Some(pricing)),
            ],
        );
        let router = RoleLlmRouter::new(chains);
        router.attach_telemetry(Arc::clone(&sink));

        // 20k uncached ($0.02) + 80k cached ($0.008) + 10k output ($0.02) = $0.048 = 48,000 micro-USD
        let attr = CallAttribution::new("run-1", "group/qq/1001", "voice_fast");
        with_call_attribution(
            attr,
            router.generate_text(GenerateTextInput {
                tier: LlmTier::Fast,
                prompt: FourZonePrompt {
                    static_prefix: "sys".into(),
                    low_freq_memory_block: String::new(),
                    transcript_turns: Vec::new(),
                    transient_tail: String::new(),
                },
                max_tokens: 128,
                media: Vec::new(),
                cancel: CancellationToken::new(),
            }),
        )
        .await?;
        sink.flush().await;

        let pool = WebReadPool::open(Arc::clone(&memory))?;
        let ov = pool.query_overview(now_epoch_ms(), 7)?;
        let cost_ok = ov.today_calls == 1
            && ov.today_cost_micro_usd == 48_000
            && (ov.today_cache_hit_pct - 80.0).abs() < 1e-6;
        check(
            "telemetry_rollup_micro_usd",
            cost_ok,
            &format!(
                "calls={} cost_micro={} hit={:.2}",
                ov.today_calls, ov.today_cost_micro_usd, ov.today_cache_hit_pct
            ),
        );

        // Verify isolated read-only pool rejects writes.
        let write_rejected = pool
            .with_readonly(|conn| {
                conn.execute("DELETE FROM llm_usage_log", [])?;
                Ok(())
            })
            .is_err();
        check(
            "read_pool_query_only_enforced",
            pool.has_dedicated_readonly_conns() && write_rejected,
            "WebReadPool failed to enforce PRAGMA query_only = ON",
        );

        // Trigger second call on same scope -> 96,000 micro-USD > per_scope 50,000 micro-USD!
        let attr2 = CallAttribution::new("run-2", "group/qq/1001", "voice_fast");
        with_call_attribution(
            attr2,
            router.generate_text(GenerateTextInput {
                tier: LlmTier::Fast,
                prompt: FourZonePrompt {
                    static_prefix: "sys".into(),
                    low_freq_memory_block: String::new(),
                    transcript_turns: Vec::new(),
                    transient_tail: String::new(),
                },
                max_tokens: 128,
                media: Vec::new(),
                cancel: CancellationToken::new(),
            }),
        )
        .await?;
        let shed_ok = sink.should_shed_purpose("group/qq/1001", "media_caption")
            && sink.should_shed_purpose("group/qq/1001", "sticker_curate")
            && sink.should_shed_purpose("group/qq/1001", "dreaming")
            && sink.should_shed_purpose("group/qq/1001", "proactive")
            && sink.should_shed_purpose("group/qq/1001", "slow_loop")
            && !sink.should_shed_purpose("group/qq/1001", "voice_fast")
            && !sink.should_shed_purpose("group/qq/1001", "vision_reply")
            && !sink.should_shed_purpose("group/qq/1001", "stage1_gate")
            && !sink.should_shed_purpose("group/qq/9999", "dreaming");
        check(
            "budget_shedding_preserves_primary_chat",
            shed_ok,
            "shedding policy did not match RFC-0004 Pillar 2 boundaries",
        );
        sink.flush().await;
        cancel.cancel();
    }

    // -------------------------------------------------------------------------
    // Case 2: Embedded WebUI Security, Cookie Auth, CSRF, Gate Fit & SSE Recall
    // -------------------------------------------------------------------------
    #[cfg(feature = "webui")]
    {
        use crate::api::{Harness, StorageMode};
        use crate::plugins::PersonaPlugin;
        use crate::webui::{WebConsolePlugin, WebUiConfig, WebUiServerHandle};
        use std::net::{IpAddr, Ipv4Addr, SocketAddr};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpStream;

        // 2a. Non-loopback bind guard
        let bad_remote = WebUiConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8787),
            token: Some("short-token".to_string()),
            allow_remote: false,
            ..WebUiConfig::default()
        };
        let short_remote = WebUiConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8787),
            token: Some("too-short-under-32".to_string()),
            allow_remote: true,
            ..WebUiConfig::default()
        };
        let ok_remote = WebUiConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8787),
            token: Some("0123456789abcdef0123456789abcdef".to_string()),
            allow_remote: true,
            ..WebUiConfig::default()
        };
        check(
            "webui_remote_bind_guard",
            bad_remote.validate_and_resolve_token().is_err()
                && short_remote.validate_and_resolve_token().is_err()
                && ok_remote.validate_and_resolve_token().is_ok(),
            "remote bind guard failed validation boundaries",
        );

        // 2b. Boot live embedded WebConsolePlugin on 127.0.0.1:0 with isolated on-disk DB & persona dir
        let dir = TempEvalDir::create("telemetry-eval")?;
        let db_path = dir.path().join("webui-eval.db");
        let mem_root = dir.path().join("memory");
        let persona_root = dir.path().join("persona");
        std::fs::create_dir_all(persona_root.join("styles"))?;
        std::fs::write(persona_root.join("soul.md"), "CORE_SOUL_IMMUTABLE_SENTINEL")?;
        std::fs::write(persona_root.join("protocol.md"), "CORE_PROTOCOL_READONLY")?;

        let secret_token = "eval-secret-token-never-leaked-0123456789abcdef";
        let webui_cfg = WebUiConfig {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            token: Some(secret_token.to_string()),
            allow_remote: false,
            extra_allowed_hosts: Vec::new(),
            allow_mutations: true,
            mode_label: "eval".to_string(),
            print_banner: false,
        };

        let harness = Harness::builder()
            .storage(StorageMode::Persistent {
                db_path,
                memory_root: mem_root,
                knowledge_root: None,
            })
            .offline_mock()
            .owners("qq", ["owner1"])
            .plugin(PersonaPlugin::from_dir(&persona_root))
            .plugin(WebConsolePlugin::new(webui_cfg))
            .build()
            .await?;

        let handle = harness
            .plugin_host()
            .service::<WebUiServerHandle>()
            .ok_or("missing WebUiServerHandle")?;
        let addr = handle.bound_addr;
        let base = handle.base_url();

        // Seed a scope message, gate decisions, and a scheduled reminder.
        let scope = ActiveScope::group("qq", "777").unwrap();
        let now = now_epoch_ms();
        let ev1 = InboundEvent {
            event_id: "ev-live-1".into(),
            seq: None,
            ts: now - 5_000,
            platform: "qq".into(),
            scope: scope.clone(),
            channel_id: "777".into(),
            actor_id: "u1".into(),
            actor_name: "Alice".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("hello from webui eval".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: Vec::new(),
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        harness.memory().append_inbound_event(&ev1, 0.5)?;
        let mut raw_probs_resp = HashMap::new();
        raw_probs_resp.insert("REPLY_FAST".to_string(), 0.72);
        raw_probs_resp.insert("IGNORE".to_string(), 0.28);
        let dec_id_1 = harness.memory().record_gate_decision(&GateDecisionRecord {
            ts: now - 4_000,
            scope_key: scope.to_key(),
            frame_id: "f1".into(),
            primary_event_id: "ev-live-1".into(),
            event_ids: vec!["ev-live-1".into()],
            provider: "test-provider".into(),
            model_action: "REPLY_FAST".into(),
            final_action: "REPLY_FAST".into(),
            model_prob: 0.72,
            entropy: 0.4,
            raw_probs: raw_probs_resp,
            gate_bias: 0.0,
            mentions_bot: false,
            degraded: None,
            latency_ms: 12,
            shadow: true,
            posture: "balanced".into(),
        })?;
        let mut raw_probs_ign = HashMap::new();
        raw_probs_ign.insert("REPLY_FAST".to_string(), 0.15);
        raw_probs_ign.insert("IGNORE".to_string(), 0.85);
        let dec_id_2 = harness.memory().record_gate_decision(&GateDecisionRecord {
            ts: now - 3_000,
            scope_key: scope.to_key(),
            frame_id: "f2".into(),
            primary_event_id: "ev-live-1".into(),
            event_ids: vec!["ev-live-1".into()],
            provider: "test-provider".into(),
            model_action: "IGNORE".into(),
            final_action: "IGNORE".into(),
            model_prob: 0.85,
            entropy: 0.3,
            raw_probs: raw_probs_ign,
            gate_bias: 0.0,
            mentions_bot: false,
            degraded: None,
            latency_ms: 14,
            shadow: true,
            posture: "balanced".into(),
        })?;
        harness.memory().schedule_reminder_atomic(
            "rem-eval-1",
            &scope,
            "777",
            "ev-live-1",
            "owner1",
            TrustTier::Owner,
            "喝水",
            now + 600_000,
            now,
            10,
            5,
        )?;
        // Seed a completed ('FOLDED') reminder and a room_tempo entry for P0-1 / P0-3 regression checks,
        // plus an active reminder triggered by `ev-live-1` that will be redacted when `ev-live-1` is recalled.
        harness.memory().save_room_tempo(
            &scope,
            &crate::core::types::TempoState {
                tag: crate::core::types::RoomTempoTag::Lively,
                level: crate::core::types::AffectLevel::clamped(2),
                updated_ts: now,
                updated_seq: 1,
            },
        )?;
        harness.memory().schedule_reminder_atomic(
            "rem-eval-folded",
            &scope,
            "777",
            "ev-other-keep",
            "owner1",
            TrustTier::Owner,
            "已完成的旧提醒",
            now - 10_000,
            now - 20_000,
            10,
            5,
        )?;
        let claimed_folded = harness
            .memory()
            .claim_due_reminders_for_platform(now, Some("qq"))?;
        if let Some(due) = claimed_folded
            .into_iter()
            .find(|r| r.task_id == "rem-eval-folded")
        {
            let _ = harness.memory().advance_or_finish_reminder_cas(
                &due.task_id,
                None,
                true,
                true,
                Some("done"),
                now,
            );
        }
        harness.memory().schedule_reminder_atomic(
            "rem-eval-recalled",
            &scope,
            "777",
            "ev-live-1",
            "u1",
            TrustTier::Member,
            "会被撤回的提醒",
            now + 900_000,
            now,
            10,
            5,
        )?;
        // Also seed a scope whose id contains `__` to verify splitn(3, "__") round-trip (P1-1).
        let dunder_scope = ActiveScope::group("qq", "my__room").unwrap();
        let ev_dunder = InboundEvent {
            event_id: "ev-dunder-1".into(),
            seq: None,
            ts: now - 1_000,
            platform: "qq".into(),
            scope: dunder_scope.clone(),
            channel_id: "my__room".into(),
            actor_id: "u1".into(),
            actor_name: "Alice".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Message,
            text: Some("dunder scope message".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: false,
            attachments: Vec::new(),
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        harness.memory().append_inbound_event(&ev_dunder, 0.3)?;

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;

        // 2c. DNS-rebinding Host header -> 421 Misdirected Request (raw TCP so Host is exact)
        let mut raw_sock = TcpStream::connect(addr).await?;
        raw_sock
            .write_all(
                b"GET /api/v1/read/health HTTP/1.1\r\nHost: evil.attacker.example:8787\r\nConnection: close\r\n\r\n",
            )
            .await?;
        let mut raw_resp = String::new();
        raw_sock.read_to_string(&mut raw_resp).await?;
        check(
            "webui_dns_rebinding_421",
            raw_resp.starts_with("HTTP/1.1 421"),
            &format!(
                "expected 421, got: {}",
                raw_resp.lines().next().unwrap_or("")
            ),
        );

        // 2d. Query ?token= rejected unconditionally with 400
        let qtok_ov = client
            .get(format!("{base}/api/v1/read/overview?token={secret_token}"))
            .send()
            .await?;
        let qtok_sse = client
            .get(format!("{base}/api/v1/read/stream?token={secret_token}"))
            .send()
            .await?;
        check(
            "webui_query_token_rejected_400",
            qtok_ov.status() == reqwest::StatusCode::BAD_REQUEST
                && qtok_sse.status() == reqwest::StatusCode::BAD_REQUEST,
            &format!("statuses: {}, {}", qtok_ov.status(), qtok_sse.status()),
        );

        // 2e. Unauthenticated overview -> 401; health -> 200
        let unauth_ov = client
            .get(format!("{base}/api/v1/read/overview"))
            .send()
            .await?;
        let health = client
            .get(format!("{base}/api/v1/read/health"))
            .send()
            .await?;
        check(
            "webui_unauth_blocked_and_health_open",
            unauth_ov.status() == reqwest::StatusCode::UNAUTHORIZED
                && health.status() == reqwest::StatusCode::OK,
            &format!("overview={} health={}", unauth_ov.status(), health.status()),
        );

        // 2f. Login mints HttpOnly; SameSite=Strict cookie
        let login = client
            .post(format!("{base}/api/v1/auth/login"))
            .json(&serde_json::json!({ "token": secret_token }))
            .send()
            .await?;
        let set_cookie = login
            .headers()
            .get("set-cookie")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let cookie_pair = set_cookie.split(';').next().unwrap_or("").to_string();
        let csp_ok = login.headers().contains_key("content-security-policy")
            && login
                .headers()
                .get("x-frame-options")
                .and_then(|v| v.to_str().ok())
                == Some("DENY");
        check(
            "webui_cookie_login_and_security_headers",
            login.status() == reqwest::StatusCode::OK
                && set_cookie.contains("HttpOnly")
                && set_cookie.contains("SameSite=Strict")
                && cookie_pair.starts_with("jm_session=")
                && csp_ok,
            &format!("status={} cookie={set_cookie}", login.status()),
        );

        // 2g. Authenticated /config/safe & /persona/readonly leak ZERO secrets and keep core read-only
        let cfg_resp = client
            .get(format!("{base}/api/v1/read/config/safe"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?;
        let cfg_text = cfg_resp.text().await?;
        let persona_resp = client
            .get(format!("{base}/api/v1/read/persona/readonly"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?;
        let persona_json: serde_json::Value = persona_resp.json().await?;
        check(
            "webui_zero_secret_leak_and_readonly_persona",
            !cfg_text.contains(secret_token)
                && cfg_text.contains("envStatus")
                && persona_json["coreReadOnly"] == serde_json::json!(true)
                && persona_json
                    .to_string()
                    .contains("CORE_SOUL_IMMUTABLE_SENTINEL"),
            "config leaked token or persona read-only snapshot missing",
        );

        // 2h. CSRF enforcement on admin mutations + interactive Gate labelling & gate-fit
        let no_csrf = client
            .post(format!("{base}/api/v1/admin/gate/label"))
            .header("Cookie", &cookie_pair)
            .json(&serde_json::json!({ "decisionId": dec_id_1, "label": "respond" }))
            .send()
            .await?;
        let bad_origin = client
            .post(format!("{base}/api/v1/admin/gate/label"))
            .header("Cookie", &cookie_pair)
            .header("X-Martin-CSRF", "1")
            .header("Origin", "https://evil.example")
            .json(&serde_json::json!({ "decisionId": dec_id_1, "label": "respond" }))
            .send()
            .await?;
        let ok_label_1 = client
            .post(format!("{base}/api/v1/admin/gate/label"))
            .header("Cookie", &cookie_pair)
            .header("X-Martin-CSRF", "1")
            .header("Origin", &base)
            .json(&serde_json::json!({ "decisionId": dec_id_1, "label": "respond" }))
            .send()
            .await?;
        let ok_label_2 = client
            .post(format!("{base}/api/v1/admin/gate/label"))
            .header("Cookie", &cookie_pair)
            .header("X-Martin-CSRF", "1")
            .header("Origin", &base)
            .json(&serde_json::json!({ "decisionId": dec_id_2, "label": "silent" }))
            .send()
            .await?;
        let rep_json: serde_json::Value = client
            .get(format!("{base}/api/v1/read/gate/report?min_labels=1"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?
            .json()
            .await?;
        let fit_ready = rep_json["report"]["labeled_respond"] == serde_json::json!(1)
            && rep_json["report"]["labeled_silent"] == serde_json::json!(1)
            && rep_json["recommendedPatch"]["modelQuirks"]["profiles"]["test-provider"]["calibration"]
                ["gate.action"]["method"]
                == serde_json::json!("platt")
            && rep_json["recommendedPatch"]["modelQuirks"]["profiles"]["test-provider"]["calibration"]
                ["gate.action"]["b"]
                == serde_json::json!(0.0)
            && rep_json["recommendedPatch"]["scopeMaskDefault"]["test-provider"]["gateBias"]
                .is_number();
        check(
            "webui_csrf_and_interactive_gate_fit",
            no_csrf.status() == reqwest::StatusCode::FORBIDDEN
                && bad_origin.status() == reqwest::StatusCode::FORBIDDEN
                && ok_label_1.status() == reqwest::StatusCode::OK
                && ok_label_2.status() == reqwest::StatusCode::OK
                && fit_ready,
            &format!(
                "no_csrf={} bad_origin={} l1={} l2={} fit={}",
                no_csrf.status(),
                bad_origin.status(),
                ok_label_1.status(),
                ok_label_2.status(),
                rep_json
            ),
        );

        // 2i. Scope mask path-traversal blocked + valid mask write leaves soul.md untouched + reminder cancel
        let trav = client
            .post(format!("{base}/api/v1/admin/scopes/..__soul/mask"))
            .header("Cookie", &cookie_pair)
            .header("X-Martin-CSRF", "1")
            .header("Origin", &base)
            .json(&serde_json::json!({ "maskJson": "{}" }))
            .send()
            .await?;
        let mask_ok = client
            .post(format!("{base}/api/v1/admin/scopes/group__qq__777/mask"))
            .header("Cookie", &cookie_pair)
            .header("X-Martin-CSRF", "1")
            .header("Origin", &base)
            .json(&serde_json::json!({ "maskJson": "{\"gateBias\": 0.25, \"timezone\": \"Asia/Shanghai\"}" }))
            .send()
            .await?;
        let rem_cancel = client
            .post(format!("{base}/api/v1/admin/reminders/rem-eval-1/cancel"))
            .header("Cookie", &cookie_pair)
            .header("X-Martin-CSRF", "1")
            .header("Origin", &base)
            .send()
            .await?;
        let soul_intact = std::fs::read_to_string(persona_root.join("soul.md"))?
            == "CORE_SOUL_IMMUTABLE_SENTINEL";
        let mask_exists = persona_root
            .join("masks")
            .join("group__qq__777.json")
            .exists();
        check(
            "webui_mask_sandbox_and_reminder_cancel",
            trav.status() == reqwest::StatusCode::BAD_REQUEST
                && mask_ok.status() == reqwest::StatusCode::OK
                && rem_cancel.status() == reqwest::StatusCode::OK
                && soul_intact
                && mask_exists,
            &format!(
                "trav={} mask_ok={} rem_cancel={} soul_intact={soul_intact} mask_exists={mask_exists}",
                trav.status(),
                mask_ok.status(),
                rem_cancel.status()
            ),
        );

        // 2i-b. Verify GET /api/v1/read/scopes succeeds (P0-1: room_tempo.tag) and `__` scope ID round-trips (P1-1)
        let scopes_resp = client
            .get(format!("{base}/api/v1/read/scopes"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?;
        let scopes_status = scopes_resp.status();
        let scopes_json: serde_json::Value = scopes_resp.json().await?;
        let has_777_tempo = scopes_json["scopes"].as_array().is_some_and(|arr| {
            arr.iter()
                .any(|s| s["scope"] == "group/qq/777" && s["tempoTag"] == "lively")
        });
        let dunder_resp = client
            .get(format!(
                "{base}/api/v1/read/scopes/group__qq__my__room/events"
            ))
            .header("Cookie", &cookie_pair)
            .send()
            .await?;
        let dunder_ok = dunder_resp.status() == reqwest::StatusCode::OK
            && dunder_resp
                .json::<serde_json::Value>()
                .await
                .is_ok_and(|j| j["scope"] == "group/qq/my__room");
        check(
            "webui_scopes_list_tempo_and_dunder_roundtrip",
            scopes_status == reqwest::StatusCode::OK && has_777_tempo && dunder_ok,
            &format!(
                "scopes_status={scopes_status} has_777_tempo={has_777_tempo} dunder_ok={dunder_ok} body={scopes_json}"
            ),
        );

        // 2i-c. Simulate an Edit on `ev-live-1` before Recall (P0-2 edit-then-recall privacy test)
        let edit_ts = now_epoch_ms();
        let edit_ev = InboundEvent {
            event_id: format!("edit-ev-live-1-{edit_ts}"),
            seq: None,
            ts: edit_ts,
            platform: "qq".into(),
            scope: scope.clone(),
            channel_id: "777".into(),
            actor_id: "u1".into(),
            actor_name: "Alice".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Edit,
            text: Some("SECRET_EDITED_PLAINTEXT_MUST_NOT_LEAK".into()),
            reply_to_event_id: None,
            target_event_id: Some("ev-live-1".into()),
            mentions_bot: false,
            attachments: Vec::new(),
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        harness.memory().apply_message_edit(
            &scope,
            "ev-live-1",
            "u1",
            "SECRET_EDITED_PLAINTEXT_MUST_NOT_LEAK",
        )?;
        harness.memory().append_inbound_event(&edit_ev, 0.1)?;

        // 2j. SSE live stream receives `event_recalled` immediately on authorized Recall
        let mut sse_resp = client
            .get(format!("{base}/api/v1/read/stream"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?;
        let sse_status_ok = sse_resp.status() == reqwest::StatusCode::OK;

        let engine_c = Arc::clone(harness.engine());
        let scope_c = scope.clone();
        let recall_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            let recall_ts = now_epoch_ms();
            let recall_ev = InboundEvent {
                event_id: "ev-recall-1".into(),
                seq: None,
                ts: recall_ts,
                platform: "qq".into(),
                scope: scope_c.clone(),
                channel_id: "777".into(),
                actor_id: "u1".into(),
                actor_name: "Alice".into(),
                trust_tier: TrustTier::Member,
                kind: InboundEventKind::Recall,
                text: None,
                reply_to_event_id: None,
                target_event_id: Some("ev-live-1".into()),
                mentions_bot: false,
                attachments: Vec::new(),
                reply_context: None,
                forward_context: None,
                media_group_id: None,
            };
            let recall_frame = EventFrame {
                frame_id: "f-recall".into(),
                platform: "qq".into(),
                scope: scope_c,
                channel_id: "777".into(),
                started_at: recall_ts,
                closed_at: recall_ts,
                events: vec![recall_ev],
            };
            let _ = engine_c
                .handle_frame(&recall_frame, None, true, CancellationToken::new())
                .await;
        });

        let mut sse_buf = String::new();
        let saw_recalled = tokio::time::timeout(Duration::from_secs(3), async {
            while let Some(chunk) = sse_resp.chunk().await.ok().flatten() {
                sse_buf.push_str(&String::from_utf8_lossy(&chunk));
                if sse_buf.contains("event_recalled") && sse_buf.contains("ev-live-1") {
                    return true;
                }
            }
            false
        })
        .await
        .unwrap_or(false);
        let _ = recall_task.await;

        // Also verify recalled event AND its prior 'edit' audit row are scrubbed from /events (P0-2)
        // AND GET /api/v1/read/reminders?history=true returns 'FOLDED' reminders while excluding '[REDACTED_BY_RECALL]' (P0-3)
        let evs_after: serde_json::Value = client
            .get(format!("{base}/api/v1/read/scopes/group__qq__777/events"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?
            .json()
            .await?;
        let evs_after_str = evs_after.to_string();
        let scrubbed_in_api = evs_after["events"]
            .as_array()
            .is_some_and(|arr| !arr.iter().any(|e| e["eventId"] == "ev-live-1"))
            && !evs_after_str.contains("SECRET_EDITED_PLAINTEXT_MUST_NOT_LEAK")
            && !evs_after_str.contains("hello from webui eval");
        // Verify the `'edit'` row in SQLite itself was also tombstoned by `tombstone_recall`
        let edit_row_still_live = {
            let pool_chk = WebReadPool::open(Arc::clone(harness.memory()))?;
            pool_chk.with_readonly(|conn| {
                let cnt: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM events
                     WHERE scope = 'group/qq/777' AND event_type = 'edit' AND recalled_at IS NULL",
                    [],
                    |r| r.get(0),
                )?;
                Ok(cnt)
            })?
        };
        let rem_hist_json: serde_json::Value = client
            .get(format!("{base}/api/v1/read/reminders?history=true"))
            .header("Cookie", &cookie_pair)
            .send()
            .await?
            .json()
            .await?;
        let rem_hist_str = rem_hist_json.to_string();
        let folded_shown = rem_hist_json["reminders"].as_array().is_some_and(|arr| {
            arr.iter()
                .any(|r| r["taskId"] == "rem-eval-folded" && r["status"] == "FOLDED")
        });
        let recalled_rem_hidden = !rem_hist_str.contains("rem-eval-recalled")
            && !rem_hist_str.contains("[REDACTED_BY_RECALL]");
        check(
            "webui_sse_event_recalled_edit_scrub_and_reminder_history",
            sse_status_ok
                && saw_recalled
                && scrubbed_in_api
                && edit_row_still_live == 0
                && folded_shown
                && recalled_rem_hidden,
            &format!(
                "sse_ok={sse_status_ok} saw_recalled={saw_recalled} scrubbed={scrubbed_in_api} edit_live={edit_row_still_live} folded={folded_shown} rec_hidden={recalled_rem_hidden} rem_hist={rem_hist_json}"
            ),
        );

        harness.shutdown().await;
    }

    // -------------------------------------------------------------------------
    // Case 3: SocialEngine budget shedding downgrades DELEGATE_TASK -> ReplyFast
    // -------------------------------------------------------------------------
    {
        let dir = TempEvalDir::create("telemetry-eval")?;
        let store = Arc::new(ScopedMemoryStore::open_in_memory(
            dir.path(),
            ScopeFirewall::default(),
        )?);
        let cancel = CancellationToken::new();
        let budget = TelemetryBudgetConfig {
            global_daily_usd: Some(0.0001), // 100 micro-USD cap
            per_scope_daily_usd: None,
            alert_cache_hit_floor_pct: 50.0,
            on_budget_exceeded: BudgetExceededPolicy::ShedBackgroundAndSlow,
            raw_log_retention_days: 30,
            rollup_retention_days: 365,
        };
        let sink = TelemetrySink::spawn(Arc::clone(&store), budget, cancel.clone());
        // Record 500 micro-USD spend to exceed cap immediately.
        sink.record(crate::telemetry::LlmUsageRecord {
            ts: now_epoch_ms(),
            day_utc: crate::telemetry::utc_day_bucket(now_epoch_ms()),
            run_id: "pre-spend".into(),
            scope: "group/qq/888".into(),
            call_purpose: "voice_fast".into(),
            role: "fast".into(),
            profile_id: "p".into(),
            model: "m".into(),
            input_tokens: 1000,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 100,
            cache_hit_pct: 0.0,
            latency_ms: 10,
            post_debounce_ms: None,
            gate_action: None,
            est_cost_micro_usd: 500,
            status: "ok".into(),
        });

        let dec = Arc::new(DecisionRouter::new(
            vec![Arc::new(System0RulesProvider::new())],
            Duration::from_millis(100),
        ));
        let engine = SocialEngine::new(
            ScopeFirewall::default(),
            Arc::clone(&store),
            dec,
            Arc::new(MeteredStubLlm {
                input_tokens: 50,
                cached_tokens: 40,
                output_tokens: 10,
            }),
            "Martin".to_string(),
        )
        .with_telemetry(Some(Arc::clone(&sink)));

        let dm = ActiveScope::private("local-sim", "owner").unwrap();
        let shed_ts = now_epoch_ms();
        let ev = InboundEvent {
            event_id: "ev-shed-1".into(),
            seq: None,
            ts: shed_ts,
            platform: "local-sim".into(),
            scope: dm.clone(),
            channel_id: "owner".into(),
            actor_id: "owner".into(),
            actor_name: "Owner".into(),
            trust_tier: TrustTier::Owner,
            kind: InboundEventKind::Message,
            text: Some("帮我搜索一下 Rust 最新版本".into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: true,
            attachments: Vec::new(),
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        };
        let shed_frame = EventFrame {
            frame_id: "f-shed".into(),
            platform: "local-sim".into(),
            scope: dm,
            channel_id: "owner".into(),
            started_at: shed_ts,
            closed_at: shed_ts,
            events: vec![ev],
        };
        let out = engine
            .handle_frame(&shed_frame, None, true, CancellationToken::new())
            .await?;
        check(
            "social_engine_budget_sheds_slow_to_reply_fast",
            out.gate_action == crate::core::types::GateAction::ReplyFast
                && out.pending_slow_task.is_none()
                && out.outbound.is_some(),
            &format!(
                "action={:?} has_pending={} has_outbound={}",
                out.gate_action,
                out.pending_slow_task.is_some(),
                out.outbound.is_some()
            ),
        );
        sink.flush().await;
        cancel.cancel();
    }

    Ok(WebUiEvalSummary {
        total,
        passed,
        failures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn webui_and_telemetry_eval_suite_passes_all() {
        let summary = run_webui_eval().await.unwrap();
        assert_eq!(summary.passed, summary.total, "{}", summary.format_report());
    }
}
