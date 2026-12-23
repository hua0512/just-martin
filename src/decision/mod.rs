use crate::config::{CalibrationEntry, CircuitBreakerConfig};
use crate::core::seams::{
    DecisionEvalInput, DecisionEvalOutput, DecisionSeam, DegradedReason, LogitBias, SeamError,
};
use crate::core::types::{
    AnswerStatus, DecisionAnswer, DecisionCapabilities, DecisionQuestion, Locality,
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Log-Odds modulation: `sigma(logit(p) + delta)`, strictly bounded in `(0, 1)`.
pub fn apply_log_odds_bias(prob: f64, delta_logit: f64) -> f64 {
    let p = prob.clamp(1e-6, 1.0 - 1e-6);
    let logit = (p / (1.0 - p)).ln() + delta_logit;
    1.0 / (1.0 + (-logit).exp())
}

/// Platt scaling calibration: `sigma(a * logit(p) + b)`.
pub fn platt_calibrate(raw_prob: f64, a: f64, b: f64) -> f64 {
    let p = raw_prob.clamp(1e-6, 1.0 - 1e-6);
    let logit = (p / (1.0 - p)).ln();
    let scaled = a * logit + b;
    1.0 / (1.0 + (-scaled).exp())
}

/// Normalized Shannon entropy in `[0, 1]`.
pub fn normalized_entropy(probs: &HashMap<String, f64>) -> f64 {
    let k = probs.len();
    if k <= 1 {
        return 0.0;
    }
    let h: f64 = probs
        .values()
        .filter(|&&p| p > 1e-12)
        .map(|&p| -p * p.ln())
        .sum();
    (h / (k as f64).ln()).clamp(0.0, 1.0)
}

fn question_calibration_key(q: &DecisionQuestion) -> Option<&str> {
    match q {
        DecisionQuestion::Predicate {
            calibration_key, ..
        }
        | DecisionQuestion::Choice {
            calibration_key, ..
        }
        | DecisionQuestion::Score {
            calibration_key, ..
        } => calibration_key.as_deref(),
    }
}

fn resolve_platt(
    q: Option<&DecisionQuestion>,
    per_key_cal: &HashMap<String, CalibrationEntry>,
    default_a: f64,
    default_b: f64,
) -> (f64, f64) {
    if let Some(key) = q.and_then(question_calibration_key)
        && let Some(entry) = per_key_cal.get(key)
    {
        return (entry.a, entry.b);
    }
    (default_a, default_b)
}

/// Uniform post-processor applying per-question Platt calibration, missing-distribution backfill,
/// and LogitBias (`Scalar` + `PerOption`) consistently across ALL System 1 providers.
///
/// For `Choice` questions with `LogitBias::Scalar(delta)`:
/// inversely modulates `"IGNORE"` via `apply_log_odds_bias(p_ignore, -delta)` so positive social
/// bias boosts ALL engagement actions (`REPLY_FAST`, `DELEGATE_TASK`, `DELEGATE_ARTIFACT`, `REACT_EMOJI`)
/// proportionally without suppressing slow-brain delegation, and negative fatigue bias raises `"IGNORE"` cleanly.
pub fn calibrate_and_apply_biases(
    questions: &[DecisionQuestion],
    answers: &mut HashMap<String, DecisionAnswer>,
    biases: &HashMap<String, LogitBias>,
    default_platt_a: f64,
    default_platt_b: f64,
    per_key_cal: &HashMap<String, CalibrationEntry>,
) {
    let q_map: HashMap<&str, &DecisionQuestion> = questions.iter().map(|q| (q.name(), q)).collect();

    for (name, ans) in answers.iter_mut() {
        let q = q_map.get(name.as_str()).copied();
        let (pa, pb) = resolve_platt(q, per_key_cal, default_platt_a, default_platt_b);
        let bias = biases.get(name);
        match ans {
            DecisionAnswer::Predicate {
                status,
                raw_probability,
                calibrated_probability,
                ..
            } if *status == AnswerStatus::Ok => {
                let mut p = platt_calibrate(*raw_probability, pa, pb);
                if let Some(LogitBias::Scalar(delta)) = bias {
                    p = apply_log_odds_bias(p, *delta);
                }
                *calibrated_probability = p;
            }
            DecisionAnswer::Choice {
                status,
                choice,
                raw_probabilities,
                calibrated_probabilities,
                entropy,
            } if *status == AnswerStatus::Ok => {
                // Backfill fallback distribution if a cloud provider omitted optional `probabilities`
                if raw_probabilities.is_empty() {
                    if let Some(DecisionQuestion::Choice { options, .. }) = q
                        && !options.is_empty()
                    {
                        let other_share = if options.len() > 1 {
                            0.15 / ((options.len() - 1) as f64)
                        } else {
                            0.0
                        };
                        for opt in options {
                            raw_probabilities.insert(
                                opt.clone(),
                                if opt == choice { 0.85 } else { other_share },
                            );
                        }
                    } else {
                        raw_probabilities.insert(choice.clone(), 0.85);
                    }
                }

                let mut cal: HashMap<String, f64> = raw_probabilities
                    .iter()
                    .map(|(k, &v)| (k.clone(), platt_calibrate(v, pa, pb)))
                    .collect();

                if let Some(b) = bias {
                    match b {
                        LogitBias::Scalar(delta) => {
                            // Modulate IGNORE inversely so engagement & delegation actions scale symmetrically
                            if let Some(p_ignore) = cal.get_mut("IGNORE") {
                                *p_ignore = apply_log_odds_bias(*p_ignore, -*delta);
                            }
                        }
                        LogitBias::PerOption(map) => {
                            for (opt, &delta) in map {
                                if let Some(p) = cal.get_mut(opt) {
                                    *p = apply_log_odds_bias(*p, delta);
                                }
                            }
                        }
                    }
                }

                let sum: f64 = cal.values().sum::<f64>().max(1e-9);
                for v in cal.values_mut() {
                    *v /= sum;
                }
                if let Some((best_k, _)) = cal.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
                    *choice = best_k.clone();
                }
                *entropy = normalized_entropy(&cal);
                *calibrated_probabilities = cal;
            }
            _ => {}
        }
    }
}

/// 0ms Deterministic System 0 Fallback Provider (always available, zero network cost).
pub struct System0RulesProvider {
    caps: DecisionCapabilities,
}

impl Default for System0RulesProvider {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared EN/ZH bilingual memory-intent heuristic used by `System0RulesProvider` and as a fallback
/// when `LlmAsJev`'s auxiliary `use_memory` predicate degrades (e.g. single-question timeout or
/// high `unassigned_mass`), so colloquial recall questions don't silently lock out Stage A/B recall.
pub fn has_memory_recall_intent(text: &str) -> bool {
    const ZH_PATTERNS: &[&str] = &[
        "记得",
        "印象",
        "上次",
        "之前",
        "以前",
        "那次",
        "刚才",
        "来着",
        "谁是",
        "过敏",
        "忌口",
        "喜欢",
        "讨厌",
        "约定",
        "约好",
        "哪家",
        "叫啥",
        "叫什么",
        "还记",
        "忘了",
        "提过",
        "说过",
        "聊过",
        "发过",
        "换工作",
        "辞职",
        "住哪",
        "住在",
        "搬去",
        "搬到",
        "定居",
        "在哪工作",
        "做什么工作",
        "宠物",
        "生日",
        "曾经",
        "原来",
    ];
    if ZH_PATTERNS.iter().any(|p| text.contains(p)) {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    const EN_PATTERNS: &[&str] = &[
        "remember",
        "recall",
        "last time",
        "earlier",
        "before",
        "allergic",
        "allergy",
        "favorite",
        "favourite",
        "promised",
        "used to",
        "previously",
        "formerly",
        "where does",
        "where is",
        "live in",
        "lives in",
        "moved to",
        "works at",
        "birthday",
        "who is",
        "what did i",
        "what did we",
    ];
    EN_PATTERNS.iter().any(|p| lower.contains(p))
}

/// Deterministic bilingual Stage 1 temporal window fallback (`current | recent_24h | recent_7d | historical`).
pub fn detect_temporal_scope(text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    const HISTORICAL_ZH: &[&str] = &[
        "去年",
        "前年",
        "以前",
        "曾经",
        "原来",
        "最早",
        "历史",
        "以前住",
        "之前住",
        "搬家前",
        "过去",
    ];
    const HISTORICAL_EN: &[&str] = &[
        "last year",
        "used to",
        "previously",
        "formerly",
        "historically",
        "back in",
        "before moving",
        "in 202",
        "years ago",
        "months ago",
    ];
    if HISTORICAL_ZH.iter().any(|p| text.contains(p))
        || HISTORICAL_EN.iter().any(|p| lower.contains(p))
    {
        return "historical";
    }
    const RECENT_24H_ZH: &[&str] = &["今天", "昨天", "昨晚", "刚才", "刚刚", "今早", "今晚"];
    const RECENT_24H_EN: &[&str] = &["today", "yesterday", "last night", "this morning", "24h"];
    if RECENT_24H_ZH.iter().any(|p| text.contains(p))
        || RECENT_24H_EN.iter().any(|p| lower.contains(p))
    {
        return "recent_24h";
    }
    const RECENT_7D_ZH: &[&str] = &["这周", "上周", "最近几天", "这几天", "本周", "前几天"];
    const RECENT_7D_EN: &[&str] = &[
        "this week",
        "last week",
        "past week",
        "past few days",
        "recent days",
        "7d",
    ];
    if RECENT_7D_ZH.iter().any(|p| text.contains(p))
        || RECENT_7D_EN.iter().any(|p| lower.contains(p))
    {
        return "recent_7d";
    }
    "current"
}

impl System0RulesProvider {
    pub fn new() -> Self {
        Self {
            caps: DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 64,
                supports_vision: false,
                supports_structured_input: true,
                locality: Locality::InProcess,
            },
        }
    }
}

#[async_trait]
impl DecisionSeam for System0RulesProvider {
    fn provider_id(&self) -> &str {
        "decision-system0-rules"
    }

    fn capabilities(&self) -> &DecisionCapabilities {
        &self.caps
    }

    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError> {
        let start = Instant::now();
        let is_private = input.context.scope.is_private();
        let all_auto_forward = !input.context.untrusted_events.is_empty()
            && input
                .context
                .untrusted_events
                .iter()
                .all(|e| e.is_automatic_forward);
        let any_mention_or_reply = input
            .context
            .untrusted_events
            .iter()
            .any(|e| !e.is_automatic_forward && (e.mentions_bot || e.reply_to_bot));
        let joined_text: String = input
            .context
            .untrusted_events
            .iter()
            .filter(|e| !e.is_automatic_forward)
            .filter_map(|e| e.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ");

        let joined_lower = joined_text.to_ascii_lowercase();
        let is_explicit_remember = joined_lower.contains("remember")
            || joined_lower.contains("don't forget")
            || joined_lower.contains("remind me")
            || joined_lower.contains("allergic")
            || joined_text.contains("记住")
            || joined_text.contains("别忘了")
            || joined_text.contains("提醒我")
            || joined_text.contains("过敏");
        let is_grief = joined_lower.contains("passed away")
            || joined_lower.contains("funeral")
            || joined_lower.contains("laid off")
            || joined_lower.contains("broke up")
            || joined_text.contains("走了")
            || joined_text.contains("去世")
            || joined_text.contains("裁员")
            || joined_text.contains("分手");

        let mut answers = HashMap::new();
        for q in &input.questions {
            let ans = match q {
                DecisionQuestion::Choice { name, options, .. } => {
                    let mut probs: HashMap<String, f64> =
                        options.iter().map(|o| (o.clone(), 0.05)).collect();
                    let chosen = if name == "gate_action" {
                        // System 0 fallback is Fail-Closed on DELEGATE_TASK / DELEGATE_ARTIFACT
                        // and strictly ignores automatic channel forwards in discussion groups.
                        if all_auto_forward && !is_private {
                            "IGNORE"
                        } else if is_private || any_mention_or_reply || is_grief {
                            "REPLY_FAST"
                        } else {
                            "IGNORE"
                        }
                    } else if name == "tempo_delta" || name == "stance_delta" {
                        if is_grief { "somber" } else { "neutral" }
                    } else if name == "delivery_recheck" {
                        let room_somber = input
                            .context
                            .trusted_meta
                            .get("room_tempo")
                            .and_then(|v| v.as_str())
                            == Some("somber");
                        if room_somber || is_grief {
                            "CANCEL_STALE"
                        } else {
                            "SEND_AS_IS"
                        }
                    } else if name == "temporal_scope" {
                        detect_temporal_scope(&joined_text)
                    } else {
                        options.first().map(String::as_str).unwrap_or("IGNORE")
                    };
                    if let Some(v) = probs.get_mut(chosen) {
                        *v = 0.85;
                    }
                    let sum: f64 = probs.values().sum::<f64>().max(1e-9);
                    for v in probs.values_mut() {
                        *v /= sum;
                    }
                    let ent = normalized_entropy(&probs);
                    DecisionAnswer::Choice {
                        status: AnswerStatus::Ok,
                        choice: chosen.to_string(),
                        raw_probabilities: probs.clone(),
                        calibrated_probabilities: probs,
                        entropy: ent,
                    }
                }
                DecisionQuestion::Predicate { name, .. } => {
                    let p = match name.as_str() {
                        "inspect_vision" => 0.0, // Fail-Closed
                        "use_memory" => {
                            if has_memory_recall_intent(&joined_text) {
                                0.85
                            } else {
                                0.2
                            }
                        }
                        "is_urgent_or_task"
                            if joined_lower.contains("look up")
                                || joined_lower.contains("stack trace")
                                || joined_lower.contains("debug")
                                || joined_lower.contains("write code")
                                || joined_text.contains("帮我查")
                                || joined_text.contains("报错")
                                || joined_text.contains("写段代码") =>
                        {
                            0.8
                        }
                        _ => 0.1,
                    };
                    DecisionAnswer::Predicate {
                        status: AnswerStatus::Ok,
                        raw_probability: p,
                        calibrated_probability: p,
                        unassigned_mass: None,
                    }
                }
                DecisionQuestion::Score { name, levels, .. } => {
                    let score = if name == "salience" {
                        if is_explicit_remember {
                            1.0
                        } else if is_grief {
                            0.9
                        } else if any_mention_or_reply || is_private {
                            0.5
                        } else {
                            0.1
                        }
                    } else {
                        levels.first().map(|l| l.value).unwrap_or(0.0)
                    };
                    DecisionAnswer::Score {
                        status: AnswerStatus::Ok,
                        score,
                        level_probabilities: HashMap::new(),
                    }
                }
            };
            answers.insert(q.name().to_string(), ans);
        }

        calibrate_and_apply_biases(
            &input.questions,
            &mut answers,
            &input.logit_biases,
            1.0,
            0.0,
            &HashMap::new(),
        );

        Ok(DecisionEvalOutput {
            answers,
            latency_ms: start.elapsed().as_millis() as u64,
            provider_used: self.provider_id().to_string(),
            degraded_reason: None,
        })
    }
}

/// OpenAI Decisions API (`POST /v1/decisions`, powered by `gpt-6-luna`).
pub struct OpenAiDecisionsProvider {
    profile_id: String,
    client: reqwest::Client,
    endpoint: String,
    api_key: String,
    model: String,
    platt_a: f64,
    platt_b: f64,
    calibration: HashMap<String, CalibrationEntry>,
    caps: DecisionCapabilities,
}

impl OpenAiDecisionsProvider {
    pub fn new(
        endpoint: String,
        api_key: String,
        model: String,
        platt_a: f64,
        platt_b: f64,
    ) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            profile_id: "decision-openai-luna".to_string(),
            client,
            endpoint,
            api_key,
            model,
            platt_a,
            platt_b,
            calibration: HashMap::new(),
            caps: DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 400,
                supports_vision: true,
                supports_structured_input: true,
                locality: Locality::Cloud,
            },
        }
    }

    pub fn with_profile_id(mut self, id: impl Into<String>) -> Self {
        self.profile_id = id.into();
        self
    }

    pub fn with_calibration(mut self, calibration: HashMap<String, CalibrationEntry>) -> Self {
        self.calibration = calibration;
        self
    }
}

#[derive(Serialize)]
struct OpenAiDecisionRequest {
    model: String,
    input: serde_json::Value,
    questions: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct OpenAiDecisionResponse {
    #[serde(default)]
    answers: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    decisions: Option<Vec<serde_json::Value>>,
}

/// Parses verified inline `data:image/{png,jpeg,webp};base64,<b64>` URIs for SystemOne `images`.
fn parse_inline_decision_image(uri: &str) -> Option<(&'static str, &str)> {
    let (header, b64) = uri.trim().split_once(',')?;
    let b64 = b64.trim();
    if b64.is_empty() {
        return None;
    }
    let media_type = match header.to_ascii_lowercase().as_str() {
        "data:image/png;base64" => "image/png",
        "data:image/jpeg;base64" | "data:image/jpg;base64" => "image/jpeg",
        "data:image/webp;base64" => "image/webp",
        _ => return None,
    };
    Some((media_type, b64))
}

/// Truncates upstream error snippets for diagnostic logs without overflowing log lines.
fn truncate_err_snippet(body: &str, max_chars: usize) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(max_chars).collect();
        s.push_str("...");
        s
    }
}

/// Builds a variant-matched `Refused` answer so callers never hit unexpected variant mismatches.
fn refused_answer_for(q: Option<&DecisionQuestion>) -> DecisionAnswer {
    match q {
        Some(DecisionQuestion::Choice { .. }) => DecisionAnswer::Choice {
            status: AnswerStatus::Refused,
            choice: "IGNORE".to_string(),
            raw_probabilities: HashMap::new(),
            calibrated_probabilities: HashMap::new(),
            entropy: 1.0,
        },
        Some(DecisionQuestion::Score { .. }) => DecisionAnswer::Score {
            status: AnswerStatus::Refused,
            score: 0.1,
            level_probabilities: HashMap::new(),
        },
        _ => DecisionAnswer::Predicate {
            status: AnswerStatus::Refused,
            raw_probability: 0.0,
            calibrated_probability: 0.0,
            unassigned_mass: None,
        },
    }
}

/// Parses choice probability distributions in either:
/// - Object form (`{"IGNORE": 0.1, "REPLY_FAST": 0.9}` — SystemOne / legacy), or
/// - Array form (`[{"value": "IGNORE", "probability": 0.1}, ...]` — OpenAI Decisions).
fn parse_choice_probabilities(val: &serde_json::Value) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if let Some(p) = v.as_f64() {
                out.insert(k.clone(), p);
            }
        }
    } else if let Some(arr) = val.as_array() {
        for entry in arr {
            let key = entry
                .get("value")
                .or_else(|| entry.get("label"))
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.as_bool().map(|b| b.to_string()))
                });
            if let (Some(k), Some(p)) = (key, entry.get("probability").and_then(|v| v.as_f64())) {
                out.insert(k, p);
            }
        }
    }
    out
}

/// Parses a `score` answer and maps 0-based ordinal level probabilities (`0..N-1` or label-keyed)
/// back onto the requested `OrdinalLevel.value` scale (e.g. `[0.1, 0.5, 0.9, 1.0]`).
fn parse_score_answer(
    item: &serde_json::Value,
    q: Option<&DecisionQuestion>,
) -> (f64, HashMap<String, f64>) {
    let mut level_probs = HashMap::new();
    let levels = match q {
        Some(DecisionQuestion::Score { levels, .. }) if !levels.is_empty() => Some(levels),
        _ => None,
    };

    let mut weighted_sum = 0.0;
    let mut prob_sum = 0.0;

    if let Some(levels) = levels {
        let mut record_level = |idx_or_label: Result<usize, &str>, p: f64| {
            let matched = match idx_or_label {
                Ok(idx) => levels.get(idx),
                Err(lbl) => levels
                    .iter()
                    .find(|l| l.label == lbl || l.id == lbl)
                    .or_else(|| lbl.parse::<usize>().ok().and_then(|idx| levels.get(idx))),
            };
            if let Some(lvl) = matched {
                *level_probs.entry(lvl.id.clone()).or_insert(0.0) += p;
                weighted_sum += p * lvl.value;
                prob_sum += p;
            }
        };

        if let Some(arr) = item["probabilities"].as_array() {
            for (pos, entry) in arr.iter().enumerate() {
                if let Some(p) = entry.get("probability").and_then(|v| v.as_f64()) {
                    if let Some(idx) = entry
                        .get("value")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize)
                        && idx < levels.len()
                    {
                        record_level(Ok(idx), p);
                    } else if let Some(lbl) = entry.get("label").and_then(|v| v.as_str()) {
                        record_level(Err(lbl), p);
                    } else if pos < levels.len() {
                        record_level(Ok(pos), p);
                    }
                }
            }
        } else if let Some(obj) = item["probabilities"].as_object() {
            for (k, v) in obj {
                if let Some(p) = v.as_f64() {
                    if let Ok(idx) = k.parse::<usize>()
                        && idx < levels.len()
                    {
                        record_level(Ok(idx), p);
                    } else {
                        record_level(Err(k.as_str()), p);
                    }
                }
            }
        }
    }

    let score = if prob_sum > 1e-9 {
        weighted_sum / prob_sum
    } else {
        item["score"].as_f64().unwrap_or(0.1)
    };
    (score, level_probs)
}

#[async_trait]
impl DecisionSeam for OpenAiDecisionsProvider {
    fn provider_id(&self) -> &str {
        &self.profile_id
    }

    fn capabilities(&self) -> &DecisionCapabilities {
        &self.caps
    }

    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError> {
        let start = Instant::now();
        let q_kinds: HashMap<String, &DecisionQuestion> = input
            .questions
            .iter()
            .map(|q| (q.name().to_string(), q))
            .collect();

        let state_obj = serde_json::json!({
            "trusted_meta": input.context.trusted_meta,
            "untrusted_events": input.context.untrusted_events,
            "candidate_draft": input.context.candidate_draft,
        });
        let input_payload = if input.context.media.is_empty() {
            state_obj
        } else {
            let mut parts = vec![serde_json::json!({
                "type": "input_text",
                "text": state_obj.to_string(),
            })];
            for m in &input.context.media {
                parts.push(serde_json::json!({
                    "type": "input_image",
                    "image_url": m.data_or_url,
                }));
            }
            serde_json::Value::Array(parts)
        };

        let payload = OpenAiDecisionRequest {
            model: self.model.clone(),
            input: input_payload,
            questions: input
                .questions
                .iter()
                .map(|q| match q {
                    DecisionQuestion::Predicate {
                        name, condition, ..
                    } => serde_json::json!({
                        "type": "predicate",
                        "name": name,
                        "instructions": condition
                    }),
                    DecisionQuestion::Choice {
                        name,
                        instruction,
                        options,
                        option_descriptions,
                        ..
                    } => {
                        let choices: Vec<serde_json::Value> = options
                            .iter()
                            .map(|opt| {
                                if let Some(desc) = option_descriptions
                                    .get(opt)
                                    .map(|s| s.trim())
                                    .filter(|s| !s.is_empty())
                                {
                                    serde_json::json!({
                                        "value": opt,
                                        "description": desc,
                                    })
                                } else {
                                    serde_json::Value::String(opt.clone())
                                }
                            })
                            .collect();
                        serde_json::json!({
                            "type": "choice",
                            "name": name,
                            "instructions": instruction,
                            "choices": choices
                        })
                    }
                    DecisionQuestion::Score {
                        name,
                        rubric,
                        levels,
                        ..
                    } => {
                        let wire_levels: Vec<serde_json::Value> = levels
                            .iter()
                            .map(|l| serde_json::json!({ "label": l.label }))
                            .collect();
                        serde_json::json!({
                            "type": "score",
                            "name": name,
                            "instructions": rubric,
                            "levels": wire_levels
                        })
                    }
                })
                .collect(),
        };

        let deadline = input.deadline.unwrap_or(Duration::from_millis(300));
        // Wrap BOTH send() AND body json() parsing inside the single deadline!
        let parsed: OpenAiDecisionResponse = tokio::select! {
            _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
            res = tokio::time::timeout(deadline, async {
                let resp = self
                    .client
                    .post(&self.endpoint)
                    .bearer_auth(&self.api_key)
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| SeamError::Decision(e.to_string()))?;
                let status = resp.status();
                if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    return Err(SeamError::RateLimit("HTTP 429 from OpenAI Decisions API".into()));
                }
                if !status.is_success() {
                    let body_txt = resp.text().await.unwrap_or_default();
                    return Err(SeamError::Decision(format!(
                        "HTTP {} from OpenAI Decisions API: {}",
                        status,
                        truncate_err_snippet(&body_txt, 256)
                    )));
                }
                resp.json::<OpenAiDecisionResponse>()
                    .await
                    .map_err(|e| SeamError::Decision(e.to_string()))
            }) => {
                match res {
                    Ok(inner) => inner?,
                    Err(_) => return Err(SeamError::Timeout(deadline.as_millis() as u64)),
                }
            }
        };

        let items = parsed.answers.or(parsed.decisions).unwrap_or_default();
        let mut answers = HashMap::new();
        for item in items {
            let name = item["name"].as_str().unwrap_or_default().to_string();
            let kind = item["type"].as_str().unwrap_or_default();
            if kind == "refusal" {
                answers.insert(
                    name.clone(),
                    refused_answer_for(q_kinds.get(&name).copied()),
                );
                continue;
            }
            if kind == "predicate" {
                let raw = item["probability"].as_f64().unwrap_or(0.0);
                answers.insert(
                    name,
                    DecisionAnswer::Predicate {
                        status: AnswerStatus::Ok,
                        raw_probability: raw,
                        calibrated_probability: raw,
                        unassigned_mass: None,
                    },
                );
            } else if kind == "choice" {
                let choice = item["choice"].as_str().unwrap_or("IGNORE").to_string();
                let raw_probs = parse_choice_probabilities(&item["probabilities"]);
                answers.insert(
                    name,
                    DecisionAnswer::Choice {
                        status: AnswerStatus::Ok,
                        choice,
                        raw_probabilities: raw_probs.clone(),
                        calibrated_probabilities: raw_probs,
                        entropy: 0.0,
                    },
                );
            } else if kind == "score" {
                let (score, level_probabilities) =
                    parse_score_answer(&item, q_kinds.get(&name).copied());
                answers.insert(
                    name,
                    DecisionAnswer::Score {
                        status: AnswerStatus::Ok,
                        score,
                        level_probabilities,
                    },
                );
            }
        }

        if !input.questions.is_empty() && answers.is_empty() {
            return Err(SeamError::Decision(
                "OpenAI Decisions API returned empty answers".to_string(),
            ));
        }

        // Uniform Platt calibration + LogitBias application
        calibrate_and_apply_biases(
            &input.questions,
            &mut answers,
            &input.logit_biases,
            self.platt_a,
            self.platt_b,
            &self.calibration,
        );

        Ok(DecisionEvalOutput {
            answers,
            latency_ms: start.elapsed().as_millis() as u64,
            provider_used: self.provider_id().to_string(),
            degraded_reason: None,
        })
    }
}

/// System One (`POST /v1/systemone`, e.g. SubQ `subq-snap-1.3`, TypeSafe Jev, Ark) & legacy Jev
/// (`POST /v1/decide`) API adapter mapping provider-neutral `predicate` -> `noul`.
pub struct JevApiProvider {
    profile_id: String,
    client: reqwest::Client,
    endpoint: String,
    api_key: String,
    model: Option<String>,
    platt_a: f64,
    platt_b: f64,
    calibration: HashMap<String, CalibrationEntry>,
    caps: DecisionCapabilities,
}

impl JevApiProvider {
    pub fn new(endpoint: String, api_key: String, platt_a: f64, platt_b: f64) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            profile_id: "decision-jev".to_string(),
            client,
            endpoint,
            api_key,
            model: None,
            platt_a,
            platt_b,
            calibration: HashMap::new(),
            caps: DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 32,
                supports_vision: false,
                supports_structured_input: true,
                locality: Locality::Cloud,
            },
        }
    }

    pub fn with_profile_id(mut self, id: impl Into<String>) -> Self {
        self.profile_id = id.into();
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let m = model.into();
        if !m.trim().is_empty() {
            self.model = Some(m);
        }
        self
    }

    pub fn with_supports_vision(mut self, supports_vision: bool) -> Self {
        self.caps.supports_vision = supports_vision;
        self
    }

    pub fn with_calibration(mut self, calibration: HashMap<String, CalibrationEntry>) -> Self {
        self.calibration = calibration;
        self
    }

    fn uses_systemone_wire(&self) -> bool {
        self.model.is_some()
            || self
                .endpoint
                .trim_end_matches('/')
                .to_ascii_lowercase()
                .ends_with("/systemone")
    }
}

#[async_trait]
impl DecisionSeam for JevApiProvider {
    fn provider_id(&self) -> &str {
        &self.profile_id
    }

    fn capabilities(&self) -> &DecisionCapabilities {
        &self.caps
    }

    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError> {
        let start = Instant::now();
        let q_kinds: HashMap<String, &DecisionQuestion> = input
            .questions
            .iter()
            .map(|q| (q.name().to_string(), q))
            .collect();
        let state_json = serde_json::json!({
            "trusted_meta": input.context.trusted_meta,
            "untrusted_events": input.context.untrusted_events,
            "candidate_draft": input.context.candidate_draft,
        });

        let mut sent_inline_images = 0usize;
        let body = if self.uses_systemone_wire() {
            let mut questions_map = serde_json::Map::with_capacity(input.questions.len());
            for q in &input.questions {
                let (name, obj) = match q {
                    DecisionQuestion::Predicate {
                        name, condition, ..
                    } => (
                        name.clone(),
                        serde_json::json!({
                            "type": "noul",
                            "instructions": condition,
                        }),
                    ),
                    DecisionQuestion::Choice {
                        name,
                        instruction,
                        options,
                        option_descriptions,
                        ..
                    } => {
                        let mut criteria = serde_json::Map::with_capacity(options.len());
                        for opt in options {
                            let desc = option_descriptions
                                .get(opt)
                                .map(|s| s.trim())
                                .filter(|s| !s.is_empty())
                                .map(|s| serde_json::Value::String(s.to_string()))
                                .unwrap_or(serde_json::Value::Null);
                            criteria.insert(opt.clone(), desc);
                        }
                        (
                            name.clone(),
                            serde_json::json!({
                                "type": "choice",
                                "instructions": instruction,
                                "criteria": criteria,
                            }),
                        )
                    }
                    DecisionQuestion::Score {
                        name,
                        rubric,
                        levels,
                        ..
                    } => {
                        let criteria: Vec<serde_json::Value> = levels
                            .iter()
                            .map(|l| serde_json::Value::String(l.label.clone()))
                            .collect();
                        (
                            name.clone(),
                            serde_json::json!({
                                "type": "score",
                                "instructions": rubric,
                                "criteria": criteria,
                            }),
                        )
                    }
                };
                questions_map.insert(name, obj);
            }

            let mut root = serde_json::Map::new();
            root.insert(
                "model".to_string(),
                serde_json::Value::String(
                    self.model
                        .clone()
                        .unwrap_or_else(|| "subq-snap-1.3".to_string()),
                ),
            );
            root.insert("state".to_string(), state_json);
            if self.caps.supports_vision && !input.context.media.is_empty() {
                let wire_images: Vec<serde_json::Value> = input
                    .context
                    .media
                    .iter()
                    .filter_map(|m| {
                        let (media_type, b64) = parse_inline_decision_image(&m.data_or_url)?;
                        Some(serde_json::json!({
                            "mediaType": media_type,
                            "base64": b64,
                        }))
                    })
                    .collect();
                sent_inline_images = wire_images.len();
                if !wire_images.is_empty() {
                    root.insert("images".to_string(), serde_json::Value::Array(wire_images));
                }
            }
            root.insert(
                "questions".to_string(),
                serde_json::Value::Object(questions_map),
            );
            serde_json::Value::Object(root)
        } else {
            let jev_questions: Vec<serde_json::Value> = input
                .questions
                .iter()
                .map(|q| match q {
                    DecisionQuestion::Predicate {
                        name, condition, ..
                    } => serde_json::json!({
                        "kind": "noul", "name": name, "statement": condition
                    }),
                    DecisionQuestion::Choice {
                        name,
                        instruction,
                        options,
                        ..
                    } => serde_json::json!({
                        "kind": "choice", "name": name, "question": instruction, "options": options
                    }),
                    DecisionQuestion::Score {
                        name,
                        rubric,
                        levels,
                        ..
                    } => serde_json::json!({
                        "kind": "score", "name": name, "rubric": rubric, "levels": levels
                    }),
                })
                .collect();

            serde_json::json!({
                "state": state_json,
                "questions": jev_questions,
            })
        };

        let deadline = input.deadline.unwrap_or(Duration::from_millis(300));
        let parsed: serde_json::Value = tokio::select! {
            _ = input.cancel.cancelled() => return Err(SeamError::Cancelled),
            res = tokio::time::timeout(deadline, async {
                let resp = self
                    .client
                    .post(&self.endpoint)
                    .bearer_auth(&self.api_key)
                    .json(&body)
                    .send()
                    .await
                    .map_err(|e| SeamError::Decision(e.to_string()))?;
                let status = resp.status();
                if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    return Err(SeamError::RateLimit("HTTP 429 from Jev/SystemOne API".into()));
                }
                if !status.is_success() {
                    let body_txt = resp.text().await.unwrap_or_default();
                    return Err(SeamError::Decision(format!(
                        "HTTP {} from Jev/SystemOne API: {}",
                        status,
                        truncate_err_snippet(&body_txt, 256)
                    )));
                }
                resp.json::<serde_json::Value>()
                    .await
                    .map_err(|e| SeamError::Decision(e.to_string()))
            }) => match res {
                Ok(inner) => inner?,
                Err(_) => return Err(SeamError::Timeout(deadline.as_millis() as u64)),
            }
        };

        let mut answers = HashMap::new();
        if let Some(obj) = parsed["answers"].as_object() {
            // Native SystemOne response: `{ "answers": { "<name>": { "type": "noul"|"choice"|"score"|"refusal", ... } } }`
            for (name, item) in obj {
                let kind = item["type"]
                    .as_str()
                    .or_else(|| item["kind"].as_str())
                    .unwrap_or_default();
                match kind {
                    "refusal" => {
                        answers
                            .insert(name.clone(), refused_answer_for(q_kinds.get(name).copied()));
                    }
                    "noul" | "predicate" | "boolean" => {
                        let raw = item["noul"]
                            .as_f64()
                            .or_else(|| item["probability"].as_f64())
                            .or_else(|| item["probability_true"].as_f64())
                            .unwrap_or(0.0);
                        answers.insert(
                            name.clone(),
                            DecisionAnswer::Predicate {
                                status: AnswerStatus::Ok,
                                raw_probability: raw,
                                calibrated_probability: raw,
                                unassigned_mass: None,
                            },
                        );
                    }
                    "choice" => {
                        let choice = item["choice"].as_str().unwrap_or("IGNORE").to_string();
                        let raw_probs = parse_choice_probabilities(&item["probabilities"]);
                        answers.insert(
                            name.clone(),
                            DecisionAnswer::Choice {
                                status: AnswerStatus::Ok,
                                choice,
                                raw_probabilities: raw_probs.clone(),
                                calibrated_probabilities: raw_probs,
                                entropy: 0.0,
                            },
                        );
                    }
                    "score" => {
                        let (score, level_probabilities) =
                            parse_score_answer(item, q_kinds.get(name).copied());
                        answers.insert(
                            name.clone(),
                            DecisionAnswer::Score {
                                status: AnswerStatus::Ok,
                                score,
                                level_probabilities,
                            },
                        );
                    }
                    _ => {}
                }
            }
        } else if let Some(arr) = parsed["results"].as_array() {
            // Legacy `/v1/decide` response array
            for item in arr {
                let name = item["name"].as_str().unwrap_or_default().to_string();
                match item["kind"].as_str().unwrap_or_default() {
                    "noul" | "predicate" => {
                        let raw = item["probability_true"]
                            .as_f64()
                            .or_else(|| item["probability"].as_f64())
                            .unwrap_or(0.0);
                        answers.insert(
                            name,
                            DecisionAnswer::Predicate {
                                status: AnswerStatus::Ok,
                                raw_probability: raw,
                                calibrated_probability: raw,
                                unassigned_mass: None,
                            },
                        );
                    }
                    "choice" => {
                        let choice = item["choice"].as_str().unwrap_or("IGNORE").to_string();
                        let raw_probs = parse_choice_probabilities(&item["probabilities"]);
                        answers.insert(
                            name,
                            DecisionAnswer::Choice {
                                status: AnswerStatus::Ok,
                                choice,
                                raw_probabilities: raw_probs.clone(),
                                calibrated_probabilities: raw_probs,
                                entropy: 0.0,
                            },
                        );
                    }
                    "score" => {
                        let (score, level_probabilities) =
                            parse_score_answer(item, q_kinds.get(&name).copied());
                        answers.insert(
                            name,
                            DecisionAnswer::Score {
                                status: AnswerStatus::Ok,
                                score,
                                level_probabilities,
                            },
                        );
                    }
                    _ => {}
                }
            }
        }

        if !input.questions.is_empty() && answers.is_empty() {
            return Err(SeamError::Decision(
                "Jev/SystemOne API returned empty or unrecognized response".to_string(),
            ));
        }

        // Vision questions gracefully degrade when provider lacks vision or no inline images could be attached
        if !input.context.media.is_empty()
            && (!self.caps.supports_vision || sent_inline_images == 0)
            && let Some(ans) = answers.get_mut("inspect_vision")
            && let DecisionAnswer::Predicate { status, .. } = ans
        {
            *status = AnswerStatus::Degraded;
        }

        calibrate_and_apply_biases(
            &input.questions,
            &mut answers,
            &input.logit_biases,
            self.platt_a,
            self.platt_b,
            &self.calibration,
        );

        Ok(DecisionEvalOutput {
            answers,
            latency_ms: start.elapsed().as_millis() as u64,
            provider_used: self.provider_id().to_string(),
            degraded_reason: None,
        })
    }
}

/// Local/Cloud Open-Weights `LLM-as-Jev` Provider (arXiv:2610.02076):
/// Single-step `max_tokens: 1` concurrent fan-out extracting calibrated `top_logprobs` over single-token
/// option IDs (`1..9, A..Z`), with explicit `disable_thinking` (auto-fallback on HTTP 400),
/// `request_temperature = 1.0`, linear-sum-first `logit_temperature` scaling, and `max_unassigned_mass` guard.
pub struct LlmAsJevProvider {
    profile_id: String,
    client: reqwest::Client,
    endpoint: String,
    api_key: String,
    model: String,
    disable_thinking: bool,
    thinking_kwargs_unsupported: Arc<AtomicBool>,
    request_temperature: f64,
    logit_temperature: f64,
    top_logprobs: u8,
    max_unassigned_mass: f64,
    platt_a: f64,
    platt_b: f64,
    calibration: HashMap<String, CalibrationEntry>,
    caps: DecisionCapabilities,
}

impl LlmAsJevProvider {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        endpoint: String,
        api_key: String,
        model: String,
        disable_thinking: bool,
        request_temperature: f64,
        logit_temperature: f64,
        top_logprobs: u8,
        max_unassigned_mass: f64,
        platt_a: f64,
        platt_b: f64,
    ) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            profile_id: "decision-local-logprobs".to_string(),
            client,
            endpoint,
            api_key,
            model,
            disable_thinking,
            thinking_kwargs_unsupported: Arc::new(AtomicBool::new(false)),
            request_temperature: request_temperature.max(0.1), // Never 0.0 to avoid degenerate logprobs
            logit_temperature: logit_temperature.max(0.1),
            top_logprobs: top_logprobs.clamp(4, 20),
            max_unassigned_mass,
            platt_a,
            platt_b,
            calibration: HashMap::new(),
            caps: DecisionCapabilities {
                supports_native_batch: false,
                max_batch_questions: 16,
                supports_vision: false,
                supports_structured_input: false,
                locality: Locality::LocalRpc,
            },
        }
    }

    pub fn with_profile_id(mut self, id: impl Into<String>) -> Self {
        self.profile_id = id.into();
        self
    }

    pub fn with_calibration(mut self, calibration: HashMap<String, CalibrationEntry>) -> Self {
        self.calibration = calibration;
        self
    }
}

/// Single-character option ID (`1..9`, then `A..Z`) so every option is guaranteed 1 token
/// on single-digit tokenizers (Qwen3, Llama3, GPT) even when `options.len() >= 10`.
fn single_token_option_id(idx: usize) -> Option<String> {
    if idx < 9 {
        Some(((b'1' + idx as u8) as char).to_string())
    } else if idx < 35 {
        Some(((b'A' + (idx - 9) as u8) as char).to_string())
    } else {
        None
    }
}

/// Pure function converting raw token logprobs into a temperature-scaled option distribution
/// plus `unassigned_mass` (probability mass leaking outside valid option tokens).
///
/// Aggregates linear probabilities per option FIRST (`P_opt = sum exp(lp)`) and THEN applies
/// `P_opt^(1/T)` scaling so multi-variant tokens (e.g. `"1"` and `" 1"`) never suffer concave inflation!
pub fn extract_logprobs_distribution(
    top_logprobs: &[(String, f64)],
    token_to_option: &HashMap<String, String>,
    logit_temperature: f64,
) -> (HashMap<String, f64>, f64) {
    let mut raw_mass_assigned = 0.0_f64;
    let mut linear_opt_probs: HashMap<String, f64> = token_to_option
        .values()
        .map(|opt| (opt.clone(), 0.0))
        .collect();

    for (tok, lp) in top_logprobs {
        let key = tok.trim().to_string();
        if let Some(opt) = token_to_option.get(&key) {
            let p = lp.exp();
            raw_mass_assigned += p;
            *linear_opt_probs.entry(opt.clone()).or_insert(0.0) += p;
        }
    }

    let unassigned_mass = (1.0 - raw_mass_assigned).clamp(0.0, 1.0);
    let inv_t = 1.0 / logit_temperature.max(0.1);
    let mut scaled_weights: HashMap<String, f64> = linear_opt_probs
        .into_iter()
        .map(|(opt, p)| (opt, if p > 0.0 { p.powf(inv_t) } else { 0.0 }))
        .collect();

    let sum: f64 = scaled_weights.values().sum();
    if sum > 1e-12 {
        for v in scaled_weights.values_mut() {
            *v /= sum;
        }
    } else {
        let uniform = 1.0 / (scaled_weights.len().max(1) as f64);
        for v in scaled_weights.values_mut() {
            *v = uniform;
        }
    }
    (scaled_weights, unassigned_mass)
}

#[async_trait]
impl DecisionSeam for LlmAsJevProvider {
    fn provider_id(&self) -> &str {
        &self.profile_id
    }

    fn capabilities(&self) -> &DecisionCapabilities {
        &self.caps
    }

    async fn evaluate(&self, input: DecisionEvalInput) -> Result<DecisionEvalOutput, SeamError> {
        let start = Instant::now();
        let deadline = input.deadline.unwrap_or(Duration::from_millis(400));
        let deadline_at = Instant::now() + deadline;

        let shared_ctx = Arc::new(
            serde_json::to_string(&serde_json::json!({
                "trusted_meta": input.context.trusted_meta,
                "untrusted_events": input.context.untrusted_events,
                "candidate_draft": input.context.candidate_draft,
            }))
            .unwrap_or_default(),
        );

        let mut answers = HashMap::new();
        let mut join_set: tokio::task::JoinSet<(
            String,
            DecisionQuestion,
            Result<DecisionAnswer, SeamError>,
        )> = tokio::task::JoinSet::new();

        for q in input.questions.clone() {
            // Text-only local provider gracefully degrades vision questions without hallucinating
            if !self.caps.supports_vision
                && !input.context.media.is_empty()
                && q.name() == "inspect_vision"
            {
                answers.insert(
                    q.name().to_string(),
                    DecisionAnswer::Predicate {
                        status: AnswerStatus::Degraded,
                        raw_probability: 0.0,
                        calibrated_probability: 0.0,
                        unassigned_mass: Some(1.0),
                    },
                );
                continue;
            }

            let client = self.client.clone();
            let endpoint = self.endpoint.clone();
            let api_key = self.api_key.clone();
            let model = self.model.clone();
            let disable_thinking = self.disable_thinking;
            let kwargs_unsupported = Arc::clone(&self.thinking_kwargs_unsupported);
            let request_temperature = self.request_temperature;
            let logit_temperature = self.logit_temperature;
            let top_logprobs = self.top_logprobs;
            let max_unassigned_mass = self.max_unassigned_mass;
            let ctx = Arc::clone(&shared_ctx);
            let cancel = input.cancel.clone();

            join_set.spawn(async move {
                let q_name = q.name().to_string();
                let res = async {
                    let remaining = deadline_at.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(SeamError::Timeout(deadline.as_millis() as u64));
                    }
                    let (prompt_q, tok_map) = match &q {
                        DecisionQuestion::Predicate { condition, .. } => {
                            let mut m = HashMap::new();
                            m.insert("1".to_string(), "TRUE".to_string());
                            m.insert("0".to_string(), "FALSE".to_string());
                            (
                                format!(
                                    "Statement: {condition}\nReply ONLY `1` (true) or `0` (false):"
                                ),
                                m,
                            )
                        }
                        DecisionQuestion::Choice {
                            instruction,
                            options,
                            ..
                        } => {
                            let mut m = HashMap::new();
                            let mut lines = vec![instruction.clone()];
                            for (i, opt) in options.iter().enumerate() {
                                let id = single_token_option_id(i).ok_or_else(|| {
                                    SeamError::Decision(
                                        "too many options for single-token LLM-as-Jev".into(),
                                    )
                                })?;
                                lines.push(format!("{id}: {opt}"));
                                m.insert(id, opt.clone());
                            }
                            lines.push("Reply ONLY the single character ID:".to_string());
                            (lines.join("\n"), m)
                        }
                        DecisionQuestion::Score { rubric, levels, .. } => {
                            let mut m = HashMap::new();
                            let mut lines = vec![rubric.clone()];
                            for (i, lv) in levels.iter().enumerate() {
                                let id = single_token_option_id(i).ok_or_else(|| {
                                    SeamError::Decision(
                                        "too many levels for single-token LLM-as-Jev".into(),
                                    )
                                })?;
                                lines.push(format!("{id}: {} ({})", lv.id, lv.label));
                                m.insert(id, lv.id.clone());
                            }
                            lines.push("Reply ONLY the single character ID:".to_string());
                            (lines.join("\n"), m)
                        }
                    };

                    let base_body = serde_json::json!({
                        "model": model,
                        "temperature": request_temperature,
                        "max_tokens": 1,
                        "logprobs": true,
                        "top_logprobs": top_logprobs,
                        "messages": [
                            { "role": "system", "content": "You are a calibrated single-token classifier. Output ONLY the option ID." },
                            { "role": "user", "content": format!("{ctx}\n\n{prompt_q}") }
                        ]
                    });
                    let send_thinking_kwargs =
                        disable_thinking && !kwargs_unsupported.load(Ordering::Relaxed);
                    let mut body = base_body.clone();
                    if send_thinking_kwargs {
                        body["chat_template_kwargs"] =
                            serde_json::json!({ "enable_thinking": false });
                    }

                    let parsed: serde_json::Value = tokio::select! {
                        _ = cancel.cancelled() => return Err(SeamError::Cancelled),
                        res = tokio::time::timeout(remaining, async {
                            let mut req = client.post(&endpoint).json(&body);
                            if !api_key.is_empty() {
                                req = req.bearer_auth(&api_key);
                            }
                            let mut resp = req.send().await.map_err(|e| SeamError::Decision(e.to_string()))?;
                            // Auto-retry once without vendor-specific `chat_template_kwargs` on strict OpenAI HTTP 400
                            // and cache the capability bit to avoid doubling RPC traffic on every subsequent turn!
                            if resp.status() == reqwest::StatusCode::BAD_REQUEST && send_thinking_kwargs {
                                kwargs_unsupported.store(true, Ordering::Relaxed);
                                let mut retry = client.post(&endpoint).json(&base_body);
                                if !api_key.is_empty() {
                                    retry = retry.bearer_auth(&api_key);
                                }
                                resp = retry.send().await.map_err(|e| SeamError::Decision(e.to_string()))?;
                            }
                            if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                                return Err(SeamError::RateLimit("HTTP 429 from LLM-as-Jev".into()));
                            }
                            if !resp.status().is_success() {
                                return Err(SeamError::Decision(format!("HTTP {} from LLM-as-Jev", resp.status())));
                            }
                            resp.json::<serde_json::Value>()
                                .await
                                .map_err(|e| SeamError::Decision(e.to_string()))
                        }) => match res {
                            Ok(inner) => inner?,
                            Err(_) => return Err(SeamError::Timeout(deadline.as_millis() as u64)),
                        }
                    };

                    let mut raw_lps = Vec::new();
                    if let Some(arr) =
                        parsed["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array()
                    {
                        for entry in arr {
                            if let (Some(tok), Some(lp)) =
                                (entry["token"].as_str(), entry["logprob"].as_f64())
                            {
                                raw_lps.push((tok.to_string(), lp));
                            }
                        }
                    }
                    let (dist, unassigned_mass) =
                        extract_logprobs_distribution(&raw_lps, &tok_map, logit_temperature);
                    let status = if unassigned_mass > max_unassigned_mass {
                        AnswerStatus::Degraded
                    } else {
                        AnswerStatus::Ok
                    };

                    let ans = match &q {
                        DecisionQuestion::Predicate { .. } => {
                            let p_true = dist.get("TRUE").copied().unwrap_or(0.0);
                            DecisionAnswer::Predicate {
                                status,
                                raw_probability: p_true,
                                calibrated_probability: p_true,
                                unassigned_mass: Some(unassigned_mass),
                            }
                        }
                        DecisionQuestion::Choice { .. } => {
                            let best = dist
                                .iter()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(k, _)| k.clone())
                                .unwrap_or_else(|| "IGNORE".to_string());
                            let ent = normalized_entropy(&dist);
                            DecisionAnswer::Choice {
                                status,
                                choice: best,
                                raw_probabilities: dist.clone(),
                                calibrated_probabilities: dist,
                                entropy: ent,
                            }
                        }
                        DecisionQuestion::Score { levels, .. } => {
                            let expected: f64 = levels
                                .iter()
                                .map(|lv| dist.get(&lv.id).copied().unwrap_or(0.0) * lv.value)
                                .sum();
                            DecisionAnswer::Score {
                                status,
                                score: expected,
                                level_probabilities: dist,
                            }
                        }
                    };
                    Ok(ans)
                }
                .await;
                (q_name, q, res)
            });
        }

        // Resilient partial degradation:
        // - `Cancelled` aborts immediately.
        // - Critical `gate_action` failure aborts immediately so `DecisionRouter` falls back.
        // - Non-critical auxiliary question failures (`tempo_delta`, `stance_delta`, `salience`, etc.)
        //   degrade locally to `AnswerStatus::Degraded` instead of throwing away a healthy `gate_action`!
        let mut first_error: Option<SeamError> = None;
        let mut ok_count = 0_usize;
        while let Some(joined) = join_set.join_next().await {
            match joined {
                Ok((name, _q, Ok(ans))) => {
                    // Fast-abort remaining auxiliary tasks if critical `gate_action` is Degraded/Refused
                    // so `DecisionRouter` retains deadline budget for the next fallback provider!
                    let gate_unhealthy = name == "gate_action"
                        && matches!(
                            ans,
                            DecisionAnswer::Choice {
                                status: AnswerStatus::Degraded | AnswerStatus::Refused,
                                ..
                            }
                        );
                    ok_count += 1;
                    answers.insert(name, ans);
                    if gate_unhealthy {
                        join_set.abort_all();
                        break;
                    }
                }
                Ok((_name, _q, Err(SeamError::Cancelled))) => {
                    join_set.abort_all();
                    return Err(SeamError::Cancelled);
                }
                Ok((name, q, Err(e))) => {
                    if name == "gate_action" {
                        join_set.abort_all();
                        return Err(e);
                    }
                    tracing::debug!(
                        question = %name,
                        error = %e,
                        "auxiliary LLM-as-Jev question failed; marking Degraded"
                    );
                    answers.insert(name, degraded_answer_for(&q));
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                }
                Err(e) => {
                    if first_error.is_none() {
                        first_error = Some(SeamError::Decision(format!("join error: {e}")));
                    }
                }
            }
        }

        if !input.questions.is_empty() && ok_count == 0 {
            return Err(first_error.unwrap_or_else(|| {
                SeamError::Decision("all LLM-as-Jev questions failed".to_string())
            }));
        }

        calibrate_and_apply_biases(
            &input.questions,
            &mut answers,
            &input.logit_biases,
            self.platt_a,
            self.platt_b,
            &self.calibration,
        );

        Ok(DecisionEvalOutput {
            answers,
            latency_ms: start.elapsed().as_millis() as u64,
            provider_used: self.provider_id().to_string(),
            degraded_reason: None,
        })
    }
}

fn degraded_answer_for(q: &DecisionQuestion) -> DecisionAnswer {
    match q {
        DecisionQuestion::Predicate { .. } => DecisionAnswer::Predicate {
            status: AnswerStatus::Degraded,
            raw_probability: 0.0,
            calibrated_probability: 0.0,
            unassigned_mass: Some(1.0),
        },
        DecisionQuestion::Choice { .. } => DecisionAnswer::Choice {
            status: AnswerStatus::Degraded,
            choice: "IGNORE".to_string(),
            raw_probabilities: HashMap::new(),
            calibrated_probabilities: HashMap::new(),
            entropy: 1.0,
        },
        DecisionQuestion::Score { .. } => DecisionAnswer::Score {
            status: AnswerStatus::Degraded,
            score: 0.1,
            level_probabilities: HashMap::new(),
        },
    }
}

/// Sliding-window Circuit Breaker per provider.
#[derive(Debug, Default)]
struct BreakerState {
    outcomes: VecDeque<(Instant, bool)>, // (timestamp, is_ok)
    open_until: Option<Instant>,
}

/// Multi-provider Decision Router with total remaining deadline budget, configurable Circuit Breaker,
/// capability guards, and automatic fallback on degraded/refused critical decisions.
pub struct DecisionRouter {
    chain: Vec<Arc<dyn DecisionSeam>>,
    total_deadline: Duration,
    breaker_cfg: CircuitBreakerConfig,
    breakers: Mutex<HashMap<String, BreakerState>>,
}

impl DecisionRouter {
    pub fn new(chain: Vec<Arc<dyn DecisionSeam>>, total_deadline: Duration) -> Self {
        Self::with_breaker_config(chain, total_deadline, CircuitBreakerConfig::default())
    }

    pub fn with_breaker_config(
        chain: Vec<Arc<dyn DecisionSeam>>,
        total_deadline: Duration,
        breaker_cfg: CircuitBreakerConfig,
    ) -> Self {
        Self {
            chain,
            total_deadline,
            breaker_cfg,
            breakers: Mutex::new(HashMap::new()),
        }
    }

    pub fn provider_ids(&self) -> Vec<&str> {
        self.chain.iter().map(|p| p.provider_id()).collect()
    }

    pub fn total_deadline_ms(&self) -> u64 {
        self.total_deadline.as_millis() as u64
    }

    fn is_open(&self, provider_id: &str, now: Instant) -> bool {
        let map = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        map.get(provider_id)
            .and_then(|s| s.open_until)
            .is_some_and(|until| now < until)
    }

    fn record_outcome(&self, provider_id: &str, ok: bool, now: Instant) {
        let mut map = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        let st = map.entry(provider_id.to_string()).or_default();
        st.outcomes.push_back((now, ok));
        let window = Duration::from_secs(self.breaker_cfg.window_seconds.max(1));
        while st
            .outcomes
            .front()
            .is_some_and(|(t, _)| now.saturating_duration_since(*t) > window)
        {
            st.outcomes.pop_front();
        }
        if ok {
            // A successful call NEVER trips the circuit breaker; it closes any half-open state.
            st.open_until = None;
            return;
        }
        let total = st.outcomes.len();
        let failures = st.outcomes.iter().filter(|(_, success)| !*success).count();
        if total >= 3
            && (failures as f64 / total as f64) >= self.breaker_cfg.failure_ratio_threshold
        {
            st.open_until = Some(now + Duration::from_millis(self.breaker_cfg.open_duration_ms));
        }
    }

    pub async fn evaluate(
        &self,
        input: DecisionEvalInput,
    ) -> Result<DecisionEvalOutput, SeamError> {
        let total_budget = input.deadline.unwrap_or(self.total_deadline);
        let deadline_at = Instant::now() + total_budget;
        let mut last_reason = None;
        let wants_gate = input.questions.iter().any(|q| q.name() == "gate_action");

        for (idx, provider) in self.chain.iter().enumerate() {
            let now = Instant::now();
            let is_last = idx + 1 == self.chain.len();
            if !is_last && self.is_open(provider.provider_id(), now) {
                last_reason = Some(DegradedReason::CircuitOpen);
                continue;
            }
            if !is_last && input.questions.len() > provider.capabilities().max_batch_questions {
                last_reason = Some(DegradedReason::ProviderError);
                continue;
            }

            let remaining = deadline_at.saturating_duration_since(now);
            if !is_last && remaining.is_zero() {
                last_reason = Some(DegradedReason::Timeout);
                continue;
            }

            let mut attempt_input = input.clone();
            attempt_input.deadline = Some(if is_last {
                Duration::from_millis(100) // Always allow in-process System 0 fallback to finish
            } else {
                remaining
            });

            match provider.evaluate(attempt_input).await {
                Ok(mut out) => {
                    // Check critical `gate_action` health: never return missing/Refused/Degraded blind-box output if fallback exists!
                    if !is_last && wants_gate {
                        let gate_status = match out.answers.get("gate_action") {
                            Some(DecisionAnswer::Choice { status, .. }) => Some(*status),
                            _ => None,
                        };
                        match gate_status {
                            Some(AnswerStatus::Ok) => {}
                            Some(AnswerStatus::Refused) => {
                                self.record_outcome(provider.provider_id(), false, Instant::now());
                                last_reason = Some(DegradedReason::ProviderRefusal);
                                continue;
                            }
                            Some(AnswerStatus::Degraded) | None => {
                                self.record_outcome(provider.provider_id(), false, Instant::now());
                                last_reason = Some(DegradedReason::ProviderError);
                                continue;
                            }
                        }
                    }

                    self.record_outcome(provider.provider_id(), true, Instant::now());
                    if idx > 0 {
                        out.degraded_reason = last_reason.or(Some(DegradedReason::ProviderError));
                    } else if !input.context.media.is_empty()
                        && !provider.capabilities().supports_vision
                    {
                        out.degraded_reason = Some(DegradedReason::VisionUnsupported);
                    }
                    return Ok(out);
                }
                Err(SeamError::Cancelled) => return Err(SeamError::Cancelled),
                Err(SeamError::Timeout(ms)) => {
                    tracing::warn!(
                        provider = provider.provider_id(),
                        timeout_ms = ms,
                        "Stage 1 decision provider timed out; falling back"
                    );
                    self.record_outcome(provider.provider_id(), false, Instant::now());
                    last_reason = Some(DegradedReason::Timeout);
                }
                Err(SeamError::RateLimit(msg)) => {
                    tracing::warn!(
                        provider = provider.provider_id(),
                        error = %msg,
                        "Stage 1 decision provider rate-limited; falling back"
                    );
                    self.record_outcome(provider.provider_id(), false, Instant::now());
                    last_reason = Some(DegradedReason::RateLimit);
                }
                Err(err) => {
                    tracing::warn!(
                        provider = provider.provider_id(),
                        error = %err,
                        "Stage 1 decision provider failed; falling back"
                    );
                    self.record_outcome(provider.provider_id(), false, Instant::now());
                    last_reason = Some(DegradedReason::ProviderError);
                }
            }
        }
        Err(SeamError::Decision(
            "all decision providers failed".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{ActiveScope, DecisionContext};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio_util::sync::CancellationToken;

    struct AlwaysFailProvider;

    #[async_trait]
    impl DecisionSeam for AlwaysFailProvider {
        fn provider_id(&self) -> &str {
            "failing-cloud"
        }
        fn capabilities(&self) -> &DecisionCapabilities {
            static CAPS: DecisionCapabilities = DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 16,
                supports_vision: false,
                supports_structured_input: true,
                locality: Locality::Cloud,
            };
            &CAPS
        }
        async fn evaluate(
            &self,
            _input: DecisionEvalInput,
        ) -> Result<DecisionEvalOutput, SeamError> {
            Err(SeamError::Decision("simulated 503".into()))
        }
    }

    struct FlakyRecoverProvider {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl DecisionSeam for FlakyRecoverProvider {
        fn provider_id(&self) -> &str {
            "flaky-cloud"
        }
        fn capabilities(&self) -> &DecisionCapabilities {
            static CAPS: DecisionCapabilities = DecisionCapabilities {
                supports_native_batch: true,
                max_batch_questions: 16,
                supports_vision: false,
                supports_structured_input: true,
                locality: Locality::Cloud,
            };
            &CAPS
        }
        async fn evaluate(
            &self,
            _input: DecisionEvalInput,
        ) -> Result<DecisionEvalOutput, SeamError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                return Err(SeamError::Decision("transient failure".into()));
            }
            let mut probs = HashMap::new();
            probs.insert("IGNORE".into(), 0.9);
            probs.insert("REPLY_FAST".into(), 0.1);
            let mut answers = HashMap::new();
            answers.insert(
                "gate_action".into(),
                DecisionAnswer::Choice {
                    status: AnswerStatus::Ok,
                    choice: "IGNORE".into(),
                    raw_probabilities: probs.clone(),
                    calibrated_probabilities: probs,
                    entropy: 0.3,
                },
            );
            Ok(DecisionEvalOutput {
                answers,
                latency_ms: 5,
                provider_used: self.provider_id().into(),
                degraded_reason: None,
            })
        }
    }

    struct DegradedBlindBoxProvider;

    #[async_trait]
    impl DecisionSeam for DegradedBlindBoxProvider {
        fn provider_id(&self) -> &str {
            "degraded-local"
        }
        fn capabilities(&self) -> &DecisionCapabilities {
            static CAPS: DecisionCapabilities = DecisionCapabilities {
                supports_native_batch: false,
                max_batch_questions: 16,
                supports_vision: false,
                supports_structured_input: false,
                locality: Locality::LocalRpc,
            };
            &CAPS
        }
        async fn evaluate(
            &self,
            _input: DecisionEvalInput,
        ) -> Result<DecisionEvalOutput, SeamError> {
            let mut probs = HashMap::new();
            probs.insert("IGNORE".into(), 0.2);
            probs.insert("REPLY_FAST".into(), 0.2);
            let mut answers = HashMap::new();
            answers.insert(
                "gate_action".into(),
                DecisionAnswer::Choice {
                    status: AnswerStatus::Degraded,
                    choice: "REPLY_FAST".into(),
                    raw_probabilities: probs.clone(),
                    calibrated_probabilities: probs,
                    entropy: 1.0,
                },
            );
            Ok(DecisionEvalOutput {
                answers,
                latency_ms: 5,
                provider_used: self.provider_id().into(),
                degraded_reason: None,
            })
        }
    }

    fn sample_gate_input(
        scope: &ActiveScope,
        biases: HashMap<String, LogitBias>,
    ) -> DecisionEvalInput {
        DecisionEvalInput {
            context: DecisionContext {
                scope: scope.clone(),
                trusted_meta: HashMap::new(),
                untrusted_events: vec![],
                media: vec![],
                candidate_draft: None,
            },
            questions: vec![DecisionQuestion::Choice {
                name: "gate_action".into(),
                instruction: "test".into(),
                options: vec!["IGNORE".into(), "REPLY_FAST".into()],
                option_descriptions: HashMap::new(),
                calibration_key: None,
            }],
            logit_biases: biases,
            deadline: None,
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn circuit_breaker_opens_on_failures_and_never_trips_on_recovery() {
        let scope = ActiveScope::group("qq", "1001").unwrap();

        // 1. AlwaysFail opens breaker after 3 failures -> 4th call reports CircuitOpen
        let router = DecisionRouter::new(
            vec![
                Arc::new(AlwaysFailProvider),
                Arc::new(System0RulesProvider::new()),
            ],
            Duration::from_millis(200),
        );
        let mut per_opt = HashMap::new();
        per_opt.insert("REPLY_FAST".to_string(), 6.0);
        let mut biases = HashMap::new();
        biases.insert("gate_action".to_string(), LogitBias::PerOption(per_opt));

        for i in 0..4 {
            let out = router
                .evaluate(sample_gate_input(&scope, biases.clone()))
                .await
                .unwrap();
            assert_eq!(out.provider_used, "decision-system0-rules");
            if i < 3 {
                assert_eq!(out.degraded_reason, Some(DegradedReason::ProviderError));
            } else {
                assert_eq!(out.degraded_reason, Some(DegradedReason::CircuitOpen));
            }
            if let Some(DecisionAnswer::Choice { choice, .. }) = out.answers.get("gate_action") {
                assert_eq!(choice, "REPLY_FAST");
            } else {
                panic!("expected Choice answer");
            }
        }

        // 2. 2 failures followed by 3rd SUCCESS must NOT open the breaker (4th call still hits flaky-cloud!)
        let flaky = Arc::new(FlakyRecoverProvider {
            calls: AtomicUsize::new(0),
        });
        let router2 = DecisionRouter::new(
            vec![flaky, Arc::new(System0RulesProvider::new())],
            Duration::from_millis(200),
        );
        assert_eq!(
            router2
                .evaluate(sample_gate_input(&scope, HashMap::new()))
                .await
                .unwrap()
                .provider_used,
            "decision-system0-rules"
        );
        assert_eq!(
            router2
                .evaluate(sample_gate_input(&scope, HashMap::new()))
                .await
                .unwrap()
                .provider_used,
            "decision-system0-rules"
        );
        assert_eq!(
            router2
                .evaluate(sample_gate_input(&scope, HashMap::new()))
                .await
                .unwrap()
                .provider_used,
            "flaky-cloud"
        );
        assert_eq!(
            router2
                .evaluate(sample_gate_input(&scope, HashMap::new()))
                .await
                .unwrap()
                .provider_used,
            "flaky-cloud",
            "3rd successful call must NEVER trip circuit breaker!"
        );

        // 3. Degraded blind-box gate_action falls back to System0RulesProvider
        let router3 = DecisionRouter::new(
            vec![
                Arc::new(DegradedBlindBoxProvider),
                Arc::new(System0RulesProvider::new()),
            ],
            Duration::from_millis(200),
        );
        let out3 = router3
            .evaluate(sample_gate_input(&scope, HashMap::new()))
            .await
            .unwrap();
        assert_eq!(out3.provider_used, "decision-system0-rules");
    }

    #[test]
    fn scalar_bias_boosts_delegate_artifact_symmetrically_via_inverse_ignore() {
        let q = DecisionQuestion::Choice {
            name: "gate_action".into(),
            instruction: "test".into(),
            options: vec![
                "IGNORE".into(),
                "REPLY_FAST".into(),
                "DELEGATE_ARTIFACT".into(),
            ],
            option_descriptions: HashMap::new(),
            calibration_key: None,
        };
        let mut raw = HashMap::new();
        raw.insert("IGNORE".into(), 0.25);
        raw.insert("REPLY_FAST".into(), 0.15);
        raw.insert("DELEGATE_ARTIFACT".into(), 0.60);

        let mut answers = HashMap::new();
        answers.insert(
            "gate_action".into(),
            DecisionAnswer::Choice {
                status: AnswerStatus::Ok,
                choice: "DELEGATE_ARTIFACT".into(),
                raw_probabilities: raw.clone(),
                calibrated_probabilities: raw,
                entropy: 0.5,
            },
        );
        let mut biases = HashMap::new();
        biases.insert("gate_action".into(), LogitBias::Scalar(1.5));

        calibrate_and_apply_biases(&[q], &mut answers, &biases, 1.0, 0.0, &HashMap::new());
        if let DecisionAnswer::Choice {
            choice,
            calibrated_probabilities,
            ..
        } = &answers["gate_action"]
        {
            assert_eq!(choice, "DELEGATE_ARTIFACT");
            assert!(
                calibrated_probabilities["DELEGATE_ARTIFACT"] > 0.70,
                "positive scalar bias must boost DELEGATE_ARTIFACT rather than suppressing it"
            );
        } else {
            panic!("expected Choice");
        }
    }

    #[test]
    fn llm_as_jev_logprobs_linear_sum_prevents_concave_variant_inflation() {
        let mut tok_map = HashMap::new();
        tok_map.insert("1".into(), "IGNORE".into());
        tok_map.insert("2".into(), "REPLY_FAST".into());

        // Single token with p = 0.5 vs two variants ("1", " 1") each with p = 0.25 (sum = 0.5)
        let merged = vec![("1".into(), 0.5_f64.ln()), ("2".into(), 0.5_f64.ln())];
        let split = vec![
            ("1".into(), 0.25_f64.ln()),
            (" 1".into(), 0.25_f64.ln()),
            ("2".into(), 0.5_f64.ln()),
        ];
        let (d_merged, _) = extract_logprobs_distribution(&merged, &tok_map, 1.75);
        let (d_split, _) = extract_logprobs_distribution(&split, &tok_map, 1.75);
        assert!(
            (d_merged["IGNORE"] - d_split["IGNORE"]).abs() < 1e-9,
            "splitting probability mass across token variants must NOT inflate option probability"
        );

        // Model emitting `<think>` token triggers high unassigned_mass
        let leaked = vec![("<think>".into(), -0.05_f64), ("1".into(), -3.5_f64)];
        let (_, um2) = extract_logprobs_distribution(&leaked, &tok_map, 1.75);
        assert!(
            um2 > 0.90,
            "thinking token leakage must trigger high unassigned_mass"
        );
    }

    #[tokio::test]
    async fn llm_as_jev_partially_degrades_auxiliary_questions_without_dropping_gate_action() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Local mock HTTP server: answers `gate_action` with HTTP 200 logprobs, returns HTTP 500 for `salience`
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let resp = if req.contains("REPLY_FAST") {
                        let body = serde_json::json!({
                            "choices": [{
                                "logprobs": {
                                    "content": [{
                                        "top_logprobs": [
                                            { "token": "2", "logprob": -0.05 },
                                            { "token": "1", "logprob": -3.0 }
                                        ]
                                    }]
                                }
                            }]
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    } else {
                        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail".to_string()
                    };
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let provider = LlmAsJevProvider::new(
            format!("http://{addr}/v1/chat/completions"),
            String::new(),
            "qwen3-4b".into(),
            false,
            1.0,
            1.75,
            8,
            0.25,
            1.0,
            0.0,
        );
        let scope = ActiveScope::group("qq", "1001").unwrap();
        let out = provider
            .evaluate(DecisionEvalInput {
                context: DecisionContext {
                    scope,
                    trusted_meta: HashMap::new(),
                    untrusted_events: vec![],
                    media: vec![],
                    candidate_draft: None,
                },
                questions: vec![
                    DecisionQuestion::Choice {
                        name: "gate_action".into(),
                        instruction: "Pick action".into(),
                        options: vec!["IGNORE".into(), "REPLY_FAST".into()],
                        option_descriptions: HashMap::new(),
                        calibration_key: None,
                    },
                    DecisionQuestion::Score {
                        name: "salience".into(),
                        rubric: "Rate salience".into(),
                        levels: vec![crate::core::types::OrdinalLevel {
                            id: "LOW".into(),
                            label: "Low".into(),
                            value: 0.1,
                        }],
                        calibration_key: None,
                    },
                ],
                logit_biases: HashMap::new(),
                deadline: Some(Duration::from_secs(2)),
                cancel: CancellationToken::new(),
            })
            .await
            .expect("auxiliary failure must not fail healthy gate_action");

        match &out.answers["gate_action"] {
            DecisionAnswer::Choice { status, choice, .. } => {
                assert_eq!(*status, AnswerStatus::Ok);
                assert_eq!(choice, "REPLY_FAST");
            }
            _ => panic!("expected Choice for gate_action"),
        }
        match &out.answers["salience"] {
            DecisionAnswer::Score { status, .. } => {
                assert_eq!(*status, AnswerStatus::Degraded);
            }
            _ => panic!("expected Score for salience"),
        }
        let _ = server.await;
    }

    #[tokio::test]
    async fn systemone_provider_sends_native_payload_and_normalizes_score_and_vision() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(String::new()));
        let captured_srv = Arc::clone(&captured);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16_384];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            *captured_srv.lock().unwrap() = req;

            let body = serde_json::json!({
                "model": "subq-snap-1.3",
                "answers": {
                    "gate_action": {
                        "type": "choice",
                        "choice": "REPLY_FAST",
                        "probabilities": {
                            "IGNORE": 0.10,
                            "REPLY_FAST": 0.90
                        }
                    },
                    "use_memory": {
                        "type": "noul",
                        "noul": 0.995
                    },
                    "salience": {
                        "type": "score",
                        "score": 1.70,
                        "probabilities": {
                            "0": 0.10,
                            "1": 0.40,
                            "2": 0.10,
                            "3": 0.40
                        }
                    },
                    "inspect_vision": {
                        "type": "noul",
                        "noul": 0.88
                    }
                }
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let provider = JevApiProvider::new(
            format!("http://{addr}/v1/systemone"),
            "test-key".into(),
            1.0,
            0.0,
        )
        .with_model("subq-snap-1.3")
        .with_supports_vision(true);

        let scope = ActiveScope::group("qq", "591789178").unwrap();
        let out = provider
            .evaluate(DecisionEvalInput {
                context: DecisionContext {
                    scope,
                    trusted_meta: HashMap::new(),
                    untrusted_events: vec![],
                    media: vec![crate::core::types::DecisionMediaPart {
                        phash: "abc".into(),
                        mime_type: "image/png".into(),
                        data_or_url: "data:image/png;base64,iVBORw0KGgo=".into(),
                    }],
                    candidate_draft: None,
                },
                questions: vec![
                    DecisionQuestion::Choice {
                        name: "gate_action".into(),
                        instruction: "Pick action".into(),
                        options: vec!["IGNORE".into(), "REPLY_FAST".into()],
                        option_descriptions: HashMap::new(),
                        calibration_key: None,
                    },
                    DecisionQuestion::Predicate {
                        name: "use_memory".into(),
                        condition: "Needs memory?".into(),
                        calibration_key: None,
                    },
                    DecisionQuestion::Score {
                        name: "salience".into(),
                        rubric: "Rate salience".into(),
                        levels: vec![
                            crate::core::types::OrdinalLevel {
                                id: "NOISE".into(),
                                label: "Chatter".into(),
                                value: 0.1,
                            },
                            crate::core::types::OrdinalLevel {
                                id: "NOTABLE".into(),
                                label: "Notable".into(),
                                value: 0.5,
                            },
                            crate::core::types::OrdinalLevel {
                                id: "MAJOR".into(),
                                label: "Life event".into(),
                                value: 0.9,
                            },
                            crate::core::types::OrdinalLevel {
                                id: "EXPLICIT".into(),
                                label: "Explicit remember".into(),
                                value: 1.0,
                            },
                        ],
                        calibration_key: None,
                    },
                    DecisionQuestion::Predicate {
                        name: "inspect_vision".into(),
                        condition: "Error screenshot?".into(),
                        calibration_key: None,
                    },
                ],
                logit_biases: HashMap::new(),
                deadline: Some(Duration::from_secs(2)),
                cancel: CancellationToken::new(),
            })
            .await
            .expect("SystemOne evaluation must succeed");

        let _ = server.await;
        let raw_req = captured.lock().unwrap().clone();
        let body_str = raw_req.split("\r\n\r\n").nth(1).unwrap_or("");
        let req_json: serde_json::Value = serde_json::from_str(body_str).unwrap();
        assert_eq!(req_json["model"], "subq-snap-1.3");
        assert_eq!(req_json["questions"]["use_memory"]["type"], "noul");
        assert_eq!(
            req_json["questions"]["gate_action"]["criteria"]["REPLY_FAST"],
            serde_json::Value::Null
        );
        assert_eq!(req_json["images"][0]["mediaType"], "image/png");
        assert_eq!(req_json["images"][0]["base64"], "iVBORw0KGgo=");

        match &out.answers["gate_action"] {
            DecisionAnswer::Choice { choice, .. } => assert_eq!(choice, "REPLY_FAST"),
            _ => panic!("expected Choice"),
        }
        match &out.answers["use_memory"] {
            DecisionAnswer::Predicate {
                raw_probability, ..
            } => assert!(*raw_probability > 0.99),
            _ => panic!("expected Predicate"),
        }
        match &out.answers["salience"] {
            DecisionAnswer::Score {
                score,
                level_probabilities,
                ..
            } => {
                // 0.10*0.1 + 0.40*0.5 + 0.10*0.9 + 0.40*1.0 = 0.70 (NOT raw 1.70!)
                assert!(
                    (*score - 0.70).abs() < 1e-6,
                    "expected normalized weighted score 0.70, got {score}"
                );
                assert!((level_probabilities["EXPLICIT"] - 0.40).abs() < 1e-6);
            }
            _ => panic!("expected Score"),
        }
        match &out.answers["inspect_vision"] {
            DecisionAnswer::Predicate {
                status,
                raw_probability,
                ..
            } => {
                assert_eq!(*status, AnswerStatus::Ok);
                assert!((*raw_probability - 0.88).abs() < 1e-6);
            }
            _ => panic!("expected Predicate"),
        }
    }

    #[tokio::test]
    async fn openai_decisions_provider_uses_official_wire_schema_and_parses_answers_array() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(String::new()));
        let captured_srv = Arc::clone(&captured);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16_384];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            *captured_srv.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_string();

            let body = serde_json::json!({
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "type": "choice",
                        "name": "gate_action",
                        "choice": "REPLY_FAST",
                        "probabilities": [
                            {"value": "IGNORE", "probability": 0.15},
                            {"value": "REPLY_FAST", "probability": 0.85}
                        ]
                    },
                    {
                        "type": "score",
                        "name": "salience",
                        "score": 1.0,
                        "probabilities": [
                            {"label": "Chatter", "value": 0, "probability": 0.2},
                            {"label": "Explicit remember", "value": 1, "probability": 0.8}
                        ]
                    }
                ]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let provider = OpenAiDecisionsProvider::new(
            format!("http://{addr}/v1/decisions"),
            "test-key".into(),
            "gpt-6-luna".into(),
            1.0,
            0.0,
        );
        let scope = ActiveScope::group("qq", "1001").unwrap();
        let out = provider
            .evaluate(DecisionEvalInput {
                context: DecisionContext {
                    scope,
                    trusted_meta: HashMap::new(),
                    untrusted_events: vec![],
                    media: vec![],
                    candidate_draft: None,
                },
                questions: vec![
                    DecisionQuestion::Choice {
                        name: "gate_action".into(),
                        instruction: "Pick one".into(),
                        options: vec!["IGNORE".into(), "REPLY_FAST".into()],
                        option_descriptions: HashMap::new(),
                        calibration_key: None,
                    },
                    DecisionQuestion::Score {
                        name: "salience".into(),
                        rubric: "Rate salience".into(),
                        levels: vec![
                            crate::core::types::OrdinalLevel {
                                id: "NOISE".into(),
                                label: "Chatter".into(),
                                value: 0.1,
                            },
                            crate::core::types::OrdinalLevel {
                                id: "EXPLICIT".into(),
                                label: "Explicit remember".into(),
                                value: 1.0,
                            },
                        ],
                        calibration_key: None,
                    },
                ],
                logit_biases: HashMap::new(),
                deadline: Some(Duration::from_secs(2)),
                cancel: CancellationToken::new(),
            })
            .await
            .expect("OpenAI Decisions evaluation must succeed");

        let _ = server.await;
        let raw_req = captured.lock().unwrap().clone();
        let body_str = raw_req.split("\r\n\r\n").nth(1).unwrap_or("");
        let req_json: serde_json::Value = serde_json::from_str(body_str).unwrap();
        assert_eq!(req_json["questions"][0]["instructions"], "Pick one");
        assert_eq!(req_json["questions"][0]["choices"][1], "REPLY_FAST");
        assert_eq!(req_json["questions"][1]["instructions"], "Rate salience");
        assert_eq!(req_json["questions"][1]["levels"][0]["label"], "Chatter");

        match &out.answers["gate_action"] {
            DecisionAnswer::Choice {
                choice,
                raw_probabilities,
                ..
            } => {
                assert_eq!(choice, "REPLY_FAST");
                assert!((raw_probabilities["REPLY_FAST"] - 0.85).abs() < 1e-6);
            }
            _ => panic!("expected Choice"),
        }
        match &out.answers["salience"] {
            DecisionAnswer::Score { score, .. } => {
                // 0.2*0.1 + 0.8*1.0 = 0.82
                assert!((*score - 0.82).abs() < 1e-6, "got {score}");
            }
            _ => panic!("expected Score"),
        }
    }
}
