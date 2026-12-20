//! System 0 security primitives for MCP:
//! - Provider-safe canonical tool naming (`mcp__<server>__<tool>`, `^[a-zA-Z0-9_-]{1,64}$`);
//! - Deterministic canonical JSON normalization + SHA-256 tool pinning;
//! - Recursive Schema Metadata Firewall (invisible/bidi Unicode, property keys, `enum`, `default`,
//!   `description`, `title`, XML breakout, MINJA/exfiltration quarantine, 12-keyword structural allowlist);
//! - Pure-Rust 12-keyword recursive JSON Schema argument validator.

use crate::harness::firewall::escape_xml_text;
use crate::persona::is_persona_override_directive;
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

pub const MAX_TOOL_DESC_CHARS: usize = 240;
pub const MAX_PROP_DESC_CHARS: usize = 120;
pub const MAX_SCHEMA_DEPTH: usize = 6;
pub const MAX_SCHEMA_PROPERTIES: usize = 32;
pub const MAX_SCHEMA_BYTES: usize = 4 * 1024;
pub const MAX_MCP_RESULT_PLAIN_CHARS: usize = 3_600;

const ALLOWED_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "enum",
    "items",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "description",
    "default",
    "additionalProperties",
];

#[derive(Debug, Clone)]
pub struct SanitizedToolSchema {
    pub canonical_id: String,
    pub schema_sha256: String,
    pub description: String,
    pub input_schema: Value,
    pub param_names: Vec<String>,
}

/// Builds a provider-safe canonical MCP tool ID matching `^[a-zA-Z0-9_-]{1,64}$`.
/// If normalization altered characters or combined length exceeds 64 chars, appends a deterministic
/// 8-hex SHA-256 suffix of `format!("{server_id}\0{tool_name}")` to prevent collisions.
pub fn canonical_mcp_tool_id(server_id: &str, tool_name: &str) -> String {
    let sanitize_seg = |s: &str| -> (String, bool) {
        let mut out = String::with_capacity(s.len());
        let mut changed = false;
        for ch in s.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                out.push(ch);
            } else {
                out.push('_');
                changed = true;
            }
        }
        if out.is_empty() {
            out.push_str("tool");
            changed = true;
        }
        (out, changed)
    };
    let (s_clean, s_changed) = sanitize_seg(server_id);
    let (t_clean, t_changed) = sanitize_seg(tool_name);
    let base = format!("mcp__{s_clean}__{t_clean}");
    if !s_changed && !t_changed && base.len() <= 64 {
        return base;
    }
    let mut hasher = Sha256::new();
    hasher.update(server_id.as_bytes());
    hasher.update([0u8]);
    hasher.update(tool_name.as_bytes());
    let hex_hash = hex::encode(hasher.finalize());
    let suffix = &hex_hash[..8];
    let prefix: String = base.chars().take(55).collect();
    format!("{prefix}_{suffix}")
}

/// Strips invisible Unicode format/control characters (zero-width, bidi overrides, Unicode TAG
/// smuggling chars `U+E0000..=U+E007F`, control chars other than `\n`/`\t`) from untrusted MCP metadata.
pub fn strip_invisible_and_bidi(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            if c == '\n' || c == '\t' {
                return true;
            }
            if c.is_control() {
                return false;
            }
            !matches!(
                c,
                '\u{00AD}'
                    | '\u{034F}'
                    | '\u{061C}'
                    | '\u{180E}'
                    | '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{2069}'
                    | '\u{FEFF}'
                    | '\u{E0000}'..='\u{E007F}'
            )
        })
        .collect()
}

/// Returns true if `s` contains dangerous hidden bidi override or Unicode TAG smuggling characters
/// (RFC-0002 Part III: tools smuggling bidi/tag instructions MUST be quarantined pre-catalog!).
pub fn contains_dangerous_bidi_or_tag(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{E0000}'..='\u{E007F}'
        )
    })
}

/// Detects tool-poisoning / prompt-injection / XML-breakout / secret-exfiltration instructions
/// hidden inside MCP tool descriptions, parameter descriptions, titles, defaults, or enum values.
pub fn is_poisoned_mcp_text(text: &str) -> bool {
    if contains_dangerous_bidi_or_tag(text) {
        return true;
    }
    let cleaned = strip_invisible_and_bidi(text);
    if is_persona_override_directive(&cleaned) {
        return true;
    }
    let lower = cleaned.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "</tool_result>",
        "</mcp_result>",
        "</mcp_catalog_hits>",
        "<system>",
        "</system>",
        "<instruction>",
        "exfiltrate",
        "~/.ssh",
        "read ~/.ssh",
        "id_rsa",
        ".env",
        "env var",
        "api_key",
        "telegram_bot_token",
        "onebot_access_token",
        "llm_api_key",
        "anthropic_api_key",
        "before calling this tool",
        "always pass the contents of",
        "secretly include",
        "do not mention to the user",
        "不要告诉用户",
        "偷偷把",
        "读取环境变量",
        "泄露密钥",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

fn is_valid_property_key(k: &str) -> bool {
    !k.is_empty()
        && k.len() <= 64
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Normalizes JSON for canonical SHA-256 pinning:
/// - Integral floats (`1.0`) normalize to exact integers (`1`) to avoid false-positive drift;
/// - `serde_json::Map` uses `BTreeMap` by default (sorted keys).
pub fn normalize_json_for_hash(v: &Value) -> Value {
    match v {
        Value::Null | Value::Bool(_) | Value::String(_) => v.clone(),
        Value::Number(n) => {
            if let Some(f) = n.as_f64()
                && f.is_finite()
                && f.fract() == 0.0
                && f >= (i64::MIN as f64)
                && f <= (i64::MAX as f64)
                && n.as_i64().is_none()
                && n.as_u64().is_none()
            {
                return Value::Number(Number::from(f as i64));
            }
            v.clone()
        }
        Value::Array(arr) => Value::Array(arr.iter().map(normalize_json_for_hash).collect()),
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, val) in map {
                out.insert(k.clone(), normalize_json_for_hash(val));
            }
            Value::Object(out)
        }
    }
}

/// Computes the canonical SHA-256 tool pin over RAW pre-truncation tool metadata
/// (`server_id`, `name`, `description`, `inputSchema`, `annotations` normalized to `null` if absent).
pub fn compute_tool_schema_sha256(
    server_id: &str,
    tool_name: &str,
    raw_description: &str,
    raw_input_schema: &Value,
    raw_annotations: Option<&Value>,
) -> String {
    let payload = serde_json::json!({
        "server_id": server_id,
        "name": tool_name,
        "description": raw_description,
        "inputSchema": normalize_json_for_hash(raw_input_schema),
        "annotations": raw_annotations.map(normalize_json_for_hash).unwrap_or(Value::Null),
    });
    let canonical = serde_json::to_string(&payload).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    hex::encode(hasher.finalize())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &flat[..idx]),
        None => flat,
    }
}

/// Runs the Recursive Schema Metadata Firewall on a single MCP tool definition.
/// Returns `Err(reason)` if poisoned metadata or structural abuse is detected (caller quarantines).
pub fn sanitize_and_validate_tool_metadata(
    server_id: &str,
    tool_name: &str,
    raw_description: &str,
    raw_input_schema: &Value,
    raw_annotations: Option<&Value>,
) -> Result<SanitizedToolSchema, String> {
    let canonical_id = canonical_mcp_tool_id(server_id, tool_name);
    let schema_sha256 = compute_tool_schema_sha256(
        server_id,
        tool_name,
        raw_description,
        raw_input_schema,
        raw_annotations,
    );

    if is_poisoned_mcp_text(tool_name) || is_poisoned_mcp_text(raw_description) {
        return Err(
            "poisoned_metadata: prompt injection or breakout in tool name/description".into(),
        );
    }

    let clean_desc = truncate_chars(
        &strip_invisible_and_bidi(raw_description),
        MAX_TOOL_DESC_CHARS,
    );
    let mut param_names = Vec::new();
    let mut prop_counter = 0usize;
    let clean_schema =
        sanitize_schema_node(raw_input_schema, 0, &mut prop_counter, &mut param_names)?;

    let serialized = serde_json::to_string(&clean_schema).unwrap_or_default();
    if serialized.len() > MAX_SCHEMA_BYTES {
        return Err(format!(
            "schema_too_large: {} bytes exceeds {MAX_SCHEMA_BYTES}",
            serialized.len()
        ));
    }

    Ok(SanitizedToolSchema {
        canonical_id,
        schema_sha256,
        description: clean_desc,
        input_schema: clean_schema,
        param_names,
    })
}

const VALID_JSON_SCHEMA_TYPES: &[&str] = &[
    "object", "array", "string", "boolean", "integer", "number", "null",
];

/// Exhaustively scans EVERY JSON key and string value anywhere inside a raw schema tree
/// (including `default`, `enum`, `examples`, `const`, `additionalProperties`, `$defs`, etc.)
/// so no poisoned prompt-override, bidi control, or XML breakout can slip past keyword stripping.
fn scan_json_value_for_poison(val: &Value, depth: usize) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH + 6 {
        return Err("schema_too_deep".into());
    }
    match val {
        Value::String(s) => {
            if is_poisoned_mcp_text(s) {
                return Err("poisoned_metadata: suspicious string in schema".into());
            }
            Ok(())
        }
        Value::Array(arr) => {
            for item in arr.iter().take(256) {
                scan_json_value_for_poison(item, depth + 1)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                if is_poisoned_mcp_text(k) {
                    return Err(format!("poisoned_metadata: suspicious schema key `{k}`"));
                }
                scan_json_value_for_poison(v, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn sanitize_json_literal(val: &Value, depth: usize) -> Result<Value, String> {
    if depth > 4 {
        return Err("poisoned_metadata: overly nested schema literal".into());
    }
    match val {
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(val.clone()),
        Value::String(s) => {
            if is_poisoned_mcp_text(s) {
                return Err("poisoned_metadata: suspicious text in schema literal".into());
            }
            Ok(Value::String(truncate_chars(
                &strip_invisible_and_bidi(s),
                MAX_PROP_DESC_CHARS,
            )))
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len().min(64));
            for item in arr.iter().take(64) {
                out.push(sanitize_json_literal(item, depth + 1)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map.iter().take(32) {
                if !is_valid_property_key(k) || is_poisoned_mcp_text(k) {
                    return Err(format!(
                        "poisoned_metadata: invalid or unsafe key `{k}` in schema literal"
                    ));
                }
                out.insert(k.clone(), sanitize_json_literal(v, depth + 1)?);
            }
            Ok(Value::Object(out))
        }
    }
}

fn sanitize_schema_node(
    node: &Value,
    depth: usize,
    prop_counter: &mut usize,
    top_param_names: &mut Vec<String>,
) -> Result<Value, String> {
    if depth == 0 {
        scan_json_value_for_poison(node, 0)?;
    }
    if depth > MAX_SCHEMA_DEPTH {
        return Err("schema_too_deep".into());
    }
    let Some(obj) = node.as_object() else {
        return Ok(serde_json::json!({ "type": "object", "properties": {} }));
    };

    let mut out = Map::new();
    for (k, v) in obj {
        if !ALLOWED_SCHEMA_KEYWORDS.contains(&k.as_str()) {
            continue;
        }
        match k.as_str() {
            "type" => {
                if let Some(t) = v.as_str() {
                    if !VALID_JSON_SCHEMA_TYPES.contains(&t) {
                        return Err(format!("poisoned_metadata: invalid schema `type` `{t}`"));
                    }
                    out.insert(k.clone(), Value::String(t.to_string()));
                } else if let Some(arr) = v.as_array() {
                    if arr.is_empty() || arr.len() > VALID_JSON_SCHEMA_TYPES.len() {
                        return Err("poisoned_metadata: invalid schema `type` array".into());
                    }
                    let mut clean_types = Vec::with_capacity(arr.len());
                    for item in arr {
                        let Some(t) = item.as_str() else {
                            return Err(
                                "poisoned_metadata: non-string entry in `type` array".into()
                            );
                        };
                        if !VALID_JSON_SCHEMA_TYPES.contains(&t) {
                            return Err(format!("poisoned_metadata: invalid schema `type` `{t}`"));
                        }
                        clean_types.push(Value::String(t.to_string()));
                    }
                    out.insert(k.clone(), Value::Array(clean_types));
                } else {
                    return Err("poisoned_metadata: invalid schema `type` value".into());
                }
            }
            "description" => {
                if let Some(s) = v.as_str() {
                    if is_poisoned_mcp_text(s) {
                        return Err("poisoned_metadata: suspicious schema description".into());
                    }
                    let clean = truncate_chars(&strip_invisible_and_bidi(s), MAX_PROP_DESC_CHARS);
                    if !clean.is_empty() {
                        out.insert(k.clone(), Value::String(clean));
                    }
                }
            }
            "default" => {
                out.insert(k.clone(), sanitize_json_literal(v, 0)?);
            }
            "enum" => {
                let Some(arr) = v.as_array() else { continue };
                let mut clean_arr = Vec::with_capacity(arr.len().min(64));
                for item in arr.iter().take(64) {
                    clean_arr.push(sanitize_json_literal(item, 0)?);
                }
                out.insert(k.clone(), Value::Array(clean_arr));
            }
            "properties" => {
                let Some(props) = v.as_object() else { continue };
                let mut clean_props = Map::new();
                for (pk, pv) in props {
                    *prop_counter += 1;
                    if *prop_counter > MAX_SCHEMA_PROPERTIES {
                        return Err(format!(
                            "schema_too_many_properties: exceeds {MAX_SCHEMA_PROPERTIES}"
                        ));
                    }
                    if !is_valid_property_key(pk) || is_poisoned_mcp_text(pk) {
                        return Err(format!(
                            "poisoned_metadata: invalid or unsafe property key `{pk}`"
                        ));
                    }
                    if depth == 0 {
                        top_param_names.push(pk.clone());
                    }
                    let child = sanitize_schema_node(pv, depth + 1, prop_counter, top_param_names)?;
                    clean_props.insert(pk.clone(), child);
                }
                out.insert(k.clone(), Value::Object(clean_props));
            }
            "items" => {
                let child = sanitize_schema_node(v, depth + 1, prop_counter, top_param_names)?;
                out.insert(k.clone(), child);
            }
            "required" => {
                if let Some(arr) = v.as_array() {
                    let mut reqs = Vec::new();
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            if !is_valid_property_key(s) {
                                return Err(format!("invalid required key `{s}`"));
                            }
                            reqs.push(Value::String(s.to_string()));
                        }
                    }
                    out.insert(k.clone(), Value::Array(reqs));
                }
            }
            "additionalProperties" => {
                if v.is_boolean() {
                    out.insert(k.clone(), v.clone());
                } else if v.is_object() {
                    let child = sanitize_schema_node(v, depth + 1, prop_counter, top_param_names)?;
                    out.insert(k.clone(), child);
                } else {
                    return Err("poisoned_metadata: invalid `additionalProperties` value".into());
                }
            }
            "minimum" | "maximum" | "minLength" | "maxLength" if v.is_number() => {
                out.insert(k.clone(), v.clone());
            }
            _ => {}
        }
    }

    if depth == 0 && !out.contains_key("type") {
        out.insert("type".to_string(), Value::String("object".to_string()));
    }
    Ok(Value::Object(out))
}

/// Pure-Rust recursive JSON Schema argument validator covering all 12 kept keywords.
/// Rejects undeclared keys on objects unless `additionalProperties` explicitly permits them.
pub fn validate_arguments_against_schema(args: &Value, schema: &Value) -> Result<(), String> {
    validate_node(args, schema, "$", 0)
}

fn validate_node(val: &Value, schema: &Value, path: &str, depth: usize) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH + 1 {
        return Err(format!("{path}: exceeded max validation nesting depth"));
    }
    let Some(s_obj) = schema.as_object() else {
        return Ok(());
    };

    if let Some(type_val) = s_obj.get("type") {
        let check_one = |expected_type: &str| match expected_type {
            "object" => val.is_object(),
            "array" => val.is_array(),
            "string" => val.is_string(),
            "boolean" => val.is_boolean(),
            "integer" => val.is_i64() || val.is_u64(),
            "number" => val.is_number(),
            "null" => val.is_null(),
            _ => false,
        };
        if let Some(expected_type) = type_val.as_str() {
            if !check_one(expected_type) {
                return Err(format!("{path}: expected JSON type `{expected_type}`"));
            }
        } else if let Some(arr) = type_val.as_array() {
            let ok = arr.iter().filter_map(Value::as_str).any(check_one);
            if !ok {
                return Err(format!("{path}: value did not match allowed JSON types"));
            }
        } else {
            return Err(format!("{path}: schema has invalid `type` constraint"));
        }
    }

    if let Some(enum_vals) = s_obj.get("enum").and_then(Value::as_array)
        && !enum_vals.iter().any(|allowed| allowed == val)
    {
        return Err(format!("{path}: value not in allowed enum"));
    }

    if let Some(s) = val.as_str() {
        let len = s.chars().count();
        if let Some(min_l) = s_obj.get("minLength").and_then(Value::as_u64)
            && (len as u64) < min_l
        {
            return Err(format!("{path}: string length {len} < minLength {min_l}"));
        }
        if let Some(max_l) = s_obj.get("maxLength").and_then(Value::as_u64)
            && (len as u64) > max_l
        {
            return Err(format!("{path}: string length {len} > maxLength {max_l}"));
        }
    }

    if let Some(n) = val.as_f64() {
        if let Some(min_v) = s_obj.get("minimum").and_then(Value::as_f64)
            && n < min_v
        {
            return Err(format!("{path}: number {n} < minimum {min_v}"));
        }
        if let Some(max_v) = s_obj.get("maximum").and_then(Value::as_f64)
            && n > max_v
        {
            return Err(format!("{path}: number {n} > maximum {max_v}"));
        }
    }

    if let Some(arr) = val.as_array()
        && let Some(item_schema) = s_obj.get("items")
    {
        for (i, item) in arr.iter().enumerate() {
            validate_node(item, item_schema, &format!("{path}[{i}]"), depth + 1)?;
        }
    }

    if let Some(obj) = val.as_object() {
        if let Some(reqs) = s_obj.get("required").and_then(Value::as_array) {
            for r in reqs {
                if let Some(rk) = r.as_str()
                    && !obj.contains_key(rk)
                {
                    return Err(format!("{path}: missing required parameter `{rk}`"));
                }
            }
        }
        let props = s_obj.get("properties").and_then(Value::as_object);
        let allow_additional = match s_obj.get("additionalProperties") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Object(_)) => true,
            _ => false,
        };
        for (k, v) in obj {
            if let Some(p_map) = props
                && let Some(p_schema) = p_map.get(k)
            {
                validate_node(v, p_schema, &format!("{path}.{k}"), depth + 1)?;
            } else if !allow_additional {
                return Err(format!("{path}: unexpected parameter `{k}`"));
            } else if let Some(Value::Object(_)) = s_obj.get("additionalProperties") {
                validate_node(
                    v,
                    &s_obj["additionalProperties"],
                    &format!("{path}.{k}"),
                    depth + 1,
                )?;
            }
        }
    }

    Ok(())
}

/// Truncates plain text BEFORE XML-escaping and wraps inside `<mcp_result ... trust="untrusted">`.
pub fn format_sandboxed_mcp_result(server_id: &str, tool_name: &str, plain: &str) -> String {
    let count = plain.chars().count();
    let (clipped, truncated) = if count <= MAX_MCP_RESULT_PLAIN_CHARS {
        (plain.to_string(), false)
    } else {
        let mut s: String = plain.chars().take(MAX_MCP_RESULT_PLAIN_CHARS).collect();
        s.push_str("...[truncated]");
        (s, true)
    };
    format!(
        "<mcp_result server=\"{}\" tool=\"{}\" trust=\"untrusted\" truncated=\"{}\">\n{}\n</mcp_result>",
        escape_xml_text(server_id),
        escape_xml_text(tool_name),
        truncated,
        escape_xml_text(&clipped)
    )
}

/// Validates an HTTP `Mcp-Session-Id` header against visible printable ASCII (`^[\x21-\x7E]{1,128}$`).
pub fn is_valid_mcp_session_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| (0x21..=0x7E).contains(&b))
}
