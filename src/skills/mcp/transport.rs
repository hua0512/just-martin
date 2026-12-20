//! Native MCP 2025-11 JSON-RPC 2.0 Transports (`StdioTransport` & `StreamableHttpTransport`)
//! plus an in-memory `MockMcpTransport` for deterministic unit and eval suites.
//!
//! Security invariants:
//! - Zero `unsafe` code (`unsafe_code = "forbid"`).
//! - `StdioTransport`: `Command::env_clear()` + minimal OS baseline + explicit allowlisted `envPass`/`env`,
//!   concurrent bounded `stderr` drain (prevents OS pipe deadlock), multiplexed `stdout` reader (`<= 1 MiB` line),
//!   `kill_on_drop(true)` + graceful `stdin`-close `<= 1.5s` EOF wait before `kill()`.
//! - `StreamableHttpTransport`: `ScopeFirewall::assert_mcp_url_safe` re-verified on connect/reconnect
//!   (hard loopback pinning when `allowLocalhost == true`), `Mcp-Session-Id` validation,
//!   JSON + SSE dual-mode parsing (`<= 64 KiB` line, `<= 512 KiB` body), `notifications/cancelled`,
//!   and HTTP `DELETE` on session close.

use crate::harness::firewall::ScopeFirewall;
use crate::skills::mcp::security::is_valid_mcp_session_id;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, oneshot};
use tokio_util::sync::CancellationToken;

const MCP_PROTOCOL_VERSION: &str = "2025-11-25";
const MAX_STDIO_LINE_BYTES: usize = 1024 * 1024; // 1 MiB
const MAX_HTTP_BODY_BYTES: usize = 512 * 1024; // 512 KiB
const MAX_SSE_LINE_BYTES: usize = 64 * 1024; // 64 KiB

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpRawTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Value,
    #[serde(default)]
    pub annotations: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpContentBlock {
    Text {
        text: String,
    },
    Image {
        data: String,
        #[serde(rename = "mimeType")]
        mime_type: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone)]
pub struct McpCallResult {
    pub is_error: bool,
    pub content_text: String,
}

#[async_trait]
pub trait McpTransport: Send + Sync {
    async fn initialize(&self, timeout: Duration) -> Result<(), String>;
    async fn list_tools(&self, timeout: Duration) -> Result<Vec<McpRawTool>, String>;
    async fn call_tool(
        &self,
        tool_name: &str,
        arguments: Value,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<McpCallResult, String>;
    async fn ping(&self, _timeout: Duration) -> Result<(), String> {
        if self.is_alive() {
            Ok(())
        } else {
            Err("MCP transport not alive".to_string())
        }
    }
    async fn read_resource(
        &self,
        _uri: &str,
        _timeout: Duration,
        _cancel: CancellationToken,
    ) -> Result<String, String> {
        Err("resources/read not supported by transport".to_string())
    }
    fn is_alive(&self) -> bool;
    fn take_tools_list_changed(&self) -> bool {
        false
    }
    async fn close(&self);
}

fn parse_mcp_resource_result(val: Value) -> Result<String, String> {
    let mut parts = Vec::new();
    if let Some(arr) = val.get("contents").and_then(Value::as_array) {
        for item in arr {
            if let Some(t) = item.get("text").and_then(Value::as_str)
                && !t.trim().is_empty()
            {
                parts.push(t.to_string());
            } else if let Some(b64) = item.get("blob").and_then(Value::as_str) {
                let approx = b64.len() * 3 / 4;
                parts.push(format!("[mcp_resource_blob bytes~{approx} omitted]"));
            }
        }
    }
    Ok(parts.join("\n"))
}

pub(crate) fn parse_mcp_call_result(val: Value) -> Result<McpCallResult, String> {
    let is_error = val.get("isError").and_then(Value::as_bool).unwrap_or(false);
    let mut parts = Vec::new();
    if let Some(arr) = val.get("content").and_then(Value::as_array) {
        for item in arr {
            let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "text" => {
                    if let Some(t) = item.get("text").and_then(Value::as_str)
                        && !t.trim().is_empty()
                    {
                        parts.push(t.to_string());
                    }
                }
                "image" => {
                    let raw_b64 = item.get("data").and_then(Value::as_str).unwrap_or("");
                    let max_b64_len = (crate::skills::web_read::MAX_IMAGE_BYTES * 4 / 3) + 64;
                    if raw_b64.is_empty() || raw_b64.len() > max_b64_len {
                        parts.push("[mcp_image_omitted: exceeds 4 MiB cap]".to_string());
                    } else if let Some(bytes) = crate::skills::web_read::decode_base64(raw_b64)
                        && bytes.len() <= crate::skills::web_read::MAX_IMAGE_BYTES
                        && let Some(sniffed_mime) =
                            crate::skills::web_read::sniff_image_mime(&bytes)
                    {
                        parts.push(format!(
                            "[mcp_image mime={sniffed_mime} bytes={}]",
                            bytes.len()
                        ));
                    } else {
                        parts.push(
                            "[mcp_image_omitted: failed magic-byte image validation]".to_string(),
                        );
                    }
                }
                "resource" => {
                    if let Some(txt) = item
                        .get("resource")
                        .and_then(|r| r.get("text"))
                        .and_then(Value::as_str)
                    {
                        parts.push(txt.to_string());
                    } else {
                        parts.push("[mcp_resource_omitted]".to_string());
                    }
                }
                _ => {
                    parts.push("[mcp_content_omitted]".to_string());
                }
            }
        }
    } else if let Some(s) = val.as_str() {
        parts.push(s.to_string());
    }
    Ok(McpCallResult {
        is_error,
        content_text: parts.join("\n"),
    })
}

fn parse_tools_list_result(val: Value) -> Result<Vec<McpRawTool>, String> {
    let arr = val
        .get("tools")
        .and_then(Value::as_array)
        .ok_or_else(|| "MCP tools/list missing `tools` array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let tool: McpRawTool =
            serde_json::from_value(item.clone()).map_err(|e| format!("invalid tool entry: {e}"))?;
        out.push(tool);
    }
    Ok(out)
}

// =============================================================================
// 1. StdioTransport (Cross-platform env_clear + stderr drain + multiplexed stdout)
// =============================================================================

type PendingRpcMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

pub struct StdioTransport {
    server_id: String,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    child: Mutex<Option<Child>>,
    pending: PendingRpcMap,
    next_id: AtomicU64,
    alive: Arc<AtomicBool>,
    tools_changed: Arc<AtomicBool>,
    reader_task: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    stderr_task: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        if let Ok(mut g) = self.reader_task.lock()
            && let Some(h) = g.take()
        {
            h.abort();
        }
        if let Ok(mut g) = self.stderr_task.lock()
            && let Some(h) = g.take()
        {
            h.abort();
        }
    }
}

impl StdioTransport {
    pub fn spawn(
        server_id: &str,
        command: &str,
        args: &[String],
        env_pass: &[String],
        extra_env: &HashMap<String, String>,
    ) -> Result<Self, String> {
        let lower_cmd = command.to_ascii_lowercase();
        if lower_cmd.ends_with(".cmd") || lower_cmd.ends_with(".bat") || lower_cmd == "npx" {
            tracing::warn!(
                server = server_id,
                command,
                "MCP stdio server uses a shell/batch wrapper; prefer invoking direct binaries (`node`, `uv`, executable path) for clean process teardown"
            );
        }

        let mut cmd = Command::new(command);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .env_clear();

        // Minimal safe OS runtime baseline (NEVER inherits bot/LLM .env secrets!)
        #[cfg(windows)]
        const OS_BASELINE_ENVS: &[&str] = &[
            "PATH",
            "SYSTEMROOT",
            "COMSPEC",
            "PATHEXT",
            "TEMP",
            "TMP",
            "SystemDrive",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
        ];
        #[cfg(not(windows))]
        const OS_BASELINE_ENVS: &[&str] = &["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"];

        for key in OS_BASELINE_ENVS {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        for key in env_pass {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn MCP stdio `{server_id}` ({command}): {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "MCP stdio child missing stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "MCP stdio child missing stdout".to_string())?;
        let stderr = child.stderr.take();

        let pending: PendingRpcMap = Arc::new(Mutex::new(HashMap::new()));
        let stdin_shared = Arc::new(Mutex::new(Some(stdin)));
        let alive = Arc::new(AtomicBool::new(true));
        let tools_changed = Arc::new(AtomicBool::new(false));

        // Concurrent bounded `stderr` drain task (prevents OS pipe buffer deadlock!)
        let stderr_task = stderr.map(|mut err_pipe| {
            let sid = server_id.to_string();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                loop {
                    match err_pipe.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let snippet = String::from_utf8_lossy(&buf[..n.min(512)]);
                            tracing::debug!(server = %sid, stderr = %snippet.trim(), "MCP stdio stderr");
                        }
                    }
                }
            })
        });

        // Multiplexed `stdout` NDJSON reader with strict 1 MiB line cap
        let pending_r = Arc::clone(&pending);
        let stdin_r = Arc::clone(&stdin_shared);
        let alive_r = Arc::clone(&alive);
        let changed_r = Arc::clone(&tools_changed);
        let sid_r = server_id.to_string();
        let reader_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut line_buf = Vec::with_capacity(4096);
            loop {
                line_buf.clear();
                match read_bounded_line(&mut reader, &mut line_buf, MAX_STDIO_LINE_BYTES).await {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = std::str::from_utf8(&line_buf).unwrap_or("").trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                            tracing::debug!(server = %sid_r, "ignoring non-JSON line from MCP stdio");
                            continue;
                        };
                        // Handle server notifications (`notifications/tools/list_changed`)
                        if msg.get("id").is_none() {
                            if msg.get("method").and_then(Value::as_str)
                                == Some("notifications/tools/list_changed")
                            {
                                changed_r.store(true, Ordering::SeqCst);
                            }
                            continue;
                        }
                        // Reject unsolicited server-to-client requests (`sampling/createMessage`,
                        // `roots/list`, etc.) with standard JSON-RPC -32601 so compliant servers never hang!
                        if msg.get("method").is_some() {
                            let method = msg
                                .get("method")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("");
                            tracing::warn!(
                                server = %sid_r,
                                method,
                                "rejecting unsolicited server-to-client MCP request with -32601"
                            );
                            if let Some(req_id) = msg.get("id").cloned() {
                                let err_frame = serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": {
                                        "code": -32601,
                                        "message": format!("Method not found: server-initiated `{method}` is unsupported")
                                    }
                                });
                                let stdin_w = Arc::clone(&stdin_r);
                                tokio::spawn(async move {
                                    if let Ok(mut line) = serde_json::to_string(&err_frame) {
                                        line.push('\n');
                                        let mut guard = stdin_w.lock().await;
                                        if let Some(ref mut s) = *guard {
                                            let _ = s.write_all(line.as_bytes()).await;
                                            let _ = s.flush().await;
                                        }
                                    }
                                });
                            }
                            continue;
                        }
                        if let Some(id) = msg.get("id").and_then(Value::as_u64) {
                            let tx = pending_r.lock().await.remove(&id);
                            if let Some(tx) = tx {
                                if let Some(err) = msg.get("error") {
                                    let emsg = err
                                        .get("message")
                                        .and_then(Value::as_str)
                                        .unwrap_or("MCP RPC error");
                                    let _ = tx.send(Err(emsg.to_string()));
                                } else {
                                    let _ = tx.send(Ok(msg
                                        .get("result")
                                        .cloned()
                                        .unwrap_or(Value::Null)));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!(server = %sid_r, error = %e, "MCP stdio stdout read terminated");
                        break;
                    }
                }
            }
            alive_r.store(false, Ordering::SeqCst);
            let mut map = pending_r.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err("MCP stdio server exited unexpectedly".to_string()));
            }
        });

        Ok(Self {
            server_id: server_id.to_string(),
            stdin: stdin_shared,
            child: Mutex::new(Some(child)),
            pending,
            next_id: AtomicU64::new(1),
            alive,
            tools_changed,
            reader_task: std::sync::Mutex::new(Some(reader_task)),
            stderr_task: std::sync::Mutex::new(stderr_task),
        })
    }

    async fn write_frame(&self, payload: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(payload).map_err(|e| e.to_string())?;
        line.push('\n');
        let mut guard = self.stdin.lock().await;
        let stdin = guard
            .as_mut()
            .ok_or_else(|| format!("MCP stdio `{}` closed", self.server_id))?;
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("MCP stdio write failed: {e}"))?;
        stdin
            .flush()
            .await
            .map_err(|e| format!("MCP stdio flush failed: {e}"))?;
        Ok(())
    }

    async fn send_rpc(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<Value, String> {
        if !self.is_alive() {
            return Err(format!("MCP stdio `{}` is not alive", self.server_id));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        let req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(e) = self.write_frame(&req).await {
            self.pending.lock().await.remove(&id);
            return Err(e);
        }

        let res = tokio::select! {
            _ = cancel.cancelled() => {
                self.pending.lock().await.remove(&id);
                let _ = self.write_frame(&serde_json::json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": { "requestId": id, "reason": "user_recalled_or_cancelled" }
                })).await;
                return Err("cancelled".to_string());
            }
            r = tokio::time::timeout(timeout, rx) => r,
        };
        match res {
            Ok(Ok(inner)) => inner,
            Ok(Err(_)) => Err(format!(
                "MCP stdio `{}` dropped response channel",
                self.server_id
            )),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                let _ = self
                    .write_frame(&serde_json::json!({
                        "jsonrpc": "2.0",
                        "method": "notifications/cancelled",
                        "params": { "requestId": id, "reason": "timeout" }
                    }))
                    .await;
                Err(format!(
                    "MCP stdio `{}` timed out after {}ms",
                    self.server_id,
                    timeout.as_millis()
                ))
            }
        }
    }
}

async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<usize> {
    let mut total = 0usize;
    loop {
        let avail = reader.fill_buf().await?;
        if avail.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if total + take > max_bytes {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "MCP line exceeded 1 MiB safety cap",
                ));
            }
            out.extend_from_slice(&avail[..take]);
            reader.consume(take);
            total += take;
            return Ok(total);
        }
        let n = avail.len();
        if total + n > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "MCP line exceeded 1 MiB safety cap",
            ));
        }
        out.extend_from_slice(avail);
        reader.consume(n);
        total += n;
    }
}

#[async_trait]
impl McpTransport for StdioTransport {
    async fn initialize(&self, timeout: Duration) -> Result<(), String> {
        let _ = self
            .send_rpc(
                "initialize",
                serde_json::json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": { "name": "just-martin", "version": env!("CARGO_PKG_VERSION") }
                }),
                timeout,
                CancellationToken::new(),
            )
            .await?;
        self.write_frame(&serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .await
    }

    async fn list_tools(&self, timeout: Duration) -> Result<Vec<McpRawTool>, String> {
        let val = self
            .send_rpc(
                "tools/list",
                serde_json::json!({}),
                timeout,
                CancellationToken::new(),
            )
            .await?;
        parse_tools_list_result(val)
    }

    async fn call_tool(
        &self,
        tool_name: &str,
        arguments: Value,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<McpCallResult, String> {
        let val = self
            .send_rpc(
                "tools/call",
                serde_json::json!({
                    "name": tool_name,
                    "arguments": arguments,
                }),
                timeout,
                cancel,
            )
            .await?;
        parse_mcp_call_result(val)
    }

    async fn ping(&self, timeout: Duration) -> Result<(), String> {
        let _ = self
            .send_rpc(
                "ping",
                serde_json::json!({}),
                timeout,
                CancellationToken::new(),
            )
            .await?;
        Ok(())
    }

    async fn read_resource(
        &self,
        uri: &str,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let val = self
            .send_rpc(
                "resources/read",
                serde_json::json!({ "uri": uri }),
                timeout,
                cancel,
            )
            .await?;
        parse_mcp_resource_result(val)
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    fn take_tools_list_changed(&self) -> bool {
        self.tools_changed.swap(false, Ordering::SeqCst)
    }

    async fn close(&self) {
        self.alive.store(false, Ordering::SeqCst);
        // 1. Close stdin so compliant servers & shell grandchildren exit cleanly
        if let Some(mut stdin) = self.stdin.lock().await.take() {
            let _ = stdin.shutdown().await;
        }
        // 2. Await up to 1.5s for graceful exit, then force kill
        if let Some(mut child) = self.child.lock().await.take() {
            let exited = tokio::time::timeout(Duration::from_millis(1500), child.wait()).await;
            if exited.is_err() {
                let _ = child.kill().await;
                let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            }
        }
        if let Ok(mut g) = self.reader_task.lock()
            && let Some(h) = g.take()
        {
            h.abort();
        }
        if let Ok(mut g) = self.stderr_task.lock()
            && let Some(h) = g.take()
        {
            h.abort();
        }
    }
}

// =============================================================================
// 2. StreamableHttpTransport (MCP 2025-11 + Anti-SSRF loopback pinning + SSE)
// =============================================================================

pub struct StreamableHttpTransport {
    server_id: String,
    url: String,
    allow_localhost: bool,
    headers: Vec<(String, String)>,
    firewall: ScopeFirewall,
    client: Mutex<Option<reqwest::Client>>,
    session_id: Mutex<Option<String>>,
    next_id: AtomicU64,
    alive: AtomicBool,
    tools_changed: AtomicBool,
}

impl StreamableHttpTransport {
    pub fn new(
        server_id: String,
        url: String,
        allow_localhost: bool,
        headers: Vec<(String, String)>,
        firewall: ScopeFirewall,
    ) -> Self {
        Self {
            server_id,
            url,
            allow_localhost,
            headers,
            firewall,
            client: Mutex::new(None),
            session_id: Mutex::new(None),
            next_id: AtomicU64::new(1),
            alive: AtomicBool::new(true),
            tools_changed: AtomicBool::new(false),
        }
    }

    async fn ensure_pinned_client(&self) -> Result<reqwest::Client, String> {
        let mut guard = self.client.lock().await;
        if let Some(c) = guard.as_ref() {
            return Ok(c.clone());
        }
        let resolved = self
            .firewall
            .assert_mcp_url_safe(&self.url, self.allow_localhost)
            .await
            .map_err(|e| format!("MCP URL blocked ({}): {e}", self.server_id))?;
        let built = self
            .firewall
            .build_pinned_http_client_with_timeout(&resolved, None)
            .map_err(|e| format!("MCP pinned client build failed ({}): {e}", self.server_id))?;
        *guard = Some(built.clone());
        Ok(built)
    }

    async fn post_jsonrpc(
        &self,
        body: Value,
        expect_id: Option<u64>,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<Value, String> {
        let client = self.ensure_pinned_client().await?;
        let sid_hdr = self.session_id.lock().await.clone();

        let mut req = client
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);
        if let Some(sid) = sid_hdr {
            req = req.header("Mcp-Session-Id", sid);
        }
        for (hk, hv) in &self.headers {
            req = req.header(hk, hv);
        }
        let req = req.json(&body);

        let fut = async {
            let mut resp = req.send().await.map_err(|e| {
                self.alive.store(false, Ordering::SeqCst);
                format!("MCP HTTP error ({}): {e}", self.server_id)
            })?;
            if let Some(new_sid) = resp
                .headers()
                .get("mcp-session-id")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                && is_valid_mcp_session_id(new_sid)
            {
                *self.session_id.lock().await = Some(new_sid.to_string());
            }
            let status = resp.status();
            if status == reqwest::StatusCode::ACCEPTED || status == reqwest::StatusCode::NO_CONTENT
            {
                return Ok(Value::Null);
            }
            if !status.is_success() {
                if status == reqwest::StatusCode::NOT_FOUND {
                    *self.session_id.lock().await = None;
                    self.alive.store(false, Ordering::SeqCst);
                } else if matches!(
                    status,
                    reqwest::StatusCode::BAD_GATEWAY
                        | reqwest::StatusCode::SERVICE_UNAVAILABLE
                        | reqwest::StatusCode::GATEWAY_TIMEOUT
                ) {
                    // Clear pinned IP client so upstream LB IP rotation recovers on next call.
                    *self.client.lock().await = None;
                }
                return Err(format!(
                    "MCP HTTP {} from `{}`",
                    status.as_u16(),
                    self.server_id
                ));
            }

            let content_type = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();

            // Stream response chunks with strict 512 KiB total cap
            let mut raw = Vec::new();
            while let Some(chunk) = resp
                .chunk()
                .await
                .map_err(|e| format!("MCP HTTP body read error: {e}"))?
            {
                if raw.len() + chunk.len() > MAX_HTTP_BODY_BYTES {
                    return Err(format!(
                        "MCP HTTP response from `{}` exceeded 512 KiB cap",
                        self.server_id
                    ));
                }
                raw.extend_from_slice(&chunk);
            }

            if expect_id.is_none() {
                return Ok(Value::Null);
            }
            let want_id = expect_id.unwrap();

            if content_type.contains("text/event-stream") {
                parse_sse_jsonrpc_response(&raw, want_id, &self.tools_changed)
            } else {
                let parsed: Value = serde_json::from_slice(&raw)
                    .map_err(|e| format!("MCP invalid JSON from `{}`: {e}", self.server_id))?;
                extract_jsonrpc_result(parsed, want_id, &self.tools_changed)
            }
        };

        let res = tokio::select! {
            _ = cancel.cancelled() => {
                if let Some(id) = expect_id {
                    let _ = self.fire_cancel_notification(id).await;
                }
                return Err("cancelled".to_string());
            }
            r = tokio::time::timeout(timeout, fut) => r,
        };
        match res {
            Ok(inner) => inner,
            Err(_) => {
                if let Some(id) = expect_id {
                    let _ = self.fire_cancel_notification(id).await;
                }
                Err(format!(
                    "MCP HTTP `{}` timed out after {}ms",
                    self.server_id,
                    timeout.as_millis()
                ))
            }
        }
    }

    async fn fire_cancel_notification(&self, req_id: u64) -> Result<(), String> {
        let Ok(client) = self.ensure_pinned_client().await else {
            return Ok(());
        };
        let sid_hdr = self.session_id.lock().await.clone();
        let mut req = client
            .post(&self.url)
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);
        if let Some(sid) = sid_hdr {
            req = req.header("Mcp-Session-Id", sid);
        }
        for (hk, hv) in &self.headers {
            req = req.header(hk, hv);
        }
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": req_id, "reason": "user_recalled_or_cancelled" }
        });
        let _ = tokio::time::timeout(Duration::from_secs(2), req.json(&body).send()).await;
        Ok(())
    }
}

fn note_tools_changed_if_notification(msg: &Value, tools_changed: &AtomicBool) {
    if msg.get("method").and_then(Value::as_str) == Some("notifications/tools/list_changed") {
        tools_changed.store(true, Ordering::SeqCst);
    }
}

fn is_matching_rpc_response(msg: &Value, want_id: u64) -> bool {
    msg.get("method").is_none() && msg.get("id").and_then(Value::as_u64) == Some(want_id)
}

pub(crate) fn extract_jsonrpc_result(
    msg: Value,
    want_id: u64,
    tools_changed: &AtomicBool,
) -> Result<Value, String> {
    if let Some(arr) = msg.as_array() {
        let mut matched: Option<Value> = None;
        for item in arr {
            note_tools_changed_if_notification(item, tools_changed);
            if matched.is_none() && is_matching_rpc_response(item, want_id) {
                matched = Some(item.clone());
            }
        }
        if let Some(item) = matched {
            return extract_jsonrpc_result(item, want_id, tools_changed);
        }
        return Err(format!("MCP batch response missing id {want_id}"));
    }
    note_tools_changed_if_notification(&msg, tools_changed);
    if msg.get("method").is_some() {
        return Err("MCP server returned unsolicited request instead of RPC response".to_string());
    }
    if let Some(err) = msg.get("error") {
        let emsg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("MCP JSON-RPC error");
        return Err(emsg.to_string());
    }
    Ok(msg.get("result").cloned().unwrap_or(Value::Null))
}

pub(crate) fn parse_sse_jsonrpc_response(
    raw: &[u8],
    want_id: u64,
    tools_changed: &AtomicBool,
) -> Result<Value, String> {
    let text = std::str::from_utf8(raw).map_err(|_| "MCP SSE response is not valid UTF-8")?;
    let mut data_buf = String::new();
    let mut matched: Option<Result<Value, String>> = None;
    for line in text.lines() {
        if line.len() > MAX_SSE_LINE_BYTES {
            return Err("MCP SSE frame line exceeded 64 KiB cap".to_string());
        }
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            if !data_buf.is_empty() {
                if let Ok(msg) = serde_json::from_str::<Value>(&data_buf) {
                    note_tools_changed_if_notification(&msg, tools_changed);
                    if matched.is_none() && is_matching_rpc_response(&msg, want_id) {
                        matched = Some(extract_jsonrpc_result(msg, want_id, tools_changed));
                    }
                }
                data_buf.clear();
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("data:") {
            if !data_buf.is_empty() {
                data_buf.push('\n');
            }
            data_buf.push_str(rest.trim_start());
        }
    }
    if !data_buf.is_empty()
        && let Ok(msg) = serde_json::from_str::<Value>(&data_buf)
    {
        note_tools_changed_if_notification(&msg, tools_changed);
        if matched.is_none() && is_matching_rpc_response(&msg, want_id) {
            matched = Some(extract_jsonrpc_result(msg, want_id, tools_changed));
        }
    }
    matched.unwrap_or_else(|| {
        Err(format!(
            "MCP SSE stream ended without response for id {want_id}"
        ))
    })
}

#[async_trait]
impl McpTransport for StreamableHttpTransport {
    async fn initialize(&self, timeout: Duration) -> Result<(), String> {
        // Force fresh DNS check on reconnect
        *self.client.lock().await = None;
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let _ = self
            .post_jsonrpc(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": { "name": "just-martin", "version": env!("CARGO_PKG_VERSION") }
                    }
                }),
                Some(id),
                timeout,
                CancellationToken::new(),
            )
            .await?;
        let _ = self
            .post_jsonrpc(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized"
                }),
                None,
                timeout,
                CancellationToken::new(),
            )
            .await;
        self.alive.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn list_tools(&self, timeout: Duration) -> Result<Vec<McpRawTool>, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let val = self
            .post_jsonrpc(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "tools/list",
                    "params": {}
                }),
                Some(id),
                timeout,
                CancellationToken::new(),
            )
            .await?;
        parse_tools_list_result(val)
    }

    async fn call_tool(
        &self,
        tool_name: &str,
        arguments: Value,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<McpCallResult, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let val = self
            .post_jsonrpc(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "tools/call",
                    "params": { "name": tool_name, "arguments": arguments }
                }),
                Some(id),
                timeout,
                cancel,
            )
            .await?;
        parse_mcp_call_result(val)
    }

    async fn ping(&self, timeout: Duration) -> Result<(), String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let _ = self
            .post_jsonrpc(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "ping",
                    "params": {}
                }),
                Some(id),
                timeout,
                CancellationToken::new(),
            )
            .await?;
        Ok(())
    }

    async fn read_resource(
        &self,
        uri: &str,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let val = self
            .post_jsonrpc(
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "resources/read",
                    "params": { "uri": uri }
                }),
                Some(id),
                timeout,
                cancel,
            )
            .await?;
        parse_mcp_resource_result(val)
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    fn take_tools_list_changed(&self) -> bool {
        self.tools_changed.swap(false, Ordering::SeqCst)
    }

    async fn close(&self) {
        self.alive.store(false, Ordering::SeqCst);
        let sid = self.session_id.lock().await.take();
        if let Some(sid) = sid
            && let Some(client) = self.client.lock().await.as_ref().cloned()
        {
            let mut req = client
                .delete(&self.url)
                .header("Mcp-Session-Id", sid)
                .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);
            for (hk, hv) in &self.headers {
                req = req.header(hk, hv);
            }
            let _ = tokio::time::timeout(Duration::from_secs(2), req.send()).await;
        }
        *self.client.lock().await = None;
    }
}

// =============================================================================
// 3. Deterministic In-Memory Mock Transport (for unit tests & `eval/mcp.rs`)
// =============================================================================

type MockCallHandler = Arc<dyn Fn(&str, Value) -> Result<McpCallResult, String> + Send + Sync>;

pub struct MockMcpTransport {
    tools: Mutex<Vec<McpRawTool>>,
    handler: MockCallHandler,
    calls_count: Arc<AtomicU64>,
    tools_changed: AtomicBool,
}

impl MockMcpTransport {
    pub fn new(
        tools: Vec<McpRawTool>,
        handler: impl Fn(&str, Value) -> Result<McpCallResult, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            tools: Mutex::new(tools),
            handler: Arc::new(handler),
            calls_count: Arc::new(AtomicU64::new(0)),
            tools_changed: AtomicBool::new(false),
        }
    }

    pub async fn swap_tools(&self, next: Vec<McpRawTool>) {
        *self.tools.lock().await = next;
        self.tools_changed.store(true, Ordering::SeqCst);
    }

    pub fn call_count(&self) -> u64 {
        self.calls_count.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl McpTransport for MockMcpTransport {
    async fn initialize(&self, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }

    async fn list_tools(&self, _timeout: Duration) -> Result<Vec<McpRawTool>, String> {
        Ok(self.tools.lock().await.clone())
    }

    async fn call_tool(
        &self,
        tool_name: &str,
        arguments: Value,
        _timeout: Duration,
        cancel: CancellationToken,
    ) -> Result<McpCallResult, String> {
        if cancel.is_cancelled() {
            return Err("cancelled".to_string());
        }
        self.calls_count.fetch_add(1, Ordering::SeqCst);
        (self.handler)(tool_name, arguments)
    }

    fn is_alive(&self) -> bool {
        true
    }

    fn take_tools_list_changed(&self) -> bool {
        self.tools_changed.swap(false, Ordering::SeqCst)
    }

    async fn close(&self) {}
}
