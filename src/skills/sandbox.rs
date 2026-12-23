//! Pluggable Isolated Compute (`SandboxSeam`, RFC-0005 §5.1).
//!
//! **Disabled by default** (zero mandatory Docker dependency). Supports:
//! 1. **Remote Cloud HTTP API** (`E2B` / `Daytona`): zero local container overhead on low-RAM VPSs;
//! 2. **Hardened Local Docker** (`docker run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges
//!    --pids-limit=64 --memory=256m --cpus=1 --tmpfs /tmp:rw,noexec,nosuid,size=64m --network=none`).
//!
//! Security Guarantees:
//! - Per-scope workspace confinement under `<workspace_root>/<scope_hash>/workspace` (canonicalized,
//!   blocking `..`, symlinks, backslashes, NUL bytes, Windows drive prefixes, and `.git`/`.env` escapes).
//! - Default `--network=none`; `--network=bridge` requires `allow_owner_network_egress = true` AND
//!   System 0 Owner DM + CaMeL verification before reaching `SandboxSeam`.
//! - Bounded stdout/stderr (`256 KiB`), command length (`16 KiB`), and file write/export caps (`16 MiB`).

use crate::config::SandboxConfig;
use crate::core::seams::{
    SandboxExecOutput, SandboxExecRequest, SandboxNetworkPolicy, SandboxSeam, SeamError,
};
use crate::core::types::ActiveScope;
use crate::memory::store::scope_artifact_hash;
use async_trait::async_trait;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

/// Maximum bytes captured from stdout or stderr per sandbox execution.
pub const MAX_SANDBOX_STREAM_BYTES: usize = 256 * 1024;
/// Maximum bytes permitted for `write_file` / `read_file` / `export_artifact` inside sandbox.
pub const MAX_SANDBOX_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum command string length accepted by `SandboxSeam::exec`.
pub const MAX_SANDBOX_COMMAND_CHARS: usize = 16 * 1024;

/// Pure-Rust RFC 4648 standard base64 encoder (keeps core Rust dependency tree lean).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Pure-Rust RFC 4648 standard base64 decoder.
pub fn base64_decode(raw: &str) -> Result<Vec<u8>, String> {
    let cleaned: Vec<u8> = raw.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !cleaned.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let val_of = |c: u8| -> Result<u8, String> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte 0x{c:02x}")),
        }
    };
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.as_chunks::<4>().0 {
        let a = val_of(chunk[0])?;
        let b = val_of(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val_of(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val_of(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err("invalid base64 padding".to_string());
        }
    }
    Ok(out)
}

/// Strictly validates a sandbox-relative file path (e.g. `"data.csv"`, `"out/chart.png"`),
/// rejecting absolute paths, `..`, backslashes, NUL bytes, drive letters, and hidden `.env`/`.git`.
pub fn sanitize_sandbox_rel_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 240 {
        return Err("sandbox path must be 1..=240 chars".to_string());
    }
    if trimmed.contains('\0') || trimmed.contains('\\') || trimmed.contains(':') {
        return Err(
            "sandbox path contains forbidden control, backslash, or drive characters".to_string(),
        );
    }
    if trimmed.starts_with('/') {
        return Err("sandbox path must be strictly relative to /workspace".to_string());
    }
    let mut clean = PathBuf::new();
    let mut depth = 0usize;
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => {
                let Some(s) = seg.to_str() else {
                    return Err("sandbox path must be valid UTF-8".to_string());
                };
                if s.is_empty() || s == "." || s == ".." {
                    return Err("sandbox path traversal component rejected".to_string());
                }
                let lower = s.to_ascii_lowercase();
                if lower == ".git" || lower == ".env" || lower.starts_with(".env.") {
                    return Err(format!("sandbox path segment `{s}` is forbidden"));
                }
                depth += 1;
                if depth > 8 {
                    return Err("sandbox path nesting exceeds maximum depth (8)".to_string());
                }
                clean.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err("sandbox path traversal or root escape rejected".to_string());
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("sandbox path resolves to empty".to_string());
    }
    Ok(clean)
}

/// Ensures the per-scope sandbox workspace directory `<root>/<scope_hash>/workspace` exists and
/// returns its canonicalized absolute path.
pub fn ensure_scoped_workspace_dir(root: &Path, scope: &ActiveScope) -> Result<PathBuf, String> {
    let ws = root
        .join(scope_artifact_hash(&scope.to_key()))
        .join("workspace");
    fs::create_dir_all(&ws).map_err(|e| format!("failed to create sandbox workspace: {e}"))?;
    fs::canonicalize(&ws).map_err(|e| format!("failed to canonicalize sandbox workspace: {e}"))
}

/// Resolves and verifies that a relative path inside `<ws>` cannot escape `<ws>` via symlinks
/// (works for both existing reads and not-yet-existing writes, including dangling symlinks).
pub fn resolve_confined_workspace_path(
    ws_canon: &Path,
    rel_path: &str,
    must_exist: bool,
) -> Result<PathBuf, String> {
    let rel = sanitize_sandbox_rel_path(rel_path)?;
    let segments: Vec<&std::ffi::OsStr> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s),
            _ => None,
        })
        .collect();
    if segments.is_empty() {
        return Err("sandbox path resolves to empty".to_string());
    }

    if must_exist {
        // Walk every component first via `symlink_metadata` so no intermediate/final symlink can pass.
        let mut cur = ws_canon.to_path_buf();
        for seg in &segments {
            cur.push(seg);
            let meta = fs::symlink_metadata(&cur)
                .map_err(|e| format!("sandbox file `{rel_path}` not accessible: {e}"))?;
            if meta.file_type().is_symlink() {
                return Err(
                    "sandbox path escaped or referenced symlink inside workspace".to_string(),
                );
            }
        }
        let canon = fs::canonicalize(&cur)
            .map_err(|e| format!("sandbox file `{rel_path}` not accessible: {e}"))?;
        if !canon.starts_with(ws_canon) {
            return Err("sandbox path escaped per-scope workspace via symlink".to_string());
        }
        let meta = fs::symlink_metadata(&canon)
            .map_err(|e| format!("failed to stat sandbox file: {e}"))?;
        if !meta.is_file() || meta.file_type().is_symlink() {
            return Err("sandbox path must reference a regular file".to_string());
        }
        Ok(canon)
    } else {
        let dir_parts = &segments[..segments.len() - 1];
        let file_name = segments[segments.len() - 1];

        // Walk and create intermediate directories one level at a time, rejecting any symlink
        // BEFORE creating children (blocks dangling/parent-symlink host mkdir escapes).
        let mut cur = ws_canon.to_path_buf();
        for seg in dir_parts {
            cur.push(seg);
            match fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(
                            "refusing to traverse symlinked directory inside sandbox workspace"
                                .to_string(),
                        );
                    }
                    if !meta.file_type().is_dir() {
                        return Err("sandbox write parent segment exists and is not a directory"
                            .to_string());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    fs::create_dir(&cur)
                        .map_err(|err| format!("failed to create sandbox parent dir: {err}"))?;
                    let meta = fs::symlink_metadata(&cur)
                        .map_err(|err| format!("failed to verify created sandbox dir: {err}"))?;
                    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                        return Err("created sandbox parent dir failed symlink check".to_string());
                    }
                }
                Err(e) => {
                    return Err(format!("failed to stat sandbox parent dir: {e}"));
                }
            }
        }

        let parent_canon = fs::canonicalize(&cur)
            .map_err(|e| format!("failed to canonicalize sandbox parent dir: {e}"))?;
        if !parent_canon.starts_with(ws_canon) {
            return Err("sandbox write parent escaped per-scope workspace".to_string());
        }

        let target = parent_canon.join(file_name);
        // Unconditionally inspect `symlink_metadata` (NEVER gated on `target.exists()`, because
        // `Path::exists()` follows symlinks and returns `false` for dangling symlinks!).
        match fs::symlink_metadata(&target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(
                        "refusing to overwrite symlink (including dangling symlink) inside sandbox workspace"
                            .to_string(),
                    );
                }
                if !meta.file_type().is_file() {
                    return Err("sandbox write target exists and is not a regular file".to_string());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!("failed to stat target file: {e}"));
            }
        }
        Ok(target)
    }
}

/// Strips Windows `\\?\` extended-length path prefixes so Docker `-v` volume mounts parse cleanly.
fn format_docker_host_mount_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if let Some(stripped) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{stripped}")
    } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        stripped.to_string()
    } else {
        raw.into_owned()
    }
}

/// Configuration for [`LocalDockerSandbox`].
#[derive(Debug, Clone)]
pub struct LocalDockerSandboxConfig {
    pub workspace_root: PathBuf,
    pub image: String,
    pub docker_bin: String,
    pub memory_mb: u32,
    pub cpus: f32,
    pub pids_limit: u32,
    pub default_timeout: Duration,
    pub allow_owner_network_egress: bool,
}

impl Default for LocalDockerSandboxConfig {
    fn default() -> Self {
        Self {
            workspace_root: PathBuf::from("data/sandboxes"),
            image: "python:3.12-slim".to_string(),
            docker_bin: "docker".to_string(),
            memory_mb: 256,
            cpus: 1.0,
            pids_limit: 64,
            default_timeout: Duration::from_secs(30),
            allow_owner_network_egress: false,
        }
    }
}

/// Pure, unit-testable builder constructing hardened `docker run` arguments per RFC-0005 §5.1.
pub fn build_docker_run_args(
    cfg: &LocalDockerSandboxConfig,
    workspace_host_canon: &Path,
    network: SandboxNetworkPolicy,
    command: &str,
) -> Result<Vec<String>, String> {
    if command.trim().is_empty() || command.chars().count() > MAX_SANDBOX_COMMAND_CHARS {
        return Err("sandbox command must be 1..=16384 chars".to_string());
    }
    if network == SandboxNetworkPolicy::Bridge && !cfg.allow_owner_network_egress {
        return Err("sandbox bridge network egress is disabled in SandboxConfig".to_string());
    }
    let mem_mb = cfg.memory_mb.clamp(64, 4096);
    let pids = cfg.pids_limit.clamp(16, 512);
    let cpus = if cfg.cpus.is_finite() {
        cfg.cpus.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let net_arg = match network {
        SandboxNetworkPolicy::None => "--network=none",
        SandboxNetworkPolicy::Bridge => "--network=bridge",
    };
    let mount = format!(
        "{}:/workspace:rw",
        format_docker_host_mount_path(workspace_host_canon)
    );
    Ok(vec![
        "run".to_string(),
        "--rm".to_string(),
        "--init".to_string(),
        "-i".to_string(),
        "--read-only".to_string(),
        "--cap-drop=ALL".to_string(),
        "--security-opt=no-new-privileges".to_string(),
        format!("--pids-limit={pids}"),
        format!("--memory={mem_mb}m"),
        format!("--cpus={cpus:.2}"),
        "--tmpfs".to_string(),
        "/tmp:rw,noexec,nosuid,size=64m".to_string(),
        net_arg.to_string(),
        "-v".to_string(),
        mount,
        "-w".to_string(),
        "/workspace".to_string(),
        cfg.image.clone(),
        "sh".to_string(),
        "-lc".to_string(),
        command.to_string(),
    ])
}

/// Builds hardened `docker run` arguments with an explicit unique `--name` so timeout or
/// cancellation (`tombstone_recall`) can deterministically terminate the container via `docker rm -f`.
pub fn build_named_docker_run_args(
    cfg: &LocalDockerSandboxConfig,
    workspace_host_canon: &Path,
    network: SandboxNetworkPolicy,
    command: &str,
    container_name: &str,
) -> Result<Vec<String>, String> {
    let mut args = build_docker_run_args(cfg, workspace_host_canon, network, command)?;
    args.insert(1, "--name".to_string());
    args.insert(2, container_name.to_string());
    Ok(args)
}

async fn force_remove_docker_container(docker_bin: &str, container_name: &str) {
    let fut = Command::new(docker_bin)
        .args(["rm", "-f", container_name])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    let _ = tokio::time::timeout(Duration::from_secs(5), fut).await;
}

/// Hardened local Docker compute backend (`SandboxSeam`).
pub struct LocalDockerSandbox {
    cfg: LocalDockerSandboxConfig,
}

impl LocalDockerSandbox {
    pub fn new(cfg: LocalDockerSandboxConfig) -> Self {
        Self { cfg }
    }
}

fn truncate_bytes_utf8(bytes: &[u8], cap: usize) -> String {
    let slice = if bytes.len() > cap {
        &bytes[..cap]
    } else {
        bytes
    };
    let mut s = String::from_utf8_lossy(slice).into_owned();
    if bytes.len() > cap {
        s.push_str("\n...[truncated]");
    }
    s
}

#[async_trait]
impl SandboxSeam for LocalDockerSandbox {
    fn backend_id(&self) -> &str {
        "local-docker"
    }

    async fn exec(&self, req: SandboxExecRequest) -> Result<SandboxExecOutput, SeamError> {
        let root = self.cfg.workspace_root.clone();
        let scope = req.scope.clone();
        let ws_canon =
            tokio::task::spawn_blocking(move || ensure_scoped_workspace_dir(&root, &scope))
                .await
                .map_err(|e| SeamError::Adapter(format!("sandbox workspace join error: {e}")))?
                .map_err(SeamError::Adapter)?;

        let container_name = format!("jm-sbx-{}", uuid::Uuid::new_v4().simple());
        let argv = build_named_docker_run_args(
            &self.cfg,
            &ws_canon,
            req.network,
            &req.command,
            &container_name,
        )
        .map_err(SeamError::Adapter)?;
        let timeout = if req.timeout.is_zero() {
            self.cfg.default_timeout
        } else {
            req.timeout.min(Duration::from_secs(120))
        };

        let started = Instant::now();
        let mut child = Command::new(&self.cfg.docker_bin)
            .args(&argv)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| SeamError::Adapter(format!("failed to spawn docker sandbox: {e}")))?;

        if let Some(mut stdin_pipe) = child.stdin.take() {
            if let Some(ref input) = req.stdin {
                let _ = stdin_pipe.write_all(input.as_bytes()).await;
            }
            drop(stdin_pipe);
        }

        enum ExecOutcome {
            Cancelled,
            TimedOut,
            Completed(std::io::Result<std::process::Output>),
        }

        let outcome = {
            let wait_fut = child.wait_with_output();
            tokio::select! {
                _ = req.cancel.cancelled() => ExecOutcome::Cancelled,
                res = tokio::time::timeout(timeout, wait_fut) => {
                    match res {
                        Ok(io_res) => ExecOutcome::Completed(io_res),
                        Err(_) => ExecOutcome::TimedOut,
                    }
                }
            }
        };

        match outcome {
            ExecOutcome::Cancelled => {
                // Dropping the CLI child only kills the client; explicitly force-remove the named
                // container inside `dockerd` so cancelled/recalled workloads terminate immediately.
                force_remove_docker_container(&self.cfg.docker_bin, &container_name).await;
                Err(SeamError::Cancelled)
            }
            ExecOutcome::TimedOut => {
                force_remove_docker_container(&self.cfg.docker_bin, &container_name).await;
                Ok(SandboxExecOutput {
                    exit_code: 124,
                    stdout: String::new(),
                    stderr: format!("sandbox execution timed out after {}s", timeout.as_secs()),
                    duration_ms: started.elapsed().as_millis() as u64,
                    timed_out: true,
                })
            }
            ExecOutcome::Completed(Ok(out)) => Ok(SandboxExecOutput {
                exit_code: out.status.code().unwrap_or(-1),
                stdout: truncate_bytes_utf8(&out.stdout, MAX_SANDBOX_STREAM_BYTES),
                stderr: truncate_bytes_utf8(&out.stderr, MAX_SANDBOX_STREAM_BYTES),
                duration_ms: started.elapsed().as_millis() as u64,
                timed_out: false,
            }),
            ExecOutcome::Completed(Err(e)) => {
                force_remove_docker_container(&self.cfg.docker_bin, &container_name).await;
                Err(SeamError::Adapter(format!(
                    "docker sandbox wait failed: {e}"
                )))
            }
        }
    }

    async fn read_file(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, SeamError> {
        if cancel.is_cancelled() {
            return Err(SeamError::Cancelled);
        }
        let root = self.cfg.workspace_root.clone();
        let sc = scope.clone();
        let rp = rel_path.to_string();
        let cap = max_bytes.min(MAX_SANDBOX_FILE_BYTES);
        tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
            let ws = ensure_scoped_workspace_dir(&root, &sc)?;
            let target = resolve_confined_workspace_path(&ws, &rp, true)?;
            let meta = fs::metadata(&target).map_err(|e| e.to_string())?;
            if meta.len() as usize > cap {
                return Err(format!("sandbox file `{rp}` exceeds {cap} byte cap"));
            }
            fs::read(&target).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| SeamError::Adapter(format!("sandbox read join error: {e}")))?
        .map_err(SeamError::Adapter)
    }

    async fn write_file(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        bytes: &[u8],
        cancel: CancellationToken,
    ) -> Result<(), SeamError> {
        if cancel.is_cancelled() {
            return Err(SeamError::Cancelled);
        }
        if bytes.len() > MAX_SANDBOX_FILE_BYTES {
            return Err(SeamError::Adapter(format!(
                "sandbox write exceeds {MAX_SANDBOX_FILE_BYTES} byte cap"
            )));
        }
        let root = self.cfg.workspace_root.clone();
        let sc = scope.clone();
        let rp = rel_path.to_string();
        let data = bytes.to_vec();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            use std::io::Write;
            let ws = ensure_scoped_workspace_dir(&root, &sc)?;
            let target = resolve_confined_workspace_path(&ws, &rp, false)?;
            let parent = target
                .parent()
                .ok_or_else(|| "sandbox write target missing parent".to_string())?;
            // Write into an exclusively-created temp file (`create_new(true)` never follows symlinks)
            // and atomically rename into place after re-checking `symlink_metadata(&target)`.
            let tmp = parent.join(format!(".jm-sbx-write-{}.tmp", uuid::Uuid::new_v4()));
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| format!("failed to open sandbox temp file: {e}"))?;
            if let Err(e) = file.write_all(&data).and_then(|_| file.flush()) {
                drop(file);
                let _ = fs::remove_file(&tmp);
                return Err(format!("failed to write sandbox temp file: {e}"));
            }
            drop(file);
            if let Ok(meta) = fs::symlink_metadata(&target)
                && (meta.file_type().is_symlink() || !meta.file_type().is_file())
            {
                let _ = fs::remove_file(&tmp);
                return Err(
                    "refusing to overwrite symlink or non-file inside sandbox workspace"
                        .to_string(),
                );
            }
            if let Err(e) = fs::rename(&tmp, &target) {
                let _ = fs::remove_file(&tmp);
                return Err(format!("failed to commit sandbox file: {e}"));
            }
            Ok(())
        })
        .await
        .map_err(|e| SeamError::Adapter(format!("sandbox write join error: {e}")))?
        .map_err(SeamError::Adapter)
    }

    async fn export_artifact(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, SeamError> {
        self.read_file(scope, rel_path, max_bytes, cancel).await
    }
}

/// Cloud provider wire flavor for [`RemoteCloudSandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudSandboxFlavor {
    E2b,
    Daytona,
}

impl CloudSandboxFlavor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::E2b => "e2b",
            Self::Daytona => "daytona",
        }
    }
}

/// Configuration for remote E2B / Daytona HTTP sandbox APIs (zero local container overhead).
#[derive(Debug, Clone)]
pub struct RemoteCloudSandboxConfig {
    pub flavor: CloudSandboxFlavor,
    pub endpoint: String,
    pub api_key: String,
    pub template: String,
    pub default_timeout: Duration,
    pub allow_owner_network_egress: bool,
}

/// Remote Cloud HTTP API backend (`E2B` / `Daytona`) implementing [`SandboxSeam`].
pub struct RemoteCloudSandbox {
    cfg: RemoteCloudSandboxConfig,
    client: reqwest::Client,
}

impl RemoteCloudSandbox {
    pub fn new(cfg: RemoteCloudSandboxConfig) -> Result<Self, String> {
        let parsed = url::Url::parse(cfg.endpoint.trim())
            .map_err(|e| format!("invalid sandbox endpoint URL: {e}"))?;
        let is_https = parsed.scheme() == "https";
        let is_local_http = parsed.scheme() == "http"
            && matches!(
                parsed.host_str(),
                Some("127.0.0.1" | "localhost" | "::1" | "[::1]")
            );
        if !is_https && !is_local_http {
            return Err("remote cloud sandbox endpoint must use HTTPS".to_string());
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(cfg.default_timeout.max(Duration::from_secs(10)))
            .build()
            .map_err(|e| format!("failed to construct sandbox HTTP client: {e}"))?;
        Ok(Self { cfg, client })
    }

    fn auth_headers(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.cfg.flavor {
            CloudSandboxFlavor::E2b => req.header("X-API-Key", &self.cfg.api_key),
            CloudSandboxFlavor::Daytona => req.bearer_auth(&self.cfg.api_key),
        }
    }

    fn url_for(&self, suffix: &str) -> String {
        format!(
            "{}/{}",
            self.cfg.endpoint.trim_end_matches('/'),
            suffix.trim_start_matches('/')
        )
    }
}

#[async_trait]
impl SandboxSeam for RemoteCloudSandbox {
    fn backend_id(&self) -> &str {
        self.cfg.flavor.as_str()
    }

    async fn exec(&self, req: SandboxExecRequest) -> Result<SandboxExecOutput, SeamError> {
        if req.command.trim().is_empty() || req.command.chars().count() > MAX_SANDBOX_COMMAND_CHARS
        {
            return Err(SeamError::Adapter(
                "sandbox command must be 1..=16384 chars".into(),
            ));
        }
        if req.network == SandboxNetworkPolicy::Bridge && !self.cfg.allow_owner_network_egress {
            return Err(SeamError::Adapter(
                "sandbox bridge network egress is disabled in SandboxConfig".into(),
            ));
        }
        let started = Instant::now();
        let timeout = if req.timeout.is_zero() {
            self.cfg.default_timeout
        } else {
            req.timeout.min(Duration::from_secs(120))
        };
        let scope_hash = scope_artifact_hash(&req.scope.to_key());
        let body = serde_json::json!({
            "template": self.cfg.template,
            "workspaceId": scope_hash,
            "command": req.command,
            "stdin": req.stdin,
            "network": match req.network {
                SandboxNetworkPolicy::None => "none",
                SandboxNetworkPolicy::Bridge => "bridge",
            },
            "timeoutSecs": timeout.as_secs().max(1),
        });
        let fut = async {
            let resp = self
                .auth_headers(self.client.post(self.url_for("v1/sandboxes/exec")))
                .timeout(timeout)
                .json(&body)
                .send()
                .await
                .map_err(|e| SeamError::Adapter(format!("cloud sandbox exec failed: {e}")))?;
            if !resp.status().is_success() {
                return Err(SeamError::Adapter(format!(
                    "cloud sandbox HTTP {}",
                    resp.status()
                )));
            }
            let val: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| SeamError::Adapter(format!("cloud sandbox invalid JSON: {e}")))?;
            let exit_code = val["exitCode"]
                .as_i64()
                .or_else(|| val["exit_code"].as_i64())
                .unwrap_or(0) as i32;
            let stdout = val["stdout"].as_str().unwrap_or("");
            let stderr = val["stderr"].as_str().unwrap_or("");
            let timed_out = val["timedOut"]
                .as_bool()
                .or_else(|| val["timed_out"].as_bool())
                .unwrap_or(false);
            Ok(SandboxExecOutput {
                exit_code,
                stdout: truncate_bytes_utf8(stdout.as_bytes(), MAX_SANDBOX_STREAM_BYTES),
                stderr: truncate_bytes_utf8(stderr.as_bytes(), MAX_SANDBOX_STREAM_BYTES),
                duration_ms: started.elapsed().as_millis() as u64,
                timed_out,
            })
        };
        tokio::select! {
            _ = req.cancel.cancelled() => Err(SeamError::Cancelled),
            res = fut => res,
        }
    }

    async fn read_file(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, SeamError> {
        let rel = sanitize_sandbox_rel_path(rel_path).map_err(SeamError::Adapter)?;
        let rel_posix = rel.to_string_lossy().replace('\\', "/");
        let cap = max_bytes.min(MAX_SANDBOX_FILE_BYTES);
        let scope_hash = scope_artifact_hash(&scope.to_key());
        let body = serde_json::json!({
            "workspaceId": scope_hash,
            "path": rel_posix,
            "maxBytes": cap,
        });
        let fut = async {
            let resp = self
                .auth_headers(self.client.post(self.url_for("v1/sandboxes/files/read")))
                .json(&body)
                .send()
                .await
                .map_err(|e| SeamError::Adapter(format!("cloud sandbox read failed: {e}")))?;
            if !resp.status().is_success() {
                return Err(SeamError::Adapter(format!(
                    "cloud sandbox read HTTP {}",
                    resp.status()
                )));
            }
            let val: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| SeamError::Adapter(format!("cloud sandbox read invalid JSON: {e}")))?;
            let b64 = val["contentBase64"].as_str().ok_or_else(|| {
                SeamError::Adapter("cloud sandbox response missing contentBase64".into())
            })?;
            let bytes = base64_decode(b64)
                .map_err(|e| SeamError::Adapter(format!("cloud sandbox invalid base64: {e}")))?;
            if bytes.len() > cap {
                return Err(SeamError::Adapter(format!(
                    "sandbox file exceeds {cap} byte cap"
                )));
            }
            Ok(bytes)
        };
        tokio::select! {
            _ = cancel.cancelled() => Err(SeamError::Cancelled),
            res = fut => res,
        }
    }

    async fn write_file(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        bytes: &[u8],
        cancel: CancellationToken,
    ) -> Result<(), SeamError> {
        if bytes.len() > MAX_SANDBOX_FILE_BYTES {
            return Err(SeamError::Adapter(format!(
                "sandbox write exceeds {MAX_SANDBOX_FILE_BYTES} byte cap"
            )));
        }
        let rel = sanitize_sandbox_rel_path(rel_path).map_err(SeamError::Adapter)?;
        let rel_posix = rel.to_string_lossy().replace('\\', "/");
        let scope_hash = scope_artifact_hash(&scope.to_key());
        let body = serde_json::json!({
            "workspaceId": scope_hash,
            "path": rel_posix,
            "contentBase64": base64_encode(bytes),
        });
        let fut = async {
            let resp = self
                .auth_headers(self.client.post(self.url_for("v1/sandboxes/files/write")))
                .json(&body)
                .send()
                .await
                .map_err(|e| SeamError::Adapter(format!("cloud sandbox write failed: {e}")))?;
            if !resp.status().is_success() {
                return Err(SeamError::Adapter(format!(
                    "cloud sandbox write HTTP {}",
                    resp.status()
                )));
            }
            Ok(())
        };
        tokio::select! {
            _ = cancel.cancelled() => Err(SeamError::Cancelled),
            res = fut => res,
        }
    }

    async fn export_artifact(
        &self,
        scope: &ActiveScope,
        rel_path: &str,
        max_bytes: usize,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, SeamError> {
        self.read_file(scope, rel_path, max_bytes, cancel).await
    }
}

/// Declaratively builds an opt-in [`SandboxSeam`] from [`SandboxConfig`] (strictly `None` when disabled!).
pub fn build_sandbox_seam_from_config<F>(
    cfg: &SandboxConfig,
    get_env: F,
) -> Option<Arc<dyn SandboxSeam>>
where
    F: Fn(&str) -> Option<String>,
{
    if !cfg.enabled {
        return None;
    }
    let backend = cfg
        .backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)?;
    match backend.as_str() {
        "docker" | "local-docker" => {
            let dc = LocalDockerSandboxConfig {
                workspace_root: PathBuf::from(
                    cfg.workspace_root.as_deref().unwrap_or("data/sandboxes"),
                ),
                image: cfg
                    .image_or_template
                    .clone()
                    .unwrap_or_else(|| "python:3.12-slim".to_string()),
                docker_bin: "docker".to_string(),
                memory_mb: cfg.memory_mb,
                cpus: cfg.cpus,
                pids_limit: cfg.pids_limit,
                default_timeout: Duration::from_secs(cfg.timeout_secs.clamp(5, 120)),
                allow_owner_network_egress: cfg.allow_owner_network_egress,
            };
            Some(Arc::new(LocalDockerSandbox::new(dc)))
        }
        "e2b" | "daytona" => {
            let flavor = if backend == "e2b" {
                CloudSandboxFlavor::E2b
            } else {
                CloudSandboxFlavor::Daytona
            };
            let endpoint = cfg
                .endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())?
                .to_string();
            let api_key_env =
                cfg.api_key_env
                    .as_deref()
                    .unwrap_or(if flavor == CloudSandboxFlavor::E2b {
                        "E2B_API_KEY"
                    } else {
                        "DAYTONA_API_KEY"
                    });
            let api_key = get_env(api_key_env).unwrap_or_default();
            if api_key.trim().is_empty() {
                tracing::warn!(
                    backend = %backend,
                    api_key_env,
                    "sandbox enabled but API key env is unset; keeping SandboxSeam disabled"
                );
                return None;
            }
            let rc = RemoteCloudSandboxConfig {
                flavor,
                endpoint,
                api_key,
                template: cfg
                    .image_or_template
                    .clone()
                    .unwrap_or_else(|| "base".to_string()),
                default_timeout: Duration::from_secs(cfg.timeout_secs.clamp(5, 120)),
                allow_owner_network_egress: cfg.allow_owner_network_egress,
            };
            RemoteCloudSandbox::new(rc)
                .ok()
                .map(|s| Arc::new(s) as Arc<dyn SandboxSeam>)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docker_argv_enforces_hardened_flags_and_path_confinement() {
        let dir = tempfile::tempdir().unwrap();
        let scope = ActiveScope::group("telegram", "g_sbx").unwrap();
        let ws = ensure_scoped_workspace_dir(dir.path(), &scope).unwrap();
        let cfg = LocalDockerSandboxConfig {
            workspace_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        let argv = build_docker_run_args(&cfg, &ws, SandboxNetworkPolicy::None, "python3 plot.py")
            .unwrap();
        for flag in [
            "--rm",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--memory=256m",
            "--cpus=1.00",
            "--network=none",
        ] {
            assert!(
                argv.iter().any(|a| a == flag),
                "missing flag {flag} in {argv:?}"
            );
        }
        // Bridge egress rejected when allow_owner_network_egress == false!
        assert!(
            build_docker_run_args(&cfg, &ws, SandboxNetworkPolicy::Bridge, "curl https://x")
                .is_err()
        );

        // Path traversal & hidden secret files blocked!
        assert!(sanitize_sandbox_rel_path("../etc/passwd").is_err());
        assert!(sanitize_sandbox_rel_path("/etc/passwd").is_err());
        assert!(sanitize_sandbox_rel_path(".env").is_err());
        assert!(sanitize_sandbox_rel_path("a\\b.txt").is_err());
        assert!(sanitize_sandbox_rel_path("charts/out.png").is_ok());

        // Default SandboxConfig is disabled -> None!
        assert!(build_sandbox_seam_from_config(&SandboxConfig::default(), |_| None).is_none());
    }
}
