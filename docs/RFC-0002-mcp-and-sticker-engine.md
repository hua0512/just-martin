# RFC-0002: Zero-Trust MCP Capability Plane & Social-Native Sticker Engine

- **Status**: Implemented (Phases 1 & 2 shipped and verified in `cargo run -- eval`; Phase 3 live-group shadow tuning is per-deployment)
- **Builds On**: [RFC-0001: Just-Martin Social-Native Agent Harness Architecture](RFC-0001-architecture.md) and [docs/schemas/events.sql](schemas/events.sql)
- **Target Constraints**:
  - Single-binary pure Rust (`edition = "2024"`, `unsafe_code = "forbid"`, `reqwest = "0.13"` with `rustls` + `multipart`, `tokio` with `process` + `io-util` + `fs`, bundled SQLite + FTS5 + `jieba-rs`, minimal pure-Rust `image` with dev-profile `opt-level = 2`);
  - **Zero** external vector databases, **zero** local OCR / local QR (`rqrr`) / Python / ONNX / OpenCV runtimes, **zero** heavy agent frameworks;
  - **Zero** `VoiceFast` KV-Cache invalidation and **zero** extra online LLM calls on the default fast chat path;
  - **Strict** System 0 security invariants: physical cross-scope IFC, channel privilege ceiling, atomic recall erasure, canonical file-path confinement, and side-effect-safe failover.

---

## 0. Problem Statement, User Constraints & Competitive Benchmarks

Compared against leading agent & social bot frameworks (**OpenClaw**, **Hermes Agent**, **AstrBot**, **MaiBot**, **NoneBot**), two V2 capabilities remain open in [RFC-0001 §9](RFC-0001-architecture.md#L310): external tool ecosystems (MCP) and group-native memes/stickers.

### Explicit Product & UX Constraints
1. **Default `200`-sticker per-group bank cap (`maxStickersPerScope = 200`)** with LFU-Decay eviction (preserving classic high-seen and pinned memes), paired with **no artificial daily Vision curation cap (`dailyVisionLimit: None`)** and **no stiff hourly send cap (`maxSendsPerHour: None`)** by default — lively groups naturally burst lots of images/memes; stability is guaranteed via bounded concurrency and bounded pending `CANDIDATE` buffers.
2. **Broad meme intake by default (`intakeMode = "stickers_and_memes"`)**: accepts `AttachmentKind::Sticker`, `AttachmentKind::Image`, `AttachmentKind::Animation`, and direct user-forwarded memes (excluding only `is_automatic_forward` channel broadcasts and `forward_context.items` merged chat-log bundles).
3. **Multimodal LLM (`LlmTier::Vision`) owns all visual intelligence**: visual description, stylized meme OCR, meme-vs-photo/screenshot discrimination, contextual usage inference, and 5-category safety vetting all run on `LlmTier::Vision` — zero brittle local OCR, local QR scanners, or aspect-ratio heuristics.

### Competitive Superiority Matrix

| Failure Mode | Typical Framework Behavior | RFC-0002 Hard Invariant |
| :--- | :--- | :--- |
| **MCP Context & KV-Cache Bloat** | Injects 80–200 tool JSON schemas (15k–40k tokens) into every prompt, including casual chat | `VoiceFast` receives **0** MCP schemas; `SlowWorker` uses **Two-Tier Progressive Disclosure** (`<= 6` hot tools + `mcp_discover` / `mcp_invoke`, ~180 tokens fixed overhead) |
| **MCP Tool Poisoning & Rug Pulls** | Trusts `tools/list` descriptions verbatim; silent mid-run schema/description changes go undetected | **Canonical SHA-256 Tool Pinning** (`strict` / `tofu`) + **Recursive Schema Metadata Firewall** (keys, `enum`, `default`, Unicode/XML/MINJA) + `PRAGMA data_version` instant `mcp revoke` |
| **Multi-Party Confused Deputy** | Single-owner assumption; group members can trigger private tools or leak stateful server data across chats | **Authorization-Before-Discovery** + explicit `(scope_policy, min_trust_tier, mutability, session_isolation)` matrix; `Owner`-tier tools physically unreachable in public groups |
| **MCP Secret Leak & Duplicate Side Effects** | `stdio` child inherits full `.env` (`LLM_API_KEY`, bot tokens); provider failover replays mutating calls or ghosts users | `Command::env_clear()` strict allowlist + **Pessimistic Side-Effect Fence** + deterministic post-commit receipt reporting + JSON-RPC `notifications/cancelled` on recall |
| **Cross-Group Sticker Leak & "Social Suicide"** | Global meme folder leaks Group A inside jokes/selfies into Group B; steals QR payment codes, chat screenshots, NSFW; ghosts survive recall | **Strict `group/*` physical isolation** (+ read-only curated packs); 128-bit compound perceptual dedup + **Multimodal LLM (`LlmTier::Vision`) 5-veto safety curation** + **same-transaction recall erasure** + adapter path confinement |
| **Online Sticker Latency & Cringe Repetition** | Blind cosine Top-1 spam during grief / repeated turns, or rigid daily Vision/send cutoffs | Default `200`-sticker LFU-Decay bank (`dailyVisionLimit: None`, `maxSendsPerHour: None`); `VoiceFast` emits `<sticker vibe="..."/>` → System 0 `<2ms` FTS5/`i8`-RRF (optional Top-K fast-LLM rerank) + `RoomTempo`/`ActorStance` veto + anti-repeat + passive 90s feedback loop |

---

## 0.1 Build & Dependency Manifest (`Cargo.toml`)

Required minimal updates to [Cargo.toml](../Cargo.toml) (zero C/Python/ONNX/OCR/QR crates, preserving `unsafe_code = "forbid"`):
- `tokio`: add `"process"`, `"io-util"`, `"fs"` to existing feature list (`["macros", "net", "rt-multi-thread", "signal", "sync", "time", "process", "io-util", "fs"]`).
- `reqwest`: add `"multipart"` to existing `reqwest = "0.13"` features (`["json", "rustls", "multipart"]`).
- `image`: add `image = { version = "0.25", default-features = false, features = ["png", "jpeg", "gif", "webp"] }` solely for first-frame decode, `<= 512px` downscaling, and 128-bit compound `dHash` computation.
- `[profile.dev.package.*]`: set `opt-level = 2` for `image`, `png`, `zune-jpeg`, `image-webp`, `gif`, `miniz_oxide`, `fdeflate` (matching `jieba-rs` / `zstd` so decode + resize stays `< 3ms` in `cargo test` and `cargo run -- eval`).

---

## Part I: Zero-Trust, Progressive-Disclosure MCP Engine

### 1.1 Architectural Placement (Strictly Behind System 0)

MCP servers are **never** wired directly into `SocialEngine::generate_voice_reply` (`VoiceFast`) or `LlmSeam`. All MCP traffic flows exclusively through `SandboxedToolExecutor` ([src/skills/mod.rs](../src/skills/mod.rs)) inside `SlowWorker` ([src/cognition/worker.rs](../src/cognition/worker.rs)):

```text
SlowWorker (FastTools / PlannerStrong)
  └─ TaskScopedToolExecutor (scope + complexity + trust-bound System 0 sandbox)
       ├─ Builtin Core Tools: web_read | web_search | memory_recall | schedule_reminder
       └─ McpGateway (Arc<McpGateway>, optional)
            ├─ 1. McpCatalog (RAM + SQLite FTS5 + optional memory_embeddings['mcp_tool'])
            │     ├─ Hot tier (<= 6 pinned tools exposed as native ToolSpecs)
            │     └─ Catalog tier (unlimited authorized tools via mcp_discover + mcp_invoke)
            ├─ 2. Policy & Integrity Gate (System 0)
            │     ├─ Pre-discovery (scope, effective_tier, complexity) filter
            │     ├─ Canonical SHA-256 Pin Verifier (PRAGMA data_version hot-synced)
            │     ├─ Recursive Schema & Metadata Firewall (keys/enum/default/Unicode/XML/MINJA)
            │     ├─ Pure-Rust 12-Keyword JSON Schema Validator + Pessimistic Side-Effect Fence
            │     └─ Output XML Firewall (<mcp_result server="..." tool="..." trust="untrusted">)
            ├─ 3. Resilience & Perf Layer
            │     ├─ Post-Auth Multiplexed Client Pool (startup: eager | on_demand + idle reaper)
            │     ├─ Per-Server Concurrency Semaphore (default 4) + Sliding-Window Circuit Breaker
            │     └─ Partitioned Read-Only TTL LRU Cache (scope-partitioned, <= 2 MiB)
            └─ 4. Native Transport Layer (MCP 2025-11 JSON-RPC 2.0, zero unsafe, reqwest 0.13)
                  ├─ StdioTransport (env_clear OS baseline + stderr drain + stdin-close graceful kill)
                  └─ StreamableHttpTransport (ScopeFirewall loopback-pinned Anti-SSRF + SSE caps)
```

### 1.2 Transport Decision: Lean Native MCP Client vs `rmcp`

We implement a **focused native MCP 2025-11 JSON-RPC 2.0 client (~600–800 LoC)** under `src/skills/mcp/` rather than depending on `rmcp` in V2.0:
1. **Dependency & TLS coherence**: Directly reuses our existing `reqwest = "0.13"` (`rustls`), `tokio::process`, `serde_json`, and `ScopeFirewall` IP-pinning — avoiding duplicate `reqwest`/`hyper`/`rustls` compilation trees.
2. **Hard security invariants**: Direct control over `Command::env_clear()`, loopback-strict `allowLocalhost` Anti-SSRF, SSE frame/body byte caps, and `unsafe_code = "forbid"` compliance.
3. **Minimal attack surface**: Only client-side MCP primitives are supported (`initialize` + `notifications/initialized`, `tools/list`, `tools/call`, `ping`, `notifications/cancelled`, `notifications/tools/list_changed`, optional `resources/read`). Server-to-client `sampling/createMessage` and `roots/list` are **unadvertised and rejected**, preventing third-party MCP servers from hijacking LLM budget or enumerating host filesystems.

### 1.3 Two-Tier Progressive Disclosure, Function Naming & Stage 1 / Complexity Routing

#### Canonical Tool Naming (Provider-Safe)
OpenAI and Anthropic enforce `^[a-zA-Z0-9_-]{1,64}$` on function names:
- Sanitize `server_id` and `tool_name` to `[a-zA-Z0-9_-]`.
- Canonical ID: `mcp__<server_id>__<tool_name>` (if `> 64` chars or non-ASCII normalization occurred, truncate to 55 chars + `_` + 8-hex SHA-256 suffix of `format!("{server_id}\0{tool_name}")`).
- Enforce `UNIQUE(canonical_id)` in `mcp_tool_pins`, fail closed on startup collision, and sort lexicographically for stable KV-Cache prefixes.

#### Exposure Tiers & Task Binding (`TaskScopedToolExecutor`)
- Extend `SandboxedToolExecutor::scoped_for_task` ([src/skills/mod.rs:144](../src/skills/mod.rs#L144)) to bind `(active_scope: ActiveScope, complexity: TaskComplexity, allow_reminder_for_member: bool)`.
- Enforce `complexity` consistently in **both** `definitions()` and `execute()`:
  1. **`hot` tier (cap `<= 6` tools total across all servers)**:
     - Only operator-configured `hot` tools that are `APPROVED`, whose server breaker is closed, and that satisfy `(active_scope, effective_tier, complexity)` are exposed directly as native `ToolSpec`s.
     - `TaskComplexity::FastTool` (`<= 3` steps) exposes builtin tools + `hot` `read_only` MCP tools only.
     - `TaskComplexity::DeepPlan` (`<= 12` steps) exposes builtin tools + all authorized `hot` tools + `mcp_discover` / `mcp_invoke`.
  2. **`catalog` tier (`mcp_discover` + `mcp_invoke`, exposed only in `DeepPlan` when `>= 1` authorized non-hot MCP tool exists)**:
     - `mcp_discover(query: string, limit?: 1..=5)`:
       - Pre-filters catalog by `(active_scope, effective_tier, status == Approved, server_healthy)` **before** search — unauthorized tools are invisible and unenumerable.
       - Runs pure-Rust hybrid ranking: SQLite FTS5 (`jieba-rs` over `server_id + tool_name + sanitized_description + param_names`) fused via RRF with optional Stage B `memory_embeddings(source_kind = 'mcp_tool')` cosine similarity (cosine floor derived from `(emb.meta().min_cosine - 0.08).clamp(0.35, 0.55)`, overridable per config).
       - Formats compact XML `<mcp_catalog_hits>` with every attribute/text passed through `escape_xml_text`, dropping whole `<hit>` elements to stay within `<= 2,400` chars (never slicing open XML tags!).
     - `mcp_invoke(tool_id: string, arguments: object)`:
       - Re-verifies **every** security gate independently of `mcp_discover` (scope policy, trust tier, complexity, live pin status == `APPROVED`, circuit breaker, 12-keyword JSON Schema validation, side-effect budget).
       - On any unauthorized or unknown `tool_id`, returns a uniform opaque error (`"tool unavailable or unauthorized in this scope"`).
     - Zero wire changes to `OpenAiCompatibleLlm` / `AnthropicCompatibleLlm` tool loops (no mid-loop tool-list mutation that would bust prompt caches).

#### Closing the Stage 1 & `classify_task_complexity` Routing Gap
To ensure natural MCP requests (e.g., *"帮我在 GitHub 提个 issue"*, *"查下 Jira PROJ-12"*) are never stranded in `REPLY_FAST` or `FastTool`:
1. **Stage 1 (`build_gate_questions`, [src/cognition/mod.rs:3202](../src/cognition/mod.rs#L3202))**:
   - Update `DELEGATE_TASK` description from `(search/reasoning)` to `(external tools/actions/reminders/search/reasoning)`.
   - When `McpGateway` has authorized tools for `(scope, primary_tier)`, inject a compact `trusted_meta["mcp_domains"]` list of authorized server/domain labels (`<= 15` tokens in Stage 1 only; **`0` tokens in `VoiceFast`**).
2. **Complexity promotion (`classify_task_complexity`, [src/cognition/mod.rs:3148](../src/cognition/mod.rs#L3148))**:
   - Run a `0ms` in-memory keyword/alias match `McpCatalog::has_matching_catalog_or_write_tool(&slow_goal, &scope, primary_tier)` over authorized catalog/write server names, tool names, and action keywords. On any hit, promote the delegated task directly to **`TaskComplexity::DeepPlan`** (guaranteeing `>= 5` steps for `mcp_discover -> mcp_invoke -> synthesis` + retries).

### 1.4 Security & Integrity Architecture (System 0)

#### 1) Canonical Cryptographic Pinning, Rug-Pull Quarantine & Instant Cross-Process Revoke
Table `mcp_tool_pins` in `events.db`:
```sql
CREATE TABLE IF NOT EXISTS mcp_tool_pins (
  server_id         TEXT NOT NULL,
  tool_name         TEXT NOT NULL,
  canonical_id      TEXT NOT NULL UNIQUE,
  schema_sha256     TEXT NOT NULL,
  status            TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'QUARANTINED')),
  quarantine_reason TEXT,
  first_seen_at     INTEGER NOT NULL,
  approved_at       INTEGER,
  last_seen_at      INTEGER NOT NULL,
  PRIMARY KEY (server_id, tool_name)
);
```
- **Deterministic Canonical Hash**:
  - Normalize missing vs `null` `annotations` to `Value::Null`; normalize integral JSON floats (`1.0 -> 1` when `f.fract() == 0.0` and within `i64` range); serialize via sorted-key `serde_json` over raw pre-truncation `{server_id, name, description, inputSchema, annotations}` (so hidden suffixes past char 240 still change the hash, while benign `null`/float formatting differences never cause false-positive quarantines).
- **Drift handling**:
  - Same `(server_id, tool_name)` with identical `schema_sha256`: retain status, update `last_seen_at`.
  - Different `schema_sha256`: unless `pinPolicy == "dev"`, immediately set `status = 'QUARANTINED'`, `quarantine_reason = 'schema_hash_drift'`, log `tracing::error!`, and remove from active catalog until operator runs `just-martin mcp approve <server> [tool]`.
  - Newly discovered tool: `PENDING` under `pinPolicy = "strict"` (default for `streamable-http`), `APPROVED` under `pinPolicy = "tofu"` (default for local `stdio`) if it passes the Schema Metadata Firewall.
- **Cross-process live refresh (`PRAGMA data_version`)**:
  - `just-martin mcp approve|revoke` writes SQLite from a separate CLI process. Before serving `definitions()`, `mcp_discover`, or `mcp_invoke`, `McpGateway` checks SQLite `PRAGMA data_version` (`< 0.05ms`); whenever another process committed to `events.db`, `McpGateway` immediately reloads `mcp_tool_pins` statuses into RAM so **`mcp revoke` quarantines tools immediately on a running bot**.

#### 2) Recursive Schema Metadata Firewall & Pure-Rust JSON Schema Validator
Executed recursively on every tool returned by `tools/list` before pinning/indexing:
1. **Unicode stripping**: Remove invisible format/control chars (`Cf`, zero-width joiners, bidi overrides `U+202A..U+202E`, `U+2066..U+2069`).
2. **Recursive injection scan (`depth <= 6`, `properties <= 32`, total minified schema `<= 4 KiB`)**:
   - Validate every property key name matches `^[a-zA-Z0-9_.-]{1,64}$` (rejects keys smuggling prompts/XML).
   - Recursively inspect tool `description` AND every nested `description`, `title`, `default`, `enum` string, and `items`/`properties` text using `crate::persona::is_persona_override_directive` ([src/persona/mod.rs:589](../src/persona/mod.rs#L589)) plus explicit tool-exfiltration/XML-breakout patterns (`</tool_result>`, `</mcp_result>`, `</mcp_catalog_hits>`, `<system>`, `exfiltrate`, `~/.ssh`, `env var`, `API_KEY`). Any hit marks the tool `QUARANTINED` (`poisoned_metadata`).
3. **Allowlisted structural keywords**: Keep only the 12 structural JSON Schema keywords (`type`, `properties`, `required`, `enum`, `items`, `minimum`, `maximum`, `minLength`, `maxLength`, `description`, `default`, `additionalProperties`), stripping `examples`/`const`/vendor extension fields, and capping `description <= 240` chars / property descriptions `<= 120` chars.
4. **Pure-Rust Recursive Argument Validator (~120 LoC, zero extra crates)**:
   - Validates `arguments` against the kept 12 keywords before every `tools/call` (checking required keys, primitive/array/object types, numeric/string bounds, `enum` membership, and rejecting undeclared keys unless `additionalProperties` explicitly permits them).
   - **Fix existing tool-loop malformed-JSON hazard**: In `OpenAiCompatibleLlm::run_tool_loop` ([src/cognition/mod.rs:482-483](../src/cognition/mod.rs#L482-L483)), replace `.unwrap_or(serde_json::json!({}))` with an immediate `<tool_error>` returned to the model without invoking `executor.execute(...)` (prevents truncated JSON from triggering mutating tools with empty `{}`).

#### 3) Trust, Scope IFC, Stateful Isolation & Pessimistic Side-Effect Fence
Declarative server & tool policy in `config/mcp-servers.json` (path via `JUST_MARTIN_MCP_CONFIG`):
```json
{
  "servers": {
    "github-docs": {
      "transport": "streamable-http",
      "url": "https://api.example-mcp.dev/mcp",
      "allowLocalhost": false,
      "headerEnvs": { "Authorization": "GITHUB_MCP_AUTH" },
      "pinPolicy": "strict",
      "startup": "on_demand",
      "idleTtlSecs": 600,
      "sessionIsolation": "shared_stateless",
      "scopePolicy": "all",
      "minTrustTier": "MEMBER",
      "defaultMutability": "side_effecting",
      "maxInflight": 4,
      "timeoutMs": 12000,
      "tools": {
        "search_issues": {
          "exposure": "hot",
          "mutability": "read_only",
          "cacheTtlSecs": 120
        },
        "create_issue": {
          "exposure": "catalog",
          "mutability": "side_effecting",
          "minTrustTier": "OWNER",
          "scopePolicy": "private_only"
        }
      }
    },
    "local-notes": {
      "transport": "stdio",
      "command": "node",
      "args": ["./tools/notes-mcp/dist/index.js"],
      "envPass": [],
      "env": { "NOTES_DIR": "./data/notes" },
      "pinPolicy": "tofu",
      "sessionIsolation": "per_scope",
      "scopePolicy": "private_only",
      "minTrustTier": "OWNER",
      "defaultMutability": "side_effecting"
    }
  }
}
```
Key enforcement rules:
- **Never trust remote `readOnlyHint: true`**: Remote `ToolAnnotations` may only *tighten* policy (e.g., `destructiveHint: true` forces `side_effecting` + `minTrustTier >= OWNER`), never relax `defaultMutability: "side_effecting"`.
- **Channel Privilege Ceiling synergy**: `ScopeFirewall` caps public group `effective_tier` at `TRUSTED` ([RFC-0001 §3](RFC-0001-architecture.md#L96)), so `minTrustTier: "OWNER"` tools are physically unreachable from any group chat.
- **Stateful Cross-Scope Isolation (`sessionIsolation`)**:
  - `"shared_stateless"` (pure external APIs) vs `"per_scope"` (separate session/process per `ActiveScope`, LRU cap `<= 8` active scopes).
  - **Post-auth spawn rule**: `on_demand` / `per_scope` transports are **never** spawned until `(scopePolicy, effective_tier >= minTrustTier, pin == APPROVED)` passes, preventing unprivileged callers from churning the LRU process pool.
- **Pessimistic Side-Effect Fence + Post-Commit Receipt Recovery**:
  - `TaskScopedToolExecutor` maintains `committed_side_effects: AtomicBool`, `mutating_mcp_calls: AtomicUsize` (cap `<= 2` per slow task), and `committed_receipts: Mutex<Vec<String>>`.
  - Before dispatching any non-`read_only` MCP tool, System 0 sets `committed_side_effects = true` and records a pending/completed receipt (`server_id::tool_name`).
  - `RoleLlmRouter::run_tool_loop` ([src/cognition/router.rs:199](../src/cognition/router.rs#L199)) refuses failover replay once `has_committed_side_effects() == true`.
  - **Anti-ghosting recovery**: If `run_tool_loop` fails (non-cancelled) *after* `has_committed_side_effects() == true`, `SlowWorker::execute` ([src/cognition/worker.rs:351](../src/cognition/worker.rs#L351)) does **not** silently fail/ghost the user — it synthesizes a deterministic fail-safe `FoldedTaskResult` reporting the exact `committed_receipts` so `VoiceFast` informs the user that the action already ran instead of prompting them to retry and duplicate the side effect!

#### 4) Hardened `StdioTransport` & `StreamableHttpTransport`
- **`StdioTransport` (Cross-Platform Windows + Linux, zero `unsafe`)**:
  - `Command::env_clear()`, injecting only a minimal OS runtime baseline (`PATH` on Unix; `PATH`, `SYSTEMROOT`, `COMSPEC`, `PATHEXT`, `TEMP`, `SystemDrive`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA` on Windows — **never** `.env` bot/LLM keys) + server-specific `envPass` / `env`.
  - Document preference for direct binaries (`node`, `uv`, executable path) over `.cmd`/`.bat` shims on Windows; warn on `.cmd`/`.bat` detection.
  - Always spawn a concurrent bounded **`stderr` drain task** (`Stdio::piped()`, 4 KiB chunks logged at `tracing::debug!`, dropping overflow) alongside the `stdout` JSON-RPC reader (`<= 1 MiB` line cap) so verbose servers can never deadlock on a full OS pipe buffer.
  - `kill_on_drop(true)` + graceful shutdown protocol: close child `stdin`, await `stdout` EOF / process exit for up to `1.5s` (giving grandchildren time to exit cleanly), then call `child.kill().await` + `child.wait().await`.
- **`StreamableHttpTransport` (`ScopeFirewall::assert_mcp_url_safe`)**:
  - New `ScopeFirewall::assert_mcp_url_safe(raw_url, allow_localhost)`:
    - When `allow_localhost == false`: identical strict public-IP pinning as `assert_url_safe`.
    - When `allow_localhost == true` and host is `"localhost"`, `127.0.0.1`, or `[::1]`: **hard-pin directly to loopback `127.0.0.1` / `::1` without external OS DNS lookup** (blocks DNS rebinding & `/etc/hosts` LAN tricks), while continuing to reject `0.0.0.0`, RFC1918 LAN IPs, link-local, and `169.254.169.254`.
    - Fix IPv6 literal bracket handling: skip `resolve_to_addrs` when `url.host()` is already `Host::Ipv4`/`Host::Ipv6` (or strip `[` `]` before pinning).
  - Re-run `assert_mcp_url_safe` on every reconnect (handles CDN/ALB IP rotation); enforce per-call `timeoutMs` via `tokio::time::timeout` (not a hardcoded 15s client timeout); validate `Mcp-Session-Id` against `^[\x21-\x7E]{1,128}$`; cap SSE chunk lines at `<= 64 KiB` and total HTTP response body at `<= 512 KiB`.
- **Output Sanitization & Cancellation**:
  - Truncate plain text to `<= 3,600` chars **before** `escape_xml_text`, wrap in `<mcp_result server="..." tool="..." trust="untrusted" truncated="...">...</mcp_result>` (with escaped attributes).
  - Image blocks undergo magic-byte validation (`<= 4 MiB`); non-image binary blobs are byte-capped or omitted.
  - On `cancel.cancelled()` (including `Recall` of any burst `source_event_ids`), immediately transmit JSON-RPC `notifications/cancelled`.

### 1.5 Performance, Resilience & Shutdown
- **Non-blocking startup**: `eager` servers initialize concurrently in background (`<= 2s` grace); `on_demand` servers connect on first authorized call and reap after `idleTtlSecs`.
- **Multiplexing & Breaker**: One background reader per active transport demultiplexes monotonic `u64` request IDs via `oneshot::Sender`; per-server concurrency semaphore (`default 4`) + sliding-window circuit breaker (50% failure over 60s, min 4 calls, 30s open cooldown).
- **Partitioned Read-Only TTL Cache**: Bounded LRU (256 entries, `<= 2 MiB`) keyed by `(cache_partition, server_id, tool_name, canonical_args_sha256)`, where `cache_partition == "global"` ONLY if `scopePolicy == "all" && sessionIsolation == "shared_stateless"`, otherwise `scope.to_key()`.
- **Clean Shutdown in `AgentRuntime::run` ([src/runtime/mod.rs:522](../src/runtime/mod.rs#L522))**: Invoke `engine.shutdown_mcp().await` inside `SHUTDOWN_DRAIN_TIMEOUT` to concurrently close `stdin`/reap all `StdioTransport`s and issue HTTP `DELETE` for active `Mcp-Session-Id`s.

### 1.6 Operator CLI Surface
- `just-martin mcp list` — server health, breaker state, and tool counts (`approved / pending / quarantined`).
- `just-martin mcp sync` — runs Schema Metadata Firewall, computes canonical hashes, reports drifted/new tools.
- `just-martin mcp approve <server_id> [tool_name|--all]` — approves pinned hashes into `mcp_tool_pins`.
- `just-martin mcp revoke <server_id> [tool_name|--all]` — quarantines immediately (live bot picks up via `PRAGMA data_version`).

---

## Part II: Social-Native, Recall-Safe, Multimodal-LLM Sticker Engine

### 2.1 Core Principles & Scope Separation

1. **Two Physically Disjoint Libraries**:
   - **Group Harvested Bank (`scope = 'group/<platform>/<safe_id>'`)**: Strictly scoped per group; **never** learns from `private/*` DMs, **never** shares harvested memes across groups. Default cap `maxStickersPerScope = 200` `ACTIVE` stickers per group via LFU-Decay eviction (preserving classic high-seen and pinned memes).
   - **Read-Only Curated Persona Packs (`scope = 'pack/<safe_name>'`, under `data/stickers/packs/<pack>/`)**: Operator-curated persona stickers reconciled on startup (mirroring `sync_disk_wiki`: removing deleted pack rows and their `memory_embeddings` transactionally). Readable across groups (and DMs only when `allowCuratedInDm = true`).
2. **Zero Extra Online LLM Calls by Default & Zero KV-Cache Busting**:
   - Sticker catalogs are **never** injected into Zone 1–4 prompts.
   - `data/persona/styles/group_chat.md` (static Zone 1) documents concise `<sticker vibe="..."/>` intent emission.
   - System 0 owns parsing, stripping, affect/cooldown gating, `<2ms` hybrid retrieval (plus optional Top-K fast-LLM rerank), platform wire dispatch, and recall erasure.

### 2.2 SQLite Schema & Safe Table-Swap Migrations (Zero-Split-Brain)

SQLite cannot alter existing `CHECK` constraints via `ALTER TABLE`, and external-content FTS5 requires an explicit `INTEGER PRIMARY KEY` (`VACUUM` rewrites implicit `rowid`s and causes `SQLITE_CORRUPT_VTAB`). Therefore `ScopedMemoryStore::ensure_schema_migrations` ([src/memory/store.rs:486](../src/memory/store.rs#L486)) inspects `sqlite_master.sql` and performs transactional table-swap migrations (identical to the existing `_events_v0_legacy` pattern at [src/memory/store.rs:543-635](../src/memory/store.rs#L543-L635)):

1. **`memory_embeddings` table-swap migration**:
   - If existing DDL lacks `'mcp_tool'`, rename to `_memory_embeddings_v1_legacy`, recreate with `CHECK (source_kind IN ('wiki', 'event', 'sticker', 'mcp_tool'))`, copy all rows, drop legacy table, recreate `idx_mem_emb_scope_model`.
2. **`sticker_bank` table-swap migration + explicit `sticker_id`**:
   - If existing DDL lacks `sticker_id` or `'pack/%'`, rename to `_sticker_bank_v0_legacy`, create upgraded schema below, migrate existing rows (`sha256 = phash`, `status = 'ACTIVE'`, `created_at = last_seen_at`), drop legacy table, and populate `sticker_bank_fts`:

```sql
CREATE TABLE IF NOT EXISTS sticker_bank (
  sticker_id             INTEGER PRIMARY KEY AUTOINCREMENT,
  scope                  TEXT NOT NULL CHECK (
                           scope LIKE 'group/%/%' OR scope LIKE 'pack/%'
                         ),
  phash                  TEXT NOT NULL,            -- 32-hex 128-bit compound dHash (full 64b + caption-ROI 64b)
  sha256                 TEXT NOT NULL,            -- Exact raw-file SHA-256 for O(1) dedup
  status                 TEXT NOT NULL DEFAULT 'CANDIDATE'
                           CHECK (status IN ('CANDIDATE', 'ACTIVE', 'REJECTED')),
  reject_reason          TEXT,                     -- 'vision_nsfw' | 'vision_selfie' | 'vision_screenshot' | 'vision_qr' | 'vision_not_meme' | 'poisoned_text' | 'operator_ban'
  file_path              TEXT NOT NULL DEFAULT '', -- Unique per-gen filename `<phash>_<short_uuid>.<ext>` under data/stickers/; empty when REJECTED
  platform_ref           TEXT,                     -- Telegram native file_id (zero-upload, supports .webp/.tgs/.webm/.mp4)
  platform_unique_id     TEXT,                     -- Telegram file_unique_id / QQ md5 or emoji_id for 0-download L0 cache hits
  media_kind             TEXT NOT NULL DEFAULT 'sticker'
                           CHECK (media_kind IN ('sticker', 'animation', 'photo')),
  mime_type              TEXT NOT NULL DEFAULT 'image/webp',
  is_animated            INTEGER NOT NULL DEFAULT 0,
  visual_desc            TEXT,                     -- Vision LLM visual summary (sanitized)
  ocr_text               TEXT,                     -- Vision LLM meme-text OCR (sanitized)
  vibe_tags_seg          TEXT NOT NULL DEFAULT '', -- jieba-rs segmented (visual_desc + ocr_text + vibe_tags + usage_example)
  usage_example          TEXT,                     -- Vision LLM contextual usage grounded in group chat
  emotion_fit_json       TEXT NOT NULL DEFAULT '["playful","neutral"]',
  forbidden_tempos_json  TEXT NOT NULL DEFAULT '["somber"]',
  seen_count             INTEGER NOT NULL DEFAULT 1,
  distinct_senders       INTEGER NOT NULL DEFAULT 1,
  sent_count             INTEGER NOT NULL DEFAULT 0,
  feedback_score         REAL NOT NULL DEFAULT 0.0,-- Clamped [-2.0, +3.0] from passive 90s feedback
  pinned                 INTEGER NOT NULL DEFAULT 0,
  created_at             INTEGER NOT NULL,
  last_seen_at           INTEGER NOT NULL,
  last_sent_at           INTEGER NOT NULL DEFAULT 0,
  UNIQUE (scope, phash)
);

CREATE INDEX IF NOT EXISTS idx_sticker_scope_sha256 ON sticker_bank(scope, sha256);
CREATE INDEX IF NOT EXISTS idx_sticker_scope_status ON sticker_bank(scope, status, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_sticker_scope_unique_id ON sticker_bank(scope, platform_unique_id)
  WHERE platform_unique_id IS NOT NULL;

-- Scoped image/Vision understanding cache (covers non-meme photos/screenshots too, strictly per-scope
-- & recall-erasable so neither StickerCurator nor online Vision ever parses the same image twice).
CREATE TABLE IF NOT EXISTS media_understanding_cache (
  scope                  TEXT NOT NULL CHECK (
                           scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                         ),
  sha256                 TEXT NOT NULL,
  platform_unique_id     TEXT,
  phash                  TEXT,
  mime_type              TEXT NOT NULL DEFAULT 'image/jpeg',
  summary_text           TEXT NOT NULL,            -- Sanitized concise visual + OCR summary
  is_complex_detail      INTEGER NOT NULL DEFAULT 0,-- 1 for code/charts/dense screenshots where targeted Q&A may still inspect pixels
  cached_thumb_path      TEXT,                     -- Optional <=512px local thumb under data/media_cache/ for zero-redownload follow-up
  created_at             INTEGER NOT NULL,
  last_hit_at            INTEGER NOT NULL,
  PRIMARY KEY (scope, sha256)
);

CREATE INDEX IF NOT EXISTS idx_media_cache_unique_id
  ON media_understanding_cache(scope, platform_unique_id)
  WHERE platform_unique_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_media_cache_lru
  ON media_understanding_cache(scope, last_hit_at DESC);

CREATE TABLE IF NOT EXISTS media_cache_sightings (
  scope                  TEXT NOT NULL,
  sha256                 TEXT NOT NULL,
  event_id               TEXT NOT NULL,
  PRIMARY KEY (scope, sha256, event_id),
  FOREIGN KEY (scope, sha256) REFERENCES media_understanding_cache(scope, sha256) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_media_cache_sightings_event
  ON media_cache_sightings(scope, event_id);

CREATE TABLE IF NOT EXISTS sticker_sightings (
  scope                  TEXT NOT NULL,
  phash                  TEXT NOT NULL,
  event_id               TEXT NOT NULL,
  actor_id               TEXT NOT NULL,
  seen_at                INTEGER NOT NULL,
  PRIMARY KEY (scope, phash, event_id),
  FOREIGN KEY (scope, phash) REFERENCES sticker_bank(scope, phash) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sticker_sightings_event ON sticker_sightings(scope, event_id);

-- External-content FTS5 bound to explicit `sticker_id` (VACUUM-safe!)
-- NEVER use `INSERT OR REPLACE` on `sticker_bank`; always use `ON CONFLICT(scope, phash) DO UPDATE`.
CREATE VIRTUAL TABLE IF NOT EXISTS sticker_bank_fts USING fts5(
  vibe_tags_seg,
  scope UNINDEXED,
  phash UNINDEXED,
  content='sticker_bank',
  content_rowid='sticker_id',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_sticker_ai AFTER INSERT ON sticker_bank
WHEN NEW.status = 'ACTIVE' AND NEW.vibe_tags_seg != ''
BEGIN
  INSERT INTO sticker_bank_fts(rowid, vibe_tags_seg, scope, phash)
  VALUES (NEW.sticker_id, NEW.vibe_tags_seg, NEW.scope, NEW.phash);
END;

CREATE TRIGGER IF NOT EXISTS trg_sticker_bu BEFORE UPDATE OF status, vibe_tags_seg ON sticker_bank
WHEN OLD.status = 'ACTIVE' AND OLD.vibe_tags_seg != ''
BEGIN
  INSERT INTO sticker_bank_fts(sticker_bank_fts, rowid, vibe_tags_seg, scope, phash)
  VALUES ('delete', OLD.sticker_id, OLD.vibe_tags_seg, OLD.scope, OLD.phash);
END;

CREATE TRIGGER IF NOT EXISTS trg_sticker_au AFTER UPDATE OF status, vibe_tags_seg ON sticker_bank
WHEN NEW.status = 'ACTIVE' AND NEW.vibe_tags_seg != ''
BEGIN
  INSERT INTO sticker_bank_fts(rowid, vibe_tags_seg, scope, phash)
  VALUES (NEW.sticker_id, NEW.vibe_tags_seg, NEW.scope, NEW.phash);
END;

CREATE TRIGGER IF NOT EXISTS trg_sticker_bd BEFORE DELETE ON sticker_bank
WHEN OLD.status = 'ACTIVE' AND OLD.vibe_tags_seg != ''
BEGIN
  INSERT INTO sticker_bank_fts(sticker_bank_fts, rowid, vibe_tags_seg, scope, phash)
  VALUES ('delete', OLD.sticker_id, OLD.vibe_tags_seg, OLD.scope, OLD.phash);
END;
```

### 2.3 Non-Blocking Async Intake, 128-bit Compound Dedup & Multimodal LLM Curation

**Design Principle**: Zero local OCR, zero local QR scanner (`rqrr`), zero local ML or aspect-ratio heuristics. All semantic understanding, meme-text reading, meme-vs-photo classification, and 5-category safety vetting run on **`LlmTier::Vision`**.

#### Layer 0: Non-Blocking Async Intake & 128-bit Compound Perceptual Dedup (Off Hot Path!)
To guarantee `0ms` latency impact on `handle_frame_dispatch` and `frame_slots` (even on QQ where inbound media carry short-lived CDN URLs and 95% of ambient memes end in `GateAction::Ignore`):
1. **Hook Point**: At the end of Stage 0.1 (`persist_events == true` ONLY — skipped during `!persist_events` eval replays), after `append_inbound_event` commits to SQLite, enqueue eligible attachments via non-blocking `mpsc::channel(64)` (`try_send`) to `StickerCurator`'s intake worker.
2. **Eligibility Gate**:
   - `scope.is_group()`, `effective_tier >= TrustTier::Member`, not self-echo;
   - `!ev.is_automatic_forward()`, and **only** direct `ev.attachments` (allows direct single-message user forwards of memes; **never** scrapes nested `forward_context.items` merged chat-history bundles);
   - Default `intakeMode = "stickers_and_memes"`: accepts `AttachmentKind::Sticker`, `AttachmentKind::Image`, and `AttachmentKind::Animation` (optional `"stickers_only"` mode accepts `AttachmentKind::Sticker` only).
3. **Preserve Telegram Animated/Video Sticker `file_id` ([src/adapters/telegram.rs:816-822](../src/adapters/telegram.rs#L816-L822))**:
   - Always store `att.local_path = Some(fid.to_string())` even when `is_animated == true` (`.tgs`/`.webm`), so `platform_ref` keeps the native Telegram `file_id` while `thumbnail_url` provides the static JPEG preview for hashing and Vision LLM curation (`hydrate_attachment` already guards `!att.is_animated` so `.tgs`/`.webm` is never downloaded as a static image).
4. **Background Fetch, Resize & 128-bit Compound `dHash` (Zero SQLite Lock Held)**:
   - For QQ HTTP CDN URLs (not yet hydrated to data URI), fetch asynchronously via `ScopeFirewall` IP-pinned Anti-SSRF (`<= 4 MiB` + `sniff_image_mime`).
   - Decode first frame with minimal pure-Rust `image` (`opt-level = 2` in dev):
     - Downscale oversized static `Image` memes (`> 512px`) to `<= 512px` WebP/JPEG before saving to disk (keeping animated GIF/WebP intact up to `<= 2 MiB`) — keeps 200 stored stickers under `< 30 MiB` instead of `800 MiB`.
     - Compute **128-bit compound perceptual key** (`32-hex`):
       - `full_dhash`: `9x8` grayscale gradient (`u64`) over full frame;
       - `roi_dhash`: `9x8` grayscale gradient (`u64`) over caption/center ROI `[y: 45%..100%, x: 10%..90%]`.
     - **Degenerate-entropy guard (fixes white-background text memes & Panda-head collisions!)**:
       - If `full_dhash.count_ones() <= 6 || full_dhash.count_ones() >= 58` (flat/white-bg cards), disable fuzzy Hamming merge and deduplicate on **exact `sha256` only**!
       - For normal-entropy images: merge into existing `CANDIDATE`/`ACTIVE` when `full_hd <= 3 && roi_hd <= 2` (absorbs QQ/TG JPEG recompression while keeping distinct Panda-head captions separate!).
       - Match `REJECTED` tombstones **only** on exact `sha256` (or `full_hd <= 1 && roi_hd <= 1`) so a rejected white-background screenshot can never suppress future text memes.
5. **Bounded `CANDIDATE` Buffer & Race-Free Storage**:
   - Preserving `dailyVisionLimit: None` while preventing disk exhaustion on giant floods: enforce `maxPendingCandidatesPerScope = 24` (global `<= 128`); when full, evict+unlink the oldest `seen_count == 1` uncurated `CANDIDATE` (or skip new single-sighting candidates) while keeping unlimited daily Vision throughput.
   - Use unique per-generation filenames `data/stickers/<scope_sha16>/<phash>_<short_uuid>.<ext>` (eliminates unlink/re-send filename TOCTOU!).
   - Inside the SQLite insert transaction, verify `EXISTS (SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND event_type = 'message' AND recalled_at IS NULL)` before inserting `sticker_bank` (`ON CONFLICT(scope, phash) DO UPDATE`) + `sticker_sightings`; if the event was already recalled while fetching/decoding, abort and unlink the file immediately.

#### Layer 1: Background `StickerCurator` Daemon (Multimodal LLM Brain)
Runs as a background task in `AgentRuntime::run` (added to `drain_fut` on graceful shutdown), zero-lock during Vision/Embedding HTTP:
- **No Daily Vision Cap (`dailyVisionLimit: None`)**: Bounded concurrency via semaphore (`maxConcurrentCurations = 2`) so multi-image bursts curate smoothly in background without blocking chat. Optional `quorumMinSenders` defaults to `1` (instant learning; operator can raise to `2` for mega-groups).
- **Single Multimodal LLM Call (`LlmTier::Vision`, `<= 512px` thumbnail + up to 2 preceding non-recalled XML-escaped group messages)**:
  - Structured JSON output:
    - `safety`: `{ is_nsfw_or_gore, is_real_human_photo_or_selfie, is_chat_screenshot_or_pii, is_sensitive_political_or_hate, is_ad_or_qrcode }`
    - `is_meme_or_sticker`: bool
    - `visual_desc` (`<= 80` chars), `ocr_text` (`<= 80` chars), `vibe_tags` (`3..=8` tags), `usage_example` (`<= 80` chars)
    - `emotion_fit` (subset of `lively | warm | playful | neutral`), `forbidden_tempos` (System 0 always injects `"somber"`!)
  - **Fail-Closed + Text-Poisoning Quarantine**:
    - Any `safety.* == true`, `!is_meme_or_sticker`, unparseable JSON, **or** `crate::persona::is_persona_override_directive` matching `visual_desc`/`ocr_text`/`vibe_tags`/`usage_example` → CAS update to `status = 'REJECTED'`, `file_path = ''`, unlink unique disk file!
  - **CAS Promotion (Anti-Recall-Resurrection)**:
    - `UPDATE sticker_bank SET status = 'ACTIVE', ... WHERE scope = ?1 AND phash = ?2 AND status = 'CANDIDATE' AND EXISTS (SELECT 1 FROM sticker_sightings WHERE scope = ?1 AND phash = ?2)`. If all sightings were recalled during Vision HTTP, abort promotion and delete the file.
- **Unified `EmbeddingIndexer` Backfill (`memory_embeddings`)**:
  - Extend `EmbeddingIndexer::sync_pending_once` ([src/memory/embedding.rs:450](../src/memory/embedding.rs#L450)) so it backfills missing vectors for **all three** derived kinds (`wiki`, `ACTIVE` `sticker_bank`, and `APPROVED` `McpCatalog` tools) with `WHERE EXISTS` CAS guards — ensuring `prune_stale_model_embeddings` model switches or transient embedding outages automatically rebuild sticker & MCP vectors!
- **Default `200`-Sticker Per-Group Cap & LFU-Decay Eviction**:
  - Maintain `maxStickersPerScope = 200` `ACTIVE` stickers per group by default (configurable; separate cap `<= 1,000` `REJECTED` tombstones LRU-pruned).
  - Evict lowest utility non-pinned stickers:
    $$\text{Utility}(s) = \ln(1 + \text{seen\_count}) \cdot \exp\!\left(-\frac{\Delta t_{\text{days}}}{30}\right) + 0.35 \cdot \text{feedback\_score}$$
    Atomically delete DB rows (`ON DELETE CASCADE` clears sightings, trigger clears FTS5, same-tx deletes `memory_embeddings`), then unlink unique `<phash>_<short_uuid>.<ext>` files post-commit.

#### Atomic Recall Erasure (`ScopedMemoryStore::tombstone_recall`)
Inside `tombstone_recall` ([src/memory/store.rs:1401](../src/memory/store.rs#L1401), where `disk_io_lock` is already held!):
1. Delete matching rows from `sticker_sightings WHERE scope = ?1 AND event_id = ?2` AND `media_cache_sightings WHERE scope = ?1 AND event_id = ?2`.
2. For each affected `phash` in `sticker_bank`, recount remaining sightings (`COUNT(*)`, `COUNT(DISTINCT actor_id)`):
   - If `remaining == 0 && pinned == 0`: capture `file_path`, delete row from `sticker_bank` (trigger removes FTS5) and `memory_embeddings(scope, 'sticker', phash)`, then unlink `file_path` post-commit while still holding `disk_io_lock`.
   - Else update `seen_count` and `distinct_senders`.
3. For each affected `sha256` in `media_understanding_cache`, if remaining sightings == 0, delete row and unlink `cached_thumb_path` post-commit while holding `disk_io_lock`.
4. Startup orphan GC reconciles any files under `data/stickers/` or `data/media_cache/` not referenced in SQLite.

#### Three-Tier Scoped Image & Vision Cache (Zero Redundant Downloads & Zero Double Parsing)
Unifies the existing in-RAM `recent_media_cache` (32 entries, keyed by `(scope, event_id)` at [src/cognition/mod.rs:47](../src/cognition/mod.rs#L47)) with persistent SQLite caches (`sticker_bank` + `media_understanding_cache`), strictly isolated per `scope` (Group A cache never hits Group B) and recall-erasable:
1. **L0 — Zero-Download Platform Key Hit (`<0.5ms`, `0` bytes downloaded, `0` Vision tokens)**:
   - Before downloading Telegram `getFile` or QQ CDN URLs, adapters / Stage 0 query `(scope, platform_unique_id)` (Telegram `file_unique_id` / QQ `md5` or `emoji_id`) against `sticker_bank(ACTIVE)` and `media_understanding_cache`.
   - On hit: skip HTTP download entirely! Populate `AttachmentRef.summary` directly from cached `visual_desc + ocr_text` (for known stickers) or `summary_text` (for cached images).
2. **L1 — Content Hash (`sha256` + 128-bit compound `dHash`) Hit (`0` Vision tokens)**:
   - When the same meme/image is re-uploaded with a new platform ID or recompressed CDN URL, `sha256` / compound `dHash` hits `sticker_bank` (`ACTIVE` or `REJECTED`) or `media_understanding_cache` — reusing the cached understanding with **0 Vision LLM calls**.
   - **Fast-Path Vision Bypass for Known Stickers**: If every attachment in a turn is a known `ACTIVE` sticker whose `summary` is already populated from cache, `SocialEngine` keeps the turn on **`VoiceFast` (`LlmTier::Fast`, text-only)** instead of escalating to `LlmTier::Vision` — cutting latency by ~5x and Vision cost to $0 on familiar group memes!
   - **Smart Detail Bypass for Complex Photos**: When a user explicitly quotes/addresses a non-meme `is_complex_detail == 1` photo (e.g., dense code screenshot or chart, asking *"看下第 42 行报错"*), `SocialEngine` still escalates to `LlmTier::Vision`, reading the cached bytes from `recent_media_cache` / `cached_thumb_path` (0 re-download!) so fine visual details are never lost.
3. **L2 — Cross-Path Sharing, Background Short VLM Captioning, Zone 4 Cross-Turn Recall & Single-Flight Dedup**:
   - Online `LlmTier::Vision` calls and background `StickerCurator` share `media_understanding_cache` + an in-memory **Single-Flight map** keyed by `(scope, sha256)`: if two group members send the exact same new meme within the same second, only **1** Vision call fires and both share the result.
   - **Async Short Visual Captioning (`mediaCaptionEnabled`, `mediaCaptionAmbient`, `mediaCaptionMaxChars`)**: after a Vision turn succeeds (and optionally on ignored `>= Member` group images when per-scope `mediaCaptionAmbient = true`), `SocialEngine::spawn_background_media_captioning` runs a detached, bounded (`<= 2` images/turn, 8s timeout, `<= 512px` JPEG thumbnail, daily quota & single-flight guarded) `LlmTier::Vision` call producing a terse objective visual caption (`<= mediaCaptionMaxChars`, default `60` chars, stripped of `<think>` blocks and screened by `is_persona_override_directive`) instead of storing only the bot's chatty reply stub; on VLM failure it falls back cleanly to the sanitized reply hint.
   - **KV-Cache-Safe Cross-Turn Visual Recall (`<recent_media_captions>`)**: because historical `events.payload_json` is NEVER mutated after persistence (preserving 100% of Zone 3 Prefix KV-Cache), subsequent turns query `list_recent_media_captions_for_scope` (joining recent non-recalled events with `media_cache_sightings` + `media_understanding_cache`, skipping entries already baked into Zone 3 via L0) and inject up to 5 compact lines read-only into volatile Zone 4 before `<current_turn_target>`. Recalling the source image atomically erases both the sighting and `<recent_media_captions>` entry.
   - `media_understanding_cache` retains a bounded per-scope LRU (`<= 128` entries / 7-day TTL, unlinking expired thumbnails), keeping non-meme cache overhead tiny while preserving fast quote/re-send hits across restarts.

### 2.4 Online Selection, Security Sanitization & Pacing (`< 2ms`, 0 Extra LLM Calls)

#### 1) Strict Security Ordering in `PersonaRegistry::sanitize_and_audit_outbound`
In [src/persona/mod.rs:453-527](../src/persona/mod.rs#L453-L527):
1. Strip `<think>` / `<thought>` blocks;
2. Run **canary leak check**, per-scope **`forbiddenTerms`** hard taboo guard (case-insensitive, whitespace/zero-width-stripped, fullwidth-normalized; 1-shot silent rewrite -> Fail-Closed), and **`soul.md`/`protocol.md` n-gram tripwire** on the FULL text *before* touching `<sticker>` tags (blocks `<sticker vibe="SECRET-CANARY"/>` and taboo smuggling!);
3. **Skip `<sticker>` extraction/stripping completely when `preserve_markdown == true`** (`DirectArtifact` code/JSX safety!);
4. Otherwise (casual turns), extract the first well-formed `<sticker vibe="..."/>` (requiring strict tag-name boundary `>`, `/`, or whitespace after `<sticker`, so `<stickers>` never matches; capping `vibe <= 80` chars) AND **unconditionally strip ALL `<sticker ...>` tags** (plus any hallucinated `[bot_sticker:...]` literals) from visible text;
5. Run slop-prefix stripping **after** `<sticker>` stripping (so `"好的！<sticker vibe=\"ok\"/>"` preserves `"好的！"` rather than ghosting if no sticker matches);
6. Hard `Somber` veto: if `tempo_tag == RoomTempoTag::Somber`, force `extracted_sticker_vibe = None`;
7. **Pure-sticker turns**: if `cleaned_text.is_empty()` and `extracted_sticker_vibe.is_some()` (and `!Somber`), return `(text: None, sticker_vibe: Some(vibe))` instead of `EmptyAfterSanitize`. If `StickerEngine` finds no confident match for a pure-sticker turn, fall back only to the cross-platform reaction allowlist (`👍`, `😂`, `👀`, `❤️`, `🔥`) or skip silently (`None`).

#### 2) Sub-2ms Hard Gate + Hybrid Ranking (+ Optional Top-K Fast-LLM Rerank)
- **Hard Pre-Gates (0ms)**:
  - Scope allowed (`scope.is_group()`, or curated pack enabled for DM);
  - Affect allowed: `RoomTempo != Somber` AND `ActorStance ∉ {Somber, Annoyed, Guarded}`;
  - Natural anti-spam (`maxSendsPerHour: None` by default): short per-scope anti-burst interval (`minCooldownSecs = 20`, relaxed to `0s` during active `Lively` "斗图" chains), plus per-sticker anti-repeat (`6h` or last 10 bot sticker sends in that scope).
- **Candidate Pool & Replay Isolation**:
  - Union of `ACTIVE` stickers in current `group/<p>/<g>` (`<= 200`) + configured read-only curated packs `pack/*`.
  - When `!opts.persist_events` (golden eval / historical replay): skip intake, skip cooldown/feedback mutation, seed Top-3 PRNG deterministically from `(scope_key, primary_event_id, vibe)`, and filter `created_at` to replay timestamp.
- **Stage 1 Retrieval (`< 1.5ms` for `<= 250` stickers)**:
  - Lexical `sticker_bank_fts` BM25 over `jieba-rs` segmented `vibe` (+ fallback reply keywords).
  - Optional Dense `memory_embeddings(source_kind = 'sticker')` cosine scan (`150ms` query embed timeout, fail-soft to pure FTS5, cosine floor derived from `emb.meta().min_cosine`).
  - Composite score:
    $$\text{Score}(s) = \text{RRF}_{\text{lex+dense}}(s) \cdot w_{\text{affect}}(s) \cdot \bigl(1 + 0.15\ln(1 + \text{seen\_count})\bigr) \cdot w_{\text{fresh}}(s) \cdot w_{\text{feedback}}(s)$$
    with `w_affect = 0.0` veto on `forbidden_tempos`, `1.20` on `emotion_fit` match, `0.90` neutral; `w_fresh = 0.65` within 24h else `1.00`; `w_feedback = (1.0 + 0.12 * feedback_score).clamp(0.55, 1.35)`; curated pack tie-breaker `0.92` when group-native memes clear the floor.
- **Stage 2 Selection (`selectorMode: "hybrid_rrf" | "hybrid_plus_llm_rerank"`)**:
  - Below `min_confidence_floor` → return `None` (never send an awkward off-topic meme).
  - `"hybrid_rrf"` (default, 0 extra LLM calls): temperature-weighted sampling among Top-3 within `85%` of `best_score`.
  - `"hybrid_plus_llm_rerank"` (optional): single short text pick (`max_tokens: 8`, `<= 250` tokens, `350ms` timeout, fail-soft to `"hybrid_rrf"`) over Top-6 sanitized text cards (`[1..6] visual_desc | ocr_text | usage_example`).

#### 3) Passive 90s Social Feedback Loop (With Adapter Reaction Plumbing)
- **Wire `InboundEventKind::Reaction` on both production adapters**:
  - Telegram ([src/adapters/telegram.rs:352,593](../src/adapters/telegram.rs#L352)): include `"message_reaction"` in `allowed_updates` and parse `update["message_reaction"]` into `InboundEventKind::Reaction` targeting `message_id`.
  - QQ OneBot v11 ([src/adapters/onebot_v11.rs:808](../src/adapters/onebot_v11.rs#L808)): parse `notice_type == "group_msg_emoji_like"` into `InboundEventKind::Reaction`.
- **Anti-Gaming Feedback Rules** (tracked per scope on most recent `RecentBotSticker { phash, sticker_scope, sent_msg_id, sent_ts }`, deduplicated by `(sent_msg_id, actor_id)`):
  - Positive (`+0.25`, max `+0.50` per send): positive emoji reaction directly on `sent_msg_id` within `90s`, OR unquoted ambient `"哈哈"/"草"/"笑死"/"666"` / follow-up sticker within a tight **`25s` and `<= 2` intervening messages** window.
  - Negative (`-0.50`): negative stop-cue reply (`"别发这个"`/`"太尬"`) OR `ActorStance` shift to `annoyed`/`guarded` **only when `mentions_bot || reply_to == sent_msg_id`** (prevents two humans arguing from downvoting Martin's sticker).

### 2.5 Multi-Action Outbound Pipeline, Zone 3 Format & Platform Wire Safety

1. **Extend `OutboundAction::Sticker` ([src/core/types.rs:551](../src/core/types.rs#L551))**:
   ```rust
   Sticker {
       scope: ActiveScope,
       channel_id: String,
       phash: String,
       sticker_scope: String,          // 'group/...' or 'pack/...'
       file_path: String,              // Must canonicalize strictly under data/stickers/
       platform_ref: Option<String>,   // Telegram file_id
       media_kind: String,             // "sticker" | "animation" | "photo"
       mime_type: String,
       is_animated: bool,
       vibe_label: Option<String>,     // Sanitized short vibe persisted in Zone 3 as `<sticker vibe="..."/>`
       reply_to_event_id: Option<String>,
       message_thread_id: Option<i64>, // Preserves Telegram Forum Supergroup topic routing!
       delay_before_ms: Option<u64>,   // 350..=700ms natural pacing after paired text
   }
   ```
2. **Race-Free Paired Delivery & No Double Loop-Guard Counting**:
   - `DispatchOutcome` carries `outbound: Option<OutboundAction>` + `followup_outbound: Option<OutboundAction>` (handled in **both** the fast path and detached `SlowWorker` voice-fold path in [src/runtime/mod.rs](../src/runtime/mod.rs)).
   - Under `scheduled.try_begin_delivery()`:
     1. Deliver `Text` and **immediately** call `commit_outbound_delivery` (so `Text`'s platform `message_id` is never lost if `Recall` arrives during the `350..=700ms` pause!);
     2. Sleep `delay_before_ms` under `tokio::select!` (`child_cancel.cancelled()` aborts follow-up sticker immediately on mid-delay recall!);
     3. Deliver `Sticker` and record via dedicated **`commit_sticker_delivery`** (which updates `last_sent_at`/`sent_count`, persists a `trust_tier = 'TRUSTED'` `bot_reply` formatted as `<sticker vibe="..."/>` matching `VoiceFast`'s own syntax without `[bot_sticker:...]` self-imitation or `OWNER`-tier OCR injection, and does **not** double-increment `SingleActorLoopGuard` or `persona_drift_state`!).
3. **Adapter-Boundary Path Confinement & Native Wire Dispatch**:
   - Both `TelegramAdapter` and `OneBotV11Adapter` enforce:
     - Scope match: `sticker_scope.starts_with("pack/") || sticker_scope == scope.to_key()`;
     - Canonical path confinement: `canonicalize(file_path).starts_with(canonicalize(stickers_root))` + `sniff_image_mime` (blocks `../../.env` exfiltration via curated pack manifests!).
   - **Telegram ([src/adapters/telegram.rs:540](../src/adapters/telegram.rs#L540))**:
     - If `platform_ref` (`file_id`) is `Some`: dispatch strictly by `media_kind` (`"sticker" -> sendSticker`, `"animation" -> sendAnimation`, `"photo" -> sendPhoto`), passing `message_thread_id` (or `reply_parameters`) for Forum Supergroups.
     - On HTTP 400 with valid local `file_path` (e.g., after `TELEGRAM_BOT_TOKEN` rotation), automatically fall back to `reqwest::multipart` upload (falling back `sendSticker -> sendPhoto` on `STICKER_PNG_DIMENSIONS`) and backfill the newly returned `file_id` (`result.sticker.file_id` / `result.animation.file_id` / `result.photo.last().file_id`) into `sticker_bank.platform_ref`.
   - **QQ NapCat OneBot v11 ([src/adapters/onebot_v11.rs:698](../src/adapters/onebot_v11.rs#L698))**:
     - Allow `send_private_msg` ONLY when `scope.is_private() && sticker_scope.starts_with("pack/")` (group-harvested stickers remain hard-blocked in DMs);
     - Read verified local bytes (`<= 4 MiB`) and send as `base64://<b64>` with `{ "type": "image", "data": { "file": "base64://...", "sub_type": 1, "summary": "[动画表情]" } }` (works identically on local, WSL, and remote Docker NapCat).

---

## Part III: Unified Offline Eval & Verification Gate (`cargo run -- eval`)

1. **MCP Security & Discovery Suite (`src/eval/mcp.rs`)**:
   - **Rug-Pull Quarantine & Normalization**: mid-session description/schema drift triggers `QUARANTINED` (100%), while benign `null` annotations / `1.0` float formatting do not false-positive; CLI `mcp revoke` propagates via `PRAGMA data_version`.
   - **Recursive Tool Poisoning Quarantine**: hidden bidi chars, bad property keys, `enum` `</mcp_catalog_hits></tool_result>` breakout, and MINJA directives are quarantined pre-catalog (100%).
   - **Confused Deputy, Complexity Routing & Scope IFC**: `MEMBER`/`OWNER` in public group gets 0 visibility and opaque denial for `OWNER + private_only` tools; MCP catalog/write requests promote to `DeepPlan`; cross-scope read-only cache never leaks private data.
   - **Pessimistic Side-Effect Fence & Receipt Recovery**: malformed tool JSON returns `<tool_error>` without executing; simulated LLM failure after a committed `side_effecting` MCP call aborts failover (`0` duplicates) and surfaces deterministic `committed_receipts`.
   - **Progressive Discovery `recall@5`**: 120-tool synthetic catalog comparing FTS5 vs Hybrid `i8` RRF.
2. **Sticker Safety & Social Suite (`src/eval/sticker.rs`)**:
   - **Schema Migration & `VACUUM` Integrity**: upgrades a live V1 `events.db` fixture, runs `VACUUM`, and verifies `sticker_bank_fts` + `memory_embeddings` remain intact with `0` errors.
   - **Cross-Group Isolation & Path Confinement**: Group A meme never returned in Group B (`privacy_leaks = 0`); `../../.env` pack path rejected at adapter boundary.
   - **Atomic Recall Erasure**: recalling sole sighting wipes DB row, FTS5 hit, `memory_embeddings` vector, and unique disk file (`ghost_stickers = 0`); recalling 1 of 2 sightings preserves sticker and decrements counts; mid-delay recall after `Text` cancels follow-up `Sticker` without losing `Text`'s `message_id` or double-counting `SingleActorLoopGuard`.
   - **128-bit Compound `dHash` & Vision Safety Gate**: distinct white-background/Panda-head captions do NOT collide; rejected white-background screenshot does NOT block subsequent text memes; Vision-rejected NSFW/selfie/QR/screenshot fixtures are tombstoned (`status = 'REJECTED'`) and unlinked, hitting tombstone at `0` Vision cost on re-send.
   - **Canary Smuggling, `DirectArtifact` & `Somber` Suppression**: `<sticker vibe="SECRET-CANARY"/>` triggers `CanaryLeak`; `preserve_markdown == true` leaves React `<Sticker/>` untouched; `RoomTempo::Somber` produces 0 stickers and 0 raw `<sticker>` text leaks; sticker-only turn under `Lively` delivers valid `OutboundAction::Sticker`.
   - **Social Retrieval & Diversity**: `vibe` matching `recall@3` (FTS5 vs Hybrid `i8` RRF + optional LLM rerank), 6h anti-repeat, and default `200`-cap LFU-Decay eviction preserving classic high-seen memes.

---

## Part IV: Phased Delivery Plan

- **Phase 1 — MCP Engine Core (`src/skills/mcp/` + `Cargo.toml` + SQLite migration) — Completed**:
  - Enabled `tokio` (`process`, `io-util`, `fs`) and `reqwest` (`multipart`); added `mcp_tool_pins`, standalone VACUUM-safe `mcp_tools_fts`, and `memory_embeddings` table-swap migration;
  - Implemented native MCP `2025-11-25` JSON-RPC 2.0 `StdioTransport` (OS env baseline + `stderr` drain + `-32601` server-request rejection + stdin-close graceful shutdown) and `StreamableHttpTransport` (`assert_mcp_url_safe` loopback pinning + SSE `method.is_none()` filtering & caps + `ping` + `resources/read`);
  - Implemented Recursive Schema Metadata Firewall (including bidi/Unicode TAG quarantine & omitted `additionalProperties` fail-closed), 12-keyword pure-Rust validator, `McpCatalog` (`hot` + non-hot gated `mcp_discover`/`mcp_invoke` with SQLite FTS5 BM25 + `i8` RRF + `PRAGMA data_version` live sync + true-LRU TTL cache), concurrent `sync_servers`, Stage 1 & `classify_task_complexity` promotion, malformed-JSON `<tool_error>` fix + `committed_receipts` fail-safe recovery, CLI (`mcp list [--ping]|sync|approve|revoke`), `AgentRuntime` MCP shutdown hook, and 7-check `eval/mcp.rs`.
- **Phase 2 — Sticker Engine Core & Three-Tier Media Cache (`src/stickers/` + `image` crate + adapters) — Completed**:
  - Added minimal `image` (`opt-level = 2` in dev); ran `sticker_bank` + `media_understanding_cache` migrations (`sticker_id`, `sticker_sightings`, `media_cache_sightings`, 4 `status`-aware FTS5 triggers) and extended `EmbeddingIndexer` to backfill `ACTIVE` stickers & `McpCatalog` tools;
  - Preserved Telegram animated sticker `file_id` & Forum `message_thread_id`; built bounded async intake channel, `<= 512px` static downscale, 128-bit compound `dHash` + degenerate-entropy `sha:` key separation, concurrent `FuturesUnordered` `StickerCurator` (`200`-cap LFU-Decay, optional `dailyVisionLimit` / `maxSendsPerHour`, 7-day media cache TTL), atomic `tombstone_recall` hook (wiping DB/FTS5/embeddings/disk/media cache), curated pack startup sync (including `local_sim` & skipping `_example`), and sanitized online Vision L2 write-through;
  - Updated `PersonaRegistry::sanitize_and_audit_outbound` + `data/persona/styles/group_chat.md`, `<2ms` hybrid selector (+ `HybridPlusLlmRerank`), OR-semantics anti-repeat, split `commit_outbound_delivery` / `commit_sticker_delivery` (with mid-delay recall checks & `media_kind` sync), canonical adapter path confinement + Telegram/OneBot/Discord wire upgrades + `Reaction` parsing + 90s passive feedback loop, and 7-check `eval/sticker.rs`.
- **Phase 3 — Live Shadow & Polish (Operator Deployment)**:
  - Example configs/manifests and operator docs shipped in [README.md](../README.md), [config/mcp-servers.example.json](../config/mcp-servers.example.json), and [data/stickers/packs/_example/manifest.json](../data/stickers/packs/_example/manifest.json); remaining step is per-group live shadow tuning of `min_confidence_floor` / `selectorMode` / `cooldown`.
