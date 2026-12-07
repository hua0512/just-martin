# Just-Martin — Social-Native AI Agent Harness (Rust)

A lean, security-first Rust runtime harness (Edition 2024 + Tokio + `rusqlite` bundled FTS5 + `jieba-rs` + `reqwest`) for **multi-party group chats and 1-on-1 private DMs** that combines natural human-like social presence with high-capability async tool execution.

Core architecture: **3 explicit Trait Seams** (`AdapterSeam` / `DecisionSeam` / `LlmSeam`) + **Multi-Provider Batched Multimodal System 1** (OpenAI Decisions `gpt-6-luna` / Jev API / concurrent local `LLM-as-Jev` / `System0Rules`) + **Zero-Split-Brain Scoped Memory** (SQLite immutable event log + `jieba-rs` FTS5 + disk Scoped Markdown Wiki + offline `DreamingRunner`) + **Deterministic Discrete Affect** (`RoomTempo + ActorStance`) + **Read-Only Persona Registry** (`data/persona/` with Depth-0 Zone 4 drift anchoring and OWASP LLM07 leak tripwires).

## Quick Start (Zero External Dependencies)

```bash
# Check formatting
cargo fmt --all -- --check

# Lint with strict warnings-as-errors (alias: `cargo xcheck`)
cargo clippy --all-targets -- -D warnings

# Run all unit & adversarial regression tests (or faster via nextest: `cargo xtest`)
cargo test

# Run Single-Turn Golden Snapshot evals (12 scenarios). Without LLM_API_KEY / ANTHROPIC_API_KEY this is a
# deterministic harness run (gating, prompt isolation, recall & edit scrubbing) and does NOT measure model
# behaviour; with a key it samples the live model EVAL_LIVE_REPEATS times (default 3) per scenario.
cargo run -- eval

# Measure the gate on real traffic before letting the bot speak: shadow mode classifies and logs
# every frame but sends nothing. Then label a sample and read precision / miss rate.
cargo run -- serve telegram --shadow
cargo run -- gate-export labels.jsonl      # set each "label" to "respond" or "silent"
cargo run -- gate-import labels.jsonl
cargo run -- gate-report

# Run one-shot offline Dreaming consolidation over undreamed high-salience events
cargo run -- dream

# Start the interactive multi-user group & DM local simulator
# (defaults to System 0 + MockFastLlm when API keys are unset)
cargo run -- sim

# Run production V1 AgentRuntime daemon (Telegram long-polling or QQ NapCat OneBot v11 WebSocket)
cargo run -- serve telegram
cargo run -- serve onebot
```

## Build & CI Optimization

- **Cargo Profiles & Linker** ([Cargo.toml](Cargo.toml), [.cargo/config.toml](.cargo/config.toml)):
  - `dev` & `ci` profiles use `debug = "line-tables-only"` (full panic backtraces with drastically smaller PDB/DWARF and link I/O) and optimize only hot lexicon decompression crates (`jieba-rs` / `cedarwood` / `zstd` / `libflate`) at `opt-level = 2`.
  - `ci` profile sets `incremental = false` for faster single-shot CI builds and lean `Swatinem/rust-cache` caches; `[[bin]] test = false` avoids linking a redundant 0-test binary test harness.
  - `release` profile enables `lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`, and `panic = "abort"`.
  - Windows MSVC uses Rust's bundled `rust-lld` (`lld-link`) via `.cargo/config.toml` with zero external installs.
- **GitHub Actions CI/CD** ([.github/workflows/ci.yml](.github/workflows/ci.yml), [.github/workflows/release.yml](.github/workflows/release.yml)):
  - Parallel PR gates: `Format`, `Dependency & Security Audit` (`cargo-deny` via [deny.toml](deny.toml)), `Clippy`, and `Test & Golden Eval` (`cargo-nextest` via [.config/nextest.toml](.config/nextest.toml) + doc-tests + `eval`).
  - Push / weekly schedule adds `windows-latest` & `macos-latest` verification and Linux release binary size reporting; `v*` tags publish multi-OS stripped archives with `SHA256SUMS.txt`.

## Optional Environment Variables (Live Models)

- **System 1 Decision Providers** (configured via `config/model-quirks.json` or fallback [config/model-quirks.example.json](config/model-quirks.example.json)):
  - `OPENAI_API_KEY` (+ `OPENAI_DECISIONS_ENDPOINT` / `OPENAI_DECISIONS_MODEL`): OpenAI Decisions API (`gpt-6-luna`)
  - `JEV_API_KEY` (+ `JEV_ENDPOINT`): TypeSafe AI Jev API (`/v1/decide`)
  - `LOCAL_DECISION_ENDPOINT` (+ `LOCAL_DECISION_API_KEY` / `LOCAL_DECISION_MODEL`): local OpenAI-compatible `LLM-as-Jev` logprobs endpoint
- **System 2 Generation, Vision & Slow Worker**:
  - `LLM_API_KEY` (+ `LLM_ENDPOINT` / `LLM_MODEL`): `VoiceFast` OpenAI-compatible chat model (default DeepSeek) with `cached_tokens` telemetry & multi-step `run_tool_loop`
  - `LLM_STRONG_API_KEY` / `LLM_STRONG_ENDPOINT` / `LLM_STRONG_MODEL`: optional OpenAI-compatible `WorkerStrong` / Vision / Dreaming model
  - `ANTHROPIC_API_KEY` (+ `ANTHROPIC_ENDPOINT` / `ANTHROPIC_MODEL`): optional native Anthropic Messages API (`AnthropicCompatibleLlm` via `TieredLlmRouter`) with explicit Zone 1–3 `cache_control` breakpoints, Vision image blocks, and native `tool_use` loop
  - `SEARCH_API_ENDPOINT` (+ `SEARCH_API_KEY`): optional external web search API for SlowWorker's sandboxed `web_search` tool
- **Production V1 Daemon (`just-martin serve`)**:
  - **Telegram** (`serve telegram`): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` (+ optional `TELEGRAM_API_BASE`, `OWNER_TELEGRAM_IDS`, `TRUSTED_TELEGRAM_IDS`)
  - **QQ NapCat OneBot v11** (`serve onebot`): `ONEBOT_HTTP_URL`, `ONEBOT_WS_URL`, `ONEBOT_SELF_ID` (+ optional `ONEBOT_ACCESS_TOKEN`, `OWNER_QQ_IDS`, `TRUSTED_QQ_IDS`)
  - **Background Daemons**: `REMINDER_POLL_SECS` (default `5`), `DREAM_INTERVAL_SECS` (default `3600`)

## Documentation & Source Map

- Architecture RFC: [docs/RFC-0001-architecture.md](docs/RFC-0001-architecture.md)
- SQLite Schema: [docs/schemas/events.sql](docs/schemas/events.sql)
- Multi-Provider Quirks & Calibration Config: [config/model-quirks.example.json](config/model-quirks.example.json)
- Read-Only Neutral Persona Templates: [data/persona/persona.json](data/persona/persona.json) / [soul.md](data/persona/soul.md) / [protocol.md](data/persona/protocol.md) / [few_shots.md](data/persona/few_shots.md) / [reinforce.md](data/persona/reinforce.md)
- Core Types & 3 Provider Seams (+ System 0 `ToolExecutor` sandbox): [src/core/types.rs](src/core/types.rs) / [src/core/seams.rs](src/core/seams.rs)
- System 0 Firewall, Anti-SSRF & Async Debounce/Barge-in Scheduler: [src/harness/firewall.rs](src/harness/firewall.rs) / [src/harness/scheduler.rs](src/harness/scheduler.rs)
- V1 Unified AgentRuntime Daemon: [src/runtime/mod.rs](src/runtime/mod.rs)
- Zero-Split-Brain Scoped Memory & Offline Dreaming: [src/memory/store.rs](src/memory/store.rs) / [src/memory/dreaming.rs](src/memory/dreaming.rs)
- Read-Only Persona Registry & Outbound Leak/Drift Audit: [src/persona/mod.rs](src/persona/mod.rs)
- Deterministic Affective State Machine: [src/emotion/state_machine.rs](src/emotion/state_machine.rs)
- Multi-Provider System 1 Decision Router: [src/decision/mod.rs](src/decision/mod.rs)
- Dual-Track Cognition Engine, Anthropic Client, Slow Worker & Sandboxed Skills: [src/cognition/mod.rs](src/cognition/mod.rs) / [src/cognition/anthropic.rs](src/cognition/anthropic.rs) / [src/cognition/worker.rs](src/cognition/worker.rs) / [src/skills/mod.rs](src/skills/mod.rs) / [src/skills/web_read.rs](src/skills/web_read.rs)
- Platform Adapters & Single-Turn Golden Snapshot Eval: [src/adapters/telegram.rs](src/adapters/telegram.rs) / [src/adapters/onebot_v11.rs](src/adapters/onebot_v11.rs) / [src/adapters/local_sim.rs](src/adapters/local_sim.rs) / [src/eval/mod.rs](src/eval/mod.rs)
