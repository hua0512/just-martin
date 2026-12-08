# Just-Martin — Social-Native AI Agent Harness (Rust)

A lean, security-first Rust runtime harness (Edition 2024 + Tokio + `rusqlite` bundled FTS5 + `jieba-rs` + `reqwest`) for **multi-party group chats and 1-on-1 private DMs** that combines natural human-like social presence with high-capability async tool execution.

Core architecture: **6 explicit Trait Seams** (`AdapterSeam` / `DecisionSeam` / `LlmSeam` / `AsrSeam` / `SearchSeam` / optional `EmbeddingSeam`) + **Multi-Provider Batched Multimodal System 1** (OpenAI Decisions `gpt-6-luna` / Jev API / concurrent local `LLM-as-Jev` / `System0Rules`) + **Declarative Multi-Model Role & Custom Gateway Router** (`voiceFast` / `fastTools` / `plannerStrong` / `vision` / `dreaming` / `asr` / `search` / `embedding`) + **Zero-Split-Brain Scoped Memory** (SQLite immutable event log + hardened `jieba-rs` FTS5 + optional per-vector `i8` SQLite hybrid RRF + disk Scoped Markdown Wiki + offline `DreamingRunner`) + **Deterministic Discrete Affect** (`RoomTempo + ActorStance`) + **Read-Only Persona Registry** (`data/persona/` with Depth-0 Zone 4 drift anchoring and OWASP LLM07 leak tripwires).

## Quick Start (Zero External Dependencies)

```bash
# Check formatting
cargo fmt --all -- --check

# Lint with strict warnings-as-errors (alias: `cargo xcheck`)
cargo clippy --all-targets -- -D warnings

# Run all unit & adversarial regression tests (or faster via nextest: `cargo xtest`)
cargo test

# Run Single-Turn Golden Snapshot evals (12 scenarios) + production-path `recall@3` retrieval eval (13 cases, FTS5 vs Hybrid RRF).
# Without LLM_API_KEY / ANTHROPIC_API_KEY this is a deterministic harness run (gating, prompt isolation, recall & edit scrubbing)
# and does NOT measure model behaviour; with a key it samples the live model EVAL_LIVE_REPEATS times (default 3) per scenario.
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
- **System 2 Generation, Vision, FastTools, PlannerStrong, Dreaming, ASR & Search** (declaratively routed per role via `gateways` + `roles` in `config/model-quirks.json` / `JUST_MARTIN_MODEL_CONFIG`, falling back to [config/model-quirks.example.json](config/model-quirks.example.json)):
  - **Custom Gateway Quick Mode (One API / New API / OpenRouter / LiteLLM / Ollama / vLLM)**:
    - `CUSTOM_GATEWAY_BASE_URL` (+ optional `CUSTOM_GATEWAY_API_KEY`, `CUSTOM_GATEWAY_PROTOCOL` = `openai-compatible|anthropic-compatible`, `CUSTOM_GATEWAY_MODEL`): auto-appends protocol path (`/chat/completions`, `/messages`, `/audio/transcriptions`), supports keyless local servers, and accepts per-role model overrides (`MODEL_VOICE_FAST`, `MODEL_FAST_TOOLS`, `MODEL_PLANNER_STRONG`, `MODEL_VISION`, `MODEL_DREAMING`, `MODEL_ASR`).
    - Or declare reusable `gateways` in `config/model-quirks.json` with `baseUrl` / `baseUrlEnv`, `apiKeyEnv`, `authOptional`, custom `headers` / `headerEnvs`, and `extraBody`.
  - **Config-driven multi-model roles**: set any subset of provider keys (`DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DASHSCOPE_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`, `BRAVE_API_KEY`, `PERPLEXITY_API_KEY`, `SEARXNG_ENDPOINT`) and `RoleLlmRouter` / `FallbackAsrRouter` / `FallbackSearchRouter` automatically activate matching `primary -> fallbackChain` profiles.
  - **Optional Stage B Hybrid Wiki Embeddings** (zero external vector DB, zero C extensions, fails soft to pure FTS5 when unset):
    - Configure `roles.embedding` in `config/model-quirks.json` (e.g. local Ollama/vLLM `Qwen3-Embedding-0.6B`, DashScope `text-embedding-v4`, OpenAI `text-embedding-3-small`), or set `EMBEDDING_ENDPOINT` / `CUSTOM_GATEWAY_EMBEDDING_MODEL` (+ optional `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `EMBEDDING_MIN_COSINE`, `EMBEDDING_QUERY_PREFIX`).
  - **Legacy flat env overrides (still supported)**:
    - `LLM_API_KEY` (+ `LLM_ENDPOINT` / `LLM_MODEL`, default `deepseek-flash`): `VoiceFast` OpenAI-compatible chat model
    - `LLM_STRONG_API_KEY` / `LLM_STRONG_ENDPOINT` / `LLM_STRONG_MODEL`: optional OpenAI-compatible `PlannerStrong` override
    - `ANTHROPIC_API_KEY` (+ `ANTHROPIC_ENDPOINT` / `ANTHROPIC_MODEL`, default `claude-sonnet-5-5`): native Anthropic Messages API with Zone 1–3 `cache_control` breakpoints, Vision, and `tool_use` loop
    - `SEARCH_API_ENDPOINT` (+ `SEARCH_API_KEY` / `SEARCH_PROVIDER` = `tavily|brave|searxng|perplexity-agent`): quick single-provider web search override
    - `STT_API_ENDPOINT` (+ `STT_API_KEY` / `STT_MODEL` / `STT_LANGUAGE` / `STT_PROVIDER` = `openai-transcribe|chat-audio`): quick single-provider voice ASR override (fails soft to duration placeholders when unset)
- **Production V1 Daemon (`just-martin serve`)**:
  - **Telegram** (`serve telegram`): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` (+ optional `TELEGRAM_API_BASE`, `OWNER_TELEGRAM_IDS`, `TRUSTED_TELEGRAM_IDS`)
  - **QQ NapCat OneBot v11** (`serve onebot`): `ONEBOT_HTTP_URL`, `ONEBOT_WS_URL`, `ONEBOT_SELF_ID` (+ optional `ONEBOT_ACCESS_TOKEN`, `OWNER_QQ_IDS`, `TRUSTED_QQ_IDS`)
  - **Background Daemons**: `REMINDER_POLL_SECS` (default `5`), `DREAM_INTERVAL_SECS` (default `3600`)

## Documentation & Source Map

- Architecture RFC: [docs/RFC-0001-architecture.md](docs/RFC-0001-architecture.md)
- SQLite Schema: [docs/schemas/events.sql](docs/schemas/events.sql)
- Multi-Provider Quirks & Calibration Config: [config/model-quirks.example.json](config/model-quirks.example.json)
- Read-Only Neutral Persona Templates: [data/persona/persona.json](data/persona/persona.json) / [soul.md](data/persona/soul.md) / [protocol.md](data/persona/protocol.md) / [few_shots.md](data/persona/few_shots.md) / [reinforce.md](data/persona/reinforce.md)
- Core Types & 6 Provider Seams (+ System 0 `ToolExecutor` sandbox): [src/core/types.rs](src/core/types.rs) / [src/core/seams.rs](src/core/seams.rs)
- System 0 Firewall, Anti-SSRF & Async Debounce/Barge-in Scheduler: [src/harness/firewall.rs](src/harness/firewall.rs) / [src/harness/scheduler.rs](src/harness/scheduler.rs)
- V1 Unified AgentRuntime Daemon: [src/runtime/mod.rs](src/runtime/mod.rs)
- Zero-Split-Brain Scoped Memory, Optional Hybrid Embeddings & Offline Dreaming: [src/memory/store.rs](src/memory/store.rs) / [src/memory/embedding.rs](src/memory/embedding.rs) / [src/memory/dreaming.rs](src/memory/dreaming.rs)
- Read-Only Persona Registry & Outbound Leak/Drift Audit: [src/persona/mod.rs](src/persona/mod.rs)
- Deterministic Affective State Machine: [src/emotion/state_machine.rs](src/emotion/state_machine.rs)
- Multi-Provider System 1 Decision Router: [src/decision/mod.rs](src/decision/mod.rs)
- Dual-Track Cognition Engine, Anthropic Client, Slow Worker & Sandboxed Skills: [src/cognition/mod.rs](src/cognition/mod.rs) / [src/cognition/anthropic.rs](src/cognition/anthropic.rs) / [src/cognition/worker.rs](src/cognition/worker.rs) / [src/skills/mod.rs](src/skills/mod.rs) / [src/skills/web_read.rs](src/skills/web_read.rs)
- Platform Adapters, Golden Snapshot Eval & Production `recall@3` Eval: [src/adapters/telegram.rs](src/adapters/telegram.rs) / [src/adapters/onebot_v11.rs](src/adapters/onebot_v11.rs) / [src/adapters/local_sim.rs](src/adapters/local_sim.rs) / [src/eval/mod.rs](src/eval/mod.rs) / [src/eval/retrieval.rs](src/eval/retrieval.rs)
