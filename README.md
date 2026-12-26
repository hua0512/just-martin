# Just-Martin — Social-Native AI Agent Harness (Rust)

A lean, security-first Rust runtime harness (Edition 2024 + Tokio + `rusqlite` bundled FTS5 + `jieba-rs` + `reqwest`) for **multi-party group chats and 1-on-1 private DMs** that combines natural human-like social presence with high-capability async tool execution.

Core architecture: **6 explicit Trait Seams** (`AdapterSeam` / `DecisionSeam` / `LlmSeam` / `AsrSeam` / `SearchSeam` / optional `EmbeddingSeam`) + **Multi-Provider Batched Multimodal System 1** (OpenAI Decisions `gpt-6-luna` / Jev API / concurrent local `LLM-as-Jev` / `System0Rules` + optional isolated outbound review) + **Declarative Multi-Model Role & Custom Gateway Router** (`voiceFast` / `fastTools` / `plannerStrong` / `vision` / `dreaming` / `asr` / `search` / `embedding`) + **Zero-Split-Brain Scoped Memory** (SQLite immutable event log + hardened `jieba-rs` FTS5 + optional per-vector `i8` SQLite hybrid RRF + disk Scoped Markdown Wiki + offline `DreamingRunner` with unflagged-window sampling & partial-patch recovery) + **Zero-Trust MCP Capability Plane** (native MCP 2025-11 `stdio`/`Streamable HTTP`, SHA-256 pinning, progressive two-tier FTS5+`i8`-RRF discovery) + **Social-Native Sticker Engine & Three-Tier Media Cache** (128-bit compound `dHash`, `LlmTier::Vision` 5-category curation, 200-cap LFU-Decay, atomic recall erasure) + **Deterministic Discrete Affect** (`RoomTempo + ActorStance`) + **Read-Only Persona Registry** (`data/persona/` with Depth-0 Zone 4 drift anchoring, OWASP LLM07 leak tripwires, and 4-Zone Prefix KV-Cache invariance).

## Quick Start (Zero External Dependencies)

```bash
# Check formatting
cargo fmt --all -- --check

# Lint with strict warnings-as-errors (alias: `cargo xcheck`)
cargo clippy --all-targets -- -D warnings

# Run all unit & adversarial regression tests (or faster via nextest: `cargo xtest`)
cargo test

# Run all offline eval suites:
#  1) Single-Turn Golden Snapshots (12 scenarios)
#  2) Production-path `recall@3` retrieval eval (13 cases, FTS5 vs Hybrid RRF)
#  3) MCP Security & Discovery eval (7 checks: rug-pull, poisoning, confused deputy, side-effect fence, 120-tool FTS5 vs RRF, malformed JSON, image/SSE/ping)
#  4) Sticker & Three-Tier Media-Cache eval (7 checks: V1 migration/VACUUM, isolation, atomic recall, dHash/5-safety, Somber/canary/pure-sticker, FTS5 vs RRF + rerank, L2 hygiene)
#  5) Multi-Turn Persona Drift & Zone 1-3 Prompt-Cache invariance eval (6 checks across 12 turns + proactive check-in)
cargo run -- eval

# Measure & calibrate the Stage 1 gate on real traffic before letting the bot speak:
cargo run -- serve telegram --shadow
cargo run -- gate-export labels.jsonl      # set each "label" to "respond" or "silent"
cargo run -- gate-import labels.jsonl
cargo run -- gate-report
cargo run -- gate-fit --min-labels 30      # fits Platt scale `a` + stratum-weighted `gate_bias`

# Manage Zero-Trust MCP servers & tool pins:
cargo run -- mcp list --ping               # health, circuit-breaker state, approved/pending/quarantined counts
cargo run -- mcp sync
cargo run -- mcp approve <server_id> [tool_name|--all] [--reapprove-quarantined]
cargo run -- mcp revoke <server_id> [tool_name|--all]

# Manage OWNER public cross-scope status (`self/INDEX.md`, CAS + <!-- pin --> safe):
cargo run -- self-status show
cargo run -- self-status append "最近在折腾 Rust 音频合成"

# Inspect per-scope masks, presets, knowledge packs, and policies:
cargo run -- scope list
cargo run -- scope inspect group/qq/1001

# Run one-shot offline Dreaming consolidation over undreamed high-salience & sampled unflagged windows
cargo run -- dream

# Start the interactive multi-user group & DM local simulator
# (defaults to System 0 + MockFastLlm when API keys are unset)
cargo run -- sim

# Run production AgentRuntime daemon (Telegram long-polling, QQ NapCat OneBot v11 WS, or Discord Gateway v10)
cargo run -- serve telegram
cargo run -- serve onebot
cargo run -- serve discord
```

## Cargo Workspace & Rust Public Library API ([Architecture](docs/architecture.md))

The workspace is cleanly layered into single-responsibility crates inspired by `pi-mono` (`pi-ai` / `pi-agent-core`) and DeepSeek Harness (`Cordis`), hardened with Rust compile-time capability tokens:

- **`martin-kernel`** ([crates/martin-kernel](crates/martin-kernel)): System 0 security microkernel, filesystem-safe `ActiveScope` grammar, unforgeable `ScopeCap` / `ReadCap` / `WriteCap` IFC capabilities, reversible `EffectScope` daemon lifecycles, and modular `MigrationRegistry`.
- **`martin-ai`** ([crates/martin-ai](crates/martin-ai)): Pure multi-provider `ChatModel` (`complete` + SSE `stream`), `StreamEvent`, explicit `CacheControl::Ephemeral` KV-cache breakpoints, and `ModelRouter` — zero social-chat coupling.
- **`martin-agent`** ([crates/martin-agent](crates/martin-agent)): Universal `AgentLoopRunner` (single tool loop with pessimistic side-effect failover fencing), mid-run `steer()` / `follow_up()` / `abort()`, `ContextPipeline` (`ContextTransform -> LlmLowering`), reactive `EventBus`, and topologically sorted `PluginHost`.
- **`just-martin`** ([src/api.rs](src/api.rs), [src/plugins.rs](src/plugins.rs), [src/prelude.rs](src/prelude.rs)): Ergonomic `Harness::builder()`, `SessionHandle`, typed social plugins (`PersonaPlugin`, `StickerPlugin`, `McpPlugin`, `OutboundGuardPlugin`), and `LiveAdapter` gateways.

```rust
use just_martin::prelude::*;

let harness = Harness::builder()
    .owners("telegram", ["123456"])
    .plugin(PersonaPlugin::from_env())
    .plugin(StickerPlugin::from_env())
    .plugin(McpPlugin::from_env())
    .build()
    .await?;

let mut events = harness.subscribe();
tokio::spawn(async move {
    while let Ok(ev) = events.recv().await {
        tracing::debug!(?ev, "harness lifecycle event");
    }
});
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
- **Production AgentRuntime Daemon (`just-martin serve`)**:
  - **Telegram** (`serve telegram`): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` (+ optional `TELEGRAM_API_BASE`, `OWNER_TELEGRAM_IDS`, `TRUSTED_TELEGRAM_IDS`)
  - **QQ NapCat OneBot v11** (`serve onebot`): `ONEBOT_HTTP_URL`, `ONEBOT_WS_URL`, `ONEBOT_SELF_ID` (+ optional `ONEBOT_ACCESS_TOKEN`, `OWNER_QQ_IDS`, `TRUSTED_QQ_IDS`)
  - **Discord** (`serve discord`): `DISCORD_BOT_TOKEN` (+ optional `DISCORD_BOT_ID`, `DISCORD_API_BASE`, `DISCORD_GATEWAY_URL`, `DISCORD_INTENTS`, `OWNER_DISCORD_IDS`, `TRUSTED_DISCORD_IDS`)
  - **MCP External Tool Plane** ([config/mcp-servers.example.json](config/mcp-servers.example.json)): `JUST_MARTIN_MCP_CONFIG` (default `config/mcp-servers.json`)
  - **Sticker Engine & Three-Tier Media Cache** ([data/stickers/packs/_example/manifest.json](data/stickers/packs/_example/manifest.json)): `STICKERS_ROOT`, `MEDIA_CACHE_ROOT`, `STICKER_ENABLED`, `STICKER_INTAKE_MODE` (`stickers_and_memes|stickers_only|disabled`), `STICKER_MAX_PER_SCOPE` (default `200`), `STICKER_SELECTOR_MODE` (`hybrid_rrf|hybrid_plus_llm_rerank`), `STICKER_QUORUM_MIN_SENDERS`, `STICKER_MIN_COOLDOWN_SECS`, `STICKER_ANTI_REPEAT_SECS`, `STICKER_MAX_CONCURRENT_CURATIONS`, `STICKER_DAILY_VISION_LIMIT`, `STICKER_MAX_SENDS_PER_HOUR`
  - **Controlled Low-Frequency Proactive Engagement & Isolated Outbound Review**: `PROACTIVE_ENABLED` (default `false`; also per persona and scope via `initiativePolicy.proactive`, which picks idle check-ins, follow-ups or both), `PROACTIVE_POLL_SECS`, `PROACTIVE_MIN_IDLE_SECS`, `PROACTIVE_COOLDOWN_SECS`, `PROACTIVE_QUIET_START_HOUR`, `PROACTIVE_QUIET_END_HOUR`; `OUTBOUND_REVIEW_ENABLED` (also per-scope `outboundReview`)
  - **Background Daemons**: `REMINDER_POLL_SECS` (default `5`), `DREAM_INTERVAL_SECS` (default `3600`), `DREAM_MAX_OUTPUT_TOKENS` (Pass-1 dreaming patch budget, default `12288`; a smaller value silently truncates the JSON patch), `JUST_MARTIN_SHADOW=1`, `JUST_MARTIN_ALLOW_SCOPES`

## Documentation & Source Map

- Documentation Index: [docs/README.md](docs/README.md) ([Architecture](docs/architecture.md) / [Memory & Persona](docs/memory-and-persona.md) / [Security & Capabilities](docs/security-and-capabilities.md) / [Configuration & Operations](docs/configuration-and-operations.md))
- Workspace Crates & Public Facade: [crates/martin-kernel/src/lib.rs](crates/martin-kernel/src/lib.rs) / [crates/martin-ai/src/lib.rs](crates/martin-ai/src/lib.rs) / [crates/martin-agent/src/lib.rs](crates/martin-agent/src/lib.rs) / [src/api.rs](src/api.rs) / [src/plugins.rs](src/plugins.rs) / [src/prelude.rs](src/prelude.rs) / [src/bootstrap.rs](src/bootstrap.rs)
- SQLite Schema: [docs/schemas/events.sql](docs/schemas/events.sql)
- Multi-Provider Quirks, MCP & Sticker Pack Templates: [config/model-quirks.example.json](config/model-quirks.example.json) / [config/mcp-servers.example.json](config/mcp-servers.example.json) / [data/stickers/packs/_example/manifest.json](data/stickers/packs/_example/manifest.json)
- Read-Only Neutral Persona Templates: [data/persona/persona.json](data/persona/persona.json) / [soul.md](data/persona/soul.md) / [protocol.md](data/persona/protocol.md) / [few_shots.md](data/persona/few_shots.md) / [reinforce.md](data/persona/reinforce.md)
- Core Types & 6 Provider Seams (+ System 0 `ToolExecutor` sandbox): [src/core/types.rs](src/core/types.rs) / [src/core/seams.rs](src/core/seams.rs)
- System 0 Firewall, Anti-SSRF & Async Debounce/Barge-in Scheduler: [src/harness/firewall.rs](src/harness/firewall.rs) / [src/harness/scheduler.rs](src/harness/scheduler.rs)
- Unified AgentRuntime Daemon (Reminders, Dreaming, Embeddings, MCP Reaper, Sticker Curator, Proactive Poller): [src/runtime/mod.rs](src/runtime/mod.rs)
- Zero-Split-Brain Scoped Memory, V2 Store, Optional Hybrid Embeddings & Offline Dreaming: [src/memory/store.rs](src/memory/store.rs) / [src/memory/v2_store.rs](src/memory/v2_store.rs) / [src/memory/embedding.rs](src/memory/embedding.rs) / [src/memory/dreaming.rs](src/memory/dreaming.rs)
- Zero-Trust MCP Capability Plane & Social-Native Sticker Engine: [src/skills/mcp/mod.rs](src/skills/mcp/mod.rs) / [src/skills/mcp/transport.rs](src/skills/mcp/transport.rs) / [src/skills/mcp/security.rs](src/skills/mcp/security.rs) / [src/stickers/mod.rs](src/stickers/mod.rs) / [src/stickers/hash.rs](src/stickers/hash.rs)
- Read-Only Persona Registry & Outbound Leak/Drift Audit: [src/persona/mod.rs](src/persona/mod.rs)
- Deterministic Affective State Machine: [src/emotion/state_machine.rs](src/emotion/state_machine.rs)
- Multi-Provider System 1 Decision Router: [src/decision/mod.rs](src/decision/mod.rs)
- Dual-Track Cognition Engine, Anthropic Client, Slow Worker & Sandboxed Skills: [src/cognition/mod.rs](src/cognition/mod.rs) / [src/cognition/anthropic.rs](src/cognition/anthropic.rs) / [src/cognition/worker.rs](src/cognition/worker.rs) / [src/skills/mod.rs](src/skills/mod.rs) / [src/skills/web_read.rs](src/skills/web_read.rs)
- Platform Adapters & Eval Suites: [src/adapters/telegram.rs](src/adapters/telegram.rs) / [src/adapters/onebot_v11.rs](src/adapters/onebot_v11.rs) / [src/adapters/discord.rs](src/adapters/discord.rs) / [src/adapters/local_sim.rs](src/adapters/local_sim.rs) / [src/eval/mod.rs](src/eval/mod.rs) / [src/eval/gate.rs](src/eval/gate.rs) / [src/eval/retrieval.rs](src/eval/retrieval.rs) / [src/eval/mcp.rs](src/eval/mcp.rs) / [src/eval/sticker.rs](src/eval/sticker.rs)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in this project, as defined in the Apache-2.0 license, is dual licensed as above, without any additional terms or conditions.
