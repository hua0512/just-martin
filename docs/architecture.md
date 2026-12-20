# Architecture

Just-Martin is a Rust (Edition 2024) social-native AI agent harness built for multi-party group chats and 1-on-1 private DMs. It separates deterministic security enforcement, fast batched gating, natural colloquial replies, and multi-step background tool execution into distinct layers.

## Cargo Workspace

The repository is split into four crates with strict one-way dependencies:

```mermaid
flowchart TD
    App["just-martin (Social Harness, Adapters, Memory, WebUI, CLI)"]
    Agent["martin-agent (AgentLoopRunner, ContextPipeline, EventBus, PluginHost)"]
    AI["martin-ai (ChatModel, ModelRouter, SSE Streaming, CacheControl)"]
    Kernel["martin-kernel (ActiveScope, ScopeCap, TaintFlags, EffectScope, Migrations)"]

    App --> Agent
    App --> AI
    App --> Kernel
    Agent --> AI
    Agent --> Kernel
```

- **`martin-kernel`**: System 0 security microkernel — filesystem-safe `ActiveScope` (`group/<platform>/<id>`, `private/<platform>/<id>`, `self`), unforgeable `ScopeCap` / `ReadCap` / `WriteCap` capability tokens, CaMeL `TaintFlags` and `SinkEnvelope`, reversible `EffectScope` lifecycle guards, and modular `MigrationRegistry`.
- **`martin-ai`**: Provider-agnostic single-turn `ChatModel` trait (`complete` + SSE `stream`), OpenAI-compatible and Anthropic-compatible wire clients, explicit `CacheControl::Ephemeral` breakpoints, and `ModelRouter`.
- **`martin-agent`**: Universal `AgentLoopRunner` (unified tool loop with pessimistic side-effect failover fencing), mid-run `RunController` (`steer`, `follow_up`, `abort`), `ContextPipeline` (`ContextTransform -> LlmLowering`), broadcast `EventBus`, and topologically sorted `PluginHost`.
- **`just-martin`**: Social cognition engine, scoped SQLite + Markdown memory, offline dreaming, read-only persona registry, zero-trust MCP client, sticker engine, platform adapters, embedded WebUI console, and CLI.

## Three-Brain Compute Ladder

Every incoming message frame flows through up to three compute tiers:

1. **System 0 — Deterministic Rust Core (`0 ms`, `$0`)**
   - `ScopeFirewall` enforces scope boundaries, trust tiers (`Owner`, `Trusted`, `Member`, `Unknown`), anti-SSRF URL validation, and XML/prompt-injection isolation.
   - `DebounceScheduler` coalesces rapid burst messages into an `EventFrame` and triggers barge-in cancellation if new messages invalidate an in-flight fast turn.
   - `SingleActorLoopGuard` suppresses bot-vs-bot or spam ping-pong loops.
   - `AffectStateMachine` updates deterministic discrete `RoomTempo` and `ActorStance` without LLM calls.
   - System 0 chat slash commands (`/status`, `/mute`, `/unmute`, `/model`, `/dream`, `/approve`, `/reject`) terminate before any model call.

2. **System 1 — Batched Multimodal Decision Gate (`DecisionSeam`)**
   - Evaluates a single shared-context batch of calibrated predicates and choices (e.g., `gate.action` → `IGNORE | REACT_EMOJI | REPLY_FAST | DELEGATE_TASK | DELEGATE_ARTIFACT`, `use_memory`, `inspect_vision`, `is_urgent`, `needs_deep_reasoning`).
   - Supports OpenAI Decisions API, Jev / SystemOne API, local `LLM-as-Jev` logprobs extraction, and a deterministic `System0Rules` fallback with per-provider Platt calibration (`a`, `b`, `targetFprThreshold`, `maxEntropy`) and circuit breaking.
   - `IGNORE` and `REACT_EMOJI` turns finish here with zero System 2 token spend.

3. **System 2 — Dual-Track Cognition (`LlmSeam` + `RoleLlmRouter`)**
   - **Fast Track (`voiceFast` / `vision`)**: Generates short, natural in-character replies over a 4-Zone KV-cache-friendly prompt. Supports multi-bubble splits and `<sticker vibe="..."/>` intents, plus a zero-tool-schema `<delegate>goal</delegate>` escape hatch.
   - **Slow Track (`SlowWorker`: `fastTools` / `plannerStrong`)**: Executes multi-step tool loops (web search, link reading, reminders, memory recall, MCP tools, sandboxed compute, subagents) in the background, folds factual results into `worker_fold`, and hands the result back to `voiceFast` (`voice_fold`) for in-character delivery.

### Task Complexity Routing (`FastTool` vs `DeepPlan`)

Delegated tasks are classified into `TaskComplexity::FastTool` (`LlmTier::FastTools`, 1–4 steps, `SearchDepth::Basic`) or `TaskComplexity::DeepPlan` (`LlmTier::Strong`, up to 10 steps, `SearchDepth::Advanced`):

- Routes to **`DeepPlan`** when any of the following hold:
  - Stage 1 predicate `needs_deep_reasoning` has calibrated probability `>= 0.6`.
  - `gate_action == DelegateArtifact` (or `is_artifact == true`).
  - `allowed_urls.len() >= 2`, visual media is attached (`!media.is_empty()`), or `goal.chars().count() > 260`.
  - The goal matches an authorized MCP catalog or mutating tool not exposed in `FastTool`.
- **Strong → Fast Skill Shortcut**: If a non-artifact `DeepPlan` goal strongly matches (`match_score >= 3`) an `ACTIVE` distilled `SKILL.md`, `SlowWorker` executes it directly on `LlmTier::FastTools`.

## Eight Provider Trait Seams

All external I/O sits behind explicit async traits in `src/core/seams.rs`:

| Seam | Responsibility |
| --- | --- |
| `AdapterSeam` | Platform I/O (Telegram, QQ OneBot v11, Discord, WebChat, Local Simulator) |
| `DecisionSeam` | System 1 batched gating & predicate evaluation |
| `LlmSeam` | System 2 text generation, streaming, Vision, and tool loops |
| `AsrSeam` | Optional speech-to-text transcription for voice notes |
| `SearchSeam` | Live web search (Tavily, Brave, SearXNG, Perplexity Agent) |
| `EmbeddingSeam` | Optional Stage B vector embeddings (`i8` quantized in SQLite) |
| `TtsSeam` | Optional text-to-speech synthesis for voice replies |
| `SandboxSeam` | Opt-in isolated compute execution (disabled by default) |

## Background Daemons & Unified `WakeupBus`

`AgentRuntime` (`src/runtime/`) manages reversible background loops:

- **Unified `WakeupBus`**: Persists one-shot reminders, recurring cron jobs (DST-aware via `jiff` + `croner`), webhook triggers, and maintenance jobs in SQLite `wakeup_jobs`.
- **Offline `DreamingRunner`**: Periodically consolidates high-salience and sampled unflagged windows into scoped Markdown wikis, bi-temporal `memory_facts`, auto-mined group jargon, quorum expression cues, and distilled `SKILL.md` skills.
- **Embedding Indexer**: Backfills Stage B embeddings for wiki chunks, facts, MCP tools, and stickers.
- **Proactive Poller**: Optional low-frequency idle check-ins with quiet hours and zero-cost grounding.
- **Replannable Slow-Task Delivery Gate**: When a background task finishes after newer group messages have arrived (`> 3s` and `>= 2` messages), injects a brief conversational bridge or replans delivery.

## Rust Public Library API

The workspace can also be embedded as a library via `just_martin::prelude::*`:

```rust
use just_martin::prelude::*;

let harness = Harness::builder()
    .owners("telegram", ["123456"])
    .plugin(PersonaPlugin::from_env())
    .plugin(StickerPlugin::from_env())
    .plugin(McpPlugin::from_env())
    .build()
    .await?;
```
