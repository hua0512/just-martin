# RFC-0003: Modular Workspace, Reactive Agent Pipeline & Capability-Safe Public API

- **Status**: Implemented
- **Builds On**: [RFC-0001: Just-Martin Social-Native Agent Harness Architecture](RFC-0001-architecture.md) and [RFC-0002: Zero-Trust MCP Capability Plane & Social-Native Sticker Engine](RFC-0002-mcp-and-sticker-engine.md)
- **Architectural References**:
  - **Pi (`pi-mono`: `pi-ai` / `pi-agent-core`)**: strict single-responsibility package layering, pure streaming model layer with zero agent loop opinion, single universal tool loop, `transformContext -> convertToLlm` context pipeline, reactive lifecycle event stream, and mid-run `steer()` / `followUp()` control primitives.
  - **DeepSeek Harness (`@deepseek-ai/dsh` / `Cordis`)**: microkernel + composable plugins with reversible lifecycle effects (`EffectScope`), declarative profile/builder assembly, and an append-only canonical event log as the single source of truth.
  - **Rust Capability Security**: compile-time unforgeable `ScopeCap` / `ReadCap` / `WriteCap` tokens minted exclusively by System 0 (`ScopeFirewall`) so untrusted plugins or callers cannot bypass cross-scope Information Flow Control (IFC).

---

## 0. Motivation & Problem Diagnosis

While RFC-0001 and RFC-0002 established strong social-agent domain invariants (System 0/1/2 compute ladder, cross-scope IFC, cascade recall erasure, 4-Zone KV-cache layout, progressive-disclosure MCP, and group-isolated stickers), the codebase evolved as a single-crate monolith with four structural engineering debts:

1. **No Public Library Facade or SemVer Boundary**: `src/lib.rs` exposed 13 internal modules raw (`pub mod ...`), while ~2,000 lines of dependency wiring (`build_firewall`, `build_decision_router`, `build_llm`, `build_asr`, `build_search`) were trapped inside the binary target `src/main.rs`. External Rust applications could not embed `just-martin` ergonomically.
2. **God Structs & Multi-Thousand-Line Monoliths**:
   - `src/cognition/mod.rs` (~9,300 lines) combined HTTP LLM wire clients, multi-step tool loops, 4-zone prompt construction, memory recall orchestration, affective state transitions, outbound taboo/canary auditing, and sticker dispatch inside a 25-field `SocialEngine`.
   - `src/memory/store.rs` + `src/memory/v2_store.rs` (~11,700 lines) coupled core event-log persistence with markdown chunking, MCP cryptographic tool pins, sticker LFU-decay banks, and vision media caches on a single `ScopedMemoryStore`.
3. **Misplaced `LlmSeam` Boundary**: `LlmSeam::generate_text` took the domain-specific `FourZonePrompt` directly, and `LlmSeam::run_tool_loop` forced every HTTP provider (`OpenAiCompatibleLlm`, `AnthropicCompatibleLlm`) to re-implement multi-step tool execution, side-effect failover fencing, and final-step synthesis independently.
4. **Ad-Hoc Control Flags Instead of Reactive Event Streaming**: Observability, shadow mode, evaluation probes, and delivery hooks relied on threading boolean `DispatchOptions` through the core engine rather than subscribing to a deterministic lifecycle event stream.

---

## 1. Design Principles: Borrowing Wisely for Rust & Multi-Party Security

| Architectural Dimension | Borrowed from **Pi (`pi-mono`)** | Borrowed from **DeepSeek DSH (`Cordis`)** | **Rust-Native & Social-Security Upgrade** |
| :--- | :--- | :--- | :--- |
| **Workspace Layering** | Split into independent Cargo workspace crates: `martin-kernel` → `martin-ai` → `martin-agent` → `just-martin` | Declarative `Harness::builder()` & profile assembly replacing manual `main.rs` wiring | Zero dynamic JS monkey-patching; static trait seams + typed `Plugin` registration (`axum` / `bevy_app` style) |
| **Model vs. Loop Separation** | `martin-ai` owns single-turn `ChatModel` (`complete` + `stream`) & `CacheControl`; `martin-agent` owns **one** universal `AgentLoopRunner` | Unified execution handle separating policy/timeout bounds from backend transport | Native System 1 (`DecisionSeam`) gating stage ahead of System 2 loop + **Pessimistic Side-Effect Failover Fence** |
| **Context & Mid-Run Control** | `ContextTransform` stages → `LlmLowering` (`convert_to_llm`); `RunController::{steer, follow_up, abort}` | Append-only canonical event log (`events` table) from which 4-Zone prompts, evals, and replays are projected | Multi-party **Barge-in trust ceiling** & **Cascade Recall Tombstoning** across active loops and detached workers |
| **Security Boundary** | *(Pi delegates isolation to external OS containers)* | *(DSH makes security policies unloadable plugins)* | **Non-Unloadable System 0 Kernel**: compile-time `ScopeCap` tokens minted only by `ScopeFirewall` |

---

## 2. Cargo Workspace Architecture

```text
just-martin (Workspace Root)
├── crates/
│   ├── martin-kernel/      # System 0 Security Microkernel, Capability Tokens & Reversible Effects
│   │   ├── scope.rs        # ActiveScope, MemoryScope, TrustTier, filesystem-safe grammar
│   │   ├── cap.rs          # Unforgeable ScopeCap / ReadCap / WriteCap capability tokens
│   │   ├── firewall.rs     # ScopeFirewall (IFC + privilege ceiling), Anti-SSRF IP-pinned HTTP, XML escape, guards
│   │   ├── effect.rs       # DSH-inspired EffectScope: LIFO reversible background tasks & cleanup hooks
│   │   └── migration.rs    # Modular per-plugin SQLite schema migration registry (_martin_migrations)
│   │
│   ├── martin-ai/          # Pure Multi-Provider Model & Streaming SDK (Pi `pi-ai` equivalent)
│   │   ├── message.rs      # ModelMessage, SystemBlock, ContentBlock, ToolDefinition, CacheControl::Ephemeral
│   │   ├── stream.rs       # StreamEvent (MessageStart, TextDelta, ThinkingDelta, ToolCall*, Usage, MessageEnd)
│   │   ├── model.rs        # ChatModel trait (complete + stream), ChatRequest, ChatResponse, MockChatModel
│   │   ├── openai.rs       # OpenAiChatModel (SSE streaming + JSON complete, vision, tool calls, cache usage)
│   │   ├── anthropic.rs    # AnthropicChatModel (SSE streaming + Messages API, explicit cache_control breakpoints)
│   │   └── router.rs       # CapabilityRole & ModelRouter (multi-provider fallback chains with deduplication)
│   │
│   └── martin-agent/       # Universal Agent Loop, Context Pipeline, Event Bus & Typed Plugin Host
│       ├── event.rs        # AgentEvent lifecycle protocol & dual broadcast/tap EventBus
│       ├── context.rs      # ContextEnvelope<M>, ContextTransform<M> stages, LlmLowering<M> (convert_to_llm)
│       ├── control.rs      # RunController / RunHandle: steer(), follow_up(), abort()
│       ├── loop_runner.rs  # Universal AgentLoopRunner (single tool loop for all providers + side-effect fence)
│       └── plugin.rs       # Typed Rust Plugin trait, PluginContext, topological install & LIFO EffectScope unwind
│
└── src/                    # `just-martin` Social Harness Crate & Thin CLI Binary
    ├── api.rs              # Ergonomic Public Facade: Harness, HarnessBuilder, SessionHandle, ModelSuite
    ├── plugins.rs          # Modular Social Plugins (Persona, Affect, ScopedWiki, Dreaming, Sticker, Mcp, Proactive)
    ├── prelude.rs          # Curated `just_martin::prelude::*` public imports
    ├── cognition/          # Decomposed: mod.rs (engine), openai.rs, anthropic.rs, prompt.rs, outbound.rs, worker.rs
    ├── memory/             # Decomposed: store.rs, chunker.rs, mcp_store.rs, sticker_store.rs, media_store.rs, ...
    ├── adapters/           # Platform Gateways (Telegram, OneBot v11, Discord, LocalSim)
    └── main.rs             # Thin CLI entrypoint consuming `just_martin::prelude::*`
```

### Strict Dependency DAG (Zero Cycles)

```mermaid
flowchart TD
    Kernel["martin-kernel (System 0 + ScopeCap + EffectScope)"]
    AI["martin-ai (ChatModel + StreamEvent + CacheControl)"]
    Agent["martin-agent (AgentLoopRunner + ContextPipeline + EventBus + PluginHost)"]
    Social["just-martin lib (HarnessBuilder + Social Plugins + Adapters)"]
    CLI["just-martin bin (Thin CLI)"]

    Agent --> Kernel
    Agent --> AI
    Social --> Kernel
    Social --> AI
    Social --> Agent
    CLI --> Social
```

- `martin-kernel` has **zero** dependency on LLM providers, SQLite domain tables, or chat platforms.
- `martin-ai` has **zero** dependency on `martin-kernel` or any social-agent domain concept; it can be published and embedded as a standalone pure-Rust LLM SDK.
- `martin-agent` depends only on `martin-kernel` and `martin-ai`.

---

## 3. Core Abstractions & Contracts

### 3.1 Compile-Time Capability Security (`martin_kernel::cap`)

System 0 IFC rules (RFC-0001 §3) are elevated from runtime convention to unforgeable capability values:

```rust
/// Unforgeable proof that `scope` and `effective_tier` passed `ScopeFirewall` ceiling checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeCap {
    scope: ActiveScope,
    effective_tier: TrustTier,
    // private seal prevents external construction
}

/// Unforgeable proof that `target` is readable from `active` (`['self', active]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadCap { /* private */ }

/// Unforgeable proof that `target` is writable by `(active, effective_tier)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteCap { /* private */ }
```

Only `ScopeFirewall` can mint `ScopeCap`, and only `ScopeCap::authorize_read` / `ScopeCap::authorize_write` can mint `ReadCap` / `WriteCap`. Even `OWNER` speaking inside `group/<p>/<g>` receives `effective_tier == TrustTier::Trusted`, making `WriteCap` for `MemoryScope::SelfPublic` unobtainable in group contexts.

### 3.2 Pure Streaming Model Layer (`martin_ai`)

`FourZonePrompt` is removed from the low-level model trait. Instead, `martin-ai` models explicit cache breakpoints natively via `CacheControl`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheControl {
    Ephemeral,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemBlock {
    pub text: String,
    pub cache_control: Option<CacheControl>,
}

#[async_trait]
pub trait ChatModel: Send + Sync {
    fn provider_id(&self) -> &str;
    fn model_id(&self) -> &str;

    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse, AiError>;

    async fn stream(&self, req: ChatRequest) -> Result<ModelStream, AiError>;
}
```

- **Anthropic backend**: translates `SystemBlock { cache_control: Some(Ephemeral) }` and `ContentBlock` breakpoints directly into `"cache_control": { "type": "ephemeral" }`.
- **OpenAI-compatible backend**: coalesces prefix blocks deterministically to maximize automatic prefix KV-cache hit rates (`prompt_tokens_details.cached_tokens` / `prompt_cache_hit_tokens`) and parses SSE chunk deltas (`delta.content`, `delta.reasoning_content`, `delta.tool_calls`).

### 3.3 Context Pipeline & Universal Loop (`martin_agent`)

1. **Two-Phase Context Pipeline (`transform_context` → `convert_to_llm`)**:
   - `ContextTransform<M>` plugins mutate or enrich a typed `ContextEnvelope<M>` (injecting Zone 1 persona, Zone 2 `INDEX.md`, Zone 3 XML-escaped transcript turns, Zone 4 affect/recall/drift anchors).
   - `LlmLowering<M>` lowers `ContextEnvelope<M>` into `Vec<ModelMessage>` with `CacheControl::Ephemeral` markers on Zones 1, 2, and 3.
2. **Single Universal `AgentLoopRunner`**:
   - Drives single-turn or multi-step tool execution over any `ChatModel` or `ModelRouter`.
   - Emits `AgentEvent` on every turn, stream delta, and tool call.
   - Polls `RunController::take_steering()` after each tool finishes: if a mid-run `steer(msg)` arrived, remaining queued tools in that batch are skipped (`AgentEvent::Steered`) and the steering message is appended immediately.
   - Polls `RunController::take_follow_ups()` before finishing: queued `follow_up(msg)` items continue the loop seamlessly.
   - Enforces the **Pessimistic Side-Effect Failover Fence**: once `AgentToolExecutor::has_committed_side_effects()` is true, `ModelRouter` refuses to replay the loop from step 0 on a fallback provider.

### 3.4 Reversible Typed Plugins (`martin_agent::plugin` + `martin_kernel::effect`)

Inspired by DeepSeek DSH's Cordis lifecycle, every optional social capability installs through `Plugin`:

```rust
#[async_trait]
pub trait Plugin: Send + Sync {
    fn id(&self) -> &'static str;
    fn dependencies(&self) -> &'static [&'static str] { &[] }
    async fn install(&self, ctx: &mut PluginContext) -> Result<(), PluginError>;
}
```

`PluginContext` provides:
- `ctx.register_migration(SqlMigration)` — modular schema ownership;
- `ctx.register_tool(Arc<dyn AgentTool>)` — System 0 trust-gated tool registration;
- `ctx.register_outbound_auditor(Arc<dyn OutboundAuditor>)` — composable outbound safety checks;
- `ctx.effects().spawn_daemon(name, task_fn)` — reversible background workers that automatically receive cancellation and drain in reverse dependency order (LIFO) when the `Harness` shuts down or unmounts a plugin.

---

## 4. Public Rust Library API (`just_martin::prelude::*`)

The public library surface is designed around three clean entrypoints:

1. **`Harness::builder()` (`HarnessBuilder`)**:
   - Fluent configuration of data roots, System 0 owners/trusted actors, `ModelSuite` (from `model-quirks.json`, env vars, or custom `Arc<dyn ChatModel>` instances), runtime limits, and composable `Plugin`s (`PersonaPlugin`, `AffectPlugin`, `ScopedWikiPlugin`, `DreamingPlugin`, `StickerPlugin`, `McpPlugin`, `ProactivePlugin`).
2. **`Harness` Runtime Facade**:
   - `harness.subscribe() -> broadcast::Receiver<AgentEvent>` for live reactive telemetry, TUI/Web streaming, and non-invasive evaluation taps.
   - `harness.authorize_scope(scope, actor_id, declared_tier) -> ScopeCap` & `harness.session(scope)` (`SessionHandle`) for programmatic ingestion (`session.ingest(event)`), inline turn execution (`session.dispatch_inline(frame)`), mid-run steering, and recall cancellation.
   - `harness.serve(adapter).await` and `harness.serve_all(adapters).await` supporting **multi-adapter single-process execution** with unified graceful shutdown draining every plugin's `EffectScope`.
3. **Thin Dogfooded CLI (`src/main.rs`)**:
   - The `just-martin` binary uses `Harness::builder()` and `ModelSuite` exclusively, guaranteeing that the public Rust API covers 100% of production daemon, interactive simulator, and evaluation workflows.
