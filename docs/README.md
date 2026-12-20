# Just-Martin Documentation

Technical documentation for the **Just-Martin** social-native AI agent harness.

## Guides

| Document | Scope |
| --- | --- |
| [architecture.md](architecture.md) | Cargo workspace layout, three-brain compute ladder, 8 provider trait seams, async event pipeline, and Rust library API |
| [memory-and-persona.md](memory-and-persona.md) | Scoped SQLite + Markdown wiki memory, bi-temporal facts, offline dreaming, read-only persona registry, and 4-Zone KV-cache layout |
| [security-and-capabilities.md](security-and-capabilities.md) | System 0 scope firewall, CaMeL taint/approvals, zero-trust MCP capability plane, sandboxed compute, and multimodal/sticker pipelines |
| [configuration-and-operations.md](configuration-and-operations.md) | Multi-model routing, custom gateways, platform adapters, embedded WebUI console, CLI reference, and deployment |
| [schemas/events.sql](schemas/events.sql) | Canonical SQLite schema compiled into the binary (`events`, `turn_traces`, `llm_usage_log`, `worker_tasks`, `wakeup_jobs`, `memory_facts`, `sticker_bank`, `mcp_tool_pins`, etc.) |

## Source Map

| Area | Entry Points |
| --- | --- |
| Workspace microkernel & agent loop | `crates/martin-kernel/`, `crates/martin-ai/`, `crates/martin-agent/` |
| Public library facade & plugins | `src/api.rs`, `src/plugins.rs`, `src/prelude.rs`, `src/bootstrap.rs` |
| Core types, seams & config | `src/core/types.rs`, `src/core/seams.rs`, `src/config.rs` |
| System 0 firewall & scheduler | `src/harness/firewall.rs`, `src/harness/scheduler.rs` |
| Cognition, routing & workers | `src/cognition/` (`mod.rs`, `decision.rs`, `framing.rs`, `voice.rs`, `worker.rs`, `slow_dispatch.rs`, `media.rs`, `router.rs`, `slash.rs`) |
| Memory, embeddings & dreaming | `src/memory/` (`store/`, `v2_store.rs`, `embedding.rs`, `dreaming.rs`, `jargon.rs`, `expressions.rs`, `read_pool.rs`) |
| Persona & discrete affect | `src/persona/mod.rs`, `src/emotion/state_machine.rs` |
| Skills, MCP, web & attachments | `src/skills/` (`mod.rs`, `web_read.rs`, `attachment.rs`, `cron.rs`, `search.rs`, `asr.rs`, `tts.rs`, `sandbox.rs`, `registry.rs`, `mcp/`) |
| Sticker engine & media cache | `src/stickers/` (`mod.rs`, `hash.rs`) |
| Runtime daemons, adapters & WebUI | `src/runtime/`, `src/adapters/`, `src/webui/`, `src/telemetry/` |
| Offline evaluation suites | `src/eval/` |
