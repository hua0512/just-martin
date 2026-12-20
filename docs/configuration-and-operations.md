# Configuration & Operations

## Model Routing & Gateways

Just-Martin resolves models from `config/model-quirks.json` (or `JUST_MARTIN_MODEL_CONFIG`, falling back to `config/model-quirks.example.json`) plus environment variables. API keys always stay in environment variables referenced via `apiKeyEnv` / `headerEnvs`.

### Capability Roles

| Role (`roles.*`) | Purpose |
| --- | --- |
| `voiceFast` | Primary colloquial chat replies & `voice_fold` summarization |
| `fastTools` | 1–4 step background tool loops (`web_search`, `web_read`, reminders, wakeup jobs) |
| `plannerStrong` | Multi-step `DeepPlan` research, code/config artifacts, and approval resumes |
| `vision` | Image understanding, media captioning, and sticker curation |
| `dreaming` | Offline memory consolidation, fact/jargon extraction, and skill distillation |
| `asr` | Speech-to-text for voice messages (`openai-transcribe` or `chat-audio`) |
| `search` | Web search (`tavily`, `brave`, `searxng`, `perplexity-agent`) |
| `embedding` | Optional Stage B SQLite vector embeddings (`openai-embeddings`) |

### Custom Gateway & Quirks Configuration

For unified gateways (One API, New API, OpenRouter, LiteLLM, vLLM, Ollama), there are two modes:

1. **Quick Env Mode**: Set `CUSTOM_GATEWAY_BASE_URL`, `CUSTOM_GATEWAY_API_KEY`, and `CUSTOM_GATEWAY_MODEL` (with optional per-role overrides `MODEL_VOICE_FAST`, `MODEL_FAST_TOOLS`, `MODEL_PLANNER_STRONG`, `MODEL_VISION`, `MODEL_DREAMING`, `MODEL_ASR`).
   - *Note*: Setting `CUSTOM_GATEWAY_MODEL` or `MODEL_*` inserts `custom-gw-*` at index 0 with built-in default temperatures and `max_tokens`.
2. **Full Profile Mode (`config/model-quirks.json`)**: Leave `CUSTOM_GATEWAY_MODEL` and `MODEL_*` unset (keeping `CUSTOM_GATEWAY_BASE_URL` / `CUSTOM_GATEWAY_API_KEY` for the gateway), and declare explicit `profiles` with custom `temperature`, `maxOutputTokens`, `maxToolSteps`, `extraBody` (e.g. `{"reasoning_effort": "low"}`), `fallbackChain`, and `pricing` (`inputPer1mUsd`, `cachedInputPer1mUsd`, `cacheWritePer1mUsd`, `outputPer1mUsd`) for accurate micro-USD telemetry.

Live operations without restarting:
- Owner slash command: `/model <role> <profile_id>` switches any role to another catalog profile at runtime.
- `SIGHUP` (or WebUI reload) hot-reloads `config/model-quirks.json`, persona masks, limits, and scope allowlists.

### Key Environment Variables

| Group | Variables |
| --- | --- |
| Decision Gate (System 1) | `OPENAI_API_KEY` (`OPENAI_DECISIONS_ENDPOINT`, `OPENAI_DECISIONS_MODEL`), `JEV_API_KEY` / `JEV_ENDPOINT` / `JEV_MODEL` / `JEV_SUPPORTS_VISION`, `LOCAL_DECISION_ENDPOINT` / `LOCAL_DECISION_MODEL`, `DECISION_DEADLINE_MS` |
| Custom Gateway & Direct Keys | `CUSTOM_GATEWAY_BASE_URL`, `CUSTOM_GATEWAY_API_KEY`, `CUSTOM_GATEWAY_PROTOCOL`, `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DASHSCOPE_API_KEY`, `GROQ_API_KEY` |
| Search / Embedding / ASR | `SEARCH_PROVIDER`, `SEARCH_API_ENDPOINT`, `SEARCH_API_KEY`, `TAVILY_API_KEY`, `EMBEDDING_ENDPOINT`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `STT_API_ENDPOINT`, `STT_API_KEY`, `MODEL_ASR` |
| Telegram Adapter | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_BOT_USERNAME`, `TELEGRAM_API_BASE`, `OWNER_TELEGRAM_IDS`, `TRUSTED_TELEGRAM_IDS` |
| QQ OneBot v11 Adapter | `ONEBOT_WS_URL`, `ONEBOT_HTTP_URL`, `ONEBOT_SELF_ID`, `ONEBOT_ACCESS_TOKEN`, `OWNER_QQ_IDS`, `TRUSTED_QQ_IDS` |
| Discord Adapter | `DISCORD_BOT_TOKEN`, `DISCORD_BOT_ID`, `DISCORD_INTENTS`, `OWNER_DISCORD_IDS`, `TRUSTED_DISCORD_IDS` |
| Runtime & Safety | `JUST_MARTIN_SHADOW=1`, `JUST_MARTIN_ALLOW_SCOPES`, `JUST_MARTIN_TZ_OFFSET_HOURS`, `DREAM_INTERVAL_SECS`, `REMINDER_POLL_SECS`, `PROACTIVE_ENABLED`, `OUTBOUND_REVIEW_ENABLED` |
| WebUI Console | `JUST_MARTIN_WEBUI_ENABLED=1`, `JUST_MARTIN_WEBUI_BIND=127.0.0.1:8787`, `JUST_MARTIN_WEBUI_TOKEN` (≥32 chars for remote bind), `JUST_MARTIN_WEBUI_ALLOW_REMOTE`, `JUST_MARTIN_WEBUI_ALLOWED_HOSTS` |

## CLI Reference

```bash
# Interactive local multi-user simulator (runs offline with MockFastLlm if no keys are set)
just-martin sim

# Run production runtime for a single platform or all configured adapters (`config/adapters.json`)
just-martin serve telegram [--shadow] [--webui]
just-martin serve onebot [--shadow] [--webui]
just-martin serve discord [--shadow] [--webui]
just-martin serve --all [--adapters-config config/adapters.json]

# Standalone read-only/admin WebUI dashboard
just-martin dashboard [--bind 127.0.0.1:8787]

# Run all offline evaluation & regression suites
just-martin eval

# Run one-shot offline Dreaming consolidation
just-martin dream

# Stage 1 gate calibration workflow (collect labels in --shadow mode, then fit Platt params)
just-martin gate-export labels.jsonl
just-martin gate-import labels.jsonl
just-martin gate-report
just-martin gate-fit --min-labels 30

# Zero-Trust MCP server & tool pin management
just-martin mcp list [--ping]
just-martin mcp sync
just-martin mcp approve <server_id> [tool_name|--all] [--reapprove-quarantined]
just-martin mcp revoke <server_id> [tool_name|--all]

# Scope masks, jargon, and Owner public status management
just-martin scope list
just-martin scope inspect <scope_key>
just-martin scope sync <qq|telegram|discord>
just-martin jargon <list|pin|reject|edit> ...
just-martin self-status <show|append|set> ...
```

## Embedded WebUI & Telemetry

When enabled (`--webui` or `JUST_MARTIN_WEBUI_ENABLED=1`), an Axum console binds to `127.0.0.1:8787` by default using an isolated read-only SQLite WAL pool (`src/memory/read_pool.rs`):

- Inspects live `turn_traces`, `llm_usage_daily_rollup`, per-scope micro-USD spend, cache hit ratios, pending approvals, memory facts/conflicts, and WebChat sessions.
- Daily budget guardrails (`telemetry.globalDailyUsd`, `perScopeDailyUsd`, `onBudgetExceeded`: `alert_only` or `shed_background_and_slow`) are enforced in memory and rolled up to SQLite.
- Inbound webhook ingress (`POST /api/hooks/:hook_id`) uses an independent `WebhookIngressPolicy` separate from the admin console host allowlist.

## Deployment

- **Docker**: See [../Dockerfile](../Dockerfile) and [../docker-compose.yml](../docker-compose.yml) (binds `127.0.0.1:8787`, mounts `./data` and `./config`, runs with `cap_drop: [ALL]`, `no-new-privileges`, `pids_limit: 256`, `mem_limit: 512m`).
- **systemd**: Run the stripped release binary (`cargo build --release --bin just-martin`) with `EnvironmentFile=/path/to/.env`, `WorkingDirectory=/path/to/just-martin`, `Restart=on-failure`, and `MemoryMax=512M`.
