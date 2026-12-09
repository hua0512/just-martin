# RFC-0004: V3 Social-Native Micro-Interactions, Embedded Observability WebUI & Zero-Trust Multimodal Cognition

- **Status**: Approved for Phased Delivery (Phase 1 -> Phase 2 -> Phase 3, each review-gated)
- **Builds on**: [RFC-0001](RFC-0001-architecture.md), [RFC-0002](RFC-0002-mcp-and-sticker-engine.md), [RFC-0003](RFC-0003-modular-harness-architecture.md)
- **Non-Negotiable Invariants**:
  1. **4-Zone Prefix KV-Cache Invariance**: Zone 1 static, Zone 2 hourly-stable, Zone 3 append-only (`compact` default | `xml`), all volatile/per-turn context strictly in Zone 4.
  2. **System 0 Zero-Trust Security**: per-scope IFC isolation, `TrustTier` ceilings (public group `OWNER` capped at `TRUSTED`), IP-pinned no-redirect Anti-SSRF, atomic `tombstone_recall` cascade erasure, read-only `data/persona/`.
  3. **Data-Driven Configurability**: all knobs exposed via `ContentLimits` / `config/model-quirks.json` + `JUST_MARTIN_*` env vars + per-scope mask hot-overrides.
  4. **Single-Binary Operational Simplicity**: pure-Rust single binary + SQLite WAL, zero external DB/Redis/Node build chain.

## Locked Architectural Decisions
1. **Timezone Granularity**: Pure-Rust `jiff` (`tzdb-bundle-platform`) supporting full IANA DST timezones (e.g. `Asia/Shanghai`, `America/New_York`, `Europe/Madrid`) alongside backward-compatible fixed `timezoneOffsetHours` (`UTC±HH:MM`).
2. **WebUI Packaging**: `default = ["webui", "pdf"]` compiled into the single binary, while HTTP listening stays **OFF by default at runtime** unless explicitly enabled (`--webui`, `just-martin dashboard`, or `JUST_MARTIN_WEBUI_ENABLED=1`).
3. **Restrained Wire `@` Mentions**: Due reminders include wire `@` targets by default; casual group replies emit wire `@` only when explicitly tagging a speaker via `<at uid="..."/>` (capped by `outboundMaxMentions`, default `2`), keeping quiet single-speaker turns on `dynamicQuoteReply`.
4. **PDF Parsing**: Built-in pure-Rust PDF extraction gated behind default-enabled `pdf` Cargo feature so minimal builds can opt out cleanly.

---

## Pillar 1 (Phase 1): Recurring Cron Reminders, Management Tools & Native Micro-Interactions
- **Cron State Machine on `worker_tasks`**: incremental columns (`short_id`, `schedule_kind`, `cron_expr`, `tz_spec`, `mention_targets_json`, `fire_count`, `max_fires`, `expires_at`, `last_fired_at`, `consecutive_failures`) + `idx_worker_scope_short_id`.
  - 5-field cron via `croner` + `jiff` IANA/offset timezone resolution; spring DST gap advances to first valid instant, autumn DST fold enforces strictly monotonic UTC (`max(prev_run_at, now_utc) + 60s`) so fall-back never double-fires.
  - Hard anti-spam caps via `ContentLimits`: `reminderMaxPerScope` (16), `reminderMaxPerActor` (3), `reminderMaxCronPerScope` (6), `reminderMaxCronPerActor` (2), `reminderMinCronIntervalSecs` (900, hard floor 300), `reminderMaxCronFires` (90), `reminderMaxHorizonDays` (180), `reminderMaxStalenessSecs` (1800).
  - Downtime staleness guard skips overdue storm bursts and advances to `next_cron_after(now)`.
  - CAS advancement (`WHERE task_id = ?1 AND status = 'RUNNING'`) guarantees concurrent `Recall` or `cancel_reminder` cannot be resurrected; startup `recover_stuck_worker_tasks` advances interrupted `cron` tasks safely instead of failing them.
- **4 Reminder Tools (`TaskComplexity::FastTool`, `TrustTier >= Member`)**:
  - `schedule_reminder` (`delay_seconds` XOR `cron_expr`, optional `max_fires`, `expires_in_days`, `mention_actor_ids`), `list_reminders`, `cancel_reminder`, `update_reminder` (re-binding `trigger_event_id` & `source_event_ids_json`).
  - Authorization: `requester_id == ctx.requester_id` OR `(ctx.effective_tier >= Trusted && ctx.effective_tier >= rem.effective_tier)`. `Member` may only mention self; `Trusted+` may mention up to `outboundMaxMentions` existing scope actors.
- **Native Micro-Interactions & Protocol Hardening**:
  - `OutboundAction::Text { ..., mentions: Vec<MentionTarget> }`:
    - **Discord**: mandatory `"allowed_mentions": { "parse": [], "users": validated_ids, "replied_user": has_reply }` on every send (physically blocking `@everyone` / `@here` / `@role`!).
    - **OneBot v11**: strict ASCII-digit `{"type": "at", "data": {"qq": actor_id}}` (blocking `qq: "all"`).
    - **Telegram**: UTF-16 code-unit (`encode_utf16().count()`) `text_mention` entity offsets.
  - `OutboundAction::Poke`: reciprocal QQ `group_poke`/`friend_poke` (with `send_poke` fallback) controlled by `pokeReplyMode` (`off | reciprocal_only | reciprocal_or_voice`) + `pokeCooldownSecs` (60s per actor, 20s scope-wide, `TrustTier::Bot` never poked back, recorded in `SingleActorLoopGuard`).
  - `just-martin scope sync <qq|telegram|discord> <scope_id> [--roster] [--announcements] [--dry-run]`: populates cold-start `actor_aliases` (`last_seen_at = 1`, never touching `people.md` or `<!-- pin -->`) and writes filtered `group_announcements.md` (`always: false`, trigger-gated, 0 Zone 2 bloat).

---

## Pillar 2 (Phase 2): Embedded Lightweight Web Dashboard & Telemetry / Cost Console
- **`RoleLlmRouter` Non-Blocking Telemetry Tap**: `tokio::task_local!` attribution (`run_id`, `scope`, `call_purpose`, `gate_action`, `post_debounce_ms`) batched via bounded `mpsc` into `llm_usage_log` + 90-day `llm_usage_daily_rollup`, using integer `est_cost_micro_usd` from `ModelPricingConfig` and enforcing `TelemetryBudgetConfig` (`alert_only` | `shed_background_and_slow`).
- **WAL Read-Only Pool (`WebReadPool`)**: 2 `SQLITE_OPEN_READ_ONLY` connections (`query_only=ON`, `busy_timeout=1500`, `progress_handler` `<= 250ms`), zero lock contention against chat writes.
- **`WebConsolePlugin` (`"social.webui"`, `axum 0.8`)**: bound strictly to `127.0.0.1` by default, `Host` header DNS-rebinding whitelist (`421` on mismatch), `HttpOnly; SameSite=Strict` session cookie (never URL `?token=` on SSE), `Origin` + `X-Martin-CSRF: 1` on mutations, zero `.env`/API-key exposure, `data/persona/` core files hard read-only, SSE live feed with instant `event_recalled` DOM scrub, zero-build embedded `<60KB` SPA, and browser interactive **Gate Labelling + `gate-fit`** closing RFC-0001 §7.

---

## Pillar 3 (Phase 3): Offline Auto-Jargon Mining & Safe Multimodal Files / GIFs / Short Videos
- **Part 3A — Offline Dreaming Auto-Jargon Mining**:
  - `DreamingRunner` emits optional `jargon_patches` in the same offline call (0 extra LLM calls); stored in `scope_jargon` + `scope_jargon_sightings` (`group/*/*` only).
  - **Quorum Firewall**: promotes `CANDIDATE -> ACTIVE` only when `distinct_speakers >= 2` AND `obs_count >= 3` AND clean under override/forbidden-term checks; `tombstone_recall` atomically removes sightings and deletes/downgrades affected entries.
  - Online `<0.2ms` `aho-corasick` matching (`PRAGMA data_version` cache reload, ASCII word boundaries, CJK `LeftmostLongest`, deduplicated against static Lorebook) injects top-K into **Zone 4** `<group_jargon_glossary>` (0 Zone 1–3 KV-Cache impact).
- **Part 3B — Safe On-Demand Group Files & 2×2 Storyboard Animated Media**:
  - `read_attachment` tool in `SlowWorker` (`TrustTier >= Member`, never auto-downloaded on ignored chatter), unified Anti-SSRF `AdapterSeam::fetch_attachment_bytes`, `encoding_rs::GB18030` fallback, `zip` + `quick-xml` `Read::take(4 MiB)` `.docx`, optional `pdf` feature pure-Rust `.pdf` (max 20 pages, `<= 16 MiB`, scan-PDF guard), `attachment_text_cache` + recall erasure, `<untrusted_file>` isolation.
  - GIF/WebP (`image 0.25` streaming `<= 120` frames, `dHash` blank-frame skip) and optional sandboxed `ffmpeg` (`env_clear()`, `-protocol_whitelist file,pipe`, `4s` timeout, `ftyp`/EBML magic verify, graceful cover fallback when absent) compose 2..=4 keyframes into a single `<= 768x768` **2×2 storyboard JPEG** (1 Vision slot, L0/L1/L2 cached, recall-erased).
