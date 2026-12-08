# RFC-0001: Just-Martin Social-Native Agent Harness Architecture

- **Status**: Implemented through V1 (§9). Sections describe current behaviour; targets that are not yet measured are marked as targets.
- **Target Scenarios**: Multi-party social group chats & 1-on-1 private DMs (human-like social presence + high-capability autonomous agent)
- **Tech Stack**: Rust (Edition 2024 + Tokio + `rusqlite` bundled FTS5 + `jieba-rs` + `reqwest` with `rustls-tls`) + Scoped Markdown Wiki + Read-Only Persona Registry + MCP External Tool Extensions

---

## 0. Goals & Design Constraints

### 0.1 Core Goals
Build a lean, production-grade social agent runtime harness for group chats and private DMs:
- **Human-like in casual chat**: low intrusiveness, room awareness, per-person relationship memory, restrained spoken cadence, and deterministic emotional continuity without robotic "assistant-ese";
- **Capable when real work is needed**: web search, sandboxed web reading, multi-step reasoning, and code/config generation run in an isolated slow-brain worker session whose conclusions fold back into casual voice without contaminating the main persona;
- **Security & engineering minimalism**: hard physical cross-scope privacy isolation, zero heavy external runtime dependencies, and a bounded model budget per turn:
  - **Calls**: `0–1` System 1 call per frame. A fast turn makes exactly `1` System 2 call (`2` only when a provider rejects a Vision payload and the turn is retried text-only). A delegated turn runs a bounded tool loop (`FastTool` default 3 steps on `LlmTier::FastTools`, `DeepPlan` default 8 steps on `LlmTier::Strong`, hard cap 12) and, for `DELEGATE_TASK`, one further `VoiceFast` call to voice the result.
  - **Latency (target, not yet a measured guarantee)**: P95 under 3 seconds from debounce close to platform acknowledgement on fast turns. The debounce window itself (group 1.5–3.2 s, DM 1.2–2.2 s, 4 s hard cap) is deliberate human-like pacing and sits *on top of* that budget, so a reply typically lands 3–6 s after the last message. The runtime logs `post_debounce_ms` on every delivered turn; evals report Stage 1 `decision_p95` only.

### 0.2 Research Grounding & Engineering Mapping

| Subsystem | Research & Reference Sources | Concrete Architectural Invariants |
| :--- | :--- | :--- |
| **Thin Core & 6 Trait Seams** | *11-Systems Study* (`arXiv:2609.00006`); *Architectural Convergence* (`arXiv:2608.23953`) | Zero monolithic agent frameworks; hand-written event loop; model quirks, reusable custom gateways, and capability role bindings externalized as data; 6 swappable provider seams (`AdapterSeam` / `DecisionSeam` / `LlmSeam` / `AsrSeam` / `SearchSeam` / optional `EmbeddingSeam`), with all security invariants hard-baked in System 0. |
| **Multi-Provider System 1 Decisions** | OpenAI Decisions API (`gpt-6-luna`); Jev (*REFLEX* `arXiv:2609.26532`); *LLM-as-Jev* (`arXiv:2610.02076`); *LoopRoute* | Provider-neutral batched multimodal primitives `evaluate(predicate / choice / score)`; externalized cross-provider Platt calibration; local SQLite pre-recall runs ahead of cloud gating. |
| **Social Safety Harness** | *Agentic Societies Need a Social Harness* (HotNets '26, `arXiv:2609.17527`); *Decision Hijacking* (`arXiv:2609.28613`); *CaMeL* (`arXiv:2503.18813`) | Bidirectional Information Flow Control (IFC); channel privilege ceiling; per-sub-message trust isolation; IP-pinned no-proxy Anti-SSRF validator; unlabeled single-actor ping-pong loop backoff. |
| **Zero-Split-Brain Memory** | Anthropic *The Components of Agent Memory* (Nov 2026); *Hindsight* (`arXiv:2512.12818`); *Graphiti*; *Sleep-time Compute*; *MINJA* (`arXiv:2503.03704`); *MemoryGraft* (`arXiv:2512.16962`) | SQLite owns immutable raw event logs & mechanical state; disk Scoped Markdown owns distilled long-term memory; SQLite `wiki_*` tables are 100% rebuildable read-only projections; offline Dreaming performs bounded incremental consolidation with provenance & persona-override quarantine. |
| **Deterministic Discrete Affect** | *Sentipolis* (ACL '26); *CAREBench* | Zero floating-point PAD alchemy, zero global shared mood; `RoomTempo` (no `annoyed`, includes `somber` empathy protection) + `ActorStance` (zero-LLM-token enum + `<= 24`-char snippet) + dual-clock lazy decay + speaking fatigue penalty. |
| **Read-Only Persona, Dual-Voice & Eval** | *Persona Drift* (`arXiv:2402.10962`); *Assistant Axis* (`arXiv:2601.10387`); *Leins* (`arXiv:2609.24532`); *Jekyll & Hyde* (`arXiv:2408.08631`); *PRISM* (`arXiv:2603.18507`); *SYCON-BENCH* (`arXiv:2505.23840`); *ELEPHANT* (`arXiv:2505.13995`); *SlopBench* (`arXiv:2609.33905`) | Read-only `data/persona/` registry (deterministic per-surface Zone 1 + Depth-0 Zone 4 `[VOICE_ANCHOR]` / 0ms drift `[CORRECTIVE]`); dual-track `WorkerStrong` + `VoiceFast` with 1-line `[bot_artifact: ...]` Zone 3 placeholders; 4-zone KV-Cache layout; Single-Turn Golden Snapshot evals. |

---

## 1. System Architecture & Three-Brain Compute Ladder

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ System 2: Fast Persona Loop + Async Slow Worker + Offline Dreaming         │
│  - VoiceFast: primary fast chat model using 4-Zone KV-Cache layout         │
│  - WorkerStrong: isolated sub-session for search / Anti-SSRF web_read /    │
│    code artifacts; Context-Folding persists compact anchors into Zone 3    │
│  - Offline Dreaming: idle/nightly strong model reads [anchor-3, anchor+5]  │
│    neighborhoods and incrementally patches Scoped Markdown via CAS lock    │
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ System 1: Provider-Agnostic Batched Multimodal DecisionSeam (~8ms–150ms)   │
│  - Unified primitives: predicate / choice / score(OrdinalLevel[])          │
│  - Single shared-context batch: gate_action + use_memory + inspect_vision  │
│    + tempo_delta + stance_delta + salience + is_urgent_or_task             │
│  - Router & Circuit Breaker: OpenAI /v1/decisions (gpt-6-luna) / Jev API   │
│                -> Local LLM-as-Jev (concurrent logprobs) -> System 0 Rules │
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ System 0: Deterministic Social Harness Core (<2ms, Hard-Baked Invariants)  │
│  - ScopeFirewall & ScopedMemoryStore (safe paths + IFC + privilege ceiling)│
│  - Deterministic Debounce + Safe Barge-in + Single-Actor Loop Backoff      │
│  - Local SQLite FTS5 (`jieba-rs`) + wiki_chunks_fts pre-recall             │
│  - RoomTempo + ActorStance pure dual-clock decay & gate modulation         │
│  - Read-Only PersonaRegistry + Outbound Leak Tripwire + 0ms Drift Detector │
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Thin Platform Adapters (AdapterSeam)                                       │
│  - V0: LocalSimAdapter (local multi-user group & DM interactive CLI)       │
│  - V1: QQ (NapCat OneBot v11 WebSocket) / Telegram / Discord               │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Trait Seams & Non-Pluggable System 0 Core

All volatile external dependencies connect through explicit **provider seams** defined in [src/core/seams.rs](../src/core/seams.rs):
1. **`AdapterSeam`**: thin platform gateway. The trait itself covers outbound actions (`Text` / `Reaction` / `Sticker`), typing indicators and parsing one raw payload into an `InboundEvent` (`message` / `edit` / `recall` / `reaction` / `poke` / `member_join`). The inbound transport loop (Telegram long-polling, OneBot WebSocket) is owned by each adapter and pushes events through `RuntimeHandle::ingest`; it is not part of the trait, and one process runs one adapter.
2. **`DecisionSeam`**: provider-neutral batched multimodal System 1 decision interface exposing `evaluate(context, questions, logit_biases, deadline, cancel)`.
3. **`LlmSeam` + Declarative `RoleLlmRouter`**: System 2 generation & sandboxed tool-loop interface routed by capability role (`LlmTier::{Fast, FastTools, Strong, Vision, Dreaming}`), where each role binds a `primary` + `fallbackChain` in [config/model-quirks.example.json](../config/model-quirks.example.json) (supporting reusable custom `gateways` with `baseUrl` auto-path joining, `headers`/`headerEnvs`, `extraBody`, keyless `authOptional` local vLLM/Ollama, and `CUSTOM_GATEWAY_*` single-gateway env overrides; secrets stay in env vars via `apiKeyEnv`).
4. **`AsrSeam` & `SearchSeam`**: capability seams with multi-provider fallback chains for voice transcription (`openai-transcribe` e.g. `gpt-transcribe` / Groq `whisper-large-v3-turbo` / local SenseVoice proxy, and `chat-audio` e.g. `qwen3-asr-flash` / `qwen3-omni-flash` / `gemini-3.8-flash`) and web search (`tavily` / `brave` / `searxng` / `perplexity-agent`).
5. **`EmbeddingSeam` (optional Stage B)**: pluggable `/v1/embeddings` provider with sliding-window circuit breaker (`FallbackEmbeddingRouter`, supporting local Ollama/vLLM `Qwen3-Embedding-0.6B`/`4B` or `BGE-M3`, DashScope `text-embedding-v4`, OpenAI `text-embedding-3-small`, MRL `dimensions`, per-profile `minCosine`, and asymmetric `queryPrefix`/`documentPrefix`). Strictly fail-soft: unconfigured or failing embeddings fall back cleanly to pure local SQLite FTS5 with zero Stage 0.3 latency impact.

A separate trait, **`ToolExecutor`**, is deliberately *not* a provider seam: it is the System 0 sandbox that `LlmSeam::run_tool_loop` must call for every tool, so a provider can be swapped without gaining a way around tier, scope or SSRF checks.

**Non-Pluggable System 0 Base**:
- `ScopeFirewall`, `ScopedMemoryStore`, and `PersonaRegistry` are wired directly by constructor so security and privacy invariants cannot be unloaded or bypassed at runtime;
- The Single-Turn Golden Snapshot evaluator lives in [src/eval/mod.rs](../src/eval/mod.rs), cleanly decoupled from the runtime loop.

---

## 3. Social Harness Security Boundaries (System 0)

1. **Cross-Platform Filesystem-Safe Scope Naming**:
   - Whitelist-validated grammar: `'self'` | `'group/<platform>/<safe_id>'` | `'private/<platform>/<safe_id>'`, where `<safe_id>` permits only `[a-zA-Z0-9_-]{1,64}` — safe on both Windows and POSIX filesystems and immune to cross-platform ID collisions or path traversal.
2. **Bidirectional Information Flow Control (IFC)**:
   - **Read policy**: `group/<p>/<g>` may read ONLY `['self', 'group/<p>/<g>']`; `private/<p>/<u>` may read ONLY `['self', 'private/<p>/<u>']`.
   - **Write policy**: `self/*` is the public broadcast layer read across all scopes. **Neither `group/*` nor `private/*` routine Dreaming may auto-write `self/*`**; writing `self/INDEX.md` requires manual editing or an explicit `OWNER` public-status update. `data/persona/*` is physically read-only to all chat tools and Dreaming.
3. **Channel Privilege Ceiling & Per-Sub-Message Trust Isolation**:
   - Effective privilege: `effective_tier = min(actor_trust_tier, max_tier_of_scope(scope))` (even `OWNER` in public groups is capped at `TRUSTED` read-only capabilities).
   - `EventFrame` preserves every sub-message's independent `(actor_id, trust_tier)` and selects the primary event by `(tier >= Member, addresses_bot, tier)` priority so a trailing `UNKNOWN` bystander can never downgrade an `OWNER` frame or hijack slow-brain delegation.
   - **Decision eligibility**: once a frame's primary speaker is `>= Member`, events below `Member` in the same debounce window are withheld from Stage 1 entirely — they cannot influence `gate_action`, trigger delegation on a trusted speaker's budget, count as a bot mention, or receive the frame's salience. They still reach System 2 through the tier-tagged Zone 3 transcript. A frame whose primary is below `Member` is classified in full, but can never delegate.
   - **Per-actor attribution**: `stance_delta` is applied to the primary speaker only, and System 0 names that speaker in `trusted_meta.primary_actor_id`. In a multi-speaker frame this is still a model judgement about one speaker in shared context, not a deterministic guarantee.
   - Untrusted messages sent to System 2 are wrapped in XML-escaped structured tags `<msg id="e1" uid="qq:123" tier="MEMBER" name="..." reply_to="...">...</msg>` to block nickname spoofing and XML tag breakout; quoted and forwarded blocks are isolated inside `<quote ...>` and `<forwarded ... trust="untrusted">` tags. `SlowWorker` extracts candidate URLs and task goals strictly from `effective_tier >= Member` direct events (never auto-extracting URLs from automatic channel forwards or unaddressed third-party forwards, and never letting forwarded text trigger group `@mentions`).
4. **Anti-SSRF & Unlabeled Bot-to-Bot Loop Backoff**:
   - `ScopeFirewall::assert_url_safe` + `build_pinned_http_client` enforce: `http`/`https` only, zero embedded URL credentials, rejection of trailing-dot FQDNs (`localhost.`), `.no_proxy()` (preventing `HTTP_PROXY` from bypassing IP pinning), disabled HTTP redirects, DNS resolution inside `tokio::select!` timeout+cancel protection, IPv4 non-public filtering (`0.0.0.0/8`, private, loopback, link-local, CGNAT `100.64.0.0/10`, `192.0.0.0/24`, benchmarking `198.18.0.0/15`, TEST-NETs, `>= 240.0.0.0`), and IPv6 strict `2000::/3` global-unicast allowlist (excluding `2002::/16`, `2001::/23`, `2001:db8::/32`, and IPv4-mapped/compatible addresses).
   - Independent of platform `BOT` flags, any single `actor_id` exchanging `>= 4` consecutive actual bot replies in a group without a third speaker triggers exponential backoff (`SingleActorLoopGuard`).

---

## 4. Async Event Pipeline (`0–1 System 1` + `1 System 2` per Fast Turn)

```text
InboundEvent
   │
   ▼
[Stage 0: System 0 Deterministic Preprocessing (<2ms, $0)]
   ├─ 1. ChannelScheduler: deterministic adaptive per-scope Debounce (group 1.5s / 3.2s for short
   │     unpunctuated fragments, DM 1.2s / 2.2s, 4s hard cap from the first message)
   │     with monotonic `generation` tokens + RAII `InFlightGuard` (lock-free tx.send).
   │     Instant `Recall` scrubs still-buffered targets & cancels matching in-flight work.
   ├─ 2. Safe Barge-in: only the same speaker or an explicit bot mention may cancel in-flight;
   │     low-trust users can NEVER cancel an OWNER/TRUSTED reply. A barged frame's events are
   │     carried into the next frame; a frame that has claimed delivery is no longer bargeable.
   ├─ 3. Persist idempotently to SQLite `events` (`jieba-rs` pre-segmentation);
   │     `Recall` executes full cascade tombstone. Check SingleActorLoopGuard.
   └─ 4. Local pre-fetch (<2ms via spawn_blocking): active speaker `people.md` cards +
         intraday highlights (`salience >= 1.0`, `>= MEMBER` messages only) + `events_fts` & `wiki_chunks_fts` +
         `RoomTempo`/`ActorStance` lazy-decayed snapshot + O(1) preloaded scope mask.
   │
   ▼
[Stage 1: DecisionSeam.evaluate Single Batched Call (~8ms–150ms)]
   ├─ Input: trust-partitioned `DecisionContext` (`trusted_meta` incl. `primary_actor_id` +
   │     decision-eligible `untrusted_events` only + `<= 4 MiB verified media`)
   ├─ Batched questions: unified mutually-exclusive `gate_action`
   │     (IGNORE | REACT_EMOJI | REPLY_FAST | DELEGATE_TASK | DELEGATE_ARTIFACT)
   │     + use_memory + is_urgent_or_task + tempo_delta + stance_delta + salience
   │     + (dynamically attached only when media present) inspect_vision
   ├─ Affect modulation: `compute_gate_modulation().gate_bias` applied inversely to `IGNORE`
   │     in Log-Odds space so engagement & delegation actions scale symmetrically.
   └─ Each answer is checked for `AnswerStatus::Ok` independently and otherwise falls back to its
      neutral default (`gate_action` -> IGNORE, deltas -> neutral, `salience` -> 0.1, predicates -> false);
      then advance `RoomTempo`/`ActorStance` & write salience to the decision-eligible events:
      ├─ IGNORE            ─► Done (0 System 2 cost; stance & salience recorded)
      ├─ REACT_EMOJI       ─► Send emoji reaction and finish
      ├─ REPLY_FAST        ─► Stage 2 VoiceFast generation
      ├─ DELEGATE_TASK     ─► System 0 hard gate (TrustTier >= Member + non-empty goal +
      │                       prob/entropy thresholds + per-scope/per-actor budget + RAII `SlowSlotGuard`)
      │                       -> `TaskComplexity` split (0 extra LLM calls via System 0 + Stage 1):
      │                          • `FastTool` (reminders, memory_recall, quick lookup): `LlmTier::FastTools` (<=3 steps, Basic search)
      │                          • `DeepPlan` (multi-URL research, analysis, media tasks): `LlmTier::Strong` (<=12 steps, Advanced search)
      │                       -> produces `{ conclusion, exact_anchors }` persisted as `worker_fold` (`<= TRUSTED`)
      │                       -> reload fresh Zone 3 -> `VoiceFast` (`LlmTier::Fast`) voices naturally
      └─ DELEGATE_ARTIFACT ─► Same hard gate -> always `TaskComplexity::DeepPlan` (`LlmTier::Strong`) delivering
                              runnable code/config directly (exempt from casual-length stripping) and writing
                              compact 1-line `[bot_artifact: ...]` stub to Zone 3 to prevent style/cache pollution
   │
   ▼
[Stage 2: Fast Persona Loop & Outbound Defense]
   ├─ Single fast-model call with 4-Zone KV-Cache layout (full-body cancellation guarded)
   ├─ System 0 outbound sanitizer (<0.5ms): `<think>`/`<thought>` strip, zero-width-resistant
   │  canary & `soul.md` n-gram leak tripwire, `somber` sticker strip, non-ghosting slop prefix
   │  strip, and 0ms post-turn self-drift detector scheduling next-turn Zone 4 `[CORRECTIVE]`
   └─ Atomic single reply with native `reply_to_event_id`
```

### Rich Messaging & Multimodal Ingress (Media, Quotes, Forwards, Edits & Recalls)
Synthesized from production messaging-agent patterns (OpenClaw `BodyForAgent` / `CommandBody` / `UntrustedContext` separation, Hermes partial-quote priority + byte-sniffed media + live-location edit filtering, and NapCat OneBot v11 / Telegram Bot API wire realities):
- **Structured Rich IR (`InboundEvent`, [src/core/types.rs](../src/core/types.rs))**:
  - `AttachmentKind`: `Image | Sticker | Voice | Audio | Video | Animation | File | Link` carrying `file_unique_id`, `file_name`, `file_size`, `duration_secs`, `thumbnail_url`, `summary` (transcript or card title/desc), and `is_animated`.
  - `ReplyContext`: unified quote/reply context with Telegram `quote.text` partial-quote priority, `snippet`, `author_name`/`author_tier`, `is_external`, `unavailable_or_recalled`, and `media` (enabling vision inspection when replying to an earlier photo).
  - `ForwardContext`: unified forward provenance (`origin_label`, `origin_kind`, `is_automatic_forward`, `truncated`, `items`) covering Telegram `forward_origin` + `is_automatic_forward` and QQ NapCat `get_forward_msg`.
- **Always-Visible Zone 3 & Stage 1 Framing**:
  - Pure media, stickers, voice/video/files, share cards, and merged forwards are never dropped by `text_content IS NOT NULL` filters. Both `load_zone3_transcript_turns` and `UntrustedEventSummary` render explicit placeholders (`[图片]`, `[贴纸: 😂]`, `[语音消息 12s，未开启语音转文字]` or `[语音转文字 12s]: ...`, `[视频 18s，仅可见封面]`, `[文件: report.pdf]`, `[分享卡片: ...]`), `<quote ...>`, and `<forwarded ... trust="untrusted">` inside `<msg ...>`.
- **Platform Adapters (Telegram & QQ NapCat OneBot v11)**:
  - **Images & Stickers**: System 0 validates downloaded image bytes via magic-byte sniffing (`JPEG`/`PNG`/`GIF`/`WebP`, handling Tencent CDN `application/octet-stream` safely while rejecting JSON/HTML `rkey` errors), keeping IP-pinned no-redirect Anti-SSRF (`<= 4 MiB`). Telegram routes `document` with `image/*` MIME as `Image`, extends debounce on `media_group_id` albums (up to 4 images/frame), and degrades `.tgs`/`.webm` animated/video stickers to static `thumbnail` + `{emoji, set_name}` rather than feeding unreadable bytes to VLMs. OneBot parses array segments AND CQ-code fallback (with `&amp;` unescaped last), `mface`, `face` summaries, and uses NapCat `get_image` base64 fallback for `>= Member` when CDN URLs are absent or fail.
  - **Voice / Audio**: Telegram `voice`/`audio` and OneBot `record` (via NapCat `get_record(out_format="mp3")`, with strict inbound `file` ID validation) run through the pluggable **`AsrSeam`** fallback chain (`<= 10 MiB`, `<= 300s`, `>= Member` only), supporting both OpenAI-compatible multipart transcription (`gpt-transcribe`, Groq `whisper-large-v3-turbo`, local SenseVoice/FunASR proxy) and multimodal `input_audio` chat models (`qwen3-asr-flash`, `qwen3-omni-flash`, `gemini-3.8-flash` with optional tone tags). Unconfigured or failing ASR always fails soft to an explicit placeholder.
  - **Video / Animation / Files / Share Cards**: Telegram inspects `animation` before `document` (avoiding duplicate attachments), hydrates lightweight static `thumbnail` previews for `video`/`video_note`/`animation`, and silently drops live-location `edited_message` GPS pings. OneBot parses `video`, `file` (plus `group_upload` / `offline_file` notices), and `json`/`xml` ARK share cards (`meta.detail_1` / `meta.news` / `meta.music` / `prompt`).
  - **Quotes & Forwards**: Local SQLite is always consulted first for `reply_to_event_id` (0 RPCs on hits, strict recall suppression); Telegram uses `reply_to_message` / `quote` / `external_reply` (ignoring implicit forum-topic creation replies) and hydrates quoted photos for `>= Member`; OneBot calls `get_msg` on cache miss and expands `forward` via `get_forward_msg` (handling both NapCat flat nodes and wrapped OB11 nodes, capped at depth `<= 2`, items `<= 20`, total chars `<= 3,000`, with cycle detection).
- **Vision Routing on Non-Vision Stage 1 Providers**: when Stage 1 supports vision, calibrated `inspect_vision` gates `LlmTier::Vision`. When Stage 1 is text-only (`Degraded` or `System0Rules`), addressed turns (`DM` or `mentions_bot`/`reply_to_bot`) from `>= Member` carrying verified image/quoted-image/video-thumbnail media route directly to `LlmTier::Vision` (with automatic text-only `LlmTier::Fast` fallback); unaddressed ambient group images remain Fail-Closed.
- **Recall & Provenance Boundaries**:
  - Local `recalled_at IS NOT NULL` overrides adapter `reply_to_message` / `get_msg` to `[原消息已撤回或不可用]`, and the bounded in-memory `RecentMediaCache` (used when quoting recent images) is scrubbed on `Recall`.
  - Detached `SlowWorker` tasks track every contributing burst `source_event_ids` (in `active_slow_cancels` and `worker_tasks.source_event_ids_json`), so recalling *any* message in a multi-message burst cancels and redacts the slow task.
  - Forwarded messages (`is_forwarded = true`, including Telegram `is_automatic_forward`) can never back a `[fact]` in ANY memory file (`INDEX.md`, `lore.md`, `timeline.md`, `people.md`) — demoted to `[claim]` by Dreaming and rejected by `ScopedMemoryStore`.

### Burst Handling (Type-Enter-Type-Enter Speakers)
A speaker who sends one thought as several messages must be read as one turn and answered once:
- **Inside the debounce window**: every message restarts the scope's timer (extended for short fragments without terminal punctuation), so the burst becomes one `EventFrame`. The 4s hard cap bounds the wait.
- **Continuation after the frame was dispatched**: a same-speaker follow-up (or another speaker's bot mention, subject to the trust rule) cancels the in-flight generation rather than letting a half-finished thought be answered. The cancelled frame's events are **carried into the next frame**, ahead of the follow-up, so Stage 1 judges the whole thought — including an `@mention` that only the first fragment carried. Without this the cancelled request was simply lost. Re-persisting carried events is idempotent (`INSERT OR IGNORE` on `(scope, event_id)`), a message recalled in the meantime is removed from the carry set, and at most the 32 most recent events are carried.
- **Barge-in vs. delivery is one atomic choice**: before handing a reply to the adapter the runtime calls `ScheduledFrame::try_begin_delivery`. Either the barge-in won (the reply is dropped and the events carried) or delivery won (the frame is no longer cancelled or carried, and the follow-up becomes the next turn). The same events are therefore never answered twice.
- **Recall inside a burst**: recalling one message of a frame whose reply is still generating cancels that reply, as before. The frame's other messages were not recalled, and no new message will arrive to trigger a turn for them, so the scheduler re-queues the survivors itself (after the recall frame, so the tombstone lands first). The recalled message is removed from every carry and re-queue set.

Limits of this design:
- A follow-up that arrives after the reply was delivered is a new turn judged on its own; in a group, an unaddressed continuation may be ignored.
- The debounce buffer is per scope, not per speaker: in a busy group other people's messages join the same frame and restart the timer, up to the hard cap.
- If a frame is barged after Stage 1 already advanced `RoomTempo` / `ActorStance`, the merged frame advances them again, so a carried burst can move affect one level further than a single turn would.

### Load & Backpressure
- **One frame per chat at a time**: while a chat's frame is in flight, further messages for that chat accumulate in its debounce buffer and become the next frame. Concurrency therefore scales with the number of active chats, not with message volume.
- **Global pipeline slots**: at most `max_concurrent_frames` frames (default 16, `MAX_CONCURRENT_FRAMES`) run the pipeline at once across all chats. The rest wait while still registered as in-flight, so their chats keep buffering and barge-in keeps working. A burst across many chats becomes latency (`queued_ms` in the `turn_delivered` log, with a warning past 1 s) instead of a stampede of provider calls. Recall frames never wait, and slow-brain work releases its slot and is bounded separately by its own semaphore and budgets.
- **Bounded decision context**: every message is persisted and stays visible in the Zone 3 transcript, but Stage 1 and the slow-brain goal are built from at most the 24 most recent decision-eligible messages of a frame, plus the primary message wherever it sits. A flood that piles up behind an in-flight reply cannot turn into one unbounded classifier call.
- **Not bounded**: the scheduler-to-runtime channel is still unbounded. Its depth is limited in practice to one frame per active chat plus recalls, but nothing limits the number of chats, so many strangers opening DMs at once is rate-limited only by the pipeline slots.

### Cross-Provider System 1 Calibration & Circuit Breaker
- **Three-Layer Calibration**: local `LlmAsJevProvider` runs questions concurrently via `JoinSet` with single-character option IDs (`1..9, A..Z`), `disable_thinking` (auto-retrying once on strict HTTP 400 without `chat_template_kwargs`), `request_temperature = 1.0`, linear-sum-first $P_{\text{opt}}^{1/T}$ scaling, and `max_unassigned_mass` anomaly detection; per-provider/per-question Platt Scaling maps heterogeneous backends (`gpt-6-luna` / `jev` / `qwen3-4b`) onto unified thresholds; `gate_bias` applies inversely to `IGNORE` in Log-Odds space.
- **Isolated High-Sensitivity Outbound Review**: if an optional outbound `DecisionSeam` check is triggered on sensitive cross-trust turns, pass only the isolated `candidate_draft` and sanitized intent — never raw untrusted group input (defends against *Nudge-the-Judge*).
- **Circuit Breaker & Fail-Closed Fallback**: sliding-window failure ratio (`CircuitBreakerConfig`) trips ONLY on failures (`!ok`) and resets on recovery; missing, `Refused`, or `Degraded` `gate_action` triggers fallback down the chain to 0ms in-process `decision-system0-rules` (responds only to DMs, `@Bot`, or direct replies to Bot; Fail-Closed on slow brain and vision).

---

## 5. Zero-Split-Brain Layered Memory & Offline Dreaming

- **SQLite `events.db` ([docs/schemas/events.sql](schemas/events.sql))**: sole owner of immutable event streams and mechanical state (`room_tempo`, `actor_stance`, `worker_tasks`, `loop_guard_state`, `persona_drift_state`, `gate_decisions`, `dream_cursors`, `dream_runs`, `eval_runs`, group-only `sticker_bank`). The in-memory System 0 guards are caches of it: `SingleActorLoopGuard` and the persona drift counters are written through to their tables, and `SlowBrainBudgetGuard` is rebuilt from `worker_tasks` start times, all reloaded by `SocialEngine::restore_guard_state` at startup so a restart cannot clear a backoff or a budget; `wiki_blobs`, `wiki_snapshots`, `wiki_chunks`, `wiki_chunks_fts`, and `memory_embeddings` (zero-plaintext per-vector symmetric `i8` BLOBs) are 100% rebuildable read-only projections of disk Markdown.
- **Disk Scoped Markdown (`data/memory/`)**: sole owner of distilled long-term memory, strictly capped at `<= 3` files per scope:
  - `INDEX.md` (`<= 2,400` chars post-pin-reassembly, Zone 2 pre-injected);
  - `lore.md` (groups: `## Active Lore` + `## Retired Lore`) or `timeline.md` (DMs: `## Active State` + `## Chronology`);
  - `people.md` (groups): System 0 exclusively owns `## @<actor_id>` headers and zero-trust UUID-placeholder `<!-- pin -->` reassembly (fixed-point stripping of any forged pin markers), sanitizes nicknames/text to fixed point before Dreaming, applies $O(k \le 15)$ incremental JSON patches with Windows-safe atomic `rename` retries, and archives non-pinned member cards after 90 days of inactivity (measured by `MAX(ts)` across all messages, not only high-salience events).
- **Inline Provenance & Poisoning Quarantine**: entries carry `[fact | claim | opinion | ev:seq]`; `extract_ev_refs` enforces leading word boundaries (`dev:1` never matches `ev:1`); newly added/modified `[fact]` lines MUST cite valid non-recalled `event_type = 'message'` events with `trust_tier >= MEMBER` (blocking `UNKNOWN`, `BOT`, and `bot_reply` laundering while preserving pre-existing verbatim human lines); MINJA/MemoryGraft persona-override directives are stripped line-by-line during Dreaming and hard-blocked in `ScopedMemoryStore`.
- **Intraday Explicit Memory & Reminders**: explicit "remember..." utterances from `>= MEMBER` speakers score `salience = 1.0`, surface immediately in Zone 4 via `seq > last_dreamed_seq` (the read path filters on stored `trust_tier`, so a high score on a lower-tier message is never promoted into the prompt), and auto-retire once Dreaming advances the cursor; timed reminders persist in `worker_tasks(run_at)` with startup crash recovery (`recover_stuck_worker_tasks`).
  - *What the provenance check does and does not prove*: it verifies that each cited `ev:<seq>` exists in this scope, is an unrecalled `message`, and (for `[fact]`) was sent at `>= MEMBER`. On `people.md` it additionally enforces **subject-bound facts**: a new or modified `[fact]` under `## @<actor_id>` must cite only direct (non-forwarded) messages written by that same `actor_id`. What anyone else says about a person — or third-party text that the person merely forwarded — is at most a `claim`, so gossip, teasing, forwarded quotes, or a deliberate smear cannot harden into fact. Dreaming demotes such lines to `[claim]` before writing (so one over-confident line does not abort the batch) and `ScopedMemoryStore` rejects them from any other writer. The check still does **not** verify that a cited message actually supports the line; that remains the Dreaming model's judgement.
- **What Gets Remembered (Selection)**: Dreaming consolidates only neighborhoods anchored on events scored `salience >= 0.5`. That score is produced online by the Stage 1 classifier from a single frame (keyword rules on the System 0 fallback), and nothing revisits conversation that was not flagged. Unflagged messages stay searchable through `events_fts` but are never distilled.
- **Retrieval (Stage A Hardened FTS5 + Optional Stage B SQLite Hybrid RRF)**:
  - **File-aware chunking**: `people.md` keeps each `## @<actor_id>` card whole (preserving `- 称呼:` nickname-to-fact binding; oversized manual cards >600 chars prepend `- 称呼:` onto each sub-chunk), while `lore.md`, `timeline.md`, and `INDEX.md` split per top-level bullet/paragraph/atomic `<!-- pin -->` block under `## Heading` (skipping `>` template notes and `（暂无）` placeholders) and tag each chunk with a stable `chunk_hash` and `section_prior` (`1.15` pinned / `Active Lore` / `Active State`, `1.05` `people.md`, `0.82` `Retired Lore` / `Chronology`).
  - **Caller-aware deduplication (`RecallFilter`)**: `Zone4Prompt` excludes `INDEX.md` (already in Zone 2), active speaker `people.md` cards (already in Zone 4), the entire Zone 3 visible window (eliminating Stage 0.1→0.3 self-recall echo), and intraday highlights; `StandaloneTool` (`SlowWorker::memory_recall`, which does not receive Zone 2/3) keeps `INDEX.md`, `people.md`, and recent events while excluding only `source_event_ids`.
  - **Prioritized stopword-filtered queries & recency**: FTS5 queries strip `@mentions` and EN/ZH filler stopwords, deduplicate up to 24 terms prioritizing current-frame content words → speaker names → conditional 2–3 turn recent context (only on brief `<12`-char or anaphoric continuations), and apply a narrow event recency prior `[0.85, 1.00]` (`14d` decay). Stage 1 never receives FTS5 `has_pre_recalled` (preventing negative anchoring of `use_memory` on semantic paraphrases), and degraded `use_memory` / `System0Rules` fall back to bilingual memory-intent rules.
  - **Optional Stage B Hybrid `wiki_chunks` Vectors (Zero External DB, Zero C-Extensions)**: When `roles.embedding` (or `EMBEDDING_*` env) is configured, a zero-lock background `EmbeddingIndexer` ([src/memory/embedding.rs](../src/memory/embedding.rs)) embeds only distilled `wiki_chunks` (stripping `[fact|claim|opinion|ev:...]` metadata from embed input only) into per-vector symmetric `i8` BLOBs (`512d = 512 B`, zero SQLite 4KB overflow pages, `<0.05%` cosine error) using a CAS `WHERE EXISTS` guard so in-flight Recalls/Edits can never resurrect stale vectors; `record_snapshot_and_chunks_in_tx` runs same-transaction diff GC so unchanged entries keep their vectors at 0 cost while recalled/edited/forgotten entries are deleted atomically. Stage 0.3 remains `<2ms` pure FTS5; online Query Embedding (`280ms` cap, concurrent with Zone 3 load) runs strictly on live `ReplyFast && use_memory` (never `Ignore` / `DelegateArtifact` / `as_of_seq` replays) and `SlowWorker::memory_recall`, fusing FTS5 BM25 + `minCosine`-gated pure-Rust cosine scan via Gated RRF + `section_prior` (`events` vectorization is intentionally deferred to keep storage bounded).
- **Forgetting (supervised)**: `INDEX.md` and `lore.md` / `timeline.md` are rewritten whole by the Dreaming model on each run, so every rewrite is checked for what it would erase. An existing bullet entry counts as forgotten when it survives verbatim in neither file afterwards; moving it unchanged into `## Retired Lore` / `## Chronology` is retiring, not forgetting, and the Dreaming prompt asks for exactly that. A rewrite may forget at most 3 entries or 30% of the file's existing entries, whichever is larger; beyond that it is rejected as a faulty rewrite, the files stay untouched and the cursor does not advance. Accepted rewrites report how many entries they forgot (`forgotten_entries`), human `<!-- pin -->` blocks never count, and every prior version stays in `wiki_snapshots`.
- **Chronological Multi-Page Neighborhood Sampling, CAS Locking, Disk Sync & Cascade Recall**:
  - `sample_dreaming_neighborhoods` paginates chronologically (`ORDER BY seq ASC LIMIT 12`, up to 4 pages per scope per run), fetching bounded same-scope `[anchor-3, anchor+5]` neighborhoods via indexed queries and advancing the cursor strictly to the processed anchor watermark.
  - Whole-scope preflight CAS checks use explicit `CasExpectation::{Unchecked, ExpectAbsent, ExpectSha}` (catching concurrent human file creation) under a strict lock-order DAG (`disk_io_lock -> {conn, mtime_cache}`).
  - `sync_disk_wiki` detects offline/manual edits via `mtime` + SHA-256 and rebuilds `wiki_chunks_fts`; historical `as_of_seq` reads & recalls query `wiki_snapshots JOIN wiki_blobs WHERE redacted_at IS NULL` with zero future leakage.
  - `tombstone_recall` atomically wipes `events` (firing `BEFORE UPDATE` FTS5 `'delete'`), `actor_stance` snippets, referencing `worker_fold` & `worker_tasks`, citing `.md` lines (exact `ev:<seq>` match), and redacts `wiki_blobs`.

---

## 6. Deterministic Discrete Affective State Machine (`RoomTempo + ActorStance`)

Implemented in [src/emotion/state_machine.rs](../src/emotion/state_machine.rs):
- **`RoomTempo`** (`lively | warm | neutral | somber | quiet` — intentionally no `annoyed`) tracks room atmosphere; **`ActorStance`** (`warm | playful | neutral | somber | guarded | annoyed` + enum `reason` + `<= 24`-char trigger snippet) tracks per-speaker directed stance keyed by immutable `actor_id` and gated by `primary_tier`.
- `somber` applies positive gate bias (never ghosting grieving users) while physically suppressing `<sticker>` tags.
- Opposite-polarity transitions apply inertia damping (at most 1 level ablated per event).
- Pure `(ts, seq)` dual-clock lazy decay (group: `max(30m, 25 turns)`, DM: `6h`) with zero background timers.
- Speaking fatigue (`> 2` bot replies within 3 minutes) penalizes self-reinforcing chatter; high hostility from non-`OWNER` revokes urgent/mention bypass.

---

## 7. Read-Only Persona Layer, KV-Cache Layout & Single-Turn Golden Snapshots

- **Read-Only Persona Registry (`data/persona/`, [src/persona/mod.rs](../src/persona/mod.rs))**: physically isolated from `data/memory/` with zero write access for Dreaming or chat tools (eliminating self-editing drift and online group-slang poisoning); deterministically pre-compiles Zone 1 per surface (`GroupChat` / `DirectChat`) at startup with SHA-256 fingerprints (never randomly shuffling examples per turn).
  - `persona.json`: surface identity, char budgets, and System 0 voice policy (`stripThoughtTags`, `casualMaxChars`, `reinforceEveryNTurns`, `soulLeakNgramChars`, EN/ZH slop & OOC lists);
  - `protocol.md` + `soul.md` + `styles/{group_chat,direct_chat}.md` + `few_shots.md`: instruction priority hierarchy, dual-voice boundary, conditional CAPS behavioral rules, evidence-gated anti-sycophancy policy, and 3–5 contrastive (`BAD_ASSISTANT` vs. `IN_CHARACTER`) exemplars;
  - `masks/<kind>__<platform>__<id>.md`: optional per-scope social masks preloaded into memory for O(1) Zone 2 injection (never mutating Zone 1);
  - `reinforce.md`: Depth-0 tail anchor injected into Zone 4 every $N$ turns or whenever the 0ms post-turn self-drift detector emits a targeted 1-line `[CORRECTIVE]` rule (countering 8–25 turn persona decay with zero Zone 1–3 KV-Cache invalidation).
- **4-Zone KV-Cache Prompt Layout**:
  - **Zone 1 (Immutable Static Prefix, `>= 1024` tokens)**: deterministically pre-compiled `protocol.md` + `soul.md` + surface `style.md` + contrastive `few_shots.md`.
  - **Zone 2 (Hourly-Stable Context)**: `self/INDEX.md` + current scope `INDEX.md` + optional preloaded scope social mask.
  - **Zone 3 (Chunked Step-Window Transcript)**: grows append-only from 21 to 60 events and rolls forward in fixed steps (`step = 40`) beyond 60 events (never going blind while preserving 40-event prefix cache stability); consecutive same-role turns are merged for cross-provider Anthropic compatibility; `worker_fold` conclusions persist in-stream while code artifacts leave only 1-line `[bot_artifact: ...]` placeholders.
  - **Zone 4 (Volatile Tail XML, non-`system` role)**: 15-minute coarse timestamp + up to 3 non-neutral speaker affect summaries + active speaker `people.md` cards + intraday highlights + on-demand Recall Top-3 + Depth-0 `[VOICE_ANCHOR]` / `[CORRECTIVE]`.
- **Single-Turn Golden Snapshot Evals ([src/eval/mod.rs](../src/eval/mod.rs))**: replays fixed historical snapshots (`persist_events = false`, strictly side-effect-free). What a run proves depends on what sits behind `LlmSeam`, and the run prints which:
  - **Harness run (default, and what CI runs; System 2 is `MockFastLlm`)**: deterministic. Asserts gate routing, and — on the *assembled prompt itself*, via a recording `LlmSeam` wrapper — that another scope's secret, a recalled message and pre-edit text never enter any zone. A secret that is never in the prompt cannot leak whatever the model is. Output checks (sanitizer, leak tripwire, drift detector) exercise plumbing only here; a scripted mock says nothing about slop, OOC disclaimers or hijack resistance.
  - **Live run (`LLM_API_KEY` / `ANTHROPIC_API_KEY` set)**: the same snapshots against the real model. Because chat temperature is not deterministic, each snapshot is sampled `EVAL_LIVE_REPEATS` times (default 3) and must pass every sample. This is the only mode that supports claims about model behaviour.
- **Production-Path Retrieval Eval (`recall@3`, [src/eval/retrieval.rs](../src/eval/retrieval.rs))**: runs alongside Golden Snapshots in `cargo run -- eval` directly against `ScopedMemoryStore::recall_with_options` (not snapshot replay), reporting Stage A (pure FTS5) vs Stage B (Hybrid `i8` Cosine RRF via deterministic fixture embeddings) across 5 labelled categories (`exact_slang`, `paraphrase_semantic`, `updates_and_recency`, `recall_hygiene`, `scope_isolation_and_noise`).
  - **Still not covered by offline evals**: single-turn snapshots still cannot measure multi-turn persona drift or real group dynamics, and replays never exercise rate guards (covered by unit tests instead).
- **Gate Measurement on Real Traffic ([src/eval/gate.rs](../src/eval/gate.rs))**: snapshots cannot say whether the gate speaks at the right moments in a real room, so every classified frame — live or shadow — is logged to `gate_decisions` (classifier choice, final action after System 0, probabilities before calibration, provider, latency).
  - **Shadow mode** (`serve <platform> --shadow` or `JUST_MARTIN_SHADOW=1`): the runtime runs Stage 0 and Stage 1 and logs the decision, then stops. Nothing is generated, sent, delegated or reminded. This lets the gate be measured in a chat before the bot is allowed to speak there. Because the bot never replies, reply fatigue, loop backoff and reply-to-bot signals are not exercised in shadow data.
  - **Labelling**: `gate-export <file> [per_group]` draws a random unlabelled sample, separately from frames the bot responded to and frames it ignored (responding is rare, so one mixed sample would contain almost no positives). A human sets each `label` to `respond` or `silent`; `gate-import <file>` stores them. The log holds event ids only and the export reads text from `events` at export time, so a recalled message disappears from every later export.
  - **`gate-report`** prints respond rate, action distribution, System 0 overrides, per-provider degradation, decision latency, and — once labelled — precision (bot responded, human agrees), miss rate (bot silent, human wanted a reply) and an estimated recall that scales each sampled group back to its true size.

---

## 8. Threat Model, Non-Goals & Known Limits

**In scope (attacks the design is meant to withstand)**. Scope isolation, recall scrubbing, SSRF filtering, slow-brain budgets and loop backoff are enforced deterministically in System 0. Resistance to persona hijack and prompt extraction additionally depends on the model and is only measured by a live eval run (§7):
- A group member or stranger trying to read another scope's memory, a recalled message, or the persona source.
- Prompt injection through message text, nicknames, fetched web pages, or images, aimed at changing persona, exfiltrating memory, or writing false `[fact]` lines.
- Low-trust users steering a frame that also contains a trusted speaker (gate, delegation, salience, stance).
- SSRF through user-supplied URLs and image attachments.
- Cost exhaustion through slow-brain delegation, and bot-to-bot reply loops.

**Out of scope**:
- A compromised host, database file, or model provider.
- A malicious `OWNER`, or anyone able to edit `data/persona/` or `data/memory/` on disk.
- Platform-level abuse the adapter cannot see (account takeover, forged platform events).
- Member self-service over memory. By decision, group members cannot view, edit or delete what the bot remembers about them, and there are no commands for it. Memory is controlled by the operator, who can edit `data/memory/` directly (picked up by `sync_disk_wiki`). Two existing mechanisms still remove a member's data without any command: recalling their own message on the platform erases it and every memory line citing it (§5), and a card with no activity for 90 days is removed from `people.md`.

**Known limits**:
- Latency is a target; only Stage 1 decision latency is evaluated (§0.1).
- `stance_delta` attribution in multi-speaker frames is a model judgement (§3.3).
- The gate can now be measured (§7), but no real-traffic data has been collected or labelled yet, so its quality is still unknown. Beyond the gate, no mechanism here has an ablation behind it. Platt calibration, the affect state machine, the drift detector and periodic `[VOICE_ANCHOR]` re-injection are implemented and unit-tested for *mechanics*; whether each one measurably improves conversation quality is unverified, and the calibration constants are supplied by config with no fitting procedure in this repository.
- Memory (§5): selection still depends on the gate's online salience score (unflagged-window sampling pending); `[fact]` provenance checks who said something but not that the cited message supports the line; Stage B vector indexing covers distilled `wiki_chunks` only (`events` vectorization deferred); and a Dreaming write rejected by any guardrail (forgetting budget, `INDEX.md` size, invalid citation) leaves that scope retrying the same events every run until the model produces an acceptable patch, with nothing but a logged scope error to show for it. Per-scope isolation also means the bot does not recognise the same person across two chats — a deliberate privacy choice, not an oversight.
- One SQLite connection behind a mutex serialises all storage work. Adequate for one bot at chat volume; it is the first thing to revisit under load.
- **Multimodal & platform coverage limits**:
  - Telegram Bot API does not emit message-deletion events, so recall tombstones only trigger automatically on platforms that push recall notices (such as QQ OneBot v11 `group_recall` / `friend_recall`).
  - Images are capped at `<= 4 MiB` raw bytes with magic-byte verification rather than decoded and downscaled to `<= 512px` in-process (keeping the Rust binary free of heavy image/ffmpeg codec stacks).
  - Voice transcription requires at least one configured `AsrSeam` provider (via `roles.asr` in `config/model-quirks.json` or `STT_API_ENDPOINT` / `MODEL_ASR`); without it, voice messages degrade to duration-tagged placeholders rather than silent drops. Videos expose lightweight cover thumbnails (where provided by Telegram) and placeholders rather than full video decoding.

---

## 9. Roadmap

- **V0 / V0.5 (Completed Core Harness)**: Rust project scaffold, `ScopeFirewall` + Anti-SSRF + `ChannelScheduler`, zero-split-brain `ScopedMemoryStore` + offline `DreamingRunner`, multi-provider `DecisionRouter` (`OpenAI Decisions` / `Jev` / concurrent `LLM-as-Jev` / `System0Rules`), `RoomTempo + ActorStance`, dual-track `VoiceFast` + `SlowWorker`, read-only `PersonaRegistry`, `LocalSimAdapter` CLI, and Single-Turn Golden Snapshot evals.
- **V1 (Completed Production Runtime & Capabilities)**:
  - Unified `AgentRuntime` daemon ([src/runtime/mod.rs](../src/runtime/mod.rs)) wiring `AdapterSeam` + `ChannelScheduler` + truly decoupled async `SlowWorker` (with recall cancellation) + periodic reminder poller + offline `DreamingRunner` scheduler;
  - Production platform adapters: **Telegram** (`getUpdates` long-polling + sendMessage/reactions/typing, [src/adapters/telegram.rs](../src/adapters/telegram.rs)) and **QQ NapCat OneBot v11** (forward WebSocket + HTTP actions + recall/poke/CQ/segment parsing, [src/adapters/onebot_v11.rs](../src/adapters/onebot_v11.rs));
  - Multi-step sandboxed `run_tool_loop` (`web_read` / `web_search` / `memory_recall` / `schedule_reminder`, [src/skills/mod.rs](../src/skills/mod.rs)), native `AnthropicCompatibleLlm` with Zone 1–3 `cache_control` breakpoints + `TieredLlmRouter` ([src/cognition/anthropic.rs](../src/cognition/anthropic.rs)), end-to-end `inspect_vision -> LlmTier::Vision` path, read-time dual-clock affect decay, historical `wiki_blobs` recall redaction, in-place `Edit` sync, resilient `LlmAsJevProvider` partial auxiliary degradation, and 10-scenario Golden Snapshot evals with `eval_runs` persistence + `cached_tokens` telemetry.
- **V1.x (Measurement, next)**: run shadow mode in a real group, label at least 30 decisions per group, and fit the `gate.action` Platt constants from the logged pre-calibration probabilities instead of taking them from config. Note for the fit: on a `Choice` question the current calibration applies the same `(a, b)` to every option and then renormalises, so `b` moves all options together: it flattens or sharpens the whole distribution rather than shifting it toward speaking or silence. A fitted speak-versus-silent offset therefore belongs in the gate bias (log-odds on `IGNORE`), not in `b`.
- **V1.x (Memory Hardening, in priority order)**:
  1. ~~Subject-bound facts~~ — shipped (§5).
  2. **Selection that does not rest on one call**: Dreaming additionally samples a low rate of unflagged windows per scope per run, so a missed or degraded salience score cannot permanently hide something worth keeping.
  3. ~~A retrieval test set~~ — shipped (`src/eval/retrieval.rs`, production `recall@3` across 5 categories, run inside `cargo run -- eval`).
  4. ~~Better queries, file-aware chunking & optional wiki-chunk hybrid embeddings~~ — shipped (§5: whole-card `people.md` + per-entry `lore`/`timeline`/`INDEX` chunking, 24-term stopword-filtered + conditional context queries, `RecallFilter`, `section_prior` + event recency prior, optional `EmbeddingSeam` + per-vector `i8` SQLite Gated RRF with `minCosine` floor; no graph store).
  5. ~~Supervised forgetting~~ — shipped (§5).
  6. **Unstick rejected scopes**: after repeated guardrail rejections for the same page, fall back to applying only the parts of the patch that pass, instead of retrying forever.
- **V2 (Ecosystem & Multimodal)**: dynamic MCP tool/plugin extensions, group-scoped meme/sticker engine (local NSFW/QR/face safety checks + pHash Hamming deduplication + 200-sticker per-group LRU cap), and controlled low-frequency proactive engagement.
