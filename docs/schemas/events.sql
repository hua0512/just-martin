-- Just-Martin SQLite Schema (V0 Baseline)
-- Requires SQLite 3.38+ with FTS5 enabled.
--
-- Ownership Invariants:
--   1. `events` (+ mechanical state tables) are SQLite-owned Single Source of Truth.
--   2. Distilled long-term memory lives ONLY in Scoped Markdown files on disk (`data/memory/`).
--   3. `wiki_blobs`, `wiki_snapshots`, `wiki_chunks`, and `wiki_chunks_fts` are 100% READ-ONLY
--      derived projections of disk Markdown (rebuildable at any time).

PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;

-- ============================================================================
-- 1. Append-Only Event Log (Raw Transcripts + Intraday Salience + Recall Tombstone)
-- ============================================================================
CREATE TABLE IF NOT EXISTS events (
  seq            INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id       TEXT NOT NULL,
  ts             INTEGER NOT NULL,                 -- Unix epoch ms
  platform       TEXT NOT NULL,                    -- 'local-sim' | 'qq' | 'telegram' | 'discord'
  scope          TEXT NOT NULL CHECK (
                   scope = 'self'
                   OR scope LIKE 'group/%/%'
                   OR scope LIKE 'private/%/%'
                 ),                                -- Filesystem-safe & cross-platform unique
  channel_id     TEXT NOT NULL,
  actor_id       TEXT NOT NULL,
  actor_name     TEXT,
  trust_tier     TEXT NOT NULL CHECK (trust_tier IN ('OWNER','TRUSTED','MEMBER','UNKNOWN','BOT')),
  event_type     TEXT NOT NULL,                    -- 'message'|'edit'|'recall'|'reaction'|'bot_reply'|'decision'|'emotion_delta'|'compaction'|'worker_fold'|'wiki_manual_edit'|'system'
  reply_to_id    TEXT,
  text_content   TEXT,                             -- Wiped to NULL on recall tombstone
  text_segmented TEXT,                             -- Pre-segmented via jieba-rs for CJK FTS5
  payload_json   TEXT NOT NULL DEFAULT '{}',       -- Structured metadata, attachments, DecisionSeam outputs
  salience       REAL NOT NULL DEFAULT 0.1,        -- Orthogonal salience: 0.1 | 0.5 | 0.9 | 1.0 (explicit remember)
  recalled_at    INTEGER,                          -- Non-NULL when tombstoned by recall
  UNIQUE(scope, event_id)
);

-- Pre-insert recall tombstones so a Recall arriving ahead of Stage 0.1 `append_inbound_event`
-- still tombstones the racing message atomically without losing recall authorization checks.
CREATE TABLE IF NOT EXISTS recall_tombstones (
  scope          TEXT NOT NULL,
  event_id       TEXT NOT NULL,
  requester_id   TEXT NOT NULL,
  requester_tier TEXT NOT NULL CHECK (requester_tier IN ('OWNER','TRUSTED','MEMBER','UNKNOWN','BOT')),
  recalled_at    INTEGER NOT NULL,
  PRIMARY KEY (scope, event_id, requester_id)
);

CREATE INDEX IF NOT EXISTS idx_events_scope_seq      ON events(scope, seq);
CREATE INDEX IF NOT EXISTS idx_events_scope_ts       ON events(scope, ts);
CREATE INDEX IF NOT EXISTS idx_events_scope_salience ON events(scope, salience, seq) WHERE recalled_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_events_actor_ts       ON events(actor_id, ts);

-- External-content FTS5 over segmented user messages ONLY
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
  text_segmented,
  scope UNINDEXED,
  content='events',
  content_rowid='seq',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_events_ai AFTER INSERT ON events
WHEN NEW.event_type = 'message'
  AND NEW.recalled_at IS NULL
  AND NEW.text_segmented IS NOT NULL
  AND NEW.text_segmented != ''
BEGIN
  INSERT INTO events_fts(rowid, text_segmented, scope)
  VALUES (NEW.seq, NEW.text_segmented, NEW.scope);
END;

-- External-content FTS5 requires 'delete' with OLD values BEFORE mutating/clearing text_segmented
CREATE TRIGGER IF NOT EXISTS trg_events_bu BEFORE UPDATE OF text_segmented, recalled_at ON events
WHEN OLD.event_type = 'message'
  AND OLD.recalled_at IS NULL
  AND OLD.text_segmented IS NOT NULL
  AND OLD.text_segmented != ''
BEGIN
  INSERT INTO events_fts(events_fts, rowid, text_segmented, scope)
  VALUES ('delete', OLD.seq, OLD.text_segmented, OLD.scope);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_au AFTER UPDATE OF text_segmented, recalled_at ON events
WHEN NEW.event_type = 'message'
  AND NEW.recalled_at IS NULL
  AND NEW.text_segmented IS NOT NULL
  AND NEW.text_segmented != ''
BEGIN
  INSERT INTO events_fts(rowid, text_segmented, scope)
  VALUES (NEW.seq, NEW.text_segmented, NEW.scope);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_bd BEFORE DELETE ON events
WHEN OLD.event_type = 'message'
  AND OLD.recalled_at IS NULL
  AND OLD.text_segmented IS NOT NULL
  AND OLD.text_segmented != ''
BEGIN
  INSERT INTO events_fts(events_fts, rowid, text_segmented, scope)
  VALUES ('delete', OLD.seq, OLD.text_segmented, OLD.scope);
END;

-- ============================================================================
-- 2. Read-Only Derived Projections of Disk Scoped Markdown Wiki
-- ============================================================================
CREATE TABLE IF NOT EXISTS wiki_blobs (
  sha256         TEXT PRIMARY KEY,
  content        TEXT NOT NULL,
  redacted_at    INTEGER
);

CREATE TABLE IF NOT EXISTS wiki_snapshots (
  scope          TEXT NOT NULL,
  filename       TEXT NOT NULL CHECK (filename IN ('INDEX.md', 'lore.md', 'timeline.md', 'people.md')),
  at_seq         INTEGER NOT NULL DEFAULT 0 CHECK (at_seq >= 0), -- 0 allowed for bootstrap 'init' before first event
  sha256         TEXT NOT NULL REFERENCES wiki_blobs(sha256),
  author         TEXT NOT NULL CHECK (author IN ('dreaming', 'human', 'recall_scrub', 'init')),
  created_at     INTEGER NOT NULL,
  PRIMARY KEY (scope, filename, at_seq)
);

CREATE INDEX IF NOT EXISTS idx_wiki_snapshots_lookup ON wiki_snapshots(scope, filename, at_seq DESC);

CREATE TABLE IF NOT EXISTS wiki_chunks (
  chunk_id       INTEGER PRIMARY KEY AUTOINCREMENT,
  scope          TEXT NOT NULL,
  filename       TEXT NOT NULL,
  heading        TEXT NOT NULL,
  raw_excerpt    TEXT NOT NULL,
  text_segmented TEXT NOT NULL,
  source_sha256  TEXT NOT NULL,
  chunk_hash     TEXT NOT NULL DEFAULT '',
  section_prior  REAL NOT NULL DEFAULT 1.0
);

CREATE INDEX IF NOT EXISTS idx_wiki_chunks_scope_file ON wiki_chunks(scope, filename);
CREATE INDEX IF NOT EXISTS idx_wiki_chunks_scope_hash ON wiki_chunks(scope, chunk_hash);

-- 100% rebuildable, zero-plaintext derived vector projection for optional Stage B hybrid recall.
-- Keyed by `(scope, source_kind, source_key)` (for wiki: `source_key = chunk_hash`), so unchanged
-- entries keep their vectors across Dreaming rewrites while recalled/edited/forgotten entries are
-- deleted atomically in the same SQLite transaction.
CREATE TABLE IF NOT EXISTS memory_embeddings (
  scope             TEXT NOT NULL,
  source_kind       TEXT NOT NULL CHECK (source_kind IN ('wiki', 'event', 'sticker', 'mcp_tool', 'knowledge', 'fact')),
  source_key        TEXT NOT NULL,
  source_sha256     TEXT NOT NULL,
  model_fingerprint TEXT NOT NULL,
  dims              INTEGER NOT NULL CHECK (dims BETWEEN 64 AND 1536),
  vec_i8            BLOB NOT NULL,
  updated_at        INTEGER NOT NULL,
  PRIMARY KEY (scope, source_kind, source_key)
);

CREATE INDEX IF NOT EXISTS idx_mem_emb_scope_model
  ON memory_embeddings(scope, source_kind, model_fingerprint);

CREATE VIRTUAL TABLE IF NOT EXISTS wiki_chunks_fts USING fts5(
  heading,
  text_segmented,
  scope UNINDEXED,
  filename UNINDEXED,
  content='wiki_chunks',
  content_rowid='chunk_id',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_wiki_chunks_ai AFTER INSERT ON wiki_chunks BEGIN
  INSERT INTO wiki_chunks_fts(rowid, heading, text_segmented, scope, filename)
  VALUES (NEW.chunk_id, NEW.heading, NEW.text_segmented, NEW.scope, NEW.filename);
END;

CREATE TRIGGER IF NOT EXISTS trg_wiki_chunks_bd BEFORE DELETE ON wiki_chunks BEGIN
  INSERT INTO wiki_chunks_fts(wiki_chunks_fts, rowid, heading, text_segmented, scope, filename)
  VALUES ('delete', OLD.chunk_id, OLD.heading, OLD.text_segmented, OLD.scope, OLD.filename);
END;

-- ============================================================================
-- 3. Deterministic Discrete Affective State (RoomTempo + ActorStance)
-- ============================================================================
CREATE TABLE IF NOT EXISTS room_tempo (
  scope          TEXT PRIMARY KEY CHECK (scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'),
  tag            TEXT NOT NULL DEFAULT 'neutral' CHECK (tag IN ('lively','warm','neutral','somber','quiet')),
  level          INTEGER NOT NULL DEFAULT 0 CHECK (level BETWEEN 0 AND 3),
  updated_ts     INTEGER NOT NULL,
  updated_seq    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS actor_stance (
  scope          TEXT NOT NULL CHECK (scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'),
  actor_id       TEXT NOT NULL,
  tag            TEXT NOT NULL CHECK (tag IN ('warm','playful','neutral','somber','guarded','annoyed')),
  level          INTEGER NOT NULL CHECK (level BETWEEN 0 AND 3),
  reason         TEXT NOT NULL CHECK (reason IN ('banter','support','grief','conflict','troll','task')),
  snippet        TEXT NOT NULL DEFAULT '',
  event_id       TEXT NOT NULL,
  updated_ts     INTEGER NOT NULL,
  updated_seq    INTEGER NOT NULL,
  PRIMARY KEY (scope, actor_id)
);

-- ============================================================================
-- 4. Async Slow-Brain Worker Tasks & Intraday Scheduled Reminders
-- ============================================================================
CREATE TABLE IF NOT EXISTS worker_tasks (
  task_id               TEXT PRIMARY KEY,
  scope                 TEXT NOT NULL CHECK (scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'),
  channel_id            TEXT NOT NULL DEFAULT '',
  trigger_event_id      TEXT NOT NULL,
  source_event_ids_json TEXT NOT NULL DEFAULT '[]',
  requester_id          TEXT NOT NULL,
  effective_tier        TEXT NOT NULL CHECK (effective_tier IN ('OWNER','TRUSTED','MEMBER','UNKNOWN','BOT')),
  goal                  TEXT NOT NULL,
  skills_loaded         TEXT NOT NULL DEFAULT '[]',
  status                TEXT NOT NULL CHECK (status IN ('QUEUED','SCHEDULED','RUNNING','FOLDED','FAILED','CANCELLED')),
  run_at                INTEGER,
  short_id              TEXT NOT NULL DEFAULT '',
  schedule_kind         TEXT NOT NULL DEFAULT 'once' CHECK (schedule_kind IN ('once','cron')),
  cron_expr             TEXT,
  tz_spec               TEXT NOT NULL DEFAULT 'UTC+00:00',
  mention_targets_json  TEXT NOT NULL DEFAULT '[]',
  fire_count            INTEGER NOT NULL DEFAULT 0,
  max_fires             INTEGER NOT NULL DEFAULT 1,
  expires_at            INTEGER,
  last_fired_at         INTEGER,
  consecutive_failures  INTEGER NOT NULL DEFAULT 0,
  folded_result         TEXT,
  raw_trace_path        TEXT,
  created_at            INTEGER NOT NULL,
  finished_at           INTEGER
);

CREATE INDEX IF NOT EXISTS idx_worker_scope_status   ON worker_tasks(scope, status);
CREATE INDEX IF NOT EXISTS idx_worker_scheduled      ON worker_tasks(status, run_at) WHERE status = 'SCHEDULED';
CREATE INDEX IF NOT EXISTS idx_worker_scope_short_id ON worker_tasks(scope, short_id) WHERE status = 'SCHEDULED';

-- ============================================================================
-- 5. Dreaming Cursors & Single-Turn Golden Snapshot Eval Audit
-- ============================================================================
CREATE TABLE IF NOT EXISTS dream_cursors (
  scope                   TEXT PRIMARY KEY,
  last_dreamed_seq        INTEGER NOT NULL DEFAULT 0,
  consecutive_rejections  INTEGER NOT NULL DEFAULT 0,
  last_rejected_watermark INTEGER NOT NULL DEFAULT 0,
  last_self_claims_seq    INTEGER NOT NULL DEFAULT 0,
  last_plans_seq          INTEGER NOT NULL DEFAULT 0,
  updated_at              INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dream_runs (
  run_id           TEXT PRIMARY KEY,
  started_at       INTEGER NOT NULL,
  finished_at      INTEGER,
  from_event_seq   INTEGER NOT NULL,
  to_event_seq     INTEGER NOT NULL,
  scopes_touched   TEXT NOT NULL DEFAULT '[]',
  summary_json     TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS eval_runs (
  run_id           TEXT PRIMARY KEY,
  label            TEXT NOT NULL,
  config_hash      TEXT NOT NULL,
  snapshot_count   INTEGER NOT NULL,
  metrics_json     TEXT NOT NULL,
  created_at       INTEGER NOT NULL
);

-- ============================================================================
-- 5b. Restart-Safe System 0 Guard State
--     In-memory `SingleActorLoopGuard` / persona drift counters are write-through caches of
--     these rows; `SlowBrainBudgetGuard` is rebuilt from `worker_tasks.created_at` instead.
-- ============================================================================
CREATE TABLE IF NOT EXISTS loop_guard_state (
  scope            TEXT PRIMARY KEY,
  last_actor_id    TEXT NOT NULL,
  streak           INTEGER NOT NULL,
  cooldown_until   INTEGER NOT NULL,                -- Unix epoch ms; 0 = no active backoff
  updated_ts       INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS persona_drift_state (
  scope              TEXT PRIMARY KEY,
  reply_turns        INTEGER NOT NULL,
  pending_corrective TEXT,                          -- System-0-authored rule text, never user content
  updated_ts         INTEGER NOT NULL
);

-- ============================================================================
-- 5c. Gate Decision Log (measurement of the Stage 1 gate on real traffic)
--     One row per classified frame, live or shadow. Message text is NOT copied here: exports
--     join `events` by id, so a recalled message disappears from every export automatically.
-- ============================================================================
CREATE TABLE IF NOT EXISTS gate_decisions (
  decision_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  ts               INTEGER NOT NULL,
  scope            TEXT NOT NULL,
  frame_id         TEXT NOT NULL,
  primary_event_id TEXT NOT NULL,
  event_ids_json   TEXT NOT NULL,                   -- Decision-eligible events Stage 1 was shown
  provider         TEXT NOT NULL,
  model_action     TEXT NOT NULL,                   -- Classifier's calibrated choice
  final_action     TEXT NOT NULL,                   -- After urgency bypass and System 0 hard gates
  model_prob       REAL NOT NULL,
  entropy          REAL NOT NULL,
  raw_probs_json   TEXT NOT NULL DEFAULT '{}',      -- Pre-calibration distribution, kept for fitting
  gate_bias        REAL NOT NULL DEFAULT 0,
  mentions_bot     INTEGER NOT NULL DEFAULT 0,
  degraded         TEXT,
  latency_ms       INTEGER NOT NULL DEFAULT 0,
  shadow           INTEGER NOT NULL DEFAULT 0,      -- 1 = recorded while the bot was not allowed to speak
  label            TEXT CHECK (label IN ('respond', 'silent')),  -- Human judgement, NULL until labelled
  labeled_at       INTEGER,
  posture          TEXT NOT NULL DEFAULT 'balanced'  -- Persona's socialPosture, so each can be calibrated on its own
);

CREATE INDEX IF NOT EXISTS idx_gate_decisions_scope_ts ON gate_decisions(scope, ts);
CREATE INDEX IF NOT EXISTS idx_gate_decisions_unlabeled ON gate_decisions(final_action) WHERE label IS NULL;

-- ============================================================================
-- 6. Sticker / Meme Bank (Strictly Group-Scoped + Read-Only Curated Packs)
-- ============================================================================
CREATE TABLE IF NOT EXISTS sticker_bank (
  sticker_id             INTEGER PRIMARY KEY AUTOINCREMENT,
  scope                  TEXT NOT NULL CHECK (
                           scope LIKE 'group/%/%' OR scope LIKE 'pack/%'
                         ),
  phash                  TEXT NOT NULL,
  sha256                 TEXT NOT NULL,
  status                 TEXT NOT NULL DEFAULT 'CANDIDATE'
                           CHECK (status IN ('CANDIDATE', 'ACTIVE', 'REJECTED')),
  reject_reason          TEXT,
  file_path              TEXT NOT NULL DEFAULT '',
  platform_ref           TEXT,
  platform_unique_id     TEXT,
  media_kind             TEXT NOT NULL DEFAULT 'sticker'
                           CHECK (media_kind IN ('sticker', 'animation', 'photo')),
  mime_type              TEXT NOT NULL DEFAULT 'image/webp',
  is_animated            INTEGER NOT NULL DEFAULT 0,
  visual_desc            TEXT,
  ocr_text               TEXT,
  vibe_tags_seg          TEXT NOT NULL DEFAULT '',
  usage_example          TEXT,
  emotion_fit_json       TEXT NOT NULL DEFAULT '["playful","neutral"]',
  forbidden_tempos_json  TEXT NOT NULL DEFAULT '["somber"]',
  seen_count             INTEGER NOT NULL DEFAULT 1,
  distinct_senders       INTEGER NOT NULL DEFAULT 1,
  sent_count             INTEGER NOT NULL DEFAULT 0,
  feedback_score         REAL NOT NULL DEFAULT 0.0,
  pinned                 INTEGER NOT NULL DEFAULT 0,
  created_at             INTEGER NOT NULL,
  last_seen_at           INTEGER NOT NULL,
  last_sent_at           INTEGER NOT NULL DEFAULT 0,
  UNIQUE (scope, phash)
);

CREATE INDEX IF NOT EXISTS idx_sticker_scope_lru ON sticker_bank(scope, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_sticker_scope_sha256 ON sticker_bank(scope, sha256);
CREATE INDEX IF NOT EXISTS idx_sticker_scope_status ON sticker_bank(scope, status, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_sticker_scope_unique_id
  ON sticker_bank(scope, platform_unique_id)
  WHERE platform_unique_id IS NOT NULL;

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

-- External-content FTS5 bound to explicit `sticker_id` (VACUUM-safe).
-- Never use `INSERT OR REPLACE` on `sticker_bank`; always use `ON CONFLICT(scope, phash) DO UPDATE`.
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

-- Per-chat-scope sticker send/feedback isolation (prevents cross-scope timing side-channels
-- and feedback poisoning across shared read-only `pack/*` curated sticker packs).
CREATE TABLE IF NOT EXISTS sticker_scope_stats (
  chat_scope             TEXT NOT NULL CHECK (
                           chat_scope LIKE 'group/%/%' OR chat_scope LIKE 'private/%/%'
                         ),
  sticker_scope          TEXT NOT NULL CHECK (
                           sticker_scope LIKE 'group/%/%' OR sticker_scope LIKE 'pack/%'
                         ),
  phash                  TEXT NOT NULL,
  sent_count             INTEGER NOT NULL DEFAULT 0,
  feedback_score         REAL NOT NULL DEFAULT 0.0,
  last_sent_at           INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (chat_scope, sticker_scope, phash),
  FOREIGN KEY (sticker_scope, phash) REFERENCES sticker_bank(scope, phash) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sticker_scope_stats_recent
  ON sticker_scope_stats(chat_scope, last_sent_at DESC);

-- ============================================================================
-- 7. Scoped Image & Vision Understanding Cache (Zero Redundant Downloads/Parses)
-- ============================================================================
CREATE TABLE IF NOT EXISTS media_understanding_cache (
  scope                  TEXT NOT NULL CHECK (
                           scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                         ),
  sha256                 TEXT NOT NULL,
  platform_unique_id     TEXT,
  phash                  TEXT,
  mime_type              TEXT NOT NULL DEFAULT 'image/jpeg',
  summary_text           TEXT NOT NULL,
  is_complex_detail      INTEGER NOT NULL DEFAULT 0,
  cached_thumb_path      TEXT,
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

-- ============================================================================
-- 8. Cryptographic MCP Tool Pins (Anti-Rug-Pull & Cross-Process Revoke)
-- ============================================================================
CREATE TABLE IF NOT EXISTS mcp_tool_pins (
  server_id         TEXT NOT NULL,
  tool_name         TEXT NOT NULL,
  canonical_id      TEXT NOT NULL UNIQUE,
  schema_sha256     TEXT NOT NULL,
  status            TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'QUARANTINED')),
  quarantine_reason TEXT,
  description       TEXT NOT NULL DEFAULT '',
  input_schema_json TEXT NOT NULL DEFAULT '{"type":"object","properties":{}}',
  destructive_hint  INTEGER NOT NULL DEFAULT 0,
  first_seen_at     INTEGER NOT NULL,
  approved_at       INTEGER,
  last_seen_at      INTEGER NOT NULL,
  PRIMARY KEY (server_id, tool_name)
);

-- Standalone VACUUM-safe SQLite FTS5 index over APPROVED MCP tool metadata
-- (`server_id + tool_name + sanitized_description + param_names + aliases`), synced on pin/catalog updates.
CREATE VIRTUAL TABLE IF NOT EXISTS mcp_tools_fts USING fts5(
  canonical_id UNINDEXED,
  server_id UNINDEXED,
  text_segmented,
  tokenize='unicode61'
);

-- ============================================================================
-- 9. Scoped Actor Nickname / Alias History (Nickname-Proof Identity)
-- ============================================================================
-- Strictly isolated per scope (`group/*` or `private/*`), bounded to latest 5
-- distinct sanitized aliases per `(scope, actor_id)` so frequent nickname changes
-- never break speaker or third-person recall.
CREATE TABLE IF NOT EXISTS actor_aliases (
  scope        TEXT NOT NULL CHECK (
                 scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
               ),
  actor_id     TEXT NOT NULL,
  alias        TEXT NOT NULL,
  alias_norm   TEXT NOT NULL,
  last_seen_at INTEGER NOT NULL,
  PRIMARY KEY (scope, actor_id, alias_norm)
);

CREATE INDEX IF NOT EXISTS idx_actor_aliases_lookup
  ON actor_aliases(scope, alias_norm);
CREATE INDEX IF NOT EXISTS idx_actor_aliases_recent
  ON actor_aliases(scope, actor_id, last_seen_at DESC);

-- ============================================================================
-- 10. Read-Only Custom Static Knowledge Projection (`data/knowledge/`)
-- ============================================================================
-- Physically decoupled from Dreaming-owned `data/memory/` (`wiki_chunks`):
-- supports per-group (`group/<p>/<id>`), per-contact (`private/<p>/<id>`),
-- and opt-in mounted shared read-only packs (`kb/<pack_name>`).
CREATE TABLE IF NOT EXISTS knowledge_chunks (
  chunk_id       INTEGER PRIMARY KEY AUTOINCREMENT,
  scope          TEXT NOT NULL CHECK (
                   scope LIKE 'group/%/%'
                   OR scope LIKE 'private/%/%'
                   OR scope LIKE 'kb/%'
                 ),
  filename       TEXT NOT NULL,
  heading        TEXT NOT NULL,
  raw_excerpt    TEXT NOT NULL,
  text_segmented TEXT NOT NULL,
  source_sha256  TEXT NOT NULL,
  chunk_hash     TEXT NOT NULL,
  section_prior  REAL NOT NULL DEFAULT 1.05
);

CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_scope_file
  ON knowledge_chunks(scope, filename);
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_scope_hash
  ON knowledge_chunks(scope, chunk_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(
  heading,
  text_segmented,
  scope UNINDEXED,
  filename UNINDEXED,
  content='knowledge_chunks',
  content_rowid='chunk_id',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_knowledge_chunks_ai AFTER INSERT ON knowledge_chunks BEGIN
  INSERT INTO knowledge_chunks_fts(rowid, heading, text_segmented, scope, filename)
  VALUES (NEW.chunk_id, NEW.heading, NEW.text_segmented, NEW.scope, NEW.filename);
END;

CREATE TRIGGER IF NOT EXISTS trg_knowledge_chunks_bd BEFORE DELETE ON knowledge_chunks BEGIN
  INSERT INTO knowledge_chunks_fts(knowledge_chunks_fts, rowid, heading, text_segmented, scope, filename)
  VALUES ('delete', OLD.chunk_id, OLD.heading, OLD.text_segmented, OLD.scope, OLD.filename);
END;

-- ============================================================================
-- 10b. Long-Term Continuity: Self-Claims & Closeness (both opt-in)
-- ============================================================================
-- What the bot said about itself, per scope (opt-in `selfMemory`). Kept apart from `memory_facts`,
-- which only accepts evidence from people.
CREATE TABLE IF NOT EXISTS self_claims (
  claim_id        INTEGER PRIMARY KEY AUTOINCREMENT,
  scope           TEXT NOT NULL CHECK (scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'),
  claim           TEXT NOT NULL,
  bot_event_id    TEXT NOT NULL,                    -- The bot message it comes from
  prompt_event_id TEXT,                             -- The message that one answered; recalling either removes the claim
  seq             INTEGER NOT NULL,
  said_at         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_self_claims_scope ON self_claims(scope, said_at DESC);

-- How well the bot knows someone (opt-in `closeness`). Never read by permission checks.
CREATE TABLE IF NOT EXISTS actor_closeness (
  scope      TEXT NOT NULL CHECK (scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'),
  actor_id   TEXT NOT NULL,
  level      INTEGER NOT NULL DEFAULT 0 CHECK (level BETWEEN 0 AND 3),
  updated_ts INTEGER NOT NULL,                      -- When the level last changed
  PRIMARY KEY (scope, actor_id)
);

-- ============================================================================
-- 11. Restart-Safe Controlled Low-Frequency Proactive Engagement State (V2)
-- ============================================================================
CREATE TABLE IF NOT EXISTS proactive_state (
  scope                  TEXT PRIMARY KEY CHECK (
                           scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                         ),
  last_proactive_ts      INTEGER NOT NULL DEFAULT 0,
  consecutive_unanswered INTEGER NOT NULL DEFAULT 0,
  updated_ts             INTEGER NOT NULL DEFAULT 0
);

-- ============================================================================
-- 12. LLM Usage Telemetry & Daily Cost Rollups (RFC-0004 Pillar 2)
--     Batched non-blocking writes from TelemetrySink; integer micro-USD ($1 = 1,000,000).
-- ============================================================================
CREATE TABLE IF NOT EXISTS llm_usage_log (
  usage_id            INTEGER PRIMARY KEY AUTOINCREMENT,
  ts                  INTEGER NOT NULL,
  day_utc             INTEGER NOT NULL,
  run_id              TEXT NOT NULL,
  scope               TEXT NOT NULL,
  call_purpose        TEXT NOT NULL,
  role                TEXT NOT NULL,
  profile_id          TEXT NOT NULL,
  model               TEXT NOT NULL,
  input_tokens        INTEGER NOT NULL DEFAULT 0,
  cached_tokens       INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens  INTEGER NOT NULL DEFAULT 0,
  output_tokens       INTEGER NOT NULL DEFAULT 0,
  cache_hit_pct       REAL NOT NULL DEFAULT 0.0,
  latency_ms          INTEGER NOT NULL DEFAULT 0,
  post_debounce_ms    INTEGER,
  gate_action         TEXT,
  est_cost_micro_usd  INTEGER NOT NULL DEFAULT 0,
  status              TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'error', 'cancelled'))
);

CREATE INDEX IF NOT EXISTS idx_llm_usage_day_scope ON llm_usage_log(day_utc, scope);
CREATE INDEX IF NOT EXISTS idx_llm_usage_ts        ON llm_usage_log(ts DESC);
CREATE INDEX IF NOT EXISTS idx_llm_usage_role_ts   ON llm_usage_log(role, ts DESC);

CREATE TABLE IF NOT EXISTS llm_usage_daily_rollup (
  day_utc             INTEGER NOT NULL,
  scope               TEXT NOT NULL,
  role                TEXT NOT NULL,
  model               TEXT NOT NULL,
  call_count          INTEGER NOT NULL DEFAULT 0,
  error_calls         INTEGER NOT NULL DEFAULT 0,
  input_tokens        INTEGER NOT NULL DEFAULT 0,
  cached_tokens       INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens  INTEGER NOT NULL DEFAULT 0,
  output_tokens       INTEGER NOT NULL DEFAULT 0,
  est_cost_micro_usd  INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day_utc, scope, role, model)
);

-- ============================================================================
-- 13. Offline Dreaming Group Jargon Glossary & On-Demand Attachment Text Cache
--     (RFC-0004 Pillar 3: Quorum-gated jargon + recall-cascading document cache)
-- ============================================================================
CREATE TABLE IF NOT EXISTS scope_jargon (
  jargon_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
  scope                     TEXT NOT NULL CHECK (scope LIKE 'group/%/%'),
  term                      TEXT NOT NULL,
  term_norm                 TEXT NOT NULL,
  meaning                   TEXT NOT NULL,
  status                    TEXT NOT NULL DEFAULT 'CANDIDATE'
                              CHECK (status IN ('CANDIDATE', 'ACTIVE', 'PINNED', 'REJECTED')),
  confidence                REAL NOT NULL DEFAULT 0.0,
  obs_count                 INTEGER NOT NULL DEFAULT 1,
  distinct_speakers         INTEGER NOT NULL DEFAULT 1,
  meaning_source_seqs_json  TEXT NOT NULL DEFAULT '[]',
  needs_reverify            INTEGER NOT NULL DEFAULT 0,
  created_at                INTEGER NOT NULL,
  last_seen_at              INTEGER NOT NULL,
  UNIQUE (scope, term_norm)
);

CREATE INDEX IF NOT EXISTS idx_jargon_scope_active
  ON scope_jargon(scope, status) WHERE status IN ('ACTIVE', 'PINNED');

CREATE TABLE IF NOT EXISTS scope_jargon_sightings (
  scope                     TEXT NOT NULL,
  jargon_id                 INTEGER NOT NULL REFERENCES scope_jargon(jargon_id) ON DELETE CASCADE,
  seq                       INTEGER NOT NULL,
  event_id                  TEXT NOT NULL,
  actor_id                  TEXT NOT NULL,
  seen_at                   INTEGER NOT NULL,
  PRIMARY KEY (scope, jargon_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_jargon_sightings_event
  ON scope_jargon_sightings(scope, event_id);

CREATE TABLE IF NOT EXISTS attachment_text_cache (
  scope                     TEXT NOT NULL CHECK (
                              scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                            ),
  sha256                    TEXT NOT NULL,
  platform_unique_id        TEXT,
  file_name                 TEXT NOT NULL DEFAULT '',
  mime_type                 TEXT NOT NULL DEFAULT 'application/octet-stream',
  extracted_text            TEXT NOT NULL,
  char_count                INTEGER NOT NULL DEFAULT 0,
  truncated                 INTEGER NOT NULL DEFAULT 0,
  created_at                INTEGER NOT NULL,
  last_used_at              INTEGER NOT NULL,
  PRIMARY KEY (scope, sha256)
);

CREATE INDEX IF NOT EXISTS idx_att_cache_scope_lru
  ON attachment_text_cache(scope, last_used_at DESC);
CREATE INDEX IF NOT EXISTS idx_att_cache_scope_unique_id
  ON attachment_text_cache(scope, platform_unique_id)
  WHERE platform_unique_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS attachment_cache_sightings (
  scope                     TEXT NOT NULL,
  sha256                    TEXT NOT NULL,
  event_id                  TEXT NOT NULL,
  PRIMARY KEY (scope, sha256, event_id),
  FOREIGN KEY (scope, sha256) REFERENCES attachment_text_cache(scope, sha256) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_att_cache_sightings_event
  ON attachment_cache_sightings(scope, event_id);

-- =============================================================================
-- RFC-0005 Phase 0: Bounded Turn Traces & Scope Runtime Mutes
-- =============================================================================
CREATE TABLE IF NOT EXISTS turn_traces (
  trace_id                  TEXT PRIMARY KEY,
  ts                        INTEGER NOT NULL,
  scope                     TEXT NOT NULL,
  frame_id                  TEXT NOT NULL,
  primary_event_id          TEXT NOT NULL,
  gate_action               TEXT NOT NULL,
  model_action              TEXT NOT NULL,
  gate_prob                 REAL NOT NULL DEFAULT 0.0,
  gate_entropy              REAL NOT NULL DEFAULT 0.0,
  downgrade_reason          TEXT,
  decision_provider         TEXT NOT NULL DEFAULT '',
  decision_latency_ms       INTEGER NOT NULL DEFAULT 0,
  llm_profile               TEXT,
  zone1_chars               INTEGER NOT NULL DEFAULT 0,
  zone2_chars               INTEGER NOT NULL DEFAULT 0,
  zone3_chars               INTEGER NOT NULL DEFAULT 0,
  zone4_chars               INTEGER NOT NULL DEFAULT 0,
  input_tokens              INTEGER NOT NULL DEFAULT 0,
  cached_tokens             INTEGER NOT NULL DEFAULT 0,
  output_tokens             INTEGER NOT NULL DEFAULT 0,
  lore_hits_json            TEXT NOT NULL DEFAULT '[]',
  jargon_hits_json          TEXT NOT NULL DEFAULT '[]',
  fact_hits_json            TEXT NOT NULL DEFAULT '[]',
  tools_json                TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_turn_traces_scope_ts
  ON turn_traces(scope, ts DESC);
CREATE INDEX IF NOT EXISTS idx_turn_traces_ts
  ON turn_traces(ts ASC);

CREATE TABLE IF NOT EXISTS turn_trace_sources (
  scope                     TEXT NOT NULL,
  trace_id                  TEXT NOT NULL REFERENCES turn_traces(trace_id) ON DELETE CASCADE,
  event_id                  TEXT NOT NULL,
  PRIMARY KEY (scope, trace_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_turn_trace_sources_event
  ON turn_trace_sources(scope, event_id);

CREATE TABLE IF NOT EXISTS scope_mutes (
  scope                     TEXT PRIMARY KEY,
  muted_until_ms            INTEGER NOT NULL,
  muted_by                  TEXT NOT NULL DEFAULT '',
  updated_at                INTEGER NOT NULL
);

-- =============================================================================
-- RFC-0005 Phase 1: Bi-Temporal Provenant Memory Facts, Evidence & Aliases
-- =============================================================================
CREATE TABLE IF NOT EXISTS memory_facts (
  fact_id          TEXT PRIMARY KEY,
  scope            TEXT NOT NULL CHECK (
                     scope = 'self'
                     OR scope = 'owner/canonical'
                     OR scope LIKE 'group/%/%'
                     OR scope LIKE 'private/%/%'
                   ),
  subject_entity   TEXT NOT NULL,
  predicate        TEXT NOT NULL,
  object_entity    TEXT,
  object_value     TEXT NOT NULL,
  cardinality      TEXT NOT NULL DEFAULT 'single' CHECK (cardinality IN ('single', 'multi')),
  status           TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'SUPERSEDED', 'CONTESTED', 'REVOKED')),
  valid_from_ms    INTEGER NOT NULL,
  valid_to_ms      INTEGER,
  ingested_at_ms   INTEGER NOT NULL,
  superseded_by    TEXT REFERENCES memory_facts(fact_id) ON DELETE SET NULL,
  confidence       REAL NOT NULL DEFAULT 0.7,
  origin_tier      TEXT NOT NULL CHECK (origin_tier IN ('OWNER', 'TRUSTED', 'MEMBER', 'UNKNOWN', 'BOT')),
  is_pinned        INTEGER NOT NULL DEFAULT 0,
  updated_at       INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_scope_active
  ON memory_facts(scope, status, subject_entity, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_scope_obj
  ON memory_facts(scope, status, object_entity) WHERE object_entity IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_facts_scope_valid
  ON memory_facts(scope, valid_from_ms, valid_to_ms);

CREATE TABLE IF NOT EXISTS memory_fact_evidence (
  scope         TEXT NOT NULL,
  fact_id       TEXT NOT NULL REFERENCES memory_facts(fact_id) ON DELETE CASCADE,
  event_id      TEXT NOT NULL,
  actor_id      TEXT NOT NULL,
  actor_tier    TEXT NOT NULL CHECK (actor_tier IN ('OWNER', 'TRUSTED', 'MEMBER', 'UNKNOWN', 'BOT')),
  is_forwarded  INTEGER NOT NULL DEFAULT 0,
  event_seq     INTEGER NOT NULL,
  seen_at       INTEGER NOT NULL,
  PRIMARY KEY (scope, fact_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_fact_ev_event
  ON memory_fact_evidence(scope, event_id);
CREATE INDEX IF NOT EXISTS idx_fact_ev_fact
  ON memory_fact_evidence(scope, fact_id, actor_id);

CREATE TABLE IF NOT EXISTS entity_aliases (
  scope            TEXT NOT NULL,
  alias_norm       TEXT NOT NULL,
  canonical_entity TEXT NOT NULL CHECK (canonical_entity LIKE 'entity:%'),
  display_alias    TEXT NOT NULL DEFAULT '',
  updated_at       INTEGER NOT NULL,
  PRIMARY KEY (scope, alias_norm)
);

CREATE INDEX IF NOT EXISTS idx_entity_aliases_canon
  ON entity_aliases(scope, canonical_entity);

CREATE TABLE IF NOT EXISTS entity_alias_evidence (
  scope         TEXT NOT NULL,
  alias_norm    TEXT NOT NULL,
  event_id      TEXT NOT NULL,
  actor_id      TEXT NOT NULL,
  actor_tier    TEXT NOT NULL CHECK (actor_tier IN ('OWNER', 'TRUSTED', 'MEMBER', 'UNKNOWN', 'BOT')),
  event_seq     INTEGER NOT NULL,
  seen_at       INTEGER NOT NULL,
  PRIMARY KEY (scope, alias_norm, event_id),
  FOREIGN KEY (scope, alias_norm) REFERENCES entity_aliases(scope, alias_norm) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_entity_alias_ev_event
  ON entity_alias_evidence(scope, event_id);

-- =============================================================================
-- RFC-0005 Phase 2: CaMeL Pending Approvals, Unified WakeupBus & Artifacts
-- =============================================================================
CREATE TABLE IF NOT EXISTS pending_approvals (
  approval_id              TEXT PRIMARY KEY,
  short_id                 TEXT NOT NULL,
  scope                    TEXT NOT NULL CHECK (
                             scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                           ),
  channel_id               TEXT NOT NULL DEFAULT '',
  run_id                   TEXT NOT NULL,
  requester_id             TEXT NOT NULL,
  tool_name                TEXT NOT NULL,
  mcp_schema_sha256        TEXT,
  args_json                TEXT NOT NULL,
  canonical_binding_sha256 TEXT NOT NULL,
  taint_flags              INTEGER NOT NULL DEFAULT 0,
  source_event_ids_json    TEXT NOT NULL DEFAULT '[]',
  checkpoint_json          TEXT NOT NULL,
  status                   TEXT NOT NULL CHECK (
                             status IN ('PENDING', 'RESUMING', 'APPROVED', 'REJECTED', 'EXPIRED', 'CANCELLED')
                           ),
  created_at               INTEGER NOT NULL,
  expires_at               INTEGER NOT NULL,
  resolved_by              TEXT,
  resolved_at              INTEGER
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_pending_approvals_active_short_id
  ON pending_approvals(short_id) WHERE status IN ('PENDING', 'RESUMING');
CREATE INDEX IF NOT EXISTS idx_pending_approvals_scope_status
  ON pending_approvals(scope, status, created_at DESC);

CREATE TABLE IF NOT EXISTS wakeup_jobs (
  job_id                TEXT PRIMARY KEY,
  short_id              TEXT NOT NULL DEFAULT '',
  kind                  TEXT NOT NULL CHECK (
                          kind IN (
                            'ReminderText',
                            'AgentWorkflow',
                            'InboundWebhook',
                            'ApprovalResume',
                            'ProactiveCheckin',
                            'ProactiveFollowup',
                            'OfflineMaintenance'
                          )
                        ),
  scope                 TEXT NOT NULL CHECK (
                          scope = 'self'
                          OR scope LIKE 'group/%/%'
                          OR scope LIKE 'private/%/%'
                        ),
  channel_id            TEXT NOT NULL DEFAULT '',
  requester_id          TEXT NOT NULL DEFAULT 'system',
  effective_tier        TEXT NOT NULL DEFAULT 'MEMBER' CHECK (
                          effective_tier IN ('OWNER', 'TRUSTED', 'MEMBER', 'UNKNOWN', 'BOT')
                        ),
  schedule_kind         TEXT NOT NULL DEFAULT 'once' CHECK (schedule_kind IN ('once', 'cron')),
  cron_expr             TEXT,
  tz_spec               TEXT NOT NULL DEFAULT 'UTC+00:00',
  run_at                INTEGER NOT NULL,
  status                TEXT NOT NULL CHECK (
                          status IN ('SCHEDULED', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED')
                        ),
  payload_json          TEXT NOT NULL DEFAULT '{}',
  source_event_ids_json TEXT NOT NULL DEFAULT '[]',
  deliver_if_changed    INTEGER NOT NULL DEFAULT 0,
  last_output_sha256    TEXT,
  fire_count            INTEGER NOT NULL DEFAULT 0,
  max_fires             INTEGER NOT NULL DEFAULT 1,
  consecutive_failures  INTEGER NOT NULL DEFAULT 0,
  last_fired_at         INTEGER,
  created_at            INTEGER NOT NULL,
  updated_at            INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_wakeup_due
  ON wakeup_jobs(status, run_at) WHERE status = 'SCHEDULED';
CREATE INDEX IF NOT EXISTS idx_wakeup_scope_kind
  ON wakeup_jobs(scope, kind, status, created_at DESC);

CREATE TABLE IF NOT EXISTS wakeup_job_runs (
  run_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id   TEXT NOT NULL,
  scope    TEXT NOT NULL,
  kind     TEXT NOT NULL,
  fired_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_wakeup_job_runs_kind_time
  ON wakeup_job_runs(kind, fired_at DESC);

CREATE TABLE IF NOT EXISTS artifacts (
  slug                  TEXT PRIMARY KEY,
  scope                 TEXT NOT NULL CHECK (
                          scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                        ),
  kind                  TEXT NOT NULL CHECK (kind IN ('html_sandbox', 'image', 'file', 'voice')),
  title                 TEXT NOT NULL DEFAULT '',
  file_path             TEXT NOT NULL,
  mime_type             TEXT NOT NULL,
  size_bytes            INTEGER NOT NULL DEFAULT 0,
  sha256                TEXT NOT NULL,
  source_event_ids_json TEXT NOT NULL DEFAULT '[]',
  created_at            INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_scope_created
  ON artifacts(scope, created_at DESC);

-- ============================================================================
-- 10. Phase 3: Declarative SKILL.md Metrics & Taint-Safe Mem^p Trajectories
-- ============================================================================
CREATE TABLE IF NOT EXISTS skill_metrics (
  slug                  TEXT PRIMARY KEY,
  status                TEXT NOT NULL CHECK (status IN ('CANDIDATE', 'ACTIVE', 'DEPRECATED', 'REJECTED')),
  origin                TEXT NOT NULL CHECK (origin IN ('manual', 'distilled')),
  scope_key             TEXT NOT NULL DEFAULT 'global',
  source_taint_flags    INTEGER NOT NULL DEFAULT 0,
  clean_validations     INTEGER NOT NULL DEFAULT 0,
  uses                  INTEGER NOT NULL DEFAULT 0,
  successes             INTEGER NOT NULL DEFAULT 0,
  failures              INTEGER NOT NULL DEFAULT 0,
  source_event_ids_json TEXT NOT NULL DEFAULT '[]',
  file_path             TEXT NOT NULL DEFAULT '',
  created_at            INTEGER NOT NULL,
  updated_at            INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_skill_metrics_status_scope
  ON skill_metrics(status, scope_key, updated_at DESC);

CREATE TABLE IF NOT EXISTS skill_trajectories (
  trajectory_id         TEXT PRIMARY KEY,
  scope                 TEXT NOT NULL CHECK (
                          scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'
                        ),
  run_id                TEXT NOT NULL,
  goal                  TEXT NOT NULL,
  tools_json            TEXT NOT NULL DEFAULT '[]',
  tool_count            INTEGER NOT NULL DEFAULT 0,
  final_summary         TEXT NOT NULL DEFAULT '',
  tier                  TEXT NOT NULL DEFAULT 'planner_strong',
  taint_flags           INTEGER NOT NULL DEFAULT 0,
  status                TEXT NOT NULL CHECK (status IN ('COMPLETED', 'FAILED', 'CANCELLED')),
  had_negative_followup INTEGER NOT NULL DEFAULT 0,
  distilled_slug        TEXT,
  source_event_ids_json TEXT NOT NULL DEFAULT '[]',
  created_at            INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_skill_traj_pending
  ON skill_trajectories(status, tier, taint_flags, had_negative_followup, created_at DESC)
  WHERE distilled_slug IS NULL;
CREATE INDEX IF NOT EXISTS idx_skill_traj_scope
  ON skill_trajectories(scope, created_at DESC);

-- ============================================================================
-- 11. Phase 4: Quorum-Guarded Group Expression Cues (`scope_expressions`, RFC-0005 §6.3)
--     Strictly `group/*` scopes; promotion requires `distinct_speakers >= 3` AND `obs_count >= 4`;
--     atomically rolled back on `tombstone_recall`; never mutates Zone 1 / `soul.md`.
-- ============================================================================
CREATE TABLE IF NOT EXISTS scope_expressions (
  expr_id           INTEGER PRIMARY KEY AUTOINCREMENT,
  scope             TEXT NOT NULL CHECK (scope LIKE 'group/%/%'),
  situation         TEXT NOT NULL,
  style_cue         TEXT NOT NULL,
  style_norm        TEXT NOT NULL,
  status            TEXT NOT NULL DEFAULT 'CANDIDATE'
                      CHECK (status IN ('CANDIDATE', 'ACTIVE', 'PINNED', 'REJECTED')),
  obs_count         INTEGER NOT NULL DEFAULT 1,
  distinct_speakers INTEGER NOT NULL DEFAULT 1,
  created_at        INTEGER NOT NULL,
  updated_at        INTEGER NOT NULL,
  UNIQUE(scope, style_norm)
);

CREATE INDEX IF NOT EXISTS idx_scope_expressions_scope_status
  ON scope_expressions(scope, status, obs_count DESC);

CREATE TABLE IF NOT EXISTS scope_expression_sightings (
  expr_id   INTEGER NOT NULL REFERENCES scope_expressions(expr_id) ON DELETE CASCADE,
  scope     TEXT NOT NULL,
  event_id  TEXT NOT NULL,
  event_seq INTEGER NOT NULL,
  actor_id  TEXT NOT NULL,
  ts        INTEGER NOT NULL,
  PRIMARY KEY (expr_id, event_id)
);

CREATE INDEX IF NOT EXISTS idx_scope_expr_sightings_event
  ON scope_expression_sightings(scope, event_id);
