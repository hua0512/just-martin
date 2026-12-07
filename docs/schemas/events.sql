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
  source_sha256  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_wiki_chunks_scope_file ON wiki_chunks(scope, filename);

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
  task_id          TEXT PRIMARY KEY,
  scope            TEXT NOT NULL CHECK (scope LIKE 'group/%/%' OR scope LIKE 'private/%/%'),
  channel_id       TEXT NOT NULL DEFAULT '',
  trigger_event_id TEXT NOT NULL,
  requester_id     TEXT NOT NULL,
  effective_tier   TEXT NOT NULL CHECK (effective_tier IN ('OWNER','TRUSTED','MEMBER','UNKNOWN','BOT')),
  goal             TEXT NOT NULL,
  skills_loaded    TEXT NOT NULL DEFAULT '[]',
  status           TEXT NOT NULL CHECK (status IN ('QUEUED','SCHEDULED','RUNNING','FOLDED','FAILED','CANCELLED')),
  run_at           INTEGER,
  folded_result    TEXT,
  raw_trace_path   TEXT,
  created_at       INTEGER NOT NULL,
  finished_at      INTEGER
);

CREATE INDEX IF NOT EXISTS idx_worker_scope_status ON worker_tasks(scope, status);
CREATE INDEX IF NOT EXISTS idx_worker_scheduled    ON worker_tasks(status, run_at) WHERE status = 'SCHEDULED';

-- ============================================================================
-- 5. Dreaming Cursors & Single-Turn Golden Snapshot Eval Audit
-- ============================================================================
CREATE TABLE IF NOT EXISTS dream_cursors (
  scope            TEXT PRIMARY KEY,
  last_dreamed_seq INTEGER NOT NULL DEFAULT 0,
  updated_at       INTEGER NOT NULL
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
-- 6. Sticker / Meme Bank (Strictly Group-Scoped, NEVER Private)
-- ============================================================================
CREATE TABLE IF NOT EXISTS sticker_bank (
  scope            TEXT NOT NULL CHECK (scope LIKE 'group/%/%'),
  phash            TEXT NOT NULL,
  file_path        TEXT NOT NULL,
  visual_desc      TEXT,
  vibe_tags_seg    TEXT NOT NULL DEFAULT '',
  usage_example    TEXT,
  seen_count       INTEGER NOT NULL DEFAULT 1,
  sent_count       INTEGER NOT NULL DEFAULT 0,
  last_seen_at     INTEGER NOT NULL,
  PRIMARY KEY (scope, phash)
);

CREATE INDEX IF NOT EXISTS idx_sticker_scope_lru ON sticker_bank(scope, last_seen_at DESC);
