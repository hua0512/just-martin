//! Scoped Multimodal Artifacts & Physically Confined Outbound Media I/O (RFC-0005 §4.4).
//!
//! Security Guarantees:
//! - Every outbound `Image` / `File` / `Voice` payload MUST live strictly inside
//!   `data/artifacts/<scope_hash>/` or `data/tts_cache/<scope_hash>/` (canonicalized path confinement
//!   blocking `..`, symlinks, and cross-scope reads!).
//! - Strict container magic-byte sniffing and byte caps (`8 MiB` image, `16 MiB` file, `8 MiB` voice).
//! - Atomic `tombstone_recall` deletion removes both the SQLite `artifacts` row and the disk file.

use super::{MemoryError, ScopedMemoryStore};
use crate::core::types::ActiveScope;
use crate::skills::web_read::sniff_image_mime;
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Hard size cap for outbound `OutboundAction::Image` (8 MiB, RFC-0005 §4.4).
pub const MAX_OUTBOUND_IMAGE_BYTES: usize = 8 * 1024 * 1024;
/// Hard size cap for outbound `OutboundAction::File` (16 MiB, RFC-0005 §4.4).
pub const MAX_OUTBOUND_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Hard size cap for outbound `OutboundAction::Voice` (8 MiB).
pub const MAX_OUTBOUND_VOICE_BYTES: usize = 8 * 1024 * 1024;
/// Hard size cap for sandboxed HTML artifact pages (2 MiB).
pub const MAX_HTML_ARTIFACT_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    HtmlSandbox,
    Image,
    File,
    Voice,
}

impl ArtifactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HtmlSandbox => "html_sandbox",
            Self::Image => "image",
            Self::File => "file",
            Self::Voice => "voice",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "html_sandbox" => Some(Self::HtmlSandbox),
            "image" => Some(Self::Image),
            "file" => Some(Self::File),
            "voice" => Some(Self::Voice),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactRow {
    pub slug: String,
    pub scope: String,
    pub kind: ArtifactKind,
    pub title: String,
    pub file_path: String,
    pub mime_type: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub source_event_ids: Vec<String>,
    pub created_at: i64,
}

/// Deterministic 16-hex directory hash for isolating scoped artifact & TTS directories on disk
/// (`data/artifacts/<scope_hash>/` and `data/tts_cache/<scope_hash>/`).
pub fn scope_artifact_hash(scope_key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"jm-scope-artifact-v1\0");
    hasher.update(scope_key.as_bytes());
    hex::encode(hasher.finalize())[..16].to_string()
}

/// Returns the confined per-scope directory `<base_root>/<scope_hash>/`.
pub fn scoped_media_dir(base_root: &Path, scope_key: &str) -> PathBuf {
    base_root.join(scope_artifact_hash(scope_key))
}

/// Sniffs voice/audio container magic bytes (`OGG/Opus`, `SILK v3`, `MP3/ID3`, `WAV`, `FLAC`, `M4A`).
pub fn sniff_audio_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 4 && &bytes[..4] == b"OggS" {
        Some("audio/ogg")
    } else if (bytes.len() >= 9 && &bytes[..9] == b"#!SILK_V3")
        || (bytes.len() >= 10 && bytes[0] == 0x02 && &bytes[1..10] == b"#!SILK_V3")
    {
        Some("audio/silk")
    } else if (bytes.len() >= 3 && &bytes[..3] == b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)
    {
        Some("audio/mpeg")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        Some("audio/wav")
    } else if bytes.len() >= 4 && &bytes[..4] == b"fLaC" {
        Some("audio/flac")
    } else if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        Some("audio/mp4")
    } else {
        None
    }
}

/// Returns true if bytes begin with SILK v3 header (standard or QQ 0x02-prefixed).
pub fn is_silk_v3(bytes: &[u8]) -> bool {
    sniff_audio_mime(bytes) == Some("audio/silk")
}

/// Reads an outbound multimodal payload strictly confined to `<root>/<scope_hash>/` with
/// symlink-safe canonicalization, byte size cap, and container magic-byte verification.
pub fn read_confined_outbound_bytes(
    file_path: &Path,
    allowed_base_roots: &[PathBuf],
    scope_key: &str,
    kind: ArtifactKind,
    max_bytes: usize,
) -> Result<(Vec<u8>, String), String> {
    let canon_file = fs::canonicalize(file_path)
        .map_err(|e| format!("outbound media file inaccessible: {e}"))?;
    let meta =
        fs::metadata(&canon_file).map_err(|e| format!("outbound media metadata failed: {e}"))?;
    if !meta.is_file() {
        return Err("outbound media target is not a regular file".to_string());
    }
    if meta.len() as usize > max_bytes {
        return Err(format!(
            "outbound media exceeds {} byte hard limit (got {})",
            max_bytes,
            meta.len()
        ));
    }

    let expected_sub = scope_artifact_hash(scope_key);
    let mut confined = false;
    for root in allowed_base_roots {
        let scoped_dir = root.join(&expected_sub);
        if let Ok(canon_scoped) = fs::canonicalize(&scoped_dir)
            && canon_file.starts_with(&canon_scoped)
        {
            confined = true;
            break;
        }
    }
    if !confined {
        return Err(format!(
            "blocked outbound media outside confined scope directory for `{scope_key}`"
        ));
    }

    let bytes = fs::read(&canon_file).map_err(|e| format!("outbound media read failed: {e}"))?;
    if bytes.is_empty() {
        return Err("outbound media file is empty".to_string());
    }
    if bytes.len() > max_bytes {
        return Err(format!(
            "outbound media exceeds {} byte hard limit",
            max_bytes
        ));
    }

    let mime = match kind {
        ArtifactKind::Image => sniff_image_mime(&bytes)
            .ok_or_else(|| "invalid image magic bytes (expected PNG/JPEG/GIF/WebP)".to_string())?
            .to_string(),
        ArtifactKind::Voice => sniff_audio_mime(&bytes)
            .ok_or_else(|| {
                "invalid voice magic bytes (expected OGG/Opus, SILK v3, MP3, WAV, FLAC, or M4A)"
                    .to_string()
            })?
            .to_string(),
        ArtifactKind::HtmlSandbox => "text/html; charset=utf-8".to_string(),
        ArtifactKind::File => {
            if let Some(img) = sniff_image_mime(&bytes) {
                img.to_string()
            } else if let Some(aud) = sniff_audio_mime(&bytes) {
                aud.to_string()
            } else if bytes.len() >= 4 && &bytes[..4] == b"%PDF" {
                "application/pdf".to_string()
            } else if bytes.len() >= 4 && &bytes[..4] == b"PK\x03\x04" {
                "application/zip".to_string()
            } else if std::str::from_utf8(&bytes).is_ok() {
                "text/plain; charset=utf-8".to_string()
            } else {
                "application/octet-stream".to_string()
            }
        }
    };

    Ok((bytes, mime))
}

fn sanitize_ext(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .trim()
        .trim_start_matches('.')
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(10)
        .collect::<String>()
        .to_ascii_lowercase();
    if cleaned.is_empty() {
        fallback.to_string()
    } else {
        cleaned
    }
}

fn row_from_sqlite(r: &rusqlite::Row<'_>) -> rusqlite::Result<ArtifactRow> {
    let kind_str: String = r.get(2)?;
    let kind = ArtifactKind::parse(&kind_str).unwrap_or(ArtifactKind::File);
    let src_json: String = r.get(8)?;
    Ok(ArtifactRow {
        slug: r.get(0)?,
        scope: r.get(1)?,
        kind,
        title: r.get(3)?,
        file_path: r.get(4)?,
        mime_type: r.get(5)?,
        size_bytes: r.get::<_, i64>(6)?.max(0) as u64,
        sha256: r.get(7)?,
        source_event_ids: serde_json::from_str(&src_json).unwrap_or_default(),
        created_at: r.get(9)?,
    })
}

/// Deletes every `artifacts` row in `scope_key` referencing `recalled_event_id` inside
/// `tombstone_recall`'s SQLite transaction, returning their disk paths for post-commit unlinking.
pub(super) fn delete_artifacts_for_recalled_event_in_tx(
    tx: &Transaction<'_>,
    scope_key: &str,
    recalled_event_id: &str,
) -> Result<Vec<String>, rusqlite::Error> {
    let mut stmt = tx.prepare(
        "SELECT slug, file_path, source_event_ids_json
         FROM artifacts
         WHERE scope = ?1",
    )?;
    let rows: Vec<(String, String, String)> = stmt
        .query_map(params![scope_key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let mut unlink = Vec::new();
    for (slug, fp, src_json) in rows {
        let sources: Vec<String> = serde_json::from_str(&src_json).unwrap_or_default();
        if sources.iter().any(|s| s == recalled_event_id) {
            tx.execute(
                "DELETE FROM artifacts WHERE scope = ?1 AND slug = ?2",
                params![scope_key, slug],
            )?;
            if !fp.trim().is_empty() {
                unlink.push(fp);
            }
        }
    }
    Ok(unlink)
}

pub(in crate::memory) fn get_artifact_by_slug_conn(
    conn: &Connection,
    slug: &str,
) -> Result<Option<ArtifactRow>, MemoryError> {
    let cleaned = slug.trim();
    if cleaned.is_empty()
        || cleaned.len() > 64
        || !cleaned
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Ok(None);
    }
    let row = conn
        .query_row(
            "SELECT slug, scope, kind, title, file_path, mime_type, size_bytes, sha256,
                    source_event_ids_json, created_at
             FROM artifacts
             WHERE slug = ?1",
            params![cleaned],
            row_from_sqlite,
        )
        .optional()?;
    Ok(row)
}

pub(in crate::memory) fn list_artifacts_conn(
    conn: &Connection,
    scope: Option<&str>,
    limit: usize,
) -> Result<Vec<ArtifactRow>, MemoryError> {
    let lim = limit.clamp(1, 200) as i64;
    let mut out = Vec::new();
    if let Some(sc) = scope {
        let mut stmt = conn.prepare(
            "SELECT slug, scope, kind, title, file_path, mime_type, size_bytes, sha256,
                    source_event_ids_json, created_at
             FROM artifacts
             WHERE scope = ?1
             ORDER BY created_at DESC
             LIMIT ?2",
        )?;
        for row in stmt.query_map(params![sc, lim], row_from_sqlite)? {
            out.push(row?);
        }
    } else {
        let mut stmt = conn.prepare(
            "SELECT slug, scope, kind, title, file_path, mime_type, size_bytes, sha256,
                    source_event_ids_json, created_at
             FROM artifacts
             ORDER BY created_at DESC
             LIMIT ?1",
        )?;
        for row in stmt.query_map(params![lim], row_from_sqlite)? {
            out.push(row?);
        }
    }
    Ok(out)
}

impl ScopedMemoryStore {
    /// Returns the base directory for scoped artifacts (`<wiki_root>/../artifacts` or `<wiki_root>/artifacts`).
    pub fn artifacts_root(&self) -> PathBuf {
        self.wiki_root
            .parent()
            .unwrap_or(&self.wiki_root)
            .join("artifacts")
    }

    /// Returns the base directory for scoped TTS audio cache (`<wiki_root>/../tts_cache`).
    pub fn tts_cache_root(&self) -> PathBuf {
        self.wiki_root
            .parent()
            .unwrap_or(&self.wiki_root)
            .join("tts_cache")
    }

    /// Atomically writes a scoped artifact (HTML sandbox page, image, file, or voice) into
    /// `data/artifacts/<scope_hash>/` (or `data/tts_cache/<scope_hash>/` for `Voice`), verifying
    /// size caps, magic bytes, and zero in-flight recall on `source_event_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn create_scoped_artifact(
        &self,
        scope: &ActiveScope,
        kind: ArtifactKind,
        title: &str,
        bytes: &[u8],
        ext_hint: &str,
        source_event_ids: &[String],
        now_ts: i64,
    ) -> Result<Option<ArtifactRow>, MemoryError> {
        let max_bytes = match kind {
            ArtifactKind::HtmlSandbox => MAX_HTML_ARTIFACT_BYTES,
            ArtifactKind::Image => MAX_OUTBOUND_IMAGE_BYTES,
            ArtifactKind::File => MAX_OUTBOUND_FILE_BYTES,
            ArtifactKind::Voice => MAX_OUTBOUND_VOICE_BYTES,
        };
        if bytes.is_empty() || bytes.len() > max_bytes {
            return Err(MemoryError::PolicyViolation(format!(
                "artifact payload length {} outside allowed range 1..={max_bytes}",
                bytes.len()
            )));
        }

        let mime_type = match kind {
            ArtifactKind::HtmlSandbox => "text/html; charset=utf-8".to_string(),
            ArtifactKind::Image => sniff_image_mime(bytes)
                .ok_or_else(|| {
                    MemoryError::PolicyViolation(
                        "artifact image failed magic-byte validation".to_string(),
                    )
                })?
                .to_string(),
            ArtifactKind::Voice => sniff_audio_mime(bytes)
                .ok_or_else(|| {
                    MemoryError::PolicyViolation(
                        "artifact voice failed audio magic-byte validation".to_string(),
                    )
                })?
                .to_string(),
            ArtifactKind::File => {
                if let Some(img) = sniff_image_mime(bytes) {
                    img.to_string()
                } else if bytes.len() >= 4 && &bytes[..4] == b"%PDF" {
                    "application/pdf".to_string()
                } else if std::str::from_utf8(bytes).is_ok() {
                    "text/plain; charset=utf-8".to_string()
                } else {
                    "application/octet-stream".to_string()
                }
            }
        };

        let scope_key = scope.to_key();
        // Check in-flight recall BEFORE writing file or DB row!
        {
            let conn = self.lock_conn();
            for eid in source_event_ids {
                let recalled: i64 = conn.query_row(
                    "SELECT EXISTS(SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL)
                     OR EXISTS(SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2)",
                    params![scope_key, eid],
                    |r| r.get(0),
                )?;
                if recalled != 0 {
                    return Ok(None);
                }
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let sha256 = hex::encode(hasher.finalize());
        let slug = format!(
            "art-{}",
            &hex::encode(Sha256::digest(Uuid::new_v4().as_bytes()))[..12]
        );
        let fallback_ext = match kind {
            ArtifactKind::HtmlSandbox => "html",
            ArtifactKind::Image => match mime_type.as_str() {
                "image/png" => "png",
                "image/gif" => "gif",
                "image/webp" => "webp",
                _ => "jpg",
            },
            ArtifactKind::Voice => match mime_type.as_str() {
                "audio/silk" => "silk",
                "audio/mpeg" => "mp3",
                "audio/wav" => "wav",
                _ => "ogg",
            },
            ArtifactKind::File => "bin",
        };
        let ext = sanitize_ext(ext_hint, fallback_ext);

        let base_root = match kind {
            ArtifactKind::Voice => self.tts_cache_root(),
            _ => self.artifacts_root(),
        };
        let target_dir = scoped_media_dir(&base_root, &scope_key);
        fs::create_dir_all(&target_dir)?;
        let file_path = target_dir.join(format!("{slug}.{ext}"));
        let tmp_path = target_dir.join(format!(".{slug}.tmp"));
        fs::write(&tmp_path, bytes)?;
        fs::rename(&tmp_path, &file_path)?;

        let fp_str = file_path.to_string_lossy().to_string();
        let src_json = serde_json::to_string(source_event_ids).unwrap_or_else(|_| "[]".to_string());
        let clean_title: String = title.trim().chars().take(120).collect();

        // Final transactional in-flight recall verification + DB insert!
        let mut conn = self.lock_conn();
        let tx = conn.transaction()?;
        for eid in source_event_ids {
            let recalled: i64 = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM events WHERE scope = ?1 AND event_id = ?2 AND recalled_at IS NOT NULL)
                 OR EXISTS(SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2)",
                params![scope_key, eid],
                |r| r.get(0),
            )?;
            if recalled != 0 {
                tx.rollback()?;
                let _ = fs::remove_file(&file_path);
                return Ok(None);
            }
        }
        tx.execute(
            "INSERT INTO artifacts (
               slug, scope, kind, title, file_path, mime_type, size_bytes, sha256,
               source_event_ids_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                slug,
                scope_key,
                kind.as_str(),
                clean_title,
                fp_str,
                mime_type,
                bytes.len() as i64,
                sha256,
                src_json,
                now_ts,
            ],
        )?;
        tx.commit()?;

        Ok(Some(ArtifactRow {
            slug,
            scope: scope_key,
            kind,
            title: clean_title,
            file_path: fp_str,
            mime_type,
            size_bytes: bytes.len() as u64,
            sha256,
            source_event_ids: source_event_ids.to_vec(),
            created_at: now_ts,
        }))
    }

    pub fn get_artifact_by_slug(&self, slug: &str) -> Result<Option<ArtifactRow>, MemoryError> {
        let conn = self.lock_conn();
        get_artifact_by_slug_conn(&conn, slug)
    }

    pub fn list_artifacts(
        &self,
        scope: Option<&str>,
        limit: usize,
    ) -> Result<Vec<ArtifactRow>, MemoryError> {
        let conn = self.lock_conn();
        list_artifacts_conn(&conn, scope, limit)
    }
}
