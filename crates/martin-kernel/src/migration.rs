//! Modular per-plugin SQLite schema migration registry.
//!
//! Instead of forcing every optional capability (MCP pins, sticker banks, evaluation logs) into
//! a monolithic core database module, each plugin registers its own versioned [`SqlMigration`]s.

use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

/// Error raised when registering or applying modular SQLite migrations.
#[derive(Debug, Error)]
pub enum MigrationError {
    #[error("duplicate migration `{plugin_id}` v{version}")]
    DuplicateMigration {
        plugin_id: &'static str,
        version: u32,
    },
    #[error(
        "migration checksum mismatch for `{plugin_id}` v{version}: expected `{expected}`, got `{actual}`"
    )]
    ChecksumMismatch {
        plugin_id: &'static str,
        version: u32,
        expected: String,
        actual: String,
    },
    #[error("sqlite error during migration `{plugin_id}` v{version}: {source}")]
    Sqlite {
        plugin_id: &'static str,
        version: u32,
        #[source]
        source: rusqlite::Error,
    },
}

/// One versioned, idempotent SQL migration owned by a specific kernel subsystem or plugin.
#[derive(Debug, Clone)]
pub struct SqlMigration {
    pub plugin_id: &'static str,
    pub version: u32,
    pub description: &'static str,
    pub sql: &'static str,
}

impl SqlMigration {
    pub const fn new(
        plugin_id: &'static str,
        version: u32,
        description: &'static str,
        sql: &'static str,
    ) -> Self {
        Self {
            plugin_id,
            version,
            description,
            sql,
        }
    }

    pub fn checksum_hex(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.sql.as_bytes());
        hex::encode(hasher.finalize())
    }
}

/// Ordered registry of modular [`SqlMigration`]s across kernel and installed plugins.
#[derive(Debug, Default, Clone)]
pub struct MigrationRegistry {
    migrations: Vec<SqlMigration>,
}

impl MigrationRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a migration, rejecting duplicate `(plugin_id, version)` pairs.
    pub fn register(&mut self, migration: SqlMigration) -> Result<(), MigrationError> {
        if self
            .migrations
            .iter()
            .any(|m| m.plugin_id == migration.plugin_id && m.version == migration.version)
        {
            return Err(MigrationError::DuplicateMigration {
                plugin_id: migration.plugin_id,
                version: migration.version,
            });
        }
        self.migrations.push(migration);
        Ok(())
    }

    pub fn migrations(&self) -> &[SqlMigration] {
        &self.migrations
    }

    /// Applies all registered migrations to `conn` atomically per migration, verifying SHA-256
    /// checksums on previously applied migrations. Returns the count of newly applied migrations.
    pub fn apply_all(&self, conn: &mut Connection) -> Result<usize, MigrationError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS _martin_migrations (
                plugin_id   TEXT NOT NULL,
                version     INTEGER NOT NULL,
                description TEXT NOT NULL,
                checksum    TEXT NOT NULL,
                applied_at  INTEGER NOT NULL,
                PRIMARY KEY (plugin_id, version)
            );",
        )
        .map_err(|source| MigrationError::Sqlite {
            plugin_id: "kernel",
            version: 0,
            source,
        })?;

        let mut ordered = self.migrations.clone();
        // Preserve plugin registration order while guaranteeing ascending version order within each plugin.
        let mut plugin_order: Vec<&'static str> = Vec::new();
        for m in &ordered {
            if !plugin_order.contains(&m.plugin_id) {
                plugin_order.push(m.plugin_id);
            }
        }
        ordered.sort_by_key(|m| {
            let p_idx = plugin_order
                .iter()
                .position(|p| *p == m.plugin_id)
                .unwrap_or(usize::MAX);
            (p_idx, m.version)
        });

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        let mut newly_applied = 0usize;
        for m in &ordered {
            let checksum = m.checksum_hex();
            let existing: Option<String> = conn
                .query_row(
                    "SELECT checksum FROM _martin_migrations WHERE plugin_id = ?1 AND version = ?2",
                    params![m.plugin_id, m.version],
                    |row| row.get(0),
                )
                .ok();

            if let Some(prev_checksum) = existing {
                if prev_checksum != checksum {
                    return Err(MigrationError::ChecksumMismatch {
                        plugin_id: m.plugin_id,
                        version: m.version,
                        expected: prev_checksum,
                        actual: checksum,
                    });
                }
                continue;
            }

            let tx = conn
                .transaction()
                .map_err(|source| MigrationError::Sqlite {
                    plugin_id: m.plugin_id,
                    version: m.version,
                    source,
                })?;
            tx.execute_batch(m.sql)
                .map_err(|source| MigrationError::Sqlite {
                    plugin_id: m.plugin_id,
                    version: m.version,
                    source,
                })?;
            tx.execute(
                "INSERT INTO _martin_migrations (plugin_id, version, description, checksum, applied_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![m.plugin_id, m.version, m.description, checksum, now],
            )
            .map_err(|source| MigrationError::Sqlite {
                plugin_id: m.plugin_id,
                version: m.version,
                source,
            })?;
            tx.commit().map_err(|source| MigrationError::Sqlite {
                plugin_id: m.plugin_id,
                version: m.version,
                source,
            })?;
            newly_applied += 1;
        }

        Ok(newly_applied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_idempotently_and_detects_tampering() {
        let mut reg = MigrationRegistry::new();
        reg.register(SqlMigration::new(
            "kernel.events",
            1,
            "create test events table",
            "CREATE TABLE test_events (id INTEGER PRIMARY KEY, body TEXT NOT NULL);",
        ))
        .unwrap();
        reg.register(SqlMigration::new(
            "plugin.stickers",
            1,
            "create test stickers table",
            "CREATE TABLE test_stickers (phash TEXT PRIMARY KEY);",
        ))
        .unwrap();

        let mut conn = Connection::open_in_memory().unwrap();
        assert_eq!(reg.apply_all(&mut conn).unwrap(), 2);
        assert_eq!(reg.apply_all(&mut conn).unwrap(), 0);

        let mut tampered = MigrationRegistry::new();
        tampered
            .register(SqlMigration::new(
                "kernel.events",
                1,
                "tampered sql",
                "CREATE TABLE test_events (id INTEGER PRIMARY KEY);",
            ))
            .unwrap();
        assert!(matches!(
            tampered.apply_all(&mut conn),
            Err(MigrationError::ChecksumMismatch { .. })
        ));
    }
}
