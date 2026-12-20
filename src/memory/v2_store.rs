//! Re-export facade preserving backward compatibility across the modularized V2 domain stores:
//! - [`crate::memory::mcp_store`]: MCP cryptographic tool pins & embeddings;
//! - [`crate::memory::sticker_store`]: Group-scoped & curated-pack sticker bank & LFU-decay eviction;
//! - [`crate::memory::media_store`]: Scoped L0/L1/L2 image & vision understanding cache;
//! - [`crate::memory::knowledge_store`]: Scoped knowledge packs, Lorebooks, and actor alias anti-spoofing.

use std::collections::HashSet;

pub use crate::memory::knowledge_store::{
    AliasCollisionWarning, KnowledgeFrontmatter, LorebookEntry, LorebookMatch,
    PendingKnowledgeEmbed, ScopeInspectData, is_safe_knowledge_pack_name,
    parse_knowledge_frontmatter, sanitize_actor_alias,
};
pub(super) use crate::memory::knowledge_store::{
    collect_knowledge_scope_keys, load_actor_aliases_in_conn, query_knowledge_lexical_in_conn,
    query_knowledge_semantic_in_conn, upsert_actor_alias_in_conn,
};
pub use crate::memory::mcp_store::{McpPinStatus, McpToolPinRecord, PendingMcpToolEmbed};
pub(super) use crate::memory::media_store::scrub_stickers_and_media_cache_for_event_in_conn;
pub use crate::memory::media_store::{MediaCacheEntry, MediaCacheUpsert, RecentMediaCaption};
pub use crate::memory::sticker_store::{
    CuratedPackUpsert, PendingStickerEmbed, StickerCurationUpdate, StickerIntakeOutcome,
    StickerIntakeRequest, StickerRecord, StickerScopeStatsMap, StickerStatus,
    sticker_lfu_decay_utility,
};

pub(super) fn build_fts_or_query(terms: &[String]) -> Option<String> {
    let mut cleaned = Vec::new();
    let mut seen = HashSet::new();
    for raw in terms {
        let t: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        let trimmed = t.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if seen.insert(lower.clone()) {
            cleaned.push(format!("\"{}\"", lower.replace('"', "")));
            if cleaned.len() >= 18 {
                break;
            }
        }
    }
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.join(" OR "))
    }
}
