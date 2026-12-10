pub mod discord;
pub mod local_sim;
pub mod onebot_v11;
pub mod telegram;

use crate::core::seams::AdapterSeam;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// Derives confined `(artifacts_root, tts_cache_root)` siblings next to `stickers_root`
/// (e.g. `data/stickers` -> `data/artifacts`, `data/tts_cache`).
pub(crate) fn media_roots_from_stickers(stickers_root: &Path) -> (PathBuf, PathBuf) {
    let base = stickers_root.parent().unwrap_or(Path::new("data"));
    (base.join("artifacts"), base.join("tts_cache"))
}

/// Multi-platform adapter registry keyed by platform name (`"qq"`, `"telegram"`, `"discord"`,
/// `"webui"`, `"local-sim"`), replacing the legacy single-slot `RwLock<Option<Arc<dyn AdapterSeam>>>`.
#[derive(Clone, Default)]
pub struct AdapterRegistry {
    inner: Arc<RwLock<HashMap<String, Arc<dyn AdapterSeam>>>>,
}

impl AdapterRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_adapter(adapter: Arc<dyn AdapterSeam>) -> Self {
        let reg = Self::new();
        reg.register(adapter);
        reg
    }

    /// Registers (or replaces) the active adapter for `adapter.platform()`.
    pub fn register(&self, adapter: Arc<dyn AdapterSeam>) {
        let key = adapter.platform().to_ascii_lowercase();
        self.inner
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, adapter);
    }

    /// Looks up the adapter registered for `platform` (case-insensitive).
    pub fn get(&self, platform: &str) -> Option<Arc<dyn AdapterSeam>> {
        let key = platform.to_ascii_lowercase();
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
    }

    /// Looks up by `platform`, falling back ONLY to a synthetic in-memory test adapter
    /// (`local-sim` or `mock*`) when exactly one adapter is registered.
    /// Live production adapters (`telegram`, `discord`, `qq`, `onebot`) NEVER receive traffic
    /// addressed to a different platform, and `"webui"` NEVER falls back to any chat adapter.
    pub fn get_or_default(&self, platform: &str) -> Option<Arc<dyn AdapterSeam>> {
        let map = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let key = platform.to_ascii_lowercase();
        if let Some(found) = map.get(&key) {
            return Some(Arc::clone(found));
        }
        if key != "webui"
            && map.len() == 1
            && let Some((only_plat, adapter)) = map.iter().next()
            && (only_plat == "local-sim" || only_plat.starts_with("mock"))
        {
            return Some(Arc::clone(adapter));
        }
        None
    }

    /// Removes the registered adapter for `platform`, returning it if present.
    pub fn unregister(&self, platform: &str) -> Option<Arc<dyn AdapterSeam>> {
        let key = platform.to_ascii_lowercase();
        self.inner
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key)
    }

    /// Returns a sorted list of currently registered platform names.
    pub fn platforms(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        keys.sort();
        keys
    }

    pub fn len(&self) -> usize {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Optional bare-alias mention matcher (without leading `@`, enabled only when `mentionBareAliases = true`):
/// - Requires at least 2 characters so single letters/chars never false-trigger;
/// - Enforces ASCII word boundaries on ASCII-alphanumeric edges (so `"evi"` does NOT match `"evil"` or `"review"`,
///   and `"d指导"` does NOT match `"good指导"`), while allowing CJK-adjacent mentions (`"睡觉了麦麦"`, `"问问小鲸鱼"`).
pub(crate) fn contains_bare_alias(text_lower: &str, alias_raw: &str) -> bool {
    let alias = alias_raw
        .trim()
        .trim_start_matches('@')
        .to_ascii_lowercase();
    if alias.chars().count() < 2 {
        return false;
    }
    let starts_ascii_alnum = alias
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric());
    let ends_ascii_alnum = alias
        .chars()
        .next_back()
        .is_some_and(|c| c.is_ascii_alphanumeric());

    let mut start = 0;
    while let Some(rel) = text_lower[start..].find(&alias) {
        let idx = start + rel;
        let before_ok = if starts_ascii_alnum {
            text_lower[..idx]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
        } else {
            true
        };
        let after_idx = idx + alias.len();
        let after_ok = if ends_ascii_alnum {
            text_lower[after_idx..]
                .chars()
                .next()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
        } else {
            true
        };
        if before_ok && after_ok {
            return true;
        }
        let step = text_lower[idx..].chars().next().map_or(1, char::len_utf8);
        start = idx + step;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::contains_bare_alias;

    #[test]
    fn contains_bare_alias_handles_cjk_mixed_and_ascii_word_boundaries() {
        assert!(contains_bare_alias("睡觉了麦麦", "麦麦"));
        assert!(contains_bare_alias("小鲸鱼帮我查下", "小鲸鱼"));
        assert!(contains_bare_alias("问问d指导", "D指导"));
        assert!(contains_bare_alias("hey evi are you up", "Evi"));
        assert!(contains_bare_alias("evi，晚安", "Evi"));

        // Must NOT false-trigger inside longer ASCII words or single-char aliases
        assert!(!contains_bare_alias("this is evil", "Evi"));
        assert!(!contains_bare_alias("please review this", "Evi"));
        assert!(!contains_bare_alias("good指导一下", "D指导"));
        assert!(!contains_bare_alias("麦", "麦"));
    }
}
