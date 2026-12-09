pub mod discord;
pub mod local_sim;
pub mod onebot_v11;
pub mod telegram;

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
