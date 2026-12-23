//! Pure-Rust recurring Cron & IANA/fixed-offset timezone scheduling engine (RFC-0004 Pillar 1).
//!
//! Uses `croner` (with `jiff` backend, zero `chrono`) and `jiff::tz::TimeZone` (`tzdb-bundle-platform`)
//! so both fixed `UTC±HH:MM` offsets and full IANA DST timezones (e.g. `Asia/Shanghai`, `America/New_York`)
//! work consistently across Windows and Linux with strictly monotonic UTC scheduling.

use croner::Cron;
use jiff::Timestamp;
use jiff::tz::{Offset, TimeZone};
use std::str::FromStr;

/// Formats a normalized timezone spec from optional IANA name or fixed `timezoneOffsetHours`.
pub fn format_tz_spec(iana: Option<&str>, offset_hours: Option<i8>) -> String {
    if let Some(raw) = iana.map(str::trim).filter(|s| !s.is_empty())
        && resolve_timezone(raw).is_ok()
    {
        return raw.to_string();
    }
    let clamped = offset_hours.unwrap_or(0).clamp(-12, 14);
    format!("UTC{clamped:+03}:00")
}

/// Resolves an IANA timezone name (e.g. `"Asia/Shanghai"`, `"America/New_York"`) or fixed UTC
/// offset (`"UTC"`, `"UTC+8"`, `"UTC+08:00"`, `"UTC-05:30"`, `"+08:00"`) into a `jiff::tz::TimeZone`.
pub fn resolve_timezone(tz_spec: &str) -> Result<TimeZone, String> {
    let trimmed = tz_spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("utc") || trimmed == "Z" {
        return Ok(TimeZone::UTC);
    }
    if let Some(rest) = trimmed
        .strip_prefix("UTC")
        .or_else(|| trimmed.strip_prefix("utc"))
        .or_else(|| trimmed.strip_prefix("GMT"))
        .or_else(|| trimmed.strip_prefix("gmt"))
        && let Some(tz) = parse_fixed_offset_tz(rest)
    {
        return Ok(tz);
    }
    if (trimmed.starts_with('+') || trimmed.starts_with('-'))
        && let Some(tz) = parse_fixed_offset_tz(trimmed)
    {
        return Ok(tz);
    }
    TimeZone::get(trimmed).map_err(|e| format!("invalid timezone `{trimmed}`: {e}"))
}

fn parse_fixed_offset_tz(raw: &str) -> Option<TimeZone> {
    let s = raw.trim();
    if s.is_empty() {
        return Some(TimeZone::UTC);
    }
    let (sign, digits) = if let Some(r) = s.strip_prefix('+') {
        (1_i32, r)
    } else {
        (-1_i32, s.strip_prefix('-')?)
    };
    let (hours, mins) = if let Some((h, m)) = digits.split_once(':') {
        (h.parse::<i32>().ok()?, m.parse::<i32>().ok()?)
    } else {
        (digits.parse::<i32>().ok()?, 0_i32)
    };
    if !(0..=14).contains(&hours) || !(0..=59).contains(&mins) {
        return None;
    }
    let total_secs = sign * (hours * 3_600 + mins * 60);
    let offset = Offset::from_seconds(total_secs).ok()?;
    Some(TimeZone::fixed(offset))
}

/// Parses a strict 5-field standard cron expression (`min hour dom month dow`),
/// rejecting 6-field/second-level schedules to prevent high-frequency spam.
pub fn parse_five_field_cron(expr: &str) -> Result<Cron, String> {
    let trimmed = expr.trim();
    let fields: Vec<&str> = trimmed.split_whitespace().collect();
    if fields.len() != 5 {
        return Err(format!(
            "cron_expr must have exactly 5 fields (`min hour dom month dow`), got {} in `{trimmed}`",
            fields.len()
        ));
    }
    Cron::from_str(trimmed).map_err(|e| format!("invalid cron expression `{trimmed}`: {e}"))
}

/// Computes the next UTC millisecond strictly after `after_utc_ms` for `cron_expr` in `tz_spec`.
///
/// Guarantees strict UTC monotonicity across autumn DST fall-back overlaps (never double-firing
/// the same wall-clock minute twice) and safely advances over spring DST non-existent hours.
pub fn next_cron_after(cron_expr: &str, tz_spec: &str, after_utc_ms: i64) -> Result<i64, String> {
    let cron = parse_five_field_cron(cron_expr)?;
    let tz = resolve_timezone(tz_spec)?;
    let mut probe_ms = after_utc_ms;
    for _ in 0..4 {
        let ts = Timestamp::from_millisecond(probe_ms)
            .map_err(|e| format!("invalid timestamp {probe_ms}: {e}"))?;
        let zoned = ts.to_zoned_datetime(tz.clone());
        let next = cron
            .find_next_occurrence(&zoned, false)
            .map_err(|e| format!("no future occurrence for `{cron_expr}`: {e}"))?;
        let next_ms = next.timestamp().as_millisecond();
        if next_ms > after_utc_ms {
            return Ok(next_ms);
        }
        // Autumn DST overlap safety: step forward 60s in UTC and retry so UTC always advances.
        probe_ms = probe_ms.saturating_add(60_000);
    }
    Err(format!(
        "failed to compute strictly monotonic next occurrence for `{cron_expr}` in `{tz_spec}`"
    ))
}

/// Validates a 5-field cron expression against `min_interval_secs` by inspecting up to 8 consecutive
/// occurrences (catching bursty patterns like `0,5 9 * * *` even when `now` is `09:01`) and returns
/// the first firing timestamp in UTC milliseconds.
pub fn validate_cron_and_first_run(
    cron_expr: &str,
    tz_spec: &str,
    now_utc_ms: i64,
    min_interval_secs: u64,
) -> Result<i64, String> {
    let first = next_cron_after(cron_expr, tz_spec, now_utc_ms)?;
    let min_ms = i64::try_from(min_interval_secs.saturating_mul(1_000)).unwrap_or(i64::MAX);
    let mut prev = first;
    for _ in 0..7 {
        let next = match next_cron_after(cron_expr, tz_spec, prev) {
            Ok(ms) => ms,
            Err(_) => break,
        };
        let gap_ms = next.saturating_sub(prev);
        if gap_ms < min_ms {
            return Err(format!(
                "cron interval ({}s) is shorter than minimum allowed ({min_interval_secs}s)",
                gap_ms / 1_000
            ));
        }
        prev = next;
    }
    Ok(first)
}

/// Formats a UTC millisecond timestamp as a human-readable local datetime string in `tz_spec`.
pub fn format_local_datetime(utc_ms: i64, tz_spec: &str) -> String {
    let tz = resolve_timezone(tz_spec).unwrap_or(TimeZone::UTC);
    match Timestamp::from_millisecond(utc_ms) {
        Ok(ts) => {
            let z = ts.to_zoned_datetime(tz);
            format!(
                "{:04}-{:02}-{:02} {:02}:{:02} ({})",
                z.year(),
                z.month(),
                z.day(),
                z.hour(),
                z.minute(),
                tz_spec
            )
        }
        Err(_) => format!("{utc_ms}ms ({tz_spec})"),
    }
}

/// `"Wed 2026-12-23 22:43"` in `tz`. The weekday helps a model work out "on Friday".
pub fn local_minute(utc_ms: i64, tz: &TimeZone) -> String {
    Timestamp::from_millisecond(utc_ms)
        .map(|t| {
            t.to_zoned_datetime(tz.clone())
                .strftime("%a %Y-%m-%d %H:%M")
                .to_string()
        })
        .unwrap_or_default()
}

/// When the quiet hours covering `utc_ms` end, or `None` outside quiet hours.
pub fn quiet_hours_end(utc_ms: i64, tz_spec: &str, start: u8, end: u8) -> Option<i64> {
    const HOUR_MS: i64 = 3_600_000;
    let is_quiet = |ts: i64| {
        local_hour_in_tz(ts, tz_spec).is_some_and(|h| {
            if start > end {
                h >= start || h < end
            } else {
                h >= start && h < end
            }
        })
    };
    if !is_quiet(utc_ms) {
        return None;
    }
    let local = Timestamp::from_millisecond(utc_ms)
        .ok()?
        .to_zoned_datetime(resolve_timezone(tz_spec).ok()?);
    let into_hour = i64::from(local.minute()) * 60_000 + i64::from(local.second()) * 1_000;
    (1..=24)
        .map(|h| utc_ms - into_hour + h * HOUR_MS)
        .find(|ts| !is_quiet(*ts))
}

/// Returns the local hour (`0..=23`) of `utc_ms` in an IANA or fixed-offset timezone (`tz_spec`),
/// automatically honoring DST transitions via `jiff`.
pub fn local_hour_in_tz(utc_ms: i64, tz_spec: &str) -> Option<u8> {
    let tz = resolve_timezone(tz_spec).ok()?;
    let z = Timestamp::from_millisecond(utc_ms)
        .ok()?
        .to_zoned_datetime(tz);
    u8::try_from(z.hour()).ok()
}

/// Rough local time as a person would put it, e.g. `"Friday evening"`.
pub fn local_day_part(utc_ms: i64, tz_spec: &str) -> Option<String> {
    let tz = resolve_timezone(tz_spec).ok()?;
    let z = Timestamp::from_millisecond(utc_ms)
        .ok()?
        .to_zoned_datetime(tz);
    let part = match z.hour() {
        5..=11 => "morning",
        12..=16 => "afternoon",
        17..=21 => "evening",
        _ => "night",
    };
    Some(format!("{:?} {part}", z.weekday()))
}

/// Formats a DST-aware 15-minute coarse timestamp in an IANA or fixed-offset timezone (`tz_spec`)
/// for Zone 4 `<runtime_context_readonly>` and `SlowWorker` `<current_time>`.
pub fn coarse_15m_timestamp_in_tz(utc_ms: i64, tz_spec: &str) -> Option<String> {
    let tz = resolve_timezone(tz_spec).ok()?;
    let ts = Timestamp::from_millisecond(utc_ms).ok()?;
    let z = ts.to_zoned_datetime(tz);
    let u = ts.to_zoned_datetime(TimeZone::UTC);
    let local_min = (z.minute().max(0) / 15) * 15;
    let utc_min = (u.minute().max(0) / 15) * 15;
    let weekday = match z.weekday() {
        jiff::civil::Weekday::Sunday => "Sun",
        jiff::civil::Weekday::Monday => "Mon",
        jiff::civil::Weekday::Tuesday => "Tue",
        jiff::civil::Weekday::Wednesday => "Wed",
        jiff::civil::Weekday::Thursday => "Thu",
        jiff::civil::Weekday::Friday => "Fri",
        jiff::civil::Weekday::Saturday => "Sat",
    };
    Some(format!(
        "{:04}-{:02}-{:02} {:02}:{:02} {} {} (UTC {:02}:{:02})",
        z.year(),
        z.month(),
        z.day(),
        z.hour(),
        local_min,
        weekday,
        tz_spec.trim(),
        u.hour(),
        utc_min
    ))
}

/// Derives a concise human-typable short reminder ID (e.g. `rem-7f3a9c`) from a full UUID `task_id`.
pub fn derive_reminder_short_id(task_id: &str) -> String {
    let body = task_id.strip_prefix("rem-").unwrap_or(task_id);
    let compact: String = body
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(6)
        .collect();
    if compact.is_empty() {
        task_id.chars().take(10).collect()
    } else {
        format!("rem-{compact}")
    }
}

/// Rejects mass-ping or malformed platform actor IDs at the System 0 boundary.
pub fn is_valid_mention_actor_id(platform: &str, actor_id: &str) -> bool {
    let trimmed = actor_id.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "all" | "everyone" | "here" | "channel" | "0" | "@all" | "@everyone" | "@here"
    ) {
        return false;
    }
    if trimmed.chars().any(|c| {
        c.is_control() || c.is_whitespace() || matches!(c, '<' | '>' | '[' | ']' | ',' | '&' | '"')
    }) {
        return false;
    }
    match platform {
        "qq" | "telegram" | "discord" => trimmed.chars().all(|c| c.is_ascii_digit()),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_hours_end_on_the_hour_across_midnight() {
        let at = |s: &str| s.parse::<Timestamp>().unwrap().as_millisecond();
        let end = |ts: &str| quiet_hours_end(at(ts), "Asia/Shanghai", 23, 9);
        // 23:40, 01:10 and 12:00 in Shanghai.
        assert_eq!(
            end("2026-03-11T15:40:20Z"),
            Some(at("2026-03-12T01:00:00Z"))
        );
        assert_eq!(
            end("2026-03-11T17:10:00Z"),
            Some(at("2026-03-12T01:00:00Z"))
        );
        assert_eq!(end("2026-03-11T04:00:00Z"), None);
        assert_eq!(
            quiet_hours_end(at("2026-03-11T04:00:00Z"), "UTC", 0, 0),
            None
        );
    }

    #[test]
    fn parses_fixed_and_iana_timezones_and_rejects_invalid() {
        assert!(resolve_timezone("UTC").is_ok());
        assert!(resolve_timezone("UTC+8").is_ok());
        assert!(resolve_timezone("UTC+08:00").is_ok());
        assert!(resolve_timezone("UTC-05:00").is_ok());
        assert!(resolve_timezone("Asia/Shanghai").is_ok());
        assert!(resolve_timezone("America/New_York").is_ok());
        assert!(resolve_timezone("Europe/Madrid").is_ok());
        assert!(resolve_timezone("Mars/Olympus_Mons").is_err());
        assert_eq!(
            format_tz_spec(Some("Asia/Shanghai"), Some(8)),
            "Asia/Shanghai"
        );
        assert_eq!(format_tz_spec(Some("Invalid/Zone"), Some(8)), "UTC+08:00");
        assert_eq!(format_tz_spec(None, Some(-5)), "UTC-05:00");
    }

    #[test]
    fn enforces_five_fields_and_catches_bursty_sub_interval_crons() {
        let now_ms = 1_765_270_860_000_i64; // 2025-12-09 09:01 UTC
        assert!(parse_five_field_cron("*/5 * * * * *").is_err());
        assert!(validate_cron_and_first_run("*/5 * * * *", "UTC+08:00", now_ms, 900).is_err());
        // Bursty `0,5 9 * * *` when `now` is 09:01: next gap is 23h55m, but the FOLLOWING gap is 5m -> MUST reject!
        assert!(validate_cron_and_first_run("0,5 9 * * *", "UTC", now_ms, 900).is_err());
        // Daily 09:00 UTC+8 passes cleanly
        let first = validate_cron_and_first_run("0 9 * * *", "UTC+08:00", now_ms, 900).unwrap();
        assert!(first > now_ms);
    }

    #[test]
    fn dst_spring_gap_and_autumn_fallback_remain_strictly_monotonic() {
        // America/New_York spring forward: 2026-03-08 02:00 jumps to 03:00 (02:30 does not exist)
        let before_spring = "2026-03-08T06:00:00Z"
            .parse::<Timestamp>()
            .unwrap()
            .as_millisecond();
        let spring_next = next_cron_after("30 2 * * *", "America/New_York", before_spring).unwrap();
        assert!(spring_next > before_spring);

        // America/New_York fall back: 2026-11-01 01:30 occurs TWICE (05:30Z EDT and 06:30Z EST)
        let before_fall = "2026-11-01T05:00:00Z"
            .parse::<Timestamp>()
            .unwrap()
            .as_millisecond();
        let fire1 = next_cron_after("30 1 * * *", "America/New_York", before_fall).unwrap();
        let fire2 = next_cron_after("30 1 * * *", "America/New_York", fire1).unwrap();
        assert!(fire1 > before_fall);
        assert!(
            fire2 - fire1 >= 23 * 3_600_000,
            "autumn DST fallback must not double-fire on same night: gap={}s",
            (fire2 - fire1) / 1_000
        );
    }

    #[test]
    fn blocks_mass_ping_and_non_digit_platform_mentions() {
        assert!(!is_valid_mention_actor_id("qq", "all"));
        assert!(!is_valid_mention_actor_id("qq", "0"));
        assert!(!is_valid_mention_actor_id("discord", "everyone"));
        assert!(!is_valid_mention_actor_id("discord", "here"));
        assert!(!is_valid_mention_actor_id("qq", "123,qq=all"));
        assert!(is_valid_mention_actor_id("qq", "123723119"));
        assert!(is_valid_mention_actor_id("telegram", "987654321"));
        assert!(is_valid_mention_actor_id("discord", "123456789012345678"));
    }
}
