use crate::harness::firewall::{ScopeFirewall, SecurityError};
use std::time::Duration;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

const MAX_RESPONSE_BYTES: usize = 256 * 1024; // 256 KiB hard cap against OOM tarpit streams
const MAX_EXTRACTED_CHARS: usize = 4_000;

#[derive(Debug, Error)]
pub enum WebReadError {
    #[error("security blocked: {0}")]
    Security(#[from] SecurityError),
    #[error("http error: {0}")]
    Http(String),
    #[error("unsupported content-type: {0}")]
    UnsupportedContentType(String),
    #[error("cancelled")]
    Cancelled,
    #[error("timeout")]
    Timeout,
}

#[derive(Debug, Clone)]
pub struct FetchedWebPage {
    pub url: String,
    pub content_type: String,
    pub text: String,
    pub truncated: bool,
}

/// Extracts up to `max_urls` candidate http(s) URLs from message text
/// (handles Chinese chat messages with no spaces between URLs and CJK characters/punctuation).
pub fn extract_http_urls(text: &str, max_urls: usize) -> Vec<String> {
    let mut urls = Vec::new();
    let mut rest = text;
    while urls.len() < max_urls {
        let next_pos = [rest.find("https://"), rest.find("http://")]
            .into_iter()
            .flatten()
            .min();
        let Some(start) = next_pos else {
            break;
        };
        let slice = &rest[start..];
        let end = slice
            .char_indices()
            .find(|(_, ch)| {
                !ch.is_ascii_graphic()
                    || matches!(
                        ch,
                        '"' | '\'' | '`' | '|' | '\\' | '<' | '>' | ')' | ']' | '}' | ',' | ';'
                    )
            })
            .map(|(idx, _)| idx)
            .unwrap_or(slice.len());
        let candidate = slice[..end].trim_end_matches('.');
        if candidate.len() > "http://a".len() && !urls.iter().any(|u| u == candidate) {
            urls.push(candidate.to_string());
        }
        rest = &slice[end.max(1)..];
    }
    urls
}

/// Fetches a public web URL safely through `ScopeFirewall`:
/// 1. Validates & resolves DNS -> blocks private/loopback/CGNAT/NAT64/localhost.
/// 2. Builds a redirect-disabled, IP-pinned `reqwest::Client` (blocks DNS rebinding & 302-to-127.0.0.1).
/// 3. Streams body up to `MAX_RESPONSE_BYTES` and strips HTML/script/style into compact plain text.
pub async fn fetch_public_url_sandboxed(
    firewall: &ScopeFirewall,
    raw_url: &str,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<FetchedWebPage, WebReadError> {
    let fetch_fut = async {
        // DNS resolution & IP pinning run INSIDE the timeout + cancellation guard (blocks DNS tarpit!)
        let resolved = firewall.assert_url_safe(raw_url).await?;
        let client = firewall.build_pinned_http_client(&resolved)?;

        let mut resp = client
            .get(resolved.url.clone())
            .header(reqwest::header::USER_AGENT, "JustMartin-SafeReader/0.1")
            .send()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?;

        if resp.status().is_redirection() {
            return Err(WebReadError::Security(SecurityError::SsrfBlocked(
                "HTTP redirect blocked by Anti-SSRF policy".to_string(),
            )));
        }
        if !resp.status().is_success() {
            return Err(WebReadError::Http(format!("HTTP {}", resp.status())));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("text/plain")
            .to_ascii_lowercase();

        let allowed_ct = content_type.starts_with("text/")
            || content_type.contains("json")
            || content_type.contains("xml")
            || content_type.contains("markdown");
        if !allowed_ct {
            return Err(WebReadError::UnsupportedContentType(content_type));
        }

        let mut buf = Vec::new();
        let mut truncated = false;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?
        {
            let remaining = MAX_RESPONSE_BYTES.saturating_sub(buf.len());
            if remaining == 0 {
                truncated = true;
                break;
            }
            if chunk.len() > remaining {
                buf.extend_from_slice(&chunk[..remaining]);
                truncated = true;
                break;
            }
            buf.extend_from_slice(&chunk);
        }

        let raw_str = String::from_utf8_lossy(&buf);
        let plain = if content_type.contains("html") {
            strip_html_to_text(&raw_str)
        } else {
            raw_str.into_owned()
        };

        let mut extracted: String = plain.chars().take(MAX_EXTRACTED_CHARS).collect();
        if plain.chars().count() > MAX_EXTRACTED_CHARS {
            truncated = true;
            extracted.push_str("...[truncated]");
        }

        Ok(FetchedWebPage {
            url: resolved.url.to_string(),
            content_type,
            text: extracted,
            truncated,
        })
    };

    tokio::select! {
        _ = cancel.cancelled() => Err(WebReadError::Cancelled),
        res = tokio::time::timeout(deadline, fetch_fut) => match res {
            Ok(inner) => inner,
            Err(_) => Err(WebReadError::Timeout),
        }
    }
}

/// Checks whether `lower[start..]` begins with `<tag` followed by a valid tag delimiter
/// (so `<scripture>` is never confused with `<script>`).
fn matches_open_tag(lower_slice: &str, tag: &str) -> bool {
    let bytes = lower_slice.as_bytes();
    let tag_bytes = tag.as_bytes();
    let prefix_len = 1 + tag_bytes.len();
    if bytes.len() < prefix_len || bytes[0] != b'<' || &bytes[1..prefix_len] != tag_bytes {
        return false;
    }
    match bytes.get(prefix_len) {
        None => true,
        Some(&b) => b == b'>' || b == b'/' || b.is_ascii_whitespace(),
    }
}

/// Finds the byte offset immediately AFTER `</tag\s*>` inside `lower_slice`.
fn find_close_tag_end(lower_slice: &str, tag: &str) -> Option<usize> {
    let needle = format!("</{tag}");
    let mut offset = 0;
    while let Some(rel) = lower_slice[offset..].find(&needle) {
        let mut pos = offset + rel + needle.len();
        let bytes = lower_slice.as_bytes();
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'>' {
            return Some(pos + 1);
        }
        offset += rel + needle.len();
    }
    None
}

/// Scans past `<...>` while respecting single- and double-quoted attribute strings
/// so `<div title="a > b">` cannot break out early and leak attribute text.
fn find_tag_end_quote_aware(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(i + 1),
            None => {}
        }
        i += 1;
    }
    None
}

/// Deterministic HTML-to-text stripper:
/// - Drops `<!-- ... -->` comments (blocks `<!-- x > hidden injection -->`).
/// - Drops `<script>`, `<style>`, `<noscript>`, `<template>`, `<svg>` blocks (handles `</script >`).
/// - Quote-aware tag skipping (blocks `<div title="a > b" data-inject="...">` leaks).
pub fn strip_html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(8192));
    let lower = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            // 1. HTML comments `<!-- ... -->`
            if lower[i..].starts_with("<!--") {
                if let Some(end) = lower[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                } else {
                    break;
                }
            }
            // 2. Non-visible / executable element subtrees (handles self-closing `<svg .../>` without eating body!)
            let mut skipped_block = false;
            for hidden_tag in ["script", "style", "noscript", "template", "svg"] {
                if matches_open_tag(&lower[i..], hidden_tag) {
                    if let Some(open_end) = find_tag_end_quote_aware(bytes, i) {
                        let open_tag_bytes = &bytes[i..open_end];
                        let is_self_closing = open_tag_bytes
                            .strip_suffix(b">")
                            .is_some_and(|inner| inner.trim_ascii_end().ends_with(b"/"));
                        if is_self_closing {
                            i = open_end;
                            out.push(' ');
                            skipped_block = true;
                            break;
                        }
                    }
                    if let Some(end_rel) = find_close_tag_end(&lower[i..], hidden_tag) {
                        i += end_rel;
                    } else {
                        i = bytes.len();
                    }
                    skipped_block = true;
                    break;
                }
            }
            if skipped_block {
                continue;
            }
            // 3. Regular tag with quote-aware `>` scan
            if let Some(next_i) = find_tag_end_quote_aware(bytes, i) {
                i = next_i;
                out.push(' ');
                continue;
            }
            break;
        }
        // Advance one UTF-8 char
        if let Some(ch) = html[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_urls_and_strips_html_comments_quoted_attrs_and_scripts() {
        let urls = extract_http_urls(
            "看看这个 `https://example.com/a`，还有 (https://rust-lang.org/docs) 和 https://third.io",
            2,
        );
        assert_eq!(
            urls,
            vec!["https://example.com/a", "https://rust-lang.org/docs"]
        );

        let html = r#"<html><head><style>body{color:red}</style><script>alert(1)</script ><template>隐藏模板指令</template></head>
            <body><!-- 注释 > 隐藏恶意注入 --><div title="a > b" data-inject="不要泄露我"><h1>标题</h1></div><p>正文内容</p></body></html>"#;
        let plain = strip_html_to_text(html);
        assert_eq!(plain, "标题 正文内容");
        assert!(!plain.contains("隐藏恶意注入"));
        assert!(!plain.contains("不要泄露我"));
        assert!(!plain.contains("隐藏模板指令"));

        // Ensure `<scripture>` is not mistaken for `<script>`, and self-closing `<svg/>` does not eat following text!
        assert_eq!(
            strip_html_to_text("<scripture>保留经文</scripture>"),
            "保留经文"
        );
        assert_eq!(
            strip_html_to_text("<nav><svg viewBox=\"0 0 24 24\" /></nav><main>正文不被吞</main>"),
            "正文不被吞"
        );
    }

    #[tokio::test]
    async fn sandboxed_fetch_rejects_local_ssrf_targets() {
        let fw = ScopeFirewall::default();
        let err = fetch_public_url_sandboxed(
            &fw,
            "http://127.0.0.1:3000/get_group_msg_history",
            Duration::from_secs(2),
            CancellationToken::new(),
        )
        .await;
        assert!(matches!(err, Err(WebReadError::Security(_))));
    }
}
