use crate::harness::firewall::{ScopeFirewall, SecurityError};
use std::time::Duration;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

const MAX_RESPONSE_BYTES: usize = 256 * 1024; // 256 KiB hard cap against OOM tarpit streams
const MAX_EXTRACTED_CHARS: usize = 4_000;
pub const MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB hard cap for System-0 Vision downloads
pub const MAX_AUDIO_BYTES: usize = 10 * 1024 * 1024; // 10 MiB hard cap for optional STT audio downloads
pub const MAX_AUDIO_DURATION_SECS: u32 = 300; // 5 min cap for automatic voice transcription

/// Optional OpenAI/Groq Whisper-compatible Speech-to-Text endpoint configuration.
#[derive(Debug, Clone)]
pub struct SttConfig {
    pub endpoint: String,
    pub api_key: Option<String>,
    pub model: String,
    pub language: Option<String>,
}

/// Sniffs actual image container magic bytes (`JPEG`, `PNG`, `GIF`, `WebP`) rather than blindly
/// trusting HTTP `Content-Type` headers (handles Tencent CDN `application/octet-stream` safely
/// while rejecting HTML/JSON error pages such as invalid-rkey responses and disguised SVGs).
pub fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        Some("image/jpeg")
    } else if bytes.len() >= 8 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        Some("image/png")
    } else if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Pure-Rust zero-dependency RFC 4648 base64 decoder (`unsafe_code = "forbid"` safe).
pub fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let cleaned: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        return Some(Vec::new());
    }
    if !cleaned.len().is_multiple_of(4) {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return None;
        }
    }
    Some(out)
}

/// Pure-Rust zero-dependency RFC 4648 base64 encoder (`unsafe_code = "forbid"` safe).
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Downloads a public image IN SYSTEM 0 using `ScopeFirewall`'s IP-pinned, redirect-disabled,
/// no-proxy HTTP client, validates `image/*` Content-Type and `<= max_bytes`, and encodes to
/// `data:<mime>;base64,<b64>` so downstream Vision LLMs NEVER receive raw untrusted URLs
/// (eliminates DNS-rebinding & 302-redirect SSRF against self-hosted VLM endpoints!).
pub async fn fetch_public_image_as_data_uri(
    firewall: &ScopeFirewall,
    raw_url: &str,
    max_bytes: usize,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<(String, String), WebReadError> {
    let fetch_fut = async {
        let resolved = firewall.assert_url_safe(raw_url).await?;
        let client = firewall.build_pinned_http_client(&resolved)?;

        let mut resp = client
            .get(resolved.url.clone())
            .header(reqwest::header::USER_AGENT, "JustMartin-SafeVision/0.1")
            .send()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?;

        if resp.status().is_redirection() {
            return Err(WebReadError::Security(SecurityError::SsrfBlocked(
                "HTTP redirect blocked by Anti-SSRF image policy".to_string(),
            )));
        }
        if !resp.status().is_success() {
            return Err(WebReadError::Http(format!("HTTP {}", resp.status())));
        }

        let raw_ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let header_allowed = matches!(
            raw_ct.as_str(),
            "" | "application/octet-stream"
                | "binary/octet-stream"
                | "image/jpeg"
                | "image/jpg"
                | "image/png"
                | "image/webp"
                | "image/gif"
        );
        if !header_allowed {
            return Err(WebReadError::UnsupportedContentType(raw_ct));
        }

        let mut buf = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?
        {
            if buf.len().saturating_add(chunk.len()) > max_bytes {
                return Err(WebReadError::Http(format!(
                    "image exceeds {max_bytes}-byte safety cap"
                )));
            }
            buf.extend_from_slice(&chunk);
        }
        if buf.is_empty() {
            return Err(WebReadError::Http("empty image body".to_string()));
        }
        // Always verify actual magic bytes so Tencent CDN `application/octet-stream` passes
        // while fake-header JSON/HTML error pages (`invalid rkey`) and SVGs are hard-rejected!
        let Some(mime) = sniff_image_mime(&buf) else {
            return Err(WebReadError::UnsupportedContentType(if raw_ct.is_empty() {
                "unrecognized image magic bytes".to_string()
            } else {
                format!("{raw_ct} (invalid image magic bytes)")
            }));
        };
        let data_uri = format!("data:{mime};base64,{}", encode_base64(&buf));
        Ok((mime.to_string(), data_uri))
    };

    tokio::select! {
        _ = cancel.cancelled() => Err(WebReadError::Cancelled),
        res = tokio::time::timeout(deadline, fetch_fut) => match res {
            Ok(inner) => inner,
            Err(_) => Err(WebReadError::Timeout),
        }
    }
}

/// Downloads raw attachment / short-video bytes from a public `http(s)://` URL using `ScopeFirewall`'s
/// IP-pinned, redirect-blocked, no-proxy HTTP client up to `max_bytes`.
/// Strictly rejects `file://`, private/loopback/metadata IPs, and HTTP redirects.
pub async fn fetch_public_bytes_sandboxed(
    firewall: &ScopeFirewall,
    raw_url: &str,
    max_bytes: usize,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<(Option<String>, Vec<u8>), WebReadError> {
    let trimmed = raw_url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(WebReadError::Security(SecurityError::SsrfBlocked(
            "only public http(s):// URLs are allowed for attachment download".to_string(),
        )));
    }
    let fetch_fut = async {
        let resolved = firewall.assert_url_safe(trimmed).await?;
        let client = firewall.build_pinned_http_client(&resolved)?;
        let mut resp = client
            .get(resolved.url.clone())
            .header(reqwest::header::USER_AGENT, "JustMartin-SafeAttachment/0.1")
            .send()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?;

        if resp.status().is_redirection() {
            return Err(WebReadError::Security(SecurityError::SsrfBlocked(
                "HTTP redirect blocked by Anti-SSRF attachment policy".to_string(),
            )));
        }
        if !resp.status().is_success() {
            return Err(WebReadError::Http(format!("HTTP {}", resp.status())));
        }
        if let Some(cl) = resp.content_length()
            && cl as usize > max_bytes
        {
            return Err(WebReadError::Http(format!(
                "attachment exceeds {max_bytes}-byte safety cap"
            )));
        }
        let mime_hdr = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|ct| ct.split(';').next().unwrap_or("").trim().to_ascii_lowercase())
            .filter(|ct| !ct.is_empty());

        let mut buf = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?
        {
            if buf.len().saturating_add(chunk.len()) > max_bytes {
                return Err(WebReadError::Http(format!(
                    "attachment exceeds {max_bytes}-byte safety cap"
                )));
            }
            buf.extend_from_slice(&chunk);
        }
        if buf.is_empty() {
            return Err(WebReadError::Http("empty attachment body".to_string()));
        }
        Ok((mime_hdr, buf))
    };

    tokio::select! {
        _ = cancel.cancelled() => Err(WebReadError::Cancelled),
        res = tokio::time::timeout(deadline, fetch_fut) => match res {
            Ok(inner) => inner,
            Err(_) => Err(WebReadError::Timeout),
        }
    }
}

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
            let mut body = strip_html_to_text(&raw_str);
            let mut card_opt = unfurl_html_metadata(&resolved.url, &raw_str);
            let needs_oembed = card_opt
                .as_ref()
                .is_none_or(|c| c.title.is_none() || c.author.is_none());
            if needs_oembed && oembed_endpoint_for_url(&resolved.url).is_some() {
                let oembed_deadline = deadline.min(Duration::from_secs(3));
                if let Ok(Some(oembed_card)) =
                    fetch_pinned_oembed_card(firewall, &resolved.url, oembed_deadline, cancel.clone())
                        .await
                {
                    match card_opt.as_mut() {
                        Some(existing) => {
                            if existing.title.is_none() {
                                existing.title = oembed_card.title;
                            }
                            if existing.author.is_none() {
                                existing.author = oembed_card.author;
                            }
                        }
                        None => card_opt = Some(oembed_card),
                    }
                }
            }
            if let Some(card) = card_opt {
                let header = card.format_summary();
                if !header.is_empty() {
                    body = format!("{header}\n\n{body}");
                }
            } else if is_js_heavy_social_host(&resolved.url) && body.chars().count() < 240 {
                body = format!(
                    "[Unfurl Note] JS-heavy social link ({}); delegate to a user-configured Playwright/Unfurler MCP if fuller content is needed.\n\n{body}",
                    resolved.url.host_str().unwrap_or("social")
                );
            }
            body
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

/// Structured metadata card extracted deterministically from HTML JSON-LD, OpenGraph, academic
/// citation tags, or SSRF-pinned oEmbed endpoints (RFC-0005 §4.4).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnfurledLinkCard {
    pub site: String,
    pub title: Option<String>,
    pub author: Option<String>,
    pub published: Option<String>,
    pub description: Option<String>,
    pub identifier: Option<String>,
}

impl UnfurledLinkCard {
    pub fn is_meaningful(&self) -> bool {
        self.title.as_deref().is_some_and(|s| !s.trim().is_empty())
            || self
                .description
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
    }

    pub fn format_summary(&self) -> String {
        if !self.is_meaningful() {
            return String::new();
        }
        let mut lines = Vec::new();
        let site_label = if self.site.is_empty() {
            "Web"
        } else {
            self.site.as_str()
        };
        if let Some(ref title) = self.title {
            if let Some(ref id) = self.identifier {
                lines.push(format!("[Unfurled {site_label} | {id}] {title}"));
            } else {
                lines.push(format!("[Unfurled {site_label}] {title}"));
            }
        } else if let Some(ref id) = self.identifier {
            lines.push(format!("[Unfurled {site_label} | {id}]"));
        }
        let mut meta = Vec::new();
        if let Some(ref author) = self.author {
            meta.push(format!("author: {author}"));
        }
        if let Some(ref published) = self.published {
            meta.push(format!("date: {published}"));
        }
        if !meta.is_empty() {
            lines.push(meta.join(" | "));
        }
        if let Some(ref desc) = self.description {
            let clipped: String = desc.chars().take(420).collect();
            lines.push(format!("summary: {clipped}"));
        }
        lines.join("\n")
    }
}

/// Returns true for JS-heavy social domains where static HTML often lacks full post content and
/// optional user-configured Playwright/Unfurler MCP delegation should be hinted.
pub fn is_js_heavy_social_host(url: &url::Url) -> bool {
    let host = url.host_str().unwrap_or("").to_ascii_lowercase();
    matches!(
        host.as_str(),
        "douyin.com"
            | "www.douyin.com"
            | "v.douyin.com"
            | "xiaohongshu.com"
            | "www.xiaohongshu.com"
            | "xhslink.com"
            | "x.com"
            | "www.x.com"
            | "twitter.com"
            | "www.twitter.com"
    )
}

/// Returns the public oEmbed JSON URL for supported video hosts (`YouTube`) to be fetched
/// strictly through `ScopeFirewall` IP-pinned anti-SSRF clients.
pub fn oembed_endpoint_for_url(url: &url::Url) -> Option<String> {
    let host = url.host_str()?.to_ascii_lowercase();
    if matches!(
        host.as_str(),
        "youtube.com" | "www.youtube.com" | "m.youtube.com" | "youtu.be"
    ) {
        let mut encoded = url::Url::parse("https://www.youtube.com/oembed").ok()?;
        encoded
            .query_pairs_mut()
            .append_pair("url", url.as_str())
            .append_pair("format", "json");
        return Some(encoded.to_string());
    }
    None
}

/// Extracts an [`UnfurledLinkCard`] deterministically from HTML `<meta>` (OpenGraph / arXiv
/// citation) and `<script type="application/ld+json">` JSON-LD blocks, with platform-aware
/// handling for GitHub, arXiv, Bilibili, and YouTube.
pub fn unfurl_html_metadata(url: &url::Url, html: &str) -> Option<UnfurledLinkCard> {
    let host = url.host_str().unwrap_or("").to_ascii_lowercase();
    let mut card = UnfurledLinkCard::default();

    // 1. Platform identifier & site label hints from URL structure.
    if host == "github.com" || host == "www.github.com" {
        card.site = "GitHub".to_string();
        let segs: Vec<&str> = url
            .path_segments()
            .map(|s| s.filter(|p| !p.is_empty()).collect())
            .unwrap_or_default();
        if segs.len() >= 2 {
            card.identifier = Some(format!("{}/{}", segs[0], segs[1]));
        }
    } else if host == "arxiv.org" || host == "www.arxiv.org" {
        card.site = "arXiv".to_string();
        let segs: Vec<&str> = url
            .path_segments()
            .map(|s| s.filter(|p| !p.is_empty()).collect())
            .unwrap_or_default();
        if segs.len() >= 2 && (segs[0] == "abs" || segs[0] == "pdf") {
            card.identifier = Some(format!("arXiv:{}", segs[1].trim_end_matches(".pdf")));
        }
    } else if host.ends_with("bilibili.com") {
        card.site = "Bilibili".to_string();
        let segs: Vec<&str> = url
            .path_segments()
            .map(|s| s.filter(|p| !p.is_empty()).collect())
            .unwrap_or_default();
        if let Some(bv) = segs
            .iter()
            .find(|s| s.starts_with("BV") || s.starts_with("bv") || s.starts_with("av"))
        {
            card.identifier = Some((*bv).to_string());
        }
    } else if matches!(
        host.as_str(),
        "youtube.com" | "www.youtube.com" | "m.youtube.com" | "youtu.be"
    ) {
        card.site = "YouTube".to_string();
        if host == "youtu.be" {
            if let Some(vid) = url.path_segments().and_then(|mut s| s.next())
                && !vid.is_empty()
            {
                card.identifier = Some(vid.to_string());
            }
        } else if let Some((_, v)) = url.query_pairs().find(|(k, _)| k == "v")
            && !v.is_empty()
        {
            card.identifier = Some(v.into_owned());
        }
    }

    // 2. Parse `<meta ...>` tags (OpenGraph, academic citation_*, standard description/author).
    let mut citation_authors: Vec<String> = Vec::new();
    for tag in extract_meta_tags(html) {
        let key = tag
            .get("property")
            .or_else(|| tag.get("name"))
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let Some(raw_val) = tag.get("content").map(|s| decode_basic_html_entities(s)) else {
            continue;
        };
        let val = raw_val.split_whitespace().collect::<Vec<_>>().join(" ");
        if val.is_empty() {
            continue;
        }
        match key.as_str() {
            "og:site_name" if card.site.is_empty() => card.site = val,
            "og:title" | "twitter:title" | "citation_title" => {
                if card.title.is_none() || key == "citation_title" {
                    card.title = Some(val);
                }
            }
            "og:description" | "twitter:description" | "description" => {
                if card.description.is_none() || key == "og:description" {
                    card.description = Some(val);
                }
            }
            "article:published_time" | "citation_date" | "citation_online_date" => {
                if card.published.is_none() {
                    card.published = Some(val);
                }
            }
            "author" | "article:author" => {
                if card.author.is_none() {
                    card.author = Some(val);
                }
            }
            "citation_author" => {
                if citation_authors.len() < 4 {
                    citation_authors.push(val);
                }
            }
            "citation_arxiv_id" if card.identifier.is_none() => {
                card.identifier = Some(format!("arXiv:{val}"));
            }
            _ => {}
        }
    }
    if !citation_authors.is_empty() {
        card.author = Some(citation_authors.join(", "));
    }

    // 3. Parse `<script type="application/ld+json">` JSON-LD structured payloads.
    for json_blob in extract_json_ld_blocks(html) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&json_blob) {
            merge_json_ld_into_card(&val, &mut card);
        }
    }

    if card.is_meaningful() {
        Some(card)
    } else {
        None
    }
}

/// Optionally fetches and parses an SSRF-pinned oEmbed JSON card (e.g. YouTube).
pub async fn fetch_pinned_oembed_card(
    firewall: &ScopeFirewall,
    target_url: &url::Url,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<Option<UnfurledLinkCard>, WebReadError> {
    let Some(oembed_url) = oembed_endpoint_for_url(target_url) else {
        return Ok(None);
    };
    let page = Box::pin(fetch_public_url_sandboxed(
        firewall,
        &oembed_url,
        deadline,
        cancel,
    ))
    .await?;
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&page.text) else {
        return Ok(None);
    };
    let card = UnfurledLinkCard {
        site: val["provider_name"]
            .as_str()
            .unwrap_or("oEmbed")
            .to_string(),
        title: val["title"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
        author: val["author_name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        published: None,
        description: None,
        identifier: None,
    };
    Ok(if card.is_meaningful() { Some(card) } else { None })
}

fn extract_meta_tags(html: &str) -> Vec<std::collections::HashMap<String, String>> {
    let mut out = Vec::new();
    let lower = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("<meta") {
        let start = pos + rel;
        if !matches_open_tag(&lower[start..], "meta") {
            pos = start + 5;
            continue;
        }
        let Some(end) = find_tag_end_quote_aware(bytes, start) else {
            break;
        };
        let tag_str = &html[start..end];
        out.push(parse_html_attrs(tag_str));
        pos = end;
        if out.len() >= 128 {
            break;
        }
    }
    out
}

fn parse_html_attrs(tag: &str) -> std::collections::HashMap<String, String> {
    let mut attrs = std::collections::HashMap::new();
    let inner = tag
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim_end_matches('/');
    let mut chars = inner.char_indices().peekable();
    // Skip tag name (`meta`)
    while let Some(&(_, c)) = chars.peek() {
        if c.is_whitespace() {
            break;
        }
        chars.next();
    }
    while let Some(&(i, c)) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        let key_start = i;
        let mut key_end = i;
        while let Some(&(j, ch)) = chars.peek() {
            if ch == '=' || ch.is_whitespace() {
                break;
            }
            key_end = j + ch.len_utf8();
            chars.next();
        }
        let key = inner[key_start..key_end].trim().to_ascii_lowercase();
        while let Some(&(_, ch)) = chars.peek() {
            if ch.is_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if !matches!(chars.peek(), Some(&(_, '='))) {
            continue;
        }
        chars.next(); // consume '='
        while let Some(&(_, ch)) = chars.peek() {
            if ch.is_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        let val = match chars.peek().copied() {
            Some((_, q @ ('"' | '\''))) => {
                chars.next();
                let v_start = chars.peek().map(|(idx, _)| *idx).unwrap_or(inner.len());
                let mut v_end = v_start;
                for (j, ch) in chars.by_ref() {
                    if ch == q {
                        break;
                    }
                    v_end = j + ch.len_utf8();
                }
                inner[v_start..v_end].to_string()
            }
            Some((v_start, _)) => {
                let mut v_end = v_start;
                while let Some(&(j, ch)) = chars.peek() {
                    if ch.is_whitespace() {
                        break;
                    }
                    v_end = j + ch.len_utf8();
                    chars.next();
                }
                inner[v_start..v_end].to_string()
            }
            None => String::new(),
        };
        if !key.is_empty() {
            attrs.insert(key, val);
        }
    }
    attrs
}

fn extract_json_ld_blocks(html: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("<script") {
        let start = pos + rel;
        if !matches_open_tag(&lower[start..], "script") {
            pos = start + 7;
            continue;
        }
        let Some(open_end) = find_tag_end_quote_aware(bytes, start) else {
            break;
        };
        let open_tag_lower = &lower[start..open_end];
        let Some(close_rel) = lower[open_end..].find("</script") else {
            break;
        };
        let body_end = open_end + close_rel;
        if open_tag_lower.contains("ld+json") {
            let blob = html[open_end..body_end].trim();
            if !blob.is_empty() && blob.len() <= 32_768 {
                out.push(blob.to_string());
            }
        }
        pos = body_end + 8;
        if out.len() >= 8 {
            break;
        }
    }
    out
}

fn merge_json_ld_into_card(val: &serde_json::Value, card: &mut UnfurledLinkCard) {
    if let Some(arr) = val.as_array() {
        for item in arr {
            merge_json_ld_into_card(item, card);
        }
        return;
    }
    let Some(obj) = val.as_object() else {
        return;
    };
    if let Some(graph) = obj.get("@graph") {
        merge_json_ld_into_card(graph, card);
    }
    if card.title.is_none() {
        card.title = obj
            .get("headline")
            .or_else(|| obj.get("name"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }
    if card.description.is_none() {
        card.description = obj
            .get("description")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }
    if card.published.is_none() {
        card.published = obj
            .get("datePublished")
            .or_else(|| obj.get("uploadDate"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }
    if card.author.is_none()
        && let Some(a) = obj.get("author")
    {
        let name = a
            .as_str()
            .map(str::to_string)
            .or_else(|| a.get("name").and_then(|v| v.as_str()).map(str::to_string))
            .or_else(|| {
                a.as_array().map(|arr| {
                    arr.iter()
                        .filter_map(|x| {
                            x.as_str()
                                .or_else(|| x.get("name").and_then(|v| v.as_str()))
                        })
                        .take(4)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
            });
        card.author = name.filter(|s| !s.trim().is_empty());
    }
}

fn decode_basic_html_entities(raw: &str) -> String {
    raw.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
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

        let img_err = fetch_public_image_as_data_uri(
            &fw,
            "http://127.0.0.1:3000/secret.png",
            MAX_IMAGE_BYTES,
            Duration::from_secs(2),
            CancellationToken::new(),
        )
        .await;
        assert!(matches!(img_err, Err(WebReadError::Security(_))));

        // RFC 4648 base64 round-trip & image magic-byte sniffing
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(
            decode_base64("Zm9vYmFy").as_deref(),
            Some(b"foobar".as_slice())
        );
        assert_eq!(decode_base64("Zg==").as_deref(), Some(b"f".as_slice()));
        assert_eq!(
            sniff_image_mime(b"\x89PNG\r\n\x1a\nrest"),
            Some("image/png")
        );
        assert_eq!(
            sniff_image_mime(b"\xff\xd8\xff\xe0rest"),
            Some("image/jpeg")
        );
        assert_eq!(sniff_image_mime(b"GIF89arest"), Some("image/gif"));
        assert_eq!(
            sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBPrest"),
            Some("image/webp")
        );
        assert_eq!(sniff_image_mime(br#"{"retcode":-5503010}"#), None);
        assert_eq!(sniff_image_mime(b"<svg></svg>"), None);
    }
}
