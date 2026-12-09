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
