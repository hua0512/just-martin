use crate::harness::firewall::{ScopeFirewall, SecurityError};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType as ResizeFilterType;
use image::{DynamicImage, GenericImageView, ImageReader, Limits as ImageLimits, Rgb, RgbImage};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::io::AsyncReadExt;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

const MAX_RESPONSE_BYTES: usize = 512 * 1024; // 512 KiB hard cap against OOM tarpit streams
const MAX_OBSCURA_HTML_BYTES: usize = 1024 * 1024; // 1 MiB cap on rendered HTML from local Obscura
const MAX_REDIRECT_HOPS: usize = 4;
const MAX_EXTRACTED_CHARS: usize = 4_000;
const URL_CACHE_TTL: Duration = Duration::from_secs(600);
const URL_CACHE_MAX_ENTRIES: usize = 64;
pub const MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB default target cap sent to Vision LLMs
pub const MAX_IMAGE_DOWNLOAD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB raw download ceiling before lossless-first compression
pub const MAX_AUDIO_BYTES: usize = 10 * 1024 * 1024; // 10 MiB hard cap for optional STT audio downloads
pub const MAX_AUDIO_DURATION_SECS: u32 = 300; // 5 min cap for automatic voice transcription

const IMAGE_DECODE_MAX_WIDTH: u32 = 12_000;
const IMAGE_DECODE_MAX_HEIGHT: u32 = 24_000;
const IMAGE_DECODE_MAX_ALLOC_BYTES: u64 = 96 * 1024 * 1024; // 96 MiB single-decode cap (safe under 512M cgroup)
const LOSSLESS_PNG_ORIG_MAX_PIXELS: u64 = 4_500_000;
const TARGET_NORMAL_MAX_EDGE: u32 = 2_048;
const TARGET_TALL_MAX_EDGE: u32 = 3_072;
const TARGET_MAX_PIXELS: u64 = 4_200_000;
const TALL_SLICE_MIN_WIDTH: u32 = 200;
const TALL_SLICE_MIN_HEIGHT: u32 = 1_800;
const TALL_SLICE_MIN_ASPECT: f64 = 2.5;
const TALL_SLICE_OVERLAP_PX: u32 = 120;
const TALL_SLICE_MAX_COUNT: usize = 6;

/// Bounds concurrent large-image transcodes so burst photo uploads stay well inside low-RAM cgroups.
static IMAGE_TRANSCODE_SEM: Semaphore = Semaphore::const_new(2);

/// Bounds concurrent local `obscura` headless V8 renders (`<= 2` processes, ~80 MiB peak RAM).
static OBSCURA_SEM: Semaphore = Semaphore::const_new(2);

/// Short-lived in-memory URL extraction cache (10 min TTL, bounded to 64 entries) so repeated
/// group-chat mentions or quote-replies of the same URL never re-fetch or re-spawn Obscura.
static URL_FETCH_CACHE: OnceLock<Mutex<HashMap<String, (Instant, FetchedWebPage)>>> =
    OnceLock::new();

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

fn compute_target_image_dims(
    w: u32,
    h: u32,
    normal_max_edge: u32,
    tall_max_edge: u32,
    max_pixels: u64,
) -> (u32, u32) {
    if w == 0 || h == 0 {
        return (w.max(1), h.max(1));
    }
    let long = w.max(h) as f64;
    let short = w.min(h).max(1) as f64;
    let edge_limit = if long / short > 2.2 {
        tall_max_edge as f64
    } else {
        normal_max_edge as f64
    };
    let mut scale = (edge_limit / long).min(1.0);
    let pixels = (w as f64) * (h as f64) * scale * scale;
    if pixels > max_pixels as f64 {
        scale *= ((max_pixels as f64) / pixels).sqrt();
    }
    if scale >= 0.999 {
        return (w, h);
    }
    let nw = ((w as f64) * scale).round().max(1.0) as u32;
    let nh = ((h as f64) * scale).round().max(1.0) as u32;
    (nw.min(w), nh.min(h))
}

fn encode_lossless_png(img: &DynamicImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let enc =
        PngEncoder::new_with_quality(&mut out, CompressionType::Default, PngFilterType::Adaptive);
    img.write_with_encoder(enc)
        .map_err(|e| format!("PNG lossless re-encode failed: {e}"))?;
    Ok(out)
}

fn encode_jpeg_with_white_bg(img: &DynamicImage, quality: u8) -> Result<Vec<u8>, String> {
    let rgb: RgbImage = if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut flat = RgbImage::new(w, h);
        for (x, y, px) in rgba.enumerate_pixels() {
            let a = px[3] as u16;
            let inv = 255 - a;
            let r = ((px[0] as u16 * a + 255 * inv) / 255) as u8;
            let g = ((px[1] as u16 * a + 255 * inv) / 255) as u8;
            let b = ((px[2] as u16 * a + 255 * inv) / 255) as u8;
            flat.put_pixel(x, y, Rgb([r, g, b]));
        }
        flat
    } else {
        img.to_rgb8()
    };
    let mut out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode_image(&rgb)
        .map_err(|e| format!("JPEG encode (q={quality}) failed: {e}"))?;
    Ok(out)
}

/// Fits a validated image under `max_bytes` using a lossless-first, visually-lossless-fallback pipeline:
/// - Tier 0: `raw_bytes.len() <= max_bytes` -> zero-copy pass-through (100% lossless).
/// - Animated GIF/WebP: collapses multi-frame animations into a compact 2×2 storyboard JPEG.
/// - Tier 1a (PNG `<= 4.5MP`): pure lossless PNG re-compression at original resolution.
/// - Tier 1b (PNG): aspect-aware sharp downscale (`<= 2048px` normal / `<= 3072px` tall screenshot) + lossless PNG.
/// - Tier 2: visually-lossless high-quality JPEG (`q=90 -> 82 -> 72`, alpha flattened onto white),
///   stepping down resolution only if still above `max_bytes`.
pub fn fit_image_bytes_to_cap(
    raw_bytes: Vec<u8>,
    raw_mime: &'static str,
    max_bytes: usize,
) -> Result<(&'static str, Vec<u8>), String> {
    let orig_len = raw_bytes.len();
    if orig_len <= max_bytes {
        return Ok((raw_mime, raw_bytes));
    }

    if matches!(raw_mime, "image/gif" | "image/webp")
        && let Ok(Some((jpeg, _uri))) =
            crate::skills::attachment::try_build_animated_storyboard_jpeg(&raw_bytes)
        && jpeg.len() <= max_bytes
    {
        tracing::info!(
            orig_bytes = orig_len,
            out_bytes = jpeg.len(),
            raw_mime,
            out_mime = "image/jpeg",
            tier = "animated_storyboard",
            "compressed oversized animated image for Vision tier"
        );
        return Ok(("image/jpeg", jpeg));
    }

    let mut reader = ImageReader::new(Cursor::new(&raw_bytes))
        .with_guessed_format()
        .map_err(|e| format!("failed to sniff oversized image format: {e}"))?;
    let mut limits = ImageLimits::default();
    limits.max_image_width = Some(IMAGE_DECODE_MAX_WIDTH);
    limits.max_image_height = Some(IMAGE_DECODE_MAX_HEIGHT);
    limits.max_alloc = Some(IMAGE_DECODE_MAX_ALLOC_BYTES);
    reader.limits(limits);

    let img = reader
        .decode()
        .map_err(|e| format!("failed to decode oversized image safely: {e}"))?;
    let (orig_w, orig_h) = img.dimensions();
    let orig_pixels = (orig_w as u64).saturating_mul(orig_h as u64);

    // Tier 1a: True lossless PNG re-encode at original resolution when canvas is <= 4.5MP.
    if raw_mime == "image/png"
        && orig_pixels <= LOSSLESS_PNG_ORIG_MAX_PIXELS
        && let Ok(png) = encode_lossless_png(&img)
        && png.len() <= max_bytes
    {
        tracing::info!(
            orig_bytes = orig_len,
            out_bytes = png.len(),
            orig_dims = %format!("{orig_w}x{orig_h}"),
            out_dims = %format!("{orig_w}x{orig_h}"),
            raw_mime,
            out_mime = "image/png",
            tier = "lossless_png_original",
            "compressed oversized image losslessly for Vision tier"
        );
        return Ok(("image/png", png));
    }

    let (tw, th) = compute_target_image_dims(
        orig_w,
        orig_h,
        TARGET_NORMAL_MAX_EDGE,
        TARGET_TALL_MAX_EDGE,
        TARGET_MAX_PIXELS,
    );
    let resized = if (tw, th) != (orig_w, orig_h) {
        img.resize_exact(tw, th, ResizeFilterType::CatmullRom)
    } else {
        img
    };

    // Tier 1b: Lossless PNG after sharp aspect-preserving downscale (keeps screenshot text crisp).
    if raw_mime == "image/png"
        && (tw, th) != (orig_w, orig_h)
        && let Ok(png) = encode_lossless_png(&resized)
        && png.len() <= max_bytes
    {
        tracing::info!(
            orig_bytes = orig_len,
            out_bytes = png.len(),
            orig_dims = %format!("{orig_w}x{orig_h}"),
            out_dims = %format!("{tw}x{th}"),
            raw_mime,
            out_mime = "image/png",
            tier = "lossless_png_resized",
            "compressed oversized PNG losslessly after resize for Vision tier"
        );
        return Ok(("image/png", png));
    }

    // Tier 2: Visually-lossless high-quality JPEG fallback.
    for quality in [90_u8, 82, 72] {
        if let Ok(jpeg) = encode_jpeg_with_white_bg(&resized, quality)
            && jpeg.len() <= max_bytes
        {
            tracing::info!(
                orig_bytes = orig_len,
                out_bytes = jpeg.len(),
                orig_dims = %format!("{orig_w}x{orig_h}"),
                out_dims = %format!("{tw}x{th}"),
                raw_mime,
                out_mime = "image/jpeg",
                quality,
                tier = "visually_lossless_jpeg",
                "compressed oversized image to JPEG for Vision tier"
            );
            return Ok(("image/jpeg", jpeg));
        }
    }

    // Tier 3: Additional scale-down for unusually tight byte caps or high-entropy textures.
    for max_edge in [1_536_u32, 1_024] {
        let (sw, sh) = compute_target_image_dims(
            tw,
            th,
            max_edge,
            max_edge.saturating_mul(3) / 2,
            (max_edge as u64).saturating_mul(max_edge as u64),
        );
        let smaller = if (sw, sh) != (tw, th) {
            resized.resize_exact(sw, sh, ResizeFilterType::CatmullRom)
        } else {
            resized.clone()
        };
        if let Ok(jpeg) = encode_jpeg_with_white_bg(&smaller, 75)
            && jpeg.len() <= max_bytes
        {
            tracing::info!(
                orig_bytes = orig_len,
                out_bytes = jpeg.len(),
                orig_dims = %format!("{orig_w}x{orig_h}"),
                out_dims = %format!("{sw}x{sh}"),
                raw_mime,
                out_mime = "image/jpeg",
                quality = 75,
                tier = "scaled_jpeg_fallback",
                "compressed oversized image via scaled JPEG fallback for Vision tier"
            );
            return Ok(("image/jpeg", jpeg));
        }
    }

    Err(format!(
        "image ({orig_len} bytes, {orig_w}x{orig_h}) still exceeds {max_bytes}-byte safety cap after compression"
    ))
}

/// Fast header-only check (`into_dimensions`, no full pixel decode) identifying static tall vertical
/// screenshots (e.g. `724x6546` mobile forum/chat scrolls) that Vision LLMs would otherwise squish
/// into unreadable narrow strips.
pub fn is_tall_vertical_image(raw_bytes: &[u8]) -> bool {
    let Some(mime) = sniff_image_mime(raw_bytes) else {
        return false;
    };
    if mime == "image/gif" {
        return false;
    }
    let Ok(reader) = ImageReader::new(Cursor::new(raw_bytes)).with_guessed_format() else {
        return false;
    };
    let Ok((w, h)) = reader.into_dimensions() else {
        return false;
    };
    w >= TALL_SLICE_MIN_WIDTH
        && h >= TALL_SLICE_MIN_HEIGHT
        && (h as f64) / (w as f64) >= TALL_SLICE_MIN_ASPECT
}

/// Slices a tall vertical static image into `2..=6` crisp overlapping JPEG strips (`~120px` overlap
/// so lines of text and chat bubbles are never severed) so Vision LLMs can read small Chinese/UI
/// text at near-1:1 native clarity. Returns `None` for normal-aspect images or decode failures.
pub fn slice_tall_image_for_vision(raw_bytes: &[u8]) -> Option<Vec<(String, String)>> {
    if !is_tall_vertical_image(raw_bytes) {
        return None;
    }
    let mut reader = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = ImageLimits::default();
    limits.max_image_width = Some(IMAGE_DECODE_MAX_WIDTH);
    limits.max_image_height = Some(IMAGE_DECODE_MAX_HEIGHT);
    limits.max_alloc = Some(IMAGE_DECODE_MAX_ALLOC_BYTES);
    reader.limits(limits);

    let decoded = reader.decode().ok()?;
    let (orig_w, orig_h) = decoded.dimensions();
    if orig_w < TALL_SLICE_MIN_WIDTH
        || orig_h < TALL_SLICE_MIN_HEIGHT
        || (orig_h as f64) / (orig_w as f64) < TALL_SLICE_MIN_ASPECT
    {
        return None;
    }

    let target_slice_h = orig_w.saturating_mul(2).clamp(1_200, 1_900);
    let overlap = TALL_SLICE_OVERLAP_PX.min(target_slice_h / 4);
    let stride = target_slice_h.saturating_sub(overlap).max(1);
    let max_covered_h =
        target_slice_h.saturating_add(stride.saturating_mul((TALL_SLICE_MAX_COUNT - 1) as u32));

    let working = if orig_h > max_covered_h {
        let scale = (max_covered_h as f64) / (orig_h as f64);
        let nw = ((orig_w as f64) * scale).round().max(1.0) as u32;
        let nh = max_covered_h;
        decoded.resize_exact(nw, nh, ResizeFilterType::CatmullRom)
    } else {
        decoded
    };

    let (w, h) = working.dimensions();
    let slice_h = if h <= target_slice_h {
        return None;
    } else {
        target_slice_h
    };
    let mut slices = Vec::new();
    let mut y = 0_u32;
    while y < h && slices.len() < TALL_SLICE_MAX_COUNT {
        let y2 = if slices.len() + 1 == TALL_SLICE_MAX_COUNT {
            h
        } else {
            y.saturating_add(slice_h).min(h)
        };
        let crop_h = y2.saturating_sub(y).max(1);
        let crop = working.crop_imm(0, y, w, crop_h);
        let jpeg = encode_jpeg_with_white_bg(&crop, 88).ok()?;
        let data_uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpeg));
        slices.push(("image/jpeg".to_string(), data_uri));
        if y2 >= h {
            break;
        }
        y = y2.saturating_sub(overlap);
    }

    (slices.len() >= 2).then_some(slices)
}

/// Acquires the global bounded transcode semaphore so concurrent tall-image slicing stays well
/// inside low-RAM containers.
pub async fn slice_tall_image_for_vision_bounded(
    raw_bytes: Vec<u8>,
) -> Option<Vec<(String, String)>> {
    if !is_tall_vertical_image(&raw_bytes) {
        return None;
    }
    let _permit = IMAGE_TRANSCODE_SEM.acquire().await.ok()?;
    tokio::task::spawn_blocking(move || slice_tall_image_for_vision(&raw_bytes))
        .await
        .ok()
        .flatten()
}

/// Downloads a public image IN SYSTEM 0 using `ScopeFirewall`'s IP-pinned, redirect-disabled,
/// no-proxy HTTP client, allows raw downloads up to `max(max_bytes, 16 MiB)`, compresses
/// oversized images losslessly-first (PNG) or visually-losslessly (resized high-quality JPEG)
/// to fit `<= max_bytes`, and encodes to `data:<mime>;base64,<b64>` so downstream Vision LLMs
/// NEVER receive raw untrusted URLs (eliminates DNS-rebinding & 302-redirect SSRF!).
pub async fn fetch_public_image_as_data_uri(
    firewall: &ScopeFirewall,
    raw_url: &str,
    max_bytes: usize,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<(String, String), WebReadError> {
    let download_cap = max_bytes.max(MAX_IMAGE_DOWNLOAD_BYTES);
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

        if let Some(cl) = resp.content_length()
            && cl as usize > download_cap
        {
            return Err(WebReadError::Http(format!(
                "image exceeds {download_cap}-byte download safety cap"
            )));
        }

        let mut buf = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| WebReadError::Http(e.to_string()))?
        {
            if buf.len().saturating_add(chunk.len()) > download_cap {
                return Err(WebReadError::Http(format!(
                    "image exceeds {download_cap}-byte download safety cap"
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
        let (final_mime, final_bytes) = if buf.len() <= max_bytes {
            (mime, buf)
        } else {
            let _permit = IMAGE_TRANSCODE_SEM
                .acquire()
                .await
                .map_err(|_| WebReadError::Http("image transcode semaphore closed".to_string()))?;
            tokio::task::spawn_blocking(move || fit_image_bytes_to_cap(buf, mime, max_bytes))
                .await
                .map_err(|e| WebReadError::Http(format!("image compression task failed: {e}")))?
                .map_err(WebReadError::Http)?
        };
        let data_uri = format!("data:{final_mime};base64,{}", encode_base64(&final_bytes));
        Ok((final_mime.to_string(), data_uri))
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
            .map(|ct| {
                ct.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase()
            })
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

/// Discovers an optional local `obscura` lightweight headless browser binary (`OBSCURA_BIN`,
/// `/usr/local/bin/obscura`, or `PATH`). Setting `OBSCURA_BIN=off` explicitly disables Tier 2.
pub fn find_obscura_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("OBSCURA_BIN") {
        let trimmed = explicit.trim();
        if trimmed.is_empty()
            || matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "0" | "off" | "none" | "false" | "disabled"
            )
        {
            return None;
        }
        let p = PathBuf::from(trimmed);
        return p.is_file().then_some(p);
    }
    let std_unix = PathBuf::from("/usr/local/bin/obscura");
    if std_unix.is_file() {
        return Some(std_unix);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in ["obscura", "obscura.exe"] {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn cache_get_url(url: &str) -> Option<FetchedWebPage> {
    let cache = URL_FETCH_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some((ts, page)) = map.get(url) {
        if now.duration_since(*ts) <= URL_CACHE_TTL {
            return Some(page.clone());
        }
        map.remove(url);
    }
    None
}

fn cache_put_url(url: &str, page: &FetchedWebPage) {
    let cache = URL_FETCH_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    map.retain(|_, (ts, _)| now.duration_since(*ts) <= URL_CACHE_TTL);
    if map.len() >= URL_CACHE_MAX_ENTRIES
        && let Some(oldest_key) = map
            .iter()
            .min_by_key(|(_, (ts, _))| *ts)
            .map(|(k, _)| k.clone())
    {
        map.remove(&oldest_key);
    }
    map.insert(url.to_string(), (now, page.clone()));
}

/// Extracts main article text from HTML via Mozilla Readability (`dom_smoothie`), falling back
/// cleanly to [`strip_html_to_text`] when a page has no standard article container.
pub fn extract_readable_article(url: &url::Url, html: &str) -> (String, Option<String>) {
    if let Ok(mut readability) = dom_smoothie::Readability::new(html, Some(url.as_str()), None)
        && let Ok(article) = readability.parse()
    {
        let cleaned = article
            .text_content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let title = {
            let t = article.title.trim();
            (!t.is_empty()).then(|| t.to_string())
        };
        if cleaned.chars().count() >= 80 {
            return (cleaned, title);
        }
    }
    (strip_html_to_text(html), None)
}

async fn format_html_to_fetched_page(
    firewall: &ScopeFirewall,
    url: &url::Url,
    raw_html: &str,
    content_type: String,
    mut truncated: bool,
    oembed_budget: Duration,
    cancel: &CancellationToken,
) -> (FetchedWebPage, usize) {
    let (mut body, readability_title) = extract_readable_article(url, raw_html);
    let body_char_len = body.chars().count();

    let mut card_opt = unfurl_html_metadata(url, raw_html);
    if let Some(r_title) = readability_title {
        match card_opt.as_mut() {
            Some(existing) => {
                if existing.title.is_none() {
                    existing.title = Some(r_title);
                }
            }
            None => {
                card_opt = Some(UnfurledLinkCard {
                    site: url.host_str().unwrap_or("Web").to_string(),
                    title: Some(r_title),
                    ..Default::default()
                });
            }
        }
    }
    let needs_oembed = card_opt
        .as_ref()
        .is_none_or(|c| c.title.is_none() || c.author.is_none());
    if needs_oembed
        && oembed_endpoint_for_url(url).is_some()
        && oembed_budget >= Duration::from_millis(500)
        && let Ok(Some(oembed_card)) =
            fetch_pinned_oembed_card(firewall, url, oembed_budget, cancel.clone()).await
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
    if let Some(card) = card_opt {
        let header = card.format_summary();
        if !header.is_empty() {
            body = format!("{header}\n\n{body}");
        }
    } else if is_js_heavy_social_host(url) && body_char_len < 240 {
        body = format!(
            "[Unfurl Note] JS-heavy social link ({}); content may be partial.\n\n{body}",
            url.host_str().unwrap_or("social")
        );
    }

    let mut extracted: String = body.chars().take(MAX_EXTRACTED_CHARS).collect();
    if body.chars().count() > MAX_EXTRACTED_CHARS {
        truncated = true;
        extracted.push_str("...[truncated]");
    }
    (
        FetchedWebPage {
            url: url.to_string(),
            content_type,
            text: extracted,
            truncated,
        },
        body_char_len,
    )
}

/// Tier 1 pure-Rust HTTP fetcher with safe hop-by-hop redirects (re-validating `ScopeFirewall`
/// and IP pinning on EVERY redirect hop so `302 -> 127.0.0.1` is hard-blocked while short links
/// like `b23.tv` / `http -> https` work cleanly) and `dom_smoothie` Readability extraction.
async fn fetch_public_url_tier1_http(
    firewall: &ScopeFirewall,
    raw_url: &str,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<(FetchedWebPage, usize, bool), WebReadError> {
    let fetch_fut = async {
        let mut current_url = raw_url.to_string();
        let mut final_resolved = None;
        let mut final_resp = None;

        for hop in 0..=MAX_REDIRECT_HOPS {
            let resolved = firewall.assert_url_safe(&current_url).await?;
            let client = firewall.build_pinned_http_client(&resolved)?;
            let resp = client
                .get(resolved.url.clone())
                .header(
                    reqwest::header::USER_AGENT,
                    "Mozilla/5.0 (compatible; JustMartin-SafeReader/0.2)",
                )
                .header(
                    reqwest::header::ACCEPT,
                    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                )
                .header(reqwest::header::ACCEPT_LANGUAGE, "zh-CN,zh;q=0.9,en;q=0.8")
                .send()
                .await
                .map_err(|e| WebReadError::Http(e.to_string()))?;

            if resp.status().is_redirection() {
                if hop == MAX_REDIRECT_HOPS {
                    return Err(WebReadError::Http("too many HTTP redirects".to_string()));
                }
                let loc = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        WebReadError::Http("HTTP redirect missing Location header".to_string())
                    })?;
                let next_url = resolved
                    .url
                    .join(loc)
                    .map_err(|e| WebReadError::Http(format!("invalid redirect target: {e}")))?;
                if !matches!(next_url.scheme(), "http" | "https") {
                    return Err(WebReadError::Security(SecurityError::SsrfBlocked(format!(
                        "redirect to unsupported scheme `{}` blocked",
                        next_url.scheme()
                    ))));
                }
                // Validate the redirect destination immediately via ScopeFirewall on next iteration.
                current_url = next_url.to_string();
                continue;
            }
            if !resp.status().is_success() {
                return Err(WebReadError::Http(format!("HTTP {}", resp.status())));
            }
            final_resolved = Some(resolved);
            final_resp = Some(resp);
            break;
        }

        let resolved = final_resolved.ok_or_else(|| {
            WebReadError::Http("redirect resolution did not complete".to_string())
        })?;
        let mut resp = final_resp.ok_or_else(|| {
            WebReadError::Http("redirect resolution did not complete".to_string())
        })?;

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
        if content_type.contains("html") {
            let (page, body_chars) = format_html_to_fetched_page(
                firewall,
                &resolved.url,
                &raw_str,
                content_type,
                truncated,
                deadline.min(Duration::from_secs(3)),
                &cancel,
            )
            .await;
            Ok((page, body_chars, true))
        } else {
            let body_chars = raw_str.chars().count();
            let mut extracted: String = raw_str.chars().take(MAX_EXTRACTED_CHARS).collect();
            if body_chars > MAX_EXTRACTED_CHARS {
                truncated = true;
                extracted.push_str("...[truncated]");
            }
            Ok((
                FetchedWebPage {
                    url: resolved.url.to_string(),
                    content_type,
                    text: extracted,
                    truncated,
                },
                body_chars,
                false,
            ))
        }
    };

    tokio::select! {
        _ = cancel.cancelled() => Err(WebReadError::Cancelled),
        res = tokio::time::timeout(deadline, fetch_fut) => match res {
            Ok(inner) => inner,
            Err(_) => Err(WebReadError::Timeout),
        }
    }
}

/// Tier 2 local JS-rendering fallback via standalone `obscura` binary (`~30-50 MiB` Rust+V8,
/// SSRF-protected by both `ScopeFirewall` pre-check and Obscura's default private-network block).
async fn fetch_public_url_via_obscura(
    firewall: &ScopeFirewall,
    bin: &PathBuf,
    raw_url: &str,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<(FetchedWebPage, usize), WebReadError> {
    let resolved = firewall.assert_url_safe(raw_url).await?;
    let timeout_secs = deadline.as_secs().clamp(3, 12);
    let fetch_fut = async {
        let _permit = OBSCURA_SEM
            .acquire()
            .await
            .map_err(|_| WebReadError::Http("obscura concurrency semaphore closed".to_string()))?;

        let mut cmd = tokio::process::Command::new(bin);
        cmd.arg("--v8-flags")
            .arg("--max-old-space-size=256")
            .arg("fetch")
            .arg(resolved.url.as_str())
            .arg("--dump")
            .arg("html")
            .arg("--wait-until")
            .arg("domcontentloaded")
            .arg("--wait")
            .arg("2")
            .arg("--timeout")
            .arg(timeout_secs.to_string())
            .arg("-q")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| WebReadError::Http(format!("failed to spawn obscura: {e}")))?;

        let mut stdout_buf = Vec::new();
        let mut truncated = false;
        if let Some(stdout) = child.stdout.take() {
            let mut limited = stdout.take((MAX_OBSCURA_HTML_BYTES + 1) as u64);
            limited
                .read_to_end(&mut stdout_buf)
                .await
                .map_err(|e| WebReadError::Http(format!("obscura stdout read failed: {e}")))?;
            if stdout_buf.len() > MAX_OBSCURA_HTML_BYTES {
                stdout_buf.truncate(MAX_OBSCURA_HTML_BYTES);
                truncated = true;
            }
        }
        let status = child
            .wait()
            .await
            .map_err(|e| WebReadError::Http(format!("obscura wait failed: {e}")))?;
        if !status.success() && stdout_buf.is_empty() {
            return Err(WebReadError::Http(format!(
                "obscura exited with status {status}"
            )));
        }
        let html = String::from_utf8_lossy(&stdout_buf);
        if html.trim().is_empty() {
            return Err(WebReadError::Http(
                "obscura returned empty HTML".to_string(),
            ));
        }
        let (page, body_chars) = format_html_to_fetched_page(
            firewall,
            &resolved.url,
            &html,
            "text/html; renderer=obscura".to_string(),
            truncated,
            Duration::from_secs(0),
            &cancel,
        )
        .await;
        Ok((page, body_chars))
    };

    tokio::select! {
        _ = cancel.cancelled() => Err(WebReadError::Cancelled),
        res = tokio::time::timeout(deadline, fetch_fut) => match res {
            Ok(inner) => inner,
            Err(_) => Err(WebReadError::Timeout),
        }
    }
}

/// How long a quick reply waits for a linked page before answering without it.
pub const QUICK_LINK_PATIENCE: Duration = Duration::from_millis(2_500);

/// Waits up to `patience` for `work`. When it takes longer, returns `None` and leaves it running
/// in the background, so a slow page still reaches the URL cache for the next message.
pub async fn wait_briefly<T, F>(patience: Duration, work: F) -> Option<T>
where
    T: Send + 'static,
    F: std::future::Future<Output = T> + Send + 'static,
{
    tokio::time::timeout(patience, tokio::spawn(work))
        .await
        .ok()?
        .ok()
}

/// Fetches a public web URL safely through `ScopeFirewall` using a 2-tier self-hosted pipeline:
/// 1. Validates & resolves DNS -> blocks private/loopback/CGNAT/NAT64/localhost (on every hop).
/// 2. Tier 1: Fast pure-Rust HTTP (`reqwest` + IP-pinned safe 3xx redirects + `dom_smoothie`
///    Readability + OG/JSON-LD/oEmbed unfurling, ~0 MB extra RAM).
/// 3. Tier 2 (optional): When Tier 1 hits an HTTP block/error or JS-empty SPA shell and a local
///    `obscura` headless browser binary is installed, renders DOM via bounded `obscura fetch`
///    (`--dump html` -> `dom_smoothie`) with zero cloud API cost.
pub async fn fetch_public_url_sandboxed(
    firewall: &ScopeFirewall,
    raw_url: &str,
    deadline: Duration,
    cancel: CancellationToken,
) -> Result<FetchedWebPage, WebReadError> {
    // Always enforce SSRF check BEFORE touching the cache!
    let resolved = firewall.assert_url_safe(raw_url).await?;
    let cache_key = resolved.url.to_string();
    if let Some(hit) = cache_get_url(&cache_key) {
        return Ok(hit);
    }

    let started = Instant::now();
    let obscura_bin = find_obscura_binary();
    let tier1_budget = if obscura_bin.is_some() && deadline > Duration::from_secs(6) {
        deadline.min(Duration::from_secs(5))
    } else {
        deadline
    };

    let tier1_res =
        fetch_public_url_tier1_http(firewall, raw_url, tier1_budget, cancel.clone()).await;

    let should_try_obscura = match &tier1_res {
        Ok((page, body_chars, is_html)) => {
            *is_html
                && (*body_chars < 240
                    || (url::Url::parse(&page.url)
                        .ok()
                        .is_some_and(|u| is_js_heavy_social_host(&u))
                        && *body_chars < 400))
        }
        Err(WebReadError::Security(_)) | Err(WebReadError::Cancelled) => false,
        Err(WebReadError::UnsupportedContentType(_)) => false,
        Err(WebReadError::Http(_)) | Err(WebReadError::Timeout) => true,
    };

    if should_try_obscura
        && let Some(bin) = obscura_bin
        && let Some(remaining) = deadline.checked_sub(started.elapsed())
        && remaining >= Duration::from_secs(3)
        && !cancel.is_cancelled()
    {
        tracing::debug!(
            url = %cache_key,
            remaining_ms = remaining.as_millis() as u64,
            "falling back to local obscura headless renderer for URL"
        );
        if let Ok((obs_page, obs_chars)) =
            fetch_public_url_via_obscura(firewall, &bin, raw_url, remaining, cancel).await
        {
            let tier1_chars = tier1_res.as_ref().map(|(_, c, _)| *c).unwrap_or(0);
            if obs_chars > tier1_chars || tier1_res.is_err() {
                cache_put_url(&cache_key, &obs_page);
                return Ok(obs_page);
            }
        }
    }

    let (page, _, _) = tier1_res?;
    cache_put_url(&cache_key, &page);
    Ok(page)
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
        title: val["title"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        author: val["author_name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        published: None,
        description: None,
        identifier: None,
    };
    Ok(if card.is_meaningful() {
        Some(card)
    } else {
        None
    })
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

    #[test]
    fn fit_image_passthrough_and_lossless_png_first() {
        // 1. Under cap -> exact byte-for-byte pass-through (zero re-encode).
        let small = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];
        let (mime, out) = fit_image_bytes_to_cap(small.clone(), "image/png", 1024).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(out, small);

        // 2. Uncompressed/fast-encoded bloated PNG over cap -> Tier 1a lossless PNG re-encode
        //    preserves exact pixels & dimensions while staying `image/png`.
        let mut img = RgbImage::new(640, 480);
        for (x, y, px) in img.enumerate_pixels_mut() {
            // Structured UI-like stripes/blocks (highly compressible losslessly, big when stored uncompressed)
            let block = ((x / 32) + (y / 32)) % 4;
            *px = match block {
                0 => Rgb([245, 245, 248]),
                1 => Rgb([30, 34, 42]),
                2 => Rgb([72, 130, 220]),
                _ => Rgb([220, 90, 90]),
            };
        }
        let dyn_img = DynamicImage::ImageRgb8(img);
        let mut bloated = Vec::new();
        let fast_enc = PngEncoder::new_with_quality(
            &mut bloated,
            CompressionType::Uncompressed,
            PngFilterType::NoFilter,
        );
        dyn_img.write_with_encoder(fast_enc).unwrap();
        assert!(
            bloated.len() > 200_000,
            "uncompressed PNG should be bloated"
        );

        let (out_mime, out_bytes) = fit_image_bytes_to_cap(bloated, "image/png", 40_000).unwrap();
        assert_eq!(out_mime, "image/png");
        assert!(out_bytes.len() <= 40_000);
        let decoded = image::load_from_memory(&out_bytes).unwrap();
        assert_eq!(decoded.dimensions(), (640, 480));
        assert_eq!(decoded.to_rgb8(), dyn_img.to_rgb8());
    }

    #[test]
    fn fit_image_oversized_photo_falls_back_to_visually_lossless_jpeg() {
        // High-entropy 2600x1800 synthetic photo-like image with alpha -> resize <= 2048 + JPEG
        let mut rgba = image::RgbaImage::new(2600, 1800);
        let mut seed: u32 = 0x1234_5678;
        for (x, y, px) in rgba.enumerate_pixels_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = ((x % 256) as u8).wrapping_add((seed >> 24) as u8 / 4);
            let g = ((y % 256) as u8).wrapping_add(((seed >> 16) as u8) / 4);
            let b = (((x ^ y) % 256) as u8).wrapping_add(((seed >> 8) as u8) / 4);
            *px = image::Rgba([r, g, b, 220]);
        }
        let mut raw_png = Vec::new();
        DynamicImage::ImageRgba8(rgba)
            .write_with_encoder(PngEncoder::new_with_quality(
                &mut raw_png,
                CompressionType::Fast,
                PngFilterType::NoFilter,
            ))
            .unwrap();
        assert!(raw_png.len() > 1_000_000);

        let (out_mime, out_bytes) = fit_image_bytes_to_cap(raw_png, "image/png", 800_000).unwrap();
        assert_eq!(out_mime, "image/jpeg");
        assert!(out_bytes.len() <= 800_000);
        assert_eq!(sniff_image_mime(&out_bytes), Some("image/jpeg"));
        let decoded = image::load_from_memory(&out_bytes).unwrap();
        let (dw, dh) = decoded.dimensions();
        assert!(dw <= 2048 && dh <= 2048, "expected <= 2048, got {dw}x{dh}");
    }

    #[test]
    fn compute_target_dims_preserves_tall_screenshot_readability() {
        // Normal 12MP phone photo (4032x3024, ratio 1.33) -> 2048x1536
        let (w, h) = compute_target_image_dims(4032, 3024, 2048, 3072, 4_200_000);
        assert_eq!((w, h), (2048, 1536));

        // Tall mobile chat screenshot (1080x4500, ratio 4.17) -> capped at 3072 tall, NOT 2048!
        let (tw, th) = compute_target_image_dims(1080, 4500, 2048, 3072, 4_200_000);
        assert_eq!(th, 3072);
        assert!((730..=745).contains(&tw));
    }

    #[test]
    fn fit_image_rejects_corrupt_oversized_payload() {
        let garbage = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];
        let err = fit_image_bytes_to_cap(garbage, "image/png", 4).unwrap_err();
        assert!(err.contains("failed to decode oversized image safely"));
    }

    #[test]
    fn slice_tall_image_splits_mobile_scroll_and_skips_normal_photos() {
        // Normal landscape/square photo (800x600) -> not sliced
        let normal = DynamicImage::ImageRgb8(RgbImage::from_pixel(800, 600, Rgb([240, 240, 240])));
        let normal_jpg = encode_jpeg_with_white_bg(&normal, 85).unwrap();
        assert!(!is_tall_vertical_image(&normal_jpg));
        assert!(slice_tall_image_for_vision(&normal_jpg).is_none());

        // Tall mobile scroll screenshot (724x6546, ratio 9.04) -> 5 overlapping slices (<= 6)
        let tall = DynamicImage::ImageRgb8(RgbImage::from_pixel(724, 6546, Rgb([250, 250, 250])));
        let tall_jpg = encode_jpeg_with_white_bg(&tall, 80).unwrap();
        assert!(is_tall_vertical_image(&tall_jpg));
        let slices = slice_tall_image_for_vision(&tall_jpg).expect("tall scroll must slice");
        assert!(
            (3..=TALL_SLICE_MAX_COUNT).contains(&slices.len()),
            "expected 3..=6 slices, got {}",
            slices.len()
        );
        for (mime, uri) in &slices {
            assert_eq!(mime, "image/jpeg");
            assert!(uri.starts_with("data:image/jpeg;base64,"));
        }

        // Extreme tall scroll (724x14000) -> gracefully capped at TALL_SLICE_MAX_COUNT (6)
        let huge = DynamicImage::ImageRgb8(RgbImage::from_pixel(724, 14000, Rgb([250, 250, 250])));
        let huge_jpg = encode_jpeg_with_white_bg(&huge, 75).unwrap();
        let huge_slices = slice_tall_image_for_vision(&huge_jpg).expect("huge scroll must slice");
        assert_eq!(huge_slices.len(), TALL_SLICE_MAX_COUNT);
    }

    #[test]
    fn extract_readable_article_strips_nav_and_keeps_article_body() {
        let html = r#"<html><head><title>Test Post - Example Blog</title></head><body>
            <header><nav><a href="/">Home</a><a href="/pricing">Pricing</a><a href="/login">Sign In</a></nav></header>
            <article><h1>Introducing Voyager</h1>
            <p>This is a detailed technical writeup explaining how the new autonomous agent architecture learns skills continuously across open-ended environments without manual resets.</p>
            <p>Benchmarks demonstrate strong generalization across unseen tasks while keeping token overhead predictable and bounded for real-world deployments.</p>
            </article>
            <footer>Copyright 2026 Example Inc. All rights reserved.</footer>
        </body></html>"#;
        let url = url::Url::parse("https://example.com/blog/voyager").unwrap();
        let (text, title) = extract_readable_article(&url, html);
        assert!(
            text.contains("autonomous agent architecture"),
            "got: {text}"
        );
        assert!(text.contains("strong generalization"), "got: {text}");
        assert!(
            !text.contains("Pricing") && !text.contains("All rights reserved"),
            "nav/footer chrome must be stripped: {text}"
        );
        assert!(
            title.as_deref().unwrap_or("").contains("Test Post")
                || title.as_deref().unwrap_or("").contains("Voyager")
        );
    }

    #[tokio::test]
    async fn wait_briefly_gives_up_on_time_but_lets_the_work_finish() {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let started = Instant::now();
        let slow = wait_briefly(Duration::from_millis(40), async move {
            tokio::time::sleep(Duration::from_millis(160)).await;
            let _ = tx.send("cached");
            "late"
        })
        .await;
        assert_eq!(slow, None);
        assert!(started.elapsed() < Duration::from_millis(150));
        assert_eq!(rx.await.unwrap(), "cached");
        assert_eq!(
            wait_briefly(Duration::from_secs(1), async { 7 }).await,
            Some(7)
        );
    }
}
