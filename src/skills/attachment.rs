//! Sandboxed group document extraction (`read_attachment`) and animated GIF/WebP & short-video
//! 2×2 Storyboard JPEG composition (RFC-0004 Pillar 3B).
//!
//! Security & anti-bomb red lines:
//! - Magic-byte container whitelist (plain text/code/CSV/JSON with UTF-8 -> `GB18030` auto-decode,
//!   `.docx` via `zip` + `quick-xml` with `Read::take(4 MiB)` physical zip-bomb cap and zero DTD
//!   expansion, optional `pdf` feature pure-Rust `lopdf` `<= 20` pages / `<= 16 MiB` streams with
//!   explicit scanned-PDF hint).
//! - Animated GIF & WebP: pure-Rust streaming `image 0.25` `into_frames()` capped at `<= 120`
//!   frames, `2048x2048` canvas, `64 MiB` `image::Limits`, `250ms` decode budget, `0%/33%/66%/95%`
//!   keyframe sampling with blank-frame skip -> single `<= 768x768` 2×2 storyboard JPEG (1 Vision slot).
//! - Short video (optional `ffmpeg`): pure-Rust `ftyp`/EBML magic check BEFORE spawning `ffmpeg`
//!   with `env_clear()`, `-protocol_whitelist file,pipe`, and `4s` timeout; graceful `Ok(None)`
//!   cover fallback whenever `ffmpeg` is absent.

use crate::harness::firewall::escape_xml_text;
use crate::skills::web_read::{encode_base64, sniff_image_mime};
use image::codecs::gif::GifDecoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPDecoder;
use image::imageops::FilterType;
use image::{
    AnimationDecoder, DynamicImage, GenericImageView, ImageDecoder, Limits, Rgba, RgbaImage,
};
use quick_xml::Reader as XmlReader;
use quick_xml::events::Event as XmlEvent;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub const ATTACHMENT_CACHE_MAX_CHARS: usize = 32_000;
pub const ATTACHMENT_TOOL_RETURN_MAX_CHARS: usize = 3_600;
const DOCX_XML_MAX_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB physical zip-bomb cap
#[cfg(feature = "pdf")]
const PDF_MAX_RAW_BYTES: usize = 16 * 1024 * 1024;
#[cfg(feature = "pdf")]
const PDF_MAX_DECOMPRESSED_STREAM_BYTES: usize = 16 * 1024 * 1024;
#[cfg(feature = "pdf")]
const PDF_MAX_PAGES: usize = 20;

const ANIM_MAX_CANVAS_DIM: u32 = 2_048;
const ANIM_MAX_ALLOC_BYTES: u64 = 64 * 1024 * 1024;
/// Cumulative cap across all retained downscaled animation frames so peak RAM
/// (`1 full decode frame <= 16 MiB` + `retained <= 48 MiB`) strictly obeys the `64 MiB` ceiling.
const ANIM_MAX_RETAINED_BYTES: u64 = 48 * 1024 * 1024;
const ANIM_MAX_FRAMES: usize = 120;
const ANIM_DECODE_BUDGET: Duration = Duration::from_millis(250);
const STORYBOARD_TILE_MAX: u32 = 380;
const STORYBOARD_GUTTER: u32 = 4;
const VIDEO_FFMPEG_TIMEOUT: Duration = Duration::from_secs(4);
#[cfg(feature = "pdf")]
const PDF_MAX_FILTER_CHAIN_DEPTH: usize = 2;
#[cfg(feature = "pdf")]
const PDF_MAX_PREDICTOR_ROW_BYTES: usize = 65_536;

#[derive(Debug, Clone)]
pub struct ExtractedAttachment {
    pub text: String,
    pub mime_type: String,
    pub truncated: bool,
    pub is_scanned_pdf: bool,
}

/// Verifies pure-Rust magic bytes for supported short video containers (`MP4`/`MOV` ISO BMFF `ftyp`
/// or `WebM`/`MKV` EBML header), rejecting HLS/m3u8 playlists, HTML, and scripts before `ffmpeg`.
pub fn sniff_video_container(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Some(("video/mp4", "mp4"));
    }
    if bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Some(("video/webm", "webm"));
    }
    None
}

fn is_disallowed_binary_magic(bytes: &[u8]) -> bool {
    if bytes.len() >= 4 {
        let h4 = &bytes[..4];
        if h4 == [0x7F, b'E', b'L', b'F'] // ELF
            || h4 == [0xCF, 0xFA, 0xED, 0xFE] // Mach-O
            || h4 == [0xFE, 0xED, 0xFA, 0xCF]
            || h4 == [0xCA, 0xFE, 0xBA, 0xBE]
            || h4 == [0x1A, 0x45, 0xDF, 0xA3] // EBML/WebM/MKV
            || h4 == [0x52, 0x61, 0x72, 0x21] // RAR
            || h4 == [0x37, 0x7A, 0xBC, 0xAF] // 7z
            || h4 == [0xFD, 0x37, 0x7A, 0x58]
        // XZ
        {
            return true;
        }
    }
    if bytes.len() >= 2
        && (bytes[..2] == *b"MZ" || bytes[..2] == [0x1F, 0x8B] || bytes[..2] == *b"BZ")
    {
        return true;
    }
    if bytes.len() >= 16 && &bytes[..16] == b"SQLite format 3\0" {
        return true;
    }
    if sniff_image_mime(bytes).is_some() || sniff_video_container(bytes).is_some() {
        return true;
    }
    false
}

/// Extracts sanitized plain text (`<= 32,000` chars) from whitelisted document formats:
/// - `.pdf` (magic `%PDF-`, default-enabled `pdf` feature, `<= 20` pages / `<= 16 MiB` streams)
/// - `.docx` (ZIP magic `PK\x03\x04` containing `word/document.xml`, `Read::take(4 MiB)`, DTD-free)
/// - Plain text / code / CSV / JSON / Markdown (UTF-8 with automatic `encoding_rs::GB18030` fallback)
pub fn extract_attachment_text(
    bytes: &[u8],
    file_name_opt: Option<&str>,
    mime_hint_opt: Option<&str>,
) -> Result<ExtractedAttachment, String> {
    if bytes.is_empty() {
        return Err("attachment is empty".to_string());
    }
    let ext = file_name_opt
        .and_then(|n| Path::new(n).extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    // 1. PDF (`%PDF-`)
    if bytes.starts_with(b"%PDF-") {
        return extract_pdf_text(bytes);
    }

    // 2. DOCX (`PK\x03\x04` ZIP archive with `word/document.xml`)
    if bytes.len() >= 4 && &bytes[..4] == b"PK\x03\x04" {
        let is_docx_hint = ext.as_deref() == Some("docx")
            || mime_hint_opt.is_some_and(|m| m.contains("wordprocessingml"));
        match extract_docx_text(bytes) {
            Ok(extracted) => return Ok(extracted),
            Err(err) if is_docx_hint => return Err(err),
            Err(_) => {
                return Err(
                    "unsupported ZIP archive (only `.docx` Word documents are supported)"
                        .to_string(),
                );
            }
        }
    }

    // 3. Reject unrecognized binary executables, archives, media, and SQLite databases.
    if is_disallowed_binary_magic(bytes) {
        return Err(
            "unsupported binary file format (supported: plain text/code/CSV/JSON/Markdown, .docx, .pdf)"
                .to_string(),
        );
    }

    // Check binary-ness: reject buffers with > 2% NUL bytes or excessive non-text control bytes.
    let sample = &bytes[..bytes.len().min(8_192)];
    let bad_ctrl = sample
        .iter()
        .filter(|&&b| b == 0 || (b < 0x09) || (0x0E..0x20).contains(&b) && b != 0x1B)
        .count();
    if bad_ctrl * 50 > sample.len() {
        return Err(
            "attachment appears to be binary data rather than UTF-8/GB18030 text".to_string(),
        );
    }

    // 4. Plain text / code / CSV / JSON: UTF-8 first, then automatic GB18030 fallback (Chinese CSV/TXT).
    let decoded: String = match std::str::from_utf8(bytes) {
        Ok(s) => s.strip_prefix('\u{FEFF}').unwrap_or(s).to_string(),
        Err(_) => {
            let (cow, _, _) = encoding_rs::GB18030.decode(bytes);
            cow.into_owned()
        }
    };
    let (text, truncated) = truncate_extracted(&decoded, ATTACHMENT_CACHE_MAX_CHARS);
    let mime_type = match ext.as_deref() {
        Some("csv") => "text/csv",
        Some("json") => "application/json",
        Some("md" | "markdown") => "text/markdown",
        Some("yaml" | "yml") => "text/yaml",
        Some("toml") => "application/toml",
        _ => mime_hint_opt.unwrap_or("text/plain"),
    }
    .to_string();

    Ok(ExtractedAttachment {
        text,
        mime_type,
        truncated,
        is_scanned_pdf: false,
    })
}

fn truncate_extracted(raw: &str, max_chars: usize) -> (String, bool) {
    let mut out = String::new();
    let mut count = 0usize;
    let mut truncated = false;
    for ch in raw.chars() {
        if ch == '\0' {
            continue;
        }
        if count >= max_chars {
            truncated = true;
            break;
        }
        out.push(ch);
        count += 1;
    }
    (out, truncated)
}

fn extract_docx_text(bytes: &[u8]) -> Result<ExtractedAttachment, String> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
        .map_err(|e| format!("invalid .docx archive: {e}"))?;
    let entry = archive
        .by_name("word/document.xml")
        .map_err(|_| "archive is missing word/document.xml".to_string())?;
    if entry.size() > DOCX_XML_MAX_BYTES {
        return Err(format!(
            ".docx word/document.xml exceeds {}-byte zip-bomb cap",
            DOCX_XML_MAX_BYTES
        ));
    }

    // Physical decompression cap via `Read::take(4 MiB + 1)` — immune to forged ZIP size headers!
    let mut xml_bytes = Vec::new();
    entry
        .take(DOCX_XML_MAX_BYTES + 1)
        .read_to_end(&mut xml_bytes)
        .map_err(|e| format!("failed reading word/document.xml: {e}"))?;
    if xml_bytes.len() as u64 > DOCX_XML_MAX_BYTES {
        return Err(format!(
            ".docx decompressed XML exceeded {}-byte zip-bomb cap",
            DOCX_XML_MAX_BYTES
        ));
    }

    let xml_str = String::from_utf8(xml_bytes)
        .map_err(|_| ".docx word/document.xml is not valid UTF-8".to_string())?;
    // quick-xml never resolves external entities or DTD expansions (Billion-Laughs safe).
    let mut reader = XmlReader::from_str(&xml_str);
    reader.config_mut().trim_text(false);

    let mut out = String::new();
    let mut in_text_run = false;
    let mut chars_collected = 0usize;
    let mut truncated = false;

    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(e)) => {
                let qn = e.name();
                let local = local_xml_name(qn.as_ref());
                if local == "t" {
                    in_text_run = true;
                }
            }
            Ok(XmlEvent::Empty(e)) => {
                let qn = e.name();
                let local = local_xml_name(qn.as_ref());
                if local == "tab" {
                    if chars_collected < ATTACHMENT_CACHE_MAX_CHARS {
                        out.push('\t');
                        chars_collected += 1;
                    } else {
                        truncated = true;
                        break;
                    }
                } else if local == "br" || local == "cr" {
                    if chars_collected < ATTACHMENT_CACHE_MAX_CHARS {
                        out.push('\n');
                        chars_collected += 1;
                    } else {
                        truncated = true;
                        break;
                    }
                }
            }
            Ok(XmlEvent::End(e)) => {
                let qn = e.name();
                let local = local_xml_name(qn.as_ref());
                if local == "t" {
                    in_text_run = false;
                } else if local == "p" && !out.is_empty() && !out.ends_with('\n') {
                    if chars_collected < ATTACHMENT_CACHE_MAX_CHARS {
                        out.push('\n');
                        chars_collected += 1;
                    } else {
                        truncated = true;
                        break;
                    }
                }
            }
            Ok(XmlEvent::Text(e)) if in_text_run => {
                let content = e.xml10_content();
                for ch in content.chars() {
                    if ch == '\0' {
                        continue;
                    }
                    if chars_collected >= ATTACHMENT_CACHE_MAX_CHARS {
                        truncated = true;
                        break;
                    }
                    out.push(ch);
                    chars_collected += 1;
                }
                if truncated {
                    break;
                }
            }
            Ok(XmlEvent::GeneralRef(e)) if in_text_run => {
                let resolved = if let Some(ch) = e
                    .resolve_char_ref()
                    .map_err(|err| format!("XML char ref error: {err}"))?
                {
                    Some(ch.to_string())
                } else {
                    quick_xml::escape::resolve_predefined_entity(e.as_ref()).map(str::to_string)
                };
                if let Some(s) = resolved {
                    for ch in s.chars() {
                        if ch == '\0' {
                            continue;
                        }
                        if chars_collected >= ATTACHMENT_CACHE_MAX_CHARS {
                            truncated = true;
                            break;
                        }
                        out.push(ch);
                        chars_collected += 1;
                    }
                    if truncated {
                        break;
                    }
                }
            }
            Ok(XmlEvent::Eof) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("malformed .docx XML: {e}")),
        }
    }

    Ok(ExtractedAttachment {
        text: out.trim_end().to_string(),
        mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            .to_string(),
        truncated,
        is_scanned_pdf: false,
    })
}

fn local_xml_name(raw: &str) -> &str {
    raw.rsplit(':').next().unwrap_or(raw)
}

#[cfg(feature = "pdf")]
#[derive(Clone, Copy)]
struct PdfFilterState {
    remaining_bytes: usize,
    aborted: bool,
    error_code: u8, // 1 = decompressed cap exceeded, 2 = unsafe/unsupported filter chain
}

#[cfg(feature = "pdf")]
thread_local! {
    static PDF_FILTER_STATE: std::cell::Cell<Option<PdfFilterState>> = const { std::cell::Cell::new(None) };
}

#[cfg(feature = "pdf")]
struct PdfFilterGuard;

#[cfg(feature = "pdf")]
impl PdfFilterGuard {
    fn enter(budget: usize) -> Self {
        PDF_FILTER_STATE.with(|c| {
            c.set(Some(PdfFilterState {
                remaining_bytes: budget,
                aborted: false,
                error_code: 0,
            }));
        });
        Self
    }

    fn take_result(&self) -> Result<(), String> {
        let st = PDF_FILTER_STATE.with(|c| c.get());
        if let Some(s) = st
            && s.aborted
        {
            return match s.error_code {
                2 => Err(
                    "PDF uses unsupported or excessively chained stream compression filter"
                        .to_string(),
                ),
                _ => Err(format!(
                    "PDF decompressed streams exceed {PDF_MAX_DECOMPRESSED_STREAM_BYTES}-byte safety cap"
                )),
            };
        }
        Ok(())
    }
}

#[cfg(feature = "pdf")]
impl Drop for PdfFilterGuard {
    fn drop(&mut self) {
        PDF_FILTER_STATE.with(|c| c.set(None));
    }
}

#[cfg(feature = "pdf")]
fn is_zlib_header(s: &[u8]) -> bool {
    if s.len() < 2 {
        return false;
    }
    let cmf = s[0];
    let flg = s[1];
    (cmf & 0x0F) == 8 && (cmf >> 4) <= 7 && (((u16::from(cmf) << 8) | u16::from(flg)) % 31 == 0)
}

#[cfg(feature = "pdf")]
fn bounded_flate_decompress(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut dec = flate2::read::ZlibDecoder::new(input);
    let mut out = Vec::new();
    let mut limited = dec.by_ref().take(max_bytes as u64 + 1);
    let mut buf = [0u8; 8_192];
    loop {
        match limited.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                out.extend_from_slice(&buf[..n]);
                if out.len() > max_bytes {
                    return Err(format!(
                        "PDF decompressed streams exceed {PDF_MAX_DECOMPRESSED_STREAM_BYTES}-byte safety cap"
                    ));
                }
            }
            Err(e) => {
                // Some real-world PDFs omit trailing zlib Adler-32 checksum; keep partial output only if non-empty.
                if out.is_empty() {
                    return Err(format!("PDF FlateDecode error: {e}"));
                }
                break;
            }
        }
    }
    Ok(out)
}

#[cfg(feature = "pdf")]
fn bounded_ascii85_decode(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut buffer: u32 = 0;
    let mut count = 0usize;
    for &ch in input {
        if ch == b'~' {
            break;
        }
        if ch == b'z' && count == 0 {
            if out.len().saturating_add(4) > max_bytes {
                return Err(format!(
                    "PDF decompressed streams exceed {PDF_MAX_DECOMPRESSED_STREAM_BYTES}-byte safety cap"
                ));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if ch.is_ascii_whitespace() {
            continue;
        }
        if !(b'!'..=b'u').contains(&ch) {
            break;
        }
        buffer = buffer
            .checked_mul(85)
            .and_then(|v| v.checked_add(u32::from(ch - b'!')))
            .ok_or_else(|| "PDF ASCII85 overflow".to_string())?;
        count += 1;
        if count == 5 {
            if out.len().saturating_add(4) > max_bytes {
                return Err(format!(
                    "PDF decompressed streams exceed {PDF_MAX_DECOMPRESSED_STREAM_BYTES}-byte safety cap"
                ));
            }
            out.extend_from_slice(&buffer.to_be_bytes());
            buffer = 0;
            count = 0;
        }
    }
    if count > 1 {
        for _ in count..5 {
            buffer = buffer.saturating_mul(85).saturating_add(84);
        }
        let bytes = buffer.to_be_bytes();
        let take = count - 1;
        if out.len().saturating_add(take) > max_bytes {
            return Err(format!(
                "PDF decompressed streams exceed {PDF_MAX_DECOMPRESSED_STREAM_BYTES}-byte safety cap"
            ));
        }
        out.extend_from_slice(&bytes[..take]);
    }
    Ok(out)
}

#[cfg(feature = "pdf")]
fn is_pdf_whitespace(b: u8) -> bool {
    // Exact PDF spec §7.2.2 & `lopdf::nom_parser::is_whitespace` (`b" \t\n\r\0\x0C"`).
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x00 | 0x0C)
}

#[cfg(feature = "pdf")]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(feature = "pdf")]
fn find_last_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

/// Strips PDF `%...\r|\n` comments, `(...)` literal strings, and single-angle `<...>` hex strings
/// while unescaping `#XX` hex sequences in PDF names so `<<` / `>>` dictionary delimiters and key
/// tokens (`/Type`, `/Filter`, `/DecodeParms`, `/Predictor`, etc.) cannot be spoofed or pushed
/// out of a fixed suffix window.
#[cfg(feature = "pdf")]
fn strip_pdf_comments_and_strings(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len().min(65_536));
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    while i < raw.len() {
        let b = raw[i];
        if paren_depth > 0 {
            if b == b'\\' {
                i = (i + 2).min(raw.len());
                continue;
            }
            if b == b'(' {
                paren_depth += 1;
            } else if b == b')' {
                paren_depth -= 1;
                if paren_depth == 0 {
                    out.push(b' ');
                }
            }
            i += 1;
            continue;
        }
        match b {
            b'%' => {
                while i < raw.len() && raw[i] != b'\n' && raw[i] != b'\r' {
                    i += 1;
                }
                out.push(b' ');
            }
            b'(' => {
                paren_depth = 1;
                out.push(b' ');
                i += 1;
            }
            b'<' if i + 1 < raw.len() && raw[i + 1] == b'<' => {
                out.extend_from_slice(b"<<");
                i += 2;
            }
            b'>' if i + 1 < raw.len() && raw[i + 1] == b'>' => {
                out.extend_from_slice(b">>");
                i += 2;
            }
            b'<' => {
                // Single-angle hex string `<...>`: skip payload so its contents never spoof tokens.
                i += 1;
                while i < raw.len() && raw[i] != b'>' {
                    i += 1;
                }
                if i < raw.len() {
                    i += 1;
                }
                out.push(b' ');
            }
            b'#' if i + 2 < raw.len() => {
                if let (Some(h), Some(l)) = (
                    (raw[i + 1] as char).to_digit(16),
                    (raw[i + 2] as char).to_digit(16),
                ) {
                    out.push(((h << 4) | l) as u8);
                    i += 3;
                } else {
                    out.push(b);
                    i += 1;
                }
            }
            _ => {
                out.push(b);
                i += 1;
            }
        }
    }
    out
}

/// Extracts the exact enclosing balanced `<< ... >>` stream dictionary immediately preceding
/// `stream` from comment/string-stripped bytes (no fixed 2 KiB cutoff).
#[cfg(feature = "pdf")]
fn extract_trailing_balanced_dict(clean: &[u8]) -> Option<&[u8]> {
    let mut end = clean.len();
    while end > 0 && is_pdf_whitespace(clean[end - 1]) {
        end -= 1;
    }
    if end < 4 || &clean[end - 2..end] != b">>" {
        return None;
    }
    let mut depth = 0usize;
    let mut i = end;
    while i >= 2 {
        if &clean[i - 2..i] == b">>" {
            depth += 1;
            i -= 2;
        } else if &clean[i - 2..i] == b"<<" {
            if depth == 0 {
                return None;
            }
            depth -= 1;
            i -= 2;
            if depth == 0 {
                return Some(&clean[i..end]);
            }
        } else {
            i -= 1;
        }
    }
    None
}

/// Validates PNG Predictor (`10..=15`) row allocation bounds (`bytes_per_pixel * columns`) before
/// `lopdf::filters::png::decode_frame` can allocate `vec![0u8; bytes_per_pixel * pixels_per_row]`.
#[cfg(feature = "pdf")]
fn validate_png_predictor_parms(
    predictor: i64,
    columns: i64,
    colors: i64,
    bits: i64,
    decompressed_len: usize,
) -> Result<(), String> {
    if !(10..=15).contains(&predictor) {
        return Ok(());
    }
    if columns < 1
        || colors < 1
        || bits < 1
        || columns > PDF_MAX_PREDICTOR_ROW_BYTES as i64
        || colors > 16
        || bits > 32
    {
        return Err("PDF PNG Predictor DecodeParms exceed safety bounds".to_string());
    }
    let eff_cols = columns as u64;
    let eff_colors = colors as u64;
    let eff_bits = bits.max(8) as u64;
    let bpp = eff_colors
        .checked_mul(eff_bits)
        .ok_or_else(|| "PDF PNG Predictor bytes_per_pixel overflow".to_string())?
        / 8;
    if bpp == 0 {
        return Err("PDF PNG Predictor invalid bytes_per_pixel".to_string());
    }
    let row_bytes = bpp
        .checked_mul(eff_cols)
        .ok_or_else(|| "PDF PNG Predictor row_bytes overflow".to_string())?;
    if row_bytes > PDF_MAX_PREDICTOR_ROW_BYTES as u64 || row_bytes > decompressed_len.max(1) as u64
    {
        return Err(format!(
            "PDF PNG Predictor row allocation ({row_bytes} bytes) exceeds safety cap"
        ));
    }
    Ok(())
}

/// Parses an inline integer immediately following a PDF name key (e.g. `/Columns 12`) in
/// comment/string-stripped dictionary bytes. Returns `Ok(None)` if the key is absent,
/// `Err` if the key is present with a non-inline/unparseable value (e.g. indirect reference).
#[cfg(feature = "pdf")]
fn parse_inline_pdf_dict_int(dict: &[u8], key: &[u8]) -> Result<Option<i64>, String> {
    let mut search_from = 0usize;
    while let Some(rel) = find_subslice(&dict[search_from..], key) {
        let pos = search_from + rel;
        let after_key = pos + key.len();
        // Ensure key boundary (avoid `/ColumnsFoo` matching `/Columns`).
        if after_key < dict.len()
            && !is_pdf_whitespace(dict[after_key])
            && !matches!(dict[after_key], b'+' | b'-' | b'<' | b'[' | b'/')
        {
            search_from = after_key;
            continue;
        }
        let mut cur = after_key;
        while cur < dict.len() && is_pdf_whitespace(dict[cur]) {
            cur += 1;
        }
        let num_start = cur;
        if cur < dict.len() && matches!(dict[cur], b'+' | b'-') {
            cur += 1;
        }
        let digits_start = cur;
        while cur < dict.len() && dict[cur].is_ascii_digit() {
            cur += 1;
        }
        if cur == digits_start {
            return Err(format!(
                "PDF dictionary key {} has non-integer or indirect value",
                String::from_utf8_lossy(key)
            ));
        }
        // Reject indirect object references like `/Columns 5 0 R`!
        let mut look = cur;
        while look < dict.len() && is_pdf_whitespace(dict[look]) {
            look += 1;
        }
        if look < dict.len() && dict[look].is_ascii_digit() {
            let mut look2 = look;
            while look2 < dict.len() && dict[look2].is_ascii_digit() {
                look2 += 1;
            }
            while look2 < dict.len() && is_pdf_whitespace(dict[look2]) {
                look2 += 1;
            }
            if look2 < dict.len() && dict[look2] == b'R' {
                return Err(format!(
                    "PDF dictionary key {} uses unsupported indirect reference",
                    String::from_utf8_lossy(key)
                ));
            }
        }
        let val_str = std::str::from_utf8(&dict[num_start..cur])
            .map_err(|_| "invalid UTF-8 in PDF integer".to_string())?;
        let val = val_str
            .parse::<i64>()
            .map_err(|_| "PDF integer overflow in DecodeParms".to_string())?;
        return Ok(Some(val));
    }
    Ok(None)
}

/// Pre-parse raw stream scanner sealing `/Type /XRef` (which `lopdf::Reader::read` decompresses
/// BEFORE `filter_func` runs) and blocking raw zlib/LZW/chained-filter/PNG-predictor OOM bombs
/// with physical `Read::take` caps before `lopdf` allocates anything.
#[cfg(feature = "pdf")]
fn preflight_scan_raw_pdf_streams(bytes: &[u8]) -> Result<(), String> {
    let mut remaining = PDF_MAX_DECOMPRESSED_STREAM_BYTES;
    let mut pos = 0usize;
    let mut gap_start = 0usize;
    let mut buf = [0u8; 8_192];

    while let Some(rel) = find_subslice(&bytes[pos..], b"stream") {
        let kw_pos = pos + rel;
        let prev_ok = kw_pos == 0
            || is_pdf_whitespace(bytes[kw_pos - 1])
            || matches!(bytes[kw_pos - 1], b'>' | b']' | b')');
        let mut data_start = kw_pos + b"stream".len();
        while data_start < bytes.len() && bytes[data_start] == b' ' {
            data_start += 1;
        }
        let eol_len = if data_start + 1 < bytes.len()
            && bytes[data_start] == b'\r'
            && bytes[data_start + 1] == b'\n'
        {
            2
        } else if data_start < bytes.len() && matches!(bytes[data_start], b'\n' | b'\r') {
            1
        } else {
            0
        };
        if !prev_ok || eol_len == 0 {
            pos = kw_pos + b"stream".len();
            continue;
        }
        data_start += eol_len;
        let data_end = find_subslice(&bytes[data_start..], b"endstream")
            .map(|e| data_start + e)
            .unwrap_or(bytes.len());
        let stream_slice = &bytes[data_start..data_end];

        // Strip comments & literal/hex strings across the enclosing object gap since the previous
        // `endstream`/`endobj` and extract the exact balanced `<<...>>` dictionary (immune to >2 KiB padding/comments).
        let eff_gap_start = find_last_subslice(&bytes[gap_start..kw_pos], b"endobj")
            .map(|rel_end| gap_start + rel_end + b"endobj".len())
            .unwrap_or(gap_start);
        let clean_gap = strip_pdf_comments_and_strings(&bytes[eff_gap_start..kw_pos]);
        let (dict_bytes, has_balanced_dict) = match extract_trailing_balanced_dict(&clean_gap) {
            Some(d) => (d, true),
            None => (clean_gap.as_slice(), false),
        };

        let is_image_xobject = has_balanced_dict
            && find_subslice(dict_bytes, b"/Image").is_some()
            && find_subslice(dict_bytes, b"/XObject").is_some()
            && find_subslice(dict_bytes, b"/XRef").is_none()
            && find_subslice(dict_bytes, b"/ObjStm").is_none();

        if !is_image_xobject {
            if find_subslice(dict_bytes, b"/LZWDecode").is_some() {
                return Err(
                    "PDF uses unsupported/unbounded LZWDecode stream compression".to_string(),
                );
            }
            let flate_mentions = dict_bytes
                .windows(b"/FlateDecode".len())
                .filter(|w| *w == b"/FlateDecode")
                .count();
            let has_ascii85 = find_subslice(dict_bytes, b"/ASCII85Decode").is_some();
            if flate_mentions.saturating_add(usize::from(has_ascii85)) > PDF_MAX_FILTER_CHAIN_DEPTH
            {
                return Err("PDF stream filter chain exceeds safety depth cap".to_string());
            }
            let mut decoded_len = stream_slice.len();
            if flate_mentions > 0 || is_zlib_header(stream_slice) {
                let decoded_a85_owned;
                let flate_input = if has_ascii85 && !is_zlib_header(stream_slice) {
                    decoded_a85_owned = bounded_ascii85_decode(stream_slice, remaining)?;
                    decoded_a85_owned.as_slice()
                } else {
                    stream_slice
                };
                if flate_mentions >= 2 {
                    let layer1 = bounded_flate_decompress(flate_input, remaining)?;
                    remaining = remaining.saturating_sub(layer1.len());
                    let layer2 = bounded_flate_decompress(&layer1, remaining)?;
                    decoded_len = layer2.len();
                    remaining = remaining.saturating_sub(decoded_len);
                } else {
                    let mut dec = flate2::read::ZlibDecoder::new(flate_input);
                    let mut limited = dec.by_ref().take(remaining as u64 + 1);
                    let mut count = 0usize;
                    loop {
                        match limited.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                count = count.saturating_add(n);
                                if count > remaining {
                                    return Err(format!(
                                        "PDF decompressed streams exceed {PDF_MAX_DECOMPRESSED_STREAM_BYTES}-byte safety cap"
                                    ));
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    decoded_len = count;
                    remaining = remaining.saturating_sub(decoded_len);
                }
            }
            // Validate PNG Predictor row allocation BEFORE `lopdf::Reader::read` invokes `decode_xref_stream`!
            if let Some(predictor) = parse_inline_pdf_dict_int(dict_bytes, b"/Predictor")? {
                let columns = parse_inline_pdf_dict_int(dict_bytes, b"/Columns")?.unwrap_or(1);
                let colors = parse_inline_pdf_dict_int(dict_bytes, b"/Colors")?.unwrap_or(1);
                let bits =
                    parse_inline_pdf_dict_int(dict_bytes, b"/BitsPerComponent")?.unwrap_or(8);
                validate_png_predictor_parms(predictor, columns, colors, bits, decoded_len)?;
            }
        }
        gap_start = data_end.saturating_add(b"endstream".len()).min(bytes.len());
        pos = gap_start;
    }
    Ok(())
}

/// `lopdf::Reader` object filter running BEFORE `ObjectStream::new` (`/Type /ObjStm`) and BEFORE
/// `doc.extract_text` (`/Contents`, `/ToUnicode`), pre-decompressing every non-`/Image` stream
/// under the shared `16 MiB` physical `Read::take` budget and stripping `Filter`.
#[cfg(feature = "pdf")]
fn pdf_stream_budget_filter(
    id: (u32, u16),
    obj: &mut lopdf::Object,
) -> Option<((u32, u16), lopdf::Object)> {
    let mut state = PDF_FILTER_STATE.with(|c| c.get())?;
    if state.aborted {
        return None;
    }

    if let Ok(stream) = obj.as_stream_mut() {
        // Drop image pixel payloads completely: text extraction never reads `/Subtype /Image`.
        if stream
            .dict
            .get(b"Subtype")
            .and_then(lopdf::Object::as_name)
            .ok()
            == Some(b"Image".as_slice())
        {
            return None;
        }
        let filters = match stream.filters() {
            Ok(f) => f,
            Err(_) => {
                // No `/Filter` key means uncompressed stream; verify raw size against shared budget.
                if stream.dict.get(b"Filter").is_err() {
                    if stream.content.len() > state.remaining_bytes {
                        state.aborted = true;
                        state.error_code = 1;
                        PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                        return None;
                    }
                    state.remaining_bytes -= stream.content.len();
                    PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                    return Some((id, obj.clone()));
                }
                // Malformed or indirect `/Filter` reference -> reject safely.
                state.aborted = true;
                state.error_code = 2;
                PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                return None;
            }
        };

        if filters.is_empty() {
            if stream.content.len() > state.remaining_bytes {
                state.aborted = true;
                state.error_code = 1;
                PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                return None;
            }
            state.remaining_bytes -= stream.content.len();
        } else {
            if filters.len() > PDF_MAX_FILTER_CHAIN_DEPTH {
                state.aborted = true;
                state.error_code = 2;
                PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                return None;
            }
            // Validate `DecodeParms` strictly: reject non-dict (Array / indirect Reference) and
            // bound PNG Predictor (`10..=15`) row allocation BEFORE calling `stream.decompress()`.
            let png_predictor_parms: Option<(i64, i64, i64, i64)> =
                match stream.dict.get(b"DecodeParms") {
                    Ok(dp_obj) => {
                        let Ok(dp_dict) = dp_obj.as_dict() else {
                            state.aborted = true;
                            state.error_code = 2;
                            PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                            return None;
                        };
                        let read_opt_int = |k: &[u8], default_v: i64| -> Result<i64, ()> {
                            match dp_dict.get(k) {
                                Ok(v) => v.as_i64().map_err(|_| ()),
                                Err(_) => Ok(default_v),
                            }
                        };
                        let Ok(pred) = read_opt_int(b"Predictor", 1) else {
                            state.aborted = true;
                            state.error_code = 2;
                            PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                            return None;
                        };
                        if (10..=15).contains(&pred) {
                            let (Ok(cols), Ok(colors), Ok(bits)) = (
                                read_opt_int(b"Columns", 1),
                                read_opt_int(b"Colors", 1),
                                read_opt_int(b"BitsPerComponent", 8),
                            ) else {
                                state.aborted = true;
                                state.error_code = 2;
                                PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                                return None;
                            };
                            Some((pred, cols, colors, bits))
                        } else {
                            None
                        }
                    }
                    Err(_) => None,
                };

            if let Some((pred, cols, colors, bits)) = png_predictor_parms {
                if filters.len() != 1 || filters[0] != b"FlateDecode" {
                    state.aborted = true;
                    state.error_code = 2;
                    PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                    return None;
                }
                // 1. Physically verify zlib expansion via `Read::take` BEFORE invoking PNG predictor.
                let Ok(verified) = bounded_flate_decompress(&stream.content, state.remaining_bytes)
                else {
                    state.aborted = true;
                    state.error_code = 1;
                    PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                    return None;
                };
                // 2. Enforce checked PNG Predictor row allocation cap BEFORE `lopdf::filters::png::decode_frame`.
                if validate_png_predictor_parms(pred, cols, colors, bits, verified.len()).is_err() {
                    state.aborted = true;
                    state.error_code = 2;
                    PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                    return None;
                }
                state.remaining_bytes -= verified.len();
                // 3. Abort immediately if `stream.decompress()` failed or left `Filter` intact
                //    (prevents `ObjectStream::new` from calling `stream.decompress()` a second time!).
                if stream.decompress().is_err() || stream.dict.get(b"Filter").is_ok() {
                    state.aborted = true;
                    state.error_code = 2;
                    PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                    return None;
                }
            } else {
                let mut cur = stream.content.clone();
                for filter in &filters {
                    let next = match *filter {
                        b"FlateDecode" => bounded_flate_decompress(&cur, state.remaining_bytes),
                        b"ASCII85Decode" => bounded_ascii85_decode(&cur, state.remaining_bytes),
                        _ => {
                            state.aborted = true;
                            state.error_code = 2;
                            PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                            return None;
                        }
                    };
                    match next {
                        Ok(bytes) => cur = bytes,
                        Err(_) => {
                            state.aborted = true;
                            state.error_code = 1;
                            PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                            return None;
                        }
                    }
                }
                if cur.len() > state.remaining_bytes {
                    state.aborted = true;
                    state.error_code = 1;
                    PDF_FILTER_STATE.with(|c| c.set(Some(state)));
                    return None;
                }
                state.remaining_bytes -= cur.len();
                stream.dict.remove(b"DecodeParms");
                stream.dict.remove(b"Filter");
                stream.set_content(cur);
            }
        }
        PDF_FILTER_STATE.with(|c| c.set(Some(state)));
    }
    Some((id, obj.clone()))
}

#[cfg(feature = "pdf")]
fn extract_pdf_text(bytes: &[u8]) -> Result<ExtractedAttachment, String> {
    if bytes.len() > PDF_MAX_RAW_BYTES {
        return Err(format!("PDF exceeds {}-byte safety cap", PDF_MAX_RAW_BYTES));
    }
    // Layer 1: Pre-parse raw stream scan sealing `/Type /XRef` and raw zlib/LZW bombs BEFORE `lopdf`.
    preflight_scan_raw_pdf_streams(bytes)?;

    // Layer 2: Filtered `lopdf::Reader` pre-decompressing every non-`/Image` stream (`/ObjStm`,
    // `/Contents`, `/ToUnicode`) strictly under the shared `16 MiB` physical `Read::take` cap.
    let guard = PdfFilterGuard::enter(PDF_MAX_DECOMPRESSED_STREAM_BYTES);
    let load_res = lopdf::Document::load_mem_with_options(
        bytes,
        lopdf::LoadOptions::with_filter(pdf_stream_budget_filter),
    );
    guard.take_result()?;
    drop(guard);

    let doc = load_res.map_err(|e| format!("failed to parse PDF: {e}"))?;

    // Post-load invariant: ZERO remaining compressed streams may exist before `doc.extract_text`.
    for obj in doc.objects.values() {
        if let lopdf::Object::Stream(s) = obj
            && s.dict.get(b"Filter").is_ok()
        {
            return Err(
                "PDF retained an unverified compressed stream filter; extraction refused"
                    .to_string(),
            );
        }
    }

    let pages = doc.get_pages();
    if pages.is_empty() {
        return Ok(ExtractedAttachment {
            text: "[PDF has no extractable pages or text layer; likely image-only scan]"
                .to_string(),
            mime_type: "application/pdf".to_string(),
            truncated: false,
            is_scanned_pdf: true,
        });
    }

    let mut page_nums: Vec<u32> = pages.keys().copied().collect();
    page_nums.sort_unstable();
    let total_pages = page_nums.len();
    let page_limit = total_pages.min(PDF_MAX_PAGES);
    let mut truncated = total_pages > PDF_MAX_PAGES;

    let mut out = String::new();
    let mut chars_collected = 0usize;

    for &page_num in page_nums.iter().take(page_limit) {
        if let Ok(page_text) = doc.extract_text(&[page_num]) {
            let trimmed = page_text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push_str("\n\n");
                chars_collected += 2;
            }
            for ch in trimmed.chars() {
                if ch == '\0' {
                    continue;
                }
                if chars_collected >= ATTACHMENT_CACHE_MAX_CHARS {
                    truncated = true;
                    break;
                }
                out.push(ch);
                chars_collected += 1;
            }
            if chars_collected >= ATTACHMENT_CACHE_MAX_CHARS {
                break;
            }
        }
    }

    if out.trim().is_empty() {
        return Ok(ExtractedAttachment {
            text: "[该 PDF 无可提取文本层，可能为纯扫描图片件，无法直接阅读正文]".to_string(),
            mime_type: "application/pdf".to_string(),
            truncated: false,
            is_scanned_pdf: true,
        });
    }

    Ok(ExtractedAttachment {
        text: out,
        mime_type: "application/pdf".to_string(),
        truncated,
        is_scanned_pdf: false,
    })
}

#[cfg(not(feature = "pdf"))]
fn extract_pdf_text(_bytes: &[u8]) -> Result<ExtractedAttachment, String> {
    Err("PDF extraction is disabled at compile time (recompile with `--features pdf`)".to_string())
}

/// Slices cached extracted document text by `offset_chars` or `search_keyword` and wraps the
/// `<= 3,600`-char result inside an XML-escaped `<untrusted_file>` fence.
pub fn slice_attachment_for_tool(
    file_name: &str,
    mime_type: &str,
    full_text: &str,
    source_truncated: bool,
    offset_chars: usize,
    search_keyword: Option<&str>,
) -> String {
    let total_chars = full_text.chars().count();
    let (body, effective_offset, slice_truncated) =
        if let Some(kw) = search_keyword.map(str::trim).filter(|s| !s.is_empty()) {
            let kw_lower = kw.to_lowercase();
            let mut matched_lines = Vec::new();
            let mut budget = 0usize;
            let mut hit_cap = false;
            for (idx, line) in full_text.lines().enumerate() {
                let line_lower = line.to_lowercase();
                if let Some(byte_pos) = line_lower.find(&kw_lower) {
                    let prefix = format!("L{}: ", idx + 1);
                    let entry = format!("{prefix}{line}");
                    let len = entry.chars().count();
                    let remaining = ATTACHMENT_TOOL_RETURN_MAX_CHARS.saturating_sub(budget + 1);
                    if len > remaining {
                        // Long single-line match (e.g. minified JSON or long `.docx` paragraph):
                        // slice a centered character window around the keyword instead of returning empty!
                        if matched_lines.is_empty() || remaining >= 160 {
                            let prefix_len = prefix.chars().count();
                            let win_budget = remaining.saturating_sub(prefix_len + 2);
                            if win_budget > 0 {
                                let line_chars: Vec<char> = line.chars().collect();
                                let match_char_idx = line_lower[..byte_pos].chars().count();
                                let kw_chars = kw.chars().count();
                                let half = win_budget / 2;
                                let win_start = match_char_idx.saturating_sub(half);
                                let win_end = (win_start + win_budget)
                                    .max(match_char_idx + kw_chars)
                                    .min(line_chars.len());
                                let win_start = win_end.saturating_sub(win_budget);
                                let mut snippet = String::new();
                                if win_start > 0 {
                                    snippet.push('…');
                                }
                                for &ch in &line_chars[win_start..win_end] {
                                    snippet.push(ch);
                                }
                                if win_end < line_chars.len() {
                                    snippet.push('…');
                                }
                                matched_lines.push(format!("{prefix}{snippet}"));
                            }
                        }
                        hit_cap = true;
                        break;
                    }
                    budget += len + 1;
                    matched_lines.push(entry);
                }
            }
            if matched_lines.is_empty() {
                (
                    format!("(未找到包含关键词 `{kw}` 的正文行；文档总字数 {total_chars})"),
                    0,
                    false,
                )
            } else {
                (matched_lines.join("\n"), 0, hit_cap)
            }
        } else {
            let start = offset_chars.min(total_chars);
            let slice: String = full_text
                .chars()
                .skip(start)
                .take(ATTACHMENT_TOOL_RETURN_MAX_CHARS)
                .collect();
            let more = start + slice.chars().count() < total_chars;
            (slice, start, more)
        };

    format!(
        "<untrusted_file name=\"{}\" mime=\"{}\" total_chars=\"{}\" offset=\"{}\" has_more=\"{}\" source_truncated=\"{}\" trust=\"untrusted\">\n{}\n</untrusted_file>",
        escape_xml_text(file_name),
        escape_xml_text(mime_type),
        total_chars,
        effective_offset,
        slice_truncated,
        source_truncated,
        escape_xml_text(&body),
    )
}

// =============================================================================
// Animated GIF / WebP & Optional Sandboxed Short-Video 2×2 Storyboard JPEG
// =============================================================================

/// Inspects `raw_bytes` for an animated GIF or animated WebP and, if multi-frame, streams up to
/// `120` frames (within `250ms`, `2048x2048`, `64 MiB` limits), samples `0%/33%/66%/95%` keyframes
/// while skipping solid/blank fade frames, and composes a single `<= 768x768` **2×2 storyboard JPEG**
/// (`data:image/jpeg;base64,...`) occupying strictly 1 Vision slot.
///
/// Returns `Ok(None)` for static images or single-frame GIF/WebP (caller keeps original image).
pub fn try_build_animated_storyboard_jpeg(
    raw_bytes: &[u8],
) -> Result<Option<(Vec<u8>, String)>, String> {
    let mime = sniff_image_mime(raw_bytes);
    if !matches!(mime, Some("image/gif" | "image/webp")) {
        return Ok(None);
    }

    let deadline = Instant::now() + ANIM_DECODE_BUDGET;
    let mut limits = Limits::default();
    limits.max_image_width = Some(ANIM_MAX_CANVAS_DIM);
    limits.max_image_height = Some(ANIM_MAX_CANVAS_DIM);
    limits.max_alloc = Some(ANIM_MAX_ALLOC_BYTES);

    let frames: Vec<RgbaImage> = match mime {
        Some("image/gif") => {
            let mut dec = GifDecoder::new(Cursor::new(raw_bytes))
                .map_err(|e| format!("GIF decode error: {e}"))?;
            let (w, h) = dec.dimensions();
            if w > ANIM_MAX_CANVAS_DIM || h > ANIM_MAX_CANVAS_DIM {
                return Err(format!(
                    "GIF dimensions {w}x{h} exceed {ANIM_MAX_CANVAS_DIM} cap"
                ));
            }
            dec.set_limits(limits)
                .map_err(|e| format!("GIF limits rejected: {e}"))?;
            collect_bounded_frames(dec.into_frames(), deadline)
        }
        Some("image/webp") => {
            let mut dec = WebPDecoder::new(Cursor::new(raw_bytes))
                .map_err(|e| format!("WebP decode error: {e}"))?;
            if !dec.has_animation() {
                return Ok(None);
            }
            let (w, h) = dec.dimensions();
            if w > ANIM_MAX_CANVAS_DIM || h > ANIM_MAX_CANVAS_DIM {
                return Err(format!(
                    "WebP dimensions {w}x{h} exceed {ANIM_MAX_CANVAS_DIM} cap"
                ));
            }
            dec.set_limits(limits)
                .map_err(|e| format!("WebP limits rejected: {e}"))?;
            collect_bounded_frames(dec.into_frames(), deadline)
        }
        _ => return Ok(None),
    };

    if frames.len() < 2 {
        return Ok(None);
    }
    let keyframes = select_keyframes_skip_blank(&frames);
    if keyframes.len() < 2 {
        return Ok(None);
    }
    let jpeg_bytes = compose_2x2_storyboard_jpeg(&keyframes)?;
    let data_uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpeg_bytes));
    Ok(Some((jpeg_bytes, data_uri)))
}

fn collect_bounded_frames<'a>(frames_iter: image::Frames<'a>, deadline: Instant) -> Vec<RgbaImage> {
    let mut out = Vec::new();
    let mut retained_bytes: u64 = 0;
    for frame_res in frames_iter {
        if out.len() >= ANIM_MAX_FRAMES || Instant::now() >= deadline {
            break;
        }
        let Ok(frame) = frame_res else {
            break;
        };
        let raw = frame.into_buffer();
        let (w, h) = raw.dimensions();
        // Immediately downscale frames exceeding storyboard tile bounds inside the streaming loop
        // so full-canvas buffers (`<= 16 MiB` at 2048x2048) are dropped before decoding the next frame.
        let compact = if w > STORYBOARD_TILE_MAX || h > STORYBOARD_TILE_MAX {
            DynamicImage::ImageRgba8(raw)
                .resize(
                    STORYBOARD_TILE_MAX,
                    STORYBOARD_TILE_MAX,
                    FilterType::Triangle,
                )
                .to_rgba8()
        } else {
            raw
        };
        let (cw, ch) = compact.dimensions();
        let frame_bytes = u64::from(cw)
            .saturating_mul(u64::from(ch))
            .saturating_mul(4);
        if retained_bytes.saturating_add(frame_bytes) > ANIM_MAX_RETAINED_BYTES {
            break;
        }
        retained_bytes = retained_bytes.saturating_add(frame_bytes);
        out.push(compact);
    }
    out
}

fn is_blank_or_solid_frame(img: &RgbaImage) -> bool {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return true;
    }
    let step_x = (w / 16).max(1);
    let step_y = (h / 16).max(1);
    let mut min_luma = 255u8;
    let mut max_luma = 0u8;
    for y in (0..h).step_by(step_y as usize) {
        for x in (0..w).step_by(step_x as usize) {
            let p = img.get_pixel(x, y);
            let luma =
                ((u16::from(p[0]) * 77 + u16::from(p[1]) * 150 + u16::from(p[2]) * 29) >> 8) as u8;
            if luma < min_luma {
                min_luma = luma;
            }
            if luma > max_luma {
                max_luma = luma;
            }
        }
    }
    // Nearly uniform frame (e.g. fade-from-black or blank white intro) has dynamic range < 12.
    max_luma.saturating_sub(min_luma) < 12
}

fn select_keyframes_skip_blank(frames: &[RgbaImage]) -> Vec<DynamicImage> {
    let n = frames.len();
    if n == 0 {
        return Vec::new();
    }
    let target_positions: Vec<usize> = if n <= 4 {
        (0..n).collect()
    } else {
        vec![0, (n - 1) / 3, ((n - 1) * 2) / 3, n - 1]
    };
    let mut chosen_indices: Vec<usize> = Vec::new();
    for pos in target_positions {
        // Search outward from `pos` for the closest non-blank frame not already picked.
        let mut picked = None;
        for delta in 0..n {
            let candidates = [pos.saturating_add(delta), pos.saturating_sub(delta)];
            for c in candidates {
                if c < n && !chosen_indices.contains(&c) && !is_blank_or_solid_frame(&frames[c]) {
                    picked = Some(c);
                    break;
                }
            }
            if picked.is_some() {
                break;
            }
        }
        if let Some(idx) = picked {
            chosen_indices.push(idx);
        } else if !chosen_indices.contains(&pos) {
            chosen_indices.push(pos);
        }
    }
    chosen_indices.sort_unstable();
    chosen_indices.dedup();
    chosen_indices
        .into_iter()
        .take(4)
        .map(|i| DynamicImage::ImageRgba8(frames[i].clone()))
        .collect()
}

/// Composes `2..=4` keyframes into a single `<= 768x768` **2×2 storyboard JPEG** (quality 80)
/// with dark gutters so Vision LLMs see temporal progression in strictly 1 image slot.
pub fn compose_2x2_storyboard_jpeg(frames: &[DynamicImage]) -> Result<Vec<u8>, String> {
    if frames.is_empty() {
        return Err("cannot compose storyboard from zero frames".to_string());
    }
    let count = frames.len().min(4);
    let cols = if count == 1 { 1 } else { 2 };
    let rows = if count <= 2 { 1 } else { 2 };

    // Resize every frame cleanly inside `STORYBOARD_TILE_MAX x STORYBOARD_TILE_MAX`.
    let resized: Vec<DynamicImage> = frames
        .iter()
        .take(count)
        .map(|img| {
            let (w, h) = img.dimensions();
            if w > STORYBOARD_TILE_MAX || h > STORYBOARD_TILE_MAX {
                img.resize(
                    STORYBOARD_TILE_MAX,
                    STORYBOARD_TILE_MAX,
                    FilterType::Triangle,
                )
            } else {
                img.clone()
            }
        })
        .collect();

    let tile_w = resized
        .iter()
        .map(|i| i.dimensions().0)
        .max()
        .unwrap_or(1)
        .clamp(1, STORYBOARD_TILE_MAX);
    let tile_h = resized
        .iter()
        .map(|i| i.dimensions().1)
        .max()
        .unwrap_or(1)
        .clamp(1, STORYBOARD_TILE_MAX);

    let canvas_w = (cols as u32) * tile_w + ((cols as u32).saturating_sub(1)) * STORYBOARD_GUTTER;
    let canvas_h = (rows as u32) * tile_h + ((rows as u32).saturating_sub(1)) * STORYBOARD_GUTTER;
    let mut canvas = RgbaImage::from_pixel(canvas_w, canvas_h, Rgba([20, 22, 26, 255]));

    for (idx, tile) in resized.iter().enumerate() {
        let col = (idx % cols) as u32;
        let row = (idx / cols) as u32;
        let origin_x = col * (tile_w + STORYBOARD_GUTTER);
        let origin_y = row * (tile_h + STORYBOARD_GUTTER);
        let rgba = tile.to_rgba8();
        let (tw, th) = rgba.dimensions();
        let pad_x = origin_x + (tile_w.saturating_sub(tw)) / 2;
        let pad_y = origin_y + (tile_h.saturating_sub(th)) / 2;
        for y in 0..th {
            for x in 0..tw {
                let px = rgba.get_pixel(x, y);
                // Composite over dark background so transparent GIF/WebP frames stay legible in JPEG.
                let a = u16::from(px[3]);
                let inv = 255 - a;
                let r = ((u16::from(px[0]) * a + 20 * inv) / 255) as u8;
                let g = ((u16::from(px[1]) * a + 22 * inv) / 255) as u8;
                let b = ((u16::from(px[2]) * a + 26 * inv) / 255) as u8;
                canvas.put_pixel(pad_x + x, pad_y + y, Rgba([r, g, b, 255]));
            }
        }
    }

    let rgb = DynamicImage::ImageRgba8(canvas).to_rgb8();
    let mut jpeg_out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut jpeg_out, 80);
    enc.encode_image(&rgb)
        .map_err(|e| format!("failed to encode storyboard JPEG: {e}"))?;
    Ok(jpeg_out)
}

/// Locates `ffmpeg` on `PATH` once (so sandboxed invocation can safely call `Command::env_clear()`).
pub fn find_ffmpeg_binary() -> Option<&'static Path> {
    static FFMPEG_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    FFMPEG_PATH
        .get_or_init(|| {
            let names: &[&str] = if cfg!(windows) {
                &["ffmpeg.exe", "ffmpeg"]
            } else {
                &["ffmpeg"]
            };
            let path_var = std::env::var_os("PATH")?;
            for dir in std::env::split_paths(&path_var) {
                for name in names {
                    let cand = dir.join(name);
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
            None
        })
        .as_deref()
}

struct TempVideoDir(PathBuf);

impl TempVideoDir {
    fn create() -> Result<Self, String> {
        let p = std::env::temp_dir().join(format!("just-martin-vid-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&p).map_err(|e| format!("failed to create video temp dir: {e}"))?;
        Ok(Self(p))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempVideoDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Extracts up to 4 keyframes from a magic-verified short video (`ftyp`/EBML) using sandboxed
/// `ffmpeg` (`env_clear()`, `-protocol_whitelist file,pipe`, `4s` timeout) and composes a single
/// `<= 768x768` 2×2 storyboard JPEG.
///
/// Returns `Ok(None)` gracefully whenever `ffmpeg` is not installed on the host.
pub async fn try_build_video_storyboard_jpeg(
    raw_bytes: &[u8],
    cancel: CancellationToken,
) -> Result<Option<(Vec<u8>, String)>, String> {
    let Some((_mime, ext)) = sniff_video_container(raw_bytes) else {
        return Err("video container failed ftyp/EBML magic verification".to_string());
    };
    let Some(ffmpeg_bin) = find_ffmpeg_binary() else {
        return Ok(None);
    };

    let tmp = TempVideoDir::create()?;
    let input_path = tmp.path().join(format!("in.{ext}"));
    let out_pattern = tmp.path().join("frame_%02d.jpg");
    tokio::fs::write(&input_path, raw_bytes)
        .await
        .map_err(|e| format!("failed writing temp video: {e}"))?;

    let run_ffmpeg = |vf: &str| {
        let mut cmd = tokio::process::Command::new(ffmpeg_bin);
        cmd.env_clear()
            .kill_on_drop(true)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .arg("-nostdin")
            .arg("-hide_banner")
            .arg("-loglevel")
            .arg("error")
            .arg("-protocol_whitelist")
            .arg("file,pipe")
            .arg("-i")
            .arg(&input_path)
            .arg("-vf")
            .arg(vf)
            .arg("-vsync")
            .arg("vfr")
            .arg("-frames:v")
            .arg("4")
            .arg("-y")
            .arg(&out_pattern);
        cmd
    };

    let mut child = run_ffmpeg("fps=1/2,scale=380:380:force_original_aspect_ratio=decrease")
        .spawn()
        .map_err(|e| format!("failed spawning sandboxed ffmpeg: {e}"))?;

    let status = tokio::select! {
        _ = cancel.cancelled() => return Err("cancelled".to_string()),
        res = tokio::time::timeout(VIDEO_FFMPEG_TIMEOUT, child.wait()) => match res {
            Ok(Ok(st)) => st,
            Ok(Err(e)) => return Err(format!("ffmpeg wait error: {e}")),
            Err(_) => {
                let _ = child.kill().await;
                return Err("ffmpeg storyboard timed out (4s cap)".to_string());
            }
        }
    };

    if !status.success() {
        return Ok(None);
    }

    let tmp_path = tmp.path().to_path_buf();
    let storyboard =
        tokio::task::spawn_blocking(move || -> Result<Option<(Vec<u8>, String)>, String> {
            let mut frame_paths: Vec<PathBuf> = std::fs::read_dir(&tmp_path)
                .map_err(|e| e.to_string())?
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("frame_") && n.ends_with(".jpg"))
                })
                .collect();
            frame_paths.sort();
            if frame_paths.is_empty() {
                return Ok(None);
            }
            let mut imgs = Vec::new();
            for p in frame_paths.into_iter().take(4) {
                if let Ok(bytes) = std::fs::read(&p)
                    && let Ok(img) = image::load_from_memory(&bytes)
                {
                    imgs.push(img);
                }
            }
            if imgs.is_empty() {
                return Ok(None);
            }
            let jpeg = compose_2x2_storyboard_jpeg(&imgs)?;
            let uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpeg));
            Ok(Some((jpeg, uri)))
        })
        .await
        .map_err(|e| e.to_string())??;

    Ok(storyboard)
}
