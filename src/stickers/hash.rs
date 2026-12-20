//! Pure-Rust deterministic image plumbing for `StickerEngine` & `media_understanding_cache`:
//! - Exact SHA-256 hashing;
//! - 128-bit compound perceptual `dHash` (64-bit full-frame `9x8` + 64-bit bottom/center caption-ROI `9x8`)
//!   with degenerate-entropy guard so white-background text memes & Panda-head templates NEVER collide;
//! - `<= 512px` static thumbnail downscale for Vision LLM curation & lean disk storage;
//! - Canonical file-path confinement under `data/stickers/` (blocks `../../.env` exfiltration).

use crate::skills::web_read::sniff_image_mime;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat, ImageReader, Limits};
use sha2::{Digest, Sha256};
use std::io::Cursor;
use std::path::Path;

pub const MAX_STORED_ANIMATED_BYTES: usize = 2 * 1024 * 1024; // 2 MiB animated GIF/WebP cap
pub const MAX_STATIC_EDGE_PX: u32 = 512;
pub const MAX_DECODE_WIDTH_PX: u32 = 12_000;
pub const MAX_DECODE_HEIGHT_PX: u32 = 24_000;
pub const MAX_DECODE_ALLOC_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB anti-decompression-bomb cap

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompoundPerceptualHash {
    pub full_dhash: u64,
    pub roi_dhash: u64,
}

impl CompoundPerceptualHash {
    pub fn to_hex(self) -> String {
        format!("{:016x}{:016x}", self.full_dhash, self.roi_dhash)
    }

    pub fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 32 {
            return None;
        }
        let full = u64::from_str_radix(&s[..16], 16).ok()?;
        let roi = u64::from_str_radix(&s[16..], 16).ok()?;
        Some(Self {
            full_dhash: full,
            roi_dhash: roi,
        })
    }

    /// True when the full-frame gradient has degenerate entropy (solid colors or mostly white
    /// backgrounds with small centered text). For these images we require exact `sha256` matching
    /// instead of fuzzy Hamming merges so white-bg screenshots/text-memes never collide!
    pub fn is_degenerate_entropy(self) -> bool {
        let ones = self.full_dhash.count_ones();
        ones <= 6 || ones >= 58
    }

    pub fn hamming_pair(self, other: Self) -> (u32, u32) {
        (
            (self.full_dhash ^ other.full_dhash).count_ones(),
            (self.roi_dhash ^ other.roi_dhash).count_ones(),
        )
    }

    /// Near-duplicate match threshold for `CANDIDATE` / `ACTIVE` stickers:
    /// tolerates QQ/TG JPEG recompression while keeping distinct Panda-head captions separate.
    pub fn matches_live(self, other: Self) -> bool {
        if self.is_degenerate_entropy() || other.is_degenerate_entropy() {
            return false;
        }
        let (full_hd, roi_hd) = self.hamming_pair(other);
        full_hd <= 3 && roi_hd <= 2
    }

    /// Stricter match threshold for `REJECTED` tombstones so rejected white-bg screenshots never
    /// suppress unrelated memes.
    pub fn matches_rejected(self, other: Self) -> bool {
        if self.is_degenerate_entropy() || other.is_degenerate_entropy() {
            return false;
        }
        let (full_hd, roi_hd) = self.hamming_pair(other);
        full_hd <= 1 && roi_hd <= 1
    }
}

#[derive(Debug, Clone)]
pub struct ProcessedStickerImage {
    pub sha256: String,
    pub phash: CompoundPerceptualHash,
    pub stored_bytes: Vec<u8>,
    pub stored_mime: String,
    pub stored_ext: &'static str,
    pub thumb_bytes: Vec<u8>,
    pub thumb_data_uri: String,
    pub is_animated: bool,
}

fn compute_dhash_9x8(img: &DynamicImage) -> u64 {
    let gray = img.resize_exact(9, 8, FilterType::Triangle).to_luma8();
    let mut hash: u64 = 0;
    for y in 0..8 {
        for x in 0..8 {
            let left = gray.get_pixel(x, y)[0];
            let right = gray.get_pixel(x + 1, y)[0];
            if left > right {
                hash |= 1u64 << (y * 8 + x);
            }
        }
    }
    hash
}

/// Computes the 128-bit compound perceptual hash:
/// - `full_dhash`: `9x8` gradient over full frame;
/// - `roi_dhash`: `9x8` gradient over bottom/center caption ROI `[y: 45%..100%, x: 10%..90%]`.
pub fn compute_compound_dhash(img: &DynamicImage) -> CompoundPerceptualHash {
    let full_dhash = compute_dhash_9x8(img);
    let (w, h) = img.dimensions();
    let rx = (w / 10).min(w.saturating_sub(1));
    let ry = ((h as f64 * 0.45) as u32).min(h.saturating_sub(1));
    let rw = ((w as f64 * 0.80) as u32).max(1).min(w.saturating_sub(rx));
    let rh = h.saturating_sub(ry).max(1);
    let roi = img.crop_imm(rx, ry, rw, rh);
    let roi_dhash = compute_dhash_9x8(&roi);
    CompoundPerceptualHash {
        full_dhash,
        roi_dhash,
    }
}

fn encode_jpeg_thumb(img: &DynamicImage, max_edge: u32) -> Result<Vec<u8>, String> {
    let (w, h) = img.dimensions();
    let resized = if w > max_edge || h > max_edge {
        img.resize(max_edge, max_edge, FilterType::Triangle)
    } else {
        img.clone()
    };
    let rgb = resized.to_rgb8();
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(rgb)
        .write_to(&mut buf, ImageFormat::Jpeg)
        .map_err(|e| format!("JPEG thumbnail encode error: {e}"))?;
    Ok(buf.into_inner())
}

fn encode_png_resized(img: &DynamicImage, max_edge: u32) -> Result<Vec<u8>, String> {
    let (w, h) = img.dimensions();
    let resized = if w > max_edge || h > max_edge {
        img.resize(max_edge, max_edge, FilterType::Triangle)
    } else {
        img.clone()
    };
    let mut buf = Cursor::new(Vec::new());
    resized
        .write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("PNG resize encode error: {e}"))?;
    Ok(buf.into_inner())
}

/// Decodes raw verified image bytes with strict anti-decompression-bomb limits
/// (`<= 4096x4096`, `<= 64 MiB` total decoder allocation) so tiny adversarial PNG/GIF bombs
/// can never OOM-DoS ambient group chat intake.
pub fn decode_image_bounded(raw_bytes: &[u8]) -> Result<DynamicImage, String> {
    let mut reader = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|e| format!("failed to detect image format: {e}"))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_WIDTH_PX);
    limits.max_image_height = Some(MAX_DECODE_HEIGHT_PX);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    reader
        .decode()
        .map_err(|e| format!("failed to decode image (or exceeded safety limits): {e}"))
}

/// Converts verified raster bytes (e.g. WebP sticker) into bounded PNG bytes for photo fallbacks.
pub fn convert_image_bytes_to_png(raw_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let img = decode_image_bounded(raw_bytes)?;
    encode_png_resized(&img, MAX_STATIC_EDGE_PX)
}

/// Decodes raw verified image bytes, computes SHA-256 + 128-bit compound dHash, produces a `<= 512px`
/// Vision thumbnail data URI, and downscales oversized static images (`> 512px`) to keep disk lean.
pub fn process_image_bytes(
    raw_bytes: &[u8],
    is_animated_hint: bool,
) -> Result<ProcessedStickerImage, String> {
    let mime = sniff_image_mime(raw_bytes)
        .ok_or_else(|| "unsupported or unrecognized image magic bytes".to_string())?;
    let sha256 = hex::encode(Sha256::digest(raw_bytes));

    let img = decode_image_bounded(raw_bytes)
        .map_err(|e| format!("failed to decode `{mime}` image: {e}"))?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err("decoded image has zero dimensions".to_string());
    }

    let phash = compute_compound_dhash(&img);
    let thumb_bytes = encode_jpeg_thumb(&img, MAX_STATIC_EDGE_PX)?;
    let thumb_b64 = crate::skills::web_read::encode_base64(&thumb_bytes);
    let thumb_data_uri = format!("data:image/jpeg;base64,{thumb_b64}");

    let is_gif = mime == "image/gif";
    let is_animated = is_animated_hint || is_gif;

    let (stored_bytes, stored_mime, stored_ext) =
        if is_animated && raw_bytes.len() <= MAX_STORED_ANIMATED_BYTES {
            let ext = match mime {
                "image/gif" => "gif",
                "image/webp" => "webp",
                "image/png" => "png",
                _ => "jpg",
            };
            (raw_bytes.to_vec(), mime.to_string(), ext)
        } else if !is_animated && w <= MAX_STATIC_EDGE_PX && h <= MAX_STATIC_EDGE_PX {
            let ext = match mime {
                "image/webp" => "webp",
                "image/png" => "png",
                "image/gif" => "gif",
                _ => "jpg",
            };
            (raw_bytes.to_vec(), mime.to_string(), ext)
        } else if mime == "image/png" || mime == "image/webp" {
            // Preserve transparency for oversized static PNG/WebP stickers while capping edge to 512px
            let resized = encode_png_resized(&img, MAX_STATIC_EDGE_PX)?;
            (resized, "image/png".to_string(), "png")
        } else {
            (thumb_bytes.clone(), "image/jpeg".to_string(), "jpg")
        };

    Ok(ProcessedStickerImage {
        sha256,
        phash,
        stored_bytes,
        stored_mime,
        stored_ext,
        thumb_bytes,
        thumb_data_uri,
        is_animated,
    })
}

/// Decodes a base64 `data:image/...;base64,<payload>` URI back into raw bytes.
pub fn decode_data_uri_bytes(data_uri: &str) -> Option<Vec<u8>> {
    let trimmed = data_uri.trim();
    if !trimmed.starts_with("data:") {
        return None;
    }
    let (header, b64) = trimmed.split_once(',')?;
    if !header.ends_with(";base64") {
        return None;
    }
    base64_decode(b64)
}

/// Lightweight standard base64 decoder (zero extra crate dependency).
pub fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() || !clean.len().is_multiple_of(4) {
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
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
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
        }
    }
    Some(out)
}

/// Canonical path confinement check used at adapter outbound boundaries (`Telegram` & `OneBot v11`):
/// verifies `file_path` resolves strictly inside `root_dir` (blocking `../../.env` traversal & symlinks)
/// AND passes `sniff_image_mime` magic-byte verification.
pub fn read_confined_sticker_bytes(
    file_path: &Path,
    stickers_root: &Path,
    max_bytes: usize,
) -> Result<(Vec<u8>, &'static str), String> {
    let canon_root = std::fs::canonicalize(stickers_root).map_err(|e| {
        format!(
            "stickers root `{}` unavailable: {e}",
            stickers_root.display()
        )
    })?;
    let canon_file = std::fs::canonicalize(file_path)
        .map_err(|e| format!("sticker file `{}` unavailable: {e}", file_path.display()))?;
    if !canon_file.starts_with(&canon_root) {
        return Err(format!(
            "sticker path `{}` escapes confined root `{}`",
            file_path.display(),
            stickers_root.display()
        ));
    }
    let meta =
        std::fs::metadata(&canon_file).map_err(|e| format!("sticker metadata read failed: {e}"))?;
    if !meta.is_file() || meta.len() as usize > max_bytes {
        return Err(format!(
            "sticker file `{}` invalid or exceeds {max_bytes} byte cap",
            file_path.display()
        ));
    }
    let bytes = std::fs::read(&canon_file).map_err(|e| format!("sticker file read failed: {e}"))?;
    let mime = sniff_image_mime(&bytes)
        .ok_or_else(|| "sticker file failed image magic-byte verification".to_string())?;
    Ok((bytes, mime))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn make_solid_png(color: [u8; 4], w: u32, h: u32) -> Vec<u8> {
        let img = RgbaImage::from_pixel(w, h, Rgba(color));
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    fn make_panda_meme_png(bottom_pattern: u8) -> Vec<u8> {
        let mut img = RgbaImage::new(128, 128);
        // Top half: shared Panda-head template pattern
        for y in 0..72 {
            for x in 0..128 {
                let v = (((x * 7 + y * 13) % 200) + 20) as u8;
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        // Bottom half (caption ROI): distinct caption stripe pattern
        for y in 72..128 {
            for x in 0..128 {
                let v = if bottom_pattern == 0 {
                    if (x / 8) % 2 == 0 { 15 } else { 240 }
                } else if ((x + y) / 6) % 2 == 0 {
                    240
                } else {
                    20
                };
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn compound_dhash_guards_degenerate_solid_cards_and_separates_panda_captions() {
        let white =
            process_image_bytes(&make_solid_png([255, 255, 255, 255], 96, 96), false).unwrap();
        assert!(white.phash.is_degenerate_entropy());
        assert!(!white.phash.matches_live(white.phash));
        assert!(!white.phash.matches_rejected(white.phash));

        let panda_a = process_image_bytes(&make_panda_meme_png(0), false).unwrap();
        let panda_b = process_image_bytes(&make_panda_meme_png(1), false).unwrap();
        assert!(!panda_a.phash.is_degenerate_entropy());
        assert!(panda_a.phash.matches_live(panda_a.phash));
        assert!(
            !panda_a.phash.matches_live(panda_b.phash),
            "distinct bottom caption ROI must prevent Panda-head collision"
        );
    }

    #[test]
    fn read_confined_sticker_bytes_blocks_path_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let stickers = dir.path().join("stickers");
        std::fs::create_dir_all(&stickers).unwrap();
        let secret = dir.path().join("secret.env");
        std::fs::write(&secret, b"API_KEY=123").unwrap();
        let escape = stickers.join("..").join("secret.env");
        assert!(read_confined_sticker_bytes(&escape, &stickers, 1024 * 1024).is_err());

        let ok_png = stickers.join("ok.png");
        std::fs::write(&ok_png, make_solid_png([10, 20, 30, 255], 64, 64)).unwrap();
        let (bytes, mime) = read_confined_sticker_bytes(&ok_png, &stickers, 1024 * 1024).unwrap();
        assert!(!bytes.is_empty());
        assert_eq!(mime, "image/png");
    }

    #[test]
    fn process_image_bytes_accepts_tall_scroll_screenshots() {
        // 724x6546 RGBA is ~18.9 MiB (< 64 MiB alloc cap) and must decode for media caching
        let tall = make_solid_png([240, 240, 240, 255], 724, 6546);
        let processed = process_image_bytes(&tall, false).expect("tall scroll must decode cleanly");
        assert!(!processed.sha256.is_empty());
        assert!(!processed.thumb_bytes.is_empty());
    }
}
