use crate::media::load_image;
use crate::search::SearchHit;
use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use image::{ImageBuffer, Rgb, RgbImage};
use std::path::Path;

pub const MAX_CONTACT_SHEET_ITEMS: usize = 36;
const CELL_SIZE: u32 = 240;
const PADDING: u32 = 8;

/// Built-in 5x7 pixel font for digits 0-9 (zero external font dependency).
const DIGITS_5X7: [[u8; 7]; 10] = [
    [
        0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
    ], // 0
    [
        0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
    ], // 1
    [
        0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
    ], // 2
    [
        0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
    ], // 3
    [
        0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
    ], // 4
    [
        0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
    ], // 5
    [
        0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
    ], // 6
    [
        0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
    ], // 7
    [
        0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
    ], // 8
    [
        0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
    ], // 9
];

pub fn write_contact_sheet(hits: &[SearchHit], out_path: &Path) -> Result<()> {
    if hits.is_empty() {
        return Ok(());
    }
    if hits.len() > MAX_CONTACT_SHEET_ITEMS {
        bail!(
            "--contact-sheet supports at most {} images (got {})",
            MAX_CONTACT_SHEET_ITEMS,
            hits.len()
        );
    }

    let n = hits.len() as u32;
    let cols = (n as f32).sqrt().ceil() as u32;
    let rows = (n + cols - 1) / cols;

    let canvas_w = PADDING + cols * (CELL_SIZE + PADDING);
    let canvas_h = PADDING + rows * (CELL_SIZE + PADDING);
    let mut canvas: RgbImage = ImageBuffer::from_pixel(canvas_w, canvas_h, Rgb([24, 24, 27]));

    for (idx, hit) in hits.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let cell_x = PADDING + col * (CELL_SIZE + PADDING);
        let cell_y = PADDING + row * (CELL_SIZE + PADDING);

        // Dark tile background
        fill_rect(
            &mut canvas,
            cell_x,
            cell_y,
            CELL_SIZE,
            CELL_SIZE,
            Rgb([39, 39, 42]),
        );

        if let Ok(img) = load_image(Path::new(&hit.path)) {
            let thumb = img
                .resize(CELL_SIZE, CELL_SIZE, FilterType::Triangle)
                .to_rgb8();
            let ox = cell_x + (CELL_SIZE - thumb.width()) / 2;
            let oy = cell_y + (CELL_SIZE - thumb.height()) / 2;
            for y in 0..thumb.height() {
                for x in 0..thumb.width() {
                    canvas.put_pixel(ox + x, oy + y, *thumb.get_pixel(x, y));
                }
            }
        }

        // Draw numbered badge (1-indexed) in top-left corner
        let label = format!("{}", idx + 1);
        let scale = 3u32;
        let char_w = 5 * scale;
        let char_h = 7 * scale;
        let gap = scale;
        let text_w = (label.len() as u32) * char_w + (label.len().saturating_sub(1) as u32) * gap;
        let pad = 6u32;
        let badge_w = text_w + pad * 2;
        let badge_h = char_h + pad * 2;
        fill_rect(
            &mut canvas,
            cell_x + 6,
            cell_y + 6,
            badge_w,
            badge_h,
            Rgb([15, 15, 18]),
        );

        let mut cursor_x = cell_x + 6 + pad;
        let cursor_y = cell_y + 6 + pad;
        for ch in label.chars() {
            if let Some(d) = ch.to_digit(10) {
                draw_digit(
                    &mut canvas,
                    d as usize,
                    cursor_x,
                    cursor_y,
                    scale,
                    Rgb([250, 204, 21]),
                );
                cursor_x += char_w + gap;
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    canvas
        .save_with_format(out_path, image::ImageFormat::Png)
        .with_context(|| format!("failed saving contact sheet {}", out_path.display()))?;
    Ok(())
}

fn fill_rect(img: &mut RgbImage, x0: u32, y0: u32, w: u32, h: u32, color: Rgb<u8>) {
    let max_x = (x0 + w).min(img.width());
    let max_y = (y0 + h).min(img.height());
    for y in y0..max_y {
        for x in x0..max_x {
            img.put_pixel(x, y, color);
        }
    }
}

fn draw_digit(img: &mut RgbImage, digit: usize, x0: u32, y0: u32, scale: u32, color: Rgb<u8>) {
    let glyph = DIGITS_5X7[digit];
    for (row, &bits) in glyph.iter().enumerate() {
        for col in 0..5u32 {
            if (bits >> (4 - col)) & 1 == 1 {
                fill_rect(
                    img,
                    x0 + col * scale,
                    y0 + (row as u32) * scale,
                    scale,
                    scale,
                    color,
                );
            }
        }
    }
}
