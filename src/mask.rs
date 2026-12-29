//! Sky mask: white = sky, black = ground.

use crate::frame::Frame;
use crate::io;
use anyhow::{bail, Result};
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct SkyOptions {
    pub mask: PathBuf,
    /// Take the ground from an unaligned stack.
    pub freeze_ground: bool,
    /// Blend radius in working pixels.
    pub feather: usize,
}

/// Load a mask image as a `w x h` plane of 0.0 (ground) and 1.0 (sky).
pub fn load(path: &PathBuf, w: usize, h: usize) -> Result<Vec<f32>> {
    let plane: Vec<f32> = io::load(path, false)?
        .resize(w, h)
        .luma()
        .into_iter()
        .map(|v| if v > 0.5 { 1.0 } else { 0.0 })
        .collect();
    if !plane.contains(&1.0) {
        bail!("mask langit tidak punya area putih");
    }
    Ok(plane)
}

/// Copy of the frame with the ground marked invalid, for alignment only.
pub fn sky_only(frame: &Frame, mask: &[f32]) -> Frame {
    let mut out = frame.clone();
    for (px, &m) in out.data.chunks_mut(3).zip(mask) {
        if m < 0.5 {
            px.fill(f32::NAN);
        }
    }
    out
}

fn blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let pass = |src: &[f32], horizontal: bool| {
        let (lines, len) = if horizontal { (h, w) } else { (w, h) };
        let at = |l: usize, i: usize| if horizontal { l * w + i } else { i * w + l };
        let mut out = vec![0f32; w * h];
        for l in 0..lines {
            let mut pre = vec![0f64; len + 1];
            for i in 0..len {
                pre[i + 1] = pre[i] + src[at(l, i)] as f64;
            }
            for i in 0..len {
                let a = i.saturating_sub(r);
                let b = (i + r + 1).min(len);
                out[at(l, i)] = ((pre[b] - pre[a]) / (b - a) as f64) as f32;
            }
        }
        out
    };
    pass(&pass(src, true), false)
}

/// Combine the aligned sky with the unaligned ground.
pub fn blend(sky: &Frame, ground: &Frame, mask: &[f32], feather: usize) -> Frame {
    let soft = blur(mask, sky.w, sky.h, feather);
    let mut out = sky.clone();
    for (i, v) in out.data.iter_mut().enumerate() {
        let (s, g, m) = (*v, ground.data[i], soft[i / 3]);
        *v = if !s.is_finite() {
            g
        } else if !g.is_finite() {
            s
        } else {
            s * m + g * (1.0 - m)
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::{AlignMode, Aligner};

    fn dot(f: &mut Frame, cx: i32, cy: i32, amp: f32) {
        for dy in -5..=5i32 {
            for dx in -5..=5i32 {
                let (x, y) = (cx + dx, cy + dy);
                if x >= 0 && y >= 0 && x < f.w as i32 && y < f.h as i32 {
                    let i = (y as usize * f.w + x as usize) * 3;
                    let v = amp * (-((dx * dx + dy * dy) as f32) / 4.0).exp();
                    for c in 0..3 {
                        f.data[i + c] += v;
                    }
                }
            }
        }
    }

    /// Stars in the top half move by (sx, sy); bright ground lights stay put.
    fn scene(sx: i32, sy: i32) -> Frame {
        let mut f = Frame::new(400, 300);
        let mut s = 12345u32;
        let mut rnd = |n: u32| {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((s >> 16) % n) as i32
        };
        for _ in 0..150 {
            let (x, y) = (rnd(400), rnd(130) + 5);
            dot(&mut f, x + sx, y + sy, 0.6);
        }
        for _ in 0..150 {
            let (x, y) = (rnd(400), rnd(130) + 165);
            dot(&mut f, x, y, 1.0);
        }
        f
    }

    #[test]
    fn mask_aligns_on_sky_only() {
        let mask: Vec<f32> = (0..400 * 300)
            .map(|i| if i / 400 < 150 { 1.0 } else { 0.0 })
            .collect();
        let a = Aligner::new(&sky_only(&scene(0, 0), &mask), AlignMode::Translate, 0.0);
        let r = a.estimate(&sky_only(&scene(6, -4), &mask));
        assert!((r.transform.dx - 6.0).abs() < 0.5, "{:?}", r);
        assert!((r.transform.dy + 4.0).abs() < 0.5, "{:?}", r);
    }

    #[test]
    fn blend_keeps_ground() {
        let mut sky = Frame::new(4, 4);
        sky.data.fill(1.0);
        let ground = Frame::new(4, 4);
        let mask: Vec<f32> = (0..16).map(|i| if i < 8 { 1.0 } else { 0.0 }).collect();
        let out = blend(&sky, &ground, &mask, 0);
        assert_eq!(out.data[0], 1.0);
        assert_eq!(out.data[47], 0.0);
    }
}
