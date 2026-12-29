//! Pixel-wise combination of aligned frames, optimized for large astro stacks.

use crate::frame::Frame;
use anyhow::{bail, Result};
use clap::ValueEnum;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Mode {
    Mean,
    Median,
    Max,
    Min,
    Sigma,
    Minmax,
    Sum,
    Trails,
}

impl Mode {
    pub const ALL: [Mode; 8] = [
        Mode::Mean, Mode::Median, Mode::Max, Mode::Min,
        Mode::Sigma, Mode::Minmax, Mode::Sum, Mode::Trails,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Mode::Mean => "Mean (average)",
            Mode::Median => "Median",
            Mode::Max => "Lighten (max)",
            Mode::Min => "Darken (min)",
            Mode::Sigma => "Sigma clipping",
            Mode::Minmax => "Min/max rejection",
            Mode::Sum => "Sum (additive)",
            Mode::Trails => "Trails (fading lighten)",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StackParams {
    pub mode: Mode,
    pub kappa_low: f32,
    pub kappa_high: f32,
    pub iterations: usize,
    pub trim: usize,
    pub decay: f32,
}

impl Default for StackParams {
    fn default() -> Self {
        Self {
            mode: Mode::Mean,
            kappa_low: 2.5,
            kappa_high: 2.5,
            iterations: 5,
            trim: 1,
            decay: 0.9,
        }
    }
}

/// Compact aligned frame: 16-bit quantized samples with a NaN sentinel.
pub struct Packed(pub Vec<u16>);

const LO: f32 = -0.1;
const SPAN: f32 = 1.6;
pub const INVALID: u16 = u16::MAX;

#[inline]
pub fn encode(v: f32) -> u16 {
    if !v.is_finite() {
        INVALID
    } else {
        (((v - LO) / SPAN) * 65534.0).round().clamp(0.0, 65534.0) as u16
    }
}

#[inline]
pub fn decode(u: u16) -> f32 {
    u as f32 / 65534.0 * SPAN + LO
}

impl Packed {
    pub fn from_frame(f: &Frame) -> Packed {
        Packed(f.data.par_iter().map(|&v| encode(v)).collect())
    }
}

#[inline]
fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

fn reduce(p: &StackParams, v: &mut Vec<f32>, deviations: &mut Vec<f32>) -> f32 {
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    match p.mode {
        Mode::Mean => mean(v),
        Mode::Sum => v.iter().sum(),
        Mode::Max => v.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        Mode::Min => v.iter().copied().fold(f32::INFINITY, f32::min),
        Mode::Trails => {
            let mut acc = v[0];
            for &x in &v[1..] {
                acc = (acc * p.decay).max(x);
            }
            acc
        }
        Mode::Median => {
            let mid = n / 2;
            v.select_nth_unstable_by(mid, f32::total_cmp);
            let hi = v[mid];
            if n % 2 == 1 {
                hi
            } else {
                let lo = v[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                (lo + hi) * 0.5
            }
        }
        Mode::Minmax => {
            v.sort_unstable_by(f32::total_cmp);
            let trim = p.trim.min((n - 1) / 2);
            mean(&v[trim..n - trim])
        }
        Mode::Sigma => {
            // Median/MAD clipping resists isolated hot pixels and transient outliers.
            // The deviation buffer is reused per Rayon worker (no per-pixel allocation).
            let mut active = v.len();
            for _ in 0..p.iterations.max(1) {
                if active < 3 { break; }
                let mid = active / 2;
                v[..active].select_nth_unstable_by(mid, f32::total_cmp);
                let centre = if active % 2 == 1 { v[mid] } else {
                    let lower = v[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    (lower + v[mid]) * 0.5
                };
                deviations.clear();
                deviations.extend(v[..active].iter().map(|x| (x - centre).abs()));
                let dm = deviations.len() / 2;
                deviations.select_nth_unstable_by(dm, f32::total_cmp);
                let mad = if deviations.len() % 2 == 1 { deviations[dm] } else {
                    let lower = deviations[..dm].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    (lower + deviations[dm]) * 0.5
                };
                let sigma = (mad * 1.4826).max(1e-7);
                let lo = centre - p.kappa_low.max(0.1) * sigma;
                let hi = centre + p.kappa_high.max(0.1) * sigma;
                let mut keep = 0;
                for j in 0..active {
                    let x = v[j];
                    if x >= lo && x <= hi { v.swap(keep, j); keep += 1; }
                }
                if keep == 0 || keep == active { break; }
                active = keep;
            }
            mean(&v[..active])
        }
    }
}

/// Fast reducers avoid allocating and filling a scratch vector for every channel.
/// This is the common path for Mean/Max/Min/Sum/Trails on large mobile stacks.
#[inline]
fn reduce_streaming(frames: &[&Packed], i: usize, mode: Mode, decay: f32) -> f32 {
    let mut count = 0usize;
    let mut acc = match mode {
        Mode::Max => f32::NEG_INFINITY,
        Mode::Min => f32::INFINITY,
        _ => 0.0,
    };
    for frame in frames {
        let sample = frame.0[i];
        if sample == INVALID {
            continue;
        }
        let x = decode(sample);
        match mode {
            Mode::Mean | Mode::Sum => acc += x,
            Mode::Max => acc = acc.max(x),
            Mode::Min => acc = acc.min(x),
            Mode::Trails => {
                acc = if count == 0 { x } else { (acc * decay).max(x) };
            }
            _ => unreachable!("mode is not streaming"),
        }
        count += 1;
    }
    if count == 0 {
        0.0
    } else if mode == Mode::Mean {
        acc / count as f32
    } else {
        acc
    }
}

/// Combine frames into one. Parallelized by output sample; fast modes stream
/// through packed frames without per-sample heap allocation.
pub fn stack(
    frames: &[&Packed],
    w: usize,
    h: usize,
    p: &StackParams,
    cancel: &AtomicBool,
) -> Result<Frame> {
    if frames.is_empty() {
        bail!("tidak ada frame untuk ditumpuk");
    }
    let len = w.checked_mul(h).and_then(|v| v.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("dimensi gambar terlalu besar"))?;
    if frames.iter().any(|f| f.0.len() != len) {
        bail!("ukuran frame tidak konsisten");
    }

    let mut out = Frame::new(w, h);
    match p.mode {
        // Process contiguous output tiles. The previous pixel-major loop jumped
        // between every frame for each sample; this frame-major tile loop reads
        // contiguous memory and improves cache locality on mobile CPUs.
        Mode::Mean | Mode::Max | Mode::Min | Mode::Sum | Mode::Trails => {
            const TILE: usize = 4096;
            out.data.par_chunks_mut(TILE).enumerate().for_each_init(
                || (vec![0.0f32; TILE], vec![0u32; TILE]),
                |(acc, count), (tile_index, dst)| {
                    let base = tile_index * TILE;
                    let size = dst.len();
                    let initial = match p.mode {
                        Mode::Max => f32::NEG_INFINITY,
                        Mode::Min => f32::INFINITY,
                        _ => 0.0,
                    };
                    acc[..size].fill(initial);
                    count[..size].fill(0);

                    for frame in frames {
                        if cancel.load(Ordering::Relaxed) {
                            return;
                        }
                        let src = &frame.0[base..base + size];
                        for j in 0..size {
                            let sample = src[j];
                            if sample == INVALID {
                                continue;
                            }
                            let x = decode(sample);
                            match p.mode {
                                Mode::Mean | Mode::Sum => acc[j] += x,
                                Mode::Max => acc[j] = acc[j].max(x),
                                Mode::Min => acc[j] = acc[j].min(x),
                                Mode::Trails => {
                                    acc[j] = if count[j] == 0 {
                                        x
                                    } else {
                                        (acc[j] * p.decay).max(x)
                                    };
                                }
                                _ => unreachable!("mode is not streaming"),
                            }
                            count[j] += 1;
                        }
                    }

                    for j in 0..size {
                        dst[j] = if count[j] == 0 {
                            0.0
                        } else if p.mode == Mode::Mean {
                            acc[j] / count[j] as f32
                        } else {
                            acc[j]
                        };
                    }
                },
            );
        }
        Mode::Median | Mode::Sigma | Mode::Minmax => {
            const TILE: usize = 1024;
            let n = frames.len();
            out.data.par_chunks_mut(TILE).enumerate().for_each_init(
                || (vec![0.0f32; TILE * n], vec![0usize; TILE], Vec::with_capacity(n), Vec::with_capacity(n)),
                |(buf, count, scratch, deviations), (t, dst)| {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let base = t * TILE;
                    count.fill(0);
                    for frame in frames {
                        for (j, &s) in frame.0[base..base + dst.len()].iter().enumerate() {
                            if s != INVALID {
                                buf[j * n + count[j]] = decode(s);
                                count[j] += 1;
                            }
                        }
                    }
                    for (j, d) in dst.iter_mut().enumerate() {
                        scratch.clear();
                        scratch.extend_from_slice(&buf[j * n..j * n + count[j]]);
                        *d = reduce(p, scratch, deviations);
                    }
                },
            );
        }
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("dibatalkan");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(mode: Mode) -> StackParams {
        StackParams { mode, ..Default::default() }
    }

    #[test]
    fn reductions() {
        let base = vec![0.1, 0.2, 0.3, 0.4, 0.9];
        let mut v = base.clone(); let mut d = Vec::new();
        assert!((reduce(&params(Mode::Mean), &mut v, &mut d) - 0.38).abs() < 1e-5);
        let mut v = base.clone(); let mut d = Vec::new();
        assert!((reduce(&params(Mode::Median), &mut v, &mut d) - 0.3).abs() < 1e-5);
        let mut v = base.clone(); let mut d = Vec::new();
        assert!((reduce(&params(Mode::Max), &mut v, &mut d) - 0.9).abs() < 1e-5);
        let mut v = base.clone(); let mut d = Vec::new();
        assert!((reduce(&params(Mode::Min), &mut v, &mut d) - 0.1).abs() < 1e-5);
        let mut v = base.clone(); let mut d = Vec::new();
        assert!((reduce(&params(Mode::Sum), &mut v, &mut d) - 1.9).abs() < 1e-5);
        let mut v = base.clone(); let mut d = Vec::new();
        assert!((reduce(&params(Mode::Minmax), &mut v, &mut d) - 0.3).abs() < 1e-5);
    }

    #[test]
    fn sigma_rejects_outlier() {
        let mut v = vec![0.49, 0.50, 0.51, 0.50, 0.49, 0.51, 0.50, 0.50, 0.49, 0.51];
        v.push(5.0);
        let mut p = params(Mode::Sigma);
        p.kappa_high = 2.0;
        let mut d = Vec::new();
        assert!((reduce(&p, &mut v, &mut d) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn trails_decay() {
        let mut v = vec![1.0, 0.0, 0.0];
        let mut p = params(Mode::Trails);
        p.decay = 0.5;
        let mut d = Vec::new();
        assert!((reduce(&p, &mut v, &mut d) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn pack_roundtrip() {
        for &x in &[-0.05f32, 0.0, 0.5, 1.0, 1.4] {
            assert!((decode(encode(x)) - x).abs() < 1e-4);
        }
        assert_eq!(encode(f32::NAN), INVALID);
    }

    #[test]
    fn streaming_modes_match_reference() {
        let values = [0.1f32, 0.2, 0.3, 0.4];
        let owned: Vec<Packed> = values.iter().map(|&v| Packed(vec![encode(v)])).collect();
        let frames: Vec<&Packed> = owned.iter().collect();
        for mode in [Mode::Mean, Mode::Max, Mode::Min, Mode::Sum, Mode::Trails] {
            let p = params(mode);
            let got = reduce_streaming(&frames, 0, mode, p.decay);
            let mut reference = values.to_vec();
            let mut deviations = Vec::new();
            let expected = reduce(&p, &mut reference, &mut deviations);
            assert!((got - expected).abs() < 1e-4, "{mode:?}: {got} != {expected}");
        }
    }

    #[test]
    fn invalid_samples_are_ignored() {
        let owned = vec![Packed(vec![INVALID]), Packed(vec![encode(0.4)])];
        let frames: Vec<&Packed> = owned.iter().collect();
        let got = reduce_streaming(&frames, 0, Mode::Mean, 0.9);
        assert!((got - 0.4).abs() < 1e-4);
    }
}
