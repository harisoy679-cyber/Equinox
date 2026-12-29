//! Star detection and pattern-based registration.

use crate::align::Transform;
use crate::frame::Frame;
use rayon::prelude::*;

pub type Star = (f32, f32);

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// Brightest star centroids (at most 40).
pub fn detect(l: &[f32], w: usize, h: usize) -> Vec<Star> {
    if w < 20 || h < 20 {
        return Vec::new();
    }
    let mut diff: Vec<f32> = (0..l.len() - 1)
        .step_by(7)
        .map(|i| (l[i + 1] - l[i]).abs())
        .filter(|d| d.is_finite())
        .collect();
    let thr = (median(&mut diff) * 5.3).max(0.01);
    let mut found: Vec<(f32, Star)> = (8..h - 8)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut row = Vec::new();
            for x in 8..w - 8 {
                let i = y * w + x;
                let v = l[i];
                let near = [i - w - 1, i - w, i - w + 1, i - 1, i + 1, i + w - 1, i + w, i + w + 1];
                if !v.is_finite() || near.iter().any(|&j| l[j] > v) {
                    continue;
                }
                let d = 7 * w;
                let mut ring = [i - d - 7, i - d, i - d + 7, i - 7, i + 7, i + d - 7, i + d, i + d + 7]
                    .map(|j| l[j]);
                let bg = median(&mut ring);
                let peak = v - bg;
                if !(peak > thr) || near.iter().filter(|&&j| l[j] - bg > 0.25 * peak).count() < 3 {
                    continue;
                }
                let (mut sx, mut sy, mut sum) = (0.0f32, 0.0f32, 0.0f32);
                for yy in y - 3..=y + 3 {
                    for xx in x - 3..=x + 3 {
                        let m = (l[yy * w + xx] - bg).max(0.0);
                        sx += m * xx as f32;
                        sy += m * yy as f32;
                        sum += m;
                    }
                }
                row.push((sum, (sx / sum, sy / sum)));
            }
            row
        })
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut stars: Vec<Star> = Vec::new();
    for (_, s) in found {
        if stars.iter().all(|t| (t.0 - s.0).hypot(t.1 - s.1) > 8.0) {
            stars.push(s);
            if stars.len() == 40 {
                break;
            }
        }
    }
    stars
}

fn rotate(p: Star, theta: f32) -> Star {
    let (s, c) = theta.sin_cos();
    (c * p.0 - s * p.1, s * p.0 + c * p.1)
}

fn matches(re: &[Star], tg: &[Star], theta: f32, t: Star) -> Vec<(Star, Star)> {
    re.iter()
        .filter_map(|&p| {
            let m = rotate(p, theta);
            tg.iter()
                .find(|q| (m.0 + t.0 - q.0).hypot(m.1 + t.1 - q.1) < 3.0)
                .map(|&q| (p, q))
        })
        .collect()
}

/// Find the transform that maps reference stars onto target stars.
/// Returns it with the number of matched stars.
pub fn register(
    re: &[Star],
    tg: &[Star],
    w: usize,
    h: usize,
    allow_rotation: bool,
    max_rotation: f32,
) -> Option<(Transform, usize)> {
    let limit = if allow_rotation { max_rotation } else { 0.5f32.to_radians() };
    let mut best: Vec<(Star, Star)> = Vec::new();
    let (a, b) = (&re[..re.len().min(25)], &tg[..tg.len().min(25)]);
    for (i, &p) in a.iter().enumerate() {
        for &p2 in &a[i + 1..] {
            let (px, py) = (p2.0 - p.0, p2.1 - p.1);
            let len = px.hypot(py);
            if len < 50.0 {
                continue;
            }
            for (k, &q) in b.iter().enumerate() {
                for (m, &q2) in b.iter().enumerate() {
                    let (qx, qy) = (q2.0 - q.0, q2.1 - q.1);
                    if k == m || (qx.hypot(qy) - len).abs() > 3.0 {
                        continue;
                    }
                    let mut theta = (px * qy - py * qx).atan2(px * qx + py * qy);
                    if theta.abs() > limit {
                        continue;
                    }
                    if !allow_rotation {
                        theta = 0.0;
                    }
                    let r = rotate(p, theta);
                    let found = matches(re, tg, theta, (q.0 - r.0, q.1 - r.1));
                    if found.len() > best.len() {
                        best = found;
                    }
                }
            }
        }
    }
    if best.len() < 6 {
        return None;
    }
    let n = best.len() as f32;
    let (mut pc, mut qc) = ((0.0, 0.0), (0.0, 0.0));
    for (p, q) in &best {
        pc = (pc.0 + p.0 / n, pc.1 + p.1 / n);
        qc = (qc.0 + q.0 / n, qc.1 + q.1 / n);
    }
    let (mut dot, mut cross) = (0.0f32, 0.0f32);
    for (p, q) in &best {
        let (px, py, qx, qy) = (p.0 - pc.0, p.1 - pc.1, q.0 - qc.0, q.1 - qc.1);
        dot += px * qx + py * qy;
        cross += px * qy - py * qx;
    }
    let theta = if allow_rotation { cross.atan2(dot) } else { 0.0 };
    let r = rotate(pc, theta);
    let (cx, cy) = ((w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0);
    let d = rotate((qc.0 - r.0 - cx, qc.1 - r.1 - cy), -theta);
    Some((Transform { theta, dx: d.0 + cx, dy: d.1 + cy }, best.len()))
}

/// Median of each colour channel (sampled).
pub fn background(f: &Frame) -> [f32; 3] {
    [0, 1, 2].map(|c| {
        let mut v: Vec<f32> = f.data.chunks(3).step_by(97).map(|p| p[c]).filter(|x| x.is_finite()).collect();
        median(&mut v)
    })
}

/// Shift the channels of `f` so its sky background equals `target`.
pub fn match_background(f: &mut Frame, target: [f32; 3]) {
    let own = background(f);
    for p in f.data.chunks_mut(3) {
        for c in 0..3 {
            p[c] += target[c] - own[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_shift_and_rotation() {
        let re: Vec<Star> = (0..20)
            .map(|i| (((i * 137) % 397) as f32, ((i * 89) % 293) as f32))
            .collect();
        let theta = 0.02f32;
        let tg: Vec<Star> = re
            .iter()
            .map(|&p| {
                let r = rotate(p, theta);
                (r.0 + 12.0, r.1 - 7.0)
            })
            .collect();
        let (t, n) = register(&re, &tg, 400, 300, true, 0.1).unwrap();
        assert!(n >= 18);
        assert!((t.theta - theta).abs() < 1e-3, "{t:?}");
    }
}
