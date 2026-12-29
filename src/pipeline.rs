//! End-to-end processing: load -> calibrate -> align -> stack.

use crate::align::{warp, AlignMode, Aligner};
use crate::calibrate::Calibration;
use crate::frame::Frame;
use crate::io;
use crate::mask::{self, SkyOptions};
use crate::output::OutputParams;
use crate::stack::{self, Packed, StackParams};
use anyhow::{bail, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Settings {
    pub lights: Vec<PathBuf>,
    pub darks: Vec<PathBuf>,
    pub flats: Vec<PathBuf>,
    pub biases: Vec<PathBuf>,
    pub align: AlignMode,
    /// Maximum rotation searched in `Rotate` mode, in degrees.
    pub max_rotation: f32,
    /// Index (0-based, into `lights`) of the reference frame.
    pub reference: usize,
    /// Frames whose alignment confidence is lower than this are skipped.
    pub min_confidence: f32,
    pub stack: StackParams,
    pub output: OutputParams,
    /// Resize frames whose size differs from the reference instead of failing.
    pub resize: bool,
    /// Apply camera white balance to RAW files.
    pub use_wb: bool,
    /// If set, process downscaled frames (longest side about this many pixels).
    pub preview_max: Option<usize>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            lights: vec![],
            darks: vec![],
            flats: vec![],
            biases: vec![],
            align: AlignMode::Translate,
            max_rotation: 5.0,
            reference: 0,
            min_confidence: 0.01,
            stack: StackParams::default(),
            output: OutputParams::default(),
            resize: false,
            use_wb: true,
            preview_max: None,
        }
    }
}

pub enum Event {
    Log(String),
    Progress { done: usize, total: usize },
    Preview { frame: Frame, used: usize, sampled: usize, any_raw: bool },
}

/// Build a low-resolution packed snapshot without cloning full-resolution frame buffers.
fn preview_pack(frame: &Packed, w: usize, h: usize, factor: usize) -> Packed {
    let (nw, nh) = ((w / factor).max(1), (h / factor).max(1));
    let mut data = Vec::with_capacity(nw * nh * 3);
    for y in 0..nh {
        for x in 0..nw {
            for c in 0..3 {
                let (mut sum, mut k) = (0.0f32, 0u32);
                for sy in (y * factor..((y + 1) * factor).min(h)).step_by((factor / 2).max(1)) {
                    for sx in (x * factor..((x + 1) * factor).min(w)).step_by((factor / 2).max(1)) {
                        let s = frame.0[(sy * w + sx) * 3 + c];
                        if s != stack::INVALID {
                            sum += stack::decode(s);
                            k += 1;
                        }
                    }
                }
                data.push(if k == 0 { stack::INVALID } else { stack::encode(sum / k as f32) });
            }
        }
    }
    Packed(data)
}

/// Stack a representative sample of the accepted frames for a cheap live preview.
/// The full-resolution originals remain untouched; at most 16 small buffers are created.
fn emit_preview(
    packed: &[Option<Packed>], w: usize, h: usize, factor: usize,
    params: &StackParams, cancel: &AtomicBool, any_raw: bool,
    report: &(dyn Fn(Event) + Sync),
) -> Result<()> {
    let all: Vec<&Packed> = packed.iter().flatten().collect();
    if all.is_empty() { return Ok(()); }
    let sampled = all.len().min(16);
    let preview_frames: Vec<Packed> = (0..sampled).map(|i| {
        let index = if sampled == 1 { 0 } else { i * (all.len() - 1) / (sampled - 1) };
        preview_pack(all[index], w, h, factor)
    }).collect();
    let borrowed: Vec<&Packed> = preview_frames.iter().collect();
    let frame = stack::stack(&borrowed, (w / factor).max(1), (h / factor).max(1), params, cancel)?;
    report(Event::Preview { frame, used: all.len(), sampled, any_raw });
    Ok(())
}

pub struct Outcome {
    /// Stacked frame (not yet tone-mapped).
    pub frame: Frame,
    pub used: usize,
    pub skipped: usize,
    pub any_raw: bool,
}

fn check(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        bail!("dibatalkan");
    }
    Ok(())
}

pub fn run(s: &Settings, cancel: &AtomicBool, report: &(dyn Fn(Event) + Sync)) -> Result<Outcome> {
    run_inner(s, None, cancel, report)
}

/// Like [`run`], but aligns on the sky area of a mask only.
pub fn run_with_sky(
    s: &Settings,
    sky: &SkyOptions,
    cancel: &AtomicBool,
    report: &(dyn Fn(Event) + Sync),
) -> Result<Outcome> {
    let mut out = run_inner(s, Some(&sky.mask), cancel, report)?;
    if sky.freeze_ground {
        report(Event::Log("Menumpuk daratan tanpa alignment...".into()));
        let mut still = s.clone();
        still.align = AlignMode::None;
        let ground = run_inner(&still, None, cancel, report)?;
        let (w, h) = out.frame.dims();
        let plane = mask::load(&sky.mask, w, h)?;
        out.frame = mask::blend(&out.frame, &ground.frame, &plane, sky.feather);
    }
    Ok(out)
}

fn run_inner(
    s: &Settings,
    sky_path: Option<&PathBuf>,
    cancel: &AtomicBool,
    report: &(dyn Fn(Event) + Sync),
) -> Result<Outcome> {
    let pipeline_started = Instant::now();
    let lights = io::expand_paths(&s.lights)?;
    let darks = io::expand_paths(&s.darks)?;
    let flats = io::expand_paths(&s.flats)?;
    let biases = io::expand_paths(&s.biases)?;
    if lights.is_empty() {
        bail!("tidak ada light frame");
    }
    let n = lights.len();
    let total = darks.len() + flats.len() + biases.len() + n + 1;
    let done = AtomicUsize::new(0);
    let step = |msg: String| {
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        report(Event::Log(msg));
        report(Event::Progress { done: d, total });
    };
    let any_raw = lights.iter().any(|p| io::is_raw(p));

    // Reference frame (also decides the preview scale factor).
    let ref_idx = s.reference.min(n - 1);
    let ref_started = Instant::now();
    let ref_raw = io::load(&lights[ref_idx], s.use_wb)?;
    let ref_decode_ms = ref_started.elapsed().as_secs_f64() * 1000.0;
    let scale = match s.preview_max {
        Some(m) if m > 0 => ref_raw.w.max(ref_raw.h).div_ceil(m).max(1),
        _ => {
            // Keeping every aligned frame in memory is expensive: 16-bit RGB
            // packed data costs about 6 bytes per pixel per light. On phones,
            // cap that buffer so a large DNG set cannot exhaust Android RAM.
            let budget: usize = if cfg!(target_os = "android") {
                192 * 1024 * 1024
            } else {
                1024 * 1024 * 1024
            };
            let bytes = ref_raw.w.saturating_mul(ref_raw.h)
                .saturating_mul(3).saturating_mul(2).saturating_mul(n);
            if bytes > budget {
                let ratio = (bytes as f64 / budget as f64).sqrt().ceil() as usize;
                report(Event::Log(format!(
                    "Pengaman memori aktif: resolusi kerja diturunkan 1/{} agar {} frame tidak memenuhi RAM.",
                    ratio.max(1), n
                )));
                ratio.max(1)
            } else {
                1
            }
        }
    };
    let mut ref_frame = ref_raw.downscale(scale);
    let (w, h) = ref_frame.dims();
    report(Event::Log(format!("Ukuran kerja: {}x{} (skala 1/{})", w, h, scale)));

    // Calibration frames.
    let load_set = |paths: &[PathBuf], label: &str| -> Result<Vec<Frame>> {
        let mut v = Vec::with_capacity(paths.len());
        for (i, p) in paths.iter().enumerate() {
            check(cancel)?;
            let f = io::load(p, s.use_wb)?.downscale(scale);
            v.push(f);
            step(format!("{} {}/{}: {}", label, i + 1, paths.len(), p.display()));
        }
        Ok(v)
    };
    let d = load_set(&darks, "Dark")?;
    let fl = load_set(&flats, "Flat")?;
    let b = load_set(&biases, "Bias")?;
    let cal = Calibration::build(&d, &fl, &b)?;
    drop((d, fl, b));
    cal.check_size(w, h)?;

    cal.apply(&mut ref_frame);
    let sky = sky_path.map(|p| mask::load(p, w, h)).transpose()?;
    let aligner = if s.align != AlignMode::None {
        report(Event::Log("Menyiapkan alignment...".into()));
        Some(match &sky {
            Some(m) => Aligner::new(&mask::sky_only(&ref_frame, m), s.align, s.max_rotation),
            None => Aligner::new(&ref_frame, s.align, s.max_rotation),
        })
    } else {
        None
    };

    let mem_mb = (w * h * 3 * 2 * n) as f64 / 1e6;
    report(Event::Log(format!("Perkiraan memori frame: {:.0} MB", mem_mb)));

    // Process lights. Timings include decode, calibration, alignment, warp and packing.
    let lights_started = Instant::now();
    let mut ref_opt = Some(ref_frame);
    let mut packed: Vec<Option<Packed>> = (0..n).map(|_| None).collect();
    let mut skipped = 0usize;
    let preview_factor = w.max(h).div_ceil(480).max(1);
    let preview_interval = (n / 20).max(2).min(n);
    let mut processed = 0usize;
    for (i, path) in lights.iter().enumerate() {
        let frame_started = Instant::now();
        check(cancel)?;
        if i == ref_idx {
            let f = ref_opt.take().unwrap();
            packed[i] = Some(Packed::from_frame(&f));
            step(format!("Light {}/{}: {} (referensi, decode {:.0} ms)", i + 1, n, path.display(), ref_decode_ms));
            processed += 1;
            if processed % preview_interval == 0 || processed == n {
                emit_preview(&packed, w, h, preview_factor, &s.stack, cancel, any_raw, report)?;
            }
            continue;
        }
        let mut f = io::load(path, s.use_wb)?.downscale(scale);
        if f.dims() != (w, h) {
            if s.resize {
                f = f.resize(w, h);
            } else {
                bail!(
                    "{} berukuran {}x{}, seharusnya {}x{} (gunakan opsi resize)",
                    path.display(),
                    f.w,
                    f.h,
                    w,
                    h
                );
            }
        }
        cal.apply(&mut f);
        let mut msg = format!("Light {}/{}: {}", i + 1, n, path.display());
        if let Some(al) = &aligner {
            let r = match &sky {
                Some(m) => al.estimate(&mask::sky_only(&f, m)),
                None => al.estimate(&f),
            };
            msg.push_str(&format!(
                " | dx={:.2} dy={:.2} rot={:.3}° conf={:.3}",
                r.transform.dx,
                r.transform.dy,
                r.transform.theta.to_degrees(),
                r.confidence
            ));
            if r.confidence < s.min_confidence {
                msg.push_str(" -> DILEWATI (alignment tidak yakin)");
                skipped += 1;
                step(msg);
                processed += 1;
                if processed % preview_interval == 0 || processed == n {
                    emit_preview(&packed, w, h, preview_factor, &s.stack, cancel, any_raw, report)?;
                }
                continue;
            }
            f = warp(&f, &r.transform);
        }
        packed[i] = Some(Packed::from_frame(&f));
        msg.push_str(&format!(" | total {:.0} ms", frame_started.elapsed().as_secs_f64() * 1000.0));
        step(msg);
        processed += 1;
        if processed % preview_interval == 0 || processed == n {
            emit_preview(&packed, w, h, preview_factor, &s.stack, cancel, any_raw, report)?;
        }
    }
    report(Event::Log(format!("Waktu pemrosesan seluruh light: {:.2} s ({:.0} ms/frame rata-rata, termasuk decode/alignment/packing)", lights_started.elapsed().as_secs_f64(), lights_started.elapsed().as_secs_f64() * 1000.0 / n as f64)));
    let frames: Vec<Packed> = packed.into_iter().flatten().collect();
    let borrowed: Vec<&Packed> = frames.iter().collect();
    let used = frames.len();
    report(Event::Log(format!("Menumpuk {} frame ({:?})...", used, s.stack.mode)));
    let stack_started = Instant::now();
    let frame = stack::stack(&borrowed, w, h, &s.stack, cancel)?;
    report(Event::Log(format!("Waktu integrasi: {:.2} s", stack_started.elapsed().as_secs_f64())));
    report(Event::Log(format!("Waktu pipeline (tanpa encoding/penyimpanan): {:.2} s", pipeline_started.elapsed().as_secs_f64())));
    step("Selesai menumpuk".into());
    Ok(Outcome { frame, used, skipped, any_raw })
}
