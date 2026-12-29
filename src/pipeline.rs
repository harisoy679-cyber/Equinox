//! End-to-end processing: load -> calibrate -> align -> stack.
//! Aligned frames are kept on disk so full resolution fits on small phones.

use crate::align::{warp, AlignMode, Aligner};
use crate::calibrate::Calibration;
use crate::frame::Frame;
use crate::io;
use crate::mask::{self, SkyOptions};
use crate::output::OutputParams;
use crate::stack::{self, Packed, StackParams};
use anyhow::{bail, Context, Result};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

#[path = "stars.rs"]
mod stars;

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

/// Temporary on-disk frames; removed when dropped.
struct Store {
    dir: PathBuf,
    count: usize,
}

impl Store {
    fn new() -> Result<Store> {
        // Android's app-private cache is writable without broad storage access.
        // The cache is temporary and is cleaned up when this Store is dropped.
        #[cfg(target_os = "android")]
        let base = {
            use jni::objects::JObject;
            let ctx = ndk_context::android_context();
            let vm = unsafe { jni::JavaVM::from_raw(ctx.vm().cast()) }
                .context("gagal mengakses Java VM Android")?;
            let mut env = vm.attach_current_thread()
                .context("gagal menghubungkan thread ke Java VM")?;
            let activity = unsafe { JObject::from_raw(ctx.context().cast()) };
            let cache = env.call_method(
                &activity,
                "getCacheDir",
                "()Ljava/io/File;",
                &[],
            )?.l()?;
            let path = env.call_method(
                &cache,
                "getAbsolutePath",
                "()Ljava/lang/String;",
                &[],
            )?.l()?;
            let path: jni::objects::JString = path.into();
            let path: String = env.get_string(&path)
                .context("gagal membaca lokasi cache aplikasi")?
                .into();
            PathBuf::from(path).join("equinox-stack")
        };
        #[cfg(not(target_os = "android"))]
        let base = std::env::temp_dir().join("equinox-stack");

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = base.join(format!(".tmp_{stamp}"));
        std::fs::create_dir_all(&dir).context("tidak bisa membuat folder sementara")?;
        Ok(Store { dir, count: 0 })
    }

    fn push(&mut self, frame: &Packed) -> Result<()> {
        let bytes: Vec<u8> = frame.0.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(self.dir.join(self.count.to_string()), bytes)
            .context("gagal menulis frame sementara (penyimpanan penuh?)")?;
        self.count += 1;
        Ok(())
    }

    /// Stack in horizontal strips so only about 48 MB of frames is in RAM.
    fn stack(&self, w: usize, h: usize, p: &StackParams, cancel: &AtomicBool) -> Result<Frame> {
        if self.count == 0 {
            bail!("tidak ada frame untuk ditumpuk");
        }
        let rows = (48 * 1024 * 1024 / (self.count * w * 6)).max(1);
        let mut files = (0..self.count)
            .map(|i| std::fs::File::open(self.dir.join(i.to_string())))
            .collect::<std::io::Result<Vec<_>>>()?;
        let mut out = Frame::new(w, h);
        let mut y = 0;
        while y < h {
            check(cancel)?;
            let part = rows.min(h - y);
            let mut bytes = vec![0u8; part * w * 6];
            let mut strips = Vec::with_capacity(self.count);
            for file in files.iter_mut() {
                file.read_exact(&mut bytes)?;
                let data = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]));
                strips.push(Packed(data.collect()));
            }
            let borrowed: Vec<&Packed> = strips.iter().collect();
            let done = stack::stack(&borrowed, w, part, p, cancel)?;
            out.data[y * w * 3..(y + part) * w * 3].copy_from_slice(&done.data);
            y += part;
        }
        Ok(out)
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Small copy of a frame for the live preview.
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
    let started = Instant::now();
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

    // Full resolution unless a preview was requested.
    let ref_idx = s.reference.min(n - 1);
    let ref_raw = io::load(&lights[ref_idx], s.use_wb)?;
    let scale = match s.preview_max {
        Some(m) if m > 0 => ref_raw.w.max(ref_raw.h).div_ceil(m).max(1),
        _ => 1,
    };
    let mut ref_frame = ref_raw.downscale(scale);
    let (w, h) = ref_frame.dims();
    report(Event::Log(format!("Ukuran kerja: {}x{} (skala 1/{})", w, h, scale)));
    report(Event::Log(format!(
        "Butuh ruang kosong sementara sekitar {:.1} GB",
        (w * h * 6 * n) as f64 / 1e9
    )));

    // Calibration frames.
    let load_set = |paths: &[PathBuf], label: &str| -> Result<Vec<Frame>> {
        let mut v = Vec::with_capacity(paths.len());
        for (i, p) in paths.iter().enumerate() {
            check(cancel)?;
            v.push(io::load(p, s.use_wb)?.downscale(scale));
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

    let ref_bg = stars::background(&ref_frame);
    let ref_stars = match &sky {
        _ if aligner.is_none() => Vec::new(),
        Some(m) => stars::detect(&mask::sky_only(&ref_frame, m).luma(), w, h),
        None => stars::detect(&ref_frame.luma(), w, h),
    };
    report(Event::Log(format!("Bintang pada referensi: {}", ref_stars.len())));

    let mut store = Store::new()?;
    let mut previews: Vec<Packed> = Vec::with_capacity(n);
    let factor = w.max(h).div_ceil(480).max(1);
    let mut ref_opt = Some(ref_frame);
    let mut skipped = 0usize;
    for (i, path) in lights.iter().enumerate() {
        let frame_started = Instant::now();
        check(cancel)?;
        let mut msg = format!("Light {}/{}: {}", i + 1, n, path.display());
        let frame = if i == ref_idx {
            msg.push_str(" (referensi)");
            ref_opt.take().context("frame referensi hilang")?
        } else {
            let mut f = io::load(path, s.use_wb)?.downscale(scale);
            if f.dims() != (w, h) {
                if !s.resize {
                    bail!(
                        "{} berukuran {}x{}, seharusnya {}x{} (gunakan opsi resize)",
                        path.display(), f.w, f.h, w, h
                    );
                }
                f = f.resize(w, h);
            }
            cal.apply(&mut f);
            if let Some(al) = &aligner {
                let seen = sky.as_ref().map(|m| mask::sky_only(&f, m));
                let view = seen.as_ref().unwrap_or(&f);
                let found = stars::register(
                    &ref_stars,
                    &stars::detect(&view.luma(), w, h),
                    w,
                    h,
                    s.align == AlignMode::Rotate,
                    s.max_rotation.to_radians(),
                );
                let transform = if let Some((t, matched)) = found {
                    msg.push_str(&format!(" | {matched} bintang cocok"));
                    t
                } else {
                    let r = al.estimate(view);
                    msg.push_str(&format!(" | cadangan, conf={:.3}", r.confidence));
                    if r.confidence < s.min_confidence {
                        msg.push_str(" -> DILEWATI (alignment tidak yakin)");
                        skipped += 1;
                        step(msg);
                        continue;
                    }
                    r.transform
                };
                msg.push_str(&format!(
                    " | dx={:.2} dy={:.2} rot={:.3}°",
                    transform.dx,
                    transform.dy,
                    transform.theta.to_degrees()
                ));
                f = warp(&f, &transform);
            }
            stars::match_background(&mut f, ref_bg);
            f
        };
        let packed = Packed::from_frame(&frame);
        drop(frame);
        store.push(&packed)?;
        previews.push(preview_pack(&packed, w, h, factor));
        drop(packed);
        msg.push_str(&format!(" | total {:.0} ms", frame_started.elapsed().as_secs_f64() * 1000.0));
        step(msg);

        let small: Vec<&Packed> = previews.iter().collect();
        let preview = stack::stack(&small, (w / factor).max(1), (h / factor).max(1), &s.stack, cancel)?;
        report(Event::Preview { frame: preview, used: small.len(), sampled: small.len(), any_raw });
    }

    let used = store.count;
    report(Event::Log(format!("Menumpuk {} frame ({:?}) resolusi {}x{}...", used, s.stack.mode, w, h)));
    let frame = store.stack(w, h, &s.stack, cancel)?;
    report(Event::Log(format!("Waktu pipeline: {:.2} s", started.elapsed().as_secs_f64())));
    step("Selesai menumpuk".into());
    Ok(Outcome { frame, used, skipped, any_raw })
}
