//! Reproducible release-mode benchmark for the FrameStack integration engine.
//! Run with: cargo bench --bench stack_bench
use framestack::stack::{self, Mode, Packed, StackParams};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() {
    // 1920x1080 RGB, 12 aligned frames: ~149 MiB packed input.
    // This is deliberately moderate so it can run on CI and developer laptops.
    let (w, h, n) = (1920usize, 1080usize, 12usize);
    let samples = w * h * 3;
    let frames: Vec<Packed> = (0..n)
        .map(|k| {
            let value = 0.15 + (k as f32 * 0.003);
            Packed(vec![stack::encode(value); samples])
        })
        .collect();

    let borrowed: Vec<&Packed> = frames.iter().collect();

    println!("FrameStack stack benchmark: {w}x{h} RGB, {n} frames");
    println!("Input: {:.1} MiB", (samples * n * std::mem::size_of::<u16>()) as f64 / 1048576.0);
    for mode in [Mode::Mean, Mode::Max, Mode::Min, Mode::Sum, Mode::Trails, Mode::Median, Mode::Minmax, Mode::Sigma] {
        let params = StackParams { mode, ..Default::default() };
        let cancel = AtomicBool::new(false);
        // Warm-up
        let _ = stack::stack(&borrowed, w, h, &params, &cancel).expect("warm-up failed");
        let start = Instant::now();
        let out = stack::stack(&borrowed, w, h, &params, &cancel).expect("benchmark failed");
        let elapsed = start.elapsed();
        let megapixels = (w * h) as f64 / 1_000_000.0;
        let throughput = megapixels / elapsed.as_secs_f64();
        println!(
            "{:?}: {:.3}s | {:.1} MPix/s | {:.2} ns/sample | checksum {:.3}",
            mode,
            elapsed.as_secs_f64(),
            throughput,
            elapsed.as_nanos() as f64 / out.data.len() as f64,
            out.data.iter().step_by(4096).copied().sum::<f32>()
        );
    }
}
