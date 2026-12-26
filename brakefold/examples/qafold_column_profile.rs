//! Column-major WHT ablations with identical production Merkle framing.
use ark_ff::{AdditiveGroup, UniformRand};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use brakefold::{
    qafold_short::{Mersenne127 as F, ShortQaCode},
    qafold_short_pc::{encode_columns_first_touch, profile_base_tree},
};
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: u32 = args.get(1).expect("log N").parse().unwrap();
    let mode = args.get(2).expect("baseline, fused4, fused8, first-touch, or simd");
    assert!((6..=30).contains(&log_n));
    assert!(matches!(mode.as_str(), "baseline" | "fused4" | "fused8" | "first-touch" | "simd"));
    // Set options before any worker or encoder can observe them.
    std::env::set_var("QA_WHT_RADIX", if mode == "baseline" { "2" } else if mode == "fused8" { "8" } else { "4" });
    std::env::set_var("QA_WHT_SIMD", if mode == "simd" { "auto" } else { "scalar" });
    let cpus: Vec<usize> = std::env::var("QA_PIN_CPUS").ok().map(|v| {
        v.split(',').map(|c| c.parse().expect("QA_PIN_CPUS must contain CPU numbers")).collect()
    }).unwrap_or_default();
    if !cpus.is_empty() {
        #[cfg(target_os = "linux")]
        rayon::ThreadPoolBuilder::new().num_threads(cpus.len()).start_handler(move |index| {
            let link = std::fs::read_link("/proc/thread-self").expect("Linux thread ID");
            let tid = link.file_name().unwrap();
            let status = std::process::Command::new("taskset")
                .args(["-pc", &cpus[index].to_string()]).arg(tid)
                .output().expect("taskset is required for explicit worker pinning");
            assert!(status.status.success(), "worker affinity failed: {:?}", status);
        }).build_global().unwrap();
        #[cfg(not(target_os = "linux"))]
        panic!("explicit worker pinning requires Linux");
    }
    let n = 1usize << log_n;
    let cols = 64;
    let rows = n / cols;
    println!("config log_n={log_n} mode={mode} threads={} radix={} simd={} pin_cpus={}",
        rayon::current_num_threads(), std::env::var("QA_WHT_RADIX").unwrap(),
        std::env::var("QA_WHT_SIMD").unwrap(), std::env::var("QA_PIN_CPUS").unwrap_or_default());
    let code = ShortQaCode::<F>::sample_systematic(rows, 2, [37; 32]).unwrap();
    let mut input = vec![F::ZERO; n];
    input.par_chunks_mut(rows).enumerate().for_each(|(c, column)| {
        let mut rng = StdRng::seed_from_u64(113 + c as u64);
        for value in column { *value = F::rand(&mut rng); }
    });
    let start = Instant::now();
    let output = if matches!(mode.as_str(), "first-touch" | "simd") {
        encode_columns_first_touch(&input, rows, rows * 2,
            |src, dst| code.encode_base_into(src, dst)).unwrap()
    } else {
        let mut output = vec![F::ZERO; n * 2];
        output.par_chunks_mut(rows * 2).zip(input.par_chunks(rows))
            .for_each(|(dst, src)| code.encode_base_into(src, dst).unwrap());
        output
    };
    let allocation_encoding_s = start.elapsed().as_secs_f64();
    drop(input);
    let (root, leaf_s, inner_s) = profile_base_tree(&output, rows * 2, cols, false).unwrap();
    let root_hex: String = root.iter().map(|b| format!("{b:02x}")).collect();
    println!("RESULT log_n={log_n} mode={mode} allocation_encoding_s={allocation_encoding_s:.9} leaf_hash_s={leaf_s:.9} inner_hash_s={inner_s:.9} commit_s={:.9} root={root_hex}", allocation_encoding_s + leaf_s + inner_s);
}
