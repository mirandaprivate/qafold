//! Three-way layout/SIMD comparison with the production QA code and Merkle hashes.
use ark_ff::{AdditiveGroup, UniformRand};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use brakefold::{
    qafold_row_major::{encode_rows, RowKernel},
    qafold_short::{Mersenne127 as F, ShortQaCode},
    qafold_short_pc::profile_base_tree,
};
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: u32 = args.get(1).expect("log N").parse().unwrap();
    let mode = args.get(2).expect("column, row-scalar, row-avx2, or row-avx512").as_str();
    assert!(matches!(mode, "column" | "row-scalar" | "row-avx2" | "row-avx512"));
    assert!((6..=30).contains(&log_n));
    let n = 1usize << log_n;
    let cols = 64;
    let rows = n / cols;
    let kernel = match mode { "row-avx2" => RowKernel::Avx2, "row-avx512" => RowKernel::Avx512, _ => RowKernel::Scalar };
    assert!(kernel.supported(), "requested SIMD is unavailable");
    println!("config log_n={log_n} columns={cols} inverse_rate=2 field=Mersenne127 mode={mode} threads={} input_seed=113 code_seed=37", rayon::current_num_threads());
    let t = Instant::now();
    let code = ShortQaCode::<F>::sample_systematic(rows, 2, [37; 32]).unwrap();
    println!("setup_s={:.9}", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let mut input = vec![F::ZERO; n];
    input.par_chunks_mut(rows).enumerate().for_each(|(c, column)| {
        let mut rng = StdRng::seed_from_u64(113 + c as u64);
        for v in column { *v = F::rand(&mut rng); }
    });
    println!("input_generation_s={:.9}", t.elapsed().as_secs_f64());
    let mut conversion_s = 0.0;
    if mode != "column" {
        let t = Instant::now();
        let mut row_input = vec![F::ZERO; n];
        row_input.par_chunks_mut(cols * 64).enumerate().for_each(|(tile, dest)| {
            for (r, row) in dest.chunks_mut(cols).enumerate() {
                for c in 0..cols { row[c] = input[c * rows + tile * 64 + r]; }
            }
        });
        drop(input);
        input = row_input;
        conversion_s = t.elapsed().as_secs_f64();
    }
    let t = Instant::now();
    let mut output = vec![F::ZERO; 2*n];
    let allocation_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    if mode == "column" {
        output.par_chunks_mut(rows*2).zip(input.par_chunks(rows))
            .for_each(|(dst, src)| code.encode_base_into(src, dst).unwrap());
    } else {
        encode_rows(&code, &input, cols, &mut output, kernel).unwrap();
    }
    let encoding_s = t.elapsed().as_secs_f64();
    drop(input);
    let (root, leaf_s, inner_s) = profile_base_tree(&output, rows*2, cols, mode != "column").unwrap();
    let root_hex: String = root.iter().map(|b| format!("{b:02x}")).collect();
    let native_commit_s = allocation_s + encoding_s + leaf_s + inner_s;
    println!("RESULT mode={mode} log_n={log_n} conversion_s={conversion_s:.9} allocation_s={allocation_s:.9} encoding_s={encoding_s:.9} leaf_hash_s={leaf_s:.9} inner_hash_s={inner_s:.9} hash_s={:.9} native_commit_s={native_commit_s:.9} commit_with_conversion_s={:.9} root={root_hex}", leaf_s+inner_s, native_commit_s+conversion_s);
}
