use std::{fs, time::Instant};

use ark_ff::fields::{Fp128, MontBackend, MontConfig};
use ark_serialize::CanonicalSerialize;
use composite::protocols::sparse::RegularSparseMatrix;
use fsproof::Transcript;
use mat::utils::xi;
use rayon::prelude::*;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;

const ROW_LOG_SIZE: usize = 23;
const COL_LOG_SIZE: usize = 25;
const NON_ZERO_LOG_SIZE: usize = 4;

fn main() {
    let rows = 1 << ROW_LOG_SIZE;
    let cols = 1 << COL_LOG_SIZE;
    let nonzeros_per_col = 1 << NON_ZERO_LOG_SIZE;

    let sparse = build_sparse_matrix(rows, cols, nonzeros_per_col);
    let memory_after_setup = memory_usage();

    let point = opening_point();
    let (left_values, right_values) = opening_vectors(&point, rows, cols);
    let v = sparse.direct_opening_value(&left_values, &right_values);

    drop(left_values);
    drop(right_values);
    let memory_after_opening = memory_usage();

    let mut prover_trans = Transcript::new(fr(9));

    let prover_start = Instant::now();
    let prover_reduction = sparse.reduce_prover(&mut prover_trans, v, point.clone());
    let prover_time = prover_start.elapsed();
    assert!(prover_reduction.ok);
    let memory_after_prover = memory_usage();

    let proof_size = proof_size_bytes(&prover_trans);

    let mut verifier_trans = prover_trans.clone();
    verifier_trans.reset_pointer();

    let verifier_start = Instant::now();
    let verifier_reduction = sparse.verify_as_subprotocol(&mut verifier_trans, v, point);
    let verifier_time = verifier_start.elapsed();
    assert!(verifier_reduction.ok);
    assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    let memory_after_verifier = memory_usage();

    println!("Sparse experiment");
    println!("matrix shape: 2^{ROW_LOG_SIZE} x 2^{COL_LOG_SIZE} ({rows} x {cols})");
    println!("non-zeros per column: 2^{NON_ZERO_LOG_SIZE} ({nonzeros_per_col})");
    println!("total non-zeros: {}", cols * nonzeros_per_col);
    println!("prover time: {:.6} s", prover_time.as_secs_f64());
    println!("verifier time: {:.6} s", verifier_time.as_secs_f64());
    println!("proof size: {} bytes", proof_size);
    print_memory_usage("memory after setup", memory_after_setup);
    print_memory_usage("memory after opening value", memory_after_opening);
    print_memory_usage("memory after prover", memory_after_prover);
    print_memory_usage("memory after verifier", memory_after_verifier);
}

fn build_sparse_matrix(
    rows: usize,
    cols: usize,
    nonzeros_per_col: usize,
) -> RegularSparseMatrix<Mersenne127> {
    let row_mask_value = row_mask(rows);

    let (values_by_column, row_indices_by_column) = (0..cols)
        .into_par_iter()
        .map(|col| {
            let mut values = Vec::with_capacity(nonzeros_per_col);
            let mut row_indices = Vec::with_capacity(nonzeros_per_col);

            for offset in 0..nonzeros_per_col {
                let row = sparse_row_index(row_mask_value, col, offset);
                row_indices.push(row);
                values.push(sparse_value(row, col, offset));
            }

            (values, row_indices)
        })
        .unzip();

    RegularSparseMatrix::new(rows, values_by_column, row_indices_by_column)
}

fn sparse_row_index(row_mask: usize, col: usize, offset: usize) -> usize {
    let base = col.wrapping_mul(257) & row_mask;
    let step = offset.wrapping_mul(513) & row_mask;
    (base + step) & row_mask
}

fn sparse_value(row: usize, col: usize, offset: usize) -> Mersenne127 {
    fr(17 + 13 * row as u64 + 29 * col as u64 + 31 * offset as u64)
}

fn row_mask(rows: usize) -> usize {
    debug_assert!(rows.is_power_of_two());
    rows - 1
}

fn opening_point() -> Vec<Mersenne127> {
    (0..ROW_LOG_SIZE + COL_LOG_SIZE)
        .map(|idx| fr(101 + 17 * idx as u64))
        .collect()
}

fn opening_vectors(
    point: &[Mersenne127],
    rows: usize,
    cols: usize,
) -> (Vec<Mersenne127>, Vec<Mersenne127>) {
    let row_point = point[..ROW_LOG_SIZE].to_vec();
    let col_point = point[ROW_LOG_SIZE..ROW_LOG_SIZE + COL_LOG_SIZE].to_vec();

    rayon::join(
        || xi::xi_prefix_from_challenges(&row_point, rows),
        || xi::xi_prefix_from_challenges(&col_point, cols),
    )
}

fn proof_size_bytes(trans: &Transcript<Mersenne127>) -> usize {
    let mut bytes = Vec::new();
    for value in trans.get_trans_seq() {
        value
            .serialize_uncompressed(&mut bytes)
            .expect("failed to serialize transcript field element");
    }
    bytes.len()
}

#[derive(Debug, Clone, Copy)]
struct MemoryUsage {
    rss_kb: usize,
    peak_rss_kb: usize,
}

fn memory_usage() -> Option<MemoryUsage> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let rss_kb = parse_status_kb(&status, "VmRSS:")?;
    let peak_rss_kb = parse_status_kb(&status, "VmHWM:")?;
    Some(MemoryUsage {
        rss_kb,
        peak_rss_kb,
    })
}

fn parse_status_kb(status: &str, key: &str) -> Option<usize> {
    status
        .lines()
        .find(|line| line.starts_with(key))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn print_memory_usage(label: &str, memory: Option<MemoryUsage>) {
    match memory {
        Some(memory) => println!(
            "{label}: rss {:.2} MiB, peak rss {:.2} MiB",
            kib_to_mib(memory.rss_kb),
            kib_to_mib(memory.peak_rss_kb)
        ),
        None => println!("{label}: unavailable"),
    }
}

fn kib_to_mib(kib: usize) -> f64 {
    kib as f64 / 1024.0
}

fn fr(value: u64) -> Mersenne127 {
    Mersenne127::from(value)
}
