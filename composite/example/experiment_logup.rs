use std::time::Instant;

use ark_ff::fields::{Fp128, MontBackend, MontConfig};
use ark_serialize::CanonicalSerialize;
use composite::protocols::logup::LogUp;
use fsproof::Transcript;
use mat::utils::matdef::DenseMatFieldCM;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;

const TABLE_LOG_SIZE: usize = 15;
const TARGET_ROW_LOG_SIZE: usize = 10;
const TARGET_COL_LOG_SIZE: usize = 12;

fn main() {
    let table_len = 1 << TABLE_LOG_SIZE;
    let target_rows = 1 << TARGET_ROW_LOG_SIZE;
    let target_cols = 1 << TARGET_COL_LOG_SIZE;

    let (target_values, target_indices, table_values, multiplicities) =
        build_experiment_input(table_len, target_rows, target_cols);
    let target_shape = target_values.shape;

    let mut prover = LogUp::new();
    prover.set_input(target_values, table_values, multiplicities);

    let mut prover_trans = Transcript::new(fr(9));
    let prover_start = Instant::now();
    let prover_reduction = prover.reduce_prover(&target_indices, &mut prover_trans);
    let prover_time = prover_start.elapsed();
    assert!(prover_reduction.ok);

    let proof_size = proof_size_bytes(&prover_trans);

    drop(prover);
    drop(target_indices);

    let mut verifier = LogUp::new();
    let mut verifier_trans = prover_trans.clone();
    verifier_trans.reset_pointer();

    let verifier_start = Instant::now();
    let verifier_reduction =
        verifier.verify_as_subprotocol(target_shape, table_len, &mut verifier_trans);
    let verifier_time = verifier_start.elapsed();
    assert!(verifier_reduction.ok);
    assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());

    println!("LogUp experiment");
    println!("table size: 2^{TABLE_LOG_SIZE} ({table_len})");
    println!(
        "target shape: 2^{TARGET_ROW_LOG_SIZE} x 2^{TARGET_COL_LOG_SIZE} ({target_rows} x {target_cols})"
    );
    println!("prover time: {:.6} s", prover_time.as_secs_f64());
    println!("verifier time: {:.6} s", verifier_time.as_secs_f64());
    println!("proof size: {} bytes", proof_size);
}

fn build_experiment_input(
    table_len: usize,
    target_rows: usize,
    target_cols: usize,
) -> (
    DenseMatFieldCM<Mersenne127>,
    DenseMatFieldCM<Mersenne127>,
    Vec<Mersenne127>,
    Vec<Mersenne127>,
) {
    let table_values = (0..table_len)
        .map(|idx| fr(101 + 17 * idx as u64))
        .collect::<Vec<_>>();
    let mut multiplicities = vec![fr(0); table_len];
    let mut target_values_data = Vec::with_capacity(target_cols);
    let mut target_indices_data = Vec::with_capacity(target_cols);

    for col in 0..target_cols {
        let mut value_col = Vec::with_capacity(target_rows);
        let mut index_col = Vec::with_capacity(target_rows);

        for row in 0..target_rows {
            let idx = target_index(row, col, table_len);
            value_col.push(table_values[idx]);
            index_col.push(fr(idx as u64));
            multiplicities[idx] += fr(1);
        }

        target_values_data.push(value_col);
        target_indices_data.push(index_col);
    }

    (
        DenseMatFieldCM::from_data(target_values_data),
        DenseMatFieldCM::from_data(target_indices_data),
        table_values,
        multiplicities,
    )
}

fn target_index(row: usize, col: usize, table_len: usize) -> usize {
    debug_assert!(table_len.is_power_of_two());
    ((col * 131 + row * 17 + row * col * 7) ^ (col << 3) ^ row) & (table_len - 1)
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

fn fr(value: u64) -> Mersenne127 {
    Mersenne127::from(value)
}
