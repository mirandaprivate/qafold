//! Mat operations for NN computation
//!
use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::rand::rngs::StdRng;
use ark_std::rand::{Rng, SeedableRng};
use ark_std::UniformRand;
use fsproof::{helper_trans::TransElem, Transcript};
use rayon::prelude::*;

use mat::utils::xi;
use mat::{DenseMatCM, DenseMatFieldCM};

use super::table_builder;

use crate::{MyInt, MyShortInt};

// generate a random matrix of bitwidth k (parallel implementation)
//
pub fn gen_rand_matrix<F>(rows: usize, cols: usize, bitwidth: usize) -> DenseMatCM<MyInt, F>
where
    F: PrimeField + Send + Sync,
{
    let max_value = (1 << (bitwidth - 1)) as MyInt - 1;
    let min_value = -max_value;

    // Use parallel iterator to generate columns concurrently
    let data = (0..cols)
        .into_par_iter()
        .map(|_| {
            // Each thread gets its own random RNG
            let mut rng = StdRng::from_entropy();
            (0..rows)
                .map(|_| {
                    let value = rng.gen_range(min_value..max_value);
                    MyInt::from(value)
                })
                .collect()
        })
        .collect();

    DenseMatCM::from_data(data)
}

pub fn shortint_to_myint_mat<F>(shortint_mat: &Vec<Vec<MyShortInt>>) -> DenseMatCM<MyInt, F>
where
    F: PrimeField + Send + Sync,
{
    let cols = shortint_mat.len();
    let rows = shortint_mat[0].len();

    let data = (0..cols)
        .into_par_iter()
        .map(|col_idx| {
            (0..rows)
                .map(|row_idx| shortint_mat[col_idx][row_idx] as MyInt)
                .collect()
        })
        .collect();

    DenseMatCM::from_data(data)
}

pub fn myint_to_field_mat<F>(mat: &DenseMatCM<MyInt, F>) -> DenseMatFieldCM<F>
where
    F: PrimeField + Send + Sync,
{
    let cols = mat.data.len();
    let rows = mat.data[0].len();

    let data = (0..cols)
        .into_par_iter()
        .map(|col_idx| {
            (0..rows)
                .map(|row_idx| F::from(mat.data[col_idx][row_idx]))
                .collect()
        })
        .collect();

    DenseMatFieldCM::from_data(data)
}

pub fn gen_rand_shortint_mat(rows: usize, cols: usize) -> Vec<Vec<MyShortInt>> {
    let bitwidth = std::mem::size_of::<MyShortInt>() * 8;
    let max_value = (1 << (bitwidth - 1) - 1) as MyShortInt;
    let min_value = -max_value;

    // Use parallel iterator to generate columns concurrently
    (0..cols)
        .into_par_iter()
        .map(|col_idx| {
            // Each thread gets its own RNG seeded with column index
            let mut rng = StdRng::seed_from_u64(col_idx as u64);
            (0..rows)
                .map(|_| {
                    let value = rng.gen_range(min_value..max_value);
                    MyShortInt::from(value)
                })
                .collect()
        })
        .collect()
}

#[allow(dead_code)]
fn mat_myint_to_field<F: PrimeField>(mat: Vec<Vec<MyInt>>) -> Vec<Vec<F>> {
    mat.into_iter()
        .map(|col| col.into_iter().map(|x| F::from(x)).collect())
        .collect()
}

pub fn gen_rand_shortint_vec(len: usize) -> Vec<MyShortInt> {
    let bitwidth = std::mem::size_of::<MyShortInt>() * 8;
    let max_value = (1 << (bitwidth - 1) - 1) as MyShortInt;
    let min_value = -max_value;

    let mut rng = StdRng::seed_from_u64(len as u64);
    (0..len)
        .map(|_| {
            let value = rng.gen_range(min_value..max_value);
            MyShortInt::from(value)
        })
        .collect()
}

pub fn flatten_and_concat<F>(mats: &Vec<DenseMatCM<MyInt, F>>) -> DenseMatCM<MyInt, F>
where
    F: PrimeField + Send + Sync,
{
    let mut vec: Vec<MyInt> = Vec::new();

    for mat in mats {
        for col in mat.data.iter() {
            vec.extend(col.iter().cloned());
        }
    }

    DenseMatCM::from_data(vec![vec])
}

pub fn flatten_to_field_vec<F>(mats: &Vec<Vec<MyInt>>) -> Vec<F>
where
    F: PrimeField + Send + Sync,
{
    let mut vec: Vec<F> = Vec::new();

    for col in mats.iter() {
        vec.extend(
            col.par_iter()
                .map(|&x| {
                    if x >= 0 {
                        F::from(x as u64)
                    } else {
                        -F::from((-x) as u64)
                    }
                })
                .collect::<Vec<_>>(),
        );
    }
    vec
}

pub fn vec_myint_to_field<F>(vec: &Vec<MyInt>) -> Vec<F>
where
    F: PrimeField + Send + Sync,
{
    vec.par_iter()
        .map(|&x| {
            if x >= 0 {
                F::from(x as u64)
            } else {
                -F::from((-x) as u64)
            }
        })
        .collect()
}

// Compute the multiplication of two col_major myint dense matrices
//
pub fn mat_mul_myint(a: &Vec<Vec<MyInt>>, b: &Vec<Vec<MyInt>>) -> Vec<Vec<MyInt>> {
    let a_rows = a[0].len();
    let a_cols = a.len();
    let b_rows = b[0].len();
    let b_cols = b.len();

    // Check dimension compatibility: a_cols must equal b_rows
    assert_eq!(
        a_cols, b_rows,
        "Matrix multiplication dimension mismatch: A cols {} != B rows {}",
        a_cols, b_rows
    );

    let mut result = vec![vec![0 as MyInt; a_rows]; b_cols];

    result.par_iter_mut().enumerate().for_each(|(j, col)| {
        for i in 0..a_rows {
            for k in 0..a_cols {
                col[i] = col[i] + a[k][i] * b[j][k];
            }
        }
    });

    result
}

// Element-wise addition of two col_major matrices
//
pub fn mat_add_myint(a: &Vec<Vec<MyInt>>, b: &Vec<Vec<MyInt>>) -> Vec<Vec<MyInt>> {
    let (rows, cols) = (a[0].len(), a.len());
    let mut result = vec![vec![0 as MyInt; rows]; cols];

    result.par_iter_mut().enumerate().for_each(|(j, col)| {
        for i in 0..rows {
            col[i] = a[j][i] + b[j][i];
        }
    });
    result
}

// Element-wise scalar multiplication
//
pub fn mat_scalar_mul_myint(a: &Vec<Vec<MyInt>>, scalar: MyInt) -> Vec<Vec<MyInt>> {
    let (rows, cols) = (a[0].len(), a.len());
    let mut result = vec![vec![0 as MyInt; rows]; cols];

    result.par_iter_mut().enumerate().for_each(|(j, col)| {
        for i in 0..rows {
            col[i] = a[j][i] * scalar;
        }
    });
    result
}

// Element-wise subtraction of two col_major matrices
//
pub fn mat_sub_myint(a: &Vec<Vec<MyInt>>, b: &Vec<Vec<MyInt>>) -> Vec<Vec<MyInt>> {
    let (rows, cols) = (a[0].len(), a.len());
    let mut result = vec![vec![0 as MyInt; rows]; cols];

    result.par_iter_mut().enumerate().for_each(|(j, col)| {
        for i in 0..rows {
            col[i] = a[j][i] - b[j][i];
        }
    });
    result
}

// Element-wise subtraction of two vectors
//
pub fn vec_sub_myint(a: &Vec<MyInt>, b: &Vec<MyInt>) -> Vec<MyInt> {
    let mut result = vec![0 as MyInt; a.len()];

    result.par_iter_mut().enumerate().for_each(|(j, val)| {
        *val = a[j] - b[j];
    });
    result
}

// Element-wise scalar multiplication of two col_major matrices
//
pub fn mat_mul_scalar_myint(a: &Vec<Vec<MyInt>>, scalar: MyInt) -> Vec<Vec<MyInt>> {
    let (rows, cols) = (a[0].len(), a.len());
    let mut result = vec![vec![0 as MyInt; rows]; cols];

    result.par_iter_mut().enumerate().for_each(|(j, col)| {
        for i in 0..rows {
            col[i] = a[j][i] * scalar;
        }
    });
    result
}

// Element-wise application of the quantized sigmoid function
//
pub fn element_wise_phi<F>(input: &DenseMatCM<MyInt, F>) -> DenseMatCM<MyInt, F>
where
    F: PrimeField + Send + Sync,
{
    let (m, n) = input.shape;
    let mut output = DenseMatCM::new(m, n);

    // Initialize output matrix data structure
    output.data = vec![vec![MyInt::default(); m]; n];

    // Parallelization over cols
    output.data.par_iter_mut().enumerate().for_each(|(j, col)| {
        for i in 0..m {
            col[i] = table_builder::phi(input.data[j][i], std::mem::size_of::<MyShortInt>() * 8);
            // Using 8-bit output bitwidth
        }
    });

    output
}

pub fn vector_mle_eval<F>(values: &[F], point: &[F]) -> F
where
    F: PrimeField + Send + Sync,
{
    let full_len = 1usize
        .checked_shl(point.len() as u32)
        .expect("MLE point dimension is too large");
    if values.len() > full_len {
        panic!("The length of the challenge is not enough");
    }
    if values.is_empty() {
        return F::zero();
    }
    if full_len >= 4096 {
        let weights = xi::xi_from_challenges(point);
        return values
            .par_iter()
            .zip(weights.par_iter())
            .map(|(value, weight)| *value * *weight)
            .sum();
    }

    let mut current = Vec::with_capacity(full_len);
    current.extend_from_slice(values);
    current.resize(full_len, F::zero());
    let mut len = full_len;
    for challenge in point {
        let half = len / 2;
        for idx in 0..half {
            let right = current[idx + half];
            current[idx] += right * *challenge;
        }
        len = half;
    }
    current[0]
}

pub fn log_len(size: usize) -> usize {
    if size <= 1 {
        0
    } else {
        (size - 1).ilog2() as usize + 1
    }
}

pub fn padded_dim(size: usize) -> usize {
    if size <= 1 {
        1
    } else {
        size.next_power_of_two()
    }
}

pub fn all_one_matrix_point<F: PrimeField>(shape: (usize, usize)) -> (Vec<F>, Vec<F>) {
    (
        vec![F::one(); log_len(shape.0)],
        vec![F::one(); log_len(shape.1)],
    )
}

pub fn pad_matrix<F: PrimeField + Send + Sync>(
    matrix: DenseMatFieldCM<F>,
    padded_shape: (usize, usize),
) -> DenseMatFieldCM<F> {
    if padded_shape.0 < matrix.shape.0 || padded_shape.1 < matrix.shape.1 {
        panic!("Padded matrix shape is smaller than the source shape");
    }

    if padded_shape == matrix.shape {
        return matrix;
    }

    let source_cols = matrix.shape.1;
    let mut data = matrix
        .data
        .into_par_iter()
        .map(|source_col| {
            let mut padded_col = Vec::with_capacity(padded_shape.0);
            padded_col.extend(source_col);
            padded_col.resize(padded_shape.0, F::zero());
            padded_col
        })
        .collect::<Vec<_>>();

    let extra_cols = padded_shape.1 - source_cols;
    if extra_cols > 0 {
        data.extend(
            (0..extra_cols)
                .into_par_iter()
                .map(|_| vec![F::zero(); padded_shape.0])
                .collect::<Vec<_>>(),
        );
    }

    DenseMatFieldCM::from_data(data)
}

pub fn pad_vector<F: PrimeField>(values: &[F], padded_len: usize) -> Vec<F> {
    if padded_len < values.len() {
        panic!("Padded vector length is smaller than the source length");
    }

    let mut padded = vec![F::zero(); padded_len];
    padded[..values.len()].copy_from_slice(values);
    padded
}

pub fn parallel_batch_inversion<F>(values: &mut [F])
where
    F: PrimeField + Send + Sync,
{
    if values.len() <= 1024 {
        batch_inversion_allow_zero(values);
        return;
    }

    let thread_count = rayon::current_num_threads().max(1);
    let chunk_len = values.len().div_ceil(thread_count).max(1 << 16);
    values
        .par_chunks_mut(chunk_len)
        .for_each(batch_inversion_allow_zero);
}

pub fn parallel_batch_inversion_columns<F>(columns: &mut [Vec<F>])
where
    F: PrimeField + Send + Sync,
{
    if columns.is_empty() {
        return;
    }

    let rows = columns[0].len().max(1);
    let target_chunk_len = 1 << 16;
    let chunk_cols = (target_chunk_len / rows).max(1);
    columns
        .par_chunks_mut(chunk_cols)
        .for_each(batch_inversion_columns_chunk);
}

pub fn batch_inversion_allow_zero<F: PrimeField>(values: &mut [F]) {
    if values.is_empty() {
        return;
    }

    let mut prefix = Vec::with_capacity(values.len());
    let mut acc = F::one();

    for value in values.iter() {
        prefix.push(acc);
        if !value.is_zero() {
            acc *= value;
        }
    }

    if acc.is_zero() {
        return;
    }

    let mut acc_inv = acc.inverse().unwrap();
    for idx in (0..values.len()).rev() {
        let value = values[idx];
        if value.is_zero() {
            values[idx] = F::zero();
        } else {
            values[idx] = prefix[idx] * acc_inv;
            acc_inv *= value;
        }
    }
}

fn batch_inversion_columns_chunk<F: PrimeField>(columns: &mut [Vec<F>]) {
    let value_count = columns.iter().map(Vec::len).sum::<usize>();
    if value_count == 0 {
        return;
    }

    let mut prefix = Vec::with_capacity(value_count);
    let mut acc = F::one();

    for column in columns.iter() {
        for value in column.iter() {
            prefix.push(acc);
            if !value.is_zero() {
                acc *= value;
            }
        }
    }

    if acc.is_zero() {
        return;
    }

    let mut acc_inv = acc.inverse().unwrap();
    let mut idx = value_count;
    for column in columns.iter_mut().rev() {
        for value in column.iter_mut().rev() {
            idx -= 1;
            let original = *value;
            if original.is_zero() {
                *value = F::zero();
            } else {
                *value = prefix[idx] * acc_inv;
                acc_inv *= original;
            }
        }
    }
}

pub fn matrix_mle_eval_parallel<F>(
    matrix: &DenseMatFieldCM<F>,
    row_point: &Vec<F>,
    col_point: &Vec<F>,
) -> F
where
    F: PrimeField + Send + Sync,
{
    if matrix.shape.0 > (1usize << row_point.len()) {
        panic!("The length of the row challenge is not enough");
    }
    if matrix.shape.1 > (1usize << col_point.len()) {
        panic!("The length of the column challenge is not enough");
    }

    let row_weights = xi::xi_from_challenges(row_point);
    let col_weights = xi::xi_from_challenges(col_point);
    matrix
        .data
        .par_iter()
        .enumerate()
        .map(|(col, values)| {
            let row_eval = values
                .iter()
                .enumerate()
                .map(|(row, value)| *value * row_weights[row])
                .sum::<F>();
            row_eval * col_weights[col]
        })
        .sum()
}

pub fn tensor_weighted_matrix_mle_eval<F: PrimeField>(
    matrix: &DenseMatFieldCM<F>,
    tensor_point: &(Vec<F>, Vec<F>),
    eval_point: &(Vec<F>, Vec<F>),
) -> F {
    let composed_point = compose_matrix_point(tensor_point, eval_point);
    matrix.proj_lr_challenges(&composed_point.0, &composed_point.1)
}

pub fn tensor_weighted_vector_mle_eval<F>(vector: &[F], tensor_point: &[F], eval_point: &[F]) -> F
where
    F: PrimeField + Send + Sync,
{
    vector_mle_eval(vector, &compose_vector_point(tensor_point, eval_point))
}

pub fn tensor_weighted_vector_product_mle_eval<F>(
    vector: &[F],
    coefficients: &[F],
    tensor_point: &[F],
    eval_point: &[F],
) -> F
where
    F: PrimeField + Send + Sync,
{
    if vector.len() != coefficients.len() {
        panic!("Tensor-weighted vector product length mismatch");
    }

    let composed_point = compose_vector_point(tensor_point, eval_point);
    let weights = xi::xi_from_challenges(&composed_point);
    vector
        .iter()
        .zip(coefficients.iter())
        .zip(weights.iter())
        .map(|((value, coefficient), weight)| *value * coefficient * weight)
        .sum()
}

pub fn compose_matrix_point<F: PrimeField>(
    tensor_point: &(Vec<F>, Vec<F>),
    eval_point: &(Vec<F>, Vec<F>),
) -> (Vec<F>, Vec<F>) {
    (
        compose_vector_point(&tensor_point.0, &eval_point.0),
        compose_vector_point(&tensor_point.1, &eval_point.1),
    )
}

pub fn compose_vector_point<F: PrimeField>(tensor_point: &[F], eval_point: &[F]) -> Vec<F> {
    if tensor_point.len() != eval_point.len() {
        panic!("Tensor point composition length mismatch");
    }

    tensor_point
        .iter()
        .zip(eval_point.iter())
        .map(|(tensor_challenge, eval_challenge)| *tensor_challenge * eval_challenge)
        .collect()
}

pub fn inverse_matrix_point<F: PrimeField>(
    point: &(Vec<F>, Vec<F>),
    zero_message: &str,
) -> (Vec<F>, Vec<F>) {
    (
        inverse_vector_point(&point.0, zero_message),
        inverse_vector_point(&point.1, zero_message),
    )
}

pub fn inverse_vector_point<F: PrimeField>(point: &[F], zero_message: &str) -> Vec<F> {
    point
        .iter()
        .map(|challenge| challenge.inverse().expect(zero_message))
        .collect()
}

pub fn sample_nonzero_challenge<F>(trans: &mut Transcript<F>) -> F
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    loop {
        let challenge = trans.gen_challenge();
        if !challenge.is_zero() {
            return challenge;
        }
    }
}

pub fn sample_nonzero_challenges<F>(trans: &mut Transcript<F>, count: usize) -> Vec<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    (0..count)
        .map(|_| sample_nonzero_challenge(trans))
        .collect()
}

pub fn read_nonzero_challenge<F>(trans: &mut Transcript<F>, zero_message: &str) -> F
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let Some(TransElem::Challenge(challenge)) = trans.trans_seq.get(trans.pointer) else {
        panic!("Expected a transcript challenge");
    };
    let challenge = *challenge;
    trans.pointer += 1;
    if challenge.is_zero() {
        panic!("{}", zero_message);
    }
    challenge
}

pub fn read_nonzero_challenges<F>(
    trans: &mut Transcript<F>,
    count: usize,
    zero_message: &str,
) -> Vec<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    (0..count)
        .map(|_| read_nonzero_challenge(trans, zero_message))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;

    #[test]
    fn challenge_reader_rejects_response_tag_and_truncation() {
        let mut trans = Transcript::new(BlsFr::from(1u64));
        trans.push_response(BlsFr::from(2u64));
        trans.reset_pointer();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || read_nonzero_challenge(&mut trans, "zero")
        )).is_err());
        trans.trans_seq.truncate(1);
        trans.reset_pointer();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || read_nonzero_challenge(&mut trans, "zero")
        )).is_err());
    }

    #[test]
    fn test_element_wise_phi() {
        let m = 2;
        let n = 2;
        let mut input: DenseMatCM<MyInt, BlsFr> = DenseMatCM::new(m, n);

        let test_data = vec![
            vec![127, -128], // Using MyInt (i32) values
            vec![0, -1],
        ];
        input.data = test_data.clone();

        let result = element_wise_phi(&input);

        assert_eq!(result.shape, (m, n));

        for j in 0..n {
            for i in 0..m {
                let expected =
                    table_builder::phi(test_data[j][i], std::mem::size_of::<MyShortInt>() * 8);
                assert_eq!(result.data[j][i], expected);
            }
        }
    }
}
