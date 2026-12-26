//! Regular sparse matrix MLE opening reduction.
//!
//! This module wraps the LogUp lookup reduction for matrices with a fixed
//! number of non-zero entries in every column. It does not commit matrices and
//! does not build proof-of-proof artifacts.

use std::sync::atomic::{AtomicU64, Ordering};

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use atomic_proof::atomic_protocol::{EvalWithPointMat, EvalWithPointVec};
use atomic_proof::protocols::HadamardMat;
use fsproof::Transcript;
use mat::utils::matdef::DenseMatFieldCM;
use mat::utils::xi;
use rayon::prelude::*;

use crate::protocols::logup::{LogUp, LogUpReduction, LogUpWitness};
use crate::utils::matop::{log_len, padded_dim};

#[derive(Debug, Clone)]
pub struct RegularSparseMatrix<F: PrimeField> {
    pub n: usize,
    pub m: usize,
    pub e: usize,
    pub values: DenseMatFieldCM<F>,
    pub row_indices: DenseMatFieldCM<F>,
    pub row_indices_usize: Vec<Vec<usize>>,
    pub multiplicities: Vec<F>,
}

#[derive(Debug, Clone)]
pub struct SparseReductionResult<F: PrimeField> {
    pub ok: bool,
    pub logup_z: F,
    pub target_values: EvalWithPointMat<F>,
    pub target_indices: EvalWithPointMat<F>,
    pub target_inverse: EvalWithPointMat<F>,
    pub table_values: EvalWithPointVec<F>,
    pub table_multiplicities: EvalWithPointVec<F>,
    pub table_inverse: EvalWithPointVec<F>,
    pub e: EvalWithPointMat<F>,
    pub sparse_lookup_values: EvalWithPointMat<F>,
    pub auxiliary_witness: Option<SparseAuxiliaryWitness<F>>,
}

#[derive(Debug, Clone)]
pub struct SparseAuxiliaryWitness<F: PrimeField> {
    pub lookup_values: DenseMatFieldCM<F>,
    pub target_inverse: DenseMatFieldCM<F>,
    pub table_inverse: Vec<F>,
}

/// State produced by the sparse commit phase after LogUp samples `z`. It holds
/// the `L`/`P`/`q` witnesses that make up this matrix's `S_j` sub-blocks, so the
/// caller can build and commit `Enc(S_j)` before running the post-commit
/// reduction phase.
#[derive(Debug, Clone)]
pub struct SparseCommit<F: PrimeField> {
    logup: LogUp<F>,
    witness: LogUpWitness<F>,
    col_point: Vec<F>,
    v: F,
}

impl<F: PrimeField> SparseCommit<F> {
    /// `L` — the looked-up values block.
    pub fn lookup_values(&self) -> &DenseMatFieldCM<F> {
        &self.logup.protocol_input.target_values
    }
    /// `P` — the target-inverse block.
    pub fn target_inverse(&self) -> &DenseMatFieldCM<F> {
        &self.witness.target_inverse
    }
    /// `q` — the table-inverse block.
    pub fn table_inverse(&self) -> &[F] {
        &self.witness.table_inverse
    }
    /// The LogUp challenge `z`.
    pub fn z(&self) -> F {
        self.witness.z
    }
}

impl<F: PrimeField + Send + Sync> RegularSparseMatrix<F> {
    pub fn new(
        n: usize,
        values_by_column: Vec<Vec<F>>,
        row_indices_by_column: Vec<Vec<usize>>,
    ) -> Self {
        validate_sparse_shape(n, &values_by_column, &row_indices_by_column);

        let m = values_by_column.len();
        let e = values_by_column[0].len();
        let row_indices = DenseMatFieldCM::from_data(
            row_indices_by_column
                .par_iter()
                .map(|col| col.par_iter().map(|idx| F::from(*idx as u64)).collect())
                .collect(),
        );
        let multiplicities = build_multiplicities_parallel(n, &row_indices_by_column);

        Self {
            n,
            m,
            e,
            values: DenseMatFieldCM::from_data(values_by_column),
            row_indices,
            row_indices_usize: row_indices_by_column,
            multiplicities,
        }
    }

    pub fn direct_opening_value(&self, left_values: &[F], right_values: &[F]) -> F {
        if left_values.len() != self.n {
            panic!("Sparse opening left vector length does not match matrix row count");
        }
        if right_values.len() != self.m {
            panic!("Sparse opening right vector length does not match matrix column count");
        }

        self.values
            .data
            .par_iter()
            .zip(self.row_indices_usize.par_iter())
            .zip(right_values.par_iter())
            .map(|((value_col, index_col), right_value)| {
                value_col
                    .iter()
                    .zip(index_col.iter())
                    .map(|(value, row)| left_values[*row] * *value * *right_value)
                    .sum::<F>()
            })
            .sum()
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.m)
    }

    pub fn degree(&self) -> usize {
        self.e
    }

    pub fn nnz(&self) -> usize {
        self.m * self.e
    }

    pub fn left_proj_vec(&self, left_values: &[F]) -> Vec<F> {
        if left_values.len() != self.n {
            panic!("Sparse left projection vector length does not match matrix row count");
        }

        self.values
            .data
            .par_iter()
            .zip(self.row_indices_usize.par_iter())
            .map(|(value_col, index_col)| {
                value_col
                    .iter()
                    .zip(index_col.iter())
                    .map(|(value, row)| left_values[*row] * *value)
                    .sum()
            })
            .collect()
    }

    pub fn right_proj_vec(&self, right_values: &[F]) -> Vec<F> {
        if right_values.len() != self.m {
            panic!("Sparse right projection vector length does not match matrix column count");
        }

        let chunk_size = self.m.div_ceil(rayon::current_num_threads().max(1)).max(1);
        let mut partials = self
            .values
            .data
            .par_chunks(chunk_size)
            .zip(self.row_indices_usize.par_chunks(chunk_size))
            .zip(right_values.par_chunks(chunk_size))
            .map(|((value_cols, index_cols), right_chunk)| {
                let mut partial = vec![F::zero(); self.n];
                for ((value_col, index_col), right_value) in value_cols
                    .iter()
                    .zip(index_cols.iter())
                    .zip(right_chunk.iter())
                {
                    for (value, row) in value_col.iter().zip(index_col.iter()) {
                        partial[*row] += *value * *right_value;
                    }
                }
                partial
            })
            .collect::<Vec<_>>();

        if partials.is_empty() {
            return vec![F::zero(); self.n];
        }
        if partials.len() == 1 {
            return partials.pop().unwrap();
        }

        let mut result = vec![F::zero(); self.n];
        result.par_iter_mut().enumerate().for_each(|(row, value)| {
            *value = partials.iter().map(|partial| partial[row]).sum();
        });
        result
    }

    pub fn right_proj_vec_serial(&self, right_values: &[F]) -> Vec<F> {
        if right_values.len() != self.m {
            panic!("Sparse right projection vector length does not match matrix column count");
        }

        let mut result = vec![F::zero(); self.n];
        for ((value_col, index_col), right_value) in self
            .values
            .data
            .iter()
            .zip(self.row_indices_usize.iter())
            .zip(right_values.iter())
        {
            for (value, row) in value_col.iter().zip(index_col.iter()) {
                result[*row] += *value * *right_value;
            }
        }
        result
    }

    pub fn proj_left_vec(&self, left_values: &[F]) -> Vec<F> {
        self.left_proj_vec(left_values)
    }

    pub fn proj_right_vec(&self, right_values: &[F]) -> Vec<F> {
        self.right_proj_vec(right_values)
    }

    #[cfg(test)]
    pub fn to_dense(&self) -> DenseMatFieldCM<F> {
        let data = self
            .values
            .data
            .par_iter()
            .zip(self.row_indices_usize.par_iter())
            .map(|(value_col, index_col)| {
                let mut dense_col = vec![F::zero(); self.n];
                for (value, row) in value_col.iter().zip(index_col.iter()) {
                    dense_col[*row] = *value;
                }
                dense_col
            })
            .collect();
        DenseMatFieldCM::from_data(data)
    }
}

impl<F> RegularSparseMatrix<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    /// Commit phase (prover): compute the `L`/`P`/`q` witnesses and sample `z`.
    /// Pushes only the `z` challenge; the caller must build and commit `Enc(S_j)`
    /// before calling [`reduce_phase_prover`].
    pub fn commit_phase_prover(
        &self,
        trans: &mut Transcript<F>,
        v: F,
        point: Vec<F>,
    ) -> SparseCommit<F> {
        if self.values.shape != (self.e, self.m) {
            panic!("Sparse non-zero value matrix shape does not match the sparse shape");
        }
        if self.row_indices.shape != (self.e, self.m) {
            panic!("Sparse non-zero index matrix shape does not match the sparse shape");
        }

        let (row_point, col_point) = split_sparse_point(point, self.n, self.m);
        let table_values = xi::xi_from_challenges(&row_point);
        let lookup_values =
            lookup_values_from_usize_indices(&table_values, &self.row_indices_usize);
        let multiplicities = self.multiplicities.clone();

        let mut logup = LogUp::new();
        logup.set_input(lookup_values, table_values, multiplicities);
        let witness = logup.commit_phase_prover(&self.row_indices, trans);

        SparseCommit {
            logup,
            witness,
            col_point,
            v,
        }
    }

    /// Reduce phase (prover): run the lookup-equation reduction using the
    /// commit-phase witnesses. All reduction challenges are drawn here, so
    /// `Enc(S_j)` must already be committed. Set `retain_auxiliary_witness` only
    /// when the caller still needs to materialize `S_j` after this phase.
    pub fn reduce_phase_prover(
        &self,
        commit: SparseCommit<F>,
        trans: &mut Transcript<F>,
        retain_auxiliary_witness: bool,
    ) -> SparseReductionResult<F> {
        let SparseCommit {
            mut logup,
            witness,
            col_point,
            v,
        } = commit;

        let mut logup_reduction = logup.reduce_phase_prover(&self.row_indices, witness, trans);
        if !retain_auxiliary_witness {
            logup_reduction.target_inverse_witness = None;
            logup_reduction.table_inverse_witness = None;
        }

        let lookup_values = logup.take_target_values();
        let padded_shape = (padded_dim(self.e), padded_dim(self.m));

        let hadamard = HadamardMat::new(
            v,
            (vec![F::one(); log_len(self.e)], col_point),
            padded_shape,
            self.values.shape,
            lookup_values.shape,
        );
        let hadamard_reduction =
            hadamard.reduce_prover_with_refs(&self.values, &lookup_values, trans);

        let auxiliary_witness = if retain_auxiliary_witness {
            Some(SparseAuxiliaryWitness {
                lookup_values,
                target_inverse: logup_reduction
                    .target_inverse_witness
                    .take()
                    .expect("LogUp prover must return target inverse witness"),
                table_inverse: logup_reduction
                    .table_inverse_witness
                    .take()
                    .expect("LogUp prover must return table inverse witness"),
            })
        } else {
            drop(lookup_values);
            None
        };

        build_sparse_reduction_result(
            logup_reduction.ok && hadamard_reduction.ok,
            logup_reduction,
            hadamard_reduction.a.value,
            hadamard_reduction.a.point,
            hadamard_reduction.b.value,
            hadamard_reduction.b.point,
            auxiliary_witness,
        )
    }

    pub fn reduce_prover(
        &self,
        trans: &mut Transcript<F>,
        v: F,
        point: Vec<F>,
    ) -> SparseReductionResult<F> {
        let commit = self.commit_phase_prover(trans, v, point);
        self.reduce_phase_prover(commit, trans, true)
    }

    /// Commit phase (verifier): read the `z` challenge.
    pub fn commit_phase_verify(&self, trans: &mut Transcript<F>) -> F {
        LogUp::<F>::commit_phase_verify(trans)
    }

    /// Reduce phase (verifier): replay the lookup-equation reduction given `z`.
    pub fn reduce_phase_verify(
        &self,
        trans: &mut Transcript<F>,
        v: F,
        point: Vec<F>,
        z: F,
    ) -> SparseReductionResult<F> {
        let (_, col_point) = split_sparse_point(point, self.n, self.m);
        let padded_shape = (padded_dim(self.e), padded_dim(self.m));

        let mut logup = LogUp::new();
        let logup_reduction = logup.reduce_phase_verify((self.e, self.m), self.n, z, trans);

        let hadamard = HadamardMat::new(
            v,
            (vec![F::one(); log_len(self.e)], col_point),
            padded_shape,
            (self.e, self.m),
            (self.e, self.m),
        );
        let hadamard_reduction = hadamard.verify_as_subprotocol(trans);

        build_sparse_reduction_result(
            logup_reduction.ok && hadamard_reduction.ok,
            logup_reduction,
            hadamard_reduction.a.value,
            hadamard_reduction.a.point,
            hadamard_reduction.b.value,
            hadamard_reduction.b.point,
            None,
        )
    }

    pub fn verify_as_subprotocol(
        &self,
        trans: &mut Transcript<F>,
        v: F,
        point: Vec<F>,
    ) -> SparseReductionResult<F> {
        let z = self.commit_phase_verify(trans);
        self.reduce_phase_verify(trans, v, point, z)
    }
}

fn build_sparse_reduction_result<F: PrimeField>(
    ok: bool,
    logup_reduction: LogUpReduction<F>,
    e_value: F,
    e_point: (Vec<F>, Vec<F>),
    sparse_lookup_value: F,
    sparse_lookup_point: (Vec<F>, Vec<F>),
    auxiliary_witness: Option<SparseAuxiliaryWitness<F>>,
) -> SparseReductionResult<F> {
    let sparse_lookup_values = EvalWithPointMat {
        value: sparse_lookup_value,
        point: sparse_lookup_point,
    };

    SparseReductionResult {
        ok,
        logup_z: logup_reduction.z,
        target_values: logup_reduction.target_values,
        target_indices: logup_reduction.target_indices,
        target_inverse: logup_reduction.target_inverse,
        table_values: logup_reduction.table_values,
        table_multiplicities: logup_reduction.table_multiplicities,
        table_inverse: logup_reduction.table_inverse,
        e: EvalWithPointMat {
            value: e_value,
            point: e_point,
        },
        sparse_lookup_values,
        auxiliary_witness,
    }
}

fn split_sparse_point<F: PrimeField>(point: Vec<F>, n: usize, m: usize) -> (Vec<F>, Vec<F>) {
    let row_log = log_len(n);
    let col_log = log_len(m);
    if point.len() != row_log + col_log {
        panic!("Sparse opening point length does not match the matrix shape");
    }

    (point[..row_log].to_vec(), point[row_log..].to_vec())
}

fn lookup_values_from_usize_indices<F>(
    table_values: &[F],
    row_indices: &[Vec<usize>],
) -> DenseMatFieldCM<F>
where
    F: PrimeField + Send + Sync,
{
    DenseMatFieldCM::from_data(
        row_indices
            .par_iter()
            .map(|col| col.iter().map(|row| table_values[*row]).collect())
            .collect(),
    )
}

#[cfg(test)]
fn lookup_values_from_indices<F: PrimeField + Send + Sync>(
    table_values: &[F],
    row_indices: &[Vec<usize>],
) -> DenseMatFieldCM<F> {
    lookup_values_from_usize_indices(table_values, row_indices)
}

fn build_multiplicities_parallel<F: PrimeField + Send + Sync>(
    n: usize,
    row_indices_by_column: &[Vec<usize>],
) -> Vec<F> {
    if row_indices_by_column.is_empty() {
        return vec![F::zero(); n];
    }

    let counts = (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
    row_indices_by_column.par_iter().for_each(|col| {
        for row in col {
            counts[*row].fetch_add(1, Ordering::Relaxed);
        }
    });

    counts
        .par_iter()
        .map(|count| F::from(count.load(Ordering::Relaxed)))
        .collect()
}

fn validate_sparse_shape<F: PrimeField + Sync>(
    n: usize,
    values_by_column: &[Vec<F>],
    row_indices_by_column: &[Vec<usize>],
) {
    if n == 0 || !n.is_power_of_two() {
        panic!("RegularSparseMatrix row count must be a non-zero power of two");
    }
    if values_by_column.is_empty() || row_indices_by_column.is_empty() {
        panic!("RegularSparseMatrix must have at least one column");
    }
    if values_by_column.len() != row_indices_by_column.len() {
        panic!("RegularSparseMatrix value and index column counts differ");
    }

    let e = values_by_column[0].len();
    if e == 0 {
        panic!("RegularSparseMatrix must have at least one non-zero entry per column");
    }
    values_by_column
        .par_iter()
        .zip(row_indices_by_column.par_iter())
        .for_each(|(values, indices)| {
            if values.len() != e || indices.len() != e {
                panic!("RegularSparseMatrix is not regular");
            }
            if indices.par_iter().any(|row| *row >= n) {
                panic!("RegularSparseMatrix row index out of range");
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::matop::vector_mle_eval;
    use ark_bls12_381::Fr;
    use ark_ff::Field;

    fn fr(value: u64) -> Fr {
        Fr::from(value)
    }

    #[test]
    fn test_regular_sparse_projection_methods() {
        let values = vec![vec![fr(2), fr(3)], vec![fr(5), fr(7)], vec![fr(11), fr(13)]];
        let row_indices = vec![vec![0, 2], vec![1, 3], vec![0, 3]];
        let sparse = RegularSparseMatrix::new(4, values, row_indices);

        let left = vec![fr(17), fr(19), fr(23), fr(29)];
        let right = vec![fr(31), fr(37), fr(41)];

        assert_eq!(sparse.shape(), (4, 3));
        assert_eq!(sparse.degree(), 2);
        assert_eq!(sparse.nnz(), 6);
        assert_eq!(
            sparse.left_proj_vec(&left),
            vec![
                fr(17) * fr(2) + fr(23) * fr(3),
                fr(19) * fr(5) + fr(29) * fr(7),
                fr(17) * fr(11) + fr(29) * fr(13),
            ]
        );
        assert_eq!(
            sparse.right_proj_vec(&right),
            vec![
                fr(2) * fr(31) + fr(11) * fr(41),
                fr(5) * fr(37),
                fr(3) * fr(31),
                fr(7) * fr(37) + fr(13) * fr(41),
            ]
        );
        assert_eq!(sparse.proj_left_vec(&left), sparse.left_proj_vec(&left));
        assert_eq!(sparse.proj_right_vec(&right), sparse.right_proj_vec(&right));
    }

    #[test]
    fn test_regular_sparse_opening_reduction() {
        let values = vec![
            vec![fr(2), fr(5)],
            vec![fr(3), fr(7)],
            vec![fr(11), fr(13)],
            vec![fr(17), fr(19)],
        ];
        let row_indices = vec![vec![0, 2], vec![1, 3], vec![0, 1], vec![2, 3]];
        let sparse = RegularSparseMatrix::new(4, values, row_indices);
        let point = vec![fr(23), fr(29), fr(41), fr(43)];
        let (left_values, right_values) = opening_vectors_from_point(&sparse, &point);
        let dense_value = sparse.direct_opening_value(&left_values, &right_values);

        let mut trans = Transcript::new(fr(17));
        let prover_reduction = sparse.reduce_prover(&mut trans, dense_value, point.clone());
        assert!(prover_reduction.ok);

        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction =
            sparse.verify_as_subprotocol(&mut verifier_trans, dense_value, point.clone());
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
        assert_sparse_claims(
            &sparse,
            &point,
            trans.get_at_position(1),
            &verifier_reduction,
        );
    }

    #[test]
    fn test_regular_sparse_opening_from_generated_table() {
        let dense_sparse_cols = vec![
            vec![fr(2), fr(0), fr(5), fr(0), fr(0), fr(7), fr(0), fr(0)],
            vec![fr(0), fr(11), fr(0), fr(13), fr(0), fr(0), fr(17), fr(0)],
            vec![fr(19), fr(0), fr(0), fr(0), fr(23), fr(0), fr(0), fr(29)],
            vec![fr(0), fr(31), fr(37), fr(0), fr(0), fr(41), fr(0), fr(0)],
        ];
        let dense_sparse = DenseMatFieldCM::from_data(dense_sparse_cols.clone());
        let (values_table, row_index_table) = regular_table_from_dense(&dense_sparse, 3);

        let sparse = RegularSparseMatrix::new(8, values_table.clone(), row_index_table.clone());
        assert_eq!(sparse.values.data, values_table);
        assert_eq!(sparse.row_indices_usize, row_index_table);
        assert_eq!(sparse.to_dense(), dense_sparse);
        assert_eq!(
            sparse.multiplicities,
            vec![fr(2), fr(2), fr(2), fr(1), fr(1), fr(2), fr(1), fr(1)]
        );

        let point = vec![fr(43), fr(47), fr(53), fr(79), fr(83)];
        let (left_values, right_values) = opening_vectors_from_point(&sparse, &point);
        let lookup_values = lookup_values_from_indices(&left_values, &sparse.row_indices_usize);
        lookup_values
            .data
            .par_iter()
            .zip(sparse.row_indices_usize.par_iter())
            .for_each(|(lookup_col, index_col)| {
                lookup_col
                    .iter()
                    .zip(index_col.iter())
                    .for_each(|(lookup_value, row)| {
                        assert_eq!(*lookup_value, left_values[*row]);
                    });
            });

        let dense_value = sparse.direct_opening_value(&left_values, &right_values);
        assert_eq!(
            dense_value,
            dense_bilinear_value(&dense_sparse, &left_values, &right_values)
        );
        let mut trans = Transcript::new(fr(101));
        let prover_reduction = sparse.reduce_prover(&mut trans, dense_value, point.clone());
        assert!(prover_reduction.ok);

        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction =
            sparse.verify_as_subprotocol(&mut verifier_trans, dense_value, point.clone());
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
        assert_sparse_claims(
            &sparse,
            &point,
            trans.get_at_position(1),
            &verifier_reduction,
        );
    }

    fn opening_vectors_from_point(
        sparse: &RegularSparseMatrix<Fr>,
        point: &[Fr],
    ) -> (Vec<Fr>, Vec<Fr>) {
        let row_log = log_len(sparse.n);
        let col_log = log_len(sparse.m);
        assert_eq!(point.len(), row_log + col_log);

        (
            xi::xi_prefix_from_challenges(&point[..row_log], sparse.n),
            xi::xi_prefix_from_challenges(&point[row_log..], sparse.m),
        )
    }

    fn assert_sparse_claims(
        sparse: &RegularSparseMatrix<Fr>,
        point: &[Fr],
        z: Fr,
        reduction: &SparseReductionResult<Fr>,
    ) {
        let (left_values, _) = opening_vectors_from_point(sparse, point);
        let lookup_values = lookup_values_from_indices(&left_values, &sparse.row_indices_usize);
        let z_square = z * z;
        let target_inverse = DenseMatFieldCM::from_data(
            lookup_values
                .data
                .par_iter()
                .zip(sparse.row_indices.data.par_iter())
                .map(|(value_col, index_col)| {
                    value_col
                        .iter()
                        .zip(index_col.iter())
                        .map(|(value, index)| {
                            (fr(1) - z * *value - z_square * *index).inverse().unwrap()
                        })
                        .collect()
                })
                .collect(),
        );
        let table_inverse = left_values
            .par_iter()
            .enumerate()
            .map(|(idx, value)| {
                (fr(1) - z * *value - z_square * Fr::from(idx as u64))
                    .inverse()
                    .unwrap()
            })
            .collect::<Vec<_>>();

        assert_eq!(
            reduction.e.value,
            sparse
                .values
                .proj_lr_challenges(&reduction.e.point.0, &reduction.e.point.1)
        );
        assert_eq!(
            reduction.sparse_lookup_values.value,
            lookup_values.proj_lr_challenges(
                &reduction.sparse_lookup_values.point.0,
                &reduction.sparse_lookup_values.point.1,
            )
        );
        assert_eq!(
            reduction.target_values.value,
            lookup_values.proj_lr_challenges(
                &reduction.target_values.point.0,
                &reduction.target_values.point.1,
            )
        );
        assert_eq!(
            reduction.target_indices.value,
            sparse.row_indices.proj_lr_challenges(
                &reduction.target_indices.point.0,
                &reduction.target_indices.point.1,
            )
        );
        assert_eq!(
            reduction.target_inverse.value,
            target_inverse.proj_lr_challenges(
                &reduction.target_inverse.point.0,
                &reduction.target_inverse.point.1,
            )
        );
        assert_eq!(
            reduction.table_values.value,
            vector_mle_eval(&left_values, &reduction.table_values.point)
        );
        assert_eq!(
            reduction.table_inverse.value,
            vector_mle_eval(&table_inverse, &reduction.table_inverse.point)
        );
        assert_eq!(
            reduction.table_multiplicities.value,
            vector_mle_eval(
                &sparse.multiplicities,
                &reduction.table_multiplicities.point,
            )
        );
    }

    fn regular_table_from_dense(
        dense: &DenseMatFieldCM<Fr>,
        expected_nonzeros_per_col: usize,
    ) -> (Vec<Vec<Fr>>, Vec<Vec<usize>>) {
        (0..dense.shape.1)
            .into_par_iter()
            .map(|col| {
                let mut values = Vec::new();
                let mut indices = Vec::new();
                for row in 0..dense.shape.0 {
                    let value = dense.data[col][row];
                    if value != fr(0) {
                        values.push(value);
                        indices.push(row);
                    }
                }
                assert_eq!(values.len(), expected_nonzeros_per_col);
                (values, indices)
            })
            .unzip()
    }

    fn dense_bilinear_value(
        dense: &DenseMatFieldCM<Fr>,
        left_values: &[Fr],
        right_values: &[Fr],
    ) -> Fr {
        dense
            .data
            .par_iter()
            .zip(right_values.par_iter())
            .map(|(col, right_value)| {
                col.iter()
                    .zip(left_values.iter())
                    .map(|(value, left_value)| *left_value * *value * *right_value)
                    .sum::<Fr>()
            })
            .sum()
    }
}
