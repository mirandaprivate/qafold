//! Recursive code-switching reduction for Brakefold.

use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, Path, TwoToOneParam},
    sponge::Absorb,
};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::collections::BTreeMap;
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use atomic_proof::{
    atomic_protocol::{BinaryVecReduction, EvalWithPointVec},
    LiteBullet,
};
use fsproof::helper_trans::{TransElem, Transcript};
use mat::{utils::linear, xi};
use poly_commit::{
    linear_codes::{encode_foldable_circle_rs, foldable_circle_rs_transpose},
    Error,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

use crate::{
    code::{BrakedownCode, BrakedownPP},
    pc::{
        encode_foldable_rs_matrix_without_witness, encode_matrix_at_level_without_witness,
        encoded_row, validate_encoded_entries, BrakefoldCommitment, BrakefoldCommitmentCache,
    },
    utils::{mle_eval_from_point, xi_prefix_inner_product, SelectMat},
};

/// Exclusive upper bound for the final RS message length.
const SWITCHFOLD_RS_BASE_MESSAGE_LIMIT: usize = 1 << 16;

#[cfg(feature = "parallel")]
// Small verifier batches are faster and more stable serially; Rayon overhead
// can dominate and make benchmark verifier timings non-monotone.
const DEFAULT_VERIFIER_PARALLEL_QUERY_THRESHOLD: usize = 1usize << 13;

#[cfg(feature = "parallel")]
fn verifier_parallel_queries_enabled(len: usize) -> bool {
    let threshold = std::env::var("BRAKEFOLD_VERIFIER_PARALLEL_QUERY_THRESHOLD")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_VERIFIER_PARALLEL_QUERY_THRESHOLD);
    len >= threshold
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeneratorMatrixClaim<F: PrimeField> {
    pub level: usize,
    pub value: F,
    pub point: (Vec<F>, Vec<F>),
}

#[derive(Clone, Debug)]
pub struct RecursiveRowQuery<F: PrimeField, C: Config> {
    pub row: Vec<F>,
    pub path: Path<C>,
}

#[derive(Clone, Debug)]
pub struct RecursiveRoundReduction<F: PrimeField, C: Config> {
    pub level: usize,
    pub n_rows: usize,
    pub n_cols: usize,
    pub n_ext_rows: usize,
    pub root: C::InnerDigest,
    pub value: F,
    pub folded_value: F,
    pub folded_point: Vec<F>,
    pub sampled_rows: Vec<usize>,
    pub sampled_values: Vec<F>,
    pub queried_rows: Vec<RecursiveRowQuery<F, C>>,
    pub selection_left_point: Vec<F>,
    pub generator_claim: GeneratorMatrixClaim<F>,
}

#[derive(Clone, Debug)]
pub struct RecursiveReduction<F: PrimeField, C: Config> {
    pub initial_value: F,
    pub initial_point: Vec<F>,
    pub rounds: Vec<RecursiveRoundReduction<F, C>>,
    pub base_vector: Vec<F>,
    pub base_value: F,
    pub base_point: Vec<F>,
}

pub(crate) enum ProverInput<'a, F: PrimeField> {
    BorrowedWitness(&'a [F]),
    OwnedWitness(Vec<F>),
    InitialFold(Vec<F>),
}

pub(crate) enum InitialCommitment<'a, F: PrimeField, C: Config, H: CRHScheme> {
    Borrowed(
        &'a BrakefoldCommitment<C>,
        &'a BrakefoldCommitmentCache<F, C, H>,
    ),
    Owned(
        &'a BrakefoldCommitment<C>,
        BrakefoldCommitmentCache<F, C, H>,
    ),
}

enum RoundCache<'a, F: PrimeField, C: Config, H: CRHScheme> {
    Borrowed(&'a BrakefoldCommitmentCache<F, C, H>),
    Owned(BrakefoldCommitmentCache<F, C, H>),
}

enum RoundTree<'a, C: Config> {
    Borrowed(&'a MerkleTree<C>),
    Owned(MerkleTree<C>),
}

impl<'a, F: PrimeField, C: Config, H: CRHScheme> RoundCache<'a, F, C, H> {
    /// Returns a shared reference to the wrapped value.
    fn as_ref(&self) -> &BrakefoldCommitmentCache<F, C, H> {
        match self {
            Self::Borrowed(cache) => cache,
            Self::Owned(cache) => cache,
        }
    }

    /// Consumes the cache wrapper and returns its column Merkle tree.
    fn into_col_tree(self) -> RoundTree<'a, C> {
        match self {
            Self::Borrowed(cache) => RoundTree::Borrowed(&cache.col_tree),
            Self::Owned(cache) => RoundTree::Owned(cache.into_col_tree()),
        }
    }
}

impl<'a, C: Config> RoundTree<'a, C> {
    /// Returns a shared reference to the wrapped value.
    fn as_ref(&self) -> &MerkleTree<C> {
        match self {
            Self::Borrowed(tree) => tree,
            Self::Owned(tree) => tree,
        }
    }
}

/// Runs the prover-side reduction and returns its remaining claims.
pub fn reduce_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    witness: &[F],
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    reduce_prover_core::<F, C, H>(
        pp,
        ProverInput::BorrowedWitness(witness),
        n_rows,
        n_cols,
        point,
        None,
        transcript,
        true,
        0,
    )
}

/// Runs recursive proving while consuming an owned commitment cache.
pub(crate) fn reduce_prover_compact<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    input: ProverInput<'_, F>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    initial_commitment: Option<InitialCommitment<'_, F, C, H>>,
    transcript: &mut Transcript<F>,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    reduce_prover_core::<F, C, H>(
        pp,
        input,
        n_rows,
        n_cols,
        point,
        initial_commitment,
        transcript,
        false,
        0,
    )
}

/// Runs a recursive opening whose source code at every round is foldable
/// rate-1/2 Circle-RS.
pub(crate) fn reduce_rs_prover_compact<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    input: ProverInput<'_, F>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    initial_commitment: InitialCommitment<'_, F, C, H>,
    transcript: &mut Transcript<F>,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    reduce_prover_core::<F, C, H>(
        pp,
        input,
        n_rows,
        n_cols,
        point,
        Some(initial_commitment),
        transcript,
        false,
        1,
    )
}

/// Executes the shared recursive prover reduction over the supplied witness view.
fn reduce_prover_core<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    input: ProverInput<'_, F>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    initial_commitment: Option<InitialCommitment<'_, F, C, H>>,
    transcript: &mut Transcript<F>,
    keep_round_work_vectors: bool,
    start_level: usize,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let total_start = Instant::now();
    let expected_entries = n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
    let (mut entries, initial_folded_override, entry_log) = match input {
        ProverInput::BorrowedWitness(witness) => {
            if witness.len() != expected_entries {
                return Err(Error::EncodingError);
            }
            let start = Instant::now();
            let entries = witness.to_vec();
            let elapsed = start.elapsed().as_secs_f64();
            (
                entries,
                None,
                Some(("  clone witness into recursive entries", elapsed)),
            )
        }
        ProverInput::OwnedWitness(entries) => {
            if entries.len() != expected_entries {
                return Err(Error::EncodingError);
            }
            (entries, None, None)
        }
        ProverInput::InitialFold(initial_folded) => {
            if initial_folded.len() != n_rows {
                return Err(Error::EncodingError);
            }
            (Vec::new(), Some(initial_folded), None)
        }
    };
    println!("Recursive prover internal timings");

    let mut start = Instant::now();
    if !n_cols.is_power_of_two() || !n_rows.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let col_log = n_cols.ilog2() as usize;
    let row_log = n_rows.ilog2() as usize;
    if point.len() != col_log + row_log {
        return Err(Error::MismatchedNumVars {
            poly_nv: col_log + row_log,
            point_nv: point.len(),
        });
    }
    let col_weights = xi::xi_from_challenges(&point[..col_log]);
    let row_weights = xi::xi_from_challenges(&point[col_log..]);
    println!("  initial weights: {:.6} s", start.elapsed().as_secs_f64());
    start = Instant::now();
    let initial_folded = if let Some(initial_folded) = initial_folded_override {
        println!("  initial fold columns: {:.6} s", 0.0);
        initial_folded
    } else {
        let initial_folded = column_major_col_mul(&entries, n_rows, n_cols, &col_weights);
        println!(
            "  initial fold columns: {:.6} s",
            start.elapsed().as_secs_f64()
        );
        initial_folded
    };
    start = Instant::now();
    let initial_value = linear::inner_product_slice(&row_weights, &initial_folded);
    transcript.push_response(initial_value);
    for value in point {
        transcript.push_response(*value);
    }
    println!(
        "  initial value and transcript: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    if let Some((label, seconds)) = entry_log {
        println!("{label}: {seconds:.6} s");
    }
    let mut first_precomputed_fold = Some((col_weights, initial_folded, initial_value));
    let (relative_base_level, base_rows) = if start_level == 0 {
        switchfold_base_level(pp, n_cols)?
    } else {
        select_rs_base_level(n_rows, n_cols)?
    };
    let base_level = start_level
        .checked_add(relative_base_level)
        .ok_or(Error::InvalidNumberOfVariables)?;
    println!(
        "  initial shape: rows={}, cols={}, start_level={}, rounds={}, base_rows={}",
        n_rows,
        n_cols,
        start_level,
        relative_base_level + 1,
        base_rows
    );
    let mut current_level = start_level;
    let mut current_rows = n_rows;
    let current_cols = n_cols;
    let mut current_point = point.to_vec();
    let mut rounds = Vec::with_capacity(relative_base_level + 1);
    let mut initial_round = initial_commitment.map(|commitment| match commitment {
        InitialCommitment::Borrowed(commitment, cache) => {
            (commitment.root.clone(), RoundCache::Borrowed(cache))
        }
        InitialCommitment::Owned(commitment, cache) => {
            (commitment.root.clone(), RoundCache::Owned(cache))
        }
    });

    while current_level <= base_level {
        let (commitment_root, round_cache) = match initial_round.take() {
            Some(round) => round,
            None => {
                let encoded = if current_level == 0 {
                    encode_matrix_at_level_without_witness::<F, C, H>(
                        pp,
                        0,
                        &entries,
                        current_rows,
                        current_cols,
                    )?
                } else {
                    encode_foldable_rs_matrix_without_witness::<F, C, H>(
                        pp,
                        &entries,
                        current_rows,
                        current_cols,
                    )?
                };
                (encoded.commitment.root, RoundCache::Owned(encoded.cache))
            }
        };
        let (mut round, folded_vector) = reduce_round_prover::<F, C, H>(
            pp,
            current_level,
            commitment_root,
            round_cache,
            entries,
            current_rows,
            current_cols,
            &current_point,
            first_precomputed_fold.take(),
            transcript,
        )?;
        entries = folded_vector;
        if entries.len() % current_cols != 0 {
            return Err(Error::EncodingError);
        }
        current_rows = entries.len() / current_cols;
        current_level += 1;
        current_point = round.folded_point.clone();
        if !keep_round_work_vectors {
            round.sampled_rows = Vec::new();
            round.sampled_values = Vec::new();
        }
        rounds.push(round);
    }
    if entries.len() != base_rows {
        return Err(Error::EncodingError);
    }

    start = Instant::now();
    let base_point = current_point;
    if !entries.len().is_power_of_two() || base_point.len() != entries.len().ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }
    let base_weights = xi::xi_from_challenges(&base_point);
    let base_value = linear::inner_product_slice(&entries, &base_weights);
    for value in &entries {
        transcript.push_response(*value);
    }
    println!("  base check: {:.6} s", start.elapsed().as_secs_f64());
    println!(
        "  total inside recursive reduce_prover: {:.6} s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(RecursiveReduction {
        initial_value,
        initial_point: point.to_vec(),
        rounds,
        base_vector: entries,
        base_value,
        base_point,
    })
}

/// Evaluates a recursive generator-matrix claim from public parameters.
pub fn evaluate_generator_claim<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: &GeneratorMatrixClaim<F>,
) -> Result<F, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let right = xi::xi_from_challenges(&claim.point.1);
    let projected = if claim.level == 0 {
        BrakedownCode::<F, C, H>::gen_mat_right_proj_vec_from_level(&right, pp, 0)?
    } else {
        encode_foldable_circle_rs(&right)?
    };
    let left_len = (1usize)
        .checked_shl(claim.point.0.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if left_len != projected.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    mle_eval_from_point(&projected, &claim.point.0).ok_or(Error::InvalidNumberOfVariables)
}

#[cfg(any())]
mod legacy_circle_rs_generator_reduction {
    use super::*;
    use atomic_proof::{atomic_protocol::EvalWithPointMat, HadamardMat, MatAdd};
    use mat::utils::matdef::DenseMatFieldCM;
    use poly_commit::linear_codes::{circle_root_of_unity, CirclePoint};

    /// Proves one generator-MLE claim for the rate-1/2 foldable Circle-RS code.
    ///
    /// Each radix-two FFT layer is reduced with matrix addition and Hadamard
    /// protocols. Claims on the child codeword are batched before continuing with
    /// `G_{k/2}`, while fixed twiddle claims are evaluated by a product formula.
    pub(crate) fn prove_foldable_circle_rs_generator_claim<F>(
        claim: &GeneratorMatrixClaim<F>,
        transcript: &mut Transcript<F>,
    ) -> Result<(), Error>
    where
        F: PrimeField
            + UniformRand
            + Absorb
            + CanonicalSerialize
            + CanonicalDeserialize
            + Send
            + Sync,
    {
        validate_foldable_circle_rs_generator_claim_shape(claim)?;
        let mut current = claim.clone();
        while current.point.1.len() > 1 {
            let layer = build_foldable_circle_rs_layer(&current)?;
            let child_right_point = current.point.1[..current.point.1.len() - 1].to_vec();
            let child_right = xi::xi_from_challenges(&child_right_point);
            let child_codeword = encode_foldable_circle_rs(&child_right)?;
            let child_matrix = foldable_circle_rs_codeword_matrix(&child_codeword)?;
            let twiddle_matrices = foldable_circle_rs_twiddle_matrices::<F>(child_matrix.shape.0)?;
            let direct_product = child_matrix.hadamard_prod(&twiddle_matrices.0);
            let swapped_child = swap_two_columns(&child_matrix)?;
            let cross_product = swapped_child.hadamard_prod(&twiddle_matrices.1);
            let twisted = direct_product.mat_add(&cross_product);

            let mut outer_add = MatAdd::new(
                current.value,
                layer.output_point.clone(),
                child_matrix.shape,
                child_matrix.shape,
                child_matrix.shape,
            );
            outer_add.set_input(
                scale_matrix(&child_matrix, layer.direct_scale),
                scale_matrix(&twisted, layer.twisted_scale),
            );
            let outer_reduction = outer_add.reduce_prover(transcript);
            if !outer_reduction.ok {
                return Err(Error::InvalidCommitment);
            }

            let mut child_claims = Vec::with_capacity(3);
            collect_scaled_child_claim(
                &outer_reduction.a,
                layer.direct_scale,
                current.level,
                &child_right_point,
                &mut child_claims,
            )?;
            if layer.twisted_scale == F::zero() {
                if outer_reduction.b.value != F::zero() {
                    return Err(Error::InvalidCommitment);
                }
            } else {
                let twisted_claim = divide_matrix_claim(&outer_reduction.b, layer.twisted_scale)?;
                let mut product_add = MatAdd::new(
                    twisted_claim.value,
                    twisted_claim.point.clone(),
                    child_matrix.shape,
                    child_matrix.shape,
                    child_matrix.shape,
                );
                product_add.set_input(direct_product, cross_product);
                let product_reduction = product_add.reduce_prover(transcript);
                if !product_reduction.ok {
                    return Err(Error::InvalidCommitment);
                }

                let direct_reduction = prove_foldable_circle_rs_hadamard(
                    &product_reduction.a,
                    &child_matrix,
                    twiddle_matrices.0,
                    transcript,
                )?;
                if !verify_foldable_circle_rs_twiddle_claim(&direct_reduction.b, false)? {
                    return Err(Error::InvalidCommitment);
                }
                child_claims.push(matrix_claim_to_generator_claim(
                    &direct_reduction.a,
                    current.level,
                    &child_right_point,
                )?);

                let cross_reduction = prove_foldable_circle_rs_hadamard(
                    &product_reduction.b,
                    &swapped_child,
                    twiddle_matrices.1,
                    transcript,
                )?;
                if !verify_foldable_circle_rs_twiddle_claim(&cross_reduction.b, true)? {
                    return Err(Error::InvalidCommitment);
                }
                child_claims.push(swapped_matrix_claim_to_generator_claim(
                    &cross_reduction.a,
                    current.level,
                    &child_right_point,
                )?);
            }

            let Some(next) = batch_foldable_circle_rs_child_claims_prover(
                &child_claims,
                &child_codeword,
                transcript,
            )?
            else {
                return Ok(());
            };
            current = next;
        }
        verify_foldable_circle_rs_base_claim(&current)
    }

    /// Verifies one logarithmic-depth generator-MLE reduction for Circle-RS.
    pub(crate) fn verify_foldable_circle_rs_generator_claim<F>(
        claim: &GeneratorMatrixClaim<F>,
        transcript: &mut Transcript<F>,
    ) -> Result<bool, Error>
    where
        F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
    {
        validate_foldable_circle_rs_generator_claim_shape(claim)?;
        let mut current = claim.clone();
        while current.point.1.len() > 1 {
            let layer = build_foldable_circle_rs_layer(&current)?;
            let child_right_point = current.point.1[..current.point.1.len() - 1].to_vec();
            let child_rows = 1usize
                .checked_shl(current.point.1.len().saturating_sub(1) as u32)
                .ok_or(Error::InvalidNumberOfVariables)?;
            let shape = (child_rows, 2usize);
            let mut outer_add = MatAdd::new(current.value, layer.output_point, shape, shape, shape);
            let outer_reduction = outer_add.verify_as_subprotocol(transcript);
            if !outer_reduction.ok {
                return Ok(false);
            }

            let mut child_claims = Vec::with_capacity(3);
            collect_scaled_child_claim(
                &outer_reduction.a,
                layer.direct_scale,
                current.level,
                &child_right_point,
                &mut child_claims,
            )?;
            if layer.twisted_scale == F::zero() {
                if outer_reduction.b.value != F::zero() {
                    return Ok(false);
                }
            } else {
                let twisted_claim = divide_matrix_claim(&outer_reduction.b, layer.twisted_scale)?;
                let mut product_add = MatAdd::new(
                    twisted_claim.value,
                    twisted_claim.point,
                    shape,
                    shape,
                    shape,
                );
                let product_reduction = product_add.verify_as_subprotocol(transcript);
                if !product_reduction.ok {
                    return Ok(false);
                }

                let direct_reduction = HadamardMat::new(
                    product_reduction.a.value,
                    product_reduction.a.point,
                    shape,
                    shape,
                    shape,
                )
                .verify_as_subprotocol(transcript);
                if !direct_reduction.ok
                    || !verify_foldable_circle_rs_twiddle_claim(&direct_reduction.b, false)?
                {
                    return Ok(false);
                }
                child_claims.push(matrix_claim_to_generator_claim(
                    &direct_reduction.a,
                    current.level,
                    &child_right_point,
                )?);

                let cross_reduction = HadamardMat::new(
                    product_reduction.b.value,
                    product_reduction.b.point,
                    shape,
                    shape,
                    shape,
                )
                .verify_as_subprotocol(transcript);
                if !cross_reduction.ok
                    || !verify_foldable_circle_rs_twiddle_claim(&cross_reduction.b, true)?
                {
                    return Ok(false);
                }
                child_claims.push(swapped_matrix_claim_to_generator_claim(
                    &cross_reduction.a,
                    current.level,
                    &child_right_point,
                )?);
            }

            let Some(next) =
                batch_foldable_circle_rs_child_claims_verifier(&child_claims, transcript)?
            else {
                return Ok(true);
            };
            current = next;
        }
        Ok(verify_foldable_circle_rs_base_claim(&current).is_ok())
    }

    fn validate_foldable_circle_rs_generator_claim_shape<F: PrimeField>(
        claim: &GeneratorMatrixClaim<F>,
    ) -> Result<(), Error> {
        if claim.point.0.len() != claim.point.1.len() + 1 {
            return Err(Error::InvalidNumberOfVariables);
        }
        Ok(())
    }

    fn verify_foldable_circle_rs_base_claim<F: PrimeField>(
        claim: &GeneratorMatrixClaim<F>,
    ) -> Result<(), Error> {
        let expected = match claim.point.1.as_slice() {
            [] if claim.point.0.len() == 1 => F::one() + claim.point.0[0],
            [right] if claim.point.0.len() == 2 => {
                F::one()
                    + claim.point.0[1]
                    + *right * claim.point.0[0] * (F::one() - claim.point.0[1])
            }
            _ => return Err(Error::InvalidNumberOfVariables),
        };
        if claim.value != expected {
            return Err(Error::InvalidCommitment);
        }
        Ok(())
    }

    struct FoldableCircleRsLayer<F: PrimeField> {
        output_point: (Vec<F>, Vec<F>),
        direct_scale: F,
        twisted_scale: F,
    }

    fn build_foldable_circle_rs_layer<F: PrimeField>(
        claim: &GeneratorMatrixClaim<F>,
    ) -> Result<FoldableCircleRsLayer<F>, Error> {
        if claim.point.0.len() < 2 || claim.point.1.is_empty() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let complex_block = claim.point.0[0];
        let output_half = claim.point.0[1];
        let right_odd_scale = *claim
            .point
            .1
            .last()
            .ok_or(Error::InvalidNumberOfVariables)?;
        Ok(FoldableCircleRsLayer {
            output_point: (claim.point.0[2..].to_vec(), vec![complex_block]),
            direct_scale: F::one() + output_half,
            twisted_scale: right_odd_scale * (F::one() - output_half),
        })
    }

    fn foldable_circle_rs_codeword_matrix<F: PrimeField>(
        codeword: &[F],
    ) -> Result<DenseMatFieldCM<F>, Error> {
        if codeword.len() < 2 || !codeword.len().is_power_of_two() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let half = codeword.len() / 2;
        Ok(DenseMatFieldCM::from_data(vec![
            codeword[..half].to_vec(),
            codeword[half..].to_vec(),
        ]))
    }

    fn foldable_circle_rs_twiddle_matrices<F: PrimeField>(
        rows: usize,
    ) -> Result<(DenseMatFieldCM<F>, DenseMatFieldCM<F>), Error> {
        if rows == 0 || !rows.is_power_of_two() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let root = circle_root_of_unity::<F>(rows.ilog2() as usize + 1)?;
        let mut twiddle = CirclePoint::one();
        let mut real = Vec::with_capacity(rows);
        let mut imaginary = Vec::with_capacity(rows);
        for _ in 0..rows {
            real.push(twiddle.re);
            imaginary.push(twiddle.im);
            twiddle *= root;
        }
        Ok((
            DenseMatFieldCM::from_data(vec![real.clone(), real]),
            DenseMatFieldCM::from_data(vec![
                imaginary.iter().map(|value| -*value).collect(),
                imaginary,
            ]),
        ))
    }

    fn swap_two_columns<F: PrimeField>(
        matrix: &DenseMatFieldCM<F>,
    ) -> Result<DenseMatFieldCM<F>, Error> {
        if matrix.shape.1 != 2 {
            return Err(Error::InvalidNumberOfVariables);
        }
        Ok(DenseMatFieldCM::from_data(vec![
            matrix.data[1].clone(),
            matrix.data[0].clone(),
        ]))
    }

    fn scale_matrix<F: PrimeField>(matrix: &DenseMatFieldCM<F>, scale: F) -> DenseMatFieldCM<F> {
        DenseMatFieldCM::from_data(
            matrix
                .data
                .iter()
                .map(|column| column.iter().map(|value| *value * scale).collect())
                .collect(),
        )
    }

    fn divide_matrix_claim<F: PrimeField>(
        claim: &EvalWithPointMat<F>,
        scale: F,
    ) -> Result<EvalWithPointMat<F>, Error> {
        let inverse = scale.inverse().ok_or(Error::InvalidCommitment)?;
        Ok(EvalWithPointMat {
            value: claim.value * inverse,
            point: claim.point.clone(),
        })
    }

    fn collect_scaled_child_claim<F: PrimeField>(
        claim: &EvalWithPointMat<F>,
        scale: F,
        level: usize,
        right_point: &[F],
        output: &mut Vec<GeneratorMatrixClaim<F>>,
    ) -> Result<(), Error> {
        if scale == F::zero() {
            if claim.value != F::zero() {
                return Err(Error::InvalidCommitment);
            }
            return Ok(());
        }
        output.push(matrix_claim_to_generator_claim(
            &divide_matrix_claim(claim, scale)?,
            level,
            right_point,
        )?);
        Ok(())
    }

    fn prove_foldable_circle_rs_hadamard<F>(
        product_claim: &EvalWithPointMat<F>,
        left: &DenseMatFieldCM<F>,
        right: DenseMatFieldCM<F>,
        transcript: &mut Transcript<F>,
    ) -> Result<atomic_proof::atomic_protocol::BinaryMatReduction<F>, Error>
    where
        F: PrimeField
            + UniformRand
            + Absorb
            + CanonicalSerialize
            + CanonicalDeserialize
            + Send
            + Sync,
    {
        if left.shape != right.shape {
            return Err(Error::InvalidNumberOfVariables);
        }
        let protocol = HadamardMat::new(
            product_claim.value,
            product_claim.point.clone(),
            left.shape,
            left.shape,
            right.shape,
        );
        let reduction = protocol.reduce_prover_with_ref_a(left, right, transcript);
        if !reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        Ok(reduction)
    }

    fn matrix_claim_to_generator_claim<F: PrimeField>(
        claim: &EvalWithPointMat<F>,
        level: usize,
        right_point: &[F],
    ) -> Result<GeneratorMatrixClaim<F>, Error> {
        if claim.point.1.len() != 1 {
            return Err(Error::InvalidNumberOfVariables);
        }
        let mut left_point = claim.point.1.clone();
        left_point.extend_from_slice(&claim.point.0);
        Ok(GeneratorMatrixClaim {
            level,
            value: claim.value,
            point: (left_point, right_point.to_vec()),
        })
    }

    fn swapped_matrix_claim_to_generator_claim<F: PrimeField>(
        claim: &EvalWithPointMat<F>,
        level: usize,
        right_point: &[F],
    ) -> Result<GeneratorMatrixClaim<F>, Error> {
        if claim.point.1.len() != 1 {
            return Err(Error::InvalidNumberOfVariables);
        }
        let column = claim.point.1[0];
        let column_inverse = column.inverse().ok_or(Error::InvalidCommitment)?;
        let mut left_point = vec![column_inverse];
        left_point.extend_from_slice(&claim.point.0);
        Ok(GeneratorMatrixClaim {
            level,
            value: claim.value * column_inverse,
            point: (left_point, right_point.to_vec()),
        })
    }

    fn verify_foldable_circle_rs_twiddle_claim<F: PrimeField>(
        claim: &EvalWithPointMat<F>,
        cross: bool,
    ) -> Result<bool, Error> {
        if claim.point.1.len() != 1 {
            return Err(Error::InvalidNumberOfVariables);
        }
        let sum = circle_twiddle_tensor_sum(&claim.point.0)?;
        let column = claim.point.1[0];
        let expected = if cross {
            (column - F::one()) * sum.im
        } else {
            (F::one() + column) * sum.re
        };
        Ok(claim.value == expected)
    }

    fn batch_foldable_circle_rs_child_claims_prover<F>(
        claims: &[GeneratorMatrixClaim<F>],
        child_codeword: &[F],
        transcript: &mut Transcript<F>,
    ) -> Result<Option<GeneratorMatrixClaim<F>>, Error>
    where
        F: PrimeField
            + UniformRand
            + Absorb
            + CanonicalSerialize
            + CanonicalDeserialize
            + Send
            + Sync,
    {
        if claims.is_empty() {
            return Ok(None);
        }
        validate_foldable_circle_rs_child_claims(claims, child_codeword.len())?;
        if claims.len() == 1 {
            return Ok(Some(claims[0].clone()));
        }

        let batching = transcript.gen_challenge();
        let mut coefficient = F::one();
        let mut combined_value = F::zero();
        let mut combined_left = vec![F::zero(); child_codeword.len()];
        for claim in claims {
            combined_value += coefficient * claim.value;
            let left = xi::xi_from_challenges(&claim.point.0);
            for (combined, value) in combined_left.iter_mut().zip(left) {
                *combined += coefficient * value;
            }
            coefficient *= batching;
        }
        let mut litebullet = LiteBullet::new(combined_value, child_codeword.len());
        litebullet.set_input(combined_left, child_codeword.to_vec());
        let reduction = litebullet.reduce_prover(transcript);
        if !reduction.ok
            || reduction.a.value != batched_tensor_evaluation(claims, batching, &reduction.a.point)
        {
            return Err(Error::InvalidCommitment);
        }
        Ok(Some(GeneratorMatrixClaim {
            level: claims[0].level,
            value: reduction.b.value,
            point: (reduction.b.point, claims[0].point.1.clone()),
        }))
    }

    fn batch_foldable_circle_rs_child_claims_verifier<F>(
        claims: &[GeneratorMatrixClaim<F>],
        transcript: &mut Transcript<F>,
    ) -> Result<Option<GeneratorMatrixClaim<F>>, Error>
    where
        F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
    {
        if claims.is_empty() {
            return Ok(None);
        }
        let child_len = 1usize
            .checked_shl(claims[0].point.0.len() as u32)
            .ok_or(Error::InvalidNumberOfVariables)?;
        validate_foldable_circle_rs_child_claims(claims, child_len)?;
        if claims.len() == 1 {
            return Ok(Some(claims[0].clone()));
        }

        let batching = read_challenge(transcript)?;
        let mut coefficient = F::one();
        let mut combined_value = F::zero();
        for claim in claims {
            combined_value += coefficient * claim.value;
            coefficient *= batching;
        }
        let reduction =
            LiteBullet::new(combined_value, child_len).verify_as_subprotocol(transcript);
        if !reduction.ok
            || reduction.a.value != batched_tensor_evaluation(claims, batching, &reduction.a.point)
        {
            return Err(Error::InvalidCommitment);
        }
        Ok(Some(GeneratorMatrixClaim {
            level: claims[0].level,
            value: reduction.b.value,
            point: (reduction.b.point, claims[0].point.1.clone()),
        }))
    }

    fn validate_foldable_circle_rs_child_claims<F: PrimeField>(
        claims: &[GeneratorMatrixClaim<F>],
        codeword_len: usize,
    ) -> Result<(), Error> {
        let first = claims.first().ok_or(Error::InvalidCommitment)?;
        if codeword_len == 0
            || !codeword_len.is_power_of_two()
            || first.point.0.len() != codeword_len.ilog2() as usize
            || claims.iter().any(|claim| {
                claim.level != first.level
                    || claim.point.0.len() != first.point.0.len()
                    || claim.point.1 != first.point.1
            })
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        Ok(())
    }

    fn batched_tensor_evaluation<F: PrimeField>(
        claims: &[GeneratorMatrixClaim<F>],
        batching: F,
        point: &[F],
    ) -> F {
        let mut coefficient = F::one();
        let mut value = F::zero();
        for claim in claims {
            value += coefficient * xi::xi_ip_from_challenges(&claim.point.0, point);
            coefficient *= batching;
        }
        value
    }

    fn circle_twiddle_tensor_sum<F: PrimeField>(
        tensor_point: &[F],
    ) -> Result<CirclePoint<F>, Error> {
        let mut power = circle_root_of_unity::<F>(tensor_point.len() + 1)?;
        let mut result = CirclePoint::one();
        for challenge in tensor_point.iter().rev() {
            result *= CirclePoint::one() + power * *challenge;
            power = power.square();
        }
        Ok(result)
    }
}

/// Replays the verifier-side reduction as a transcript subprotocol.
pub fn verify_as_subprotocol<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    claimed_value: F,
    proof: &RecursiveReduction<F, C>,
    transcript: &mut Transcript<F>,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    verify_sequence_as_subprotocol(
        pp,
        n_rows,
        n_cols,
        point,
        claimed_value,
        proof,
        transcript,
        0,
    )
}

/// Verifies a recursive opening whose source code at every round is foldable
/// rate-1/2 Circle-RS.
pub(crate) fn verify_rs_as_subprotocol<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    claimed_value: F,
    proof: &RecursiveReduction<F, C>,
    transcript: &mut Transcript<F>,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    verify_sequence_as_subprotocol(
        pp,
        n_rows,
        n_cols,
        point,
        claimed_value,
        proof,
        transcript,
        1,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_sequence_as_subprotocol<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    claimed_value: F,
    proof: &RecursiveReduction<F, C>,
    transcript: &mut Transcript<F>,
    start_level: usize,
) -> Result<RecursiveReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    #[cfg(feature = "std")]
    let timings_enabled = std::env::var_os("BRAKEFOLD_TIMINGS").is_some();
    #[cfg(feature = "std")]
    let total_start = Instant::now();
    #[cfg(feature = "std")]
    let mut start = Instant::now();

    if !n_cols.is_power_of_two() || !n_rows.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let col_log = n_cols.ilog2() as usize;
    let row_log = n_rows.ilog2() as usize;
    if point.len() != col_log + row_log {
        return Err(Error::MismatchedNumVars {
            poly_nv: col_log + row_log,
            point_nv: point.len(),
        });
    }

    let initial_value = read_response(transcript)?;
    if initial_value != claimed_value {
        return Err(Error::InvalidCommitment);
    }
    for expected in point {
        let value = read_response(transcript)?;
        if value != *expected {
            return Err(Error::TranscriptError);
        }
    }

    let (relative_base_level, base_rows) = if start_level == 0 {
        switchfold_base_level(pp, n_cols)?
    } else {
        select_rs_base_level(n_rows, n_cols)?
    };
    let base_level = start_level
        .checked_add(relative_base_level)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let mut current_level = start_level;
    let mut current_rows = n_rows;
    let current_cols = n_cols;
    let mut current_point = point.to_vec();
    let mut expected_value = initial_value;
    let mut rounds = Vec::with_capacity(relative_base_level + 1);

    while current_level <= base_level {
        let proof_round = proof
            .rounds
            .get(rounds.len())
            .ok_or(Error::TranscriptError)?;
        let col_log = current_cols.ilog2() as usize;
        let row_log = current_rows.ilog2() as usize;
        if current_point.len() != col_log + row_log {
            return Err(Error::MismatchedNumVars {
                poly_nv: col_log + row_log,
                point_nv: current_point.len(),
            });
        }

        let value = read_response(transcript)?;
        if value != expected_value {
            return Err(Error::InvalidCommitment);
        }

        let n_ext_rows = recursive_codeword_len::<F, C, H>(pp, current_level, current_rows)?;
        if n_ext_rows == 0 || !n_ext_rows.is_power_of_two() {
            return Err(Error::EncodingError);
        }
        absorb_serialized(transcript, &proof_round.root)?;
        let selection_seed = read_challenge(transcript)?;
        let selection = SelectMat::sample(
            recursive_query_count(pp, current_level, n_ext_rows)?,
            n_ext_rows,
            selection_seed,
        );
        let sampled_rows = selection.selected_indices.clone();
        if proof_round.level != current_level
            || proof_round.n_rows != current_rows
            || proof_round.n_cols != current_cols
            || proof_round.n_ext_rows != n_ext_rows
            || proof_round.queried_rows.len() != selection.n_rows
        {
            return Err(Error::InvalidCommitment);
        }
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Recursive verifier round {current_level}: setup/sample {:.6} s",
                start.elapsed().as_secs_f64()
            );
            start = Instant::now();
        }
        verify_queried_rows::<F, C, H>(
            &proof_round.queried_rows,
            &sampled_rows,
            current_cols,
            &proof_round.root,
        )?;
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Recursive verifier round {current_level}: verify queried rows {:.6} s",
                start.elapsed().as_secs_f64()
            );
            start = Instant::now();
        }
        #[cfg(feature = "parallel")]
        let sampled_values = if verifier_parallel_queries_enabled(proof_round.queried_rows.len()) {
            proof_round
                .queried_rows
                .par_iter()
                .map(|query| {
                    mle_eval_from_point(&query.row, &current_point[..col_log])
                        .ok_or(Error::InvalidNumberOfVariables)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            proof_round
                .queried_rows
                .iter()
                .map(|query| {
                    mle_eval_from_point(&query.row, &current_point[..col_log])
                        .ok_or(Error::InvalidNumberOfVariables)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let sampled_values = proof_round
            .queried_rows
            .iter()
            .map(|query| {
                mle_eval_from_point(&query.row, &current_point[..col_log])
                    .ok_or(Error::InvalidNumberOfVariables)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for value in &sampled_values {
            transcript.fs.push(*value);
        }
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Recursive verifier round {current_level}: sampled inner products {:.6} s",
                start.elapsed().as_secs_f64()
            );
            start = Instant::now();
        }

        let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
        let mut selection_left_point = Vec::with_capacity(selection_log);
        for _ in 0..selection_log {
            selection_left_point.push(read_challenge(transcript)?);
        }
        let selected_value = xi_prefix_inner_product(&sampled_values, &selection_left_point)
            .ok_or(Error::InvalidNumberOfVariables)?;

        let m_litebullet = LiteBullet::new(selected_value, current_rows);
        let m_reduction = m_litebullet.verify_as_subprotocol(transcript);
        if !m_reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Recursive verifier round {current_level}: m LiteBullet {:.6} s",
                start.elapsed().as_secs_f64()
            );
            start = Instant::now();
        }

        let g_litebullet = LiteBullet::new(m_reduction.a.value, n_ext_rows);
        let g_reduction = g_litebullet.verify_as_subprotocol(transcript);
        if !g_reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        if g_reduction.a.value != selection.mle_eval(&selection_left_point, &g_reduction.a.point) {
            return Err(Error::InvalidCommitment);
        }
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Recursive verifier round {current_level}: g LiteBullet/select eval {:.6} s",
                start.elapsed().as_secs_f64()
            );
            start = Instant::now();
        }

        let folded_value = m_reduction.b.value;
        let folded_point = m_reduction.b.point;
        let generator_claim = GeneratorMatrixClaim {
            level: current_level,
            value: g_reduction.b.value,
            point: (g_reduction.b.point, m_reduction.a.point),
        };
        let round = RecursiveRoundReduction {
            level: current_level,
            n_rows: current_rows,
            n_cols: current_cols,
            n_ext_rows,
            root: proof_round.root.clone(),
            value,
            folded_value,
            folded_point: folded_point.clone(),
            sampled_rows,
            sampled_values,
            queried_rows: Vec::new(),
            selection_left_point,
            generator_claim,
        };

        expected_value = folded_value;
        if current_rows % current_cols != 0 {
            return Err(Error::EncodingError);
        }
        current_rows /= current_cols;
        current_level += 1;
        current_point = folded_point;
        rounds.push(round);
    }
    if proof.rounds.len() != rounds.len() {
        return Err(Error::InvalidCommitment);
    }

    let base_len = current_rows
        .checked_mul(current_cols)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if base_len != base_rows {
        return Err(Error::EncodingError);
    }
    if base_len == 0
        || !base_len.is_power_of_two()
        || current_point.len() != base_len.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    if proof.base_vector.len() != base_len {
        return Err(Error::InvalidNumberOfVariables);
    }
    let entries = proof.base_vector.clone();
    for expected in &entries {
        let value = read_response(transcript)?;
        if value != *expected {
            return Err(Error::InvalidCommitment);
        }
    }
    let base_value =
        mle_eval_from_point(&entries, &current_point).ok_or(Error::InvalidNumberOfVariables)?;
    if base_value != expected_value {
        return Err(Error::InvalidCommitment);
    }
    #[cfg(feature = "std")]
    if timings_enabled {
        println!(
            "Recursive verifier total: {:.6} s",
            total_start.elapsed().as_secs_f64()
        );
    }

    Ok(RecursiveReduction {
        initial_value,
        initial_point: point.to_vec(),
        rounds,
        base_vector: entries,
        base_value,
        base_point: current_point,
    })
}

/// Proves one recursive folding and sampled-row reduction round.
fn reduce_round_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    root: C::InnerDigest,
    cache: RoundCache<'_, F, C, H>,
    entries: Vec<F>,
    n_rows: usize,
    n_cols: usize,
    point: &[F],
    precomputed_fold: Option<(Vec<F>, Vec<F>, F)>,
    transcript: &mut Transcript<F>,
) -> Result<(RecursiveRoundReduction<F, C>, Vec<F>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let total_start = Instant::now();
    println!(
        "  recursive round {level}: rows={}, cols={}",
        n_rows, n_cols
    );
    let expected_entries = n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
    if entries.len() != expected_entries && !(precomputed_fold.is_some() && entries.is_empty()) {
        return Err(Error::EncodingError);
    }

    let mut start = Instant::now();
    if !n_cols.is_power_of_two() || !n_rows.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let col_log = n_cols.ilog2() as usize;
    let row_log = n_rows.ilog2() as usize;
    if point.len() != col_log + row_log {
        return Err(Error::MismatchedNumVars {
            poly_nv: col_log + row_log,
            point_nv: point.len(),
        });
    }
    let (col_weights, folded_vector, value) = match precomputed_fold {
        Some((col_weights, folded_vector, value)) => {
            if col_weights.len() != n_cols || folded_vector.len() != n_rows {
                return Err(Error::EncodingError);
            }
            println!("    point weights: {:.6} s", start.elapsed().as_secs_f64());
            println!("    fold columns: {:.6} s", 0.0);
            (col_weights, folded_vector, value)
        }
        None => {
            let col_weights = xi::xi_from_challenges(&point[..col_log]);
            let row_weights = xi::xi_from_challenges(&point[col_log..]);
            println!("    point weights: {:.6} s", start.elapsed().as_secs_f64());
            start = Instant::now();
            let folded_vector = column_major_col_mul(&entries, n_rows, n_cols, &col_weights);
            println!("    fold columns: {:.6} s", start.elapsed().as_secs_f64());
            let value = linear::inner_product_slice(&row_weights, &folded_vector);
            (col_weights, folded_vector, value)
        }
    };
    drop(entries);
    start = Instant::now();
    transcript.push_response(value);
    absorb_serialized(transcript, &root)?;
    println!(
        "    folded value and transcript: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    let cache_ref = cache.as_ref();
    let n_ext_rows = cache_ref.n_ext_rows;
    if n_ext_rows == 0
        || !n_ext_rows.is_power_of_two()
        || cache_ref.n_cols != n_cols
        || !validate_encoded_entries(&cache_ref.encoded_entries, n_ext_rows, n_cols)
        || recursive_codeword_len::<F, C, H>(pp, level, n_rows)? != n_ext_rows
    {
        return Err(Error::EncodingError);
    }

    start = Instant::now();
    let selection_seed = transcript.gen_challenge();
    let selection = SelectMat::sample(
        recursive_query_count(pp, level, n_ext_rows)?,
        n_ext_rows,
        selection_seed,
    );
    let sampled_rows = selection.selected_indices.clone();
    println!("    sample rows: {:.6} s", start.elapsed().as_secs_f64());
    start = Instant::now();
    #[cfg(feature = "parallel")]
    let row_vectors = {
        let encoded_entries = &cache.as_ref().encoded_entries;
        sampled_rows
            .par_iter()
            .map(|&row| encoded_row(encoded_entries, n_ext_rows, n_cols, row))
            .collect::<Vec<_>>()
    };
    #[cfg(not(feature = "parallel"))]
    let row_vectors = {
        let encoded_entries = &cache.as_ref().encoded_entries;
        sampled_rows
            .iter()
            .map(|&row| encoded_row(encoded_entries, n_ext_rows, n_cols, row))
            .collect::<Vec<_>>()
    };
    println!(
        "    sampled row materialization: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    let col_tree = cache.into_col_tree();
    start = Instant::now();
    #[cfg(feature = "parallel")]
    let paths = {
        let col_tree = col_tree.as_ref();
        sampled_rows
            .par_iter()
            .map(|&row| {
                col_tree
                    .generate_proof(row)
                    .map_err(|_| Error::TranscriptError)
            })
            .collect::<Result<Vec<_>, Error>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let paths = {
        let col_tree = col_tree.as_ref();
        sampled_rows
            .iter()
            .map(|&row| {
                col_tree
                    .generate_proof(row)
                    .map_err(|_| Error::TranscriptError)
            })
            .collect::<Result<Vec<_>, Error>>()?
    };
    drop(col_tree);
    println!(
        "    sampled Merkle paths: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    start = Instant::now();
    #[cfg(feature = "parallel")]
    let sampled_values = row_vectors
        .par_iter()
        .map(|row| linear::inner_product_slice(row, &col_weights))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let sampled_values = row_vectors
        .iter()
        .map(|row| linear::inner_product_slice(row, &col_weights))
        .collect::<Vec<_>>();
    println!(
        "    sampled row inner products: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    start = Instant::now();
    let queried_rows = row_vectors
        .into_iter()
        .zip(paths)
        .map(|(row, path)| RecursiveRowQuery { row, path })
        .collect::<Vec<_>>();
    for value in &sampled_values {
        transcript.fs.push(*value);
    }

    let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
    let selection_left_point = (0..selection_log)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let selection_left = xi::xi_prefix_from_challenges(&selection_left_point, selection.n_rows);
    let pi_left = selection.proj_left_vec(&selection_left);
    let pi_left_len = pi_left.len();
    let selected_value = linear::inner_product_slice(&selection_left, &sampled_values);
    println!(
        "    selection projection: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    start = Instant::now();
    let gen_left = if level == 0 {
        BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level_owned(pi_left, pp, 0)?
    } else {
        foldable_circle_rs_transpose(&pi_left, n_rows)?
    };
    println!(
        "    generator left projection: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    if gen_left.len() != folded_vector.len()
        || gen_left.is_empty()
        || !gen_left.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    start = Instant::now();
    let mut m_litebullet = LiteBullet::new(selected_value, gen_left.len());
    m_litebullet.set_input(gen_left, folded_vector.clone());
    let m_reduction = m_litebullet.reduce_prover(transcript);
    println!(
        "    m LiteBullet reduce_prover: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    if !m_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    start = Instant::now();
    let gen_right_input = xi::xi_from_challenges(&m_reduction.a.point);
    let gen_right = if level == 0 {
        BrakedownCode::<F, C, H>::gen_mat_right_proj_vec_from_level(&gen_right_input, pp, 0)?
    } else {
        encode_foldable_circle_rs(&gen_right_input)?
    };
    println!(
        "    generator right projection: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    if pi_left_len != gen_right.len() || pi_left_len == 0 || !pi_left_len.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    start = Instant::now();
    let g_reduction = reduce_selection_left_litebullet_prover(
        m_reduction.a.value,
        pi_left_len,
        &sampled_rows,
        &selection_left,
        gen_right,
        transcript,
    )?;
    println!(
        "    g LiteBullet reduce_prover: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    if !g_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let generator_claim = GeneratorMatrixClaim {
        level,
        value: g_reduction.b.value,
        point: (g_reduction.b.point, m_reduction.a.point),
    };
    println!(
        "    total recursive round {level}: {:.6} s",
        total_start.elapsed().as_secs_f64()
    );

    Ok((
        RecursiveRoundReduction {
            level,
            n_rows,
            n_cols,
            n_ext_rows,
            root,
            value,
            folded_value: m_reduction.b.value,
            folded_point: m_reduction.b.point,
            sampled_rows,
            sampled_values,
            queried_rows,
            selection_left_point,
            generator_claim,
        },
        folded_vector,
    ))
}

/// Returns the final RS round and base-message length of the recursive sequence.
///
/// Level 0 is the top-level Brakedown code. Every later level is a rate-1/2
/// foldable Circle-RS code whose message length is smaller by the interleaving
/// factor `n_cols`.
pub(crate) fn switchfold_base_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    n_cols: usize,
) -> Result<(usize, usize), Error>
where
    F: PrimeField,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    if n_cols <= 1 || !n_cols.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let top_message_rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, 0)?;
    select_rs_base_level(top_message_rows, n_cols)
}

fn select_rs_base_level(top_message_rows: usize, n_cols: usize) -> Result<(usize, usize), Error> {
    if top_message_rows == 0
        || !top_message_rows.is_power_of_two()
        || n_cols <= 1
        || !n_cols.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut message_rows = top_message_rows;
    let mut final_level = 0usize;
    while message_rows >= SWITCHFOLD_RS_BASE_MESSAGE_LIMIT {
        if message_rows % n_cols != 0 {
            return Err(Error::EncodingError);
        }
        message_rows /= n_cols;
        final_level = final_level
            .checked_add(1)
            .ok_or(Error::InvalidNumberOfVariables)?;
    }
    Ok((final_level, message_rows))
}

fn recursive_codeword_len<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    message_len: usize,
) -> Result<usize, Error>
where
    F: PrimeField,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    if level == 0 {
        BrakedownCode::<F, C, H>::codeword_len_from_level(pp, 0)
    } else {
        message_len.checked_mul(2).ok_or(Error::EncodingError)
    }
}

fn recursive_query_count<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    codeword_len: usize,
) -> Result<usize, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    let queries = if level == 0 {
        pp.num_query
    } else {
        pp.foldable_rs_num_query(codeword_len / 2)?
    };
    Ok(queries.min(codeword_len))
}

/// Reduces the selection-matrix left claim with LiteBullet.
pub(crate) fn reduce_selection_left_litebullet_prover<F>(
    value: F,
    length: usize,
    selected_indices: &[usize],
    selected_weights: &[F],
    vec_b: Vec<F>,
    transcript: &mut Transcript<F>,
) -> Result<BinaryVecReduction<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    if length == 0
        || !length.is_power_of_two()
        || vec_b.len() != length
        || selected_indices.len() != selected_weights.len()
        || selected_indices.iter().any(|&index| index >= length)
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let log_n = length.ilog2() as usize;
    let mut sparse_a = selected_indices
        .iter()
        .zip(selected_weights.iter())
        .map(|(&index, &weight)| (index, weight))
        .collect::<Vec<_>>();
    let mut vec_b_current = vec_b;
    let mut challenges = Vec::with_capacity(log_n);
    let mut challenges_inv = Vec::with_capacity(log_n);
    let mut l_vec = Vec::with_capacity(log_n);
    let mut r_vec = Vec::with_capacity(log_n);
    let mut rhs = value;

    for round in 0..log_n {
        let current_len = length >> round;
        let half = current_len / 2;
        let mut l_tr = F::zero();
        let mut r_tr = F::zero();
        for &(index, weight) in &sparse_a {
            if index < half {
                l_tr += weight * vec_b_current[index + half];
            } else {
                r_tr += weight * vec_b_current[index - half];
            }
        }

        transcript.push_response(l_tr);
        transcript.push_response(r_tr);
        let x = transcript.gen_challenge();
        let x_inv = x.inverse().ok_or(Error::TranscriptError)?;
        rhs += l_tr * x + r_tr * x_inv;

        challenges.push(x);
        challenges_inv.push(x_inv);
        l_vec.push(l_tr);
        r_vec.push(r_tr);

        let mut folded: BTreeMap<usize, F> = BTreeMap::new();
        for (index, weight) in sparse_a {
            let folded_index = index % half;
            let folded_weight = if index < half { weight } else { weight * x_inv };
            folded
                .entry(folded_index)
                .and_modify(|current| *current += folded_weight)
                .or_insert(folded_weight);
        }
        sparse_a = folded.into_iter().collect();
        fold_litebullet_b_in_place(&mut vec_b_current, half, x);
    }

    let a_reduce = sparse_a
        .iter()
        .filter(|(index, _)| *index == 0)
        .map(|(_, weight)| *weight)
        .sum::<F>();
    let b_reduce = vec_b_current[0];
    transcript.push_response(a_reduce);
    transcript.push_response(b_reduce);

    Ok(BinaryVecReduction {
        ok: a_reduce * b_reduce - rhs == F::zero(),
        a: EvalWithPointVec {
            value: a_reduce,
            point: challenges_inv,
        },
        b: EvalWithPointVec {
            value: b_reduce,
            point: challenges.clone(),
        },
        challenges,
        responses: [l_vec.as_slice(), r_vec.as_slice()].concat(),
    })
}

/// Multiplies a column-major matrix by a column-weight vector.
pub(crate) fn column_major_col_mul<F: PrimeField + Send + Sync>(
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
    right: &[F],
) -> Vec<F> {
    assert_eq!(entries.len(), n_rows * n_cols, "matrix dimension mismatch");
    assert_eq!(right.len(), n_cols, "right vector length mismatch");
    #[cfg(feature = "parallel")]
    {
        return (0..n_rows)
            .into_par_iter()
            .map(|row| {
                (0..n_cols)
                    .map(|col| entries[col * n_rows + row] * right[col])
                    .sum()
            })
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    (0..n_rows)
        .map(|row| {
            (0..n_cols)
                .map(|col| entries[col * n_rows + row] * right[col])
                .sum()
        })
        .collect()
}

/// Authenticates all sampled recursive rows against the commitment tree.
pub(crate) fn verify_queried_rows<F, C, H>(
    queries: &[RecursiveRowQuery<F, C>],
    expected_rows: &[usize],
    expected_cols: usize,
    root: &C::InnerDigest,
) -> Result<(), Error>
where
    F: PrimeField + CanonicalSerialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    if queries.len() != expected_rows.len() {
        return Err(Error::InvalidCommitment);
    }

    let col_hash_params = H::Parameters::default();
    let leaf_hash_param = LeafParam::<C>::default();
    let two_to_one_hash_param = TwoToOneParam::<C>::default();
    let verify = |(query, expected_row): (&RecursiveRowQuery<F, C>, &usize)| {
        if query.row.len() != expected_cols || query.path.leaf_index != *expected_row {
            return Err(Error::InvalidCommitment);
        }

        let leaf = H::evaluate(&col_hash_params, query.row.clone())
            .map_err(|_| Error::HashingError)?
            .into();
        if !query
            .path
            .verify(&leaf_hash_param, &two_to_one_hash_param, root, leaf)
            .map_err(|_| Error::InvalidCommitment)?
        {
            return Err(Error::InvalidCommitment);
        }
        Ok(())
    };

    #[cfg(feature = "parallel")]
    {
        if verifier_parallel_queries_enabled(queries.len()) {
            return queries
                .par_iter()
                .zip(expected_rows.par_iter())
                .try_for_each(verify);
        }
        return queries.iter().zip(expected_rows).try_for_each(verify);
    }

    #[cfg(not(feature = "parallel"))]
    {
        queries.iter().zip(expected_rows).try_for_each(verify)
    }
}

/// Folds a LiteBullet B-vector in place with one challenge.
fn fold_litebullet_b_in_place<F>(values: &mut Vec<F>, half: usize, x: F)
where
    F: PrimeField + Send + Sync,
{
    let (left, right) = values.split_at_mut(half);
    #[cfg(feature = "parallel")]
    {
        left.par_iter_mut()
            .zip(right[..half].par_iter())
            .for_each(|(left, right)| *left += *right * x);
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (left, right) in left.iter_mut().zip(right[..half].iter()) {
            *left += *right * x;
        }
    }
    values.truncate(half);
}

/// Serializes an item and absorbs it into the sponge or transcript.
pub(crate) fn absorb_serialized<F, T>(transcript: &mut Transcript<F>, item: &T) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize,
    T: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::TranscriptError)?;
    transcript.fs.push(F::from_le_bytes_mod_order(&bytes));
    Ok(())
}

/// Reads the next prover response from the transcript.
pub(crate) fn read_response<F: PrimeField>(transcript: &mut Transcript<F>) -> Result<F, Error> {
    let elem = transcript
        .trans_seq
        .get(transcript.pointer)
        .ok_or(Error::TranscriptError)?;
    match elem {
        TransElem::Response(value) => {
            transcript.pointer += 1;
            Ok(*value)
        }
        _ => Err(Error::TranscriptError),
    }
}

/// Reads the next verifier challenge from the transcript.
pub(crate) fn read_challenge<F: PrimeField>(transcript: &mut Transcript<F>) -> Result<F, Error> {
    let elem = transcript
        .trans_seq
        .get(transcript.pointer)
        .ok_or(Error::TranscriptError)?;
    match elem {
        TransElem::Challenge(value) => {
            transcript.pointer += 1;
            Ok(*value)
        }
        _ => Err(Error::TranscriptError),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_crypto_primitives::{
        crh::{CRHScheme, TwoToOneCRHScheme},
        merkle_tree::{Config, IdentityDigestConverter},
    };
    use ark_ff::{
        fields::{Fp128, MontBackend, MontConfig},
        PrimeField,
    };
    use ark_serialize::CanonicalSerialize;
    use ark_std::{borrow::Borrow, marker::PhantomData, rand::RngCore, test_rng};
    use blake2::Blake2s256;
    use digest::Digest;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    pub struct Mersenne127Config;

    type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

    struct LeafIdentityHasher;

    impl CRHScheme for LeafIdentityHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the parameters required by this implementation.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Evaluates this implementation on the supplied input.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            Ok(input.borrow().to_vec())
        }
    }

    struct FieldToBytesColHasher<F, D>
    where
        F: PrimeField + CanonicalSerialize,
        D: Digest,
    {
        _phantom: PhantomData<(F, D)>,
    }

    impl<F, D> CRHScheme for FieldToBytesColHasher<F, D>
    where
        F: PrimeField + CanonicalSerialize,
        D: Digest,
    {
        type Input = Vec<F>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the parameters required by this implementation.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Evaluates this implementation on the supplied input.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut digest = D::new();
            let mut buffer = Vec::new();
            for element in input.borrow() {
                buffer.clear();
                element
                    .serialize_compressed(&mut buffer)
                    .expect("serializing field element into Vec should not fail");
                digest.update(&buffer);
            }
            Ok(digest.finalize().to_vec())
        }
    }

    struct Blake2sHasher;

    impl CRHScheme for Blake2sHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the parameters required by this implementation.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Evaluates this implementation on the supplied input.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut digest = Blake2s256::new();
            digest.update(input.borrow());
            Ok(digest.finalize().to_vec())
        }
    }

    impl TwoToOneCRHScheme for Blake2sHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the parameters required by this implementation.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Evaluates this implementation on the supplied input.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            left_input: T,
            right_input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut digest = Blake2s256::new();
            digest.update(left_input.borrow());
            digest.update(right_input.borrow());
            Ok(digest.finalize().to_vec())
        }

        /// Combines two child digests into one parent digest.
        fn compress<T: Borrow<Self::Output>>(
            parameters: &Self::Parameters,
            left_input: T,
            right_input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            <Self as TwoToOneCRHScheme>::evaluate(
                parameters,
                left_input.borrow(),
                right_input.borrow(),
            )
        }
    }

    struct MerkleTreeParams;

    impl Config for MerkleTreeParams {
        type Leaf = Vec<u8>;
        type LeafDigest = <LeafIdentityHasher as CRHScheme>::Output;
        type LeafInnerDigestConverter = IdentityDigestConverter<Self::LeafDigest>;
        type InnerDigest = <Blake2sHasher as TwoToOneCRHScheme>::Output;
        type LeafHash = LeafIdentityHasher;
        type TwoToOneHash = Blake2sHasher;
    }

    type TestPP = BrakedownPP<Fr, MerkleTreeParams, FieldToBytesColHasher<Fr, Blake2s256>>;
    type TestCode = BrakedownCode<Fr, MerkleTreeParams, FieldToBytesColHasher<Fr, Blake2s256>>;

    /// Converts a small integer into the test field.
    fn fr(value: u64) -> Fr {
        Fr::from(value)
    }

    #[test]
    /// Covers the `recursive_reduce_outputs_generator_claims` regression scenario.
    fn test_recursive_reduce_outputs_generator_claims() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16;
        let witness = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr(3 + 2 * idx as u64))
            .collect::<Vec<_>>();
        let mut transcript = Transcript::new(fr(0));

        let reduction = reduce_prover(&pp, &witness, n_rows, n_cols, &point, &mut transcript)
            .expect("recursive reduction should succeed");
        let mut verifier_transcript = transcript.clone();
        verifier_transcript.reset_pointer();
        let verified = verify_as_subprotocol(
            &pp,
            n_rows,
            n_cols,
            &point,
            reduction.initial_value,
            &reduction,
            &mut verifier_transcript,
        )
        .expect("recursive verifier should accept prover transcript");

        let (base_level, _) = switchfold_base_level(&pp, n_cols).unwrap();
        assert_eq!(reduction.rounds.len(), base_level + 1);
        assert_eq!(verified.rounds.len(), reduction.rounds.len());
        assert_eq!(reduction.initial_point, point);
        for round in &reduction.rounds {
            assert_eq!(round.sampled_rows.len(), round.sampled_values.len());
            assert_eq!(
                round.generator_claim.value,
                evaluate_generator_claim(&pp, &round.generator_claim).unwrap()
            );
        }
        let base_weights = xi::xi_from_challenges(&reduction.base_point);
        assert_eq!(
            reduction.base_value,
            linear::inner_product_slice(&reduction.base_vector, &base_weights)
        );
    }

    #[test]
    /// Covers the foldable Circle-RS generator-claim regression scenario.
    fn test_foldable_reed_solomon_generator_claim_matches_projection() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let level = pp.a_mats.len();
        let message_len = TestCode::message_len_from_level(&pp, level).unwrap();
        let codeword_len = TestCode::codeword_len_from_level(&pp, level).unwrap();
        let right_point = (0..(message_len.ilog2() as usize))
            .map(|idx| fr(5 + 3 * idx as u64))
            .collect::<Vec<_>>();
        let left_point = (0..(codeword_len.ilog2() as usize))
            .map(|idx| fr(7 + 2 * idx as u64))
            .collect::<Vec<_>>();
        let right = xi::xi_from_challenges(&right_point);
        let projected = TestCode::gen_mat_right_proj_vec_from_level(&right, &pp, level).unwrap();
        let expected = mle_eval_from_point(&projected, &left_point).unwrap();
        let claim = GeneratorMatrixClaim {
            level,
            value: expected,
            point: (left_point, right_point),
        };

        assert_eq!(expected, evaluate_generator_claim(&pp, &claim).unwrap());

        let mut prover_transcript = Transcript::new(fr(0));
        crate::rs_gen_reduce::prove_generator_claim(&claim, &mut prover_transcript)
            .expect("Circle-RS generator reduction should prove");
        let mut verifier_transcript = prover_transcript.clone();
        verifier_transcript.reset_pointer();
        assert!(
            crate::rs_gen_reduce::verify_generator_claim(&claim, &mut verifier_transcript)
                .expect("Circle-RS generator reduction should verify")
        );
        assert_eq!(
            verifier_transcript.pointer,
            verifier_transcript.trans_seq.len()
        );

        let mut tampered = claim;
        tampered.value += fr(1);
        let mut tampered_transcript = prover_transcript;
        tampered_transcript.reset_pointer();
        assert!(
            !crate::rs_gen_reduce::verify_generator_claim(&tampered, &mut tampered_transcript)
                .unwrap_or(false)
        );
    }

    #[test]
    fn test_foldable_reed_solomon_generator_reduction_at_small_sizes() {
        for log_message_len in 0..=6usize {
            let right_point = (0..log_message_len)
                .map(|idx| fr(5 + 3 * idx as u64))
                .collect::<Vec<_>>();
            let left_point = (0..=log_message_len)
                .map(|idx| fr(7 + 2 * idx as u64))
                .collect::<Vec<_>>();
            let right = xi::xi_from_challenges(&right_point);
            let codeword =
                encode_foldable_circle_rs(&right).expect("Circle-RS encoding should succeed");
            let value = mle_eval_from_point(&codeword, &left_point)
                .expect("Circle-RS codeword MLE should exist");
            let claim = GeneratorMatrixClaim {
                level: 1,
                value,
                point: (left_point, right_point),
            };
            let mut prover_transcript = Transcript::new(fr(0));
            crate::rs_gen_reduce::prove_generator_claim(&claim, &mut prover_transcript)
                .expect("Circle-RS generator reduction should prove");
            let mut verifier_transcript = prover_transcript.clone();
            verifier_transcript.reset_pointer();
            assert!(
                crate::rs_gen_reduce::verify_generator_claim(&claim, &mut verifier_transcript)
                    .expect("Circle-RS generator reduction should verify")
            );
            assert_eq!(
                verifier_transcript.pointer,
                verifier_transcript.trans_seq.len()
            );
        }
    }

    #[test]
    fn test_switchfold_uses_brakedown_then_geometrically_smaller_rs_codes() {
        assert_eq!(select_rs_base_level(1 << 15, 64).unwrap(), (0, 1 << 15));
        assert_eq!(select_rs_base_level(1 << 21, 64).unwrap(), (1, 1 << 15));
        assert_eq!(select_rs_base_level(1 << 27, 64).unwrap(), (2, 1 << 15));
    }
}
