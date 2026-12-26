//! Reduction protocol for Brakedown generator-matrix MLE claims.

use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, TwoToOneParam},
    sponge::Absorb,
};
use ark_ff::{PrimeField, UniformRand};
use ark_poly::DenseMultilinearExtension;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use atomic_proof::{
    atomic_protocol::{BinaryVecReduction, EvalWithPointMat, EvalWithPointVec},
    EvalClaim, LiteBullet, MultiEval, MultiEvalReduction,
};
use composite::protocols::sparse::{RegularSparseMatrix, SparseCommit, SparseReductionResult};
use fsproof::helper_trans::{TransElem, Transcript};
use mat::utils::matdef::DenseMatFieldCM;
use mat::{utils::linear, xi};
use poly_commit::{linear_codes::BasefoldPCS, Error};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    code::{BrakedownCode, BrakedownPP},
    recursive::{evaluate_generator_claim, GeneratorMatrixClaim},
    utils::xi_aligned_segment_ip,
};

type TailBasefoldPCS<F, H> = BasefoldPCS<F, DenseMultilinearExtension<F>, H>;

/// Maximum encoded setup-oracle payload retained in memory per level.
///
/// Large codewords keep their Merkle tree but reconstruct only the selected
/// rows during Decide. This avoids retaining another full encoded matrix next
/// to the sparse public parameters and the dynamic oracle.
const MAX_RETAINED_SETUP_CODEWORD_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct SparseMatrixClaim<F: PrimeField> {
    pub value: F,
    pub point: (Vec<F>, Vec<F>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatrixClaim<F: PrimeField> {
    pub value: F,
    pub left_point: Vec<F>,
    pub right_point: Vec<F>,
}

/// Output of the generator-matrix reduction protocol `alg:genReduce`.
///
/// # Aggregate claim binding
///
/// The reduction records the paper's aggregate matrix opening claims in
/// `h_claim` and `s_claim`. These claims are sampled through the
/// transcript and evaluated on the materialized reshaped matrices
/// `H_j = concat(E^A, J^A, mu^A, E^B, J^B, mu^B)` and the analogous `S_j`.
///
/// A combined [`MultiEval`] binds the sparse/LogUp leaf claims and the
/// aggregate openings to the conceptual matrix `concat(H_j, S_j)`, reducing
/// them to one opening stored in `combined_eval_reduction`. Standard decide
/// and mixed phase-1 authenticate that opening with a code-switch pt carry.
///
/// The standard decide path combines `h_claim`, `s_claim`, and the
/// carried `W'_j` claim as the logical opening of
/// `concat(H_j,S_j,W'_j)` without materializing one large matrix.
#[derive(Clone, Debug)]
pub struct GenReduceResult<F: PrimeField> {
    pub ok: bool,
    pub claim: GeneratorMatrixClaim<F>,
    pub v_l: F,
    pub v_m: F,
    pub v_r: F,
    pub y: F,
    pub b_input_reduction: Option<BinaryVecReduction<F>>,
    pub b_claim_reduction: Option<BinaryVecReduction<F>>,
    pub middle_reduction: Option<BinaryVecReduction<F>>,
    pub next_generator_reduction: Option<BinaryVecReduction<F>>,
    pub a_claim: Option<SparseMatrixClaim<F>>,
    pub b_claim: Option<SparseMatrixClaim<F>>,
    pub next_generator_claim: Option<GeneratorMatrixClaim<F>>,
    pub a_reduction: Option<SparseReductionResult<F>>,
    pub b_reduction: Option<SparseReductionResult<F>>,
    pub h_claim: Option<MatrixClaim<F>>,
    pub s_claim: Option<MatrixClaim<F>>,
    pub combined_eval_reduction: Option<MultiEvalReduction<F>>,
    pub h_matrix: Option<DenseMatFieldCM<F>>,
    pub s_matrix: Option<DenseMatFieldCM<F>>,
}

#[derive(Clone, Debug)]
struct GenReducePrefix<F: PrimeField> {
    claim: GeneratorMatrixClaim<F>,
    v_l: F,
    lower_value: F,
    ok: bool,
    b_claim_reduction: BinaryVecReduction<F>,
    middle_reduction: BinaryVecReduction<F>,
    next_generator_reduction: BinaryVecReduction<F>,
    a_claim: SparseMatrixClaim<F>,
    b_claim: SparseMatrixClaim<F>,
    next_generator_claim: GeneratorMatrixClaim<F>,
    a_point: Vec<F>,
    b_point: Vec<F>,
}

/// Deferred prover state for one mixed-tail generator reduction. The prefix
/// and sparse commit phases, including the LogUp challenge needed to construct
/// `S_j`, have completed, but no post-commit reduction or binding challenge has
/// been sampled. This lets the caller commit the complete stacked `H*`/`S*`
/// tail before finalizing any level.
pub struct TailGenReduceProver<F: PrimeField> {
    prefix: GenReducePrefix<F>,
    a_commit: SparseCommit<F>,
    b_commit: SparseCommit<F>,
}

/// Verifier mirror of [`TailGenReduceProver`].
pub struct TailGenReduceVerifier<F: PrimeField> {
    prefix: GenReducePrefix<F>,
    z_a: F,
    z_b: F,
}

/// Reduces the generator claim to sparse A/B claims and the next-level claim.
fn reduce_prover_prefix<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<GenReducePrefix<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let (inner_message_len, message_len) = a_mat.shape();
    let (tail_len, inner_codeword_len) = b_mat.shape();
    let left = xi::xi_from_challenges(&claim.point.0);
    let right = xi::xi_from_challenges(&claim.point.1);
    if right.len() != message_len
        || left.len() != message_len + inner_codeword_len + tail_len
        || !inner_message_len.is_power_of_two()
        || !inner_codeword_len.is_power_of_two()
        || !tail_len.is_power_of_two()
        || !message_len.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let l_l = &left[..message_len];
    let l_m = &left[message_len..message_len + inner_codeword_len];
    let l_r = left[message_len + inner_codeword_len..].to_vec();
    let a_right = a_mat.right_proj_vec(&right);
    let v_l = linear::inner_product_slice(l_l, &right);
    transcript.push_response(v_l);
    let lower_value = claim.value - v_l;
    let mut ok = true;

    let mut combined_left = b_mat.left_proj_vec(&l_r);
    if combined_left.len() != l_m.len()
        || combined_left.is_empty()
        || !combined_left.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    combined_left
        .iter_mut()
        .zip(l_m.iter())
        .for_each(|(target, middle)| *target += *middle);
    let gen_left = BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(
        &combined_left,
        pp,
        claim.level + 1,
    )?;
    if gen_left.len() != a_right.len() || gen_left.is_empty() || !gen_left.len().is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut middle_litebullet = LiteBullet::new(lower_value, gen_left.len());
    middle_litebullet.set_input(gen_left, a_right);
    let middle_reduction = middle_litebullet.reduce_prover(transcript);
    ok &= middle_reduction.ok;
    if !middle_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let generator_right = xi::xi_from_challenges(&middle_reduction.a.point);
    let projected_generator = BrakedownCode::<F, C, H>::gen_mat_right_proj_vec_from_level(
        &generator_right,
        pp,
        claim.level + 1,
    )?;
    if projected_generator.len() != combined_left.len()
        || projected_generator.is_empty()
        || !projected_generator.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut next_generator_litebullet =
        LiteBullet::new(middle_reduction.a.value, projected_generator.len());
    next_generator_litebullet.set_input(combined_left, projected_generator);
    let next_generator_reduction = next_generator_litebullet.reduce_prover(transcript);
    ok &= next_generator_reduction.ok;
    if !next_generator_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let b_claim_right = xi::xi_from_challenges(&next_generator_reduction.a.point);
    let b_projected = b_mat.right_proj_vec(&b_claim_right);
    if b_projected.len() != l_r.len()
        || b_projected.is_empty()
        || !b_projected.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let middle_left_eval = xi_aligned_segment_ip(
        &claim.point.0,
        message_len,
        &next_generator_reduction.a.point,
    )
    .ok_or(Error::InvalidNumberOfVariables)?;
    let b_claim_value = next_generator_reduction.a.value - middle_left_eval;
    let mut b_claim_litebullet = LiteBullet::new(b_claim_value, b_projected.len());
    b_claim_litebullet.set_input(l_r, b_projected);
    let b_claim_reduction = b_claim_litebullet.reduce_prover(transcript);
    ok &= b_claim_reduction.ok;
    if !b_claim_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let b_claim = SparseMatrixClaim {
        value: b_claim_reduction.b.value,
        point: (
            b_claim_reduction.b.point.clone(),
            next_generator_reduction.a.point.clone(),
        ),
    };
    let mut b_point = b_claim.point.0.clone();
    b_point.extend_from_slice(&b_claim.point.1);

    let next_generator_claim = GeneratorMatrixClaim {
        level: claim.level + 1,
        value: next_generator_reduction.b.value,
        point: (
            next_generator_reduction.b.point.clone(),
            middle_reduction.a.point.clone(),
        ),
    };
    let a_claim = SparseMatrixClaim {
        value: middle_reduction.b.value,
        point: (middle_reduction.b.point.clone(), claim.point.1.clone()),
    };
    let mut a_point = a_claim.point.0.clone();
    a_point.extend_from_slice(&a_claim.point.1);

    Ok(GenReducePrefix {
        claim,
        v_l,
        lower_value,
        ok,
        b_claim_reduction,
        middle_reduction,
        next_generator_reduction,
        a_claim,
        b_claim,
        next_generator_claim,
        a_point,
        b_point,
    })
}

/// Runs a tail level through its prefix and sparse commit phases.
pub fn prepare_tail_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<
    (
        TailGenReduceProver<F>,
        DenseMatFieldCM<F>,
        DenseMatFieldCM<F>,
    ),
    Error,
>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let prefix = reduce_prover_prefix(pp, claim, transcript)?;
    let a_mat = pp
        .a_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_mat = pp
        .b_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_commit =
        b_mat.commit_phase_prover(transcript, prefix.b_claim.value, prefix.b_point.clone());
    let a_commit =
        a_mat.commit_phase_prover(transcript, prefix.a_claim.value, prefix.a_point.clone());
    let h_matrix = build_tail_h_matrix_for_level(pp, prefix.claim.level)?;
    let s_matrix =
        build_tail_s_matrix_from_commits::<F, C, H>(pp, prefix.claim.level, &a_commit, &b_commit)?;
    Ok((
        TailGenReduceProver {
            prefix,
            a_commit,
            b_commit,
        },
        h_matrix,
        s_matrix,
    ))
}

impl<F: PrimeField> TailGenReduceProver<F> {
    /// Returns the generator claim carried to the next level.
    pub fn next_generator_claim(&self) -> &GeneratorMatrixClaim<F> {
        &self.prefix.next_generator_claim
    }

    /// Returns the generator level represented by this deferred state.
    pub fn level(&self) -> usize {
        self.prefix.claim.level
    }
}

/// Finishes a deferred tail sparse reduction after commitments are fixed.
pub fn finalize_tail_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    state: TailGenReduceProver<F>,
    transcript: &mut Transcript<F>,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let TailGenReduceProver {
        prefix,
        a_commit,
        b_commit,
    } = state;
    let a_mat = pp
        .a_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_mat = pp
        .b_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_reduction = b_mat.reduce_phase_prover(b_commit, transcript, false);
    let a_reduction = a_mat.reduce_phase_prover(a_commit, transcript, false);
    let ok = prefix.ok && b_reduction.ok && a_reduction.ok;
    if !ok {
        return Err(Error::InvalidCommitment);
    }
    Ok(GenReduceResult {
        ok,
        claim: prefix.claim,
        v_l: prefix.v_l,
        v_m: prefix.lower_value,
        v_r: F::zero(),
        y: F::zero(),
        b_input_reduction: None,
        b_claim_reduction: Some(prefix.b_claim_reduction),
        middle_reduction: Some(prefix.middle_reduction),
        next_generator_reduction: Some(prefix.next_generator_reduction),
        a_claim: Some(prefix.a_claim),
        b_claim: Some(prefix.b_claim),
        next_generator_claim: Some(prefix.next_generator_claim),
        a_reduction: Some(a_reduction),
        b_reduction: Some(b_reduction),
        h_claim: None,
        s_claim: None,
        combined_eval_reduction: None,
        h_matrix: None,
        s_matrix: None,
    })
}

/// Reconstructs the sparse A/B claims and next-level claim on the verifier side.
fn verify_prefix<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<GenReducePrefix<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let (inner_message_len, message_len) = a_mat.shape();
    let (tail_len, inner_codeword_len) = b_mat.shape();
    let right_len = (1usize)
        .checked_shl(claim.point.1.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let left_len = (1usize)
        .checked_shl(claim.point.0.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if right_len != message_len
        || left_len != message_len + inner_codeword_len + tail_len
        || !inner_message_len.is_power_of_two()
        || !inner_codeword_len.is_power_of_two()
        || !tail_len.is_power_of_two()
        || !message_len.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let v_l = read_response(transcript)?;
    let lower_value = claim.value - v_l;
    let mut ok = v_l
        == xi_aligned_segment_ip(&claim.point.0, 0, &claim.point.1)
            .ok_or(Error::InvalidNumberOfVariables)?;
    let middle_litebullet = LiteBullet::new(lower_value, inner_message_len);
    let middle_reduction = middle_litebullet.verify_as_subprotocol(transcript);
    ok &= middle_reduction.ok;
    let next_generator_litebullet = LiteBullet::new(middle_reduction.a.value, inner_codeword_len);
    let next_generator_reduction = next_generator_litebullet.verify_as_subprotocol(transcript);
    ok &= next_generator_reduction.ok;
    if next_generator_reduction.a.point.len() != inner_codeword_len.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }

    let middle_left_eval = xi_aligned_segment_ip(
        &claim.point.0,
        message_len,
        &next_generator_reduction.a.point,
    )
    .ok_or(Error::InvalidNumberOfVariables)?;
    let b_claim_value = next_generator_reduction.a.value - middle_left_eval;
    let b_claim_litebullet = LiteBullet::new(b_claim_value, tail_len);
    let b_claim_reduction = b_claim_litebullet.verify_as_subprotocol(transcript);
    ok &= b_claim_reduction.ok;
    if b_claim_reduction.a.point.len() != tail_len.ilog2() as usize
        || b_claim_reduction.a.value
            != xi_aligned_segment_ip(
                &claim.point.0,
                message_len + inner_codeword_len,
                &b_claim_reduction.a.point,
            )
            .ok_or(Error::InvalidNumberOfVariables)?
    {
        ok = false;
    }
    let b_claim = SparseMatrixClaim {
        value: b_claim_reduction.b.value,
        point: (
            b_claim_reduction.b.point.clone(),
            next_generator_reduction.a.point.clone(),
        ),
    };
    let mut b_point = b_claim.point.0.clone();
    b_point.extend_from_slice(&b_claim.point.1);
    let next_generator_claim = GeneratorMatrixClaim {
        level: claim.level + 1,
        value: next_generator_reduction.b.value,
        point: (
            next_generator_reduction.b.point.clone(),
            middle_reduction.a.point.clone(),
        ),
    };
    let a_claim = SparseMatrixClaim {
        value: middle_reduction.b.value,
        point: (middle_reduction.b.point.clone(), claim.point.1.clone()),
    };
    let mut a_point = a_claim.point.0.clone();
    a_point.extend_from_slice(&a_claim.point.1);
    Ok(GenReducePrefix {
        claim,
        v_l,
        lower_value,
        ok,
        b_claim_reduction,
        middle_reduction,
        next_generator_reduction,
        a_claim,
        b_claim,
        next_generator_claim,
        a_point,
        b_point,
    })
}

/// Replays a tail level through its prefix and sparse commit phases.
pub fn prepare_tail_verifier<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<TailGenReduceVerifier<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let prefix = verify_prefix(pp, claim, transcript)?;
    let a_mat = pp
        .a_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_mat = pp
        .b_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let z_b = b_mat.commit_phase_verify(transcript);
    let z_a = a_mat.commit_phase_verify(transcript);
    Ok(TailGenReduceVerifier { prefix, z_a, z_b })
}

impl<F: PrimeField> TailGenReduceVerifier<F> {
    /// Returns the generator claim carried to the next level.
    pub fn next_generator_claim(&self) -> &GeneratorMatrixClaim<F> {
        &self.prefix.next_generator_claim
    }

    /// Returns the generator level represented by this deferred state.
    pub fn level(&self) -> usize {
        self.prefix.claim.level
    }
}

/// Verifies a deferred tail sparse reduction after commitments are read.
pub fn finalize_tail_verifier<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    state: TailGenReduceVerifier<F>,
    transcript: &mut Transcript<F>,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let TailGenReduceVerifier { prefix, z_a, z_b } = state;
    let a_mat = pp
        .a_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_mat = pp
        .b_mats
        .get(&prefix.claim.level)
        .ok_or(Error::EncodingError)?;
    let b_reduction = b_mat.reduce_phase_verify(
        transcript,
        prefix.b_claim.value,
        prefix.b_point.clone(),
        z_b,
    );
    let a_reduction = a_mat.reduce_phase_verify(
        transcript,
        prefix.a_claim.value,
        prefix.a_point.clone(),
        z_a,
    );
    let ok = prefix.ok && b_reduction.ok && a_reduction.ok;
    Ok(GenReduceResult {
        ok,
        claim: prefix.claim,
        v_l: prefix.v_l,
        v_m: prefix.lower_value,
        v_r: F::zero(),
        y: F::zero(),
        b_input_reduction: None,
        b_claim_reduction: Some(prefix.b_claim_reduction),
        middle_reduction: Some(prefix.middle_reduction),
        next_generator_reduction: Some(prefix.next_generator_reduction),
        a_claim: Some(prefix.a_claim),
        b_claim: Some(prefix.b_claim),
        next_generator_claim: Some(prefix.next_generator_claim),
        a_reduction: Some(a_reduction),
        b_reduction: Some(b_reduction),
        h_claim: None,
        s_claim: None,
        combined_eval_reduction: None,
        h_matrix: None,
        s_matrix: None,
    })
}

/// Runs the prover-side reduction and returns its remaining claims.
pub fn reduce_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    reduce_prover_with_matrix_left_point(pp, claim, transcript, true, None)
}

/// Variant of [`reduce_prover`] that optionally skips auxiliary matrix
/// materialization. When `build_s_matrix == false`, the returned
/// [`GenReduceResult`] leaves `h_matrix` / `s_matrix` empty and preserves the
/// `auxiliary_witness` fields of `a_reduction` / `b_reduction` for a caller
/// that explicitly constructs another representation.
pub fn reduce_prover_with_options<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
    build_s_matrix: bool,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    reduce_prover_with_matrix_left_point(pp, claim, transcript, build_s_matrix, None)
}

/// Runs the prover reduction with an optional fixed auxiliary-matrix left point.
pub fn reduce_prover_with_matrix_left_point<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
    build_s_matrix: bool,
    matrix_left_point: Option<&[F]>,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    // No commit hook: used by standalone callers/tests. NOTE this leaves `S_j`
    // uncommitted between the sparse commit and reduce phases, which is only
    // sound when a real commit hook is supplied (the `decide` code-switch path).
    reduce_prover_with_commit_hook(
        pp,
        claim,
        transcript,
        build_s_matrix,
        matrix_left_point,
        |_h, _s, _trans| Ok(()),
    )
}

/// Prover reduction with a `commit_hook` invoked with the materialized
/// `(H_j, S_j)` **after** the sparse commit phases (witnesses built) and
/// **before** the sparse reduce phases. The `decide` layer uses the hook to
/// encode `Enc(H_j)` / `Enc(S_j)` and push their Merkle roots into the
/// transcript, so every post-commit challenge that binds the proof to `S_j`
/// comes after the commitment, as required by `alg:genReduce`.
pub fn reduce_prover_with_commit_hook<F, C, H, Hook>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
    build_s_matrix: bool,
    matrix_left_point: Option<&[F]>,
    commit_hook: Hook,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
    Hook: FnOnce(
        Option<&DenseMatFieldCM<F>>,
        Option<&mut DenseMatFieldCM<F>>,
        &mut Transcript<F>,
    ) -> Result<(), Error>,
{
    if claim.level == pp.a_mats.len() {
        let evaluated = evaluate_generator_claim(pp, &claim)?;
        return Ok(GenReduceResult {
            ok: evaluated == claim.value,
            claim,
            v_l: evaluated,
            v_m: F::zero(),
            v_r: F::zero(),
            y: F::zero(),
            b_input_reduction: None,
            b_claim_reduction: None,
            middle_reduction: None,
            next_generator_reduction: None,
            a_claim: None,
            b_claim: None,
            next_generator_claim: None,
            a_reduction: None,
            b_reduction: None,
            h_claim: None,
            s_claim: None,
            combined_eval_reduction: None,
            h_matrix: None,
            s_matrix: None,
        });
    }

    let a_mat = pp.a_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let (inner_message_len, message_len) = a_mat.shape();
    let (tail_len, inner_codeword_len) = b_mat.shape();
    let left = xi::xi_from_challenges(&claim.point.0);
    let right = xi::xi_from_challenges(&claim.point.1);
    if right.len() != message_len
        || left.len() != message_len + inner_codeword_len + tail_len
        || !inner_message_len.is_power_of_two()
        || !inner_codeword_len.is_power_of_two()
        || !tail_len.is_power_of_two()
        || !message_len.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let l_l = &left[..message_len];
    let l_m = &left[message_len..message_len + inner_codeword_len];
    let l_r = left[message_len + inner_codeword_len..].to_vec();
    let a_right = a_mat.right_proj_vec(&right);
    let v_l = linear::inner_product_slice(l_l, &right);
    transcript.push_response(v_l);
    let lower_value = claim.value - v_l;
    let mut ok = true;

    let mut combined_left = b_mat.left_proj_vec(&l_r);
    if combined_left.len() != l_m.len()
        || combined_left.is_empty()
        || !combined_left.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    combined_left
        .iter_mut()
        .zip(l_m.iter())
        .for_each(|(target, middle)| *target += *middle);
    let gen_left = BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(
        &combined_left,
        pp,
        claim.level + 1,
    )?;
    if gen_left.len() != a_right.len() || gen_left.is_empty() || !gen_left.len().is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut middle_litebullet = LiteBullet::new(lower_value, gen_left.len());
    middle_litebullet.set_input(gen_left, a_right);
    let middle_reduction = middle_litebullet.reduce_prover(transcript);
    ok &= middle_reduction.ok;
    if !middle_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let generator_right = xi::xi_from_challenges(&middle_reduction.a.point);
    let projected_generator = BrakedownCode::<F, C, H>::gen_mat_right_proj_vec_from_level(
        &generator_right,
        pp,
        claim.level + 1,
    )?;
    if projected_generator.len() != combined_left.len()
        || projected_generator.is_empty()
        || !projected_generator.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut next_generator_litebullet =
        LiteBullet::new(middle_reduction.a.value, projected_generator.len());
    next_generator_litebullet.set_input(combined_left, projected_generator);
    let next_generator_reduction = next_generator_litebullet.reduce_prover(transcript);
    ok &= next_generator_reduction.ok;
    if !next_generator_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let b_claim_right = xi::xi_from_challenges(&next_generator_reduction.a.point);
    let b_projected = b_mat.right_proj_vec(&b_claim_right);
    if b_projected.len() != l_r.len()
        || b_projected.is_empty()
        || !b_projected.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let middle_left_eval = xi_aligned_segment_ip(
        &claim.point.0,
        message_len,
        &next_generator_reduction.a.point,
    )
    .ok_or(Error::InvalidNumberOfVariables)?;
    let b_claim_value = next_generator_reduction.a.value - middle_left_eval;
    let mut b_claim_litebullet = LiteBullet::new(b_claim_value, b_projected.len());
    b_claim_litebullet.set_input(l_r, b_projected);
    let b_claim_reduction = b_claim_litebullet.reduce_prover(transcript);
    ok &= b_claim_reduction.ok;
    if !b_claim_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let b_claim = SparseMatrixClaim {
        value: b_claim_reduction.b.value,
        point: (
            b_claim_reduction.b.point.clone(),
            next_generator_reduction.a.point.clone(),
        ),
    };
    let mut b_point = b_claim.point.0.clone();
    b_point.extend_from_slice(&b_claim.point.1);

    let next_generator_claim = GeneratorMatrixClaim {
        level: claim.level + 1,
        value: next_generator_reduction.b.value,
        point: (
            next_generator_reduction.b.point.clone(),
            middle_reduction.a.point.clone(),
        ),
    };

    let a_claim = SparseMatrixClaim {
        value: middle_reduction.b.value,
        point: (middle_reduction.b.point.clone(), claim.point.1.clone()),
    };
    let mut a_point = a_claim.point.0.clone();
    a_point.extend_from_slice(&a_claim.point.1);

    // Sparse reductions. When we materialize S_j, split each sparse reduction
    // into its commit phase (sample LogUp z and build the L/P/q witnesses) and
    // reduce phase. Invoke `commit_hook` in between so `Enc(S_j)` is fixed
    // before the post-commit reduction challenges bind the proof to it.
    // Legacy callers that do not materialize S_j keep the monolithic order.
    // The mixed BaseFold tail uses `prepare_tail_prover` / `finalize_tail_prover`
    // so its stacked commitment is inserted at this same split point.
    let (a_reduction, b_reduction, h_matrix, s_matrix) = if build_s_matrix {
        let b_commit = b_mat.commit_phase_prover(transcript, b_claim.value, b_point);
        let a_commit = a_mat.commit_phase_prover(transcript, a_claim.value, a_point);
        let h_matrix = build_h_matrix_for_level(pp, claim.level)?;
        let mut s_matrix =
            build_s_matrix_from_commits::<F, C, H>(pp, claim.level, &a_commit, &b_commit)?;
        commit_hook(Some(&h_matrix), Some(&mut s_matrix), transcript)?;
        let rebuild_s_matrix = s_matrix.data.is_empty();
        let mut b_reduction = b_mat.reduce_phase_prover(b_commit, transcript, rebuild_s_matrix);
        let mut a_reduction = a_mat.reduce_phase_prover(a_commit, transcript, rebuild_s_matrix);
        if rebuild_s_matrix {
            s_matrix =
                build_s_matrix_for_level(pp, claim.level, &mut a_reduction, &mut b_reduction)?;
        }
        (a_reduction, b_reduction, Some(h_matrix), Some(s_matrix))
    } else {
        let b_reduction = b_mat.reduce_prover(transcript, b_claim.value, b_point);
        let a_reduction = a_mat.reduce_prover(transcript, a_claim.value, a_point);
        (a_reduction, b_reduction, None, None)
    };
    ok &= b_reduction.ok && a_reduction.ok;
    if !b_reduction.ok || !a_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let (h_claim, s_claim) =
        if let (Some(h_matrix), Some(s_matrix)) = (h_matrix.as_ref(), s_matrix.as_ref()) {
            if let Some(left_point) = matrix_left_point {
                (
                    Some(matrix_claim_prover_with_left_point(
                        h_matrix, left_point, transcript,
                    )?),
                    Some(matrix_claim_prover_with_left_point(
                        s_matrix, left_point, transcript,
                    )?),
                )
            } else {
                (
                    Some(matrix_claim_prover(h_matrix, transcript)?),
                    Some(matrix_claim_prover(s_matrix, transcript)?),
                )
            }
        } else {
            (None, None)
        };
    let combined_eval_reduction =
        if let (Some(h_claim), Some(s_claim), Some(h_matrix), Some(s_matrix)) = (
            h_claim.as_ref(),
            s_claim.as_ref(),
            h_matrix.as_ref(),
            s_matrix.as_ref(),
        ) {
            let (claims, log_rows, log_cols) = build_combined_eval_protocol_claims::<F, C, H>(
                pp,
                claim.level,
                &a_reduction,
                &b_reduction,
                h_claim,
                s_claim,
            )?;
            let protocol = MultiEval::new(claims, log_rows, log_cols);
            let columns = h_matrix
                .data
                .iter()
                .chain(s_matrix.data.iter())
                .map(Vec::as_slice)
                .collect::<Vec<_>>();
            let reduction = protocol.reduce_prover_with_borrowed_columns(&columns, transcript);
            ok &= reduction.ok;
            if !reduction.ok {
                return Err(Error::InvalidCommitment);
            }
            Some(reduction)
        } else {
            None
        };

    Ok(GenReduceResult {
        ok,
        claim,
        v_l,
        v_m: lower_value,
        v_r: F::zero(),
        y: F::zero(),
        b_input_reduction: None,
        b_claim_reduction: Some(b_claim_reduction),
        middle_reduction: Some(middle_reduction),
        next_generator_reduction: Some(next_generator_reduction),
        a_claim: Some(a_claim),
        b_claim: Some(b_claim),
        next_generator_claim: Some(next_generator_claim),
        a_reduction: Some(a_reduction),
        b_reduction: Some(b_reduction),
        h_claim,
        s_claim,
        combined_eval_reduction,
        h_matrix,
        s_matrix,
    })
}

/// Replays the verifier-side reduction as a transcript subprotocol.
pub fn verify_as_subprotocol<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    verify_as_subprotocol_with_matrix_left_point(pp, claim, transcript, true, None, true)
}

/// Replays the verifier reduction with configurable matrix-claim handling.
pub fn verify_as_subprotocol_with_options<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
    read_matrix_claims: bool,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    verify_as_subprotocol_with_matrix_left_point(
        pp,
        claim,
        transcript,
        read_matrix_claims,
        None,
        true,
    )
}

/// Replays the verifier reduction with an optional fixed matrix left point.
pub fn verify_as_subprotocol_with_matrix_left_point<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
    read_matrix_claims: bool,
    matrix_left_point: Option<&[F]>,
    read_combined_eval: bool,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    verify_as_subprotocol_with_commit_hook(
        pp,
        claim,
        transcript,
        read_matrix_claims,
        matrix_left_point,
        read_combined_eval,
        |_trans| Ok(()),
    )
}

/// Verifier reduction with a `commit_hook` invoked between the sparse commit
/// phases (reading `z`) and the reduce phases. The `decide` layer uses the hook
/// to read and check the `Enc(H_j)` / `Enc(S_j)` roots pushed by the prover's
/// commit hook. Mirror of [`reduce_prover_with_commit_hook`].
pub fn verify_as_subprotocol_with_commit_hook<F, C, H, Hook>(
    pp: &BrakedownPP<F, C, H>,
    claim: GeneratorMatrixClaim<F>,
    transcript: &mut Transcript<F>,
    read_matrix_claims: bool,
    matrix_left_point: Option<&[F]>,
    read_combined_eval: bool,
    commit_hook: Hook,
) -> Result<GenReduceResult<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
    Hook: FnOnce(&mut Transcript<F>) -> Result<(), Error>,
{
    if claim.level == pp.a_mats.len() {
        let evaluated = evaluate_generator_claim(pp, &claim)?;
        return Ok(GenReduceResult {
            ok: evaluated == claim.value,
            claim,
            v_l: evaluated,
            v_m: F::zero(),
            v_r: F::zero(),
            y: F::zero(),
            b_input_reduction: None,
            b_claim_reduction: None,
            middle_reduction: None,
            next_generator_reduction: None,
            a_claim: None,
            b_claim: None,
            next_generator_claim: None,
            a_reduction: None,
            b_reduction: None,
            h_claim: None,
            s_claim: None,
            combined_eval_reduction: None,
            h_matrix: None,
            s_matrix: None,
        });
    }

    let a_mat = pp.a_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&claim.level).ok_or(Error::EncodingError)?;
    let (inner_message_len, message_len) = a_mat.shape();
    let (tail_len, inner_codeword_len) = b_mat.shape();
    let right_len = (1usize)
        .checked_shl(claim.point.1.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let left_len = (1usize)
        .checked_shl(claim.point.0.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if right_len != message_len
        || left_len != message_len + inner_codeword_len + tail_len
        || !inner_message_len.is_power_of_two()
        || !inner_codeword_len.is_power_of_two()
        || !tail_len.is_power_of_two()
        || !message_len.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let v_l = read_response(transcript)?;
    let lower_value = claim.value - v_l;
    let mut ok = v_l
        == xi_aligned_segment_ip(&claim.point.0, 0, &claim.point.1)
            .ok_or(Error::InvalidNumberOfVariables)?;

    let middle_litebullet = LiteBullet::new(lower_value, inner_message_len);
    let middle_reduction = middle_litebullet.verify_as_subprotocol(transcript);
    ok &= middle_reduction.ok;

    let next_generator_litebullet = LiteBullet::new(middle_reduction.a.value, inner_codeword_len);
    let next_generator_reduction = next_generator_litebullet.verify_as_subprotocol(transcript);
    ok &= next_generator_reduction.ok;
    if next_generator_reduction.a.point.len() != inner_codeword_len.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }

    let middle_left_eval = xi_aligned_segment_ip(
        &claim.point.0,
        message_len,
        &next_generator_reduction.a.point,
    )
    .ok_or(Error::InvalidNumberOfVariables)?;
    let b_claim_value = next_generator_reduction.a.value - middle_left_eval;
    let b_claim_litebullet = LiteBullet::new(b_claim_value, tail_len);
    let b_claim_reduction = b_claim_litebullet.verify_as_subprotocol(transcript);
    ok &= b_claim_reduction.ok;
    if b_claim_reduction.a.point.len() != tail_len.ilog2() as usize
        || b_claim_reduction.a.value
            != xi_aligned_segment_ip(
                &claim.point.0,
                message_len + inner_codeword_len,
                &b_claim_reduction.a.point,
            )
            .ok_or(Error::InvalidNumberOfVariables)?
    {
        ok = false;
    }
    let b_claim = SparseMatrixClaim {
        value: b_claim_reduction.b.value,
        point: (
            b_claim_reduction.b.point.clone(),
            next_generator_reduction.a.point.clone(),
        ),
    };
    let mut b_point = b_claim.point.0.clone();
    b_point.extend_from_slice(&b_claim.point.1);

    let next_generator_claim = GeneratorMatrixClaim {
        level: claim.level + 1,
        value: next_generator_reduction.b.value,
        point: (
            next_generator_reduction.b.point.clone(),
            middle_reduction.a.point.clone(),
        ),
    };

    let a_claim = SparseMatrixClaim {
        value: middle_reduction.b.value,
        point: (middle_reduction.b.point.clone(), claim.point.1.clone()),
    };
    let mut a_point = a_claim.point.0.clone();
    a_point.extend_from_slice(&a_claim.point.1);

    // Mirror the prover: the split (commit phase / reduce phase, with the
    // `commit_hook` reading the H_j/S_j roots in between) is used exactly when
    // the prover materialized S_j and ran the combined MultiEval. That is the
    // `read_combined_eval` path (which corresponds to the prover's
    // `build_s_matrix = true`). The mixed BaseFold tail uses the dedicated
    // deferred prepare/finalize verifier flow instead of this switch.
    let (a_reduction, b_reduction) = if read_combined_eval {
        let z_b = b_mat.commit_phase_verify(transcript);
        let z_a = a_mat.commit_phase_verify(transcript);
        commit_hook(transcript)?;
        let b_reduction = b_mat.reduce_phase_verify(transcript, b_claim.value, b_point, z_b);
        let a_reduction = a_mat.reduce_phase_verify(transcript, a_claim.value, a_point, z_a);
        (a_reduction, b_reduction)
    } else {
        let b_reduction = b_mat.verify_as_subprotocol(transcript, b_claim.value, b_point);
        let a_reduction = a_mat.verify_as_subprotocol(transcript, a_claim.value, a_point);
        (a_reduction, b_reduction)
    };
    ok &= b_reduction.ok && a_reduction.ok;
    let (h_claim, s_claim) = if read_matrix_claims {
        let (rows, h_cols) = auxiliary_matrix_shape_for_level::<F, C, H>(pp, claim.level)?;
        if let Some(left_point) = matrix_left_point {
            (
                Some(matrix_claim_verifier_with_left_point(
                    rows, h_cols, left_point, transcript,
                )?),
                Some(matrix_claim_verifier_with_left_point(
                    rows, h_cols, left_point, transcript,
                )?),
            )
        } else {
            (
                Some(matrix_claim_verifier(rows, h_cols, transcript)?),
                Some(matrix_claim_verifier(rows, h_cols, transcript)?),
            )
        }
    } else {
        (None, None)
    };
    let combined_eval_reduction =
        if let (Some(h_claim), Some(s_claim)) = (h_claim.as_ref(), s_claim.as_ref()) {
            let combined_reduction = if read_combined_eval {
                let (claims, log_rows, log_cols) = build_combined_eval_protocol_claims::<F, C, H>(
                    pp,
                    claim.level,
                    &a_reduction,
                    &b_reduction,
                    h_claim,
                    s_claim,
                )?;
                let protocol = MultiEval::new(claims, log_rows, log_cols);
                let reduction = protocol.verify_as_subprotocol(transcript);
                ok &= reduction.ok;
                Some(reduction)
            } else {
                None
            };

            // The sparse leaf claims are now bound to the committed H_j/S_j by
            // the combined MultiEval reduction (here) plus the pt-opening carry
            // authenticated in `decide::verify_recursive_code_switch`. The old
            // linear `verify_aggregate_matrix_claims` reconstruction is gone.
            combined_reduction
        } else {
            None
        };

    Ok(GenReduceResult {
        ok,
        claim,
        v_l,
        v_m: lower_value,
        v_r: F::zero(),
        y: F::zero(),
        b_input_reduction: None,
        b_claim_reduction: Some(b_claim_reduction),
        middle_reduction: Some(middle_reduction),
        next_generator_reduction: Some(next_generator_reduction),
        a_claim: Some(a_claim),
        b_claim: Some(b_claim),
        next_generator_claim: Some(next_generator_claim),
        a_reduction: Some(a_reduction),
        b_reduction: Some(b_reduction),
        h_claim,
        s_claim,
        combined_eval_reduction,
        h_matrix: None,
        s_matrix: None,
    })
}

/// Evaluates a sparse matrix directly and checks the claimed opening value.
pub fn check_sparse_claim<F>(
    matrix: &RegularSparseMatrix<F>,
    claim: &SparseMatrixClaim<F>,
) -> Result<bool, Error>
where
    F: PrimeField + Send + Sync,
{
    let row = xi::xi_from_challenges(&claim.point.0);
    let col = xi::xi_from_challenges(&claim.point.1);
    if row.len() != matrix.n || col.len() != matrix.m {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(matrix.direct_opening_value(&row, &col) == claim.value)
}

/// Precompute the Merkle trees and canonical roots for both `H_j` and
/// `[T_in | H_j]` at every Brakedown level.
///
/// The `H_j`-only oracle is used when Decide starts at level `j`; subsequent
/// rounds use the joint `[T_in | H_j]` oracle. Both are fixed public setup
/// data. Callers MUST invoke this once after `BrakedownPP::setup` finishes;
/// verifier helpers
/// (`decide::verify_recursive_code_switch`,
/// `decide_mix::aggregate::TailVerifier::verify`) bind the prover's pushed
/// roots to the cached setup roots and hard-fail if an oracle is missing, so a
/// malicious prover cannot substitute non-canonical `T_in` or `H_j` data and
/// the verifier never falls back to linear-time root rebuilding.
///
/// Encoded columns are retained only while their payload stays below the
/// configured memory budget. For larger levels, Decide re-encodes bounded
/// column batches to recover authenticated selected rows; the verifier remains
/// polylogarithmic because it only checks the stored Merkle paths.
pub fn populate_h_roots<F, C, H>(pp: &mut BrakedownPP<F, C, H>) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    ark_crypto_primitives::merkle_tree::LeafParam<C>: Default + Send,
    ark_crypto_primitives::merkle_tree::TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync + 'static,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    populate_h_roots_only(pp)
}

/// Precomputes canonical H roots for the requested auxiliary-code tail levels.
pub(crate) fn populate_h_roots_for_tail_levels<F, C, H>(
    pp: &mut BrakedownPP<F, C, H>,
    tail_levels: &[usize],
) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    ark_crypto_primitives::merkle_tree::LeafParam<C>: Default + Send,
    ark_crypto_primitives::merkle_tree::TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync + 'static,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    populate_h_roots_only(pp)?;
    populate_tail_h_star_roots(pp, Some(tail_levels))
}

/// Precomputes canonical H roots for every supported tail start level.
pub(crate) fn populate_h_roots_for_all_tail_levels<F, C, H>(
    pp: &mut BrakedownPP<F, C, H>,
) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    ark_crypto_primitives::merkle_tree::LeafParam<C>: Default + Send,
    ark_crypto_primitives::merkle_tree::TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync + 'static,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    populate_h_roots_only(pp)?;
    populate_tail_h_star_roots(pp, None)
}

/// Precomputes canonical per-level H roots without auxiliary tail roots.
fn populate_h_roots_only<F, C, H>(pp: &mut BrakedownPP<F, C, H>) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    ark_crypto_primitives::merkle_tree::LeafParam<C>: Default + Send,
    ark_crypto_primitives::merkle_tree::TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync + 'static,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    use ark_std::collections::BTreeMap;

    let mut roots: BTreeMap<usize, C::InnerDigest> = BTreeMap::new();
    let mut joint_roots: BTreeMap<usize, C::InnerDigest> = BTreeMap::new();
    let mut h_oracles = BTreeMap::new();
    let mut joint_oracles = BTreeMap::new();
    let levels: Vec<usize> = pp.a_mats.keys().copied().collect();
    for level in levels {
        // Every root is computed unconditionally: the verifier hard-requires
        // cached roots (no linear rebuild fallback), so skipping any level
        // here would make verification impossible for that level.
        let h_matrix = build_h_matrix_for_level::<F, C, H>(pp, level)?;
        let (rows, _h_cols) = h_matrix.shape;
        let mut h_data = h_matrix.data;
        let h_columns = if level > 0 {
            h_data.clone()
        } else {
            std::mem::take(&mut h_data)
        };
        let mut h_encoded = crate::pc::encode_owned_rfc_matrix_columns_without_witness::<F, C, H>(
            pp, level, h_columns, rows,
        )?;
        let h_encoded_cols = take_setup_encoded_cols_within_budget(
            &mut h_encoded.encoded_cols,
            h_encoded.n_ext_rows,
            h_encoded.n_cols,
        );
        roots.insert(level, h_encoded.commitment.root.clone());
        h_oracles.insert(
            level,
            crate::code::SetupColumnOracle {
                encoded_cols: h_encoded_cols,
                n_ext_rows: h_encoded.n_ext_rows,
                n_cols: h_encoded.n_cols,
                col_tree: h_encoded.col_tree,
            },
        );
        if level > 0 {
            let t_matrix = build_incoming_t_matrix_for_level::<F, C, H>(pp, level)?;
            let mut joint_columns = t_matrix.data;
            joint_columns.extend(h_data);
            let mut joint_encoded = crate::pc::encode_owned_rfc_matrix_columns_without_witness::<
                F,
                C,
                H,
            >(pp, level, joint_columns, rows)?;
            let joint_encoded_cols = take_setup_encoded_cols_within_budget(
                &mut joint_encoded.encoded_cols,
                joint_encoded.n_ext_rows,
                joint_encoded.n_cols,
            );
            joint_roots.insert(level, joint_encoded.commitment.root);
            joint_oracles.insert(
                level,
                crate::code::SetupColumnOracle {
                    encoded_cols: joint_encoded_cols,
                    n_ext_rows: joint_encoded.n_ext_rows,
                    n_cols: joint_encoded.n_cols,
                    col_tree: joint_encoded.col_tree,
                },
            );
        }
    }
    let terminal_level = pp.a_mats.len();
    if terminal_level > 0 {
        let terminal_t = build_incoming_t_matrix_for_level::<F, C, H>(pp, terminal_level)?;
        let rows = terminal_t.shape.0;
        let padded_cols = terminal_t.shape.1.next_power_of_two();
        let mut columns = terminal_t.data;
        columns.resize_with(padded_cols, Vec::new);
        let mut encoded = crate::pc::encode_owned_circle_rs_column_oracle::<F, C, H>(
            pp, columns, rows,
        )?;
        joint_roots.insert(terminal_level, encoded.commitment.root);
        // Preserve the setup-time terminal T oracle for the single-instance
        // merged T/W suffix. Large payloads retain only the authentication tree.
        let retained = take_setup_encoded_cols_within_budget(
            &mut encoded.encoded_cols, encoded.n_ext_rows, encoded.n_cols,
        );
        joint_oracles.insert(terminal_level, crate::code::SetupColumnOracle {
            encoded_cols: retained,
            n_ext_rows: encoded.n_ext_rows,
            n_cols: encoded.n_cols,
            col_tree: encoded.col_tree,
        });
    }
    pp.h_roots = if roots.is_empty() { None } else { Some(roots) };
    pp.h_setup_oracles = if h_oracles.is_empty() {
        None
    } else {
        Some(h_oracles)
    };
    pp.joint_setup_roots = if joint_roots.is_empty() {
        None
    } else {
        Some(joint_roots)
    };
    pp.joint_setup_oracles = if joint_oracles.is_empty() {
        None
    } else {
        Some(joint_oracles)
    };
    Ok(())
}

fn take_setup_encoded_cols_within_budget<F: PrimeField>(
    encoded_cols: &mut Vec<Vec<F>>,
    n_ext_rows: usize,
    n_cols: usize,
) -> Vec<Vec<F>> {
    let encoded_bytes = n_ext_rows
        .checked_mul(n_cols)
        .and_then(|entries| entries.checked_mul(core::mem::size_of::<F>()));
    if encoded_bytes.is_some_and(|bytes| bytes <= MAX_RETAINED_SETUP_CODEWORD_BYTES) {
        std::mem::take(encoded_cols)
    } else {
        Vec::new()
    }
}

/// Precomputes canonical stacked H-star roots for selected tail levels.
fn populate_tail_h_star_roots<F, C, H>(
    pp: &mut BrakedownPP<F, C, H>,
    requested_levels: Option<&[usize]>,
) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    ark_crypto_primitives::merkle_tree::LeafParam<C>: Default + Send,
    ark_crypto_primitives::merkle_tree::TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync + 'static,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    use ark_std::collections::BTreeMap;

    let levels: Vec<usize> = pp.a_mats.keys().copied().collect();
    // The verifier consults `tail_h_star_roots[tail_code_level]` for the
    // whole auxiliary-code suffix rooted at that tail level. Each root binds
    // H* = stack(H_tail, H_tail+1, ..., H_last) under the BaseFold auxiliary
    // code C* with message height k* = k_tail.
    let active_tail_levels = requested_levels
        .map(|requested| {
            requested
                .iter()
                .copied()
                .filter(|level| levels.contains(level))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| active_tail_levels_for_precompute(&levels));
    let mut roots = BTreeMap::new();
    for tail_level in active_tail_levels {
        let k_star = BrakedownCode::<F, C, H>::message_len_from_level(pp, tail_level)?;
        if k_star == 0 || !k_star.is_power_of_two() {
            return Err(Error::EncodingError);
        }
        let suffix_levels = levels
            .iter()
            .copied()
            .filter(|level| *level >= tail_level)
            .collect::<Vec<_>>();
        if suffix_levels.is_empty() {
            return Err(Error::EncodingError);
        }
        let mut total_rows = 0usize;
        let mut h_width_logical = 0usize;
        for level in &suffix_levels {
            let (rows, cols) = tail_auxiliary_matrix_shape_for_level::<F, C, H>(pp, *level)?;
            total_rows = total_rows.checked_add(rows).ok_or(Error::EncodingError)?;
            h_width_logical = h_width_logical.max(cols);
        }
        if total_rows > k_star {
            return Err(Error::EncodingError);
        }
        let h_width = h_width_logical.max(1);
        // Computed unconditionally: the tail verifier hard-requires the
        // cached H* root (no linear rebuild fallback).
        let mut stacked_levels = Vec::with_capacity(suffix_levels.len());
        let mut offset = 0usize;
        for level in suffix_levels {
            let matrix = build_tail_h_matrix_for_level::<F, C, H>(pp, level)?;
            if matrix.shape.1 > h_width_logical
                || offset
                    .checked_add(matrix.shape.0)
                    .ok_or(Error::EncodingError)?
                    > k_star
            {
                return Err(Error::EncodingError);
            }
            for src in &matrix.data {
                if src.len() > matrix.shape.0 {
                    return Err(Error::EncodingError);
                }
            }
            stacked_levels.push(TailRootStackedLevel {
                offset,
                rows: matrix.shape.0,
                cols: matrix.shape.1,
                data: matrix.data,
            });
            offset += matrix.shape.0;
        }
        let root = basefold_interleaved_stacked_columns_root::<F, C, H>(&TailRootStackedColumns {
            levels: stacked_levels,
            width: h_width,
            n_rows: k_star,
        })?;
        roots.insert(tail_level, root);
    }
    pp.tail_h_star_roots = if roots.is_empty() { None } else { Some(roots) };
    Ok(())
}

struct TailRootStackedLevel<F: PrimeField> {
    offset: usize,
    rows: usize,
    cols: usize,
    data: Vec<Vec<F>>,
}

struct TailRootStackedColumns<F: PrimeField> {
    levels: Vec<TailRootStackedLevel<F>>,
    width: usize,
    n_rows: usize,
}

impl<F: PrimeField> TailRootStackedColumns<F> {
    /// Materializes one logical column with zero padding to the tail height.
    fn padded_column(&self, col: usize) -> Result<Vec<F>, Error> {
        if col >= self.width {
            return Err(Error::EncodingError);
        }
        let mut column = vec![F::zero(); self.n_rows];
        for level in &self.levels {
            if col >= level.cols {
                continue;
            }
            let src = level.data.get(col).ok_or(Error::EncodingError)?;
            if src.len() > level.rows {
                return Err(Error::EncodingError);
            }
            let logical_end = level
                .offset
                .checked_add(level.rows)
                .ok_or(Error::EncodingError)?;
            if logical_end > self.n_rows {
                return Err(Error::EncodingError);
            }
            let data_end = level
                .offset
                .checked_add(src.len())
                .ok_or(Error::EncodingError)?;
            column[level.offset..data_end].copy_from_slice(src);
        }
        Ok(column)
    }
}

/// Computes the BaseFold root for stacked interleaved columns.
fn basefold_interleaved_stacked_columns_root<F, C, H>(
    columns: &TailRootStackedColumns<F>,
) -> Result<C::InnerDigest, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync + 'static,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    if columns.n_rows == 0 || columns.width == 0 || !columns.n_rows.is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let num_vars = columns.n_rows.ilog2() as usize;
    let ck = TailBasefoldPCS::<F, H>::deterministic_setup(num_vars, num_vars)?;

    #[cfg(feature = "parallel")]
    let encoded_cols = (0..columns.width)
        .into_par_iter()
        .map(|col| {
            let column = columns.padded_column(col)?;
            let evaluations = monomial_coefficients_to_boolean_evaluations_owned(column);
            TailBasefoldPCS::<F, H>::encode_evaluation_vec(&ck, evaluations)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let mut encoded_cols = Vec::with_capacity(columns.width);
    #[cfg(not(feature = "parallel"))]
    {
        for col in 0..columns.width {
            let column = columns.padded_column(col)?;
            let evaluations = monomial_coefficients_to_boolean_evaluations_owned(column);
            encoded_cols.push(TailBasefoldPCS::<F, H>::encode_evaluation_vec(
                &ck,
                evaluations,
            )?);
        }
    }

    basefold_interleaved_columns_root_from_encoded::<F, C, H>(encoded_cols)
}

/// Builds an interleaved BaseFold root from encoded columns.
fn basefold_interleaved_columns_root_from_encoded<F, C, H>(
    encoded_cols: Vec<Vec<F>>,
) -> Result<C::InnerDigest, Error>
where
    F: PrimeField + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + CanonicalSerialize + CanonicalDeserialize + Send,
    H::Parameters: Default + Sync,
    Vec<F>: core::borrow::Borrow<H::Input>,
{
    let codeword_len = encoded_cols.first().ok_or(Error::EncodingError)?.len();
    if codeword_len == 0
        || codeword_len % 2 != 0
        || encoded_cols
            .iter()
            .any(|column| column.len() != codeword_len)
    {
        return Err(Error::EncodingError);
    }
    let n_leaf_rows = codeword_len / 2;
    let col_hash_params = H::Parameters::default();
    #[cfg(feature = "parallel")]
    let merkle_leaves = (0..n_leaf_rows)
        .into_par_iter()
        .map(|row| {
            H::evaluate(
                &col_hash_params,
                basefold_interleaved_leaf_row(&encoded_cols, row),
            )
            .map(Into::into)
            .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let merkle_leaves = (0..n_leaf_rows)
        .map(|row| {
            H::evaluate(
                &col_hash_params,
                basefold_interleaved_leaf_row(&encoded_cols, row),
            )
            .map(Into::into)
            .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let leaf_hash_param = LeafParam::<C>::default();
    let two_to_one_hash_param = TwoToOneParam::<C>::default();
    let tree =
        create_tail_merkle_tree::<C>(merkle_leaves, &leaf_hash_param, &two_to_one_hash_param)?;
    Ok(tree.root())
}

/// Collects one interleaved BaseFold leaf row from encoded columns.
fn basefold_interleaved_leaf_row<F: PrimeField>(
    encoded_cols: &[Vec<F>],
    leaf_row: usize,
) -> Vec<F> {
    let left = leaf_row << 1;
    let right = left + 1;
    let mut row = Vec::with_capacity(encoded_cols.len() * 2);
    for column in encoded_cols {
        row.push(column[left]);
        row.push(column[right]);
    }
    row
}

/// Builds the Merkle tree used for a canonical tail H-star commitment.
fn create_tail_merkle_tree<C>(
    mut leaves: Vec<C::Leaf>,
    leaf_hash_param: &LeafParam<C>,
    two_to_one_hash_param: &TwoToOneParam<C>,
) -> Result<MerkleTree<C>, Error>
where
    C: Config,
    C::Leaf: Default + Clone + Send + AsRef<C::Leaf>,
{
    leaves.resize(leaves.len().next_power_of_two(), C::Leaf::default());
    MerkleTree::<C>::new(leaf_hash_param, two_to_one_hash_param, leaves)
        .map_err(|_| Error::HashingError)
}

/// Converts owned monomial coefficients into Boolean evaluations in place.
fn monomial_coefficients_to_boolean_evaluations_owned<F: PrimeField>(
    mut evaluations: Vec<F>,
) -> Vec<F> {
    debug_assert!(evaluations.len().is_power_of_two());
    let log_len = evaluations.len().ilog2() as usize;
    for bit in 0..log_len {
        let step = 1usize << bit;
        let block = step << 1;
        for chunk in evaluations.chunks_mut(block) {
            let (lower, upper) = chunk.split_at_mut(step);
            for (dst, src) in upper.iter_mut().zip(lower.iter()) {
                *dst += *src;
            }
        }
    }
    evaluations
}

/// Decide which tail levels to precompute roots for.
///
/// Reads `BRAKEFOLD_TAIL_LEVELS` (comma-separated) when set so callers who
/// know exactly which tail level their deployment uses can restrict the
/// precompute; otherwise all levels are covered. The verifier hard-requires
/// the cached root for the actual tail start level (which depends on the
/// initial claim level, not just `DECIDE_ROUND`), so restricting the set to
/// the wrong levels makes verification fail with `InvalidCommitment`.
fn active_tail_levels_for_precompute(all_levels: &[usize]) -> Vec<usize> {
    if let Ok(env) = std::env::var("BRAKEFOLD_TAIL_LEVELS") {
        let parsed: Vec<usize> = env
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|l| all_levels.contains(l))
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    all_levels.to_vec()
}

/// Builds the fixed H matrix for one generator-reduction level.
pub fn build_h_matrix_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&level).ok_or(Error::EncodingError)?;
    let (_, message_cols) = a_mat.shape();
    if message_cols == 0 {
        return Err(Error::EncodingError);
    }

    // Each sparse object is packed independently into k_j-row columns. A short
    // final column keeps its missing suffix implicit.
    let mut columns = Vec::new();
    append_reshaped_matrix_columns(&mut columns, &a_mat.values, message_cols)?;
    append_reshaped_matrix_columns(&mut columns, &a_mat.row_indices, message_cols)?;
    append_reshaped_slice_columns(&mut columns, &a_mat.multiplicities, message_cols)?;
    append_reshaped_matrix_columns(&mut columns, &b_mat.values, message_cols)?;
    append_reshaped_matrix_columns(&mut columns, &b_mat.row_indices, message_cols)?;
    append_reshaped_slice_columns(&mut columns, &b_mat.multiplicities, message_cols)?;
    implicit_zero_padded_matrix(message_cols, columns)
}

/// Builds one H block for inclusion in the auxiliary-code tail.
pub fn build_tail_h_matrix_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&level).ok_or(Error::EncodingError)?;
    let (tail_matrix_rows, message_cols) = a_mat.shape();
    let (tail_rows, inner_codeword_cols) = b_mat.shape();
    if tail_matrix_rows == 0
        || message_cols % tail_matrix_rows != 0
        || inner_codeword_cols % tail_matrix_rows != 0
        || tail_rows % tail_matrix_rows != 0
    {
        return Err(Error::EncodingError);
    }

    let mut columns = Vec::new();
    append_reshaped_matrix_columns(&mut columns, &a_mat.values, tail_matrix_rows)?;
    append_reshaped_matrix_columns(&mut columns, &a_mat.row_indices, tail_matrix_rows)?;
    append_reshaped_slice_columns(&mut columns, &a_mat.multiplicities, tail_matrix_rows)?;
    append_reshaped_matrix_columns(&mut columns, &b_mat.values, tail_matrix_rows)?;
    append_reshaped_matrix_columns(&mut columns, &b_mat.row_indices, tail_matrix_rows)?;
    append_reshaped_slice_columns(&mut columns, &b_mat.multiplicities, tail_matrix_rows)?;
    implicit_zero_padded_matrix(tail_matrix_rows, columns)
}

/// Returns the standard auxiliary matrix shape for one generator level.
pub fn auxiliary_matrix_shape_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
) -> Result<(usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&level).ok_or(Error::EncodingError)?;
    let (_, message_cols) = a_mat.shape();
    let (tail_rows, inner_codeword_cols) = b_mat.shape();
    if message_cols == 0 {
        return Err(Error::EncodingError);
    }
    let packed_width = |len: usize| -> Result<usize, Error> {
        len.checked_add(message_cols - 1)
            .map(|value| value / message_cols)
            .ok_or(Error::EncodingError)
    };
    let a_width = packed_width(
        a_mat
            .degree()
            .checked_mul(message_cols)
            .ok_or(Error::EncodingError)?,
    )?;
    let b_width = packed_width(
        b_mat
            .degree()
            .checked_mul(inner_codeword_cols)
            .ok_or(Error::EncodingError)?,
    )?;
    let cols = 2 * a_width
        + packed_width(a_mat.multiplicities.len())?
        + 2 * b_width
        + packed_width(tail_rows)?;
    Ok((message_cols, cols))
}

/// Builds the decreasing, independently padded RFC diagonal block entering a
/// non-initial Decide level.
pub fn build_incoming_t_matrix_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    if level == 0 || level > pp.a_mats.len() {
        return Err(Error::EncodingError);
    }
    let rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, level)?;
    let layers = pp.rfc_layers()?;
    let mut columns = Vec::new();
    for layer in (1..=layers).rev() {
        append_reshaped_slice_columns(&mut columns, pp.rfc_diagonal(level - 1, layer)?, rows)?;
    }
    if columns.is_empty() {
        return Err(Error::EncodingError);
    }
    implicit_zero_padded_matrix(rows, columns)
}

/// Returns the width of the incoming RFC diagonal block.
pub fn incoming_t_cols_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
) -> Result<usize, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    if level == 0 || level > pp.a_mats.len() {
        return Err(Error::EncodingError);
    }
    let rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, level)?;
    let layers = pp.rfc_layers()?;
    let mut cols = 0usize;
    for layer in 1..=layers {
        cols = cols
            .checked_add(pp.rfc_diagonal(level - 1, layer)?.len().div_ceil(rows))
            .ok_or(Error::EncodingError)?;
    }
    if cols == 0 {
        return Err(Error::EncodingError);
    }
    Ok(cols)
}

/// Returns the auxiliary matrix shape used by one tail level.
pub fn tail_auxiliary_matrix_shape_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
) -> Result<(usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&level).ok_or(Error::EncodingError)?;
    let (rows, message_cols) = a_mat.shape();
    let (tail_rows, inner_codeword_cols) = b_mat.shape();
    if rows == 0
        || message_cols % rows != 0
        || inner_codeword_cols % rows != 0
        || tail_rows % rows != 0
    {
        return Err(Error::EncodingError);
    }
    let cols = 2 * (message_cols / rows * a_mat.degree())
        + 1
        + 2 * (inner_codeword_cols / rows * b_mat.degree())
        + tail_rows / rows;
    Ok((rows, cols))
}

/// Builds the witness-dependent S matrix from completed sparse reductions.
pub fn build_s_matrix_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_reduction: &mut SparseReductionResult<F>,
    b_reduction: &mut SparseReductionResult<F>,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let (_, message_rows) = a_mat.shape();
    let a_witness = a_reduction
        .auxiliary_witness
        .take()
        .ok_or(Error::EncodingError)?;
    let b_witness = b_reduction
        .auxiliary_witness
        .take()
        .ok_or(Error::EncodingError)?;

    // S contains lookup auxiliary witnesses from the sparse protocol.
    let mut columns = Vec::new();
    append_reshaped_matrix_columns_owned(&mut columns, a_witness.lookup_values, message_rows)?;
    append_reshaped_matrix_columns_owned(&mut columns, a_witness.target_inverse, message_rows)?;
    append_reshaped_slice_columns_owned(&mut columns, a_witness.table_inverse, message_rows)?;
    append_reshaped_matrix_columns_owned(&mut columns, b_witness.lookup_values, message_rows)?;
    append_reshaped_matrix_columns_owned(&mut columns, b_witness.target_inverse, message_rows)?;
    append_reshaped_slice_columns_owned(&mut columns, b_witness.table_inverse, message_rows)?;
    implicit_zero_padded_matrix(message_rows, columns)
}

/// Build `S_j` from the sparse commit-phase witnesses after `z` is sampled but
/// before the reduction runs, so `Enc(S_j)` can be fixed before the remaining
/// binding challenges. Reads `L`/`P`/`q` by reference so the commits stay
/// usable by the reduce phase.
pub fn build_s_matrix_from_commits<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_commit: &SparseCommit<F>,
    b_commit: &SparseCommit<F>,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let (_, message_rows) = a_mat.shape();

    let mut columns = Vec::new();
    append_reshaped_matrix_columns(&mut columns, a_commit.lookup_values(), message_rows)?;
    append_reshaped_matrix_columns(&mut columns, a_commit.target_inverse(), message_rows)?;
    append_reshaped_slice_columns(&mut columns, a_commit.table_inverse(), message_rows)?;
    append_reshaped_matrix_columns(&mut columns, b_commit.lookup_values(), message_rows)?;
    append_reshaped_matrix_columns(&mut columns, b_commit.target_inverse(), message_rows)?;
    append_reshaped_slice_columns(&mut columns, b_commit.table_inverse(), message_rows)?;
    implicit_zero_padded_matrix(message_rows, columns)
}

/// Builds one S block for inclusion in the auxiliary-code tail.
pub fn build_tail_s_matrix_for_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_reduction: &mut SparseReductionResult<F>,
    b_reduction: &mut SparseReductionResult<F>,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let rows = pp.a_mats.get(&level).ok_or(Error::EncodingError)?.shape().0;
    let a_witness = a_reduction
        .auxiliary_witness
        .take()
        .ok_or(Error::EncodingError)?;
    let b_witness = b_reduction
        .auxiliary_witness
        .take()
        .ok_or(Error::EncodingError)?;
    let mut columns = Vec::new();
    append_reshaped_matrix_columns_owned(&mut columns, a_witness.lookup_values, rows)?;
    append_reshaped_matrix_columns_owned(&mut columns, a_witness.target_inverse, rows)?;
    append_reshaped_slice_columns_owned(&mut columns, a_witness.table_inverse, rows)?;
    append_reshaped_matrix_columns_owned(&mut columns, b_witness.lookup_values, rows)?;
    append_reshaped_matrix_columns_owned(&mut columns, b_witness.target_inverse, rows)?;
    append_reshaped_slice_columns_owned(&mut columns, b_witness.table_inverse, rows)?;
    implicit_zero_padded_matrix(rows, columns)
}

/// Builds the tail-specific S layout from sparse commit-phase witnesses.
fn build_tail_s_matrix_from_commits<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_commit: &SparseCommit<F>,
    b_commit: &SparseCommit<F>,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let rows = pp.a_mats.get(&level).ok_or(Error::EncodingError)?.shape().0;
    let mut columns = Vec::new();
    append_reshaped_matrix_columns(&mut columns, a_commit.lookup_values(), rows)?;
    append_reshaped_matrix_columns(&mut columns, a_commit.target_inverse(), rows)?;
    append_reshaped_slice_columns(&mut columns, a_commit.table_inverse(), rows)?;
    append_reshaped_matrix_columns(&mut columns, b_commit.lookup_values(), rows)?;
    append_reshaped_matrix_columns(&mut columns, b_commit.target_inverse(), rows)?;
    append_reshaped_slice_columns(&mut columns, b_commit.table_inverse(), rows)?;
    implicit_zero_padded_matrix(rows, columns)
}

/// Builds a logical matrix whose missing column suffixes are zero by definition.
fn implicit_zero_padded_matrix<F: PrimeField>(
    rows: usize,
    columns: Vec<Vec<F>>,
) -> Result<DenseMatFieldCM<F>, Error> {
    if rows == 0 || columns.is_empty() || columns.iter().any(|column| column.len() > rows) {
        return Err(Error::EncodingError);
    }
    Ok(DenseMatFieldCM {
        shape: (rows, columns.len()),
        data: columns,
    })
}

/// Reshape a sparse dense-representation matrix into `rows`-tall columns using
/// the **index-major (transpose)** layout: the flat index is `i * m + j` for
/// nonzero-index `i in 0..src_rows` and source-column `j in 0..m`, i.e. the
/// row-major traversal of the `src_rows × m` matrix, then chunked into
/// `rows`-tall columns.
///
/// The sparse subprotocol works over the nonzero dimension virtually padded to
/// `padded_dim(src_rows)`. With this transpose layout, those pad entries
/// (`i in [src_rows, padded_dim(src_rows))`) map to the **trailing** flat
/// positions, forming whole zero columns that are known-zero and therefore
/// **not committed** (this keeps `H_j`/`S_j` at their unpadded widths). The
/// `build_combined_eval_claims` re-split places each leaf's column weights on
/// the real-column prefix accordingly.
fn append_reshaped_matrix_columns<F: PrimeField + Send + Sync>(
    columns: &mut Vec<Vec<F>>,
    matrix: &DenseMatFieldCM<F>,
    rows: usize,
) -> Result<(), Error> {
    let src_rows = matrix.shape.0;
    if rows == 0 {
        return Err(Error::EncodingError);
    }
    for source_column in &matrix.data {
        if source_column.len() != src_rows {
            return Err(Error::EncodingError);
        }
    }
    let mut next_column = Vec::with_capacity(rows);
    for i in 0..src_rows {
        for source_column in &matrix.data {
            next_column.push(source_column[i]);
            if next_column.len() == rows {
                columns.push(std::mem::take(&mut next_column));
                next_column = Vec::with_capacity(rows);
            }
        }
    }
    if !next_column.is_empty() {
        next_column.shrink_to_fit();
        columns.push(next_column);
    }
    Ok(())
}

/// Reshapes a borrowed flat vector into fixed-height columns and appends them.
fn append_reshaped_slice_columns<F: PrimeField>(
    columns: &mut Vec<Vec<F>>,
    values: &[F],
    rows: usize,
) -> Result<(), Error> {
    if rows == 0 {
        return Err(Error::EncodingError);
    }
    columns.extend(values.chunks(rows).map(<[F]>::to_vec));
    Ok(())
}

/// Owned variant of [`append_reshaped_matrix_columns`] using the same
/// index-major (transpose) layout with the padded nonzero dimension mapped to
/// trailing (dropped) zero columns.
fn append_reshaped_matrix_columns_owned<F: PrimeField + Send + Sync>(
    columns: &mut Vec<Vec<F>>,
    matrix: DenseMatFieldCM<F>,
    rows: usize,
) -> Result<(), Error> {
    append_reshaped_matrix_columns(columns, &matrix, rows)
}

/// Reshapes an owned flat vector into fixed-height columns and appends them.
fn append_reshaped_slice_columns_owned<F: PrimeField>(
    columns: &mut Vec<Vec<F>>,
    values: Vec<F>,
    rows: usize,
) -> Result<(), Error> {
    if rows == 0 {
        return Err(Error::EncodingError);
    }
    let mut values = values.into_iter();
    while values.len() != 0 {
        let column_len = rows.min(values.len());
        let mut column = Vec::with_capacity(column_len);
        column.extend(values.by_ref().take(column_len));
        columns.push(column);
    }
    Ok(())
}

/// Reads the next prover response from the transcript.
fn read_response<F: PrimeField>(transcript: &mut Transcript<F>) -> Result<F, Error> {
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
fn read_challenge<F: PrimeField>(transcript: &mut Transcript<F>) -> Result<F, Error> {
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

/// Samples a matrix opening point and emits its claimed evaluation.
pub fn matrix_claim_prover<F>(
    matrix: &DenseMatFieldCM<F>,
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let (rows, cols) = matrix.shape;
    let left_len = log2_ceil_nonzero(rows)?;
    let right_len = log2_ceil_nonzero(cols.max(1))?;
    let left_point = (0..left_len)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let right_point = (0..right_len)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let value = matrix_claim_value(matrix, &left_point, &right_point)?;
    transcript.push_response(value);
    Ok(MatrixClaim {
        value,
        left_point,
        right_point,
    })
}

/// Builds a prover matrix claim using a fixed left point.
pub fn matrix_claim_prover_with_left_point<F>(
    matrix: &DenseMatFieldCM<F>,
    left_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let (rows, cols) = matrix.shape;
    let left_len = log2_ceil_nonzero(rows)?;
    if left_point.len() != left_len {
        return Err(Error::InvalidNumberOfVariables);
    }
    let right_len = log2_ceil_nonzero(cols.max(1))?;
    let right_point = (0..right_len)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let left_point = left_point.to_vec();
    let value = matrix_claim_value(matrix, &left_point, &right_point)?;
    transcript.push_response(value);
    Ok(MatrixClaim {
        value,
        left_point,
        right_point,
    })
}

/// Evaluates the matrix opening claim from its row and column points.
fn matrix_claim_value<F: PrimeField>(
    matrix: &DenseMatFieldCM<F>,
    left_point: &[F],
    right_point: &[F],
) -> Result<F, Error> {
    let (rows, cols) = matrix.shape;
    let left = xi::xi_from_challenges(left_point);
    let right = xi::xi_from_challenges(right_point);
    if matrix.data.len() != cols
        || left.len() < rows
        || right.len() < cols
        || matrix.data.iter().any(|column| column.len() > rows)
    {
        return Err(Error::EncodingError);
    }
    Ok(matrix
        .data
        .iter()
        .zip(right)
        .map(|(column, weight)| linear::inner_product_slice(column, &left[..column.len()]) * weight)
        .sum())
}

/// Reads and reconstructs a verifier matrix opening claim.
pub fn matrix_claim_verifier<F>(
    rows: usize,
    cols: usize,
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField,
{
    let left_len = log2_ceil_nonzero(rows)?;
    let right_len = log2_ceil_nonzero(cols.max(1))?;
    let left_point = (0..left_len)
        .map(|_| read_challenge(transcript))
        .collect::<Result<Vec<_>, _>>()?;
    let right_point = (0..right_len)
        .map(|_| read_challenge(transcript))
        .collect::<Result<Vec<_>, _>>()?;
    let value = read_response(transcript)?;
    Ok(MatrixClaim {
        value,
        left_point,
        right_point,
    })
}

/// Reads a verifier matrix claim using a fixed left point.
pub fn matrix_claim_verifier_with_left_point<F>(
    rows: usize,
    cols: usize,
    left_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField,
{
    let left_len = log2_ceil_nonzero(rows)?;
    if left_point.len() != left_len {
        return Err(Error::InvalidNumberOfVariables);
    }
    let right_len = log2_ceil_nonzero(cols.max(1))?;
    let right_point = (0..right_len)
        .map(|_| read_challenge(transcript))
        .collect::<Result<Vec<_>, _>>()?;
    let value = read_response(transcript)?;
    Ok(MatrixClaim {
        value,
        left_point: left_point.to_vec(),
        right_point,
    })
}

/// Returns the ceiling base-two logarithm of a nonzero value.
fn log2_ceil_nonzero(value: usize) -> Result<usize, Error> {
    if value == 0 {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(if value.is_power_of_two() {
        value.ilog2() as usize
    } else {
        (value - 1).ilog2() as usize + 1
    })
}

/// Turn a leaf opening (value `v`, high→low flat challenge list `full`) on a
/// source that is reshaped into `R = 2^log_rows`-tall columns at combined-`W`
/// column offset `off` with `width` columns into an [`EvalClaim`] on `W`.
fn push_reshaped_claim<F: PrimeField>(
    claims: &mut Vec<EvalClaim<F>>,
    value: F,
    full: Vec<F>,
    offset: usize,
    width: usize,
    log_rows: usize,
) -> Result<(), Error> {
    if width == 0 {
        return Err(Error::EncodingError);
    }
    let (col_challenges, row_point) = if full.len() >= log_rows {
        let split = full.len() - log_rows;
        (&full[..split], full[split..].to_vec())
    } else {
        let mut row_point = vec![F::zero(); log_rows - full.len()];
        row_point.extend_from_slice(&full);
        (&full[..0], row_point)
    };
    let xi_col = xi::xi_prefix_from_challenges(col_challenges, width);
    let mut col_weight = vec![F::zero(); offset + width];
    col_weight[offset..offset + width].copy_from_slice(&xi_col);
    claims.push(EvalClaim {
        value,
        row_point,
        col_weight,
    });
    Ok(())
}

/// Turn a sparse matrix leaf opening into an [`EvalClaim`] on the conceptual
/// combined `W`, under the **index-major (transpose)** committed layout.
///
/// The leaf opens the *padded* `(pe, pm)` block at `(point.0, point.1)` where
/// `point.0` is the nonzero-index (`e`) dimension and `point.1` the
/// source-column (`m`) dimension. With flat index `i * m + j` (`i` high, `j`
/// low), the flat challenge list high→low is `point.0 ++ point.1`. Re-splitting
/// it at `len - log_rows` yields the row point (low `log_rows` bits) and the
/// column challenges (the rest). The padded pad-rows `i in [e, pe)` reshape into
/// the trailing zero columns, so the committed real columns are exactly the
/// prefix `[0, real_width)` of the padded column tensor; hence the column weight
/// is the length-`real_width` prefix of `xi(col_challenges)` placed at `offset`.
fn push_mat_claim<F: PrimeField>(
    claims: &mut Vec<EvalClaim<F>>,
    leaf: &EvalWithPointMat<F>,
    offset: usize,
    real_width: usize,
    log_rows: usize,
) -> Result<(), Error> {
    if real_width == 0 {
        return Err(Error::EncodingError);
    }
    let mut full = leaf.point.0.clone();
    full.extend_from_slice(&leaf.point.1);
    let (col_challenges, row_point) = if full.len() >= log_rows {
        let split = full.len() - log_rows;
        (&full[..split], full[split..].to_vec())
    } else {
        let mut row_point = vec![F::zero(); log_rows - full.len()];
        row_point.extend_from_slice(&full);
        (&full[..0], row_point)
    };
    let padded_width = 1usize
        .checked_shl(col_challenges.len() as u32)
        .ok_or(Error::EncodingError)?;
    if real_width > padded_width {
        return Err(Error::EncodingError);
    }
    let col_prefix = xi::xi_prefix_from_challenges(col_challenges, real_width);
    let mut col_weight = vec![F::zero(); offset + real_width];
    col_weight[offset..offset + real_width].copy_from_slice(&col_prefix);
    claims.push(EvalClaim {
        value: leaf.value,
        row_point,
        col_weight,
    });
    Ok(())
}

/// Maps a vector opening claim into the conceptual combined matrix.
fn push_vec_claim<F: PrimeField>(
    claims: &mut Vec<EvalClaim<F>>,
    leaf: &EvalWithPointVec<F>,
    offset: usize,
    width: usize,
    log_rows: usize,
) -> Result<(), Error> {
    push_reshaped_claim(
        claims,
        leaf.value,
        leaf.point.clone(),
        offset,
        width,
        log_rows,
    )
}

/// Maps an aggregate matrix claim into the conceptual combined matrix.
fn push_aggregate_claim<F: PrimeField>(
    claims: &mut Vec<EvalClaim<F>>,
    claim: &MatrixClaim<F>,
    offset: usize,
    width: usize,
    log_rows: usize,
) -> Result<(), Error> {
    if claim.left_point.len() != log_rows {
        return Err(Error::InvalidNumberOfVariables);
    }
    let col = xi::xi_prefix_from_challenges(&claim.right_point, width);
    let mut col_weight = vec![F::zero(); offset + width];
    col_weight[offset..offset + width].copy_from_slice(&col);
    claims.push(EvalClaim {
        value: claim.value,
        row_point: claim.left_point.clone(),
        col_weight,
    });
    Ok(())
}

/// Collects all leaf and aggregate claims for the combined MultiEval protocol.
pub(crate) fn build_combined_eval_protocol_claims<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_reduction: &SparseReductionResult<F>,
    b_reduction: &SparseReductionResult<F>,
    h_claim: &MatrixClaim<F>,
    s_claim: &MatrixClaim<F>,
) -> Result<(Vec<EvalClaim<F>>, usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let (mut claims, log_rows, log_cols) =
        build_combined_eval_claims(pp, level, a_reduction, b_reduction)?;
    let (_rows, h_cols) = auxiliary_matrix_shape_for_level::<F, C, H>(pp, level)?;
    let s_cols = h_cols;
    push_aggregate_claim(&mut claims, h_claim, 0, h_cols, log_rows)?;
    push_aggregate_claim(&mut claims, s_claim, h_cols, s_cols, log_rows)?;
    Ok((claims, log_rows, log_cols))
}

/// Collects tail-layout leaf and aggregate claims using the tail's independent
/// row allocation rather than the RFC round's `k_j`-row allocation.
pub(crate) fn build_tail_combined_eval_protocol_claims<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_reduction: &SparseReductionResult<F>,
    b_reduction: &SparseReductionResult<F>,
    h_claim: &MatrixClaim<F>,
    s_claim: &MatrixClaim<F>,
) -> Result<(Vec<EvalClaim<F>>, usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let rows = pp.a_mats.get(&level).ok_or(Error::EncodingError)?.shape().0;
    let (mut claims, log_rows, log_cols) =
        build_combined_eval_claims_with_rows(pp, level, a_reduction, b_reduction, rows)?;
    let (_, h_cols) = tail_auxiliary_matrix_shape_for_level::<F, C, H>(pp, level)?;
    push_aggregate_claim(&mut claims, h_claim, 0, h_cols, log_rows)?;
    push_aggregate_claim(&mut claims, s_claim, h_cols, h_cols, log_rows)?;
    Ok((claims, log_rows, log_cols))
}

/// Build the [`EvalClaim`]s that bind every sparse leaf claim to the conceptual
/// combined, *virtually padded* matrix `W = [H_j|S_j]` (column-major,
/// `R = inner_rows` rows), for one combined `MultiEval`. Returns the leaf claims
/// plus `(log_rows, log_cols)` of `W`.
///
/// This leaf-only helper intentionally omits the aggregate `h_claim`/`s_claim`
/// openings. [`build_combined_eval_protocol_claims`] appends them in the same
/// virtual layout before constructing the protocol.
pub fn build_combined_eval_claims<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_reduction: &SparseReductionResult<F>,
    b_reduction: &SparseReductionResult<F>,
) -> Result<(Vec<EvalClaim<F>>, usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let rows = pp.a_mats.get(&level).ok_or(Error::EncodingError)?.shape().1;
    build_combined_eval_claims_with_rows(pp, level, a_reduction, b_reduction, rows)
}

fn build_combined_eval_claims_with_rows<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    a_reduction: &SparseReductionResult<F>,
    b_reduction: &SparseReductionResult<F>,
    r: usize,
) -> Result<(Vec<EvalClaim<F>>, usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let a_mat = pp.a_mats.get(&level).ok_or(Error::EncodingError)?;
    let b_mat = pp.b_mats.get(&level).ok_or(Error::EncodingError)?;
    if r == 0 || !r.is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let log_rows = r.ilog2() as usize;

    // Every sparse object is independently packed into k_j-row columns.
    let width_mat = |mat_e: usize, mat_m: usize| -> Result<usize, Error> {
        let total = mat_e.checked_mul(mat_m).ok_or(Error::EncodingError)?;
        total
            .checked_add(r - 1)
            .map(|value| value / r)
            .ok_or(Error::EncodingError)
    };
    let width_vec = |len: usize| -> Result<usize, Error> {
        len.checked_add(r - 1)
            .map(|value| value / r)
            .ok_or(Error::EncodingError)
    };

    let w_ea = width_mat(a_mat.e, a_mat.m)?;
    let w_nua = width_vec(a_mat.multiplicities.len())?;
    let w_eb = width_mat(b_mat.e, b_mat.m)?;
    let w_nub = width_vec(b_mat.multiplicities.len())?;

    let h_cols = 2 * w_ea + w_nua + 2 * w_eb + w_nub;
    let log_cols = log2_ceil_nonzero(2 * h_cols)?;

    // H-block offsets (build_h order: E^A, J^A, ν^A, E^B, J^B, ν^B).
    let off_ea = 0;
    let off_ja = off_ea + w_ea;
    let off_nua = off_ja + w_ea;
    let off_eb = off_nua + w_nua;
    let off_jb = off_eb + w_eb;
    let off_nub = off_jb + w_eb;
    // S-block offsets start after H (build_s order: L^A, P^A, q^A, L^B, P^B, q^B).
    let off_la = h_cols;
    let off_pa = off_la + w_ea;
    let off_qa = off_pa + w_ea;
    let off_lb = off_qa + w_nua;
    let off_pb = off_lb + w_eb;
    let off_qb = off_pb + w_eb;

    let mut claims = Vec::new();

    // H blocks.
    push_mat_claim(&mut claims, &a_reduction.e, off_ea, w_ea, log_rows)?;
    push_mat_claim(
        &mut claims,
        &a_reduction.target_indices,
        off_ja,
        w_ea,
        log_rows,
    )?;
    push_vec_claim(
        &mut claims,
        &a_reduction.table_multiplicities,
        off_nua,
        w_nua,
        log_rows,
    )?;
    push_mat_claim(&mut claims, &b_reduction.e, off_eb, w_eb, log_rows)?;
    push_mat_claim(
        &mut claims,
        &b_reduction.target_indices,
        off_jb,
        w_eb,
        log_rows,
    )?;
    push_vec_claim(
        &mut claims,
        &b_reduction.table_multiplicities,
        off_nub,
        w_nub,
        log_rows,
    )?;

    // S blocks. L has two openings (sparse_lookup_values and target_values).
    push_mat_claim(
        &mut claims,
        &a_reduction.sparse_lookup_values,
        off_la,
        w_ea,
        log_rows,
    )?;
    push_mat_claim(
        &mut claims,
        &a_reduction.target_values,
        off_la,
        w_ea,
        log_rows,
    )?;
    push_mat_claim(
        &mut claims,
        &a_reduction.target_inverse,
        off_pa,
        w_ea,
        log_rows,
    )?;
    push_vec_claim(
        &mut claims,
        &a_reduction.table_inverse,
        off_qa,
        w_nua,
        log_rows,
    )?;
    push_mat_claim(
        &mut claims,
        &b_reduction.sparse_lookup_values,
        off_lb,
        w_eb,
        log_rows,
    )?;
    push_mat_claim(
        &mut claims,
        &b_reduction.target_values,
        off_lb,
        w_eb,
        log_rows,
    )?;
    push_mat_claim(
        &mut claims,
        &b_reduction.target_inverse,
        off_pb,
        w_eb,
        log_rows,
    )?;
    push_vec_claim(
        &mut claims,
        &b_reduction.table_inverse,
        off_qb,
        w_nub,
        log_rows,
    )?;

    Ok((claims, log_rows, log_cols))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recursive::reduce_prover as recursive_reduce_prover;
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

    /// Converts a small integer into the test field.
    fn fr(value: u64) -> Fr {
        Fr::from(value)
    }

    #[test]
    /// Verifies k_j-row packing and canonical incoming RFC block ordering.
    fn auxiliary_matrices_use_k_j_rows_and_implicit_padding() {
        let mut pp = TestPP::new(10, 4, 4, 8, 2, 100);
        pp.setup(&mut test_rng());

        for level in 0..pp.a_mats.len() {
            let h_matrix = build_h_matrix_for_level(&pp, level).unwrap();
            let (rows, cols) = auxiliary_matrix_shape_for_level(&pp, level).unwrap();
            assert_eq!(h_matrix.shape, (rows, cols));
            assert!(h_matrix.data.iter().all(|column| column.len() <= rows));
            assert!(h_matrix.data.iter().any(|column| column.len() < rows));

            let a_mat = pp.a_mats.get(&level).unwrap();
            let b_mat = pp.b_mats.get(&level).unwrap();
            let (_, message_rows) = a_mat.shape();
            let (tail_rows, inner_codeword_rows) = b_mat.shape();
            assert_eq!(rows, message_rows);
            let expected_cols = 2 * (a_mat.degree() * message_rows).div_ceil(rows)
                + a_mat.multiplicities.len().div_ceil(rows)
                + 2 * (b_mat.degree() * inner_codeword_rows).div_ceil(rows)
                + tail_rows.div_ceil(rows);
            assert_eq!(cols, expected_cols);

            if level > 0 {
                let t_matrix = build_incoming_t_matrix_for_level(&pp, level).unwrap();
                let expected_t_cols = (1..=pp.rfc_layers().unwrap())
                    .map(|layer| {
                        pp.rfc_diagonal(level - 1, layer)
                            .unwrap()
                            .len()
                            .div_ceil(rows)
                    })
                    .sum::<usize>();
                assert_eq!(t_matrix.shape, (rows, expected_t_cols));
                assert!(t_matrix.data.iter().all(|column| column.len() <= rows));
            }
        }
    }

    #[test]
    /// Verifies that tail blocks retain their native layout instead of using k_j rows.
    fn tail_auxiliary_matrices_keep_native_rows() {
        let mut pp = TestPP::new(10, 4, 4, 8, 2, 100);
        pp.setup(&mut test_rng());

        let mut saw_distinct_layout = false;
        for level in 0..pp.a_mats.len() {
            let a_mat = pp.a_mats.get(&level).unwrap();
            let (native_rows, k_j) = a_mat.shape();
            let (standard_rows, _) = auxiliary_matrix_shape_for_level(&pp, level).unwrap();
            let (tail_rows, tail_cols) = tail_auxiliary_matrix_shape_for_level(&pp, level).unwrap();
            let tail_h = build_tail_h_matrix_for_level(&pp, level).unwrap();

            assert_eq!(standard_rows, k_j);
            assert_eq!(tail_rows, native_rows);
            assert_eq!(tail_h.shape, (tail_rows, tail_cols));
            assert!(tail_h.data.iter().all(|column| column.len() == tail_rows));
            saw_distinct_layout |= standard_rows != tail_rows;
        }
        assert!(saw_distinct_layout);
    }

    #[test]
    /// Verifies start-level H, joint T-H, and terminal T setup oracles.
    fn setup_precomputes_joint_t_h_oracles() {
        let mut pp = TestPP::new(12, 2, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        populate_h_roots(&mut pp).expect("setup oracles");

        let h_oracles = pp.h_setup_oracles.as_ref().expect("H setup oracles");
        assert_eq!(h_oracles.len(), pp.a_mats.len());
        assert_eq!(
            pp.joint_setup_oracles
                .as_ref()
                .map_or(0, |oracles| oracles.len()),
            pp.a_mats.len()
        );

        let terminal_level = pp.a_mats.len();
        let terminal_matrix =
            build_incoming_t_matrix_for_level(&pp, terminal_level).expect("terminal T matrix");
        let terminal = pp.joint_setup_oracles.as_ref().unwrap()
            .get(&terminal_level).expect("terminal T setup oracle");
        assert_eq!(terminal.n_cols, terminal_matrix.shape.1.next_power_of_two());
        assert_eq!(terminal.n_ext_rows, 2 * terminal_matrix.shape.0);
        assert_eq!(terminal.encoded_cols.len(), terminal.n_cols);
        assert_eq!(
            &terminal.col_tree.root(),
            pp.joint_setup_roots.as_ref().unwrap().get(&terminal_level).unwrap()
        );
        for (index, codeword) in terminal.encoded_cols.iter().enumerate() {
            let mut message = terminal_matrix.data.get(index).cloned().unwrap_or_default();
            message.resize(terminal_matrix.shape.0, Fr::from(0u64));
            assert_eq!(
                codeword,
                &poly_commit::linear_codes::encode_foldable_circle_rs(&message).unwrap()
            );
        }

        for level in 0..pp.a_mats.len() {
            let (rows, h_cols) = auxiliary_matrix_shape_for_level(&pp, level).unwrap();
            let h_oracle = h_oracles.get(&level).expect("H oracle");
            assert_eq!(h_oracle.n_cols, h_cols);
            assert_eq!(
                h_oracle.n_ext_rows,
                BrakedownCode::<
                    Fr,
                    MerkleTreeParams,
                    FieldToBytesColHasher<Fr, Blake2s256>,
                >::codeword_len_from_level(&pp, level)
                .unwrap()
            );
            assert!(h_oracle
                .encoded_cols
                .iter()
                .all(|column| column.len() == h_oracle.n_ext_rows));

            if level > 0 {
                let t_cols = incoming_t_cols_for_level(&pp, level).unwrap();
                let joint_oracles = pp
                    .joint_setup_oracles
                    .as_ref()
                    .expect("joint setup oracles");
                let joint_oracle = joint_oracles.get(&level).expect("joint oracle");
                assert_eq!(joint_oracle.n_cols, t_cols + h_cols);
                assert_eq!(joint_oracle.n_ext_rows, h_oracle.n_ext_rows);
                assert_eq!(rows, BrakedownCode::<
                    Fr,
                    MerkleTreeParams,
                    FieldToBytesColHasher<Fr, Blake2s256>,
                >::message_len_from_level(&pp, level)
                .unwrap());
            }
        }
    }

    #[test]
    /// Covers the `generator_reduction_outputs_sparse_and_next_claims` regression scenario.
    fn test_generator_reduction_outputs_sparse_and_next_claims() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16usize;
        let witness = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr(5 + idx as u64 * 7))
            .collect::<Vec<_>>();
        let mut recursive_transcript = Transcript::new(fr(3));
        let recursive = recursive_reduce_prover(
            &pp,
            &witness,
            n_rows,
            n_cols,
            &point,
            &mut recursive_transcript,
        )
        .expect("recursive reduction should succeed");
        let claim = recursive.rounds[0].generator_claim.clone();

        let mut transcript = Transcript::new(fr(9));
        let reduction = reduce_prover(&pp, claim.clone(), &mut transcript)
            .expect("generator reduction should succeed");
        assert!(reduction.ok);

        let a_mat = pp.a_mats.get(&claim.level).unwrap();
        let b_mat = pp.b_mats.get(&claim.level).unwrap();
        assert!(check_sparse_claim(a_mat, reduction.a_claim.as_ref().unwrap()).unwrap());
        assert!(check_sparse_claim(b_mat, reduction.b_claim.as_ref().unwrap()).unwrap());
        let next = reduction.next_generator_claim.as_ref().unwrap();
        assert_eq!(next.value, evaluate_generator_claim(&pp, next).unwrap());

        let mut verifier_transcript = transcript.clone();
        verifier_transcript.reset_pointer();
        let verified = verify_as_subprotocol(&pp, claim.clone(), &mut verifier_transcript)
            .expect("generator reduction verification should parse");
        assert!(verified.ok);
        assert_eq!(verified.a_claim, reduction.a_claim);
        assert_eq!(verified.b_claim, reduction.b_claim);
        let prover_combined = reduction.combined_eval_reduction.as_ref().unwrap();
        let verifier_combined = verified.combined_eval_reduction.as_ref().unwrap();
        assert!(prover_combined.ok);
        assert!(verifier_combined.ok);
        assert_eq!(
            verifier_combined.reduced.value,
            prover_combined.reduced.value
        );
        assert_eq!(
            verifier_combined.reduced.point,
            prover_combined.reduced.point
        );
        assert_eq!(
            verified.next_generator_claim,
            reduction.next_generator_claim
        );

        // Tampering the final proof element must be caught by the combined
        // MultiEval binding transcript.
        let mut tampered = transcript.clone();
        let last = tampered.trans_seq.len() - 1;
        match &mut tampered.trans_seq[last] {
            TransElem::Response(value) => *value += fr(1),
            _ => panic!("expected the last transcript element to be the s_claim response"),
        }
        tampered.reset_pointer();
        let tampered_verified = verify_as_subprotocol(&pp, claim, &mut tampered)
            .expect("verification should still parse a tampered transcript");
        assert!(
            !tampered_verified.ok,
            "aggregate binding must reject a non-canonical S_j opening"
        );
    }

    /// Reshape a column-major matrix `data[col]` (each column `src_rows` tall)
    /// into `r`-tall columns using the index-major (transpose) layout that
    /// `build_h`/`build_s` and `append_reshaped_matrix_columns` use: flat index
    /// `i * m + j` for `i in 0..src_rows`, `j in 0..m`, i.e. the row-major
    /// traversal of the `src_rows × m` matrix. The sparse subprotocol's virtual
    /// padding of the nonzero dimension maps to trailing whole-zero columns,
    /// which are dropped (never committed), so this returns only the real
    /// columns.
    fn pad_and_reshape(data: &[Vec<Fr>], src_rows: usize, r: usize) -> Vec<Vec<Fr>> {
        let m = data.len();
        let mut flat = Vec::with_capacity(src_rows * m);
        for i in 0..src_rows {
            for column in data.iter() {
                flat.push(column[i]);
            }
        }
        let padded_len = flat.len().next_multiple_of(r);
        flat.resize(padded_len, Fr::from(0u64));
        flat.chunks(r).map(|chunk| chunk.to_vec()).collect()
    }

    /// Reshapes a flat test vector into single-entry columns.
    fn vec_as_columns(values: &[Fr]) -> Vec<Vec<Fr>> {
        vec![values.to_vec()]
    }

    #[test]
    /// Verifies leaf claims against the virtually padded combined matrix.
    fn combined_eval_claims_match_virtually_padded_matrices() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16usize;
        let witness = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr(5 + idx as u64 * 7))
            .collect::<Vec<_>>();
        let mut recursive_transcript = Transcript::new(fr(3));
        let recursive = recursive_reduce_prover(
            &pp,
            &witness,
            n_rows,
            n_cols,
            &point,
            &mut recursive_transcript,
        )
        .expect("recursive reduction should succeed");
        let claim = recursive.rounds[0].generator_claim.clone();

        // Keep the auxiliary witnesses so we can rebuild the padded S_j blocks.
        let mut transcript = Transcript::new(fr(9));
        let reduction = reduce_prover_with_options(&pp, claim.clone(), &mut transcript, false)
            .expect("generator reduction should succeed");
        assert!(reduction.ok);

        let a_reduction = reduction.a_reduction.as_ref().unwrap();
        let b_reduction = reduction.b_reduction.as_ref().unwrap();
        let a_mat = pp.a_mats.get(&claim.level).unwrap();
        let b_mat = pp.b_mats.get(&claim.level).unwrap();
        let a_witness = a_reduction.auxiliary_witness.as_ref().unwrap();
        let b_witness = b_reduction.auxiliary_witness.as_ref().unwrap();

        let (claims, log_rows, _log_cols) =
            build_combined_eval_claims(&pp, claim.level, a_reduction, b_reduction)
                .expect("building combined eval claims should succeed");

        // Ground-truth virtually-padded W = [H_j | S_j], column-major, R tall.
        let r = 1usize << log_rows;
        let mut columns: Vec<Vec<Fr>> = Vec::new();
        // H blocks (build_h order).
        columns.extend(pad_and_reshape(&a_mat.values.data, a_mat.e, r));
        columns.extend(pad_and_reshape(&a_mat.row_indices.data, a_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&a_mat.multiplicities),
            a_mat.n,
            r,
        ));
        columns.extend(pad_and_reshape(&b_mat.values.data, b_mat.e, r));
        columns.extend(pad_and_reshape(&b_mat.row_indices.data, b_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&b_mat.multiplicities),
            b_mat.n,
            r,
        ));
        // S blocks (build_s order).
        columns.extend(pad_and_reshape(&a_witness.lookup_values.data, a_mat.e, r));
        columns.extend(pad_and_reshape(&a_witness.target_inverse.data, a_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&a_witness.table_inverse),
            a_mat.n,
            r,
        ));
        columns.extend(pad_and_reshape(&b_witness.lookup_values.data, b_mat.e, r));
        columns.extend(pad_and_reshape(&b_witness.target_inverse.data, b_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&b_witness.table_inverse),
            b_mat.n,
            r,
        ));
        for column in &columns {
            assert_eq!(column.len(), r, "every W column must be R tall");
        }

        // Every leaf EvalClaim must reproduce its value as
        // Σ_c col_weight[c] · ⟨xi(row_point), W[:,c]⟩.
        for (idx, eval_claim) in claims.iter().enumerate() {
            assert_eq!(eval_claim.row_point.len(), log_rows);
            let xi_row = xi::xi_from_challenges(&eval_claim.row_point);
            let mut acc = Fr::from(0u64);
            for (col, weight) in eval_claim.col_weight.iter().enumerate() {
                if *weight == Fr::from(0u64) {
                    continue;
                }
                acc += *weight * linear::inner_product_slice(&xi_row, &columns[col]);
            }
            assert_eq!(acc, eval_claim.value, "EvalClaim #{idx} does not match W");
        }
    }

    /// Open the column-range `[off, off+width)` of `W` at (row=`left`, col=`right`).
    fn open_block(columns: &[Vec<Fr>], off: usize, width: usize, left: &[Fr], right: &[Fr]) -> Fr {
        let xi_row = xi::xi_from_challenges(left);
        let xi_col = xi::xi_prefix_from_challenges(right, width);
        let mut value = Fr::from(0u64);
        for (t, wcol) in xi_col.iter().enumerate() {
            value += *wcol * linear::inner_product_slice(&xi_row, &columns[off + t]);
        }
        value
    }

    #[test]
    /// Verifies that one MultiEval binds leaf and aggregate claims together.
    fn combined_multi_eval_binds_leaves_and_aggregates() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16usize;
        let witness = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr(5 + idx as u64 * 7))
            .collect::<Vec<_>>();
        let mut recursive_transcript = Transcript::new(fr(3));
        let recursive = recursive_reduce_prover(
            &pp,
            &witness,
            n_rows,
            n_cols,
            &point,
            &mut recursive_transcript,
        )
        .expect("recursive reduction should succeed");
        let claim = recursive.rounds[0].generator_claim.clone();

        let mut transcript = Transcript::new(fr(9));
        let reduction = reduce_prover_with_options(&pp, claim.clone(), &mut transcript, false)
            .expect("generator reduction should succeed");
        assert!(reduction.ok);
        let a_reduction = reduction.a_reduction.as_ref().unwrap();
        let b_reduction = reduction.b_reduction.as_ref().unwrap();
        let a_mat = pp.a_mats.get(&claim.level).unwrap();
        let b_mat = pp.b_mats.get(&claim.level).unwrap();
        let a_witness = a_reduction.auxiliary_witness.as_ref().unwrap();
        let b_witness = b_reduction.auxiliary_witness.as_ref().unwrap();

        let (mut claims, log_rows, log_cols) =
            build_combined_eval_claims(&pp, claim.level, a_reduction, b_reduction).unwrap();

        // Virtually-padded W = [H_j | S_j].
        let r = 1usize << log_rows;
        let mut columns: Vec<Vec<Fr>> = Vec::new();
        columns.extend(pad_and_reshape(&a_mat.values.data, a_mat.e, r));
        columns.extend(pad_and_reshape(&a_mat.row_indices.data, a_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&a_mat.multiplicities),
            a_mat.n,
            r,
        ));
        columns.extend(pad_and_reshape(&b_mat.values.data, b_mat.e, r));
        columns.extend(pad_and_reshape(&b_mat.row_indices.data, b_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&b_mat.multiplicities),
            b_mat.n,
            r,
        ));
        let h_cols = columns.len();
        columns.extend(pad_and_reshape(&a_witness.lookup_values.data, a_mat.e, r));
        columns.extend(pad_and_reshape(&a_witness.target_inverse.data, a_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&a_witness.table_inverse),
            a_mat.n,
            r,
        ));
        columns.extend(pad_and_reshape(&b_witness.lookup_values.data, b_mat.e, r));
        columns.extend(pad_and_reshape(&b_witness.target_inverse.data, b_mat.e, r));
        columns.extend(pad_and_reshape(
            &vec_as_columns(&b_witness.table_inverse),
            b_mat.n,
            r,
        ));
        let s_cols = columns.len() - h_cols;
        assert_eq!(h_cols, s_cols);

        // Aggregate openings over padded W (as decide would produce once H_j/S_j
        // are committed padded): random points, honest values.
        let left: Vec<Fr> = (0..log_rows).map(|i| fr(13 + i as u64)).collect();
        let h_right: Vec<Fr> = (0..log2_ceil_nonzero(h_cols).unwrap())
            .map(|i| fr(101 + i as u64))
            .collect();
        let s_right: Vec<Fr> = (0..log2_ceil_nonzero(s_cols).unwrap())
            .map(|i| fr(201 + i as u64))
            .collect();
        let h_claim = MatrixClaim {
            value: open_block(&columns, 0, h_cols, &left, &h_right),
            left_point: left.clone(),
            right_point: h_right,
        };
        let s_claim = MatrixClaim {
            value: open_block(&columns, h_cols, s_cols, &left, &s_right),
            left_point: left,
            right_point: s_right,
        };
        push_aggregate_claim(&mut claims, &h_claim, 0, h_cols, log_rows).unwrap();
        push_aggregate_claim(&mut claims, &s_claim, h_cols, s_cols, log_rows).unwrap();

        // Column-major flat of W padded to 2^log_cols columns.
        let padded_cols = 1usize << log_cols;
        let mut f = Vec::with_capacity(r * padded_cols);
        for column in &columns {
            f.extend_from_slice(column);
        }
        f.resize(r * padded_cols, Fr::from(0u64));

        // One combined MultiEval over W binds all leaf + aggregate claims.
        let protocol = MultiEval::new(claims, log_rows, log_cols);
        let mut mtrans = Transcript::new(fr(77));
        let prover = protocol.reduce_prover(f.clone(), &mut mtrans);
        assert!(prover.ok, "combined MultiEval prover must be consistent");
        // Reduced claim is a genuine evaluation of W.
        let xi_pt = xi::xi_from_challenges(&prover.reduced.point);
        assert_eq!(
            linear::inner_product_slice(&f, &xi_pt),
            prover.reduced.value
        );

        let mut vtrans = mtrans.clone();
        vtrans.reset_pointer();
        let verifier = protocol.verify_as_subprotocol(&mut vtrans);
        assert!(verifier.ok, "combined MultiEval verifier must accept");
        assert_eq!(verifier.reduced.value, prover.reduced.value);
        assert_eq!(verifier.reduced.point, prover.reduced.point);
    }

    /// The whole aggregate/leaf binding reduces to a single opening at a point
    /// whose length is logarithmic in the auxiliary matrix cell count. This
    /// pins that verifier binding work is logarithmic in `rows` (the growing
    /// dimension) and never materializes the matrices.
    #[test]
    fn combined_binding_reduces_to_one_logarithmic_opening() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16usize;
        let witness = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr(5 + idx as u64 * 7))
            .collect::<Vec<_>>();
        let mut recursive_transcript = Transcript::new(fr(3));
        let recursive = recursive_reduce_prover(
            &pp,
            &witness,
            n_rows,
            n_cols,
            &point,
            &mut recursive_transcript,
        )
        .unwrap();
        let claim = recursive.rounds[0].generator_claim.clone();

        let mut transcript = Transcript::new(fr(9));
        let reduction = reduce_prover(&pp, claim.clone(), &mut transcript).unwrap();
        let combined = reduction
            .combined_eval_reduction
            .as_ref()
            .expect("standard path produces the combined MultiEval binding");
        assert!(combined.ok);

        let rows = BrakedownCode::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >::message_len_from_level(&pp, claim.level)
        .unwrap();
        let (shape_rows, h_cols) = auxiliary_matrix_shape_for_level(&pp, claim.level).unwrap();
        assert_eq!(shape_rows, rows);
        let log_rows = rows.ilog2() as usize;
        let log_cols = log2_ceil_nonzero(2 * h_cols).unwrap();

        // The binding produces exactly ONE opening claim, at a point whose length
        // is log2(rows) + log2(cols) — logarithmic in the cell count rows·2h_cols.
        assert_eq!(combined.reduced.point.len(), log_rows + log_cols);
        let cells = rows * (2 * h_cols);
        assert!(
            (combined.reduced.point.len() as u32) <= (cells as u64).ilog2() as u32 + 1,
            "reduced point must be logarithmic in the matrix cell count"
        );

        // The verifier accepts by replaying only that logarithmic reduction.
        let mut vt = transcript.clone();
        vt.reset_pointer();
        let verified = verify_as_subprotocol(&pp, claim, &mut vt).unwrap();
        assert!(verified.ok);
        assert!(verified.combined_eval_reduction.is_some());
    }
}
