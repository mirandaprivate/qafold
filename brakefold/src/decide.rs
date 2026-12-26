//! Recursive decision procedure for accumulated generator-matrix claims.

use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, Path, TwoToOneParam},
    sponge::Absorb,
};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use atomic_proof::{
    atomic_protocol::EvalWithPointVec, EvalClaim, LiteBullet, MultiEval, MultiEvalReduction,
};
use fsproof::{helper_trans::TransElem, Transcript};
use mat::{utils::linear, xi};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

use crate::{
    accumulate,
    code::{BrakedownCode, BrakedownPP},
    gen_reduce::{self, MatrixClaim},
    pc::{
        encode_foldable_rs_matrix_without_witness, encode_owned_rfc_matrix_columns_without_witness,
        encoded_column_row, EncodedColumnMatrix, EncodedMatrix,
    },
    recursive::{
        evaluate_generator_claim, reduce_selection_left_litebullet_prover, GeneratorMatrixClaim,
        RecursiveReduction,
    },
    utils::{mle_eval_from_point, xi_prefix_inner_product, SelectMat},
};

/// Number of setup columns re-encoded concurrently when the setup oracle keeps
/// only its Merkle tree. The batch bounds transient codeword memory at large
/// witness sizes while preserving useful prover parallelism.
const SETUP_ROW_REENCODE_COLUMN_BATCH: usize = 1;

/// Maximum dynamic RFC codeword payload retained after its Merkle tree is built.
///
/// Larger payloads keep only the tree and reconstruct selected rows from the
/// implicit-zero message columns after Fiat-Shamir sampling.
const MAX_RETAINED_DYNAMIC_CODEWORD_BYTES: usize = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct MatrixCommitmentInfo<C: Config> {
    pub root: C::InnerDigest,
}

/// Prover-only state retained after the early dynamic `[S_j | W_j]`
/// commitment.
pub(crate) struct CommittedSMatrix<F: PrimeField, C: Config> {
    root: C::InnerDigest,
    encoded_cols: Vec<Vec<F>>,
    n_ext_rows: usize,
    n_cols: usize,
    s_cols: usize,
    w_cols: usize,
    col_tree: MerkleTree<C>,
}

#[derive(Clone, Debug)]
pub struct LogicalRowQuery<F: PrimeField, C: Config> {
    pub setup_row: Vec<F>,
    pub dynamic_row: Vec<F>,
    pub setup_path: Path<C>,
    pub dynamic_path: Path<C>,
}

#[derive(Clone, Debug)]
pub struct RecursiveCodeSwitchProof<F: PrimeField, C: Config> {
    pub setup_commitment: MatrixCommitmentInfo<C>,
    pub dynamic_commitment: MatrixCommitmentInfo<C>,
    pub queried_rows: Vec<LogicalRowQuery<F, C>>,
}

#[derive(Clone, Debug)]
pub struct TailLogicalRowQuery<F: PrimeField, C: Config> {
    pub h_row: Vec<F>,
    pub s_row: Vec<F>,
    pub w_row: Vec<F>,
    pub folded_row: Vec<F>,
    pub h_path: Path<C>,
    pub s_path: Path<C>,
    pub w_path: Path<C>,
    pub folded_path: Vec<(Vec<u8>, Vec<u8>)>,
}

#[derive(Clone, Debug)]
pub struct TailCodeSwitch<F: PrimeField, C: Config, BFCommitment = Vec<u8>, BFProof = Vec<u8>> {
    pub h_commitment: MatrixCommitmentInfo<C>,
    pub s_commitment: MatrixCommitmentInfo<C>,
    pub w_commitment: MatrixCommitmentInfo<C>,
    pub folded_basefold_commitment: BFCommitment,
    pub folded_basefold_proof: BFProof,
    pub queried_rows: Vec<TailLogicalRowQuery<F, C>>,
}

#[derive(Clone, Debug)]
pub struct DecideRound<F: PrimeField, C: Config, BFCommitment = Vec<u8>, BFProof = Vec<u8>> {
    pub recursive_code_switch_proof: Option<RecursiveCodeSwitchProof<F, C>>,
    pub tail_code_switch: Option<TailCodeSwitch<F, C, BFCommitment, BFProof>>,
}

/// Recursive rate-1/2 Circle-RS opening of the final folded witness.
#[derive(Clone, Debug)]
pub struct TerminalRsOpening<F: PrimeField, C: Config> {
    pub reduction: RecursiveReduction<F, C>,
    pub transcript: Transcript<F>,
}

#[derive(Clone, Debug)]
pub struct DecideReduction<F: PrimeField, C: Config, BFCommitment = Vec<u8>, BFProof = Vec<u8>> {
    pub ok: bool,
    pub rounds: Vec<DecideRound<F, C, BFCommitment, BFProof>>,
    pub terminal_t_rs_opening: Option<TerminalRsOpening<F, C>>,
    pub terminal_rs_opening: Option<TerminalRsOpening<F, C>>,
}

#[derive(Clone, Debug)]
pub(crate) struct CodeSwitchCarry<F: PrimeField> {
    pub generator_claim: GeneratorMatrixClaim<F>,
    pub folded_claim: EvalWithPointVec<F>,
    pub t_claims: Vec<RfcTClaim<F>>,
    pub next_t_claim: Option<MatrixClaim<F>>,
}

#[derive(Clone, Debug)]
pub(crate) struct RfcTClaim<F: PrimeField> {
    layer: usize,
    claim: EvalWithPointVec<F>,
}

/// Samples an opening claim for an all-zero matrix.
pub(crate) fn sample_zero_matrix_claim<F>(
    rows: usize,
    cols: usize,
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let left_len = log2_ceil_nonzero(rows)?;
    let right_len = log2_ceil_nonzero(cols.max(1))?;
    let left_point = (0..left_len)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let right_point = (0..right_len)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    Ok(MatrixClaim {
        value: F::zero(),
        left_point,
        right_point,
    })
}

/// Reconstructs an all-zero matrix claim from the transcript.
pub(crate) fn read_zero_matrix_claim<F>(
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
    Ok(MatrixClaim {
        value: F::zero(),
        left_point,
        right_point,
    })
}

/// Reinterprets a vector evaluation claim as a matrix claim.
pub(crate) fn vector_claim_to_matrix_claim<F>(
    claim: &EvalWithPointVec<F>,
    rows: usize,
    cols: usize,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField,
{
    let row_log = log2_ceil_nonzero(rows)?;
    let col_log = log2_ceil_nonzero(cols.max(1))?;
    if !rows.is_power_of_two() || !cols.is_power_of_two() || claim.point.len() != row_log + col_log
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(MatrixClaim {
        value: claim.value,
        right_point: claim.point[..col_log].to_vec(),
        left_point: claim.point[col_log..].to_vec(),
    })
}

/// Derives the matrix shape represented by a folded carry vector.
pub(crate) fn folded_matrix_shape_for_carry<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    carry_level: usize,
) -> Result<(usize, usize), Error>
where
    F: PrimeField,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, carry_level)?;
    if rows == 0 || !rows.is_power_of_two() {
        return Err(Error::EncodingError);
    }
    Ok((rows, pp.alpha_inv))
}

/// Builds the claims accumulated into the logical `[T|H|S|W]` matrix.
fn merged_eval_claims<F>(
    t_claim: Option<&MatrixClaim<F>>,
    h_claim: &MatrixClaim<F>,
    s_claim: &MatrixClaim<F>,
    w_claim: &MatrixClaim<F>,
    t_cols: usize,
    h_cols: usize,
    s_cols: usize,
    w_cols: usize,
) -> Result<(Vec<EvalClaim<F>>, usize, usize, usize), Error>
where
    F: PrimeField,
{
    if (t_cols == 0) != t_claim.is_none() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let log_rows = h_claim.left_point.len();
    if s_claim.left_point.len() != log_rows
        || w_claim.left_point.len() != log_rows
        || t_claim.is_some_and(|claim| claim.left_point.len() != log_rows)
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let total_cols = t_cols
        .checked_add(h_cols)
        .and_then(|value| value.checked_add(s_cols))
        .and_then(|value| value.checked_add(w_cols))
        .ok_or(Error::EncodingError)?;
    if total_cols == 0 {
        return Err(Error::EncodingError);
    }
    let padded_cols = total_cols.next_power_of_two();
    let log_cols = padded_cols.ilog2() as usize;
    let mut claims = Vec::with_capacity(4);
    let mut offset = 0usize;
    let mut push_claim = |claim: &MatrixClaim<F>, width: usize| {
        let mut col_weight = vec![F::zero(); offset + width];
        col_weight[offset..offset + width]
            .copy_from_slice(&xi::xi_prefix_from_challenges(&claim.right_point, width));
        claims.push(EvalClaim {
            value: claim.value,
            row_point: claim.left_point.clone(),
            col_weight,
        });
        offset += width;
    };
    if let Some(claim) = t_claim {
        push_claim(claim, t_cols);
    }
    push_claim(h_claim, h_cols);
    push_claim(s_claim, s_cols);
    push_claim(w_claim, w_cols);
    Ok((claims, log_rows, log_cols, total_cols))
}

/// Converts one combined MultiEval result into a code-switch opening.
fn merged_opening_from_reduction<F>(
    reduction: &MultiEvalReduction<F>,
    log_rows: usize,
    log_cols: usize,
    total_cols: usize,
) -> Result<(F, Vec<F>, Vec<F>), Error>
where
    F: PrimeField,
{
    if !reduction.ok || reduction.reduced.point.len() != log_rows + log_cols {
        return Err(Error::InvalidCommitment);
    }
    let col_point = &reduction.reduced.point[..log_cols];
    let row_point = reduction.reduced.point[log_cols..].to_vec();
    Ok((
        reduction.reduced.value,
        row_point,
        xi::xi_prefix_from_challenges(col_point, total_cols),
    ))
}

/// The single opening of the conceptual combined matrix `W = [H_j|S_j]` produced
/// by the `gen_reduce` `MultiEval` reduction, re-expressed as a code-switch
/// opening: row point `row_point` (over the `R` message rows) and the explicit
/// `[H|S]` column-fold weights `right` (length `h_cols + s_cols`). Binding this
/// opening to the committed `H`/`S` (via the same row queries) is what makes the
/// sparse leaf claims committed-bound.
pub(crate) struct CombinedEvalOpening<F: PrimeField> {
    value: F,
    row_point: Vec<F>,
    right: Vec<F>,
}

/// Extracts the reduced combined-MultiEval opening metadata.
pub(crate) fn combined_eval_opening<F: PrimeField>(
    reduction: &MultiEvalReduction<F>,
    rows: usize,
    h_cols: usize,
    s_cols: usize,
) -> Result<CombinedEvalOpening<F>, Error> {
    if rows == 0 || !rows.is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let log_rows = rows.ilog2() as usize;
    let point = &reduction.reduced.point;
    let log_cols = point
        .len()
        .checked_sub(log_rows)
        .ok_or(Error::InvalidNumberOfVariables)?;
    // `reduced.point` is column-major with the row bits inner (low), so the
    // leading `log_cols` challenges select the column and the trailing
    // `log_rows` are the row point.
    let col_point = &point[..log_cols];
    let row_point = point[log_cols..].to_vec();
    let right = xi::xi_prefix_from_challenges(col_point, h_cols + s_cols);
    Ok(CombinedEvalOpening {
        value: reduction.reduced.value,
        row_point,
        right,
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

/// Validates that every opening claim belongs to the hybrid code sequence.
fn validate_opening_claim_levels<F>(
    claims: &[GeneratorMatrixClaim<F>],
    rs_level: usize,
) -> Result<(), Error>
where
    F: PrimeField,
{
    let largest_level = claims
        .iter()
        .map(|claim| claim.level)
        .max()
        .ok_or(Error::EncodingError)?;
    if largest_level > rs_level {
        return Err(Error::EncodingError);
    }
    Ok(())
}

/// Directly checks the terminal accumulator and untouched deeper generator claims.
fn verify_direct_generator_claims<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    terminal_claim: &GeneratorMatrixClaim<F>,
    pending: &[Option<GeneratorMatrixClaim<F>>],
    terminal_level: usize,
) -> Result<(bool, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let claims = collect_direct_generator_claims(terminal_claim, pending, terminal_level)?;
    let checked = claims.len();
    Ok((check_generator_claims_batch(pp, &claims)?, checked))
}

fn collect_direct_generator_claims<F>(
    terminal_claim: &GeneratorMatrixClaim<F>,
    pending: &[Option<GeneratorMatrixClaim<F>>],
    terminal_level: usize,
) -> Result<Vec<GeneratorMatrixClaim<F>>, Error>
where
    F: PrimeField,
{
    if terminal_claim.level != terminal_level
        || pending
            .iter()
            .take(terminal_level.saturating_add(1))
            .any(Option::is_some)
    {
        return Err(Error::EncodingError);
    }

    let mut claims = vec![terminal_claim.clone()];
    for claim in pending
        .iter()
        .skip(terminal_level.saturating_add(1))
        .flatten()
    {
        claims.push(claim.clone());
    }
    Ok(claims)
}

fn check_generator_claims_batch<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claims: &[GeneratorMatrixClaim<F>],
) -> Result<bool, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    #[cfg(feature = "parallel")]
    {
        claims
            .par_iter()
            .map(|claim| {
                evaluate_generator_claim(pp, claim).map(|evaluated| evaluated == claim.value)
            })
            .try_reduce(|| true, |left, right| Ok(left && right))
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut ok = true;
        for claim in claims {
            ok &= evaluate_generator_claim(pp, claim)? == claim.value;
        }
        Ok(ok)
    }
}

/// Runs the prover-side reduction and returns its remaining claims.
pub fn reduce_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claims: Vec<GeneratorMatrixClaim<F>>,
    transcript: &mut Transcript<F>,
) -> Result<DecideReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default + Send,
    TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let total_start = Instant::now();
    println!("Decide prover internal timings");
    println!("  initial claims={}", claims.len());
    let terminal_level = pp.a_mats.len();
    validate_opening_claim_levels(&claims, terminal_level)?;
    let mut pending = vec![None; terminal_level + 1];
    for claim in claims.iter().cloned() {
        let level = claim.level;
        if level > terminal_level || pending[level].is_some() {
            return Err(Error::EncodingError);
        }
        pending[level] = Some(claim);
    }

    let Some(start_level) = pending.iter().position(Option::is_some) else {
        return Err(Error::EncodingError);
    };
    let terminal_k = BrakedownCode::<F, C, H>::message_len_from_level(pp, terminal_level)?;
    println!("  hybrid terminal RS level={terminal_level}, k_j={terminal_k}");
    let mut current = pending[start_level].take().unwrap();
    let mut rounds = Vec::new();
    let mut ok = true;
    let mut last_folded_claim = None;
    let mut terminal_rs_encoded: Option<EncodedMatrix<F, C, H>> = None;
    let initial_w_rows = if current.level < terminal_level {
        gen_reduce::auxiliary_matrix_shape_for_level(pp, current.level)?.0
    } else {
        0
    };
    let mut w_prime_entries = vec![F::zero(); initial_w_rows * pp.alpha_inv];
    let mut w_prime_rows = initial_w_rows;
    let mut w_prime_cols = pp.alpha_inv;
    let mut w_prime_claim = if current.level < terminal_level {
        Some(sample_zero_matrix_claim(
            initial_w_rows,
            w_prime_cols,
            transcript,
        )?)
    } else {
        None
    };
    let mut t_in_claim: Option<MatrixClaim<F>> = None;

    while current.level < terminal_level {
        let round_start = Instant::now();
        let mut start = Instant::now();
        let level = current.level;
        let t_matrix = if level == start_level {
            None
        } else {
            Some(gen_reduce::build_incoming_t_matrix_for_level::<F, C, H>(
                pp, level,
            )?)
        };
        if t_matrix.is_some() != t_in_claim.is_some() {
            return Err(Error::EncodingError);
        }
        let left_point = w_prime_claim
            .as_ref()
            .ok_or(Error::EncodingError)?
            .left_point
            .clone();
        let mut s_encoded = None;
        let mut generator_reduction = gen_reduce::reduce_prover_with_commit_hook(
            pp,
            current.clone(),
            transcript,
            true,
            Some(&left_point),
            |_h, s, trans| match s {
                Some(s) => {
                    s_encoded = Some(commit_s_root::<F, C, H>(
                        pp,
                        level,
                        s,
                        &w_prime_entries,
                        w_prime_rows,
                        w_prime_cols,
                        trans,
                    )?);
                    Ok(())
                }
                None => Ok(()),
            },
        )?;
        println!(
            "  level {} gen_reduce: {:.6} s",
            current.level,
            start.elapsed().as_secs_f64()
        );
        ok &= generator_reduction.ok;
        let next_claim = generator_reduction
            .next_generator_claim
            .clone()
            .ok_or(Error::EncodingError)?;
        let h_matrix = generator_reduction
            .h_matrix
            .take()
            .ok_or(Error::EncodingError)?;
        let s_matrix = generator_reduction
            .s_matrix
            .take()
            .ok_or(Error::EncodingError)?;
        let h_claim = generator_reduction
            .h_claim
            .clone()
            .ok_or(Error::EncodingError)?;
        let s_claim = generator_reduction
            .s_claim
            .clone()
            .ok_or(Error::EncodingError)?;
        let (aux_rows, aux_h_cols) =
            gen_reduce::auxiliary_matrix_shape_for_level::<F, C, H>(pp, current.level)?;
        let pt_opening = generator_reduction
            .combined_eval_reduction
            .as_ref()
            .map(|red| combined_eval_opening(red, aux_rows, aux_h_cols, aux_h_cols))
            .transpose()?;
        start = Instant::now();
        let commits_terminal_rs_witness = current.level + 1 == terminal_level;
        let mut terminal_rs_commit_hook =
            |folded: &[F], trans: &mut Transcript<F>| -> Result<(), Error> {
                let cols = pp.alpha_inv;
                if cols == 0 || folded.len() % cols != 0 {
                    return Err(Error::EncodingError);
                }
                let rows = folded.len() / cols;
                let encoded =
                    encode_foldable_rs_matrix_without_witness::<F, C, H>(pp, folded, rows, cols)?;
                push_serialized(trans, &encoded.commitment.root)?;
                terminal_rs_encoded = Some(encoded);
                Ok(())
            };
        let (recursive_code_switch_proof, carry_claim, pt_carry_claim) =
            build_recursive_code_switch_proof(
                pp,
                current.level,
                terminal_level,
                t_matrix,
                h_matrix,
                s_matrix,
                s_encoded.ok_or(Error::EncodingError)?,
                t_in_claim.as_ref(),
                &h_claim,
                &s_claim,
                w_prime_claim.as_ref().ok_or(Error::EncodingError)?,
                &mut w_prime_entries,
                &mut w_prime_rows,
                &mut w_prime_cols,
                pt_opening.as_ref(),
                if commits_terminal_rs_witness {
                    Some(&mut terminal_rs_commit_hook)
                } else {
                    None
                },
                transcript,
            )?;
        let next_t_in_claim = carry_claim
            .as_ref()
            .and_then(|carry| carry.next_t_claim.clone())
            .ok_or(Error::EncodingError)?;
        println!(
            "  level {} recursive code-switch: {:.6} s",
            current.level,
            start.elapsed().as_secs_f64()
        );
        if let Some(a_reduction) = generator_reduction.a_reduction.as_mut() {
            a_reduction.auxiliary_witness = None;
        }
        if let Some(b_reduction) = generator_reduction.b_reduction.as_mut() {
            b_reduction.auxiliary_witness = None;
        }
        let mut reduced_claim = if let Some(existing_claim) = pending[next_claim.level].take() {
            start = Instant::now();
            let accumulation =
                accumulate::accumulate_prover(pp, &[existing_claim], &[next_claim], transcript)?;
            println!(
                "  level {} accumulation: {:.6} s",
                current.level,
                start.elapsed().as_secs_f64()
            );
            ok &= accumulation.ok;
            accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?
        } else {
            // The strided recursive PCS may not produce an accumulator claim at
            // every Brakedown level. In that case the claim reduced from the
            // upper generator matrix is carried forward by itself.
            next_claim
        };
        // Accumulate the code-switch carry claim produced from the sampled
        // rows of Enc(W_{j-1}). The final folded witness is opened through the
        // recursive RS sequence after the Brakedown generator reduction.
        if let Some(carry_claim) = carry_claim {
            last_folded_claim = Some(carry_claim.folded_claim.clone());
            w_prime_claim = Some(vector_claim_to_matrix_claim(
                &carry_claim.folded_claim,
                w_prime_rows,
                w_prime_cols,
            )?);
            start = Instant::now();
            let carry_accumulation = accumulate::accumulate_prover(
                pp,
                &[reduced_claim.clone()],
                &[carry_claim.generator_claim],
                transcript,
            )?;
            println!(
                "  level {} carry accumulation: {:.6} s",
                current.level,
                start.elapsed().as_secs_f64()
            );
            ok &= carry_accumulation.ok;
            reduced_claim = carry_accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?;
        }
        // Accumulate the MultiEval pt-opening carry that binds W(pt) (and hence
        // every sparse leaf claim) to the committed H/S. Its folded_claim is
        // unused (only the aggregate opening carries W').
        if let Some(pt_carry_claim) = pt_carry_claim {
            let pt_accumulation = accumulate::accumulate_prover(
                pp,
                &[reduced_claim.clone()],
                &[pt_carry_claim.generator_claim],
                transcript,
            )?;
            ok &= pt_accumulation.ok;
            reduced_claim = pt_accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?;
        }
        current = reduced_claim;
        t_in_claim = Some(next_t_in_claim);
        println!(
            "  total level {} decide round: {:.6} s",
            generator_reduction.claim.level,
            round_start.elapsed().as_secs_f64()
        );
        rounds.push(DecideRound {
            recursive_code_switch_proof: Some(recursive_code_switch_proof),
            tail_code_switch: None,
        });
    }

    let terminal_t_rs_opening = t_in_claim
        .as_ref()
        .map(|claim| prove_terminal_t_rs_opening(pp, terminal_level, claim))
        .transpose()?;

    let terminal_rs_opening = if start_level < terminal_level {
        let folded_claim = last_folded_claim.as_ref().ok_or(Error::InvalidCommitment)?;
        let encoded = terminal_rs_encoded.take().ok_or(Error::InvalidCommitment)?;
        if w_prime_rows
            .checked_mul(w_prime_cols)
            .ok_or(Error::EncodingError)?
            != w_prime_entries.len()
        {
            return Err(Error::EncodingError);
        }
        let mut rs_transcript = Transcript::new(F::zero());
        let rs_reduction = crate::recursive::reduce_rs_prover_compact(
            pp,
            crate::recursive::ProverInput::OwnedWitness(w_prime_entries),
            w_prime_rows,
            w_prime_cols,
            &folded_claim.point,
            crate::recursive::InitialCommitment::Owned(&encoded.commitment, encoded.cache),
            &mut rs_transcript,
        )?;
        if rs_reduction.initial_value != folded_claim.value {
            return Err(Error::InvalidCommitment);
        }
        let rs_generator_claims = rs_reduction
            .rounds
            .iter()
            .map(|round| round.generator_claim.clone())
            .collect::<Vec<_>>();
        for claim in &rs_generator_claims {
            crate::rs_gen_reduce::prove_generator_claim(claim, &mut rs_transcript)?;
        }
        Some(TerminalRsOpening {
            reduction: rs_reduction,
            transcript: rs_transcript,
        })
    } else {
        None
    };

    let direct_claims = collect_direct_generator_claims(&current, &pending, terminal_level)?;
    for claim in &direct_claims {
        if claim.level == 0 {
            ok &= evaluate_generator_claim(pp, claim)? == claim.value;
        } else {
            crate::rs_gen_reduce::prove_generator_claim(claim, transcript)?;
        }
    }
    println!("  reduced G_j MLE proofs: claims={}", direct_claims.len());
    println!(
        "  total inside decide reduce_prover: {:.6} s",
        total_start.elapsed().as_secs_f64()
    );

    Ok(DecideReduction {
        ok,
        rounds,
        terminal_t_rs_opening,
        terminal_rs_opening,
    })
}

/// DEBUG/TEST ONLY: transcript-replay shadow of the decide verifier.
///
/// This path takes no `DecideReduction` proof, so it CANNOT authenticate the
/// prover's Merkle roots (`H_j` / `S_j` / `W'_j`) or the sampled row openings
/// against them; it only replays the transcript algebra. It is NOT a sound
/// verifier and must never be used in production. Use [`verify_with_proof`],
/// which checks every root and Merkle path.
pub fn verify_as_subprotocol<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claims: Vec<GeneratorMatrixClaim<F>>,
    transcript: &mut Transcript<F>,
) -> Result<DecideReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let terminal_level = pp.a_mats.len();
    validate_opening_claim_levels(&claims, terminal_level)?;
    let mut pending = vec![None; terminal_level + 1];
    for claim in claims.iter().cloned() {
        let level = claim.level;
        if level > terminal_level || pending[level].is_some() {
            return Err(Error::EncodingError);
        }
        pending[level] = Some(claim);
    }

    let Some(start_level) = pending.iter().position(Option::is_some) else {
        return Err(Error::EncodingError);
    };
    let mut current = pending[start_level].take().unwrap();
    let mut rounds = Vec::new();
    let mut ok = true;
    let mut w_prime_claim = if current.level < terminal_level {
        let (initial_w_rows, _) = gen_reduce::auxiliary_matrix_shape_for_level(pp, current.level)?;
        Some(read_zero_matrix_claim(
            initial_w_rows,
            pp.alpha_inv,
            transcript,
        )?)
    } else {
        None
    };
    let mut t_in_claim: Option<MatrixClaim<F>> = None;

    while current.level < terminal_level {
        let generator_reduction = gen_reduce::verify_as_subprotocol_with_commit_hook(
            pp,
            current.clone(),
            transcript,
            true,
            Some(
                &w_prime_claim
                    .as_ref()
                    .ok_or(Error::EncodingError)?
                    .left_point,
            ),
            true,
            read_s_root_response,
        )?;
        ok &= generator_reduction.ok;
        let next_claim = generator_reduction
            .next_generator_claim
            .clone()
            .ok_or(Error::EncodingError)?;
        let h_claim = generator_reduction
            .h_claim
            .as_ref()
            .ok_or(Error::EncodingError)?;
        let s_claim = generator_reduction
            .s_claim
            .as_ref()
            .ok_or(Error::EncodingError)?;
        let (aux_rows, aux_h_cols) =
            gen_reduce::auxiliary_matrix_shape_for_level::<F, C, H>(pp, current.level)?;
        let pt_opening = generator_reduction
            .combined_eval_reduction
            .as_ref()
            .map(|red| combined_eval_opening(red, aux_rows, aux_h_cols, aux_h_cols))
            .transpose()?;
        let (carry_claim, pt_carry_claim) = verify_recursive_code_switch_transcript(
            pp,
            current.level,
            t_in_claim.as_ref(),
            h_claim,
            s_claim,
            w_prime_claim.as_ref().ok_or(Error::EncodingError)?,
            pt_opening.as_ref(),
            current.level + 1 == terminal_level,
            transcript,
        )?;
        let next_t_in_claim = carry_claim
            .as_ref()
            .and_then(|carry| carry.next_t_claim.clone())
            .ok_or(Error::EncodingError)?;
        let mut reduced_claim = if let Some(existing_claim) = pending[next_claim.level].take() {
            let accumulation =
                accumulate::verify_as_subprotocol(&[existing_claim], &[next_claim], transcript)?;
            ok &= accumulation.ok;
            accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?
        } else {
            // The strided recursive PCS may not produce an accumulator claim at
            // every Brakedown level. In that case the claim reduced from the
            // upper generator matrix is carried forward by itself.
            next_claim
        };
        if let Some(carry_claim) = carry_claim {
            let carry_level = current.level + 1;
            let (next_w_rows, next_w_cols) =
                folded_matrix_shape_for_carry::<F, C, H>(pp, carry_level)?;
            w_prime_claim = Some(vector_claim_to_matrix_claim(
                &carry_claim.folded_claim,
                next_w_rows,
                next_w_cols,
            )?);
            let carry_accumulation = accumulate::verify_as_subprotocol(
                &[reduced_claim.clone()],
                &[carry_claim.generator_claim],
                transcript,
            )?;
            ok &= carry_accumulation.ok;
            reduced_claim = carry_accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?;
        }
        if let Some(pt_carry_claim) = pt_carry_claim {
            let pt_accumulation = accumulate::verify_as_subprotocol(
                &[reduced_claim.clone()],
                &[pt_carry_claim.generator_claim],
                transcript,
            )?;
            ok &= pt_accumulation.ok;
            reduced_claim = pt_accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?;
        }
        current = reduced_claim;
        t_in_claim = Some(next_t_in_claim);
        rounds.push(DecideRound {
            recursive_code_switch_proof: None,
            tail_code_switch: None,
        });
    }

    if let Some(claim) = t_in_claim.as_ref() {
        ok &= check_public_incoming_t_claim(pp, terminal_level, claim)?;
    }

    let (direct_ok, _) = verify_direct_generator_claims(pp, &current, &pending, terminal_level)?;
    ok &= direct_ok;

    Ok(DecideReduction {
        ok,
        rounds,
        terminal_t_rs_opening: None,
        terminal_rs_opening: None,
    })
}

/// Verifies a complete decide proof against the accumulated generator claims.
pub fn verify_with_proof<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    claims: Vec<GeneratorMatrixClaim<F>>,
    proof: &DecideReduction<F, C>,
    transcript: &mut Transcript<F>,
) -> Result<DecideReduction<F, C>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default + Send,
    TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let verifier_total_start = Instant::now();
    let verifier_timings_enabled = std::env::var_os("BRAKEFOLD_TIMINGS").is_some();
    let terminal_level = pp.a_mats.len();
    validate_opening_claim_levels(&claims, terminal_level)?;
    let mut pending = vec![None; terminal_level + 1];
    for claim in claims.iter().cloned() {
        let level = claim.level;
        if level > terminal_level || pending[level].is_some() {
            return Err(Error::EncodingError);
        }
        pending[level] = Some(claim);
    }

    let Some(start_level) = pending.iter().position(Option::is_some) else {
        return Err(Error::EncodingError);
    };
    let mut current = pending[start_level].take().unwrap();
    let mut rounds = Vec::new();
    let mut ok = true;
    let mut proof_round_index = 0usize;
    let mut last_folded_claim = None;
    let mut w_prime_claim = if current.level < terminal_level {
        let (initial_w_rows, _) = gen_reduce::auxiliary_matrix_shape_for_level(pp, current.level)?;
        Some(read_zero_matrix_claim(
            initial_w_rows,
            pp.alpha_inv,
            transcript,
        )?)
    } else {
        None
    };
    let mut t_in_claim: Option<MatrixClaim<F>> = None;

    while current.level < terminal_level {
        let level_start = Instant::now();
        let proof_round = proof
            .rounds
            .get(proof_round_index)
            .ok_or(Error::InvalidCommitment)?;
        let recursive_code_switch_proof = proof_round
            .recursive_code_switch_proof
            .as_ref()
            .ok_or(Error::InvalidCommitment)?;
        let generator_reduction = gen_reduce::verify_as_subprotocol_with_commit_hook(
            pp,
            current.clone(),
            transcript,
            true,
            Some(
                &w_prime_claim
                    .as_ref()
                    .ok_or(Error::EncodingError)?
                    .left_point,
            ),
            true,
            |trans| {
                verify_s_root_response::<F, C>(
                    &recursive_code_switch_proof.dynamic_commitment.root,
                    trans,
                )
            },
        )?;
        ok &= generator_reduction.ok;
        let next_claim = generator_reduction
            .next_generator_claim
            .clone()
            .ok_or(Error::EncodingError)?;
        let h_claim = generator_reduction
            .h_claim
            .as_ref()
            .ok_or(Error::EncodingError)?;
        let s_claim = generator_reduction
            .s_claim
            .as_ref()
            .ok_or(Error::EncodingError)?;
        let (aux_rows, aux_h_cols) =
            gen_reduce::auxiliary_matrix_shape_for_level::<F, C, H>(pp, current.level)?;
        let pt_opening = generator_reduction
            .combined_eval_reduction
            .as_ref()
            .map(|red| combined_eval_opening(red, aux_rows, aux_h_cols, aux_h_cols))
            .transpose()?;
        let checks_terminal_rs_witness = current.level + 1 == terminal_level;
        let terminal_rs_root = if checks_terminal_rs_witness {
            Some(
                proof
                    .terminal_rs_opening
                    .as_ref()
                    .and_then(|opening| opening.reduction.rounds.first())
                    .map(|round| &round.root)
                    .ok_or(Error::InvalidCommitment)?,
            )
        } else {
            None
        };
        let mut terminal_rs_root_check = |trans: &mut Transcript<F>| -> Result<bool, Error> {
            let root = terminal_rs_root.ok_or(Error::InvalidCommitment)?;
            Ok(read_response(trans)? == serialized_field(root)?)
        };
        let (code_switch_ok, carry_claim, pt_carry_claim) = verify_recursive_code_switch(
            pp,
            current.level,
            recursive_code_switch_proof,
            t_in_claim.as_ref(),
            h_claim,
            s_claim,
            w_prime_claim.as_ref().ok_or(Error::EncodingError)?,
            pt_opening.as_ref(),
            if checks_terminal_rs_witness {
                Some(&mut terminal_rs_root_check)
            } else {
                None
            },
            transcript,
        )?;
        if verifier_timings_enabled {
            println!(
                "Decide level {} generator reduction and code switch: {:.6} s",
                current.level,
                level_start.elapsed().as_secs_f64()
            );
        }
        ok &= code_switch_ok;
        let next_t_in_claim = carry_claim
            .as_ref()
            .and_then(|carry| carry.next_t_claim.clone())
            .ok_or(Error::EncodingError)?;

        let mut reduced_claim = if let Some(existing_claim) = pending[next_claim.level].take() {
            let accumulation =
                accumulate::verify_as_subprotocol(&[existing_claim], &[next_claim], transcript)?;
            ok &= accumulation.ok;
            accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?
        } else {
            next_claim
        };
        if let Some(carry_claim) = carry_claim {
            last_folded_claim = Some(carry_claim.folded_claim.clone());
            let carry_level = current.level + 1;
            let (next_w_rows, next_w_cols) =
                folded_matrix_shape_for_carry::<F, C, H>(pp, carry_level)?;
            w_prime_claim = Some(vector_claim_to_matrix_claim(
                &carry_claim.folded_claim,
                next_w_rows,
                next_w_cols,
            )?);
            let carry_accumulation = accumulate::verify_as_subprotocol(
                &[reduced_claim.clone()],
                &[carry_claim.generator_claim],
                transcript,
            )?;
            ok &= carry_accumulation.ok;
            reduced_claim = carry_accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?;
        }
        if let Some(pt_carry_claim) = pt_carry_claim {
            let pt_accumulation = accumulate::verify_as_subprotocol(
                &[reduced_claim.clone()],
                &[pt_carry_claim.generator_claim],
                transcript,
            )?;
            ok &= pt_accumulation.ok;
            reduced_claim = pt_accumulation
                .accumulator
                .first()
                .cloned()
                .ok_or(Error::EncodingError)?;
        }
        current = reduced_claim;
        t_in_claim = Some(next_t_in_claim);
        rounds.push(DecideRound {
            recursive_code_switch_proof: None,
            tail_code_switch: None,
        });
        proof_round_index += 1;
    }

    if proof_round_index != proof.rounds.len() {
        return Err(Error::InvalidCommitment);
    }
    let terminal_t_rs_opening = if let Some(claim) = t_in_claim.as_ref() {
        let incoming_t_start = Instant::now();
        let terminal = proof
            .terminal_t_rs_opening
            .as_ref()
            .ok_or(Error::InvalidCommitment)?;
        let verified = verify_terminal_t_rs_opening(pp, terminal_level, claim, terminal)?;
        if verifier_timings_enabled {
            println!(
                "Decide terminal T RS opening replay: rounds={}, {:.6} s",
                verified.rounds.len(),
                incoming_t_start.elapsed().as_secs_f64()
            );
        }
        Some(TerminalRsOpening {
            reduction: verified,
            transcript: terminal.transcript.clone(),
        })
    } else {
        if proof.terminal_t_rs_opening.is_some() {
            return Err(Error::InvalidCommitment);
        }
        None
    };

    let terminal_rs_opening = if start_level < terminal_level {
        let terminal_rs_start = Instant::now();
        let folded_claim = last_folded_claim.as_ref().ok_or(Error::InvalidCommitment)?;
        let terminal = proof
            .terminal_rs_opening
            .as_ref()
            .ok_or(Error::InvalidCommitment)?;
        let (rows, cols) = folded_matrix_shape_for_carry::<F, C, H>(pp, terminal_level)?;
        let mut rs_transcript = terminal.transcript.clone();
        rs_transcript.reset_pointer();
        let reduction = crate::recursive::verify_rs_as_subprotocol(
            pp,
            rows,
            cols,
            &folded_claim.point,
            folded_claim.value,
            &terminal.reduction,
            &mut rs_transcript,
        )?;
        for round in &reduction.rounds {
            ok &= crate::rs_gen_reduce::verify_generator_claim(
                &round.generator_claim,
                &mut rs_transcript,
            )?;
        }
        if rs_transcript.pointer != rs_transcript.trans_seq.len() {
            return Err(Error::TranscriptError);
        }
        if verifier_timings_enabled {
            println!(
                "Decide terminal RS opening replay: rounds={}, {:.6} s",
                reduction.rounds.len(),
                terminal_rs_start.elapsed().as_secs_f64()
            );
        }
        Some(TerminalRsOpening {
            reduction,
            transcript: terminal.transcript.clone(),
        })
    } else {
        if proof.terminal_rs_opening.is_some() {
            return Err(Error::InvalidCommitment);
        }
        None
    };

    let generator_claims_to_check =
        collect_direct_generator_claims(&current, &pending, terminal_level)?;
    for claim in &generator_claims_to_check {
        if claim.level == 0 {
            ok &= evaluate_generator_claim(pp, claim)? == claim.value;
        } else {
            ok &= crate::rs_gen_reduce::verify_generator_claim(claim, transcript)?;
        }
    }
    if verifier_timings_enabled {
        println!(
            "Decide reduced generator checks: claims={}",
            generator_claims_to_check.len()
        );
        println!(
            "Decide verifier total: {:.6} s",
            verifier_total_start.elapsed().as_secs_f64()
        );
    }
    Ok(DecideReduction {
        ok,
        rounds,
        terminal_t_rs_opening,
        terminal_rs_opening,
    })
}

/// Checks the final plaintext vector against its folded evaluation claim.
pub(crate) fn verify_final_folded_vector<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    terminal_level: usize,
    folded_claim: Option<&EvalWithPointVec<F>>,
    transcript: &mut Transcript<F>,
) -> Result<bool, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    if terminal_level > pp.a_mats.len() {
        return Err(Error::EncodingError);
    }
    if terminal_level == 0 {
        return Ok(true);
    }
    let folded_claim = folded_claim.ok_or(Error::InvalidCommitment)?;
    let w_len = BrakedownCode::<F, C, H>::message_len_from_level(pp, terminal_level)?
        .checked_mul(pp.alpha_inv)
        .ok_or(Error::EncodingError)?;
    if w_len == 0 || !w_len.is_power_of_two() || folded_claim.point.len() != w_len.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut final_vector = Vec::with_capacity(w_len);
    for _ in 0..w_len {
        final_vector.push(read_response(transcript)?);
    }
    let value = mle_eval_from_point(&final_vector, &folded_claim.point)
        .ok_or(Error::InvalidNumberOfVariables)?;
    Ok(value == folded_claim.value)
}

/// Checks the final packed RFC-diagonal claim against public base data.
pub(crate) fn check_public_incoming_t_claim<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    claim: &MatrixClaim<F>,
) -> Result<bool, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let matrix = gen_reduce::build_incoming_t_matrix_for_level::<F, C, H>(pp, level)?;
    if claim.left_point.len() != matrix.shape.0.ilog2() as usize
        || claim.right_point.len() != matrix.shape.1.next_power_of_two().ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(matrix.proj_lr_challenges(&claim.left_point, &claim.right_point) == claim.value)
}

/// Opens the terminal RFC-diagonal claim under its setup-time Circle-RS commitment.
fn prove_terminal_t_rs_opening<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    claim: &MatrixClaim<F>,
) -> Result<TerminalRsOpening<F, C>, Error>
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
    let matrix = gen_reduce::build_incoming_t_matrix_for_level::<F, C, H>(pp, level)?;
    let rows = matrix.shape.0;
    let padded_cols = matrix.shape.1.next_power_of_two();
    if claim.left_point.len() != rows.ilog2() as usize
        || claim.right_point.len() != padded_cols.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let col_weights = xi::xi_from_challenges(&claim.right_point);
    #[cfg(feature = "parallel")]
    let initial_fold = (0..rows)
        .into_par_iter()
        .map(|row| {
            matrix
                .data
                .iter()
                .zip(col_weights.iter())
                .fold(F::zero(), |sum, (column, weight)| {
                    sum + column.get(row).copied().unwrap_or_else(F::zero) * *weight
                })
        })
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let initial_fold = (0..rows)
        .map(|row| {
            matrix
                .data
                .iter()
                .zip(col_weights.iter())
                .fold(F::zero(), |sum, (column, weight)| {
                    sum + column.get(row).copied().unwrap_or_else(F::zero) * *weight
                })
        })
        .collect::<Vec<_>>();

    let mut columns = matrix.data;
    columns.resize_with(padded_cols, Vec::new);
    let encoded =
        crate::pc::encode_owned_foldable_rs_columns_without_witness::<F, C, H>(pp, columns, rows)?;
    let canonical_root = pp
        .joint_setup_roots
        .as_ref()
        .and_then(|roots| roots.get(&level))
        .ok_or(Error::InvalidCommitment)?;
    if encoded.commitment.root != *canonical_root {
        return Err(Error::InvalidCommitment);
    }

    let mut point = claim.right_point.clone();
    point.extend_from_slice(&claim.left_point);
    let mut transcript = Transcript::new(F::zero());
    let reduction = crate::recursive::reduce_rs_prover_compact(
        pp,
        crate::recursive::ProverInput::InitialFold(initial_fold),
        rows,
        padded_cols,
        &point,
        crate::recursive::InitialCommitment::Owned(&encoded.commitment, encoded.cache),
        &mut transcript,
    )?;
    if reduction.initial_value != claim.value {
        return Err(Error::InvalidCommitment);
    }
    for round in &reduction.rounds {
        crate::rs_gen_reduce::prove_generator_claim(&round.generator_claim, &mut transcript)?;
    }
    Ok(TerminalRsOpening {
        reduction,
        transcript,
    })
}

/// Verifies the terminal RFC-diagonal opening without scanning the public matrix.
fn verify_terminal_t_rs_opening<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    claim: &MatrixClaim<F>,
    opening: &TerminalRsOpening<F, C>,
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
    let rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, level)?;
    let real_cols = gen_reduce::incoming_t_cols_for_level::<F, C, H>(pp, level)?;
    let padded_cols = real_cols.next_power_of_two();
    if claim.left_point.len() != rows.ilog2() as usize
        || claim.right_point.len() != padded_cols.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let canonical_root = pp
        .joint_setup_roots
        .as_ref()
        .and_then(|roots| roots.get(&level))
        .ok_or(Error::InvalidCommitment)?;
    let proof_root = opening
        .reduction
        .rounds
        .first()
        .map(|round| &round.root)
        .ok_or(Error::InvalidCommitment)?;
    if proof_root != canonical_root {
        return Err(Error::InvalidCommitment);
    }

    let mut point = claim.right_point.clone();
    point.extend_from_slice(&claim.left_point);
    let mut transcript = opening.transcript.clone();
    transcript.reset_pointer();
    let reduction = crate::recursive::verify_rs_as_subprotocol(
        pp,
        rows,
        padded_cols,
        &point,
        claim.value,
        &opening.reduction,
        &mut transcript,
    )?;
    let mut ok = true;
    for round in &reduction.rounds {
        ok &=
            crate::rs_gen_reduce::verify_generator_claim(&round.generator_claim, &mut transcript)?;
    }
    if !ok || transcript.pointer != transcript.trans_seq.len() {
        return Err(Error::InvalidCommitment);
    }
    Ok(reduction)
}

/// Authenticates one recursive code-switch proof and returns its carry claims.
pub(crate) fn verify_recursive_code_switch<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    proof: &RecursiveCodeSwitchProof<F, C>,
    t_claim: Option<&MatrixClaim<F>>,
    h_claim: &MatrixClaim<F>,
    s_claim: &MatrixClaim<F>,
    w_claim: &MatrixClaim<F>,
    pt_opening: Option<&CombinedEvalOpening<F>>,
    // Mirror of the prover-side `tail_w_root_hook`: the verifier consumes the
    // early folded-witness commitment root and checks it against the terminal
    // opening proof before replaying the carry LiteBullet.
    mut tail_w_root_check: Option<&mut dyn FnMut(&mut Transcript<F>) -> Result<bool, Error>>,
    transcript: &mut Transcript<F>,
) -> Result<(bool, Option<CodeSwitchCarry<F>>, Option<CodeSwitchCarry<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default + Send,
    TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let (_, h_cols) = gen_reduce::auxiliary_matrix_shape_for_level(pp, level)?;
    let s_cols = h_cols;
    let w_cols = pp.alpha_inv;
    let t_cols = if t_claim.is_some() {
        gen_reduce::incoming_t_cols_for_level::<F, C, H>(pp, level)?
    } else {
        0
    };
    let n_ext_rows = BrakedownCode::<F, C, H>::codeword_len_from_level(pp, level)?;
    let mut ok = true;
    // The dynamic root was consumed by the gen_reduce hook. The joint setup
    // root is fixed public data and is absorbed here.
    ok &= read_response(transcript)? == serialized_field(&proof.setup_commitment.root)?;

    // H_j pre-commit binding: the canonical roots MUST be precomputed during
    // setup (`gen_reduce::populate_h_roots`, a one-time public-parameter
    // cost). The verifier never rebuilds a root (linear work) and never
    // trusts the prover-supplied root; a missing cached root is a hard error.
    //
    // SOUNDNESS DEPENDENCY: this canonical pinning is load-bearing for the
    // transcript order. H_j's root enters the transcript only in the
    // code-switch, AFTER the sparse/LogUp/MultiEval binding challenges (unlike
    // S_j's root, which the gen_reduce commit hook places before them). That
    // late order is sound only because this check forces the root to the
    // setup-derived canonical value, leaving an adaptive prover no freedom. If
    // this check is weakened, H_j's commitment must move into the gen_reduce
    // commit hook next to S_j's.
    let canonical = if t_cols == 0 {
        pp.h_roots.as_ref()
    } else {
        pp.joint_setup_roots.as_ref()
    }
    .and_then(|roots| roots.get(&level))
    .ok_or(Error::InvalidCommitment)?;
    ok &= *canonical == proof.setup_commitment.root;

    let (merged_claims, log_rows, log_cols, total_cols) = merged_eval_claims(
        t_claim, h_claim, s_claim, w_claim, t_cols, h_cols, s_cols, w_cols,
    )?;
    let merged_reduction =
        MultiEval::new(merged_claims, log_rows, log_cols).verify_as_subprotocol(transcript);
    let (merged_value, merged_left_point, folding_right) =
        merged_opening_from_reduction(&merged_reduction, log_rows, log_cols, total_cols)?;

    let selection_seed = read_challenge(transcript)?;
    let num_query = recursive_code_switch_query_count(pp, level, n_ext_rows)?;
    let selection = SelectMat::sample(num_query, n_ext_rows, selection_seed);
    if proof.queried_rows.len() != selection.n_rows {
        return Err(Error::InvalidCommitment);
    }

    let col_hash_params = H::Parameters::default();
    let leaf_hash_param = LeafParam::<C>::default();
    let two_to_one_hash_param = TwoToOneParam::<C>::default();
    #[cfg(feature = "parallel")]
    let iota = proof
        .queried_rows
        .par_iter()
        .zip(selection.selected_indices.par_iter())
        .map(|(query, expected_row)| {
            verify_logical_row_query_and_iota::<F, C, H>(
                query,
                *expected_row,
                t_cols,
                h_cols,
                s_cols,
                w_cols,
                proof,
                &folding_right,
                &col_hash_params,
                &leaf_hash_param,
                &two_to_one_hash_param,
            )
        })
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let iota = proof
        .queried_rows
        .iter()
        .zip(selection.selected_indices.iter())
        .map(|(query, expected_row)| {
            verify_logical_row_query_and_iota::<F, C, H>(
                query,
                *expected_row,
                t_cols,
                h_cols,
                s_cols,
                w_cols,
                proof,
                &folding_right,
                &col_hash_params,
                &leaf_hash_param,
                &two_to_one_hash_param,
            )
        })
        .collect::<Result<Vec<_>, Error>>()?;
    for computed in &iota {
        ok &= read_response(transcript)? == *computed;
    }
    // Consume and check the early folded-witness root before replaying the
    // carry LiteBullet challenges.
    if let Some(check) = tail_w_root_check.as_mut() {
        ok &= check(transcript)?;
    }
    // Mirror prover: the carry-to-G helper runs at every round including the
    // last, since the prover folds in message space (works uniformly for
    // both Brakedown recursive levels and the base RS level).
    let mut carry_claim = Some(verify_code_switch_carry_claim(
        pp,
        level,
        &selection,
        &iota,
        merged_value,
        &merged_left_point,
        transcript,
    )?);

    // Second (pt) opening: re-fold the SAME already-authenticated rows by the
    // MultiEval pt column weights and verify the extra carry.
    let pt_carry_claim = if let Some(pt) = pt_opening {
        if pt.right.len() != h_cols + s_cols {
            return Err(Error::InvalidNumberOfVariables);
        }
        let mut right_pt_full = vec![F::zero(); t_cols];
        right_pt_full.extend_from_slice(&pt.right);
        right_pt_full.resize(t_cols + h_cols + s_cols + w_cols, F::zero());
        let iota_pt = proof
            .queried_rows
            .iter()
            .map(|query| logical_row_inner_product(query, t_cols, h_cols, s_cols, &right_pt_full))
            .collect::<Result<Vec<_>, Error>>()?;
        for computed in &iota_pt {
            ok &= read_response(transcript)? == *computed;
        }
        Some(verify_code_switch_carry_claim(
            pp,
            level,
            &selection,
            &iota_pt,
            pt.value,
            &pt.row_point,
            transcript,
        )?)
    } else {
        None
    };
    let mut all_t_claims = carry_claim
        .as_ref()
        .map(|carry| carry.t_claims.clone())
        .unwrap_or_default();
    if let Some(carry) = &pt_carry_claim {
        all_t_claims.extend(carry.t_claims.iter().cloned());
    }
    let next_t_claim = reduce_packed_t_claims_verifier(pp, level, &all_t_claims, transcript)?;
    if let Some(carry) = carry_claim.as_mut() {
        carry.next_t_claim = Some(next_t_claim);
    }
    Ok((ok, carry_claim, pt_carry_claim))
}

/// Replays one recursive code switch from transcript data without a proof object.
pub(crate) fn verify_recursive_code_switch_transcript<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    t_claim: Option<&MatrixClaim<F>>,
    h_claim: &MatrixClaim<F>,
    s_claim: &MatrixClaim<F>,
    w_claim: &MatrixClaim<F>,
    pt_opening: Option<&CombinedEvalOpening<F>>,
    // `decide_mix` last-phase-1-round: consume the early tail-w BaseFold root
    // response pushed by the prover before the carry LiteBullet (transcript-
    // only path; the root value is checked in `verify_recursive_code_switch`).
    expect_tail_w_root: bool,
    transcript: &mut Transcript<F>,
) -> Result<(Option<CodeSwitchCarry<F>>, Option<CodeSwitchCarry<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let (_, h_cols) = gen_reduce::auxiliary_matrix_shape_for_level(pp, level)?;
    let s_cols = h_cols;
    let w_cols = pp.alpha_inv;
    let t_cols = if t_claim.is_some() {
        gen_reduce::incoming_t_cols_for_level::<F, C, H>(pp, level)?
    } else {
        0
    };
    // The dynamic root was consumed by the gen_reduce hook.
    read_response(transcript)?;
    let (merged_claims, log_rows, log_cols, total_cols) = merged_eval_claims(
        t_claim, h_claim, s_claim, w_claim, t_cols, h_cols, s_cols, w_cols,
    )?;
    let merged_reduction =
        MultiEval::new(merged_claims, log_rows, log_cols).verify_as_subprotocol(transcript);
    let (merged_value, merged_left_point, _) =
        merged_opening_from_reduction(&merged_reduction, log_rows, log_cols, total_cols)?;
    let n_ext_rows = BrakedownCode::<F, C, H>::codeword_len_from_level(pp, level)?;
    let selection_seed = read_challenge(transcript)?;
    let num_query = recursive_code_switch_query_count(pp, level, n_ext_rows)?;
    let selected = SelectMat::sample(num_query, n_ext_rows, selection_seed);
    let mut iota = Vec::with_capacity(selected.n_rows);
    for _ in 0..selected.n_rows {
        iota.push(read_response(transcript)?);
    }
    if expect_tail_w_root {
        read_response(transcript)?;
    }
    let mut carry_claim = Some(verify_code_switch_carry_claim(
        pp,
        level,
        &selected,
        &iota,
        merged_value,
        &merged_left_point,
        transcript,
    )?);
    // Second (pt) opening: this transcript-only path reads the pushed `iota_pt`
    // values and verifies the extra carry (row/Merkle authentication happens in
    // the full `verify_recursive_code_switch`).
    let pt_carry_claim = if let Some(pt) = pt_opening {
        let mut iota_pt = Vec::with_capacity(selected.n_rows);
        for _ in 0..selected.n_rows {
            iota_pt.push(read_response(transcript)?);
        }
        Some(verify_code_switch_carry_claim(
            pp,
            level,
            &selected,
            &iota_pt,
            pt.value,
            &pt.row_point,
            transcript,
        )?)
    } else {
        None
    };
    let mut all_t_claims = carry_claim
        .as_ref()
        .map(|carry| carry.t_claims.clone())
        .unwrap_or_default();
    if let Some(carry) = &pt_carry_claim {
        all_t_claims.extend(carry.t_claims.iter().cloned());
    }
    let next_t_claim = reduce_packed_t_claims_verifier(pp, level, &all_t_claims, transcript)?;
    if let Some(carry) = carry_claim.as_mut() {
        carry.next_t_claim = Some(next_t_claim);
    }
    Ok((carry_claim, pt_carry_claim))
}

/// Proves the generator claim induced by a code-switch carry vector.
pub(crate) fn prove_code_switch_carry_claim<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    selection: &SelectMat<F>,
    iota: &[F],
    folded_vector: &[F],
    merged_value: F,
    merged_left_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<CodeSwitchCarry<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let message_len = BrakedownCode::<F, C, H>::message_len_from_level(pp, source_level)?;
    let n_ext_rows = BrakedownCode::<F, C, H>::codeword_len_from_level(pp, source_level)?;
    if folded_vector.len() != message_len
        || selection.n_cols != n_ext_rows
        || iota.len() != selection.n_rows
        || message_len == 0
        || !message_len.is_power_of_two()
        || n_ext_rows == 0
        || !n_ext_rows.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    if merged_left_point.len() != message_len.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }

    let selection_log = if selection.n_rows <= 1 {
        0
    } else {
        (selection.n_rows - 1).ilog2() as usize + 1
    };
    let selection_left_point = (0..selection_log)
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let selection_left = xi::xi_prefix_from_challenges(&selection_left_point, selection.n_rows);
    let pi_left = selection.proj_left_vec(&selection_left);
    let pi_left_len = pi_left.len();
    let selected_value = linear::inner_product_slice(&selection_left, iota);

    let gen_left =
        BrakedownCode::<F, C, H>::rfc_gen_mat_left_proj_vec_from_level(&pi_left, pp, source_level)?;
    if gen_left.len() != folded_vector.len()
        || gen_left.is_empty()
        || !gen_left.len().is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let rho = transcript.gen_challenge();
    let merged_left = xi::xi_from_challenges(merged_left_point);
    let combined_value = selected_value + rho * merged_value;
    let combined_left = gen_left
        .into_iter()
        .zip(merged_left.iter())
        .map(|(selection_value, opening_value)| selection_value + rho * *opening_value)
        .collect::<Vec<_>>();
    let mut m_litebullet = LiteBullet::new(combined_value, combined_left.len());
    m_litebullet.set_input(combined_left, folded_vector.to_vec());
    let m_reduction = m_litebullet.reduce_prover(transcript);
    if !m_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let opening_left_eval = xi::xi_ip_from_challenges(merged_left_point, &m_reduction.a.point);
    let selection_left_eval = m_reduction.a.value - rho * opening_left_eval;

    let gen_right_input = xi::xi_from_challenges(&m_reduction.a.point);
    let gen_right = BrakedownCode::<F, C, H>::rfc_gen_mat_right_proj_vec_from_level(
        &gen_right_input,
        pp,
        source_level,
    )?;
    let g_reduction = reduce_selection_left_litebullet_prover(
        selection_left_eval,
        pi_left_len,
        &selection.selected_indices,
        &selection_left,
        gen_right,
        transcript,
    )?;
    if !g_reduction.ok {
        return Err(Error::InvalidCommitment);
    }

    let (generator_claim, t_claims) = reduce_rfc_generator_claim_prover::<F, C, H>(
        pp,
        source_level,
        g_reduction.b.value,
        &g_reduction.b.point,
        &m_reduction.a.point,
        transcript,
    )?;
    Ok(CodeSwitchCarry {
        generator_claim,
        folded_claim: m_reduction.b,
        t_claims,
        next_t_claim: None,
    })
}

/// Reconstructs and verifies the generator claim induced by a code-switch carry.
pub(crate) fn verify_code_switch_carry_claim<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    selection: &SelectMat<F>,
    iota: &[F],
    merged_value: F,
    merged_left_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<CodeSwitchCarry<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let message_len = BrakedownCode::<F, C, H>::message_len_from_level(pp, source_level)?;
    let n_ext_rows = BrakedownCode::<F, C, H>::codeword_len_from_level(pp, source_level)?;
    if selection.n_cols != n_ext_rows
        || iota.len() != selection.n_rows
        || message_len == 0
        || !message_len.is_power_of_two()
        || n_ext_rows == 0
        || !n_ext_rows.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    if merged_left_point.len() != message_len.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }

    let selection_log = if selection.n_rows <= 1 {
        0
    } else {
        (selection.n_rows - 1).ilog2() as usize + 1
    };
    let selection_left_point = (0..selection_log)
        .map(|_| read_challenge(transcript))
        .collect::<Result<Vec<_>, _>>()?;
    let selected_value = xi_prefix_inner_product(iota, &selection_left_point)
        .ok_or(Error::InvalidNumberOfVariables)?;

    let rho = read_challenge(transcript)?;
    let combined_value = selected_value + rho * merged_value;
    let m_litebullet = LiteBullet::new(combined_value, message_len);
    let m_reduction = m_litebullet.verify_as_subprotocol(transcript);
    if !m_reduction.ok {
        return Err(Error::InvalidCommitment);
    }
    let opening_left_eval = xi::xi_ip_from_challenges(merged_left_point, &m_reduction.a.point);
    let selection_left_eval = m_reduction.a.value - rho * opening_left_eval;

    let g_litebullet = LiteBullet::new(selection_left_eval, n_ext_rows);
    let g_reduction = g_litebullet.verify_as_subprotocol(transcript);
    if !g_reduction.ok
        || g_reduction.a.value != selection.mle_eval(&selection_left_point, &g_reduction.a.point)
    {
        return Err(Error::InvalidCommitment);
    }

    let (generator_claim, t_claims) = reduce_rfc_generator_claim_verifier::<F, C, H>(
        pp,
        source_level,
        g_reduction.b.value,
        &g_reduction.b.point,
        &m_reduction.a.point,
        transcript,
    )?;
    Ok(CodeSwitchCarry {
        generator_claim,
        folded_claim: m_reduction.b,
        t_claims,
        next_t_claim: None,
    })
}

/// Reduces an RFC-generator claim layer by layer without linear verifier work.
fn reduce_rfc_generator_claim_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    value: F,
    left_point: &[F],
    right_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<(GeneratorMatrixClaim<F>, Vec<RfcTClaim<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let layers = pp.rfc_layers()?;
    if left_point.len() < layers || right_point.len() < layers || layers == 0 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut current_value = value;
    let mut current_left = left_point.to_vec();
    let mut current_right = right_point.to_vec();
    let mut t_claims = Vec::with_capacity(layers);

    for remaining_layers in (1..=layers).rev() {
        if current_left.is_empty() || current_right.is_empty() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let row_fold = current_left[0];
        let col_fold = current_right[0];
        let child_left_point = current_left[1..].to_vec();
        let child_right_point = current_right[1..].to_vec();
        let child_left = xi::xi_from_challenges(&child_left_point);
        let child_right = xi::xi_from_challenges(&child_right_point);
        let generator_right = BrakedownCode::<F, C, H>::rfc_gen_mat_right_proj_vec_with_layers(
            &child_right,
            pp,
            source_level,
            remaining_layers - 1,
        )?;
        let diagonal = pp.rfc_diagonal(source_level, remaining_layers)?;
        if child_left.len() != generator_right.len() || diagonal.len() != child_left.len() {
            return Err(Error::InvalidNumberOfVariables);
        }

        let direct_value = linear::inner_product_slice(&child_left, &generator_right);
        let weighted_t_left = child_left
            .iter()
            .zip(diagonal.iter())
            .map(|(left, diagonal)| *left * *diagonal)
            .collect::<Vec<_>>();
        let twisted_value = linear::inner_product_slice(&weighted_t_left, &generator_right);
        transcript.push_response(direct_value);
        transcript.push_response(twisted_value);
        if current_value
            != (F::one() + row_fold) * direct_value
                + col_fold * (F::one() - row_fold) * twisted_value
        {
            return Err(Error::InvalidCommitment);
        }

        let mut twisted_reduction = LiteBullet::new(twisted_value, child_left.len());
        twisted_reduction.set_input(weighted_t_left, generator_right.clone());
        let twisted_reduction = twisted_reduction.reduce_prover(transcript);
        if !twisted_reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        let t_point = child_left_point
            .iter()
            .zip(twisted_reduction.a.point.iter())
            .map(|(left, reduction)| *left * *reduction)
            .collect::<Vec<_>>();
        t_claims.push(RfcTClaim {
            layer: remaining_layers,
            claim: EvalWithPointVec {
                value: twisted_reduction.a.value,
                point: t_point,
            },
        });

        let rho = transcript.gen_challenge();
        let combined_value = direct_value + rho * twisted_reduction.b.value;
        let combined_left = child_left
            .iter()
            .zip(xi::xi_from_challenges(&twisted_reduction.b.point))
            .map(|(direct, twisted)| *direct + rho * twisted)
            .collect::<Vec<_>>();
        let mut batch = LiteBullet::new(combined_value, combined_left.len());
        batch.set_input(combined_left, generator_right);
        let batch = batch.reduce_prover(transcript);
        if !batch.ok {
            return Err(Error::InvalidCommitment);
        }
        current_value = batch.b.value;
        current_left = batch.b.point;
        current_right = child_right_point;
    }

    Ok((
        GeneratorMatrixClaim {
            level: source_level + 1,
            value: current_value,
            point: (current_left, current_right),
        },
        t_claims,
    ))
}

/// Verifier mirror of the layer-by-layer RFC reduction.
fn reduce_rfc_generator_claim_verifier<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    value: F,
    left_point: &[F],
    right_point: &[F],
    transcript: &mut Transcript<F>,
) -> Result<(GeneratorMatrixClaim<F>, Vec<RfcTClaim<F>>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let layers = pp.rfc_layers()?;
    if left_point.len() < layers || right_point.len() < layers || layers == 0 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut current_value = value;
    let mut current_left = left_point.to_vec();
    let mut current_right = right_point.to_vec();
    let mut t_claims = Vec::with_capacity(layers);

    for remaining_layers in (1..=layers).rev() {
        if current_left.is_empty() || current_right.is_empty() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let row_fold = current_left[0];
        let col_fold = current_right[0];
        let child_left_point = current_left[1..].to_vec();
        let child_right_point = current_right[1..].to_vec();
        let child_len = pp.rfc_diagonal(source_level, remaining_layers)?.len();
        if child_len == 0 || !child_len.is_power_of_two() {
            return Err(Error::InvalidNumberOfVariables);
        }

        let direct_value = read_response(transcript)?;
        let twisted_value = read_response(transcript)?;
        if current_value
            != (F::one() + row_fold) * direct_value
                + col_fold * (F::one() - row_fold) * twisted_value
        {
            return Err(Error::InvalidCommitment);
        }
        let twisted_reduction =
            LiteBullet::new(twisted_value, child_len).verify_as_subprotocol(transcript);
        if !twisted_reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        let t_point = child_left_point
            .iter()
            .zip(twisted_reduction.a.point.iter())
            .map(|(left, reduction)| *left * *reduction)
            .collect::<Vec<_>>();
        if t_point.len() != child_left_point.len() {
            return Err(Error::InvalidNumberOfVariables);
        }
        t_claims.push(RfcTClaim {
            layer: remaining_layers,
            claim: EvalWithPointVec {
                value: twisted_reduction.a.value,
                point: t_point,
            },
        });

        let rho = read_challenge(transcript)?;
        let combined_value = direct_value + rho * twisted_reduction.b.value;
        let batch = LiteBullet::new(combined_value, child_len).verify_as_subprotocol(transcript);
        let expected_left = xi::xi_ip_from_challenges(&child_left_point, &batch.a.point)
            + rho * xi::xi_ip_from_challenges(&twisted_reduction.b.point, &batch.a.point);
        if !batch.ok || batch.a.value != expected_left {
            return Err(Error::InvalidCommitment);
        }
        current_value = batch.b.value;
        current_left = batch.b.point;
        current_right = child_right_point;
    }

    Ok((
        GeneratorMatrixClaim {
            level: source_level + 1,
            value: current_value,
            point: (current_left, current_right),
        },
        t_claims,
    ))
}

/// Maps RFC diagonal claims into the padded `[T_kappa|...|T_1]` matrix.
fn packed_t_eval_claims<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    t_claims: &[RfcTClaim<F>],
) -> Result<(Vec<EvalClaim<F>>, usize, usize, usize), Error>
where
    F: PrimeField,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    if t_claims.is_empty() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, source_level + 1)?;
    if rows == 0 || !rows.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let log_rows = rows.ilog2() as usize;
    let layers = pp.rfc_layers()?;
    let mut offset = 0usize;
    let mut claims = Vec::with_capacity(t_claims.len());
    let mut matched = 0usize;
    for layer in (1..=layers).rev() {
        let diagonal_len = pp.rfc_diagonal(source_level, layer)?.len();
        let width = diagonal_len.div_ceil(rows);
        for t_claim in t_claims.iter().filter(|claim| claim.layer == layer) {
            if t_claim.claim.point.len() != diagonal_len.ilog2() as usize {
                return Err(Error::InvalidNumberOfVariables);
            }
            let split = t_claim.claim.point.len().saturating_sub(log_rows);
            let mut row_point = vec![F::zero(); log_rows.saturating_sub(t_claim.claim.point.len())];
            row_point.extend_from_slice(&t_claim.claim.point[split..]);
            let local_col = xi::xi_prefix_from_challenges(&t_claim.claim.point[..split], width);
            let mut col_weight = vec![F::zero(); offset + width];
            col_weight[offset..offset + width].copy_from_slice(&local_col);
            claims.push(EvalClaim {
                value: t_claim.claim.value,
                row_point,
                col_weight,
            });
            matched += 1;
        }
        offset = offset.checked_add(width).ok_or(Error::EncodingError)?;
    }
    if matched != t_claims.len() || offset == 0 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let padded_cols = offset.next_power_of_two();
    Ok((claims, log_rows, padded_cols.ilog2() as usize, offset))
}

/// Converts a packed-T MultiEval result into the next round's matrix claim.
fn packed_t_matrix_claim<F>(
    reduction: &MultiEvalReduction<F>,
    log_rows: usize,
    log_cols: usize,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField,
{
    if !reduction.ok || reduction.reduced.point.len() != log_rows + log_cols {
        return Err(Error::InvalidCommitment);
    }
    Ok(MatrixClaim {
        value: reduction.reduced.value,
        left_point: reduction.reduced.point[log_cols..].to_vec(),
        right_point: reduction.reduced.point[..log_cols].to_vec(),
    })
}

/// Batches RFC diagonal claims into the next round's packed T claim.
pub(crate) fn reduce_packed_t_claims_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    t_claims: &[RfcTClaim<F>],
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let (claims, log_rows, log_cols, real_cols) = packed_t_eval_claims(pp, source_level, t_claims)?;
    let matrix = gen_reduce::build_incoming_t_matrix_for_level::<F, C, H>(pp, source_level + 1)?;
    if matrix.shape != (1usize << log_rows, real_cols) {
        return Err(Error::EncodingError);
    }
    let padded_cols = 1usize
        .checked_shl(log_cols as u32)
        .ok_or(Error::EncodingError)?;
    let mut entries = Vec::with_capacity(matrix.shape.0 * padded_cols);
    for column in matrix.data {
        entries.extend(column);
    }
    entries.resize(matrix.shape.0 * padded_cols, F::zero());
    let reduction = MultiEval::new(claims, log_rows, log_cols).reduce_prover(entries, transcript);
    packed_t_matrix_claim(&reduction, log_rows, log_cols)
}

/// Verifier mirror of [`reduce_packed_t_claims_prover`].
pub(crate) fn reduce_packed_t_claims_verifier<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    t_claims: &[RfcTClaim<F>],
    transcript: &mut Transcript<F>,
) -> Result<MatrixClaim<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let (claims, log_rows, log_cols, _) = packed_t_eval_claims(pp, source_level, t_claims)?;
    let reduction = MultiEval::new(claims, log_rows, log_cols).verify_as_subprotocol(transcript);
    packed_t_matrix_claim(&reduction, log_rows, log_cols)
}

/// Builds one recursive H/S/W code-switch proof and its carry claims.
pub(crate) fn build_recursive_code_switch_proof<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    terminal_level: usize,
    t_matrix: Option<mat::utils::matdef::DenseMatFieldCM<F>>,
    h_matrix: mat::utils::matdef::DenseMatFieldCM<F>,
    s_matrix: mat::utils::matdef::DenseMatFieldCM<F>,
    s_encoded: CommittedSMatrix<F, C>,
    t_claim: Option<&MatrixClaim<F>>,
    h_claim: &MatrixClaim<F>,
    s_claim: &MatrixClaim<F>,
    w_claim: &MatrixClaim<F>,
    w_prime_entries: &mut Vec<F>,
    w_prime_rows: &mut usize,
    w_prime_cols: &mut usize,
    pt_opening: Option<&CombinedEvalOpening<F>>,
    // Final-phase hook: commits the freshly folded carry under the next code
    // and pushes its root before the carry LiteBullet challenges are squeezed,
    // so the evaluation point is random relative to the committed vector.
    mut tail_w_root_hook: Option<&mut dyn FnMut(&[F], &mut Transcript<F>) -> Result<(), Error>>,
    transcript: &mut Transcript<F>,
) -> Result<
    (
        RecursiveCodeSwitchProof<F, C>,
        Option<CodeSwitchCarry<F>>,
        Option<CodeSwitchCarry<F>>,
    ),
    Error,
>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default + Send,
    TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let total_start = Instant::now();
    let mut start = Instant::now();
    if level >= terminal_level
        || terminal_level > pp.a_mats.len()
        || h_matrix.shape.0 != s_matrix.shape.0
    {
        return Err(Error::EncodingError);
    }
    let rows = h_matrix.shape.0;
    let h_cols = h_matrix.shape.1;
    let s_cols = s_matrix.shape.1;
    let t_cols = t_matrix.as_ref().map(|matrix| matrix.shape.1).unwrap_or(0);
    if (t_cols == 0) != t_claim.is_none()
        || t_matrix
            .as_ref()
            .is_some_and(|matrix| matrix.shape.0 != rows)
    {
        return Err(Error::EncodingError);
    }
    let t_data = t_matrix.map(|matrix| matrix.data).unwrap_or_default();
    let h_data = h_matrix.data;
    let s_data = s_matrix.data;
    if *w_prime_rows != rows || w_prime_entries.len() != rows * *w_prime_cols {
        return Err(Error::EncodingError);
    }
    println!(
        "RFC code-switch internal timings level={level}, rows={rows}, t_cols={}, h_cols={}, s_cols={}, w_cols={}",
        t_cols, h_cols, s_cols, *w_prime_cols
    );
    println!(
        "  prepare matrices and W state: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    start = Instant::now();
    let setup_oracle = if t_cols == 0 {
        pp.h_setup_oracles.as_ref()
    } else {
        pp.joint_setup_oracles.as_ref()
    }
    .and_then(|oracles| oracles.get(&level))
    .ok_or(Error::InvalidCommitment)?;
    let setup_root = if t_cols == 0 {
        pp.h_roots.as_ref()
    } else {
        pp.joint_setup_roots.as_ref()
    }
    .and_then(|roots| roots.get(&level))
    .ok_or(Error::InvalidCommitment)?;
    println!(
        "  load setup [T|H] oracle and dynamic [S|W] oracle: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    if setup_oracle.n_cols != t_cols + h_cols
        || s_encoded.n_cols != s_cols + *w_prime_cols
        || s_encoded.s_cols != s_cols
        || s_encoded.w_cols != *w_prime_cols
        || setup_oracle.n_ext_rows != s_encoded.n_ext_rows
    {
        return Err(Error::EncodingError);
    }

    start = Instant::now();
    let setup_commitment = matrix_commitment_info(setup_root.clone());
    let dynamic_commitment = matrix_commitment_info(s_encoded.root.clone());
    push_serialized(transcript, &setup_commitment.root)?;
    println!(
        "  build commitment metadata and transcript roots: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    start = Instant::now();
    let (merged_claims, log_rows, log_cols, total_cols) = merged_eval_claims(
        t_claim,
        h_claim,
        s_claim,
        w_claim,
        t_cols,
        h_cols,
        s_cols,
        *w_prime_cols,
    )?;
    if log_rows != rows.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }
    let padded_cols = 1usize
        .checked_shl(log_cols as u32)
        .ok_or(Error::EncodingError)?;
    let merged_protocol = MultiEval::new(merged_claims, log_rows, log_cols);
    debug_assert_eq!(padded_cols, 1usize << log_cols);
    let mut merged_columns = t_data
        .iter()
        .chain(h_data.iter())
        .chain(s_data.iter())
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    for column in 0..*w_prime_cols {
        let start = column * rows;
        merged_columns.push(&w_prime_entries[start..start + rows]);
    }
    let merged_reduction =
        merged_protocol.reduce_prover_with_borrowed_columns(&merged_columns, transcript);
    let (merged_value, merged_left_point, folding_right) =
        merged_opening_from_reduction(&merged_reduction, log_rows, log_cols, total_cols)?;
    let mut folded_vector = vec![F::zero(); rows];
    for (col, source) in t_data
        .iter()
        .chain(h_data.iter())
        .chain(s_data.iter())
        .enumerate()
    {
        let coefficient = folding_right[col];
        folded_vector
            .iter_mut()
            .zip(source)
            .for_each(|(target, value)| *target += *value * coefficient);
    }
    let w_offset = t_cols + h_cols + s_cols;
    for col in 0..*w_prime_cols {
        let coefficient = folding_right[w_offset + col];
        let start = col * rows;
        folded_vector
            .iter_mut()
            .zip(&w_prime_entries[start..start + rows])
            .for_each(|(target, value)| *target += *value * coefficient);
    }
    // Message-space fold of `concat(H_j, S_j)` by the MultiEval `pt` column
    // weights (W' excluded); computed here while the message data is still alive.
    let folded_vector_pt = if let Some(pt) = pt_opening {
        if pt.right.len() != h_cols + s_cols || pt.row_point.len() != rows.ilog2() as usize {
            return Err(Error::InvalidNumberOfVariables);
        }
        let mut fv = vec![F::zero(); rows];
        for (col, source) in h_data.iter().chain(s_data.iter()).enumerate() {
            let coefficient = pt.right[col];
            fv.iter_mut()
                .zip(source)
                .for_each(|(target, value)| *target += *value * coefficient);
        }
        Some(fv)
    } else {
        None
    };
    println!(
        "  sample folding and fold logical matrix: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    start = Instant::now();
    let num_query = recursive_code_switch_query_count(pp, level, setup_oracle.n_ext_rows)?;
    let selection =
        sample_selection_from_transcript(setup_oracle.n_ext_rows, num_query, transcript)?;
    let reconstructed_setup_rows = if setup_oracle.encoded_cols.is_empty() {
        let message_columns = t_data
            .iter()
            .chain(h_data.iter())
            .map(Vec::as_slice)
            .collect::<Vec<_>>();
        Some(reencode_selected_setup_rows::<F, C, H>(
            pp,
            level,
            &message_columns,
            &selection.selected_indices,
        )?)
    } else {
        None
    };
    let reconstructed_dynamic_rows = if s_encoded.encoded_cols.is_empty() {
        let mut message_columns = s_data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        for column in 0..*w_prime_cols {
            let start = column * rows;
            message_columns.push(&w_prime_entries[start..start + rows]);
        }
        Some(reencode_selected_setup_rows::<F, C, H>(
            pp,
            level,
            &message_columns,
            &selection.selected_indices,
        )?)
    } else {
        None
    };
    #[cfg(feature = "parallel")]
    let queried_rows = selection
        .selected_indices
        .par_iter()
        .enumerate()
        .map(|(query_index, row)| {
            let setup_row = reconstructed_setup_rows
                .as_ref()
                .map(|rows| rows[query_index].clone())
                .unwrap_or_else(|| encoded_column_row(&setup_oracle.encoded_cols, *row));
            let dynamic_row = reconstructed_dynamic_rows
                .as_ref()
                .map(|rows| rows[query_index].clone())
                .unwrap_or_else(|| encoded_column_row(&s_encoded.encoded_cols, *row));
            Ok(LogicalRowQuery {
                setup_row,
                dynamic_row,
                setup_path: setup_oracle
                    .col_tree
                    .generate_proof(*row)
                    .map_err(|_| Error::TranscriptError)?,
                dynamic_path: s_encoded
                    .col_tree
                    .generate_proof(*row)
                    .map_err(|_| Error::TranscriptError)?,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let queried_rows = selection
        .selected_indices
        .iter()
        .enumerate()
        .map(|(query_index, row)| {
            let setup_row = reconstructed_setup_rows
                .as_ref()
                .map(|rows| rows[query_index].clone())
                .unwrap_or_else(|| encoded_column_row(&setup_oracle.encoded_cols, *row));
            let dynamic_row = reconstructed_dynamic_rows
                .as_ref()
                .map(|rows| rows[query_index].clone())
                .unwrap_or_else(|| encoded_column_row(&s_encoded.encoded_cols, *row));
            Ok(LogicalRowQuery {
                setup_row,
                dynamic_row,
                setup_path: setup_oracle
                    .col_tree
                    .generate_proof(*row)
                    .map_err(|_| Error::TranscriptError)?,
                dynamic_path: s_encoded
                    .col_tree
                    .generate_proof(*row)
                    .map_err(|_| Error::TranscriptError)?,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    println!(
        "  sample rows and Merkle paths: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    drop(s_data);
    drop(s_encoded);

    start = Instant::now();
    #[cfg(feature = "parallel")]
    let iota = queried_rows
        .par_iter()
        .map(|query| logical_row_inner_product(query, t_cols, h_cols, s_cols, &folding_right))
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let iota = queried_rows
        .iter()
        .map(|query| logical_row_inner_product(query, t_cols, h_cols, s_cols, &folding_right))
        .collect::<Result<Vec<_>, _>>()?;
    for value in &iota {
        transcript.push_response(*value);
    }
    // Commit the freshly folded carry before the carry LiteBullet samples its
    // claim point. The caller later opens this commitment under the selected
    // terminal code.
    if let Some(hook) = tail_w_root_hook.as_mut() {
        hook(&folded_vector, transcript)?;
    }
    // `folded_vector` is the message-space fold of `concat(H_j, S_j, W'_j)`
    // by `folding_right`; the helper produces the carry-to-G Thaler claim
    // at every round. The message-space fold works uniformly whether the
    // terminal code is a recursive Brakedown code or the underlying RS code.
    let mut carry_claim = Some(prove_code_switch_carry_claim(
        pp,
        level,
        &selection,
        &iota,
        &folded_vector,
        merged_value,
        &merged_left_point,
        transcript,
    )?);

    // Second (pt) opening: authenticate the MultiEval-reduced `W(pt)` opening of
    // [H_j|S_j] using the SAME already-authenticated rows, folded by the pt
    // column weights. Produces an extra carry whose generator claim is
    // accumulated by the caller (folded_claim is unused).
    let pt_carry_claim = if let (Some(pt), Some(folded_pt)) =
        (pt_opening, folded_vector_pt.as_ref())
    {
        let mut right_pt_full = vec![F::zero(); t_cols];
        right_pt_full.extend_from_slice(&pt.right);
        right_pt_full.resize(t_cols + h_cols + s_cols + *w_prime_cols, F::zero());
        #[cfg(feature = "parallel")]
        let iota_pt = queried_rows
            .par_iter()
            .map(|query| logical_row_inner_product(query, t_cols, h_cols, s_cols, &right_pt_full))
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let iota_pt = queried_rows
            .iter()
            .map(|query| logical_row_inner_product(query, t_cols, h_cols, s_cols, &right_pt_full))
            .collect::<Result<Vec<_>, _>>()?;
        for value in &iota_pt {
            transcript.push_response(*value);
        }
        Some(prove_code_switch_carry_claim(
            pp,
            level,
            &selection,
            &iota_pt,
            folded_pt,
            pt.value,
            &pt.row_point,
            transcript,
        )?)
    } else {
        None
    };
    let mut all_t_claims = carry_claim
        .as_ref()
        .map(|carry| carry.t_claims.clone())
        .unwrap_or_default();
    if let Some(carry) = &pt_carry_claim {
        all_t_claims.extend(carry.t_claims.iter().cloned());
    }
    let next_t_claim = reduce_packed_t_claims_prover(pp, level, &all_t_claims, transcript)?;
    if let Some(carry) = carry_claim.as_mut() {
        carry.next_t_claim = Some(next_t_claim);
    }
    println!(
        "  sampled row inner products: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    start = Instant::now();
    let next_rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, level + 1)?;
    if folded_vector.len() != next_rows * pp.alpha_inv {
        return Err(Error::EncodingError);
    }
    *w_prime_entries = folded_vector;
    *w_prime_rows = next_rows;
    *w_prime_cols = pp.alpha_inv;
    println!(
        "  update folded W state: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    println!(
        "  total recursive code-switch: {:.6} s",
        total_start.elapsed().as_secs_f64()
    );

    Ok((
        RecursiveCodeSwitchProof {
            setup_commitment,
            dynamic_commitment,
            queried_rows,
        },
        carry_claim,
        pt_carry_claim,
    ))
}

pub(crate) fn reencode_selected_setup_rows<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    message_columns: &[&[F]],
    selected_indices: &[usize],
) -> Result<Vec<Vec<F>>, Error>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let mut rows = vec![Vec::with_capacity(message_columns.len()); selected_indices.len()];
    let message_len = BrakedownCode::<F, C, H>::message_len_from_level(pp, level)?;
    for column_batch in message_columns.chunks(SETUP_ROW_REENCODE_COLUMN_BATCH) {
        #[cfg(feature = "parallel")]
        let selected_columns = column_batch
            .par_iter()
            .map(|column| {
                let mut padded = Vec::with_capacity(message_len);
                padded.extend_from_slice(column);
                padded.resize(message_len, F::zero());
                let encoded =
                    BrakedownCode::<F, C, H>::rfc_encode_owned_from_level(padded, pp, level)?;
                selected_indices
                    .iter()
                    .map(|index| encoded.get(*index).copied().ok_or(Error::EncodingError))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let selected_columns = column_batch
            .iter()
            .map(|column| {
                let mut padded = Vec::with_capacity(message_len);
                padded.extend_from_slice(column);
                padded.resize(message_len, F::zero());
                let encoded =
                    BrakedownCode::<F, C, H>::rfc_encode_owned_from_level(padded, pp, level)?;
                selected_indices
                    .iter()
                    .map(|index| encoded.get(*index).copied().ok_or(Error::EncodingError))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        for selected_column in selected_columns {
            for (row, value) in rows.iter_mut().zip(selected_column) {
                row.push(value);
            }
        }
    }
    Ok(rows)
}

/// Wraps a Merkle root as matrix commitment metadata.
fn matrix_commitment_info<C>(root: C::InnerDigest) -> MatrixCommitmentInfo<C>
where
    C: Config,
{
    MatrixCommitmentInfo { root }
}

/// Authenticates the H, S, and W openings in one sampled logical row.
fn verify_logical_row_query<F, C, H>(
    query: &LogicalRowQuery<F, C>,
    expected_row: usize,
    t_cols: usize,
    h_cols: usize,
    s_cols: usize,
    w_cols: usize,
    proof: &RecursiveCodeSwitchProof<F, C>,
    col_hash_params: &H::Parameters,
    leaf_hash_param: &LeafParam<C>,
    two_to_one_hash_param: &TwoToOneParam<C>,
) -> Result<bool, Error>
where
    F: PrimeField + CanonicalSerialize,
    C: Config,
    C::Leaf: Default + Clone + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq,
    C::InnerDigest: Clone + PartialEq,
    H: CRHScheme,
    H::Output: Clone + Into<C::Leaf>,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    if query.setup_row.len() != t_cols + h_cols
        || query.dynamic_row.len() != s_cols + w_cols
        || query.setup_path.leaf_index != expected_row
        || query.dynamic_path.leaf_index != expected_row
    {
        return Err(Error::InvalidCommitment);
    }

    let setup_leaf = H::evaluate(col_hash_params, query.setup_row.clone())
        .map_err(|_| Error::HashingError)?
        .into();
    let dynamic_leaf = H::evaluate(col_hash_params, query.dynamic_row.clone())
        .map_err(|_| Error::HashingError)?
        .into();
    let setup_ok = query
        .setup_path
        .verify(
            leaf_hash_param,
            two_to_one_hash_param,
            &proof.setup_commitment.root,
            setup_leaf,
        )
        .map_err(|_| Error::InvalidCommitment)?;
    let dynamic_ok = query
        .dynamic_path
        .verify(
            leaf_hash_param,
            two_to_one_hash_param,
            &proof.dynamic_commitment.root,
            dynamic_leaf,
        )
        .map_err(|_| Error::InvalidCommitment)?;
    Ok(setup_ok && dynamic_ok)
}

/// Authenticates a logical row and recomputes its folded value.
fn verify_logical_row_query_and_iota<F, C, H>(
    query: &LogicalRowQuery<F, C>,
    expected_row: usize,
    t_cols: usize,
    h_cols: usize,
    s_cols: usize,
    w_cols: usize,
    proof: &RecursiveCodeSwitchProof<F, C>,
    right: &[F],
    col_hash_params: &H::Parameters,
    leaf_hash_param: &LeafParam<C>,
    two_to_one_hash_param: &TwoToOneParam<C>,
) -> Result<F, Error>
where
    F: PrimeField + CanonicalSerialize,
    C: Config,
    C::Leaf: Default + Clone + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq,
    C::InnerDigest: Clone + PartialEq,
    H: CRHScheme,
    H::Output: Clone + Into<C::Leaf>,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let row_ok = verify_logical_row_query::<F, C, H>(
        query,
        expected_row,
        t_cols,
        h_cols,
        s_cols,
        w_cols,
        proof,
        col_hash_params,
        leaf_hash_param,
        two_to_one_hash_param,
    )?;
    if !row_ok {
        return Err(Error::InvalidCommitment);
    }
    logical_row_inner_product(query, t_cols, h_cols, s_cols, right)
}

/// Computes the folded value of one logical `[T|H|S|W]` row.
fn logical_row_inner_product<F, C>(
    query: &LogicalRowQuery<F, C>,
    t_cols: usize,
    h_cols: usize,
    s_cols: usize,
    right: &[F],
) -> Result<F, Error>
where
    F: PrimeField,
    C: Config,
{
    let setup_cols = t_cols + h_cols;
    let w_cols = right
        .len()
        .checked_sub(setup_cols + s_cols)
        .ok_or(Error::EncodingError)?;
    if query.setup_row.len() != setup_cols || query.dynamic_row.len() != s_cols + w_cols {
        return Err(Error::EncodingError);
    }
    Ok(query
        .setup_row
        .iter()
        .chain(query.dynamic_row.iter())
        .zip(right)
        .map(|(value, weight)| *value * *weight)
        .sum())
}

/// Samples a deterministic row-selection matrix from the transcript.
fn sample_selection_from_transcript<F>(
    n: usize,
    t: usize,
    transcript: &mut Transcript<F>,
) -> Result<SelectMat<F>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    if n == 0 {
        return Err(Error::TranscriptError);
    }
    let seed = transcript.gen_challenge();
    Ok(SelectMat::sample(t.min(n), n, seed))
}

/// Computes the query count for one recursive code switch.
fn recursive_code_switch_query_count<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    codeword_len: usize,
) -> Result<usize, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    if codeword_len == 0 || source_level >= pp.a_mats.len() {
        return Err(Error::EncodingError);
    }
    Ok(pp.rfc_num_query(source_level)?.min(codeword_len))
}

/// Commits `[S_j | W_j]` with the level RFC before post-commit challenges.
///
/// The returned state retains the encoded columns and Merkle tree so the
/// code-switch query phase reuses this exact dynamic oracle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_s_root<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    s_matrix: &mut mat::utils::matdef::DenseMatFieldCM<F>,
    w_entries: &[F],
    w_rows: usize,
    w_cols: usize,
    transcript: &mut Transcript<F>,
) -> Result<CommittedSMatrix<F, C>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    let rows = s_matrix.shape.0;
    let s_cols = s_matrix.shape.1;
    if rows != w_rows || w_entries.len() != w_rows * w_cols {
        return Err(Error::EncodingError);
    }
    // Move the large S columns into the encoder so the commitment does not
    // retain an extra full matrix beside the RFC codeword. The generator
    // reduction rebuilds S from its sparse commit witnesses after this hook.
    let mut message_cols = std::mem::take(&mut s_matrix.data);
    message_cols.extend(w_entries.chunks_exact(w_rows).map(|column| column.to_vec()));
    let EncodedColumnMatrix {
        commitment,
        mut encoded_cols,
        n_ext_rows,
        n_cols,
        col_tree,
    } = encode_owned_rfc_matrix_columns_without_witness::<F, C, H>(pp, level, message_cols, rows)?;
    let encoded_bytes = n_ext_rows
        .checked_mul(n_cols)
        .and_then(|entries| entries.checked_mul(core::mem::size_of::<F>()));
    if encoded_bytes.map_or(true, |bytes| bytes > MAX_RETAINED_DYNAMIC_CODEWORD_BYTES) {
        encoded_cols.clear();
        encoded_cols.shrink_to_fit();
    }
    push_serialized(transcript, &commitment.root)?;
    Ok(CommittedSMatrix {
        root: commitment.root,
        encoded_cols,
        n_ext_rows,
        n_cols,
        s_cols,
        w_cols,
        col_tree,
    })
}

/// Consumes the committed S-matrix root response from the transcript.
pub(crate) fn read_s_root_response<F>(transcript: &mut Transcript<F>) -> Result<(), Error>
where
    F: PrimeField,
{
    read_response(transcript).map(|_| ())
}

/// Checks the transcript S-matrix root against the proof commitment.
pub(crate) fn verify_s_root_response<F, C>(
    root: &C::InnerDigest,
    transcript: &mut Transcript<F>,
) -> Result<(), Error>
where
    F: PrimeField,
    C: Config,
    C::InnerDigest: CanonicalSerialize,
{
    if read_response(transcript)? == serialized_field(root)? {
        Ok(())
    } else {
        Err(Error::InvalidCommitment)
    }
}

/// Serializes an item and maps its bytes into a field element.
fn serialized_field<F, T>(item: &T) -> Result<F, Error>
where
    F: PrimeField,
    T: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::TranscriptError)?;
    Ok(F::from_le_bytes_mod_order(&bytes))
}

/// Serializes an item and absorbs it into the transcript as a response.
fn push_serialized<F, T>(transcript: &mut Transcript<F>, item: &T) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize,
    T: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::TranscriptError)?;
    transcript.push_response(F::from_le_bytes_mod_order(&bytes));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::BrakedownCode;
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
    use mat::{utils::linear, xi};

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
    /// Verifies that recursive code switches use the RFC-derived distance.
    fn recursive_code_switch_uses_rfc_distance_query_count() {
        let mut pp = TestPP::new(12, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let large_codeword_len = 1usize << 20;
        let source_level = 0;
        let queries = recursive_code_switch_query_count(&pp, source_level, large_codeword_len)
            .expect("RFC query count should be valid");
        assert_eq!(
            queries,
            pp.rfc_num_query(source_level)
                .unwrap()
                .min(large_codeword_len)
        );
        assert_ne!(queries, pp.num_query);
    }

    #[test]
    /// Verifies that Decide performs one Brakedown switch and stops at RS.
    fn test_decide_stops_at_hybrid_rs_level() {
        let mut pp = TestPP::new(10, 4, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        assert_eq!(pp.a_mats.len(), 1);
        crate::gen_reduce::populate_h_roots::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >(&mut pp)
        .expect("populate_h_roots");
        for oracle in pp
            .h_setup_oracles
            .as_mut()
            .expect("H setup oracles")
            .values_mut()
        {
            oracle.encoded_cols.clear();
        }
        if let Some(oracles) = pp.joint_setup_oracles.as_mut() {
            for oracle in oracles.values_mut() {
                oracle.encoded_cols.clear();
            }
        }
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16usize;
        let witness = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr(3 + 2 * idx as u64))
            .collect::<Vec<_>>();
        let mut recursive_transcript = Transcript::new(fr(4));
        let claims = recursive_reduce_prover(
            &pp,
            &witness,
            n_rows,
            n_cols,
            &point,
            &mut recursive_transcript,
        )
        .expect("recursive reduction should succeed")
        .rounds
        .into_iter()
        .filter(|round| round.level == 0)
        .map(|round| round.generator_claim)
        .collect::<Vec<_>>();
        let start_level = claims
            .iter()
            .map(|claim| claim.level)
            .min()
            .expect("opening must emit a starting claim");
        let terminal_level = pp.a_mats.len();
        assert_eq!(start_level, 0);

        let mut transcript = Transcript::new(fr(8));
        let reduction = reduce_prover(&pp, claims.clone(), &mut transcript)
            .expect("decide reduction should succeed");
        assert!(reduction.ok);
        assert_eq!(reduction.rounds.len(), terminal_level - start_level);
        assert_eq!(reduction.rounds.len(), 1);
        let terminal_t_rs = reduction
            .terminal_t_rs_opening
            .as_ref()
            .expect("terminal RFC diagonals must be opened recursively under RS");
        assert!(!terminal_t_rs.reduction.rounds.is_empty());
        assert!(terminal_t_rs
            .reduction
            .rounds
            .iter()
            .all(|round| round.level > 0));
        let terminal_rs = reduction
            .terminal_rs_opening
            .as_ref()
            .expect("folded witness must be opened recursively under RS");
        assert!(!terminal_rs.reduction.rounds.is_empty());
        assert!(terminal_rs
            .reduction
            .rounds
            .iter()
            .all(|round| round.level > 0));
        for round in &terminal_rs.reduction.rounds {
            assert_eq!(
                round.queried_rows.len(),
                pp.foldable_rs_num_query(round.n_ext_rows / 2).unwrap().min(round.n_ext_rows)
            );
        }
        assert!(terminal_rs.reduction.base_vector.len() < (1usize << 16));

        let mut verifier_transcript = transcript.clone();
        verifier_transcript.reset_pointer();
        let verified = verify_with_proof(&pp, claims.clone(), &reduction, &mut verifier_transcript)
            .expect("decide verification should parse");
        assert!(verified.ok);
        assert_eq!(
            verifier_transcript.pointer,
            verifier_transcript.trans_seq.len()
        );

        let mut tampered_t = reduction;
        tampered_t
            .terminal_t_rs_opening
            .as_mut()
            .expect("terminal T RS opening")
            .reduction
            .base_vector[0] += fr(1);
        let mut tampered_t_transcript = transcript.clone();
        tampered_t_transcript.reset_pointer();
        let rejected_t =
            verify_with_proof(&pp, claims.clone(), &tampered_t, &mut tampered_t_transcript)
                .map(|verified| !verified.ok)
                .unwrap_or(true);
        assert!(rejected_t, "tampered terminal T RS base must be rejected");

        tampered_t
            .terminal_t_rs_opening
            .as_mut()
            .expect("terminal T RS opening")
            .reduction
            .base_vector[0] -= fr(1);
        tampered_t
            .terminal_rs_opening
            .as_mut()
            .expect("terminal RS opening")
            .reduction
            .base_vector[0] += fr(1);
        let mut tampered_transcript = transcript.clone();
        tampered_transcript.reset_pointer();
        let rejected = verify_with_proof(&pp, claims, &tampered_t, &mut tampered_transcript)
            .map(|verified| !verified.ok)
            .unwrap_or(true);
        assert!(rejected, "tampered terminal RS base must be rejected");
    }

    #[test]
    /// Verifies that an existing level-1 claim is accumulated before the RS switch.
    fn test_decide_accumulates_pending_second_level_claim() {
        let mut pp = TestPP::new(10, 4, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        crate::gen_reduce::populate_h_roots::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >(&mut pp)
        .expect("populate_h_roots");
        assert!(!pp.a_mats.is_empty());

        let (_, message_len) = pp.matrix_dimensions();
        let right_point_top = (0..message_len.ilog2() as usize)
            .map(|idx| fr(11 + idx as u64))
            .collect::<Vec<_>>();
        let right_top = xi::xi_from_challenges(&right_point_top);
        let gen_right_top = BrakedownCode::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >::gen_mat_right_proj_vec_from_level(&right_top, &pp, 0)
        .unwrap();
        let left_point_top = (0..gen_right_top.len().ilog2() as usize)
            .map(|idx| fr(23 + 2 * idx as u64))
            .collect::<Vec<_>>();
        let left_top = xi::xi_from_challenges(&left_point_top);
        let top_claim = GeneratorMatrixClaim {
            level: 0,
            value: linear::inner_product_slice(&left_top, &gen_right_top),
            point: (left_point_top, right_point_top),
        };

        let second_level = 1;
        let terminal_message_len = BrakedownCode::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >::message_len_from_level(&pp, second_level)
        .unwrap();
        let right_point_terminal = (0..terminal_message_len.ilog2() as usize)
            .map(|idx| fr(41 + 3 * idx as u64))
            .collect::<Vec<_>>();
        let right_terminal = xi::xi_from_challenges(&right_point_terminal);
        let gen_right_terminal = BrakedownCode::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >::gen_mat_right_proj_vec_from_level(
            &right_terminal, &pp, second_level
        )
        .unwrap();
        let left_point_terminal = (0..gen_right_terminal.len().ilog2() as usize)
            .map(|idx| fr(59 + 5 * idx as u64))
            .collect::<Vec<_>>();
        let left_terminal = xi::xi_from_challenges(&left_point_terminal);
        let terminal_claim = GeneratorMatrixClaim {
            level: second_level,
            value: linear::inner_product_slice(&left_terminal, &gen_right_terminal),
            point: (left_point_terminal, right_point_terminal),
        };

        let claims = vec![top_claim, terminal_claim];
        let mut transcript = Transcript::new(fr(67));
        let reduction = reduce_prover(&pp, claims.clone(), &mut transcript)
            .expect("decide reduction with skipped levels should succeed");
        assert!(reduction.ok);
        assert_eq!(reduction.rounds.len(), 1);
        assert_eq!(second_level, pp.a_mats.len());

        let mut verifier_transcript = transcript.clone();
        verifier_transcript.reset_pointer();
        let verified = verify_with_proof(&pp, claims.clone(), &reduction, &mut verifier_transcript)
            .expect("decide verifier should handle skipped levels");
        assert!(verified.ok);
        assert_eq!(
            verifier_transcript.pointer,
            verifier_transcript.trans_seq.len()
        );

        let mut invalid_claims = claims;
        invalid_claims[1].value += fr(1);
        let mut invalid_transcript = transcript;
        invalid_transcript.reset_pointer();
        let rejected = verify_with_proof(&pp, invalid_claims, &reduction, &mut invalid_transcript)
            .expect("direct verifier should parse a malformed deeper claim");
        assert!(!rejected.ok);
    }
}
