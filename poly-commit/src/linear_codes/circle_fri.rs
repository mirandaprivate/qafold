//! Circle-group Reed-Solomon encoding and FRI proofs for Mersenne127.
//!
//! The multiplicative group of the Mersenne127 base field has two-adicity one,
//! while the norm-one circle group in the quadratic extension has order
//! `p + 1 = 2^127`. This module uses that circle group as a radix-two
//! Reed-Solomon evaluation domain.

use crate::Error;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{marker::PhantomData, vec::Vec};
use blake2::Blake2s256;
use digest::Digest;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const PARALLEL_FRI_THRESHOLD: usize = 1 << 12;

/// Blake2s digest used by circle-FRI Merkle commitments.
pub type CircleFriDigest = [u8; 32];

type Digest32 = CircleFriDigest;

/// An element `re + im * i` of the quadratic extension with `i^2 = -1`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct CirclePoint<F: PrimeField> {
    /// Real component.
    pub re: F,
    /// Imaginary component.
    pub im: F,
}

impl<F: PrimeField> CirclePoint<F> {
    /// The additive identity.
    pub fn zero() -> Self {
        Self {
            re: F::zero(),
            im: F::zero(),
        }
    }

    /// The multiplicative identity.
    pub fn one() -> Self {
        Self {
            re: F::one(),
            im: F::zero(),
        }
    }

    /// Embeds one base-field element.
    pub fn from_base(value: F) -> Self {
        Self {
            re: value,
            im: F::zero(),
        }
    }

    /// Returns the complex conjugate.
    pub fn conjugate(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns the norm in the base field.
    pub fn norm(self) -> F {
        self.re * self.re + self.im * self.im
    }

    /// Returns the multiplicative inverse, when it exists.
    pub fn inverse(self) -> Option<Self> {
        let inverse_norm = self.norm().inverse()?;
        Some(Self {
            re: self.re * inverse_norm,
            im: -self.im * inverse_norm,
        })
    }

    /// Squares the element.
    pub fn square(self) -> Self {
        self * self
    }

    /// Raises the element to a `u64` exponent.
    pub fn pow_u64(self, mut exponent: u64) -> Self {
        let mut base = self;
        let mut result = Self::one();
        while exponent != 0 {
            if exponent & 1 == 1 {
                result *= base;
            }
            base = base.square();
            exponent >>= 1;
        }
        result
    }

    /// Raises the element to `2^log_exponent`.
    pub fn pow_power_of_two(mut self, log_exponent: usize) -> Self {
        for _ in 0..log_exponent {
            self = self.square();
        }
        self
    }
}

impl<F: PrimeField> core::ops::Add for CirclePoint<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<F: PrimeField> core::ops::AddAssign for CirclePoint<F> {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<F: PrimeField> core::ops::Sub for CirclePoint<F> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<F: PrimeField> core::ops::SubAssign for CirclePoint<F> {
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<F: PrimeField> core::ops::Neg for CirclePoint<F> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<F: PrimeField> core::ops::Mul for CirclePoint<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<F: PrimeField> core::ops::MulAssign for CirclePoint<F> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: PrimeField> core::ops::Mul<F> for CirclePoint<F> {
    type Output = Self;

    fn mul(self, rhs: F) -> Self::Output {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

/// Parameters for the circle-RS code and its FRI proximity proof.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriParams {
    /// Binary logarithm of the code-rate expansion.
    pub log_rate: usize,
    /// Number of verifier query paths.
    pub num_queries: usize,
    /// Degree bound checked directly at the terminal round.
    pub final_degree: usize,
}

impl Default for CircleFriParams {
    fn default() -> Self {
        Self {
            log_rate: 2,
            num_queries: 66,
            final_degree: 2,
        }
    }
}

/// Merkle commitment to one circle-RS codeword.
#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriCommitment<F: PrimeField> {
    /// Merkle root of paired circle evaluations.
    pub root: Digest32,
    /// Number of polynomial coefficients before rate expansion.
    pub message_len: usize,
    /// Number of circle-domain evaluations.
    pub codeword_len: usize,
    #[doc(hidden)]
    pub _field: PhantomData<F>,
}

/// Prover state retained after committing to a circle-RS codeword.
#[derive(Clone, Debug)]
pub struct CircleFriCommitmentState<F: PrimeField> {
    /// Committed codeword in natural circle-domain order.
    pub codeword: Vec<CirclePoint<F>>,
    tree: Vec<Vec<Digest32>>,
}

/// One authenticated pair from a FRI oracle.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriPairOpening<F: PrimeField> {
    /// Values at `x` and `-x`.
    pub values: [CirclePoint<F>; 2],
    /// Binary Merkle authentication path for the pair leaf.
    pub siblings: Vec<Digest32>,
}

/// Query openings across all non-terminal FRI rounds.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriQuery<F: PrimeField> {
    /// Pair opening for each folded oracle.
    pub rounds: Vec<CircleFriPairOpening<F>>,
}

/// A circle-FRI low-degree proof.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriLowDegreeProof<F: PrimeField> {
    /// Roots of folded codewords, including the terminal codeword root.
    pub round_roots: Vec<Digest32>,
    /// Authenticated folding paths.
    pub queries: Vec<CircleFriQuery<F>>,
    /// Complete terminal codeword.
    pub final_oracle: Vec<CirclePoint<F>>,
}

/// One opening of the original codeword used by an evaluation proof.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriEvaluationQuery<F: PrimeField> {
    /// Original codeword values at `x` and `-x`.
    pub original_values: [CirclePoint<F>; 2],
    /// Authentication path under the original commitment.
    pub original_siblings: Vec<Digest32>,
}

/// A FRI-backed evaluation proof for one committed univariate polynomial.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriEvaluationProof<F: PrimeField> {
    /// Commitment to `(f(X) - f(z)) / (X - z)`.
    pub quotient_commitment: CircleFriCommitment<F>,
    /// Low-degree proof for the quotient polynomial.
    pub quotient_low_degree_proof: CircleFriLowDegreeProof<F>,
    /// Original-codeword openings at the quotient FRI query positions.
    pub original_queries: Vec<CircleFriEvaluationQuery<F>>,
}

/// One batched query used by a Zeromorph-style multilinear opening.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriMleQuery<F: PrimeField> {
    /// Original polynomial values at `x` and `-x`.
    pub polynomial_values: [CirclePoint<F>; 2],
    /// Authentication path under the original polynomial commitment.
    pub polynomial_siblings: Vec<Digest32>,
    /// Quotient values at `x` and `-x`, in multilinear variable order.
    pub quotient_values: Vec<[CirclePoint<F>; 2]>,
    /// Authentication paths under the quotient commitments.
    pub quotient_siblings: Vec<Vec<Digest32>>,
}

/// A batched Zeromorph-style MLE opening backed by circle FRI.
///
/// Each multilinear quotient is committed on the same circle-RS domain.
/// A random shifted linear combination enforces all quotient degree bounds
/// with one FRI proof. The same FRI query positions bind the multilinear
/// quotient identity to the original commitment.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct CircleFriMleProof<F: PrimeField> {
    /// Commitments to the multilinear quotient polynomials.
    pub quotient_commitments: Vec<CircleFriCommitment<F>>,
    /// Commitment to the degree-aligned random quotient combination.
    pub batched_quotient_commitment: CircleFriCommitment<F>,
    /// One FRI proof for the batched quotient.
    pub batched_quotient_low_degree_proof: CircleFriLowDegreeProof<F>,
    /// Original and quotient openings at the FRI query positions.
    pub queries: Vec<CircleFriMleQuery<F>>,
}

/// Returns a circle-group root of unity of exact order `2^log_order`.
pub fn circle_root_of_unity<F: PrimeField>(log_order: usize) -> Result<CirclePoint<F>, Error> {
    if log_order == 0 || log_order > 126 || !is_mersenne127::<F>() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let generator = full_circle_generator::<F>()?;
    let root = generator.pow_power_of_two(127 - log_order);
    if root.pow_power_of_two(log_order) != CirclePoint::one()
        || root.pow_power_of_two(log_order - 1) == CirclePoint::one()
    {
        return Err(Error::EncodingError);
    }
    Ok(root)
}

/// Runs an in-place radix-two FFT over a Mersenne127 circle domain.
pub fn circle_fft<F: PrimeField>(
    values: &mut [CirclePoint<F>],
    root: CirclePoint<F>,
) -> Result<(), Error> {
    fft_inner(values, root, false)
}

/// Runs an in-place inverse radix-two FFT over a Mersenne127 circle domain.
pub fn circle_ifft<F: PrimeField>(
    values: &mut [CirclePoint<F>],
    root: CirclePoint<F>,
) -> Result<(), Error> {
    fft_inner(values, root, true)
}

/// Evaluates a complex-coefficient polynomial by Horner's rule.
pub fn evaluate_complex_polynomial<F: PrimeField>(
    coefficients: &[CirclePoint<F>],
    point: CirclePoint<F>,
) -> CirclePoint<F> {
    coefficients
        .iter()
        .rev()
        .fold(CirclePoint::zero(), |acc, coefficient| {
            acc * point + *coefficient
        })
}

/// Encodes and commits to a base-field coefficient vector using circle RS.
pub fn commit_circle_rs<F: PrimeField>(
    coefficients: &[F],
    params: &CircleFriParams,
) -> Result<(CircleFriCommitment<F>, CircleFriCommitmentState<F>), Error> {
    let coefficients = coefficients
        .iter()
        .copied()
        .map(CirclePoint::from_base)
        .collect::<Vec<_>>();
    commit_complex_circle_rs(&coefficients, params)
}

/// Encodes base-field coefficients on the configured circle-RS domain.
pub fn encode_circle_rs<F: PrimeField>(
    coefficients: &[F],
    params: &CircleFriParams,
) -> Result<Vec<CirclePoint<F>>, Error> {
    let coefficients = coefficients
        .iter()
        .copied()
        .map(CirclePoint::from_base)
        .collect::<Vec<_>>();
    encode_complex_circle_rs(&coefficients, params)
}

/// Encodes a base-field message with the rate-1/2 foldable Circle-RS code.
///
/// For a message of length `k`, the first and second halves are packed as the
/// real and imaginary components of `k / 2` extension-field coefficients.
/// The coefficients are evaluated on a circle domain of size `k`, and the
/// returned base-field codeword stores the `k` real evaluations followed by
/// the `k` imaginary evaluations. The running time is `O(k log k)`.
pub fn encode_foldable_circle_rs<F>(message: &[F]) -> Result<Vec<F>, Error>
where
    F: PrimeField + Send + Sync,
{
    let codeword_len = message.len().checked_mul(2).ok_or(Error::EncodingError)?;
    let mut codeword = vec![F::zero(); codeword_len];
    codeword[..message.len()].copy_from_slice(message);
    encode_foldable_circle_rs_in_place(&mut codeword, message.len())?;
    Ok(codeword)
}

/// Encodes a rate-1/2 foldable Circle-RS message in an existing output buffer.
///
/// The first `message_len` entries must contain the message. On return, the
/// complete buffer contains the real evaluations followed by the imaginary
/// evaluations. This form lets callers reuse a preallocated codeword buffer.
pub fn encode_foldable_circle_rs_in_place<F>(
    output: &mut [F],
    message_len: usize,
) -> Result<(), Error>
where
    F: PrimeField + Send + Sync,
{
    encode_foldable_circle_rs_in_place_with_parallelism(output, message_len, true)
}

/// Encodes one Circle-RS word without nested Rayon work when callers parallelize words.
pub fn encode_foldable_circle_rs_in_place_serial<F>(
    output: &mut [F],
    message_len: usize,
) -> Result<(), Error>
where
    F: PrimeField + Send + Sync,
{
    encode_foldable_circle_rs_in_place_with_parallelism(output, message_len, false)
}

fn encode_foldable_circle_rs_in_place_with_parallelism<F>(
    output: &mut [F],
    message_len: usize,
    parallel: bool,
) -> Result<(), Error>
where
    F: PrimeField + Send + Sync,
{
    if message_len == 0
        || !message_len.is_power_of_two()
        || output.len() != message_len.checked_mul(2).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    if message_len == 1 {
        output[1] = output[0];
        return Ok(());
    }

    let coefficient_len = message_len / 2;
    let mut evaluations = vec![CirclePoint::zero(); message_len];
    let pack = |(index, coefficient): (usize, &mut CirclePoint<F>)| {
        *coefficient = CirclePoint {
            re: output[index],
            im: output[coefficient_len + index],
        };
    };
    #[cfg(feature = "parallel")]
    if parallel {
        evaluations[..coefficient_len]
            .par_iter_mut()
            .enumerate()
            .for_each(pack);
    } else {
        evaluations[..coefficient_len]
            .iter_mut()
            .enumerate()
            .for_each(pack);
    }
    #[cfg(not(feature = "parallel"))]
    evaluations[..coefficient_len]
        .iter_mut()
        .enumerate()
        .for_each(pack);

    let root = circle_root_of_unity(message_len.ilog2() as usize)?;
    fft_inner_with_parallelism(&mut evaluations, root, false, parallel)?;
    let (real_output, imaginary_output) = output.split_at_mut(message_len);
    let unpack = |((real, imaginary), evaluation): ((&mut F, &mut F), &CirclePoint<F>)| {
        *real = evaluation.re;
        *imaginary = evaluation.im;
    };
    #[cfg(feature = "parallel")]
    if parallel {
        real_output
            .par_iter_mut()
            .zip(imaginary_output.par_iter_mut())
            .zip(evaluations.par_iter())
            .for_each(unpack);
    } else {
        real_output
            .iter_mut()
            .zip(imaginary_output.iter_mut())
            .zip(evaluations.iter())
            .for_each(unpack);
    }
    #[cfg(not(feature = "parallel"))]
    real_output
        .iter_mut()
        .zip(imaginary_output.iter_mut())
        .zip(evaluations.iter())
        .for_each(unpack);
    Ok(())
}

/// Applies the transpose of the foldable Circle-RS generator to base-field weights.
///
/// If `c = encode_foldable_circle_rs(m)`, the returned vector `w` satisfies
/// `left · c = w · m`. This avoids materializing the generator matrix and runs
/// in `O(k log k)` time for a message of length `k`.
pub fn foldable_circle_rs_transpose<F>(left: &[F], message_len: usize) -> Result<Vec<F>, Error>
where
    F: PrimeField + Send + Sync,
{
    if message_len == 0
        || !message_len.is_power_of_two()
        || left.len() != message_len.checked_mul(2).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    if message_len == 1 {
        return Ok(vec![left[0] + left[1]]);
    }

    let (real_left, imaginary_left) = left.split_at(message_len);
    let mut transformed = vec![CirclePoint::zero(); message_len];
    #[cfg(feature = "parallel")]
    transformed
        .par_iter_mut()
        .zip(real_left.par_iter())
        .zip(imaginary_left.par_iter())
        .for_each(|((value, real), imaginary)| {
            *value = CirclePoint {
                re: *real,
                im: -*imaginary,
            };
        });
    #[cfg(not(feature = "parallel"))]
    for ((value, real), imaginary) in transformed
        .iter_mut()
        .zip(real_left.iter())
        .zip(imaginary_left.iter())
    {
        *value = CirclePoint {
            re: *real,
            im: -*imaginary,
        };
    }

    let root = circle_root_of_unity(message_len.ilog2() as usize)?;
    circle_fft(&mut transformed, root)?;
    let coefficient_len = message_len / 2;
    let mut result = vec![F::zero(); message_len];
    let (real_result, imaginary_result) = result.split_at_mut(coefficient_len);
    #[cfg(feature = "parallel")]
    real_result
        .par_iter_mut()
        .zip(imaginary_result.par_iter_mut())
        .zip(transformed[..coefficient_len].par_iter())
        .for_each(|((real, imaginary), value)| {
            *real = value.re;
            *imaginary = -value.im;
        });
    #[cfg(not(feature = "parallel"))]
    for ((real, imaginary), value) in real_result
        .iter_mut()
        .zip(imaginary_result.iter_mut())
        .zip(transformed[..coefficient_len].iter())
    {
        *real = value.re;
        *imaginary = -value.im;
    }
    Ok(result)
}

/// Opens one paired codeword leaf at positions `i` and `i + n / 2`.
pub fn open_circle_fri_pair<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    state: &CircleFriCommitmentState<F>,
    pair_index: usize,
) -> Result<CircleFriPairOpening<F>, Error> {
    validate_commitment_state(commitment, state)?;
    let pair_count = commitment.codeword_len / 2;
    if pair_index >= pair_count {
        return Err(Error::IncorrectInputLength(
            "circle-FRI pair index is out of range".into(),
        ));
    }
    Ok(CircleFriPairOpening {
        values: [
            state.codeword[pair_index],
            state.codeword[pair_index + pair_count],
        ],
        siblings: merkle_path(&state.tree, pair_index)?,
    })
}

/// Verifies one paired circle-RS codeword opening.
pub fn verify_circle_fri_pair<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    pair_index: usize,
    opening: &CircleFriPairOpening<F>,
) -> bool {
    pair_index < commitment.codeword_len / 2
        && authenticate_pair(
            opening.values,
            pair_index,
            &opening.siblings,
            commitment.root,
        )
}

/// Proves that a committed circle-RS word is close to the requested degree.
pub fn prove_circle_fri_low_degree<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    state: &CircleFriCommitmentState<F>,
    params: &CircleFriParams,
    seed: &[u8],
) -> Result<CircleFriLowDegreeProof<F>, Error> {
    validate_commitment_state(commitment, state)?;
    validate_params(commitment.message_len, commitment.codeword_len, params)?;
    let rounds = fri_round_count(commitment.message_len, params.final_degree)?;
    let mut codewords = Vec::with_capacity(rounds);
    let mut trees = Vec::with_capacity(rounds);
    codewords.push(state.codeword.clone());
    trees.push(state.tree.clone());
    let mut round_roots = Vec::with_capacity(rounds);
    let mut current_root = circle_root_of_unity(codeword_log_len(commitment.codeword_len)?)?;

    for round in 0..rounds {
        let challenge = derive_circle_challenge::<F>(seed, round, commitment.root, &round_roots);
        let next = fold_codeword(&codewords[round], current_root, challenge)?;
        let next_tree = merkleize_pairs(&next)?;
        let next_root = merkle_root(&next_tree)?;
        round_roots.push(next_root);
        codewords.push(next);
        trees.push(next_tree);
        current_root = current_root.square();
    }

    let query_indices = derive_query_indices(
        seed,
        commitment.root,
        &round_roots,
        params.num_queries,
        commitment.codeword_len / 2,
    );
    let mut queries = Vec::with_capacity(query_indices.len());
    for query_index in query_indices {
        let mut current_index = query_index;
        let mut query_rounds = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let codeword = &codewords[round];
            let pair_count = codeword.len() / 2;
            let pair_index = current_index % pair_count;
            query_rounds.push(CircleFriPairOpening {
                values: [codeword[pair_index], codeword[pair_index + pair_count]],
                siblings: merkle_path(&trees[round], pair_index)?,
            });
            current_index = pair_index;
        }
        queries.push(CircleFriQuery {
            rounds: query_rounds,
        });
    }

    Ok(CircleFriLowDegreeProof {
        round_roots,
        queries,
        final_oracle: codewords.pop().ok_or(Error::EncodingError)?,
    })
}

/// Verifies a circle-FRI low-degree proof.
pub fn verify_circle_fri_low_degree<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    proof: &CircleFriLowDegreeProof<F>,
    params: &CircleFriParams,
    seed: &[u8],
) -> Result<bool, Error> {
    validate_params(commitment.message_len, commitment.codeword_len, params)?;
    let rounds = fri_round_count(commitment.message_len, params.final_degree)?;
    if proof.round_roots.len() != rounds || proof.queries.len() != params.num_queries {
        return Ok(false);
    }
    let final_tree = merkleize_pairs(&proof.final_oracle)?;
    let final_root = merkle_root(&final_tree)?;
    let expected_terminal_root = proof.round_roots.last().copied().unwrap_or(commitment.root);
    if final_root != expected_terminal_root {
        return Ok(false);
    }
    if !terminal_degree_check(
        &proof.final_oracle,
        params.final_degree,
        commitment.codeword_len >> rounds,
    )? {
        return Ok(false);
    }

    let query_indices = derive_query_indices(
        seed,
        commitment.root,
        &proof.round_roots,
        params.num_queries,
        commitment.codeword_len / 2,
    );
    for (query, query_index) in proof.queries.iter().zip(query_indices) {
        if query.rounds.len() != rounds {
            return Ok(false);
        }
        let mut root = circle_root_of_unity(codeword_log_len(commitment.codeword_len)?)?;
        let mut current_index = query_index;
        for round in 0..rounds {
            let codeword_len = commitment.codeword_len >> round;
            let pair_count = codeword_len / 2;
            let pair_index = current_index % pair_count;
            let expected_root = if round == 0 {
                commitment.root
            } else {
                proof.round_roots[round - 1]
            };
            let opening = &query.rounds[round];
            if !authenticate_pair(opening.values, pair_index, &opening.siblings, expected_root) {
                return Ok(false);
            }
            let challenge = derive_circle_challenge::<F>(
                seed,
                round,
                commitment.root,
                &proof.round_roots[..round],
            );
            let x = root.pow_u64(pair_index as u64);
            let folded = fold_pair(opening.values, x, challenge)?;
            current_index = pair_index;
            if round + 1 < rounds {
                let next_pair_count = pair_count / 2;
                let next_pair_index = current_index % next_pair_count;
                let side = usize::from(current_index >= next_pair_count);
                let next_opening = &query.rounds[round + 1];
                if next_opening.values[side] != folded
                    || next_pair_index != current_index % next_pair_count
                {
                    return Ok(false);
                }
            } else if proof.final_oracle.get(current_index).copied() != Some(folded) {
                return Ok(false);
            }
            root = root.square();
        }
    }
    Ok(true)
}

/// Proves an evaluation of a committed univariate polynomial.
pub fn prove_circle_fri_evaluation<F: PrimeField>(
    coefficients: &[F],
    commitment: &CircleFriCommitment<F>,
    state: &CircleFriCommitmentState<F>,
    point: CirclePoint<F>,
    evaluation: CirclePoint<F>,
    params: &CircleFriParams,
    seed: &[u8],
) -> Result<CircleFriEvaluationProof<F>, Error> {
    validate_commitment_state(commitment, state)?;
    if coefficients.len() != commitment.message_len {
        return Err(Error::IncorrectInputLength(
            "circle-FRI coefficient length does not match commitment".into(),
        ));
    }
    let complex_coefficients = coefficients
        .iter()
        .copied()
        .map(CirclePoint::from_base)
        .collect::<Vec<_>>();
    if evaluate_complex_polynomial(&complex_coefficients, point) != evaluation {
        return Err(Error::InvalidCommitment);
    }
    let (quotient, remainder) = divide_by_linear(&complex_coefficients, point)?;
    if remainder != evaluation {
        return Err(Error::InvalidCommitment);
    }
    let mut padded_quotient = quotient;
    padded_quotient.resize(commitment.message_len, CirclePoint::zero());
    let (quotient_commitment, quotient_state) = commit_complex_circle_rs(&padded_quotient, params)?;
    let quotient_seed = evaluation_seed(seed, commitment.root, quotient_commitment.root);
    let quotient_low_degree_proof = prove_circle_fri_low_degree(
        &quotient_commitment,
        &quotient_state,
        params,
        &quotient_seed,
    )?;
    let query_indices = derive_query_indices(
        &quotient_seed,
        quotient_commitment.root,
        &quotient_low_degree_proof.round_roots,
        params.num_queries,
        commitment.codeword_len / 2,
    );
    let original_queries = query_indices
        .into_iter()
        .map(|pair_index| {
            let pair_count = commitment.codeword_len / 2;
            let pair_index = pair_index % pair_count;
            Ok(CircleFriEvaluationQuery {
                original_values: [
                    state.codeword[pair_index],
                    state.codeword[pair_index + pair_count],
                ],
                original_siblings: merkle_path(&state.tree, pair_index)?,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(CircleFriEvaluationProof {
        quotient_commitment,
        quotient_low_degree_proof,
        original_queries,
    })
}

/// Verifies a FRI-backed univariate evaluation proof.
pub fn verify_circle_fri_evaluation<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    point: CirclePoint<F>,
    evaluation: CirclePoint<F>,
    proof: &CircleFriEvaluationProof<F>,
    params: &CircleFriParams,
    seed: &[u8],
) -> Result<bool, Error> {
    if proof.quotient_commitment.message_len != commitment.message_len
        || proof.quotient_commitment.codeword_len != commitment.codeword_len
        || proof.original_queries.len() != params.num_queries
    {
        return Ok(false);
    }
    let quotient_seed = evaluation_seed(seed, commitment.root, proof.quotient_commitment.root);
    if !verify_circle_fri_low_degree(
        &proof.quotient_commitment,
        &proof.quotient_low_degree_proof,
        params,
        &quotient_seed,
    )? {
        return Ok(false);
    }
    let query_indices = derive_query_indices(
        &quotient_seed,
        proof.quotient_commitment.root,
        &proof.quotient_low_degree_proof.round_roots,
        params.num_queries,
        commitment.codeword_len / 2,
    );
    let root = circle_root_of_unity(codeword_log_len(commitment.codeword_len)?)?;
    for ((query, quotient_query), query_index) in proof
        .original_queries
        .iter()
        .zip(&proof.quotient_low_degree_proof.queries)
        .zip(query_indices)
    {
        let pair_count = commitment.codeword_len / 2;
        let pair_index = query_index % pair_count;
        if !authenticate_pair(
            query.original_values,
            pair_index,
            &query.original_siblings,
            commitment.root,
        ) {
            return Ok(false);
        }
        let Some(quotient_opening) = quotient_query.rounds.first() else {
            return Ok(false);
        };
        let x = root.pow_u64(pair_index as u64);
        let minus_x = -x;
        let relations = [
            (query.original_values[0], quotient_opening.values[0], x),
            (
                query.original_values[1],
                quotient_opening.values[1],
                minus_x,
            ),
        ];
        for (original, quotient, domain_point) in relations {
            if quotient * (domain_point - point) != original - evaluation {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Evaluates multilinear monomial coefficients at the supplied point.
///
/// Coefficient indices use the same most-significant-variable-first ordering
/// as `xi_from_challenges`: index bit `n - 1 - i` is the exponent of variable
/// `i`.
pub fn evaluate_multilinear_coefficients<F: PrimeField>(
    coefficients: &[F],
    point: &[F],
) -> Result<F, Error> {
    let expected_len = 1usize
        .checked_shl(point.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if coefficients.len() != expected_len {
        return Err(Error::IncorrectInputLength(
            "multilinear coefficient length does not match the opening point".into(),
        ));
    }
    let mut layer = coefficients.to_vec();
    for challenge in point {
        let half = layer.len() / 2;
        let (lower, upper) = layer.split_at_mut(half);
        for index in 0..half {
            lower[index] += *challenge * upper[index];
        }
        layer.truncate(half);
    }
    layer.first().copied().ok_or(Error::EncodingError)
}

/// Proves one MLE evaluation using a batched Zeromorph-style circle-FRI
/// opening.
///
/// The input vector contains multilinear monomial coefficients. All quotient
/// commitments are padded to the original message length, so the original
/// polynomial, every quotient, and the batched quotient share one circle
/// domain. Only the degree-aligned quotient batch receives a FRI proof.
pub fn prove_circle_fri_mle<F: PrimeField>(
    coefficients: &[F],
    commitment: &CircleFriCommitment<F>,
    state: &CircleFriCommitmentState<F>,
    point: &[F],
    evaluation: F,
    params: &CircleFriParams,
    seed: &[u8],
) -> Result<CircleFriMleProof<F>, Error> {
    validate_commitment_state(commitment, state)?;
    if coefficients.len() != commitment.message_len
        || coefficients.len() != 1usize.checked_shl(point.len() as u32).unwrap_or(0)
        || evaluate_multilinear_coefficients(coefficients, point)? != evaluation
    {
        return Err(Error::InvalidCommitment);
    }

    let (quotients, remainder) = multilinear_quotients(coefficients, point)?;
    if remainder != evaluation || quotients.len() != point.len() {
        return Err(Error::InvalidCommitment);
    }

    let mut quotient_commitments = Vec::with_capacity(quotients.len());
    let mut quotient_states = Vec::with_capacity(quotients.len());
    for quotient in &quotients {
        let mut padded = quotient.clone();
        padded.resize(commitment.message_len, F::zero());
        let (quotient_commitment, quotient_state) = commit_circle_rs(&padded, params)?;
        quotient_commitments.push(quotient_commitment);
        quotient_states.push(quotient_state);
    }

    let batching_challenge = derive_mle_batching_challenge(
        seed,
        commitment.root,
        &quotient_commitments,
        point,
        evaluation,
    )?;
    let batched_coefficients =
        batch_shifted_quotients(&quotients, commitment.message_len, batching_challenge)?;
    let (batched_quotient_commitment, batched_quotient_state) =
        commit_complex_circle_rs(&batched_coefficients, params)?;
    let fri_seed = mle_fri_seed(
        seed,
        commitment.root,
        &quotient_commitments,
        batched_quotient_commitment.root,
    );
    let batched_quotient_low_degree_proof = prove_circle_fri_low_degree(
        &batched_quotient_commitment,
        &batched_quotient_state,
        params,
        &fri_seed,
    )?;
    let query_indices = derive_query_indices(
        &fri_seed,
        batched_quotient_commitment.root,
        &batched_quotient_low_degree_proof.round_roots,
        params.num_queries,
        commitment.codeword_len / 2,
    );
    let queries = query_indices
        .into_iter()
        .map(|pair_index| {
            let pair_count = commitment.codeword_len / 2;
            let pair_index = pair_index % pair_count;
            let quotient_values = quotient_states
                .iter()
                .map(|quotient_state| {
                    [
                        quotient_state.codeword[pair_index],
                        quotient_state.codeword[pair_index + pair_count],
                    ]
                })
                .collect::<Vec<_>>();
            let quotient_siblings = quotient_states
                .iter()
                .map(|quotient_state| merkle_path(&quotient_state.tree, pair_index))
                .collect::<Result<Vec<_>, Error>>()?;
            Ok(CircleFriMleQuery {
                polynomial_values: [
                    state.codeword[pair_index],
                    state.codeword[pair_index + pair_count],
                ],
                polynomial_siblings: merkle_path(&state.tree, pair_index)?,
                quotient_values,
                quotient_siblings,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(CircleFriMleProof {
        quotient_commitments,
        batched_quotient_commitment,
        batched_quotient_low_degree_proof,
        queries,
    })
}

/// Verifies a batched Zeromorph-style MLE opening backed by circle FRI.
pub fn verify_circle_fri_mle<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    point: &[F],
    evaluation: F,
    proof: &CircleFriMleProof<F>,
    params: &CircleFriParams,
    seed: &[u8],
) -> Result<bool, Error> {
    if proof.quotient_commitments.len() != point.len()
        || proof.queries.len() != params.num_queries
        || commitment.message_len != 1usize.checked_shl(point.len() as u32).unwrap_or(0)
        || proof.batched_quotient_commitment.message_len != commitment.message_len
        || proof.batched_quotient_commitment.codeword_len != commitment.codeword_len
    {
        return Ok(false);
    }
    if proof.quotient_commitments.iter().any(|quotient| {
        quotient.message_len != commitment.message_len
            || quotient.codeword_len != commitment.codeword_len
    }) {
        return Ok(false);
    }

    let batching_challenge = derive_mle_batching_challenge(
        seed,
        commitment.root,
        &proof.quotient_commitments,
        point,
        evaluation,
    )?;
    let fri_seed = mle_fri_seed(
        seed,
        commitment.root,
        &proof.quotient_commitments,
        proof.batched_quotient_commitment.root,
    );
    if !verify_circle_fri_low_degree(
        &proof.batched_quotient_commitment,
        &proof.batched_quotient_low_degree_proof,
        params,
        &fri_seed,
    )? {
        return Ok(false);
    }
    let query_indices = derive_query_indices(
        &fri_seed,
        proof.batched_quotient_commitment.root,
        &proof.batched_quotient_low_degree_proof.round_roots,
        params.num_queries,
        commitment.codeword_len / 2,
    );
    let root = circle_root_of_unity(codeword_log_len(commitment.codeword_len)?)?;
    for ((query, batched_query), query_index) in proof
        .queries
        .iter()
        .zip(&proof.batched_quotient_low_degree_proof.queries)
        .zip(query_indices)
    {
        if query.quotient_values.len() != point.len()
            || query.quotient_siblings.len() != point.len()
        {
            return Ok(false);
        }
        let pair_count = commitment.codeword_len / 2;
        let pair_index = query_index % pair_count;
        if !authenticate_pair(
            query.polynomial_values,
            pair_index,
            &query.polynomial_siblings,
            commitment.root,
        ) {
            return Ok(false);
        }
        for ((values, siblings), quotient_commitment) in query
            .quotient_values
            .iter()
            .zip(&query.quotient_siblings)
            .zip(&proof.quotient_commitments)
        {
            if !authenticate_pair(*values, pair_index, siblings, quotient_commitment.root) {
                return Ok(false);
            }
        }
        let Some(batched_opening) = batched_query.rounds.first() else {
            return Ok(false);
        };
        let x = root.pow_u64(pair_index as u64);
        for side in 0..2 {
            let domain_point = if side == 0 { x } else { -x };
            let quotient_values = query
                .quotient_values
                .iter()
                .map(|values| values[side])
                .collect::<Vec<_>>();
            if !check_mle_identity_at_domain_point(
                query.polynomial_values[side],
                &quotient_values,
                point,
                evaluation,
                domain_point,
            )? {
                return Ok(false);
            }
            let expected_batch = evaluate_shifted_quotient_batch(
                &quotient_values,
                commitment.message_len,
                batching_challenge,
                domain_point,
            )?;
            if batched_opening.values[side] != expected_batch {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn commit_complex_circle_rs<F: PrimeField>(
    coefficients: &[CirclePoint<F>],
    params: &CircleFriParams,
) -> Result<(CircleFriCommitment<F>, CircleFriCommitmentState<F>), Error> {
    let codeword = encode_complex_circle_rs(coefficients, params)?;
    let codeword_len = codeword.len();
    let tree = merkleize_pairs(&codeword)?;
    let commitment = CircleFriCommitment {
        root: merkle_root(&tree)?,
        message_len: coefficients.len(),
        codeword_len,
        _field: PhantomData,
    };
    Ok((commitment, CircleFriCommitmentState { codeword, tree }))
}

fn encode_complex_circle_rs<F: PrimeField>(
    coefficients: &[CirclePoint<F>],
    params: &CircleFriParams,
) -> Result<Vec<CirclePoint<F>>, Error> {
    if coefficients.is_empty() || !coefficients.len().is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let codeword_len = coefficients
        .len()
        .checked_shl(params.log_rate as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if codeword_len < 2 || !codeword_len.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let root = circle_root_of_unity(codeword_log_len(codeword_len)?)?;
    let mut codeword = coefficients.to_vec();
    codeword.resize(codeword_len, CirclePoint::zero());
    circle_fft(&mut codeword, root)?;
    Ok(codeword)
}

fn fft_inner<F: PrimeField>(
    values: &mut [CirclePoint<F>],
    root: CirclePoint<F>,
    inverse: bool,
) -> Result<(), Error> {
    fft_inner_with_parallelism(values, root, inverse, true)
}

fn fft_inner_with_parallelism<F: PrimeField>(
    values: &mut [CirclePoint<F>],
    root: CirclePoint<F>,
    inverse: bool,
    parallel: bool,
) -> Result<(), Error> {
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    bit_reverse(values);
    let n = values.len();
    let root = if inverse {
        root.inverse().ok_or(Error::EncodingError)?
    } else {
        root
    };
    let mut width = 2usize;
    while width <= n {
        let stage_root = root.pow_u64((n / width) as u64);
        let half = width / 2;
        let mut twiddle = CirclePoint::one();
        let twiddles = (0..half)
            .map(|_| {
                let current = twiddle;
                twiddle *= stage_root;
                current
            })
            .collect::<Vec<_>>();
        #[cfg(feature = "parallel")]
        if parallel && n >= PARALLEL_FRI_THRESHOLD {
            let chunk_count = n / width;
            if chunk_count >= rayon::current_num_threads() {
                values
                    .par_chunks_mut(width)
                    .for_each(|chunk| fft_chunk(chunk, &twiddles));
            } else {
                for chunk in values.chunks_mut(width) {
                    let (lower, upper) = chunk.split_at_mut(half);
                    lower
                        .par_iter_mut()
                        .zip(upper.par_iter_mut())
                        .zip(twiddles.par_iter())
                        .for_each(|((lower, upper), twiddle)| {
                            let even = *lower;
                            let odd = *upper * *twiddle;
                            *lower = even + odd;
                            *upper = even - odd;
                        });
                }
            }
        } else {
            for chunk in values.chunks_mut(width) {
                fft_chunk(chunk, &twiddles);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for chunk in values.chunks_mut(width) {
            fft_chunk(chunk, &twiddles);
        }
        width <<= 1;
    }
    if inverse {
        let inverse_n = F::from(n as u64).inverse().ok_or(Error::EncodingError)?;
        #[cfg(feature = "parallel")]
        if parallel && n >= PARALLEL_FRI_THRESHOLD {
            values
                .par_iter_mut()
                .for_each(|value| *value = *value * inverse_n);
        } else {
            values
                .iter_mut()
                .for_each(|value| *value = *value * inverse_n);
        }
        #[cfg(not(feature = "parallel"))]
        for value in values {
            *value = *value * inverse_n;
        }
    }
    Ok(())
}

fn fft_chunk<F: PrimeField>(chunk: &mut [CirclePoint<F>], twiddles: &[CirclePoint<F>]) {
    let (lower, upper) = chunk.split_at_mut(twiddles.len());
    for ((lower, upper), twiddle) in lower.iter_mut().zip(upper).zip(twiddles) {
        let even = *lower;
        let odd = *upper * *twiddle;
        *lower = even + odd;
        *upper = even - odd;
    }
}

fn bit_reverse<T>(values: &mut [T]) {
    let bits = values.len().ilog2();
    for index in 0..values.len() {
        let reversed = index.reverse_bits() >> (usize::BITS - bits);
        if reversed > index {
            values.swap(index, reversed);
        }
    }
}

fn is_mersenne127<F: PrimeField>() -> bool {
    if F::MODULUS_BIT_SIZE != 127 {
        return false;
    }
    let modulus = F::MODULUS;
    let limbs = modulus.as_ref();
    limbs.len() == 2 && limbs[0] == u64::MAX && limbs[1] == (u64::MAX >> 1)
}

fn full_circle_generator<F: PrimeField>() -> Result<CirclePoint<F>, Error> {
    for real in 1u64..=256 {
        let z = CirclePoint {
            re: F::from(real),
            im: F::one(),
        };
        let conjugate_inverse = z.conjugate().inverse().ok_or(Error::EncodingError)?;
        let candidate = z * conjugate_inverse;
        if candidate.norm() != F::one() {
            return Err(Error::EncodingError);
        }
        if candidate.pow_power_of_two(126) != CirclePoint::one() {
            return Ok(candidate);
        }
    }
    Err(Error::EncodingError)
}

fn codeword_log_len(length: usize) -> Result<usize, Error> {
    if length == 0 || !length.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(length.ilog2() as usize)
}

fn validate_params(
    message_len: usize,
    codeword_len: usize,
    params: &CircleFriParams,
) -> Result<(), Error> {
    if message_len == 0
        || !message_len.is_power_of_two()
        || codeword_len != message_len << params.log_rate
        || params.num_queries == 0
        || params.final_degree == 0
        || !params.final_degree.is_power_of_two()
        || params.final_degree > message_len
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(())
}

fn validate_commitment_state<F: PrimeField>(
    commitment: &CircleFriCommitment<F>,
    state: &CircleFriCommitmentState<F>,
) -> Result<(), Error> {
    if state.codeword.len() != commitment.codeword_len
        || merkle_root(&state.tree)? != commitment.root
    {
        return Err(Error::InvalidCommitment);
    }
    Ok(())
}

fn fri_round_count(message_len: usize, final_degree: usize) -> Result<usize, Error> {
    if final_degree == 0
        || !final_degree.is_power_of_two()
        || final_degree > message_len
        || !message_len.is_power_of_two()
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok((message_len / final_degree).ilog2() as usize)
}

fn fold_codeword<F: PrimeField>(
    codeword: &[CirclePoint<F>],
    root: CirclePoint<F>,
    challenge: CirclePoint<F>,
) -> Result<Vec<CirclePoint<F>>, Error> {
    if codeword.len() < 2 || !codeword.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let half = codeword.len() / 2;
    let two_inverse = (F::one() + F::one())
        .inverse()
        .ok_or(Error::EncodingError)?;
    let root_inverse = root.inverse().ok_or(Error::EncodingError)?;
    let mut output = vec![CirclePoint::zero(); half];
    #[cfg(feature = "parallel")]
    if half >= PARALLEL_FRI_THRESHOLD {
        output
            .par_chunks_mut(PARALLEL_FRI_THRESHOLD)
            .enumerate()
            .for_each(|(chunk_index, chunk)| {
                let start = chunk_index * PARALLEL_FRI_THRESHOLD;
                let mut inverse_x = root_inverse.pow_u64(start as u64);
                for (offset, target) in chunk.iter_mut().enumerate() {
                    let index = start + offset;
                    *target = fold_pair_with_inverse_x(
                        [codeword[index], codeword[index + half]],
                        inverse_x,
                        challenge,
                        two_inverse,
                    );
                    inverse_x *= root_inverse;
                }
            });
    } else {
        fold_codeword_serial(codeword, challenge, root_inverse, two_inverse, &mut output);
    }
    #[cfg(not(feature = "parallel"))]
    fold_codeword_serial(codeword, challenge, root_inverse, two_inverse, &mut output);
    Ok(output)
}

fn fold_codeword_serial<F: PrimeField>(
    codeword: &[CirclePoint<F>],
    challenge: CirclePoint<F>,
    root_inverse: CirclePoint<F>,
    two_inverse: F,
    output: &mut [CirclePoint<F>],
) {
    let half = output.len();
    let mut inverse_x = CirclePoint::one();
    for (index, target) in output.iter_mut().enumerate() {
        *target = fold_pair_with_inverse_x(
            [codeword[index], codeword[index + half]],
            inverse_x,
            challenge,
            two_inverse,
        );
        inverse_x *= root_inverse;
    }
}

fn fold_pair<F: PrimeField>(
    pair: [CirclePoint<F>; 2],
    x: CirclePoint<F>,
    challenge: CirclePoint<F>,
) -> Result<CirclePoint<F>, Error> {
    let two_inverse = (F::one() + F::one())
        .inverse()
        .ok_or(Error::EncodingError)?;
    let inverse_x = x.inverse().ok_or(Error::EncodingError)?;
    Ok(fold_pair_with_inverse_x(
        pair,
        inverse_x,
        challenge,
        two_inverse,
    ))
}

fn fold_pair_with_inverse_x<F: PrimeField>(
    pair: [CirclePoint<F>; 2],
    inverse_x: CirclePoint<F>,
    challenge: CirclePoint<F>,
    two_inverse: F,
) -> CirclePoint<F> {
    let even = (pair[0] + pair[1]) * two_inverse;
    let odd = (pair[0] - pair[1]) * (inverse_x * two_inverse);
    even + challenge * odd
}

fn terminal_degree_check<F: PrimeField>(
    oracle: &[CirclePoint<F>],
    degree: usize,
    expected_len: usize,
) -> Result<bool, Error> {
    if oracle.len() != expected_len || oracle.is_empty() || !oracle.len().is_power_of_two() {
        return Ok(false);
    }
    let root = circle_root_of_unity(codeword_log_len(oracle.len())?)?;
    let mut coefficients = oracle.to_vec();
    circle_ifft(&mut coefficients, root)?;
    Ok(coefficients[degree..]
        .iter()
        .all(|coefficient| *coefficient == CirclePoint::zero()))
}

fn merkleize_pairs<F: PrimeField>(
    codeword: &[CirclePoint<F>],
) -> Result<Vec<Vec<Digest32>>, Error> {
    if codeword.len() < 2 || !codeword.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let half = codeword.len() / 2;
    let mut levels = Vec::new();
    #[cfg(feature = "parallel")]
    let leaves = (0..half)
        .into_par_iter()
        .map(|index| hash_pair([codeword[index], codeword[index + half]]))
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let leaves = (0..half)
        .map(|index| hash_pair([codeword[index], codeword[index + half]]))
        .collect::<Result<Vec<_>, Error>>()?;
    levels.push(leaves);
    while levels.last().map_or(0, Vec::len) > 1 {
        let previous = levels.last().ok_or(Error::HashingError)?;
        #[cfg(feature = "parallel")]
        let next = previous
            .par_chunks_exact(2)
            .map(|pair| hash_nodes(pair[0], pair[1]))
            .collect::<Vec<_>>();
        #[cfg(not(feature = "parallel"))]
        let next = previous
            .chunks_exact(2)
            .map(|pair| hash_nodes(pair[0], pair[1]))
            .collect::<Vec<_>>();
        levels.push(next);
    }
    Ok(levels)
}

fn merkle_root(tree: &[Vec<Digest32>]) -> Result<Digest32, Error> {
    tree.last()
        .and_then(|level| level.first())
        .copied()
        .ok_or(Error::HashingError)
}

fn merkle_path(tree: &[Vec<Digest32>], mut index: usize) -> Result<Vec<Digest32>, Error> {
    let mut siblings = Vec::with_capacity(tree.len().saturating_sub(1));
    for level in tree.iter().take(tree.len().saturating_sub(1)) {
        if index >= level.len() {
            return Err(Error::HashingError);
        }
        siblings.push(level[index ^ 1]);
        index >>= 1;
    }
    Ok(siblings)
}

fn authenticate_pair<F: PrimeField>(
    pair: [CirclePoint<F>; 2],
    mut index: usize,
    siblings: &[Digest32],
    expected_root: Digest32,
) -> bool {
    let Ok(mut digest) = hash_pair(pair) else {
        return false;
    };
    for sibling in siblings {
        digest = if index & 1 == 0 {
            hash_nodes(digest, *sibling)
        } else {
            hash_nodes(*sibling, digest)
        };
        index >>= 1;
    }
    digest == expected_root
}

fn hash_pair<F: PrimeField>(pair: [CirclePoint<F>; 2]) -> Result<Digest32, Error> {
    let mut hasher = Blake2s256::new();
    for value in pair {
        value
            .serialize_compressed(Blake2sWriter(&mut hasher))
            .map_err(|_| Error::HashingError)?;
    }
    Ok(hasher.finalize().into())
}

struct Blake2sWriter<'a>(&'a mut Blake2s256);

impl ark_std::io::Write for Blake2sWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> ark_std::io::Result<usize> {
        Digest::update(self.0, bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> ark_std::io::Result<()> {
        Ok(())
    }
}

fn hash_nodes(left: Digest32, right: Digest32) -> Digest32 {
    let mut hasher = Blake2s256::new();
    Digest::update(&mut hasher, left);
    Digest::update(&mut hasher, right);
    hasher.finalize().into()
}

fn derive_circle_challenge<F: PrimeField>(
    seed: &[u8],
    round: usize,
    initial_root: Digest32,
    prior_roots: &[Digest32],
) -> CirclePoint<F> {
    let mut hasher = Blake2s256::new();
    Digest::update(&mut hasher, b"brakefold-circle-fri-fold-v1");
    Digest::update(&mut hasher, seed);
    Digest::update(&mut hasher, initial_root);
    Digest::update(&mut hasher, (round as u64).to_le_bytes());
    for root in prior_roots {
        Digest::update(&mut hasher, root);
    }
    let first: Digest32 = hasher.finalize().into();
    let mut second_hasher = Blake2s256::new();
    Digest::update(&mut second_hasher, b"brakefold-circle-fri-fold-im-v1");
    Digest::update(&mut second_hasher, first);
    let second: Digest32 = second_hasher.finalize().into();
    CirclePoint {
        re: F::from_le_bytes_mod_order(&first),
        im: F::from_le_bytes_mod_order(&second),
    }
}

fn derive_query_indices(
    seed: &[u8],
    initial_root: Digest32,
    roots: &[Digest32],
    count: usize,
    modulus: usize,
) -> Vec<usize> {
    (0..count)
        .map(|counter| {
            let mut hasher = Blake2s256::new();
            Digest::update(&mut hasher, b"brakefold-circle-fri-query-v1");
            Digest::update(&mut hasher, seed);
            Digest::update(&mut hasher, initial_root);
            for root in roots {
                Digest::update(&mut hasher, root);
            }
            Digest::update(&mut hasher, (counter as u64).to_le_bytes());
            let digest: Digest32 = hasher.finalize().into();
            let mut word = [0u8; 8];
            word.copy_from_slice(&digest[..8]);
            (u64::from_le_bytes(word) as usize) % modulus
        })
        .collect()
}

fn evaluation_seed(seed: &[u8], original_root: Digest32, quotient_root: Digest32) -> Digest32 {
    let mut hasher = Blake2s256::new();
    Digest::update(&mut hasher, b"brakefold-circle-fri-evaluation-v1");
    Digest::update(&mut hasher, seed);
    Digest::update(&mut hasher, original_root);
    Digest::update(&mut hasher, quotient_root);
    hasher.finalize().into()
}

fn multilinear_quotients<F: PrimeField>(
    coefficients: &[F],
    point: &[F],
) -> Result<(Vec<Vec<F>>, F), Error> {
    let expected_len = 1usize
        .checked_shl(point.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if coefficients.len() != expected_len {
        return Err(Error::IncorrectInputLength(
            "multilinear coefficient length does not match the opening point".into(),
        ));
    }
    let mut remainder = coefficients.to_vec();
    let mut quotients = Vec::with_capacity(point.len());
    for challenge in point {
        let half = remainder.len() / 2;
        let quotient = remainder[half..].to_vec();
        for index in 0..half {
            remainder[index] += *challenge * quotient[index];
        }
        remainder.truncate(half);
        quotients.push(quotient);
    }
    let value = remainder.first().copied().ok_or(Error::EncodingError)?;
    Ok((quotients, value))
}

fn batch_shifted_quotients<F: PrimeField>(
    quotients: &[Vec<F>],
    message_len: usize,
    challenge: CirclePoint<F>,
) -> Result<Vec<CirclePoint<F>>, Error> {
    let mut batched = vec![CirclePoint::zero(); message_len];
    let mut challenge_power = CirclePoint::one();
    for quotient in quotients {
        if quotient.is_empty() || !quotient.len().is_power_of_two() || quotient.len() >= message_len
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        let offset = message_len - quotient.len();
        for (target, coefficient) in batched[offset..].iter_mut().zip(quotient) {
            *target += challenge_power * *coefficient;
        }
        challenge_power *= challenge;
    }
    Ok(batched)
}

fn evaluate_shifted_quotient_batch<F: PrimeField>(
    quotient_values: &[CirclePoint<F>],
    message_len: usize,
    challenge: CirclePoint<F>,
    domain_point: CirclePoint<F>,
) -> Result<CirclePoint<F>, Error> {
    if quotient_values.len() != message_len.ilog2() as usize {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut result = CirclePoint::zero();
    let mut challenge_power = CirclePoint::one();
    let mut quotient_len = message_len / 2;
    for value in quotient_values {
        let offset = message_len
            .checked_sub(quotient_len)
            .ok_or(Error::EncodingError)?;
        result += challenge_power * domain_point.pow_u64(offset as u64) * *value;
        challenge_power *= challenge;
        quotient_len /= 2;
    }
    Ok(result)
}

fn check_mle_identity_at_domain_point<F: PrimeField>(
    polynomial_value: CirclePoint<F>,
    quotient_values: &[CirclePoint<F>],
    point: &[F],
    evaluation: F,
    domain_point: CirclePoint<F>,
) -> Result<bool, Error> {
    if quotient_values.len() != point.len() {
        return Ok(false);
    }
    let mut right = CirclePoint::zero();
    let mut stride = 1usize
        .checked_shl(point.len().saturating_sub(1) as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    for (quotient, coordinate) in quotient_values.iter().zip(point) {
        right +=
            (domain_point.pow_u64(stride as u64) - CirclePoint::from_base(*coordinate)) * *quotient;
        stride /= 2;
    }
    Ok(polynomial_value - CirclePoint::from_base(evaluation) == right)
}

fn derive_mle_batching_challenge<F: PrimeField>(
    seed: &[u8],
    polynomial_root: Digest32,
    quotient_commitments: &[CircleFriCommitment<F>],
    point: &[F],
    evaluation: F,
) -> Result<CirclePoint<F>, Error> {
    let mut hasher = Blake2s256::new();
    Digest::update(&mut hasher, b"brakefold-circle-fri-mle-batch-v1");
    Digest::update(&mut hasher, seed);
    Digest::update(&mut hasher, polynomial_root);
    for commitment in quotient_commitments {
        Digest::update(&mut hasher, commitment.root);
    }
    for coordinate in point {
        update_hasher_with_field(&mut hasher, *coordinate)?;
    }
    update_hasher_with_field(&mut hasher, evaluation)?;
    let real: Digest32 = hasher.finalize().into();
    let mut imaginary_hasher = Blake2s256::new();
    Digest::update(
        &mut imaginary_hasher,
        b"brakefold-circle-fri-mle-batch-im-v1",
    );
    Digest::update(&mut imaginary_hasher, real);
    let imaginary: Digest32 = imaginary_hasher.finalize().into();
    let challenge = CirclePoint {
        re: F::from_le_bytes_mod_order(&real),
        im: F::from_le_bytes_mod_order(&imaginary),
    };
    Ok(if challenge == CirclePoint::zero() {
        CirclePoint::one()
    } else {
        challenge
    })
}

fn mle_fri_seed<F: PrimeField>(
    seed: &[u8],
    polynomial_root: Digest32,
    quotient_commitments: &[CircleFriCommitment<F>],
    batched_root: Digest32,
) -> Digest32 {
    let mut hasher = Blake2s256::new();
    Digest::update(&mut hasher, b"brakefold-circle-fri-mle-proof-v1");
    Digest::update(&mut hasher, seed);
    Digest::update(&mut hasher, polynomial_root);
    for commitment in quotient_commitments {
        Digest::update(&mut hasher, commitment.root);
    }
    Digest::update(&mut hasher, batched_root);
    hasher.finalize().into()
}

fn update_hasher_with_field<F: PrimeField>(hasher: &mut Blake2s256, value: F) -> Result<(), Error> {
    let mut bytes = Vec::new();
    value
        .serialize_compressed(&mut bytes)
        .map_err(|_| Error::HashingError)?;
    Digest::update(hasher, bytes);
    Ok(())
}

fn divide_by_linear<F: PrimeField>(
    coefficients: &[CirclePoint<F>],
    point: CirclePoint<F>,
) -> Result<(Vec<CirclePoint<F>>, CirclePoint<F>), Error> {
    if coefficients.len() < 2 {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut quotient = vec![CirclePoint::zero(); coefficients.len() - 1];
    quotient[coefficients.len() - 2] = coefficients[coefficients.len() - 1];
    for index in (1..coefficients.len() - 1).rev() {
        quotient[index - 1] = coefficients[index] + point * quotient[index];
    }
    let remainder = coefficients[0] + point * quotient[0];
    Ok((quotient, remainder))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::fields::{Fp128, MontBackend, MontConfig};
    use ark_ff::{One, Zero};

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    struct Mersenne127Config;

    type F = Fp128<MontBackend<Mersenne127Config, 2>>;

    fn coefficients(log_len: usize) -> Vec<F> {
        (0..1usize << log_len)
            .map(|index| F::from(index as u64 + 1))
            .collect()
    }

    #[test]
    fn circle_root_has_exact_order() {
        for log_order in 2..12 {
            let root = circle_root_of_unity::<F>(log_order).expect("circle root");
            assert_eq!(root.norm(), F::one());
            assert_eq!(root.pow_power_of_two(log_order), CirclePoint::one());
            assert_ne!(root.pow_power_of_two(log_order - 1), CirclePoint::one());
        }
    }

    #[test]
    fn serial_circle_rs_encoding_matches_parallel_default() {
        for log_message_len in [0, 2, 12, 13] {
            let message = coefficients(log_message_len);
            let mut expected = vec![F::zero(); message.len() * 2];
            expected[..message.len()].copy_from_slice(&message);
            let mut actual = expected.clone();
            encode_foldable_circle_rs_in_place(&mut expected, message.len()).unwrap();
            encode_foldable_circle_rs_in_place_serial(&mut actual, message.len()).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn circle_fft_matches_naive_evaluation_and_round_trips() {
        let log_len = 7usize;
        let root = circle_root_of_unity::<F>(log_len).expect("circle root");
        let mut values = coefficients(log_len)
            .into_iter()
            .map(CirclePoint::from_base)
            .collect::<Vec<_>>();
        let original = values.clone();
        circle_fft(&mut values, root).expect("fft");
        let mut point = CirclePoint::one();
        for value in &values {
            assert_eq!(evaluate_complex_polynomial(&original, point), *value);
            point *= root;
        }
        circle_ifft(&mut values, root).expect("ifft");
        assert_eq!(values, original);
    }

    #[test]
    fn foldable_circle_rs_matches_naive_evaluation_and_transpose() {
        let message_len = 8usize;
        let coefficient_len = message_len / 2;
        let message = (0..message_len)
            .map(|index| F::from(3 + 5 * index as u64))
            .collect::<Vec<_>>();
        let codeword = encode_foldable_circle_rs(&message).expect("encode");

        let mut in_place = vec![F::zero(); 2 * message_len];
        in_place[..message_len].copy_from_slice(&message);
        encode_foldable_circle_rs_in_place(&mut in_place, message_len).expect("in-place encode");
        assert_eq!(in_place, codeword);

        let coefficients = (0..coefficient_len)
            .map(|index| CirclePoint {
                re: message[index],
                im: message[coefficient_len + index],
            })
            .collect::<Vec<_>>();
        let root = circle_root_of_unity::<F>(message_len.ilog2() as usize).expect("circle root");
        let mut point = CirclePoint::one();
        for index in 0..message_len {
            let expected = evaluate_complex_polynomial(&coefficients, point);
            assert_eq!(codeword[index], expected.re);
            assert_eq!(codeword[message_len + index], expected.im);
            point *= root;
        }

        let left = (0..2 * message_len)
            .map(|index| F::from(11 + 7 * index as u64))
            .collect::<Vec<_>>();
        let projected =
            foldable_circle_rs_transpose(&left, message_len).expect("transpose projection");
        let codeword_inner_product = left
            .iter()
            .zip(codeword.iter())
            .map(|(left, right)| *left * right)
            .sum::<F>();
        let message_inner_product = projected
            .iter()
            .zip(message.iter())
            .map(|(left, right)| *left * right)
            .sum::<F>();
        assert_eq!(codeword_inner_product, message_inner_product);
    }

    #[test]
    fn circle_fri_low_degree_round_trip_and_tamper_rejection() {
        let params = CircleFriParams {
            log_rate: 2,
            num_queries: 12,
            final_degree: 2,
        };
        let coefficients = coefficients(6);
        let (commitment, state) = commit_circle_rs(&coefficients, &params).expect("commit");
        let proof = prove_circle_fri_low_degree(&commitment, &state, &params, b"low-degree")
            .expect("prove");
        assert!(
            verify_circle_fri_low_degree(&commitment, &proof, &params, b"low-degree")
                .expect("verify")
        );

        let mut tampered = proof.clone();
        tampered.queries[0].rounds[0].values[0].re += F::one();
        assert!(
            !verify_circle_fri_low_degree(&commitment, &tampered, &params, b"low-degree")
                .expect("verify tampered")
        );
    }

    #[test]
    fn circle_fri_evaluation_round_trip_and_wrong_value_rejection() {
        let params = CircleFriParams {
            log_rate: 2,
            num_queries: 12,
            final_degree: 2,
        };
        let coefficients = coefficients(6);
        let (commitment, state) = commit_circle_rs(&coefficients, &params).expect("commit");
        let point = CirclePoint {
            re: F::from(17u64),
            im: F::from(9u64),
        };
        let complex_coefficients = coefficients
            .iter()
            .copied()
            .map(CirclePoint::from_base)
            .collect::<Vec<_>>();
        let evaluation = evaluate_complex_polynomial(&complex_coefficients, point);
        let proof = prove_circle_fri_evaluation(
            &coefficients,
            &commitment,
            &state,
            point,
            evaluation,
            &params,
            b"evaluation",
        )
        .expect("prove evaluation");
        assert!(verify_circle_fri_evaluation(
            &commitment,
            point,
            evaluation,
            &proof,
            &params,
            b"evaluation",
        )
        .expect("verify evaluation"));
        assert!(!verify_circle_fri_evaluation(
            &commitment,
            point,
            evaluation + CirclePoint::one(),
            &proof,
            &params,
            b"evaluation",
        )
        .expect("verify wrong evaluation"));
    }
}
