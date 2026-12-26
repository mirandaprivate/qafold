//! Accumulation for generator-matrix MLE claims.

use ark_crypto_primitives::{crh::CRHScheme, merkle_tree::Config, sponge::Absorb};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use atomic_proof::{atomic_protocol::BinaryVecReduction, LiteBullet};
use fsproof::helper_trans::{TransElem, Transcript};
use mat::xi;
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

use crate::{
    code::{BrakedownCode, BrakedownPP},
    recursive::GeneratorMatrixClaim,
};

const PAIRED_LITEBULLET_SERIAL_THRESHOLD: usize = 4096;

#[derive(Clone, Debug)]
pub struct AccumulationRoundReduction<F: PrimeField> {
    pub level: usize,
    pub z: F,
    pub previous: GeneratorMatrixClaim<F>,
    pub fresh: GeneratorMatrixClaim<F>,
    pub updated: GeneratorMatrixClaim<F>,
    pub previous_right_reduction: BinaryVecReduction<F>,
    pub fresh_right_reduction: BinaryVecReduction<F>,
    pub combined_left_reduction: BinaryVecReduction<F>,
}

#[derive(Clone, Debug)]
pub struct AccumulationReduction<F: PrimeField> {
    pub accumulator: Vec<GeneratorMatrixClaim<F>>,
    pub rounds: Vec<AccumulationRoundReduction<F>>,
    pub ok: bool,
}

struct AccumulationWitness<F: PrimeField> {
    previous: GeneratorMatrixClaim<F>,
    fresh: GeneratorMatrixClaim<F>,
    previous_left: Vec<F>,
    previous_right: Vec<F>,
    fresh_left: Vec<F>,
    fresh_right: Vec<F>,
    previous_g: Vec<F>,
    fresh_g: Vec<F>,
}

/// Runs the prover-side generator-claim accumulation protocol.
pub fn accumulate_prover<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    previous: &[GeneratorMatrixClaim<F>],
    fresh: &[GeneratorMatrixClaim<F>],
    transcript: &mut Transcript<F>,
) -> Result<AccumulationReduction<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    let total_start = Instant::now();
    println!("Accumulation prover internal timings");
    println!(
        "  previous claims={}, fresh claims={}",
        previous.len(),
        fresh.len()
    );
    if previous.is_empty() {
        println!(
            "  initialize accumulator only: {:.6} s",
            total_start.elapsed().as_secs_f64()
        );
        return Ok(AccumulationReduction {
            accumulator: fresh.to_vec(),
            rounds: Vec::new(),
            ok: true,
        });
    }
    if previous.len() != fresh.len() {
        return Err(Error::EncodingError);
    }

    let start = Instant::now();
    #[cfg(feature = "parallel")]
    let prepared = previous
        .par_iter()
        .zip(fresh.par_iter())
        .map(|(previous_claim, fresh_claim)| {
            if previous_claim.level != fresh_claim.level
                || previous_claim.point.0.len() != fresh_claim.point.0.len()
                || previous_claim.point.1.len() != fresh_claim.point.1.len()
            {
                return Err(Error::EncodingError);
            }

            let ((previous_left, previous_right), (fresh_left, fresh_right)) = rayon::join(
                || {
                    (
                        xi::xi_from_challenges(&previous_claim.point.0),
                        xi::xi_from_challenges(&previous_claim.point.1),
                    )
                },
                || {
                    (
                        xi::xi_from_challenges(&fresh_claim.point.0),
                        xi::xi_from_challenges(&fresh_claim.point.1),
                    )
                },
            );
            let (previous_g, fresh_g) = rayon::join(
                || {
                    BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(
                        &previous_left,
                        pp,
                        previous_claim.level,
                    )
                },
                || {
                    BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(
                        &fresh_left,
                        pp,
                        fresh_claim.level,
                    )
                },
            );
            Ok(AccumulationWitness {
                previous: previous_claim.clone(),
                fresh: fresh_claim.clone(),
                previous_left,
                previous_right,
                fresh_left,
                fresh_right,
                previous_g: previous_g?,
                fresh_g: fresh_g?,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let prepared = previous
        .iter()
        .zip(fresh.iter())
        .map(|(previous_claim, fresh_claim)| {
            if previous_claim.level != fresh_claim.level
                || previous_claim.point.0.len() != fresh_claim.point.0.len()
                || previous_claim.point.1.len() != fresh_claim.point.1.len()
            {
                return Err(Error::EncodingError);
            }
            let previous_left = xi::xi_from_challenges(&previous_claim.point.0);
            let previous_right = xi::xi_from_challenges(&previous_claim.point.1);
            let fresh_left = xi::xi_from_challenges(&fresh_claim.point.0);
            let fresh_right = xi::xi_from_challenges(&fresh_claim.point.1);
            let previous_g = BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(
                &previous_left,
                pp,
                previous_claim.level,
            )?;
            let fresh_g = BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(
                &fresh_left,
                pp,
                fresh_claim.level,
            )?;
            Ok(AccumulationWitness {
                previous: previous_claim.clone(),
                fresh: fresh_claim.clone(),
                previous_left,
                previous_right,
                fresh_left,
                fresh_right,
                previous_g,
                fresh_g,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    println!(
        "  precompute tensor weights and left projections: {:.6} s",
        start.elapsed().as_secs_f64()
    );

    let mut accumulator = Vec::with_capacity(fresh.len());
    let mut rounds = Vec::with_capacity(fresh.len());
    let mut ok = true;

    for item in prepared {
        let previous_claim = item.previous;
        let fresh_claim = item.fresh;
        let previous_left = item.previous_left;
        let previous_right = item.previous_right;
        let fresh_left = item.fresh_left;
        let fresh_right = item.fresh_right;
        let previous_g = item.previous_g;
        let fresh_g = item.fresh_g;
        let round_start = Instant::now();
        if previous_g.len() != previous_right.len()
            || fresh_g.len() != fresh_right.len()
            || previous_g.len() != fresh_g.len()
            || previous_g.is_empty()
            || !previous_g.len().is_power_of_two()
        {
            return Err(Error::InvalidNumberOfVariables);
        }

        let mut start = Instant::now();
        let (previous_right_reduction, fresh_right_reduction) = reduce_paired_right_prover(
            previous_claim.value,
            previous_g,
            previous_right,
            fresh_claim.value,
            fresh_g,
            fresh_right,
            transcript,
        )?;
        println!(
            "  claim level {} paired right reductions: {:.6} s",
            previous_claim.level,
            start.elapsed().as_secs_f64()
        );
        ok &= previous_right_reduction.ok && fresh_right_reduction.ok;
        if !previous_right_reduction.ok || !fresh_right_reduction.ok {
            return Err(Error::InvalidCommitment);
        }

        start = Instant::now();
        let z = transcript.gen_challenge();
        #[cfg(feature = "parallel")]
        let mut folded_left = previous_left;
        #[cfg(feature = "parallel")]
        folded_left
            .par_iter_mut()
            .zip(fresh_left.par_iter())
            .for_each(|(previous, fresh)| {
                *previous += z * *fresh;
            });
        #[cfg(not(feature = "parallel"))]
        let mut folded_left = previous_left;
        #[cfg(not(feature = "parallel"))]
        folded_left
            .iter_mut()
            .zip(fresh_left.iter())
            .for_each(|(previous, fresh)| {
                *previous += z * *fresh;
            });
        let folded_value = previous_right_reduction.a.value + z * fresh_right_reduction.a.value;
        let accumulated_right = xi::xi_from_challenges(&previous_right_reduction.a.point);
        let generator_right = BrakedownCode::<F, C, H>::gen_mat_right_proj_vec_from_level(
            &accumulated_right,
            pp,
            previous_claim.level,
        )?;
        println!(
            "  claim level {} generator right projection: {:.6} s",
            previous_claim.level,
            start.elapsed().as_secs_f64()
        );
        if folded_left.len() != generator_right.len()
            || folded_left.is_empty()
            || !folded_left.len().is_power_of_two()
        {
            return Err(Error::InvalidNumberOfVariables);
        }

        start = Instant::now();
        let litebullet = LiteBullet::new(folded_value, folded_left.len());
        let combined_left_reduction =
            litebullet.reduce_prover_core(folded_left, generator_right, transcript);
        println!(
            "  claim level {} combined LiteBullet: {:.6} s",
            previous_claim.level,
            start.elapsed().as_secs_f64()
        );
        ok &= combined_left_reduction.ok;
        if !combined_left_reduction.ok {
            return Err(Error::InvalidCommitment);
        }

        let updated = GeneratorMatrixClaim {
            level: previous_claim.level,
            value: combined_left_reduction.b.value,
            point: (
                combined_left_reduction.b.point.clone(),
                previous_right_reduction.a.point.clone(),
            ),
        };
        accumulator.push(updated.clone());
        rounds.push(AccumulationRoundReduction {
            level: previous_claim.level,
            z,
            previous: previous_claim.clone(),
            fresh: fresh_claim.clone(),
            updated,
            previous_right_reduction,
            fresh_right_reduction,
            combined_left_reduction,
        });
        println!(
            "  total claim level {} accumulation: {:.6} s",
            previous_claim.level,
            round_start.elapsed().as_secs_f64()
        );
    }

    println!(
        "  total inside accumulate_prover: {:.6} s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(AccumulationReduction {
        accumulator,
        rounds,
        ok,
    })
}

/// Replays the verifier-side reduction as a transcript subprotocol.
pub fn verify_as_subprotocol<F>(
    previous: &[GeneratorMatrixClaim<F>],
    fresh: &[GeneratorMatrixClaim<F>],
    transcript: &mut Transcript<F>,
) -> Result<AccumulationReduction<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if previous.is_empty() {
        return Ok(AccumulationReduction {
            accumulator: fresh.to_vec(),
            rounds: Vec::new(),
            ok: true,
        });
    }
    if previous.len() != fresh.len() {
        return Err(Error::EncodingError);
    }

    let mut accumulator = Vec::with_capacity(fresh.len());
    let mut rounds = Vec::with_capacity(fresh.len());
    let mut ok = true;

    for (previous_claim, fresh_claim) in previous.iter().zip(fresh.iter()) {
        if previous_claim.level != fresh_claim.level
            || previous_claim.point.0.len() != fresh_claim.point.0.len()
            || previous_claim.point.1.len() != fresh_claim.point.1.len()
        {
            return Err(Error::EncodingError);
        }

        let right_len = 1usize
            .checked_shl(previous_claim.point.1.len() as u32)
            .ok_or(Error::InvalidNumberOfVariables)?;
        let left_len = 1usize
            .checked_shl(previous_claim.point.0.len() as u32)
            .ok_or(Error::InvalidNumberOfVariables)?;
        let (previous_right_reduction, fresh_right_reduction) = verify_paired_right_subprotocol(
            previous_claim.value,
            fresh_claim.value,
            right_len,
            transcript,
        )?;
        ok &= previous_right_reduction.ok && fresh_right_reduction.ok;
        if previous_right_reduction.b.point.len() != previous_claim.point.1.len()
            || fresh_right_reduction.b.point.len() != fresh_claim.point.1.len()
            || previous_right_reduction.b.value
                != xi::xi_ip_from_challenges(
                    &previous_claim.point.1,
                    &previous_right_reduction.b.point,
                )
            || fresh_right_reduction.b.value
                != xi::xi_ip_from_challenges(&fresh_claim.point.1, &fresh_right_reduction.b.point)
        {
            ok = false;
        }

        let z = read_challenge(transcript)?;
        let folded_value = previous_right_reduction.a.value + z * fresh_right_reduction.a.value;
        let litebullet = LiteBullet::new(folded_value, left_len);
        let combined_left_reduction = litebullet.verify_as_subprotocol(transcript);
        ok &= combined_left_reduction.ok;
        if combined_left_reduction.a.point.len() != previous_claim.point.0.len()
            || combined_left_reduction.a.point.len() != fresh_claim.point.0.len()
        {
            ok = false;
        } else {
            let folded_left_eval = xi::xi_ip_from_challenges(
                &previous_claim.point.0,
                &combined_left_reduction.a.point,
            ) + z * xi::xi_ip_from_challenges(
                &fresh_claim.point.0,
                &combined_left_reduction.a.point,
            );
            ok &= combined_left_reduction.a.value == folded_left_eval;
        }

        let updated = GeneratorMatrixClaim {
            level: previous_claim.level,
            value: combined_left_reduction.b.value,
            point: (
                combined_left_reduction.b.point.clone(),
                previous_right_reduction.a.point.clone(),
            ),
        };
        accumulator.push(updated.clone());
        rounds.push(AccumulationRoundReduction {
            level: previous_claim.level,
            z,
            previous: previous_claim.clone(),
            fresh: fresh_claim.clone(),
            updated,
            previous_right_reduction,
            fresh_right_reduction,
            combined_left_reduction,
        });
    }

    Ok(AccumulationReduction {
        accumulator,
        rounds,
        ok,
    })
}

/// Runs the prover-side paired reduction over previous and fresh right vectors.
fn reduce_paired_right_prover<F>(
    previous_value: F,
    previous_a: Vec<F>,
    previous_b: Vec<F>,
    fresh_value: F,
    fresh_a: Vec<F>,
    fresh_b: Vec<F>,
    transcript: &mut Transcript<F>,
) -> Result<(BinaryVecReduction<F>, BinaryVecReduction<F>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
{
    let length = previous_a.len();
    if length == 0
        || !length.is_power_of_two()
        || previous_b.len() != length
        || fresh_a.len() != length
        || fresh_b.len() != length
    {
        return Err(Error::InvalidNumberOfVariables);
    }

    let log_n = length.ilog2() as usize;
    let mut previous_a_current = previous_a;
    let mut previous_b_current = previous_b;
    let mut fresh_a_current = fresh_a;
    let mut fresh_b_current = fresh_b;
    let mut challenges = Vec::with_capacity(log_n);
    let mut challenges_inv = Vec::with_capacity(log_n);
    let mut previous_l_vec = Vec::with_capacity(log_n);
    let mut previous_r_vec = Vec::with_capacity(log_n);
    let mut fresh_l_vec = Vec::with_capacity(log_n);
    let mut fresh_r_vec = Vec::with_capacity(log_n);
    let mut previous_rhs = previous_value;
    let mut fresh_rhs = fresh_value;

    for round in 0..log_n {
        let current_len = length >> round;
        let half = current_len / 2;
        let (previous_l, previous_r, fresh_l, fresh_r) = paired_litebullet_cross_terms(
            &previous_a_current,
            &previous_b_current,
            &fresh_a_current,
            &fresh_b_current,
            half,
            current_len,
        );

        transcript.push_response(previous_l);
        transcript.push_response(previous_r);
        transcript.push_response(fresh_l);
        transcript.push_response(fresh_r);
        let x = transcript.gen_challenge();
        let x_inv = x.inverse().ok_or(Error::TranscriptError)?;

        previous_rhs += previous_l * x + previous_r * x_inv;
        fresh_rhs += fresh_l * x + fresh_r * x_inv;
        challenges.push(x);
        challenges_inv.push(x_inv);
        previous_l_vec.push(previous_l);
        previous_r_vec.push(previous_r);
        fresh_l_vec.push(fresh_l);
        fresh_r_vec.push(fresh_r);

        fold_paired_litebullet_in_place(
            &mut previous_a_current,
            &mut previous_b_current,
            &mut fresh_a_current,
            &mut fresh_b_current,
            half,
            x_inv,
            x,
        );
    }

    let previous_a_reduce = previous_a_current[0];
    let previous_b_reduce = previous_b_current[0];
    let fresh_a_reduce = fresh_a_current[0];
    let fresh_b_reduce = fresh_b_current[0];
    transcript.push_response(previous_a_reduce);
    transcript.push_response(previous_b_reduce);
    transcript.push_response(fresh_a_reduce);
    transcript.push_response(fresh_b_reduce);

    Ok((
        BinaryVecReduction {
            ok: previous_a_reduce * previous_b_reduce - previous_rhs == F::zero(),
            a: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: previous_a_reduce,
                point: challenges_inv.clone(),
            },
            b: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: previous_b_reduce,
                point: challenges.clone(),
            },
            challenges: challenges.clone(),
            responses: [previous_l_vec.as_slice(), previous_r_vec.as_slice()].concat(),
        },
        BinaryVecReduction {
            ok: fresh_a_reduce * fresh_b_reduce - fresh_rhs == F::zero(),
            a: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: fresh_a_reduce,
                point: challenges_inv,
            },
            b: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: fresh_b_reduce,
                point: challenges.clone(),
            },
            challenges,
            responses: [fresh_l_vec.as_slice(), fresh_r_vec.as_slice()].concat(),
        },
    ))
}

/// Replays the paired right-vector reduction on the verifier side.
fn verify_paired_right_subprotocol<F>(
    previous_value: F,
    fresh_value: F,
    length: usize,
    transcript: &mut Transcript<F>,
) -> Result<(BinaryVecReduction<F>, BinaryVecReduction<F>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if length == 0 || !length.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }

    let log_n = length.ilog2() as usize;
    let mut challenges = Vec::with_capacity(log_n);
    let mut challenges_inv = Vec::with_capacity(log_n);
    let mut previous_l_vec = Vec::with_capacity(log_n);
    let mut previous_r_vec = Vec::with_capacity(log_n);
    let mut fresh_l_vec = Vec::with_capacity(log_n);
    let mut fresh_r_vec = Vec::with_capacity(log_n);
    let mut previous_rhs = previous_value;
    let mut fresh_rhs = fresh_value;

    for _ in 0..log_n {
        let previous_l = read_response(transcript)?;
        let previous_r = read_response(transcript)?;
        let fresh_l = read_response(transcript)?;
        let fresh_r = read_response(transcript)?;
        let x = read_challenge(transcript)?;
        let x_inv = x.inverse().ok_or(Error::TranscriptError)?;

        previous_rhs += previous_l * x + previous_r * x_inv;
        fresh_rhs += fresh_l * x + fresh_r * x_inv;
        previous_l_vec.push(previous_l);
        previous_r_vec.push(previous_r);
        fresh_l_vec.push(fresh_l);
        fresh_r_vec.push(fresh_r);
        challenges.push(x);
        challenges_inv.push(x_inv);
    }

    let previous_a_reduce = read_response(transcript)?;
    let previous_b_reduce = read_response(transcript)?;
    let fresh_a_reduce = read_response(transcript)?;
    let fresh_b_reduce = read_response(transcript)?;

    Ok((
        BinaryVecReduction {
            ok: previous_a_reduce * previous_b_reduce - previous_rhs == F::zero(),
            a: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: previous_a_reduce,
                point: challenges_inv.clone(),
            },
            b: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: previous_b_reduce,
                point: challenges.clone(),
            },
            challenges: challenges.clone(),
            responses: [previous_l_vec.as_slice(), previous_r_vec.as_slice()].concat(),
        },
        BinaryVecReduction {
            ok: fresh_a_reduce * fresh_b_reduce - fresh_rhs == F::zero(),
            a: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: fresh_a_reduce,
                point: challenges_inv,
            },
            b: atomic_proof::atomic_protocol::EvalWithPointVec {
                value: fresh_b_reduce,
                point: challenges.clone(),
            },
            challenges,
            responses: [fresh_l_vec.as_slice(), fresh_r_vec.as_slice()].concat(),
        },
    ))
}

/// Computes both cross terms for a paired LiteBullet fold.
fn paired_litebullet_cross_terms<F>(
    previous_a: &[F],
    previous_b: &[F],
    fresh_a: &[F],
    fresh_b: &[F],
    half: usize,
    current_len: usize,
) -> (F, F, F, F)
where
    F: PrimeField + Send + Sync,
{
    #[cfg(not(feature = "parallel"))]
    let _ = current_len;
    if half <= PAIRED_LITEBULLET_SERIAL_THRESHOLD {
        let mut result = (F::zero(), F::zero(), F::zero(), F::zero());
        for idx in 0..half {
            result.0 += previous_a[idx] * previous_b[idx + half];
            result.1 += previous_a[idx + half] * previous_b[idx];
            result.2 += fresh_a[idx] * fresh_b[idx + half];
            result.3 += fresh_a[idx + half] * fresh_b[idx];
        }
        return result;
    }

    #[cfg(feature = "parallel")]
    {
        previous_a[..half]
            .par_iter()
            .zip(previous_a[half..current_len].par_iter())
            .zip(
                previous_b[..half]
                    .par_iter()
                    .zip(previous_b[half..current_len].par_iter()),
            )
            .zip(
                fresh_a[..half]
                    .par_iter()
                    .zip(fresh_a[half..current_len].par_iter()),
            )
            .zip(
                fresh_b[..half]
                    .par_iter()
                    .zip(fresh_b[half..current_len].par_iter()),
            )
            .map(|item| {
                let (((previous_a_pair, previous_b_pair), fresh_a_pair), fresh_b_pair) = item;
                let (previous_a_left, previous_a_right) = previous_a_pair;
                let (previous_b_left, previous_b_right) = previous_b_pair;
                let (fresh_a_left, fresh_a_right) = fresh_a_pair;
                let (fresh_b_left, fresh_b_right) = fresh_b_pair;
                (
                    *previous_a_left * *previous_b_right,
                    *previous_a_right * *previous_b_left,
                    *fresh_a_left * *fresh_b_right,
                    *fresh_a_right * *fresh_b_left,
                )
            })
            .reduce(
                || (F::zero(), F::zero(), F::zero(), F::zero()),
                |acc, item| {
                    (
                        acc.0 + item.0,
                        acc.1 + item.1,
                        acc.2 + item.2,
                        acc.3 + item.3,
                    )
                },
            )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut result = (F::zero(), F::zero(), F::zero(), F::zero());
        for idx in 0..half {
            result.0 += previous_a[idx] * previous_b[idx + half];
            result.1 += previous_a[idx + half] * previous_b[idx];
            result.2 += fresh_a[idx] * fresh_b[idx + half];
            result.3 += fresh_a[idx + half] * fresh_b[idx];
        }
        result
    }
}

/// Folds both paired LiteBullet witnesses in place with one challenge.
fn fold_paired_litebullet_in_place<F>(
    previous_a: &mut Vec<F>,
    previous_b: &mut Vec<F>,
    fresh_a: &mut Vec<F>,
    fresh_b: &mut Vec<F>,
    half: usize,
    x_inv: F,
    x: F,
) where
    F: PrimeField + Send + Sync,
{
    let (previous_a_left, previous_a_right) = previous_a.split_at_mut(half);
    let (previous_b_left, previous_b_right) = previous_b.split_at_mut(half);
    let (fresh_a_left, fresh_a_right) = fresh_a.split_at_mut(half);
    let (fresh_b_left, fresh_b_right) = fresh_b.split_at_mut(half);
    if half <= PAIRED_LITEBULLET_SERIAL_THRESHOLD {
        for idx in 0..half {
            previous_a_left[idx] += previous_a_right[idx] * x_inv;
            previous_b_left[idx] += previous_b_right[idx] * x;
            fresh_a_left[idx] += fresh_a_right[idx] * x_inv;
            fresh_b_left[idx] += fresh_b_right[idx] * x;
        }
        previous_a.truncate(half);
        previous_b.truncate(half);
        fresh_a.truncate(half);
        fresh_b.truncate(half);
        return;
    }

    #[cfg(feature = "parallel")]
    {
        previous_a_left
            .par_iter_mut()
            .zip(previous_a_right[..half].par_iter())
            .zip(
                previous_b_left
                    .par_iter_mut()
                    .zip(previous_b_right[..half].par_iter()),
            )
            .zip(
                fresh_a_left
                    .par_iter_mut()
                    .zip(fresh_a_right[..half].par_iter()),
            )
            .zip(
                fresh_b_left
                    .par_iter_mut()
                    .zip(fresh_b_right[..half].par_iter()),
            )
            .for_each(|item| {
                let (((previous_a_pair, previous_b_pair), fresh_a_pair), fresh_b_pair) = item;
                let (previous_a_left, previous_a_right) = previous_a_pair;
                let (previous_b_left, previous_b_right) = previous_b_pair;
                let (fresh_a_left, fresh_a_right) = fresh_a_pair;
                let (fresh_b_left, fresh_b_right) = fresh_b_pair;
                *previous_a_left += *previous_a_right * x_inv;
                *previous_b_left += *previous_b_right * x;
                *fresh_a_left += *fresh_a_right * x_inv;
                *fresh_b_left += *fresh_b_right * x;
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for idx in 0..half {
            previous_a_left[idx] += previous_a_right[idx] * x_inv;
            previous_b_left[idx] += previous_b_right[idx] * x;
            fresh_a_left[idx] += fresh_a_right[idx] * x_inv;
            fresh_b_left[idx] += fresh_b_right[idx] * x;
        }
    }
    previous_a.truncate(half);
    previous_b.truncate(half);
    fresh_a.truncate(half);
    fresh_b.truncate(half);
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
    use crate::recursive::{evaluate_generator_claim, reduce_prover};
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
    /// Covers the `accumulate_generator_claims` regression scenario.
    fn test_accumulate_generator_claims() {
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut test_rng());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = 16usize;
        let point_len = n_cols.ilog2() as usize + n_rows.ilog2() as usize;

        let witness_a = (0..n_rows * n_cols)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point_a = (0..point_len)
            .map(|idx| fr(3 + 2 * idx as u64))
            .collect::<Vec<_>>();
        let mut recursive_transcript_a = Transcript::new(fr(11));
        let fresh_a = reduce_prover(
            &pp,
            &witness_a,
            n_rows,
            n_cols,
            &point_a,
            &mut recursive_transcript_a,
        )
        .expect("recursive reduction should succeed")
        .rounds
        .into_iter()
        .filter(|round| round.level == 0)
        .map(|round| round.generator_claim)
        .collect::<Vec<_>>();

        let first_accumulation = accumulate_prover::<
            Fr,
            MerkleTreeParams,
            FieldToBytesColHasher<Fr, Blake2s256>,
        >(&pp, &[], &fresh_a, &mut Transcript::new(fr(12)))
        .expect("empty accumulator initialization should succeed");
        assert!(first_accumulation.ok);
        assert_eq!(first_accumulation.accumulator, fresh_a);

        let witness_b = (0..n_rows * n_cols)
            .map(|idx| fr(5 * idx as u64 + 7))
            .collect::<Vec<_>>();
        let point_b = (0..point_len)
            .map(|idx| fr(17 + 3 * idx as u64))
            .collect::<Vec<_>>();
        let mut recursive_transcript_b = Transcript::new(fr(13));
        let fresh_b = reduce_prover(
            &pp,
            &witness_b,
            n_rows,
            n_cols,
            &point_b,
            &mut recursive_transcript_b,
        )
        .expect("recursive reduction should succeed")
        .rounds
        .into_iter()
        .filter(|round| round.level == 0)
        .map(|round| round.generator_claim)
        .collect::<Vec<_>>();

        let mut transcript = Transcript::new(fr(19));
        let reduction = accumulate_prover(
            &pp,
            &first_accumulation.accumulator,
            &fresh_b,
            &mut transcript,
        )
        .expect("accumulation should succeed");
        assert!(reduction.ok);
        assert_eq!(reduction.rounds.len(), fresh_b.len());
        for claim in &reduction.accumulator {
            assert_eq!(claim.value, evaluate_generator_claim(&pp, claim).unwrap());
        }

        let mut verifier_transcript = transcript.clone();
        verifier_transcript.reset_pointer();
        let verified = verify_as_subprotocol(
            &first_accumulation.accumulator,
            &fresh_b,
            &mut verifier_transcript,
        )
        .expect("accumulation verification should parse");
        assert!(verified.ok);
        assert_eq!(verified.accumulator, reduction.accumulator);
    }
}
