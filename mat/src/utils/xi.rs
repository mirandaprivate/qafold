//! Compute the n-vector xi by using log_2 n random challenges.
//!
//! Compute the n-vector psi by using the n-vector xi and a random s.
//!  
//!
use ark_ff::PrimeField;

use rayon::prelude::*;

/// Compute the n-vector xi by using log_2 n random challenges.
///
pub fn xi_from_challenges<F: PrimeField>(challenges: &[F]) -> Vec<F> {
    let log_n = challenges.len();
    let len = 1usize
        .checked_shl(log_n as u32)
        .expect("xi vector length overflows usize");
    if challenges.iter().all(|challenge| *challenge == F::one()) {
        return vec![F::one(); len];
    }

    let mut xi = vec![F::one(); len];
    let mut current_len = 1usize;
    for challenge in challenges.iter().rev() {
        let (left, rest) = xi.split_at_mut(current_len);
        let right = &mut rest[..current_len];
        if current_len < 4096 {
            for idx in 0..current_len {
                right[idx] = left[idx] * *challenge;
            }
        } else {
            right
                .par_iter_mut()
                .zip(left.par_iter())
                .for_each(|(target, source)| {
                    *target = *source * *challenge;
                });
        }
        current_len *= 2;
    }

    xi
}

/// Compute only the first `prefix_len` entries of the xi vector.
///
/// This keeps the same ordering as `xi_from_challenges` and avoids materializing
/// unused suffix entries when a caller only opens a non-power-of-two prefix.
pub fn xi_prefix_from_challenges<F: PrimeField>(challenges: &[F], prefix_len: usize) -> Vec<F> {
    let full_len = 1usize
        .checked_shl(challenges.len() as u32)
        .expect("xi vector length overflows usize");
    if prefix_len > full_len {
        panic!("xi prefix length exceeds the full xi length");
    }
    if prefix_len == full_len {
        return xi_from_challenges(challenges);
    }
    if challenges.iter().all(|challenge| *challenge == F::one()) {
        return vec![F::one(); prefix_len];
    }

    let mut result = vec![F::zero(); prefix_len];
    fill_xi_prefix(challenges, prefix_len, F::one(), &mut result);
    result
}

/// Compute xi for a point and for the point with every challenge inverted.
pub fn xi_and_inverse_from_challenges<F: PrimeField>(
    challenges: &[F],
    zero_message: &str,
) -> (Vec<F>, Vec<F>, Vec<F>) {
    let inverse_challenges = challenges
        .iter()
        .map(|challenge| challenge.inverse().expect(zero_message))
        .collect::<Vec<_>>();
    let (weights, inverse_weights) = xi_pair_from_challenges(challenges, &inverse_challenges);
    (weights, inverse_challenges, inverse_weights)
}

/// Compute two xi vectors with one traversal schedule.
pub fn xi_pair_from_challenges<F: PrimeField>(
    left_challenges: &[F],
    right_challenges: &[F],
) -> (Vec<F>, Vec<F>) {
    if left_challenges.len() != right_challenges.len() {
        panic!("paired xi challenge lengths must match");
    }

    let log_n = left_challenges.len();
    let len = 1usize
        .checked_shl(log_n as u32)
        .expect("xi vector length overflows usize");
    if left_challenges
        .iter()
        .all(|challenge| *challenge == F::one())
        && right_challenges
            .iter()
            .all(|challenge| *challenge == F::one())
    {
        return (vec![F::one(); len], vec![F::one(); len]);
    }
    let mut left_xi = vec![F::one(); len];
    let mut right_xi = vec![F::one(); len];
    let mut current_len = 1usize;

    for (left_challenge, right_challenge) in left_challenges
        .iter()
        .rev()
        .zip(right_challenges.iter().rev())
    {
        let (left_source, left_rest) = left_xi.split_at_mut(current_len);
        let left_target = &mut left_rest[..current_len];
        let (right_source, right_rest) = right_xi.split_at_mut(current_len);
        let right_target = &mut right_rest[..current_len];
        if current_len < 4096 {
            for idx in 0..current_len {
                left_target[idx] = left_source[idx] * *left_challenge;
                right_target[idx] = right_source[idx] * *right_challenge;
            }
        } else {
            left_target
                .par_iter_mut()
                .zip(left_source.par_iter())
                .zip(right_target.par_iter_mut().zip(right_source.par_iter()))
                .for_each(
                    |((left_target, left_source), (right_target, right_source))| {
                        *left_target = *left_source * *left_challenge;
                        *right_target = *right_source * *right_challenge;
                    },
                );
        }
        current_len *= 2;
    }

    (left_xi, right_xi)
}

/// Sum all entries of a full xi vector without materializing it.
pub fn xi_sum_from_challenges<F: PrimeField>(challenges: &[F]) -> F {
    challenges
        .iter()
        .fold(F::one(), |acc, challenge| acc * (F::one() + *challenge))
}

/// Compute the inner product of two tensor-structured-vectors.
///
pub fn xi_ip_from_challenges<F: PrimeField>(challenges1: &[F], challenges2: &[F]) -> F {
    let len1 = challenges1.len();
    let len2 = challenges2.len();
    let len = std::cmp::min(len1, len2);
    let challenges1 = &challenges1[len1 - len..];
    let challenges2 = &challenges2[len2 - len..];

    let mut result = F::one();

    for i in 0..len {
        let cur = challenges1[i] * challenges2[i];
        // println!("cur: {}", cur);
        result = result.mul(F::one().add(cur));
    }

    result
}

fn fill_xi_prefix<F: PrimeField>(challenges: &[F], prefix_len: usize, scale: F, output: &mut [F]) {
    if prefix_len == 0 {
        return;
    }
    if challenges.is_empty() {
        output[0] = scale;
        return;
    }

    let half_len = 1usize << (challenges.len() - 1);
    let tail = &challenges[1..];
    if prefix_len <= half_len {
        fill_xi_prefix(tail, prefix_len, scale, &mut output[..prefix_len]);
        return;
    }

    let (left_output, right_output) = output.split_at_mut(half_len);
    let right_len = prefix_len - half_len;
    let right_scale = scale * challenges[0];
    if prefix_len >= 4096 {
        rayon::join(
            || fill_xi_prefix(tail, half_len, scale, left_output),
            || fill_xi_prefix(tail, right_len, right_scale, &mut right_output[..right_len]),
        );
    } else {
        fill_xi_prefix(tail, half_len, scale, left_output);
        fill_xi_prefix(tail, right_len, right_scale, &mut right_output[..right_len]);
    }
}
