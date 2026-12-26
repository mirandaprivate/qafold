//! Diagnostic WHT kernels using arkworks BigInt<4> as signed two's-complement intermediates.
//! Inputs/outputs are canonical Montgomery residues. No field multiplication uses lazy values.
use ark_ff::{BigInt, BigInteger};
use brakefold::qafold_short::Mersenne127 as F;

pub const TILE: usize = 1 << 12;
const MODULUS: u128 = (1u128 << 127) - 1;

#[inline]
fn lift(value: F) -> BigInt<4> {
    BigInt([value.0 .0[0], value.0 .0[1], 0, 0])
}

#[inline]
fn fold(value: u128) -> u128 {
    (value & MODULUS) + (value >> 127)
}

#[inline]
fn reduce_unsigned(value: BigInt<4>) -> u128 {
    let [a, b, c, d] = value.0;
    let low = u128::from(a) | (u128::from(b & (u64::MAX >> 1)) << 64);
    let mid = u128::from(b >> 63) | (u128::from(c) << 1) | (u128::from(d & (u64::MAX >> 2)) << 65);
    let top = u128::from(d >> 62);
    // low+mid <= 2p fits u128; fold(low+mid) <= p, so adding top <= 3 is safe.
    let reduced = fold(fold(low + mid) + top);
    if reduced == MODULUS {
        0
    } else {
        reduced
    }
}

#[inline]
fn normalize(value: BigInt<4>) -> F {
    let negative = value.0[3] >> 63 != 0;
    let magnitude = if negative {
        let mut magnitude = BigInt([0; 4]);
        magnitude.sub_with_borrow(&value);
        magnitude // Even signed MIN has a valid unsigned magnitude, 2^255.
    } else {
        value
    };
    let mut residue = reduce_unsigned(magnitude);
    if negative && residue != 0 {
        residue = MODULUS - residue;
    }
    // Preserve Montgomery scaling: F::from(residue) would incorrectly apply R again.
    F::new_unchecked(BigInt([residue as u64, (residue >> 64) as u64]))
}

#[inline]
fn wide_stage(values: &mut [BigInt<4>], half: usize) {
    for block in values.chunks_mut(2 * half) {
        for index in 0..half {
            let left = block[index];
            let right = block[index + half];
            let mut sum = left;
            let mut difference = left;
            // Wrapping is the intended two's-complement representation, not signed overflow.
            sum.add_with_carry(&right);
            difference.sub_with_borrow(&right);
            block[index] = sum;
            block[index + half] = difference;
        }
    }
}

fn wide_low_stages(values: &mut [BigInt<4>]) {
    let mut half = 1;
    while half < values.len() {
        wide_stage(values, half);
        half *= 2;
    }
}

#[inline]
fn field_stage(values: &mut [F], half: usize) {
    for block in values.chunks_mut(2 * half) {
        for index in 0..half {
            let left = block[index];
            let right = block[index + half];
            block[index] = left + right;
            block[index + half] = left - right;
        }
    }
}

fn check_length(values: &[F]) {
    assert!(!values.is_empty() && values.len().is_power_of_two() && values.len() <= 1 << 24);
}

/// Canonical field arithmetic, with the first 12 stages fused within each tile.
pub fn blocked12(values: &mut [F]) {
    check_length(values);
    for tile in values.chunks_mut(TILE) {
        let mut half = 1;
        while half < tile.len() {
            field_stage(tile, half);
            half *= 2;
        }
    }
    let mut half = TILE;
    while half < values.len() {
        field_stage(values, half);
        half *= 2;
    }
}

/// Lazily evaluates at most 12 low stages, normalizes each tile, then uses field arithmetic.
/// Raw inputs are < 2^127; each signed tile intermediate has magnitude < 2^139.
pub fn wide256_tile12(values: &mut [F], scratch: &mut [BigInt<4>]) {
    check_length(values);
    assert!(scratch.len() >= values.len().min(TILE));
    for tile in values.chunks_mut(TILE) {
        let work = &mut scratch[..tile.len()];
        for (target, value) in work.iter_mut().zip(tile.iter()) {
            *target = lift(*value);
        }
        wide_low_stages(work);
        for (target, value) in tile.iter_mut().zip(work.iter()) {
            *target = normalize(*value);
        }
    }
    let mut half = TILE;
    while half < values.len() {
        field_stage(values, half);
        half *= 2;
    }
}

/// Keeps all stages in signed 256-bit storage and normalizes only the final column.
/// For lengths <= 2^24, magnitude is < 2^151, safely within the signed 256-bit range.
pub fn wide256_full12(values: &mut [F], scratch: &mut [BigInt<4>]) {
    check_length(values);
    assert!(scratch.len() >= values.len());
    let work = &mut scratch[..values.len()];
    for (target, value) in work.iter_mut().zip(values.iter()) {
        *target = lift(*value);
    }
    for tile in work.chunks_mut(TILE) {
        wide_low_stages(tile);
    }
    let mut half = TILE;
    while half < work.len() {
        wide_stage(work, half);
        half *= 2;
    }
    for (target, value) in values.iter_mut().zip(work.iter()) {
        *target = normalize(*value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{AdditiveGroup, Field, PrimeField, UniformRand};
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
    use brakefold::qafold_short::{short_wht_in_place, ShortQaCode};

    fn negate(value: BigInt<4>) -> BigInt<4> {
        let mut result = BigInt([0; 4]);
        result.sub_with_borrow(&value);
        result
    }
    fn raw(value: u128) -> F {
        F::new_unchecked(BigInt([value as u64, (value >> 64) as u64]))
    }
    fn ordinary_residue(value: BigInt<4>) -> u128 {
        let bytes: Vec<u8> = value.0.iter().flat_map(|word| word.to_le_bytes()).collect();
        let words = F::from_le_bytes_mod_order(&bytes).into_bigint().0;
        u128::from(words[0]) | (u128::from(words[1]) << 64)
    }
    fn kernel(mode: usize, values: &mut [F], scratch: &mut [BigInt<4>]) {
        match mode {
            0 => blocked12(values),
            1 => wide256_tile12(values, scratch),
            2 => wide256_full12(values, scratch),
            _ => unreachable!(),
        }
    }
    #[test]
    fn carry_borrow_and_twos_complement() {
        let one = BigInt([1, 0, 0, 0]);
        let mut maximum = BigInt([u64::MAX; 4]);
        assert!(maximum.add_with_carry(&one));
        assert_eq!(maximum, BigInt([0; 4]));
        assert!(maximum.sub_with_borrow(&one));
        assert_eq!(maximum, BigInt([u64::MAX; 4]));
        let mut boundary = BigInt([u64::MAX, 0, 0, 0]);
        assert!(!boundary.add_with_carry(&one));
        assert_eq!(boundary, BigInt([0, 1, 0, 0]));
        assert!(!boundary.sub_with_borrow(&one));
        assert_eq!(boundary, BigInt([u64::MAX, 0, 0, 0]));
    }
    #[test]
    fn signed_and_unsigned_reduction_edges() {
        let mut cases: Vec<BigInt<4>> = [
            0,
            1,
            MODULUS - 1,
            MODULUS,
            MODULUS + 1,
            2 * MODULUS,
            1u128 << 127,
        ]
        .into_iter()
        .map(|x| BigInt([x as u64, (x >> 64) as u64, 0, 0]))
        .collect();
        cases.extend([
            BigInt([0, 0, 1 << 11, 0]),
            BigInt([0, 0, 0, 1 << 63]),
            BigInt([u64::MAX; 4]),
            BigInt([u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 1]),
        ]);
        let mut rng = StdRng::seed_from_u64(0x256127);
        for _ in 0..256 {
            cases.push(BigInt(std::array::from_fn(|_| rng.next_u64())));
        }
        for value in cases {
            assert_eq!(reduce_unsigned(value), ordinary_residue(value));
            for signed in [value, negate(value)] {
                let negative = signed.0[3] >> 63 != 0;
                let magnitude = if negative { negate(signed) } else { signed };
                let r = ordinary_residue(magnitude);
                let expected = if negative && r != 0 { MODULUS - r } else { r };
                assert_eq!(normalize(signed), raw(expected));
            }
        }
        assert_eq!(reduce_unsigned(BigInt([u64::MAX; 4])), 3);
        assert_eq!(normalize(BigInt([0, 0, 0, 1 << 63])), raw(MODULUS - 2));
        assert_eq!(normalize(lift(F::ONE)), F::ONE);
        assert_eq!(lift(F::ONE), BigInt([2, 0, 0, 0]));
    }
    #[test]
    fn wht_parity_and_involution_all_boundaries() {
        let mut rng = StdRng::seed_from_u64(0x256128);
        for log_k in [0, 1, 6, 11, 12, 13, 16] {
            let k = 1usize << log_k;
            for pattern in 0..5 {
                let input: Vec<F> = (0..k)
                    .map(|i| match pattern {
                        0 => F::rand(&mut rng),
                        1 => raw(MODULUS - 1),
                        2 => F::ZERO,
                        3 => {
                            if i % 2 == 0 {
                                raw(MODULUS - 1)
                            } else {
                                raw(1)
                            }
                        }
                        _ => {
                            if i % 2 == 0 {
                                raw(1)
                            } else {
                                raw(MODULUS - 1)
                            }
                        }
                    })
                    .collect();
                let mut reference = input.clone();
                short_wht_in_place(&mut reference).unwrap();
                let mut scratch = vec![BigInt([0; 4]); k];
                for mode in 0..3 {
                    let mut values = input.clone();
                    kernel(mode, &mut values, &mut scratch);
                    assert_eq!(
                        values, reference,
                        "log_k={log_k}, pattern={pattern}, mode={mode}"
                    );
                    assert!(
                        values
                            .iter()
                            .all(|v| (u128::from(v.0 .0[0]) | (u128::from(v.0 .0[1]) << 64))
                                < MODULUS)
                    );
                    kernel(mode, &mut values, &mut scratch);
                    assert!(values
                        .iter()
                        .zip(&input)
                        .all(|(a, b)| *a == *b * F::from(k as u64)));
                }
            }
        }
    }
    #[test]
    fn nonsystematic_code_parity() {
        let mut rng = StdRng::seed_from_u64(0x256129);
        for log_k in [1, 6, 12, 13] {
            let k = 1usize << log_k;
            let code = ShortQaCode::<F>::from_group_algebra(
                (0..2)
                    .map(|_| (0..k).map(|_| F::rand(&mut rng)).collect())
                    .collect(),
            )
            .unwrap();
            let input: Vec<F> = (0..k).map(|_| F::rand(&mut rng)).collect();
            let mut expected = vec![F::ZERO; 2 * k];
            code.encode_base_into(&input, &mut expected).unwrap();
            assert_ne!(&expected[..k], input.as_slice());
            for mode in 0..3 {
                let mut output = vec![F::ZERO; 2 * k];
                let mut scratch = vec![BigInt([0; 4]); k];
                output[..k].copy_from_slice(&input);
                let (spectrum, remaining) = output.split_at_mut(k);
                kernel(mode, spectrum, &mut scratch);
                for ((target, value), alpha) in remaining
                    .iter_mut()
                    .zip(spectrum.iter())
                    .zip(&code.alphas()[1])
                {
                    *target = *value * *alpha;
                }
                kernel(mode, remaining, &mut scratch);
                for (value, alpha) in spectrum.iter_mut().zip(&code.alphas()[0]) {
                    *value *= *alpha;
                }
                kernel(mode, spectrum, &mut scratch);
                assert_eq!(output, expected);
            }
        }
    }
}
