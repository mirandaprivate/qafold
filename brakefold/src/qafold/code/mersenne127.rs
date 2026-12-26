//! Mersenne-127 backend for the width-aware QA folding implementation.

use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    AdditiveGroup, BigInt, Field, PrimeField,
};
use poly_commit::Error;

use super::{ShortBaseField, ShortExtensionField, ShortFieldElement, ShortQaDecideSetupMode};

/// The same arkworks Montgomery backend used by the main QAFold benchmark.
#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

/// The prime field with modulus 2^127 - 1, using the main benchmark arithmetic.
pub type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;

impl ShortFieldElement for Mersenne127 {
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn one() -> Self {
        Self::ONE
    }

    fn wht_butterflies(left: &mut [Self], right: &mut [Self], simd: bool) {
        #[cfg(feature = "parallel")]
        if simd && left.len() >= 4 {
            crate::qafold_row_major::column_butterflies(left, right);
            return;
        }
        let _ = simd;
        for (a, b) in left.iter_mut().zip(right) {
            let (x, y) = (*a, *b);
            *a = x + y;
            *b = x - y;
        }
    }
}

impl ShortBaseField for Mersenne127 {
    const NAME: &'static str = "Mersenne127";
    const MODULUS: u128 = (1u128 << 127) - 1;
    const CANONICAL_BYTES: usize = 16;
    const EXTENSION_DEGREE: usize = 1;
    const DECIDE_SETUP_MODE: ShortQaDecideSetupMode = ShortQaDecideSetupMode::DirectInterleavedV1;
    const TOP_HALF_RATE_LEVELS: usize = 2;
    const FINITE_LENGTH_PROXIMITY: bool = true;
    type Extension = Self;

    #[inline]
    fn from_u64(value: u64) -> Self {
        Self::from(value)
    }

    #[inline]
    fn to_canonical_u64(self) -> u64 {
        u64::try_from(self.to_canonical_u128())
            .expect("Mersenne127 representative does not fit in u64")
    }

    #[inline]
    fn from_canonical_u64_checked(value: u64) -> Option<Self> {
        Some(Self::from(value))
    }

    #[inline]
    fn to_canonical_u128(self) -> u128 {
        // Montgomery R = 2^128 mod (2^127 - 1) = 2. Dividing a
        // canonical Montgomery representative by two is a 127-bit rotation.
        let raw = self.0.0[0] as u128 | ((self.0.0[1] as u128) << 64);
        (raw >> 1) | ((raw & 1) << 126)
    }

    #[inline]
    fn from_canonical_u128_checked(value: u128) -> Option<Self> {
        Self::from_bigint(BigInt([value as u64, (value >> 64) as u64]))
    }

    #[inline]
    fn write_canonical_bytes(self, output: &mut [u8]) -> Result<(), Error> {
        if output.len() != Self::CANONICAL_BYTES {
            return Err(Error::EncodingError);
        }
        output.copy_from_slice(&self.to_canonical_u128().to_le_bytes());
        Ok(())
    }

    #[inline]
    fn from_canonical_bytes(input: &[u8]) -> Option<Self> {
        Self::from_canonical_u128_checked(u128::from_le_bytes(input.try_into().ok()?))
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        self.inverse()
    }
}

impl ShortExtensionField<Mersenne127> for Mersenne127 {
    #[inline]
    fn from_base(value: Self) -> Self {
        value
    }

    #[inline]
    fn from_basis_coefficients_fn<F>(mut coefficient: F) -> Self
    where
        F: FnMut(usize) -> Self,
    {
        coefficient(0)
    }

    #[inline]
    fn basis_coefficients(&self) -> &[Self] {
        core::slice::from_ref(self)
    }

    #[inline]
    fn mul_base(self, scalar: Self) -> Self {
        mersenne127_montgomery_product(self, scalar)
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        self.inverse()
    }
}


/// Multiplies the existing two-limb Montgomery representatives without a
/// generic Montgomery reduction. No field representation or wire format changes.
#[inline(always)]
fn mersenne127_montgomery_product(left: Mersenne127, right: Mersenne127) -> Mersenne127 {
    let a0 = left.0.0[0] as u128;
    let a1 = left.0.0[1] as u128;
    let b0 = right.0.0[0] as u128;
    let b1 = right.0.0[1] as u128;
    let low_product = a0 * b0;
    let cross0 = a0 * b1;
    let cross1 = a1 * b0;
    // Each cross low limb is at most 2^64-1, so this sum fits in u128.
    let middle = (low_product >> 64) + (cross0 as u64 as u128) + (cross1 as u64 as u128);
    let high = a1 * b1 + (cross0 >> 64) + (cross1 >> 64) + (middle >> 64);
    let low = (low_product as u64 as u128) | ((middle as u64 as u128) << 64);
    let modulus = (1u128 << 127) - 1;
    // The full product is below 2^254. Split at bit 127 and use 2^127 = 1;
    // the resulting sum is below 2p and cannot overflow u128.
    let folded = (low & modulus) + ((low >> 127) | (high << 1));
    let reduced = if folded >= modulus { folded - modulus } else { folded };
    // One Montgomery factor remains to remove: R^-1 is division by two.
    let montgomery = (reduced >> 1) | ((reduced & 1) << 126);
    Mersenne127::new_unchecked(BigInt([montgomery as u64, (montgomery >> 64) as u64]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qafold_short::{
        qafold_short_index_for_level_with_recursive_index, sample_generator_element, ShortQaCode, ShortQaFold,
    };
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};


    #[test]
    fn mersenne127_fast_product_and_rotation_match_arkworks() {
        let modulus = (1u128 << 127) - 1;
        assert_eq!(Mersenne127::ONE.0, BigInt([2, 0]));
        let raw = |value: u128| {
            assert!(value < modulus);
            Mersenne127::new_unchecked(BigInt([value as u64, (value >> 64) as u64]))
        };
        let boundaries = [0, 1, 2, 3, u64::MAX as u128 - 1, u64::MAX as u128,
            1u128 << 64, (1u128 << 64) + 1, (1u128 << 126) - 1,
            1u128 << 126, (1u128 << 126) + 1, modulus - 2, modulus - 1];
        let check = |left: Mersenne127, right: Mersenne127| {
            assert_eq!(mersenne127_montgomery_product(left, right), left * right);
            assert_eq!(ShortExtensionField::mul_base(left, right), left * right);
            let limbs = left.into_bigint().0;
            let canonical = limbs[0] as u128 | ((limbs[1] as u128) << 64);
            assert_eq!(left.to_canonical_u128(), canonical);
            let mut bytes = [0u8; 16];
            ShortBaseField::write_canonical_bytes(left, &mut bytes).unwrap();
            assert_eq!(bytes, canonical.to_le_bytes());
        };
        for &left in &boundaries {
            for &right in &boundaries { check(raw(left), raw(right)); }
        }
        let mut rng = StdRng::seed_from_u64(0x127_20261120);
        for _ in 0..100_000 {
            let left = ((rng.next_u64() as u128) | ((rng.next_u64() as u128) << 64)) % modulus;
            let right = ((rng.next_u64() as u128) | ((rng.next_u64() as u128) << 64)) % modulus;
            check(raw(left), raw(right));
        }
    }

    #[test]
    fn mersenne127_arithmetic_and_canonical_codec() {
        let modulus = <Mersenne127 as ShortBaseField>::MODULUS;
        let one = Mersenne127::from(1u64);
        let minus_one = Mersenne127::from_canonical_u128_checked(modulus - 1).unwrap();
        assert_eq!(minus_one + one, Mersenne127::ZERO);
        assert_eq!(minus_one * minus_one, one);
        assert_eq!(
            Mersenne127::from_canonical_u128_checked(1u128 << 126).unwrap()
                * Mersenne127::from(2u64),
            one
        );
        for canonical in [0, 1, 1u128 << 80, 1u128 << 126, modulus - 1] {
            let value = Mersenne127::from_canonical_u128_checked(canonical).unwrap();
            assert_eq!(value.to_canonical_u128(), canonical);
            let mut encoded = [0u8; 16];
            ShortBaseField::write_canonical_bytes(value, &mut encoded).unwrap();
            assert_eq!(encoded, canonical.to_le_bytes());
            assert_eq!(
                <Mersenne127 as ShortBaseField>::from_canonical_bytes(&encoded),
                Some(value)
            );
            assert_eq!(
                <Mersenne127 as ShortExtensionField<Mersenne127>>::from_canonical_bytes(&encoded),
                Some(value)
            );
            if canonical != 0 {
                assert_eq!(value * ShortBaseField::try_inverse(value).unwrap(), one);
            }
        }
        for invalid in [modulus, modulus + 1, u128::MAX] {
            assert!(Mersenne127::from_canonical_u128_checked(invalid).is_none());
            assert!(
                <Mersenne127 as ShortBaseField>::from_canonical_bytes(&invalid.to_le_bytes())
                    .is_none()
            );
        }
        assert!(<Mersenne127 as ShortBaseField>::from_canonical_bytes(&[0u8; 8]).is_none());
        assert_eq!(
            Mersenne127::canonical_modulus_bytes(),
            modulus.to_le_bytes()
        );
    }

    #[test]
    fn mersenne127_random_sampling_uses_high_bits_and_rejects_modulus() {
        let modulus = <Mersenne127 as ShortBaseField>::MODULUS;
        assert!(Mersenne127::from_uniform_bytes(&modulus.to_le_bytes()).is_none());
        assert!(Mersenne127::from_uniform_bytes(&u128::MAX.to_le_bytes()).is_none());
        let wide = (1u128 << 120) + 17;
        assert_eq!(
            Mersenne127::from_uniform_bytes(&wide.to_le_bytes())
                .unwrap()
                .to_canonical_u128(),
            wide
        );
        let mut actual = StdRng::seed_from_u64(127);
        let mut expected = actual.clone();
        let mut high_bits_seen = false;
        for _ in 0..128 {
            let candidate = expected.next_u64() as u128 | ((expected.next_u64() as u128) << 64);
            let canonical = candidate & modulus;
            assert_ne!(canonical, modulus);
            let value = Mersenne127::sample_uniform(&mut actual);
            assert_eq!(value.to_canonical_u128(), canonical);
            high_bits_seen |= canonical > u64::MAX as u128;
        }
        assert!(high_bits_seen);
        let seed = [127u8; 32];
        let coefficient =
            sample_generator_element::<Mersenne127>(&seed, 16, 2, 1, 0, false).unwrap();
        assert!(coefficient.to_canonical_u128() > u64::MAX as u128);
        assert_eq!(
            coefficient.to_canonical_u128(),
            148_575_759_443_410_611_077_618_893_646_241_254_626,
        );
    }

    #[test]
    fn mersenne127_historical_mixed_sequence_matches_reference_parameters() {
        let indices = (0..6)
            .map(|level| qafold_short_index_for_level_with_recursive_index::<Mersenne127>(level, 6, 4).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(indices, [4, 4, 4, 4, 2, 2]);
        let mut queries = Vec::new();
        for (level, &index) in indices.iter().enumerate().rev() {
            // The bound only depends on public code metadata, not coefficients.
            let code = ShortQaCode::<Mersenne127> {
                message_len: 1 << (5 * level),
                index,
                alphas: Vec::new(),
                generator_digest: [0u8; 32],
                nonzero_frequency_sampling: false,
                systematic_first_block: false,
            };
            assert_eq!(code.query_security_bits(100).unwrap(), 100);
            assert_eq!(
                code.proximity_distance_bound(100)
                    .unwrap()
                    .relative_distance
                    .to_bits(),
                code.distance_bound(100)
                    .unwrap()
                    .relative_distance
                    .to_bits()
            );
            queries.push(
                code.num_queries(100, 5, code.codeword_len().unwrap())
                    .unwrap(),
            );
        }
        assert_eq!(queries, [567, 534, 271, 267, 128, 4]);
        let small = ShortQaFold::<Mersenne127>::new(1 << 10, 32, 2, [11u8; 32]).unwrap();
        assert_eq!(small.base_columns().unwrap(), 32);
        assert_eq!(small.rf_layers(), 5);
        assert_eq!(small.proximity_rf_layers(), 0);
        assert_eq!(
            small
                .codes()
                .iter()
                .map(ShortQaCode::index)
                .collect::<Vec<_>>(),
            [2, 2]
        );
    }
}
