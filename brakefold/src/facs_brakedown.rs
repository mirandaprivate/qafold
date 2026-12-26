//! FACS tensor-code instantiation with Brakedown as the base code.

use core::marker::PhantomData;

use ark_crypto_primitives::{crh::CRHScheme, merkle_tree::Config};
use ark_ff::PrimeField;
use poly_commit::Error;

use crate::{
    brakefold::circle_rs_relative_distance,
    code::{BrakedownCode, BrakedownPP},
    facs::{FacsBaseCode, FacsTensorCode},
};

/// Borrowed Brakedown level used as the one-dimensional FACS base code.
#[derive(Clone, Copy)]
pub struct FacsBrakedownBase<'a, F: PrimeField, C: Config, H: CRHScheme> {
    pp: &'a BrakedownPP<F, C, H>,
    level: usize,
    _hash: PhantomData<H>,
}

impl<'a, F, C, H> FacsBrakedownBase<'a, F, C, H>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    /// Selects one initialized Brakedown level as a FACS base code.
    pub fn new(pp: &'a BrakedownPP<F, C, H>, level: usize) -> Result<Self, Error> {
        BrakedownCode::<F, C, H>::message_len_from_level(pp, level)?;
        BrakedownCode::<F, C, H>::codeword_len_from_level(pp, level)?;
        Ok(Self {
            pp,
            level,
            _hash: PhantomData,
        })
    }

    /// Returns the selected recursive Brakedown level.
    pub fn level(&self) -> usize {
        self.level
    }

    /// Returns the borrowed Brakedown parameters.
    pub fn parameters(&self) -> &'a BrakedownPP<F, C, H> {
        self.pp
    }
}

impl<F, C, H> FacsBaseCode<F> for FacsBrakedownBase<'_, F, C, H>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    /// Returns the message length at the selected Brakedown level.
    fn message_len(&self) -> usize {
        BrakedownCode::<F, C, H>::message_len_from_level(self.pp, self.level)
            .expect("validated FACS Brakedown level")
    }

    /// Returns the codeword length at the selected Brakedown level.
    fn codeword_len(&self) -> Result<usize, Error> {
        BrakedownCode::<F, C, H>::codeword_len_from_level(self.pp, self.level)
    }

    /// Encodes one base message with the selected Brakedown code.
    fn encode_into(&self, message: &[F], output: &mut [F]) -> Result<(), Error> {
        BrakedownCode::<F, C, H>::encode_from_level_serial_into(
            message, self.pp, self.level, output,
        )
    }

    /// Returns the certified distance of the selected Brakedown-family level.
    fn relative_distance(&self, _: usize) -> Result<f64, Error> {
        if self.level == self.pp.a_mats.len() {
            circle_rs_relative_distance(self.message_len())
        } else {
            if self.pp.beta_inv == 0 || self.pp.rate_inv <= 1 {
                return Err(Error::EncodingError);
            }
            Ok(1.0 / (self.pp.beta_inv * self.pp.rate_inv) as f64)
        }
    }
}

/// FACS source tensor code instantiated from one Brakedown level.
pub type FacsBrakedownCode<'a, F, C, H> = FacsTensorCode<F, FacsBrakedownBase<'a, F, C, H>>;

/// Owned FACS base encoder with the verified rate-1/2 Brakedown profile.
/// Messages below 2^10 use Circle-RS directly. Sparse messages use alpha=1/4
/// and beta=1/8 with the existing RS suffix. Degree bounds are (12,12) at
/// 2^10, (11,11) at 2^11..=2^12, and (9,10) at 2^13..=2^30.
/// This constructor fixes the BASE message length, not a matrix-PCS witness size.
pub struct FacsOptimizedBrakedown<F: PrimeField, C: Config, H: CRHScheme> {
    pp: Option<BrakedownPP<F, C, H>>,
    message_len: usize,
}

impl<F, C, H> FacsOptimizedBrakedown<F, C, H>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    pub fn sample<R: ark_std::rand::RngCore>(
        log_message_len: usize,
        rng: &mut R,
    ) -> Result<Self, Error> {
        if !(1..=30).contains(&log_message_len) || F::MODULUS_BIT_SIZE < 127 {
            return Err(Error::InvalidParameters(
                "optimized FACS Brakedown requires a >=127-bit field and log base size 1..=30"
                    .into(),
            ));
        }
        let message_len = 1usize
            .checked_shl(log_message_len as u32)
            .ok_or(Error::EncodingError)?;
        if log_message_len < 10 {
            return Ok(Self {
                pp: None,
                message_len,
            });
        }
        let log_rs_n = 12.min(log_message_len - 1);
        let mut pp = BrakedownPP::for_message_len(log_message_len, log_rs_n, 4, 8, 2, 100);
        if pp.matrix_dimensions().1 != message_len {
            return Err(Error::EncodingError);
        }
        pp.setup(rng);
        let (max_c, max_e) = match log_message_len {
            10 => (12, 12),
            11 | 12 => (11, 11),
            _ => (9, 10),
        };
        if pp.a_mats.len() != 1
            || pp.b_mats.len() != 1
            || pp.a_mats[&0].degree() > max_c
            || pp.b_mats[&0].degree() > max_e
        {
            return Err(Error::InvalidParameters(
                "Brakedown layout is outside the verified FACS degree profile".into(),
            ));
        }
        Ok(Self {
            pp: Some(pp),
            message_len,
        })
    }

    /// Returns the actual sampled sparse degrees, or None for the RS base case.
    pub fn sparse_degrees(&self) -> Option<(usize, usize)> {
        self.pp
            .as_ref()
            .map(|pp| (pp.a_mats[&0].degree(), pp.b_mats[&0].degree()))
    }

    pub fn parameters(&self) -> Option<&BrakedownPP<F, C, H>> {
        self.pp.as_ref()
    }
}

impl<F, C, H> FacsBaseCode<F> for FacsOptimizedBrakedown<F, C, H>
where
    F: PrimeField + Send + Sync,
    C: Config + Sync,
    H: CRHScheme + Sync,
{
    fn message_len(&self) -> usize {
        self.message_len
    }
    fn codeword_len(&self) -> Result<usize, Error> {
        self.message_len.checked_mul(2).ok_or(Error::EncodingError)
    }
    fn encode_into(&self, message: &[F], output: &mut [F]) -> Result<(), Error> {
        if message.len() != self.message_len || output.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        if let Some(pp) = &self.pp {
            BrakedownCode::<F, C, H>::encode_from_level_serial_into(message, pp, 0, output)
        } else {
            output.fill(F::zero());
            output[..message.len()].copy_from_slice(message);
            poly_commit::linear_codes::encode_foldable_circle_rs_in_place_serial(
                output,
                message.len(),
            )
        }
    }
    fn relative_distance(&self, security_bits: usize) -> Result<f64, Error> {
        if self.pp.is_some() {
            if security_bits > 110 {
                return Err(Error::InvalidParameters(
                    "Brakedown matrix failure budget is 110 bits".into(),
                ));
            }
            Ok(1.0 / 16.0)
        } else {
            // The FFT evaluates k/2 extension coefficients at k points, then
            // stores each value as two base-field symbols. Each nonzero
            // extension value contributes at least one nonzero scalar.
            circle_rs_relative_distance(self.message_len)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Borrow;

    use ark_crypto_primitives::{
        crh::{CRHScheme, TwoToOneCRHScheme},
        merkle_tree::{Config, IdentityDigestConverter},
    };
    use ark_ff::{fields::Fp128, MontBackend, MontConfig};
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
    use atomic_proof::atomic_protocol::EvalWithPointMat;

    use super::*;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    struct TestFieldConfig;

    type Fr = Fp128<MontBackend<TestFieldConfig, 2>>;

    struct IdentityHasher;

    impl CRHScheme for IdentityHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Returns empty hash parameters for the test hasher.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Copies a test Merkle leaf unchanged.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            Ok(input.borrow().clone())
        }
    }

    struct PairHasher;

    impl CRHScheme for PairHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Returns empty hash parameters for the test hasher.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// XORs bytes for a deterministic test-only digest.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            Ok(input.borrow().clone())
        }
    }

    impl TwoToOneCRHScheme for PairHasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Returns empty compression parameters for the test hasher.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Concatenates child digests for the unused test Merkle tree.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            left: T,
            right: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut output = left.borrow().clone();
            output.extend_from_slice(right.borrow());
            Ok(output)
        }

        /// Delegates test digest compression to pair evaluation.
        fn compress<T: Borrow<Self::Output>>(
            parameters: &Self::Parameters,
            left: T,
            right: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            <Self as TwoToOneCRHScheme>::evaluate(parameters, left, right)
        }
    }

    struct TestMerkleConfig;

    impl Config for TestMerkleConfig {
        type Leaf = Vec<u8>;
        type LeafDigest = Vec<u8>;
        type LeafInnerDigestConverter = IdentityDigestConverter<Vec<u8>>;
        type InnerDigest = Vec<u8>;
        type LeafHash = IdentityHasher;
        type TwoToOneHash = PairHasher;
    }

    type TestPP = BrakedownPP<Fr, TestMerkleConfig, IdentityHasher>;
    type TestFacs<'a> = FacsBrakedownCode<'a, Fr, TestMerkleConfig, IdentityHasher>;

    #[test]
    fn serial_facs_brakedown_base_matches_previous_encoder() {
        let mut rng = StdRng::seed_from_u64(0x5345_5249_414c_4244);
        for log_message_len in [9, 10, 11, 12, 13, 15] {
            let code = FacsOptimizedBrakedown::<Fr, TestMerkleConfig, IdentityHasher>::sample(
                log_message_len,
                &mut rng,
            )
            .unwrap();
            let message = (0..code.message_len())
                .map(|i| Fr::from((i as u64 + 3).pow(3)))
                .collect::<Vec<_>>();
            let mut expected = vec![Fr::from(0u64); code.codeword_len().unwrap()];
            let mut actual = expected.clone();
            if let Some(pp) = code.parameters() {
                BrakedownCode::<Fr, TestMerkleConfig, IdentityHasher>::encode_from_level_serial_projection_into(
                    &message, pp, 0, &mut expected,
                ).unwrap();
                let base = FacsBrakedownBase::new(pp, 0).unwrap();
                base.encode_into(&message, &mut actual).unwrap();
                assert_eq!(actual, expected);
            } else {
                expected[..message.len()].copy_from_slice(&message);
                poly_commit::linear_codes::encode_foldable_circle_rs_in_place(
                    &mut expected,
                    message.len(),
                )
                .unwrap();
            }
            code.encode_into(&message, &mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn optimized_circle_rs_distance_uses_scalar_coordinates() {
        let mut rng = StdRng::seed_from_u64(0x4349_5243_4c45);
        for log in [3, 4, 9] {
            let code = FacsOptimizedBrakedown::<Fr, TestMerkleConfig, IdentityHasher>::sample(
                log, &mut rng,
            )
            .unwrap();
            let k = code.message_len();
            let mut message = vec![Fr::from(0u64); k];
            // This polynomial has scalar weight 3k/4, below the ordinary
            // [2k,k] RS distance k+1 previously used by this adapter.
            message[k / 8] = Fr::from(1u64);
            message[3 * k / 8] = Fr::from(1u64);
            let mut word = vec![Fr::from(0u64); 2 * k];
            code.encode_into(&message, &mut word).unwrap();
            let weight = word
                .iter()
                .filter(|value| **value != Fr::from(0u64))
                .count();
            assert_eq!(weight, 3 * k / 4);
            let guaranteed_weight = k / 2 + 1;
            assert!(guaranteed_weight <= weight && weight < k + 1);
            assert_eq!(
                code.relative_distance(103).unwrap(),
                guaranteed_weight as f64 / (2 * k) as f64
            );
        }
    }

    #[test]
    fn brakedown_facs_uses_the_squared_top_level_distance() {
        let mut rng = StdRng::seed_from_u64(0x4641_4353_4252_414b);
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut rng);
        let base = FacsBrakedownBase::new(&pp, 0).unwrap();
        let code = TestFacs::new(base, 32, 0.0).unwrap();

        assert_eq!(code.proximity().base_relative_distance, 1.0 / 16.0);
        assert_eq!(code.proximity().tensor_relative_distance, 1.0 / 256.0);
        assert_eq!(
            code.dimensions().message_len,
            code.dimensions().base_message_len.pow(2)
        );
    }

    #[test]
    fn borrowed_circle_base_uses_the_scalar_distance_bound() {
        let mut rng = StdRng::seed_from_u64(0x4349_5243_4c45_4244);
        let mut pp = TestPP::new(12, 8, 4, 8, 2, 100);
        pp.setup(&mut rng);
        let base = FacsBrakedownBase::new(&pp, pp.a_mats.len()).unwrap();
        let k = base.message_len();
        assert_eq!(base.relative_distance(100).unwrap(),
            (k / 2 + 1) as f64 / (2 * k) as f64);
    }

    #[test]
    fn brakedown_tensor_generator_reduction_rejects_a_bad_value() {
        let mut rng = StdRng::seed_from_u64(0x4641_4353_4745_4e52);
        let mut pp = TestPP::new(10, 8, 4, 8, 2, 100);
        pp.setup(&mut rng);
        let code = TestFacs::new(FacsBrakedownBase::new(&pp, 0).unwrap(), 16, 0.0).unwrap();
        let index = code.build_generator_index().unwrap();
        let row_log = code.dimensions().base_codeword_len.ilog2() as usize;
        let message_log = code.dimensions().base_message_len.ilog2() as usize;
        let left = (0..2 * row_log)
            .map(|index| Fr::from(index as u64 + 2))
            .collect::<Vec<_>>();
        let right = (0..2 * message_log)
            .map(|index| Fr::from(index as u64 + 17))
            .collect::<Vec<_>>();
        let value = code.evaluate_generator_mle(&index, &left, &right).unwrap();
        let valid = EvalWithPointMat {
            value,
            point: (left.clone(), right.clone()),
        };
        let invalid = EvalWithPointMat {
            value: value + Fr::from(1u64),
            point: (left, right),
        };

        let state = code
            .prepare_generator_oracles(&index, &valid.point.0)
            .unwrap();
        let (message, reduction) = code.reduce_prover(&state, &valid).unwrap();
        assert!(reduction.ok);
        assert!(!code.verify_as_subprotocol(&invalid, &message).unwrap().ok);
    }
    include!("facs_brakedown_threshold_tests.rs");
}
