//! FACS tensor-code instantiation with a rank-one QA base code.

use ark_ff::PrimeField;
use poly_commit::Error;

use crate::{
    facs::{FacsBaseCode, FacsTensorCode},
    qafold::QaCode,
};

impl<F> FacsBaseCode<F> for QaCode<F>
where
    F: PrimeField + Send + Sync,
{
    /// Returns the QA message length.
    fn message_len(&self) -> usize {
        QaCode::message_len(self)
    }

    /// Returns the QA codeword length.
    fn codeword_len(&self) -> Result<usize, Error> {
        QaCode::codeword_len(self)
    }

    /// Encodes one QA message directly into the supplied output allocation.
    fn encode_into(&self, message: &[F], output: &mut [F]) -> Result<(), Error> {
        if message.len() != self.message_len() || output.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        output.fill(F::zero());
        output[..message.len()].copy_from_slice(message);
        self.encode_in_place_serial(output)
    }

    /// Returns the finite-length QA distance certified at the target security.
    fn relative_distance(&self, security_bits: usize) -> Result<f64, Error> {
        Ok(self.distance_bound(security_bits)?.relative_distance)
    }
}

/// FACS source tensor code instantiated from a rank-one QA code.
pub type FacsQaCode<F> = FacsTensorCode<F, QaCode<F>>;

#[cfg(test)]
mod tests {
    use ark_ff::{fields::Fp64, MontBackend, MontConfig};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use atomic_proof::atomic_protocol::EvalWithPointMat;

    use super::*;

    #[derive(MontConfig)]
    #[modulus = "18446744069414584321"]
    #[generator = "7"]
    struct TestFieldConfig;

    type Fr = Fp64<MontBackend<TestFieldConfig, 1>>;

    #[test]
    fn qa_facs_squares_the_certified_finite_length_distance() {
        let mut rng = StdRng::seed_from_u64(0x4641_4353_5141_4449);
        let qa = QaCode::<Fr>::sample_systematic(64, 2, &mut rng).unwrap();
        let base_distance = qa.distance_bound(16).unwrap().relative_distance;
        let code = FacsQaCode::new(qa, 16, 0.0).unwrap();

        assert_eq!(code.proximity().base_relative_distance, base_distance);
        assert_eq!(
            code.proximity().tensor_relative_distance,
            base_distance * base_distance
        );
    }

    #[test]
    fn qa_tensor_encoding_and_generator_factorization_are_consistent() {
        let mut rng = StdRng::seed_from_u64(0x4641_4353_5141_4745);
        let qa = QaCode::<Fr>::sample_systematic(8, 2, &mut rng).unwrap();
        let code = FacsQaCode::new(qa, 8, 0.0).unwrap();
        let index = code.build_generator_index().unwrap();
        let message = (0..code.dimensions().message_len)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let encoded = code.encode(&message).unwrap();
        let row_log = code.dimensions().base_codeword_len.ilog2() as usize;
        let message_log = code.dimensions().base_message_len.ilog2() as usize;
        let left = (0..2 * row_log)
            .map(|index| Fr::from(index as u64 + 3))
            .collect::<Vec<_>>();
        let right = (0..2 * message_log)
            .map(|index| Fr::from(index as u64 + 19))
            .collect::<Vec<_>>();
        let value = code.evaluate_generator_mle(&index, &left, &right).unwrap();
        let claim = EvalWithPointMat {
            value,
            point: (left, right),
        };
        let state = code
            .prepare_generator_oracles(&index, &claim.point.0)
            .unwrap();
        let (proof, reduction) = code.reduce_prover(&state, &claim).unwrap();
        let verifier_reduction = code.verify_as_subprotocol(&claim, &proof).unwrap();

        assert_eq!(encoded.len(), code.dimensions().codeword_len);
        assert!(reduction.ok);
        assert!(verifier_reduction.ok);
        assert_eq!(
            reduction.index_claims[0].value * reduction.index_claims[1].value,
            value
        );
    }
}
