//! Direct verification for the final TensorSwitch recursion messages.
//!
//! At the base case the two remaining linear oracles are short enough to be
//! sent as non-oracle messages. The verifier evaluates the pending claims
//! directly on those vectors, as in the trivial commitment of Lemma 8.1.

use ark_ff::PrimeField;

/// Pending evaluations discharged by the two terminal linear oracles.
#[derive(Clone, Debug)]
pub struct TensorSwitchTailClaim<F> {
    /// Evaluation points for the two terminal multilinear oracles.
    pub points: [Vec<F>; 2],
    /// Claimed evaluations of the two terminal multilinear oracles.
    pub values: [F; 2],
}

/// Final non-oracle vectors sent by the TensorSwitch prover.
#[derive(Clone, Debug)]
pub struct TensorSwitchTailProof<F> {
    /// Complete terminal vectors sent for direct verification.
    pub linear_oracles: [Vec<F>; 2],
}

fn mle_eval_from_point<F: PrimeField>(values: &[F], point: &[F]) -> Option<F> {
    if values.len() != (1usize).checked_shl(point.len() as u32)? || values.is_empty() {
        return None;
    }

    let mut current = values.to_vec();
    let mut current_len = current.len();
    for challenge in point {
        let half = current_len / 2;
        let (left, right) = current[..current_len].split_at_mut(half);
        for index in 0..half {
            left[index] += right[index] * *challenge;
        }
        current_len = half;
    }
    Some(current[0])
}

impl<F> TensorSwitchTailProof<F>
where
    F: PrimeField,
{
    /// Constructs the direct evaluation claims for the terminal vectors.
    pub fn claim(&self, points: [&[F]; 2]) -> Option<TensorSwitchTailClaim<F>> {
        let values = [
            mle_eval_from_point(&self.linear_oracles[0], points[0])?,
            mle_eval_from_point(&self.linear_oracles[1], points[1])?,
        ];
        Some(TensorSwitchTailClaim {
            points: [points[0].to_vec(), points[1].to_vec()],
            values,
        })
    }

    /// Directly verifies both terminal evaluation claims.
    pub fn verify(
        &self,
        expected_oracle_len: usize,
        expected_points: [&[F]; 2],
        claim: &TensorSwitchTailClaim<F>,
    ) -> bool {
        if expected_oracle_len == 0 || !expected_oracle_len.is_power_of_two() {
            return false;
        }
        let point_len = expected_oracle_len.ilog2() as usize;
        if self
            .linear_oracles
            .iter()
            .any(|oracle| oracle.len() != expected_oracle_len)
            || expected_points.iter().any(|point| point.len() != point_len)
            || claim.points[0] != expected_points[0]
            || claim.points[1] != expected_points[1]
        {
            return false;
        }

        mle_eval_from_point(&self.linear_oracles[0], expected_points[0]) == Some(claim.values[0])
            && mle_eval_from_point(&self.linear_oracles[1], expected_points[1])
                == Some(claim.values[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{fields::Fp64, MontBackend, MontConfig};

    #[derive(MontConfig)]
    #[modulus = "18446744069414584321"]
    #[generator = "7"]
    struct TestFieldConfig;

    type TestField = Fp64<MontBackend<TestFieldConfig, 1>>;

    fn proof() -> TensorSwitchTailProof<TestField> {
        TensorSwitchTailProof {
            linear_oracles: [
                vec![
                    TestField::from(1u64),
                    TestField::from(2u64),
                    TestField::from(3u64),
                    TestField::from(0u64),
                ],
                vec![
                    TestField::from(4u64),
                    TestField::from(5u64),
                    TestField::from(6u64),
                    TestField::from(0u64),
                ],
            ],
        }
    }

    fn points() -> [Vec<TestField>; 2] {
        [
            vec![TestField::from(2u64), TestField::from(3u64)],
            vec![TestField::from(5u64), TestField::from(7u64)],
        ]
    }

    #[test]
    fn prover_builds_both_terminal_claims() {
        let proof = proof();
        let points = points();
        let claim = proof
            .claim([&points[0], &points[1]])
            .expect("valid tail shape");

        assert_eq!(claim.points, points);
        assert_eq!(
            claim.values,
            [TestField::from(13u64), TestField::from(69u64)]
        );
    }

    #[test]
    fn valid_terminal_vectors_discharge_both_claims() {
        let proof = proof();
        let points = points();
        let claim = proof
            .claim([&points[0], &points[1]])
            .expect("valid tail shape");

        assert!(proof.verify(4, [&points[0], &points[1]], &claim));
    }

    #[test]
    fn tampered_terminal_vector_is_rejected() {
        let mut proof = proof();
        let points = points();
        let claim = proof
            .claim([&points[0], &points[1]])
            .expect("valid tail shape");
        proof.linear_oracles[1][2] += TestField::from(1u64);

        assert!(!proof.verify(4, [&points[0], &points[1]], &claim));
    }

    #[test]
    fn tampered_terminal_claim_is_rejected() {
        let proof = proof();
        let points = points();
        let mut claim = proof
            .claim([&points[0], &points[1]])
            .expect("valid tail shape");
        claim.values[0] += TestField::from(1u64);

        assert!(!proof.verify(4, [&points[0], &points[1]], &claim));
    }

    #[test]
    fn transcript_point_mismatch_is_rejected() {
        let proof = proof();
        let points = points();
        let claim = proof
            .claim([&points[0], &points[1]])
            .expect("valid tail shape");
        let wrong_point = vec![TestField::from(8u64), TestField::from(9u64)];

        assert!(!proof.verify(4, [&wrong_point, &points[1]], &claim));
    }
}
