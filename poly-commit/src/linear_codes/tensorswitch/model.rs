//! Query and communication counts for TensorSwitch linear-code variants.
//!
//! TensorSwitch currently has no public reference implementation. These counts
//! combine the paper's generic linear-code formulas with a caller-supplied code
//! distance and rate. They deliberately remain separate from the native
//! Brakefold and QAFold protocol implementations.

/// Digest size used by the BLAKE2s Merkle model.
pub const BLAKE2S_DIGEST_BYTES: u128 = 32;

/// Canonical byte length of one Mersenne127 field element.
pub const MERSENNE127_FIELD_BYTES: u128 = 16;

/// Inverse Brakedown row-sparsity parameter used by the repository benchmarks.
pub const BRAKEDOWN_ALPHA_INV: u32 = 4;
/// Inverse Brakedown column-sparsity parameter used by the repository benchmarks.
pub const BRAKEDOWN_BETA_INV: u32 = 8;
/// Inverse Brakedown code rate used by the repository benchmarks.
pub const BRAKEDOWN_RATE_INV: u32 = 2;

/// Leading-term operation and communication counts for one witness size.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorSwitchBrakedownCounts {
    /// Number of field elements in the original witness.
    pub witness_size: u128,
    /// Number of oracle queries required for the requested security level.
    pub query_count: u128,
    /// Message elements processed across both tensor-encoding directions.
    pub tensor_encoder_message_elements: u128,
    /// Leading field-multiplication count for commitment generation.
    pub commitment_field_multiplications: u128,
    /// BLAKE2s calls for the materialized main-oracle Merkle tree.
    pub commitment_hashes: u128,
    /// Leading field-multiplication count for opening generation.
    pub opening_field_multiplications: u128,
    /// Total materialized field elements across recursive proof oracles.
    pub opening_oracle_elements: u128,
    /// Number of recursive proof-oracle commitments in the efficiency model.
    pub recursive_oracle_count: u128,
    /// BLAKE2s calls used to commit the recursive opening oracles.
    pub opening_hashes: u128,
    /// Two terminal vectors plus a coefficient-one `log n` scalar term.
    pub terminal_field_elements: u128,
    /// Length of each terminal linear oracle in the Lemma 8.1 base case.
    pub tail_oracle_elements: u128,
    /// Multiplications used to evaluate both terminal MLE claims directly.
    pub tail_verifier_field_multiplications: u128,
    /// Authentication-path depth in the materialized main oracle.
    pub merkle_path_depth: u128,
    /// Modeled serialized proof size in bytes.
    pub proof_size_bytes: u128,
    /// Field multiplications performed by the efficiency verifier.
    pub verifier_field_multiplications: u128,
    /// BLAKE2s calls performed by the efficiency verifier.
    pub verifier_hashes: u128,
}

/// Returns the leading TensorSwitch counts for a rate-compatible code.
///
/// The caller supplies the relative-distance value used in the paper's query
/// expression. This helper deliberately does not claim that the supplied code
/// satisfies TensorSwitch's list-decoding or correlated-agreement assumptions.
pub fn tensor_switch_counts_from_distance(
    log_witness: u32,
    security_bits: u32,
    relative_distance: f64,
    rate_inv: u32,
) -> Result<TensorSwitchBrakedownCounts, &'static str> {
    if log_witness == 0 || log_witness >= 64 {
        return Err("log_witness must be in 1..64");
    }
    if security_bits == 0 {
        return Err("security_bits must be positive");
    }
    if !(relative_distance > 0.0 && relative_distance < 1.0) {
        return Err("relative_distance must be in (0, 1)");
    }
    if rate_inv <= 1 || !rate_inv.is_power_of_two() {
        return Err("rate_inv must be a power of two greater than one");
    }

    let witness_size = 1u128 << log_witness;
    let rejection_bits_per_query = -(1.0 - relative_distance * relative_distance).log2();
    let query_count = (f64::from(security_bits) / rejection_bits_per_query).ceil() as u128;
    let rate_expansion = u128::from(rate_inv);

    let tensor_encoder_message_elements = (1 + rate_expansion) * witness_size;
    let commitment_field_multiplications = 3 * witness_size;
    let main_oracle_elements = rate_expansion * rate_expansion * witness_size;
    let commitment_hashes = 2 * main_oracle_elements - 1;
    let opening_field_multiplications = 6 * witness_size;
    let opening_oracle_elements = ((f64::from(security_bits) * witness_size as f64)
        .powf(0.51)
        .ceil() as u128)
        .next_power_of_two();
    let recursive_oracle_count = u128::from(log_witness.ceil_log2());
    let tail_oracle_elements = u128::from(security_bits).next_power_of_two();
    let terminal_field_elements = 2 * tail_oracle_elements + u128::from(log_witness);
    let tail_verifier_field_multiplications = 2 * (tail_oracle_elements - 1);
    let opening_hashes = 2 * opening_oracle_elements - recursive_oracle_count;

    let merkle_path_depth = u128::from(log_witness + 2 * rate_inv.ilog2());
    let proof_size_bytes = query_count
        * (merkle_path_depth * BLAKE2S_DIGEST_BYTES + MERSENNE127_FIELD_BYTES)
        + recursive_oracle_count * BLAKE2S_DIGEST_BYTES
        + terminal_field_elements * MERSENNE127_FIELD_BYTES;
    let verifier_field_multiplications =
        u128::from(security_bits) * u128::from(log_witness) + tail_verifier_field_multiplications;
    let verifier_hashes = query_count * (merkle_path_depth + 1) + 1;

    Ok(TensorSwitchBrakedownCounts {
        witness_size,
        query_count,
        tensor_encoder_message_elements,
        commitment_field_multiplications,
        commitment_hashes,
        opening_field_multiplications,
        opening_oracle_elements,
        recursive_oracle_count,
        opening_hashes,
        terminal_field_elements,
        tail_oracle_elements,
        tail_verifier_field_multiplications,
        merkle_path_depth,
        proof_size_bytes,
        verifier_field_multiplications,
        verifier_hashes,
    })
}

trait CeilLog2 {
    fn ceil_log2(self) -> u32;
}

impl CeilLog2 for u32 {
    fn ceil_log2(self) -> u32 {
        if self <= 1 {
            0
        } else {
            u32::BITS - (self - 1).leading_zeros()
        }
    }
}

/// Returns the TensorSwitch counts for the repository's Brakedown code.
///
/// The Brakedown design distance is `1 / (beta_inv * rate_inv)`. TensorSwitch
/// then applies its tensor-code query expression
/// `ceil(lambda / -log2(1 - distance^2))`. The encoder count is expressed as
/// the number of input message elements processed by a linear-time Brakedown
/// encoder. For a square tensor of a rate `1 / rate_inv` code, this is
/// `(1 + rate_inv) * n`.
///
/// The proof-size count contains the dominant main-oracle Merkle paths, one
/// opened field element per query, the recursive oracle roots, two directly
/// checked terminal vectors of length `n_star`, and a coefficient-one `log n`
/// scalar term. We instantiate `n_star` as the next power of two at least the
/// security parameter. The theorem only requires `n_star = O(lambda)`, so this
/// remains an efficiency model rather than an exact protocol serialization.
pub fn tensor_switch_brakedown_counts(
    log_witness: u32,
    security_bits: u32,
    beta_inv: u32,
    rate_inv: u32,
) -> Result<TensorSwitchBrakedownCounts, &'static str> {
    if beta_inv == 0 {
        return Err("beta_inv must be positive");
    }
    let distance = 1.0 / f64::from(beta_inv * rate_inv);
    tensor_switch_counts_from_distance(log_witness, security_bits, distance, rate_inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repository_brakedown_distance_drives_tensor_queries() {
        let counts =
            tensor_switch_brakedown_counts(20, 100, BRAKEDOWN_BETA_INV, BRAKEDOWN_RATE_INV)
                .unwrap();
        assert_eq!(counts.query_count, 17_710);
    }

    #[test]
    fn leading_counts_match_rate_half_brakedown_formulas() {
        let counts =
            tensor_switch_brakedown_counts(20, 100, BRAKEDOWN_BETA_INV, BRAKEDOWN_RATE_INV)
                .unwrap();
        let n = 1u128 << 20;

        assert_eq!(counts.tensor_encoder_message_elements, 3 * n);
        assert_eq!(counts.commitment_field_multiplications, 3 * n);
        assert_eq!(counts.commitment_hashes, 8 * n - 1);
        assert_eq!(counts.opening_field_multiplications, 6 * n);
        assert_eq!(counts.opening_oracle_elements, 1 << 14);
        assert_eq!(counts.recursive_oracle_count, 5);
        assert_eq!(counts.opening_hashes, 2 * (1 << 14) - 5);
        assert_eq!(counts.terminal_field_elements, 276);
        assert_eq!(counts.tail_oracle_elements, 128);
        assert_eq!(counts.tail_verifier_field_multiplications, 254);
        assert_eq!(counts.merkle_path_depth, 22);
        assert_eq!(
            counts.proof_size_bytes,
            17_710 * (22 * BLAKE2S_DIGEST_BYTES + MERSENNE127_FIELD_BYTES)
                + 5 * BLAKE2S_DIGEST_BYTES
                + 276 * MERSENNE127_FIELD_BYTES
        );
        assert_eq!(counts.verifier_field_multiplications, 2_254);
        assert_eq!(counts.verifier_hashes, 17_710 * 23 + 1);
    }

    #[test]
    fn path_model_grows_with_the_main_oracle_depth() {
        let small = tensor_switch_brakedown_counts(20, 100, BRAKEDOWN_BETA_INV, BRAKEDOWN_RATE_INV)
            .unwrap();
        let large = tensor_switch_brakedown_counts(32, 100, BRAKEDOWN_BETA_INV, BRAKEDOWN_RATE_INV)
            .unwrap();

        assert!(large.proof_size_bytes > small.proof_size_bytes);
        assert!(large.verifier_hashes > small.verifier_hashes);
    }

    #[test]
    fn larger_distance_reduces_tensor_query_count() {
        let brakedown = tensor_switch_counts_from_distance(20, 100, 1.0 / 16.0, 2).unwrap();
        let qa = tensor_switch_counts_from_distance(20, 100, 0.4, 2).unwrap();

        assert!(qa.query_count < brakedown.query_count);
        assert!(qa.proof_size_bytes < brakedown.proof_size_bytes);
    }
}
