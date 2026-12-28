//! Mersenne-127 Quasar with BLAKE3 commitments and Fiat-Shamir transcript.
//! Both layouts expose the logical QA columns in the same order.
use super::*;
use crate::qafold_short::Mersenne127 as Fr;
use ark_crypto_primitives::{crh::TwoToOneCRHScheme, merkle_tree::IdentityDigestConverter};

pub struct LeafIdentityHasher;

impl CRHScheme for LeafIdentityHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    /// Initializes the stateless leaf hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Returns the prehashed leaf bytes unchanged.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        Ok(input.borrow().clone())
    }
}

pub struct Blake3Hasher;

impl CRHScheme for Blake3Hasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    /// Initializes the stateless inner-node hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Hashes one byte vector with BLAKE3.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = Blake3Digest::new();
        hasher.update(input.borrow());
        Ok(hasher.finalize().to_vec())
    }
}

impl TwoToOneCRHScheme for Blake3Hasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    /// Initializes the stateless two-to-one hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Hashes two child digests with BLAKE3.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        left: T,
        right: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = Blake3Digest::new();
        hasher.update(left.borrow());
        hasher.update(right.borrow());
        Ok(hasher.finalize().to_vec())
    }

    /// Compresses two child digests into their parent digest.
    fn compress<T: Borrow<Self::Output>>(
        parameters: &Self::Parameters,
        left: T,
        right: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        <Self as TwoToOneCRHScheme>::evaluate(parameters, left.borrow(), right.borrow())
    }
}

pub struct MerkleTreeParams;

impl Config for MerkleTreeParams {
    type Leaf = Vec<u8>;
    type LeafDigest = Vec<u8>;
    type LeafInnerDigestConverter = IdentityDigestConverter<Vec<u8>>;
    type InnerDigest = Vec<u8>;
    type LeafHash = LeafIdentityHasher;
    type TwoToOneHash = Blake3Hasher;
}

/// Fixed-width BLAKE3 tree digests with the canonical length prefix on the wire.
pub type ColHasher = poly_commit::linear_codes::quasar::QuasarHasher<Fr>;
pub type QuasarM127 = QuasarPC<Fr, MerkleTreeParams, ColHasher>;

/// Computational layout chosen at commit time. Only the prover sees this value.
pub struct State(Box<dyn ColumnStore<Fr, MerkleTreeParams> + Send + Sync>);

impl ColumnStore<Fr, MerkleTreeParams> for State {
    fn rows(&self) -> usize {
        self.0.rows()
    }
    fn column(&self, index: usize) -> Result<(Vec<Fr>, Path<MerkleTreeParams>), Error> {
        self.0.column(index)
    }
    fn projected_word(
        &self,
        code: &QaCode<Fr>,
        input: &[Fr],
    ) -> Result<(Vec<Vec<Fr>>, Vec<Fr>), Error> {
        self.0.projected_word(code, input)
    }
    fn projections(&self, n: usize, r: &[Fr], z: &[Fr]) -> Result<(Vec<Fr>, Vec<Fr>), Error> {
        self.0.projections(n, r, z)
    }
}

impl QuasarPC<Fr, MerkleTreeParams, ColHasher> {
    /// Use the shared QAFold kernel only for a supported full-width matrix.
    pub fn supports_panels(&self) -> bool {
        #[cfg(all(feature = "parallel", target_arch = "x86_64"))]
        {
            use crate::qafold_row_major::RowKernel;
            self.config.n_rows == 256
                && self.config.qa_index == 2
                && (1 << 12..=1 << 25).contains(&self.config.n_cols())
                && self.config.n_cols().is_power_of_two()
                && RowKernel::Avx512.supported()
                && std::is_x86_feature_detected!("avx512ifma")
        }
        #[cfg(not(all(feature = "parallel", target_arch = "x86_64")))]
        {
            false
        }
    }

    /// Own the input until the last sampled column has been opened. Other
    /// shapes or CPUs use the portable BLAKE3 commitment with the same wire format.
    pub fn commit_m127(
        &self,
        pp: &QuasarProverParameters<Fr, ColHasher>,
        input: Vec<Fr>,
    ) -> Result<(QuasarCommitment<MerkleTreeParams>, State), Error> {
        validate_parameters(&self.config, &pp.verifier)?;
        #[cfg(all(feature = "parallel", target_arch = "x86_64"))]
        if self.supports_panels() {
            let (cm, state) = packed::commit::<MerkleTreeParams, _>(pp, input)?;
            return Ok((cm, State(Box::new(state))));
        }
        let (cm, state) = self.commit_owned(pp, input)?;
        Ok((cm, State(Box::new(state))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn m127_layout_matches_generic_b3() {
        let mut rng = StdRng::seed_from_u64(0x5141534152423301);
        for (rows, cols) in [(16usize, 256usize), (256, 4096)] {
            let config = QuasarConfig::new(rows * cols, rows, 2, 24, 13).unwrap();
            let pc = QuasarM127::new(config.clone());
            let (pp, vk, setup) = pc.setup(&mut rng).unwrap();
            assert!(
                pp.verifier.basefold.table.is_empty()
                    && pp.verifier.basefold.table_w_weights.is_empty()
            );
            assert!(vk.basefold.table.is_empty() && vk.basefold.table_w_weights.is_empty());
            let draw = |rng: &mut StdRng| Fr::rand(rng);
            let witness: Vec<Fr> = (0..rows * cols)
                .map(|i| match i % 29 {
                    0 => Fr::from(0u64),
                    1 => -Fr::from(1u64),
                    _ => draw(&mut rng),
                })
                .collect();
            let (ref_cm, reference) = pc.commit_owned(&pp, witness.clone()).unwrap();
            let (cm, state) = pc.commit_m127(&pp, witness).unwrap();
            assert_eq!(ref_cm.root, cm.root);
            for i in [0, 1, cols - 1, cols, cols + 1, 2 * cols - 1] {
                let (x, path) = reference.column(i).unwrap();
                let (y, other) = state.column(i).unwrap();
                assert_eq!(x, y);
                let mut a = Vec::new();
                let mut b = Vec::new();
                path.serialize_compressed(&mut a).unwrap();
                other.serialize_compressed(&mut b).unwrap();
                assert_eq!(a, b);
            }
            let point: Vec<Fr> = (0..(rows * cols).ilog2()).map(|_| draw(&mut rng)).collect();
            let rowbits = rows.ilog2() as usize;
            let z = equality_weights(&point[..rowbits]);
            let r: Vec<Fr> = (0..rows).map(|_| draw(&mut rng)).collect();
            let ab = reference.projections(cols, &r, &z).unwrap();
            assert_eq!(ab, state.projections(cols, &r, &z).unwrap());
            assert_eq!(
                state.projected_word(&pp.code, &ab.0).unwrap(),
                reference.projected_word(&pp.code, &ab.0).unwrap()
            );
            let value = evaluate_mle(&ab.1, &point[rowbits..]).unwrap();
            let proof = pc.open(&pp, &setup, &cm, &point, value, state).unwrap();
            assert!(pc.verify(&vk, &ref_cm, &point, value, &proof).unwrap());
            assert!(!pc
                .verify(&vk, &ref_cm, &point, value + Fr::from(1u64), &proof)
                .unwrap_or(false));
        }
    }
}
