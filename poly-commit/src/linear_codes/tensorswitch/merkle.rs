//! BLAKE2s Merkle commitments and complete authentication paths used by the
//! TensorSwitch efficiency workload.

use ark_ff::PrimeField;
use ark_serialize::{CanonicalSerialize, Compress};
use blake2::{Blake2s256, Digest};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

type Digest32 = [u8; 32];

/// Fully materialized binary Merkle tree.
///
/// Level zero contains all leaf digests and the final level contains the root.
/// Keeping every level lets the prover derive queries after the root is known
/// and only then extract authentication paths.
#[derive(Debug)]
pub struct TensorSwitchMerkleTree {
    levels: Vec<Vec<Digest32>>,
}

impl TensorSwitchMerkleTree {
    /// Returns the commitment root.
    pub fn root(&self) -> Digest32 {
        self.levels
            .last()
            .expect("a Merkle tree has at least one level")[0]
    }

    /// Returns the number of committed leaves.
    pub fn leaf_count(&self) -> usize {
        self.levels[0].len()
    }

    /// Returns the number of sibling digests in each complete path.
    pub fn path_depth(&self) -> usize {
        self.levels.len() - 1
    }
}

/// One complete authentication path for a field-element leaf.
#[derive(Clone, Debug)]
pub struct TensorSwitchMerkleOpening<F> {
    /// Flat index of the opened field element.
    pub index: usize,
    /// Opened field element.
    pub value: F,
    /// Sibling digests from the leaf level through the root level.
    pub siblings: Vec<Digest32>,
}

/// Commits all field-element leaves and retains the complete binary tree.
pub fn commit_fields<F>(values: &[F]) -> TensorSwitchMerkleTree
where
    F: PrimeField + CanonicalSerialize + Send + Sync,
{
    assert!(!values.is_empty() && values.len().is_power_of_two());
    let mut leaf_digests = vec![[0u8; 32]; values.len()];
    #[cfg(feature = "parallel")]
    leaf_digests
        .par_iter_mut()
        .zip(values.par_iter())
        .for_each_init(Vec::new, |buffer, (digest, value)| {
            buffer.clear();
            value
                .serialize_compressed(&mut *buffer)
                .expect("field serialization should succeed");
            *digest = blake2s(buffer);
        });
    #[cfg(not(feature = "parallel"))]
    {
        let mut buffer = Vec::new();
        for (digest, value) in leaf_digests.iter_mut().zip(values) {
            buffer.clear();
            value
                .serialize_compressed(&mut buffer)
                .expect("field serialization should succeed");
            *digest = blake2s(&buffer);
        }
    }

    let mut levels = vec![leaf_digests];
    while levels.last().expect("leaf level exists").len() > 1 {
        let current = levels.last().expect("current Merkle level exists");
        let mut parents = vec![[0u8; 32]; current.len() / 2];
        #[cfg(feature = "parallel")]
        parents
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, parent)| {
                *parent = blake2s_pair(&current[index * 2], &current[index * 2 + 1]);
            });
        #[cfg(not(feature = "parallel"))]
        parents.iter_mut().enumerate().for_each(|(index, parent)| {
            *parent = blake2s_pair(&current[index * 2], &current[index * 2 + 1]);
        });
        levels.push(parents);
    }
    TensorSwitchMerkleTree { levels }
}

/// Extracts complete authentication paths after the commitment root is known.
pub fn open_paths<F>(
    tree: &TensorSwitchMerkleTree,
    values: &[F],
    indices: &[usize],
) -> Vec<TensorSwitchMerkleOpening<F>>
where
    F: PrimeField + CanonicalSerialize + Send + Sync,
{
    assert_eq!(values.len(), tree.leaf_count());
    assert!(indices.iter().all(|index| *index < values.len()));
    #[cfg(feature = "parallel")]
    let openings = indices
        .par_iter()
        .map(|index| open_path(tree, values, *index))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let openings = indices
        .iter()
        .map(|index| open_path(tree, values, *index))
        .collect::<Vec<_>>();
    openings
}

/// Verifies one complete authentication path against the supplied root.
pub fn verify_path<F>(
    root: &Digest32,
    expected_index: usize,
    opening: &TensorSwitchMerkleOpening<F>,
) -> bool
where
    F: PrimeField + CanonicalSerialize,
{
    if opening.index != expected_index {
        return false;
    }
    let mut buffer = Vec::new();
    opening
        .value
        .serialize_compressed(&mut buffer)
        .expect("field serialization should succeed");
    let mut digest = blake2s(&buffer);
    let mut index = expected_index;
    for sibling in &opening.siblings {
        digest = if index & 1 == 0 {
            blake2s_pair(&digest, sibling)
        } else {
            blake2s_pair(sibling, &digest)
        };
        index >>= 1;
    }
    digest == *root && index == 0
}

/// Returns the proof bytes contributed by leaves and sibling digests.
pub fn authentication_bytes<F>(openings: &[TensorSwitchMerkleOpening<F>]) -> usize
where
    F: PrimeField + CanonicalSerialize,
{
    openings
        .iter()
        .map(|opening| opening.value.serialized_size(Compress::Yes) + opening.siblings.len() * 32)
        .sum()
}

fn open_path<F>(
    tree: &TensorSwitchMerkleTree,
    values: &[F],
    index: usize,
) -> TensorSwitchMerkleOpening<F>
where
    F: PrimeField + CanonicalSerialize,
{
    let mut position = index;
    let mut siblings = Vec::with_capacity(tree.path_depth());
    for level in tree.levels.iter().take(tree.path_depth()) {
        siblings.push(level[position ^ 1]);
        position >>= 1;
    }
    TensorSwitchMerkleOpening {
        index,
        value: values[index],
        siblings,
    }
}

fn blake2s(input: &[u8]) -> Digest32 {
    let output = Blake2s256::digest(input);
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&output);
    digest
}

fn blake2s_pair(left: &Digest32, right: &Digest32) -> Digest32 {
    let mut hasher = Blake2s256::new();
    hasher.update(left);
    hasher.update(right);
    let output = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&output);
    digest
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

    #[test]
    fn queries_are_opened_after_the_complete_tree_is_committed() {
        let values = (1..=16).map(TestField::from).collect::<Vec<_>>();
        let tree = commit_fields(&values);
        let root = tree.root();
        let indices = [0, 5, 15];
        let openings = open_paths(&tree, &values, &indices);

        assert_eq!(openings.len(), indices.len());
        assert!(openings.iter().all(|opening| opening.siblings.len() == 4));
        assert!(indices
            .iter()
            .zip(&openings)
            .all(|(index, opening)| verify_path(&root, *index, opening)));
        assert_eq!(authentication_bytes(&openings), 3 * (8 + 4 * 32));
    }

    #[test]
    fn a_tampered_sibling_does_not_verify() {
        let values = (1..=16).map(TestField::from).collect::<Vec<_>>();
        let tree = commit_fields(&values);
        let root = tree.root();
        let mut openings = open_paths(&tree, &values, &[5]);
        openings[0].siblings[2][0] ^= 1;

        assert!(!verify_path(&root, 5, &openings[0]));
    }
}
