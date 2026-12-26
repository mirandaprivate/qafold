//! FACS keeps its original BLAKE2s Merkle format independently of QAFold.


use blake2::{Blake2s256, Digest};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;


const DIGEST_BYTES: usize = 32;
const INNER_DOMAIN: &[u8] = b"qafold-short/merkle-inner/v1";


pub(super) struct FacsMerklePath {
    pub(super) siblings: Vec<[u8; DIGEST_BYTES]>,
}


#[derive(Clone)]
pub(super) struct Blake2sMerkleTree {
    levels: Vec<Vec<[u8; DIGEST_BYTES]>>,
}

impl Blake2sMerkleTree {
    pub(super) fn from_leaves(leaves: Vec<[u8; DIGEST_BYTES]>) -> Result<Self, Error> {
        if leaves.is_empty() || !leaves.len().is_power_of_two() {
            return Err(Error::EncodingError);
        }
        let mut levels = vec![leaves];
        while levels.last().map(Vec::len).unwrap_or_default() > 1 {
            let children = levels.last().ok_or(Error::HashingError)?;
            #[cfg(feature = "parallel")]
            let parents = children
                .par_chunks_exact(2)
                .map(|pair| hash_inner(&pair[0], &pair[1]))
                .collect::<Vec<_>>();
            #[cfg(not(feature = "parallel"))]
            let parents = children
                .chunks_exact(2)
                .map(|pair| hash_inner(&pair[0], &pair[1]))
                .collect::<Vec<_>>();
            levels.push(parents);
        }
        Ok(Self { levels })
    }

    pub(super) fn root(&self) -> [u8; DIGEST_BYTES] {
        self.levels
            .last()
            .and_then(|level| level.first())
            .copied()
            .unwrap_or([0u8; DIGEST_BYTES])
    }

    pub(super) fn path(&self, mut index: usize) -> Result<FacsMerklePath, Error> {
        if index >= self.levels.first().map(Vec::len).unwrap_or_default() {
            return Err(Error::InvalidCommitment);
        }
        let mut siblings = Vec::with_capacity(self.levels.len().saturating_sub(1));
        for level in self.levels.iter().take(self.levels.len().saturating_sub(1)) {
            siblings.push(level[index ^ 1]);
            index >>= 1;
        }
        Ok(FacsMerklePath { siblings })
    }
}

pub(super) fn verify_merkle_siblings(
    mut digest: [u8; DIGEST_BYTES],
    mut index: usize,
    leaf_count: usize,
    siblings: &[[u8; DIGEST_BYTES]],
    root: &[u8; DIGEST_BYTES],
) -> bool {
    if leaf_count == 0
        || !leaf_count.is_power_of_two()
        || index >= leaf_count
        || siblings.len() != leaf_count.ilog2() as usize
    {
        return false;
    }
    for sibling in siblings {
        digest = if index & 1 == 0 {
            hash_inner(&digest, sibling)
        } else {
            hash_inner(sibling, &digest)
        };
        index >>= 1;
    }
    digest == *root
}

pub(super) fn absorb_framed(hasher: &mut Blake2s256, label: &[u8], bytes: &[u8]) {
    hasher.update((label.len() as u64).to_le_bytes());
    hasher.update(label);
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_inner(left: &[u8; DIGEST_BYTES], right: &[u8; DIGEST_BYTES]) -> [u8; DIGEST_BYTES] {
    let mut hasher = Blake2s256::new();
    absorb_framed(&mut hasher, b"domain", INNER_DOMAIN);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_blake2s_merkle_root_and_paths_are_unchanged() {
        // Golden root computed from the pre-BLAKE3 source's framed inner hash.
        let leaves: Vec<_> = (0u8..4).map(|i| [i; DIGEST_BYTES]).collect();
        let expected: [u8; DIGEST_BYTES] = [0x51, 0x90, 0x8f, 0x2d, 0xe5, 0xce, 0x68, 0x55, 0x14, 0x77, 0x10, 0x70, 0x87, 0x89, 0xbb, 0x0a, 0x2b, 0x1f, 0xd4, 0x3d, 0xdd, 0x55, 0x0b, 0x58, 0x15, 0xef, 0xe5, 0xd0, 0x39, 0xbc, 0xf6, 0x40];
        let tree = Blake2sMerkleTree::from_leaves(leaves.clone()).unwrap();
        assert_eq!(tree.root(), expected);
        for (index, leaf) in leaves.into_iter().enumerate() {
            let path = tree.path(index).unwrap();
            assert!(verify_merkle_siblings(leaf, index, 4, &path.siblings, &expected));
            let mut tampered = leaf;
            tampered[0] ^= 1;
            assert!(!verify_merkle_siblings(tampered, index, 4, &path.siblings, &expected));
        }
    }
}
