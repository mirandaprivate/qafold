//! Hash full QA rows across independent BLAKE3 lanes. This follows Castor's
//! scheduling idea while retaining the original unkeyed, framed row hashes.
//! The low-level dispatch interface belongs to the locked BLAKE3 1.8.5 build.

use super::{emit_frame, Error, ShortBaseField, DIGEST_BYTES, LEAF_BASE_DOMAIN};
use blake3::{platform::Platform, IncrementCounter, CHUNK_LEN};

pub(super) const LANES: usize = 16;
type Digest = [u8; DIGEST_BYTES];
const COLS: usize = 64;
const IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];
const CHUNK_START: u8 = 1;
const CHUNK_END: u8 = 2;
const PARENT: u8 = 4;
const ROOT: u8 = 8;

// Exactly two blocks of a single BLAKE3 chunk. Only block one is
// full. Keep the final block length and root flag for the final compression.
// hash_many only accepts full blocks. Zero padding must never be hashed as
// part of the final message. All compression is performed by the crate.
fn two_blocks<const COUNTER: u64, const FINAL: u8>(
    platform: Platform,
    blocks: [&[u8; 128]; LANES],
    last_len: u8,
) -> [Digest; LANES] {
    assert!((1..=64).contains(&last_len));
    let full: [&[u8; 64]; LANES] = std::array::from_fn(|i| blocks[i].first_chunk().unwrap());
    let mut cvs = [[0u8; DIGEST_BYTES]; LANES];
    platform.hash_many(
        &full,
        &IV,
        COUNTER,
        IncrementCounter::No,
        0,
        CHUNK_START,
        0,
        cvs.as_flattened_mut(),
    );
    for (cv, pair) in cvs.iter_mut().zip(blocks) {
        let mut words: [u32; 8] =
            std::array::from_fn(|i| u32::from_le_bytes(cv[4 * i..4 * i + 4].try_into().unwrap()));
        platform.compress_in_place(
            &mut words,
            pair.last_chunk().unwrap(),
            last_len,
            COUNTER,
            CHUNK_END | FINAL,
        );
        for (dst, word) in cv.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
    cvs
}

pub(super) fn parents(children: &[Digest]) -> [Digest; LANES] {
    assert_eq!(children.len(), 2 * LANES);
    // The frame is two little-endian lengths, its label and the domain.
    const LEN: usize = super::INNER_DOMAIN.len() + 16 + b"domain".len();
    let mut prefix = [0u8; LEN];
    let mut used = 0;
    emit_frame(b"domain", super::INNER_DOMAIN, |part| {
        prefix[used..used + part.len()].copy_from_slice(part);
        used += part.len();
    });
    assert_eq!(used, LEN);
    let mut tile = [[0u8; 128]; LANES];
    for (dst, src) in tile.iter_mut().zip(children.chunks_exact(2)) {
        dst[..LEN].copy_from_slice(&prefix);
        dst[LEN..LEN + 64].copy_from_slice(src.as_flattened());
    }
    two_blocks::<0, ROOT>(Platform::detect(), tile.each_ref(), LEN as u8)
}

pub(super) fn base_rows<B: ShortBaseField>(rows: &[B], leaves: &mut [Digest]) -> Result<(), Error> {
    if B::CANONICAL_BYTES * COLS != CHUNK_LEN
        || leaves.len() % LANES != 0
        || rows.len() != leaves.len().checked_mul(COLS).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    static PREFIX: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let prefix = PREFIX.get_or_init(|| {
        let mut data = Vec::new();
        emit_frame(b"domain", LEAF_BASE_DOMAIN, |p| data.extend_from_slice(p));
        emit_frame(b"width", &(COLS as u64).to_le_bytes(), |p| {
            data.extend_from_slice(p)
        });
        data
    });
    // Each hash sees the same framing, one chunk of canonical field bytes,
    // and no padding in the final message. Only the first chunk is full.
    const CAP: usize = CHUNK_LEN + 128;
    if prefix.len() <= 64 || prefix.len() > CAP - CHUNK_LEN {
        return Err(Error::EncodingError);
    }
    let platform = Platform::detect();
    let mut tile = [[0u8; CAP]; LANES];
    for row in &mut tile {
        row[..prefix.len()].copy_from_slice(prefix);
    }
    for (src, dst) in rows
        .chunks_exact(LANES * COLS)
        .zip(leaves.chunks_exact_mut(LANES))
    {
        for (values, row) in src.chunks_exact(COLS).zip(&mut tile) {
            for (value, bytes) in values.iter().zip(row[prefix.len()..].chunks_exact_mut(16)) {
                value.write_canonical_bytes(bytes)?;
            }
        }
        let first: [&[u8; CHUNK_LEN]; LANES] =
            std::array::from_fn(|i| tile[i].first_chunk().unwrap());
        let mut cvs = [[0u8; DIGEST_BYTES]; LANES];
        platform.hash_many(
            &first,
            &IV,
            0,
            IncrementCounter::No,
            0,
            CHUNK_START,
            CHUNK_END,
            cvs.as_flattened_mut(),
        );
        let mut parents = [[0u8; 2 * DIGEST_BYTES]; LANES];
        // Each row spans two chunks. The second chunk starts at
        // counter 1, ends in a short block and is never a root by itself.
        let tails = two_blocks::<1, 0>(
            platform,
            std::array::from_fn(|i| tile[i].last_chunk().unwrap()),
            (prefix.len() - 64) as u8,
        );
        for i in 0..LANES {
            parents[i][..DIGEST_BYTES].copy_from_slice(&cvs[i]);
            parents[i][DIGEST_BYTES..].copy_from_slice(&tails[i]);
        }
        let roots: [&[u8; 64]; LANES] = std::array::from_fn(|i| &parents[i]);
        platform.hash_many(
            &roots,
            &IV,
            0,
            IncrementCounter::No,
            PARENT | ROOT,
            0,
            0,
            dst.as_flattened_mut(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qafold_short::Mersenne127;

    #[test]
    fn parent_lanes_match_framed_inner_hashes() {
        let children: [Digest; 2 * LANES] =
            std::array::from_fn(|i| std::array::from_fn(|j| (17 * i + j) as u8));
        for (h, pair) in parents(&children).iter().zip(children.chunks_exact(2)) {
            assert_eq!(h, &super::super::hash_inner(&pair[0], &pair[1]));
        }
    }

    #[test]
    fn framed_rows_match_reference_in_every_lane() {
        let mut values = vec![Mersenne127::from_u64(0); 3 * LANES * COLS];
        for (i, v) in values.iter_mut().enumerate() {
            if i >= COLS {
                *v = Mersenne127::from_canonical_u128_checked(
                    (i as u128).wrapping_mul(0x21fcb6a7b1046587512cd5a6691a650d)
                        % Mersenne127::MODULUS,
                )
                .unwrap();
            }
        }
        let mut digests = vec![[0u8; 32]; values.len() / COLS];
        base_rows(&values, &mut digests).unwrap();
        for (row, h) in values.chunks_exact(COLS).zip(digests) {
            assert_eq!(h, super::super::hash_base_row(row).unwrap());
        }
    }
}
