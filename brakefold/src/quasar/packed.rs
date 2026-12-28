//! Quasar's outer code over M127. A leaf is always one complete 256-element
//! column in canonical order, even though the parity is stored in four panels.
use super::*;
use crate::qafold_row_major::{buffer_with_capacity, quasar_parity, quasar_project};
use crate::qafold_short::{Mersenne127 as Fr, ShortBaseField};
use blake3::platform::Platform;

type Node = [u8; 32];
const LANES: usize = 16;
const PANEL: usize = 64;
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const CHUNK_START: u8 = 1;
const CHUNK_END: u8 = 2;
const PARENT: u8 = 4;
const ROOT: u8 = 8;

// Each lane below is an independent invocation of the locked BLAKE3 library.
// A 4096-byte column has four 1024-byte chunks. A Merkle parent is a separate
// 64-byte hash, whereas the internal BLAKE3 reductions use PARENT chaining.
fn pair_layer(
    platform: Platform,
    left: &[Node; LANES],
    right: &[Node; LANES],
    out: &mut [Node],
    flags: u8,
) {
    let mut bytes = [[0u8; 64]; LANES];
    for ((dst, a), b) in bytes.iter_mut().zip(left).zip(right) {
        dst[..32].copy_from_slice(a);
        dst[32..].copy_from_slice(b);
    }
    platform.hash_many(
        &bytes.each_ref(),
        &IV,
        0,
        blake3::IncrementCounter::No,
        flags,
        0,
        0,
        out.as_flattened_mut(),
    );
}

fn hash_panel(counter: usize, panel: &[Fr], out: &mut [Node]) {
    assert_eq!(out.len() % LANES, 0);
    assert_eq!(panel.len(), out.len() * PANEL);
    let platform = Platform::detect();
    let mut bytes = [[0u8; 1024]; LANES];
    for (block, dst) in panel
        .chunks_exact(LANES * PANEL)
        .zip(out.chunks_exact_mut(LANES))
    {
        for (row, buf) in block.chunks_exact(PANEL).zip(&mut bytes) {
            for (x, s) in row.iter().zip(buf.chunks_exact_mut(16)) {
                s.copy_from_slice(&x.to_canonical_u128().to_le_bytes());
            }
        }
        platform.hash_many(
            &bytes.each_ref(),
            &IV,
            counter as u64,
            blake3::IncrementCounter::No,
            0,
            CHUNK_START,
            CHUNK_END,
            dst.as_flattened_mut(),
        );
    }
}

fn combine_panels(chunks: [&[Node]; 4], out: &mut [Node]) {
    let platform = Platform::detect();
    assert_eq!(out.len() % LANES, 0);
    assert!(chunks.iter().all(|c| c.len() == out.len()));
    for (i, dst) in out.chunks_exact_mut(LANES).enumerate() {
        let [c0, c1, c2, c3] = chunks.map(|c| c[i * LANES..(i + 1) * LANES].try_into().unwrap());
        let mut a = [[0; 32]; LANES];
        let mut b = a;
        pair_layer(platform, c0, c1, &mut a, PARENT);
        pair_layer(platform, c2, c3, &mut b, PARENT);
        pair_layer(platform, &a, &b, dst, PARENT | ROOT);
    }
}

fn blanks(n: usize) -> Vec<Node> {
    let mut out = buffer_with_capacity(n);
    (0..n)
        .into_par_iter()
        .map(|_| [0u8; 32])
        .collect_into_vec(&mut out);
    out
}

fn parents(children: &[Node]) -> Vec<Node> {
    let n = children.len() / 2;
    assert!(n.is_power_of_two() && 2 * n == children.len());
    if n < LANES {
        return children
            .chunks_exact(2)
            .map(|p| *blake3::hash(p.as_flattened()).as_bytes())
            .collect();
    }
    let mut out = blanks(n);
    let platform = Platform::detect();
    out.par_chunks_exact_mut(LANES)
        .zip(children.par_chunks_exact(2 * LANES))
        .with_min_len(128)
        .for_each(|(dst, src)| {
            let messages: [&[u8; 64]; LANES] =
                std::array::from_fn(|i| src[2 * i..2 * i + 2].as_flattened().try_into().unwrap());
            platform.hash_many(
                &messages,
                &IV,
                0,
                blake3::IncrementCounter::No,
                0,
                CHUNK_START,
                CHUNK_END | ROOT,
                dst.as_flattened_mut(),
            );
        });
    out
}

fn tree(leaves: Vec<Node>) -> Vec<Vec<Node>> {
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        levels.push(parents(levels.last().unwrap()));
    }
    levels
}

/// The original witness stores all systematic entries. Only parity needs a
/// second allocation. The two subtrees preserve the original leaf numbers.
pub(super) struct Packed {
    input: Vec<Fr>,
    parity: Vec<Fr>,
    halves: [Vec<Vec<Node>>; 2],
}

/// Commit the complete input with the same sampled public spectrum as the verifier.
pub(super) fn commit<C, H>(
    pp: &QuasarProverParameters<Fr, H>,
    input: Vec<Fr>,
) -> Result<(QuasarCommitment<C>, Packed), Error>
where
    C: Config<InnerDigest = Vec<u8>, LeafDigest = Vec<u8>>,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    let width = pp.verifier.n_cols;
    if pp.verifier.n_rows != 256
        || pp.code.index() != 2
        || input.len() != pp.verifier.witness_len
        || width.checked_mul(256) != Some(input.len())
        || pp.code.message_len() != width
    {
        return Err(Error::EncodingError);
    }
    let mut timer = Probe::new("packed");
    let mut first = blanks(width);
    let scales = &pp.code.fixed_h().data[1];
    let mut second = blanks(width);
    let parity = quasar_parity(
        &input,
        scales,
        &mut first,
        &mut second,
        hash_panel,
        combine_panels,
    )?;
    timer.lap("encode_and_leaves");
    let (left, right) = rayon::join(|| tree(first), || tree(second));
    let root = parents(&[left.last().unwrap()[0], right.last().unwrap()[0]])[0].to_vec();
    timer.lap("upper_tree");
    let cm = QuasarCommitment {
        root,
        n_rows: 256,
        n_cols: width,
        encoded_cols: width * 2,
    };
    Ok((
        cm,
        Packed {
            input,
            parity,
            halves: [left, right],
        },
    ))
}

impl<C: Config<InnerDigest = Vec<u8>, LeafDigest = Vec<u8>>> ColumnStore<Fr, C> for Packed {
    fn rows(&self) -> usize {
        256
    }
    fn projected_word(
        &self,
        code: &QaCode<Fr>,
        message: &[Fr],
    ) -> Result<(Vec<Vec<Fr>>, Vec<Fr>), Error> {
        use crate::qafold_row_major::wht_projection_512;
        if code.index() != 2 || code.message_len() != message.len() {
            return Err(Error::EncodingError);
        }
        let mut spectrum: Vec<_> = message.par_iter().copied().collect();
        wht_projection_512(&mut spectrum)?;
        let mut parity: Vec<_> = spectrum
            .par_iter()
            .zip(code.fixed_h().data[1].par_iter())
            .map(|(&x, y)| x * y)
            .collect();
        wht_projection_512(&mut parity)?;
        let original = message.par_iter().copied().collect();
        Ok((vec![original, parity], spectrum))
    }
    fn projections(&self, n: usize, r: &[Fr], z: &[Fr]) -> Result<(Vec<Fr>, Vec<Fr>), Error> {
        if n != self.input.len() / 256 {
            return Err(Error::EncodingError);
        }
        Ok(quasar_project(&self.input, n, r, z))
    }
    fn column(&self, index: usize) -> Result<(Vec<Fr>, Path<C>), Error> {
        let width = self.input.len() / 256;
        if index >= 2 * width {
            return Err(Error::EncodingError);
        }
        let side = index / width;
        let i = index % width;
        let column = if side == 0 {
            self.input.chunks_exact(width).map(|r| r[i]).collect()
        } else {
            let mut v = Vec::with_capacity(256);
            for panel in self.parity.chunks_exact(width * PANEL) {
                v.extend_from_slice(&panel[i * PANEL..(i + 1) * PANEL]);
            }
            v
        };
        let branch = &self.halves[side];
        let mut auth_path = vec![self.halves[side ^ 1].last().unwrap()[0].to_vec()];
        for j in (1..branch.len() - 1).rev() {
            auth_path.push(branch[j][(i >> j) ^ 1].to_vec());
        }
        Ok((
            column,
            Path {
                leaf_index: index,
                leaf_sibling_hash: branch[0][i ^ 1].to_vec(),
                auth_path,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_columns_and_merkle_nodes_match_blake3() {
        let rows: Vec<_> = (0..64 * 256)
            .map(|i| Fr::from((i as u64 + 1) * 73))
            .collect();
        let panels: [Vec<_>; 4] = std::array::from_fn(|p| {
            rows.chunks_exact(256)
                .flat_map(|r| r[p * 64..(p + 1) * 64].iter().copied())
                .collect()
        });
        let mut actual = vec![[0; 32]; 64];
        let mut partial = [[[0; 32]; 64]; 4];
        for i in 0..4 {
            hash_panel(i, &panels[i], &mut partial[i]);
        }
        combine_panels(partial.each_ref().map(|x| x.as_slice()), &mut actual);
        let mut expected = Vec::new();
        for row in rows.chunks_exact(256) {
            let mut bytes = Vec::new();
            for x in row {
                x.serialize_compressed(&mut bytes).unwrap();
            }
            expected.push(*blake3::hash(&bytes).as_bytes());
        }
        assert_eq!(actual, expected);
        while expected.len() > 1 {
            actual = parents(&actual);
            expected = expected
                .chunks_exact(2)
                .map(|c| *blake3::hash(c.as_flattened()).as_bytes())
                .collect();
            assert_eq!(actual, expected);
        }
    }
}
