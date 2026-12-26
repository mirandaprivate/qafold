
// Reuse the exact generator sampled by the Ligero-QA driver. Inverting
// the normalized Walsh transform gives the group-algebra representation.
fn row_code(pp: &QaLigeroPP<Fr>) -> brakefold::qafold_short::ShortQaCode<Fr> {
    use brakefold::qafold_short::{ShortQaCode,short_wht_in_place};
    let mut coefficients = pp.code.fixed_h().data.clone();
    for c in &mut coefficients { short_wht_in_place(c).unwrap(); }
    let fast = ShortQaCode::from_group_algebra(coefficients).unwrap();
    assert!(fast.alphas() == pp.code.fixed_h().data.as_slice());
    fast
}

fn commit_rows(
    pp: &QaLigeroPP<Fr>, code: &brakefold::qafold_short::ShortQaCode<Fr>, coeffs: Vec<Fr>,
) -> (BrakedownCommitment<MerkleTreeParams>, (Vec<Fr>, ark_crypto_primitives::merkle_tree::MerkleTree<MerkleTreeParams>)) {
    use ark_crypto_primitives::merkle_tree::MerkleTree;
    use brakefold::qafold_row_major::encode_direct_input;
    use brakefold::qafold_short::ShortBaseField;
    use std::sync::OnceLock;
    let n = pp.code.codeword_len().unwrap();
    let cols = pp.n_cols;
    let leaves: Vec<OnceLock<Vec<u8>>> = (0..n).map(|_| OnceLock::new()).collect();
    let matrix = encode_direct_input(code, coeffs, cols, |base, rows| {
        assert_eq!(rows.len() % cols, 0);
        let mut bytes = vec![0u8; 16 * cols];
        for (i,row) in rows.chunks_exact(cols).enumerate() {
            for (out,x) in bytes.chunks_exact_mut(16).zip(row) {
                out.copy_from_slice(&x.to_canonical_u128().to_le_bytes());
            }
            leaves[base+i].set(blake3::hash(&bytes).as_bytes().to_vec()).unwrap();
        }
        Ok(())
    }).unwrap();
    let leaves: Vec<Vec<u8>> = leaves.into_iter().map(|x| x.into_inner().unwrap()).collect();
    assert!(n.is_power_of_two());
    let tree = MerkleTree::<MerkleTreeParams>::new(&(), &(), leaves).unwrap();
    let cm = BrakedownCommitment { n_rows: pp.n_rows, n_cols: cols, n_ext_cols: n, root: tree.root() };
    (cm, (matrix, tree))
}
