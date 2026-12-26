// Regression coverage for prover allocations and codeword cache lifetimes.

#[test]
fn facs_word_tree_reused_buffer_matches_reference_leaves() {
    for len in [1usize, 2, 16, 32, 64, 1024] {
        let word = (0..len)
            .map(|i| F::from((i * i + 17 * i + 5) as u64))
            .collect::<Vec<_>>();
        let width = LEAF_SYMBOLS.min(len);
        let leaves = word
            .chunks(width)
            .map(leaf_digest)
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let reference = Blake2sMerkleTree::from_leaves(leaves).unwrap();
        let actual = word_tree(&word).unwrap();
        assert_eq!(actual.root(), reference.root());
        for index in 0..len / width {
            assert_eq!(
                actual.path(index).unwrap().siblings,
                reference.path(index).unwrap().siblings,
            );
        }
    }
}

struct FacsCountingBase<B> {
    base: B,
    calls: std::sync::atomic::AtomicUsize,
}

impl<B: FacsBaseCode<F>> FacsBaseCode<F> for FacsCountingBase<B> {
    fn message_len(&self) -> usize {
        self.base.message_len()
    }
    fn codeword_len(&self) -> Result<usize, Error> {
        self.base.codeword_len()
    }
    fn encode_into(&self, message: &[F], output: &mut [F]) -> Result<(), Error> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.base.encode_into(message, output)
    }
    fn relative_distance(&self, bits: usize) -> Result<f64, Error> {
        self.base.relative_distance(bits)
    }
}

#[test]
fn facs_combined_query_cache_avoids_reencoding_and_respects_lifetime() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut rng = StdRng::seed_from_u64(0x4641_4353_4341_4348);
    let base = FacsCountingBase {
        base: QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap(),
        calls: AtomicUsize::new(0),
    };
    let pc = FacsPC::new(base, 32).unwrap();
    let (vk, setup) = pc.setup().unwrap();
    let message = (0..vk.dimensions.message_len)
        .map(|i| F::from((i * 7 + 3) as u64))
        .collect::<Vec<_>>();
    let point = vec![F::from(5u64); message.len().ilog2() as usize];
    let claim = EvalWithPointVec {
        value: boolean_mle_eval(&message, &point).unwrap(),
        point,
    };
    let (commitment, state) = pc.commit(message).unwrap();
    let per_tensor_encode = vk.dimensions.base_message_len + vk.dimensions.base_codeword_len;

    for keep_word in [false, true] {
        let mut session = Session::new(
            &vk,
            std::slice::from_ref(&commitment),
            std::slice::from_ref(&claim),
            Cow::Owned(FacsReductionProof::default()),
        )
        .unwrap();
        session.code = Some(pc.code());
        session.oracles.push(Cow::Borrowed(&state.oracle));
        session.oracles.extend(setup.oracles.iter().map(Cow::Borrowed));
        let pending = [Pending {
            oracle: 0,
            claim: claim.clone(),
        }];
        let before = pc.code().base_code().calls.load(Ordering::Relaxed);
        let (combined, reduced, matrices) = session
            .homogenize_batch(&pending, &[0], &[], keep_word, true)
            .unwrap();
        assert_eq!(
            pc.code().base_code().calls.load(Ordering::Relaxed) - before,
            per_tensor_encode,
            "the combined word must be encoded once, including query extraction",
        );
        assert_eq!(session.oracles[combined].word.is_some(), keep_word);
        assert!(state.oracle.word.is_some());
        assert!(matrices.is_empty());
        assert_eq!(
            session.oracles[combined].message.evaluate(&reduced.point).unwrap(),
            reduced.value,
        );
    }

    let before = pc.code().base_code().calls.load(Ordering::Relaxed);
    let proof = pc.prove(&vk, &setup, &commitment, &state, &claim).unwrap();
    assert_eq!(
        pc.code().base_code().calls.load(Ordering::Relaxed) - before,
        9 * per_tensor_encode,
        "four blocks are encoded twice and the final combined word once",
    );
    assert!(pc.verify(&vk, &commitment, &claim, &proof).unwrap());
}
