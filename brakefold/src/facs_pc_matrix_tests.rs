// Independent coverage for fixed-matrix obligations carried by accumulation.

fn facs_matrix_assert_pending<B: FacsBaseCode<F>>(
    pc: &FacsPC<F, B>,
    vk: &FacsVerifierParameters,
    setup: &FacsSetupCache<F>,
    accumulator: &FacsAccumulator<F>,
) {
    assert_eq!(accumulator.matrix_claims.len(), vk.index_roots.len());
    assert_eq!(accumulator.setup_digest, vk.setup_digest);
    let point = &accumulator.matrix_claims[0].point;
    assert_eq!(point.len(), vk.dimensions.message_len.ilog2() as usize);
    let exact = pc.matrix_evaluations(point).unwrap();
    for (block, claim) in accumulator.matrix_claims.iter().enumerate() {
        assert_eq!(&claim.point, point);
        assert_eq!(claim.value, exact[block]);
        assert_eq!(
            claim.value,
            setup.oracles[block].message.evaluate(point).unwrap(),
            "matrix block {block} differs from the committed setup table",
        );
    }
}

fn facs_matrix_opening<B: FacsBaseCode<F>>(
    pc: &FacsPC<F, B>,
    vk: &FacsVerifierParameters,
    setup: &FacsSetupCache<F>,
    seed: usize,
) -> (FacsAccumulator<F>, FacsCommitmentState<F>, FacsProof<F>) {
    let message = (0..vk.dimensions.message_len)
        .map(|i| F::from((i * i + seed * i + seed + 1) as u64))
        .collect::<Vec<_>>();
    let point = (0..message.len().ilog2())
        .map(|i| F::from(seed as u64 + 2 * i as u64 + 3))
        .collect::<Vec<_>>();
    let claim = EvalWithPointVec {
        value: boolean_mle_eval(&message, &point).unwrap(),
        point,
    };
    let (commitment, state) = pc.commit(message).unwrap();
    let proof = pc.prove(vk, setup, &commitment, &state, &claim).unwrap();
    let accumulator =
        FacsPC::<F, VerifierOnlyBase>::verify_reduction(vk, &commitment, &claim, &proof.reduction)
            .unwrap();
    assert!(pc.decide(&accumulator, &proof.decider_message).unwrap());
    facs_matrix_assert_pending(pc, vk, setup, &accumulator);
    let word_blocks = vk.dimensions.codeword_len / vk.dimensions.message_len;
    assert_eq!(proof.reduction.roots.len(), word_blocks + 1);
    let n = vk.dimensions.codeword_len;
    assert_eq!(
        proof.reduction.queries.len(),
        vk.proximity.query_count.min(n) + (word_blocks + 2) * vk.batch_queries.min(n),
    );
    assert_eq!(
        proof.reduction.fields.len(),
        3 * vk.dimensions.message_len.ilog2() as usize + 6,
    );
    // The terminal message becomes the next message witness. Its root must
    // coincide with the output accumulator rather than the original input.
    let (next_commitment, next_state) = pc.commit(proof.decider_message.clone()).unwrap();
    assert_eq!(next_commitment.root, accumulator.commitment.root);
    (accumulator, next_state, proof)
}

#[test]
fn facs_matrix_evaluations_match_dense_setup_blocks() {
    fn check<B: FacsBaseCode<F>>(base: B) {
        let pc = FacsPC::new(base, 32).unwrap();
        let (vk, setup) = pc.setup().unwrap();
        let log_len = vk.dimensions.message_len.ilog2() as usize;
        let mut points = (0..5)
            .map(|seed| {
                (0..log_len)
                    .map(|i| F::from((17 * seed + 3 * i + 2) as u64))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        // Boolean points check every entry, including the matrix-block and
        // row/column boundary. Non-Boolean points check multilinear weights.
        for flat in 0..vk.dimensions.message_len {
            points.push(
                (0..log_len)
                    .map(|j| F::from(((flat >> (log_len - 1 - j)) & 1) as u64))
                    .collect(),
            );
        }
        for point in &points {
            let actual = pc.matrix_evaluations(point).unwrap();
            assert_eq!(actual.len(), setup.oracles.len());
            for (block, oracle) in setup.oracles.iter().enumerate() {
                assert_eq!(
                    actual[block],
                    oracle.message.evaluate(point).unwrap(),
                    "matrix block {block}, point {point:?}",
                );
            }
        }
        assert!(pc
            .matrix_evaluations(&vec![F::from(2u64); log_len - 1])
            .is_err());
        assert!(pc
            .matrix_evaluations(&vec![F::from(2u64); log_len + 1])
            .is_err());
    }
    let mut rng = StdRng::seed_from_u64(0x4d41_5452_4958_4556);
    check(Brakedown::sample(3, &mut rng).unwrap());
    check(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap());
    check(QaCode::<F>::sample_systematic(8, 4, &mut rng).unwrap());
}

#[test]
fn facs_matrix_claims_remain_bounded_across_chained_accumulation() {
    fn check<B: FacsBaseCode<F>>(base: B) {
        let pc = FacsPC::new(base, 32).unwrap();
        let (vk, setup) = pc.setup().unwrap();
        let (first, first_state, _) = facs_matrix_opening(&pc, &vk, &setup, 7);
        let (second, second_state, _) = facs_matrix_opening(&pc, &vk, &setup, 19);
        let mut accumulators = vec![first, second.clone()];
        let mut states = vec![first_state, second_state];
        for round in 0..3 {
            let references = states.iter().collect::<Vec<_>>();
            let proof = pc
                .prove_accumulators(&vk, &setup, &accumulators, &references)
                .unwrap();
            // This type has no usable encoder, generator, or setup cache.
            let output = FacsPC::<F, VerifierOnlyBase>::verify_accumulators(
                &vk,
                &accumulators,
                &proof.reduction,
            )
            .unwrap();
            facs_matrix_assert_pending(&pc, &vk, &setup, &output);
            assert!(pc.decide(&output, &proof.decider_message).unwrap());
            assert_eq!(output.matrix_claims.len(), 2);

            // Replaying a valid transcript with altered incoming matrix
            // obligations must fail, even though its message claims are intact.
            for input in 0..accumulators.len() {
                for block in 0..vk.index_roots.len() {
                    let mut altered = accumulators.clone();
                    altered[input].matrix_claims[block].value += F::from(1u64);
                    // A fresh transcript must also fail: this checks that the
                    // old obligation participates in the sumcheck relation.
                    assert!(pc
                        .prove_accumulators(&vk, &setup, &altered, &references)
                        .is_err());
                    assert!(FacsPC::<F, VerifierOnlyBase>::verify_accumulators(
                        &vk,
                        &altered,
                        &proof.reduction,
                    )
                    .is_err());
                    let mut altered = accumulators.clone();
                    altered[input].matrix_claims[block].point[0] += F::from(1u64);
                    assert!(FacsPC::<F, VerifierOnlyBase>::verify_accumulators(
                        &vk,
                        &altered,
                        &proof.reduction,
                    )
                    .is_err());
                }
            }
            let mut altered = accumulators.clone();
            altered[0].matrix_claims.swap(0, 1);
            assert!(FacsPC::<F, VerifierOnlyBase>::verify_accumulators(
                &vk,
                &altered,
                &proof.reduction,
            )
            .is_err());
            let mut altered = accumulators.clone();
            altered[0].setup_digest[0] ^= 1;
            assert!(FacsPC::<F, VerifierOnlyBase>::verify_accumulators(
                &vk,
                &altered,
                &proof.reduction,
            )
            .is_err());

            let (commitment, state) = pc.commit(proof.decider_message).unwrap();
            assert_eq!(commitment.root, output.commitment.root);
            accumulators = vec![output];
            states = vec![state];
            if round == 1 {
                // The third step joins a recursively accumulated input and a
                // separate earlier accumulator without growing the output.
                let (_, second_state, _) = facs_matrix_opening(&pc, &vk, &setup, 19);
                accumulators.push(second.clone());
                states.push(second_state);
            }
        }
    }
    let mut rng = StdRng::seed_from_u64(0x4d41_5452_4348_4149);
    check(Brakedown::sample(3, &mut rng).unwrap());
    check(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap());
}

#[test]
fn facs_matrix_decide_rejects_unclosed_or_malformed_obligations() {
    let mut rng = StdRng::seed_from_u64(0x4d41_5452_4445_4349);
    let pc = FacsPC::new(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap(), 32).unwrap();
    let (vk, setup) = pc.setup().unwrap();
    let (accumulator, state, proof) = facs_matrix_opening(&pc, &vk, &setup, 31);
    let rejects = |candidate: &FacsAccumulator<F>| {
        !matches!(pc.decide(candidate, &proof.decider_message), Ok(true))
    };
    for block in 0..accumulator.matrix_claims.len() {
        let mut altered = accumulator.clone();
        altered.matrix_claims[block].value += F::from(1u64);
        assert!(rejects(&altered));
        let mut altered = accumulator.clone();
        altered.matrix_claims[block].point[0] += F::from(1u64);
        assert!(rejects(&altered));
    }
    let mut altered = accumulator.clone();
    for claim in &mut altered.matrix_claims {
        claim.point[0] += F::from(1u64);
    }
    assert!(rejects(&altered));
    let mut altered = accumulator.clone();
    altered.matrix_claims.swap(0, 1);
    assert!(rejects(&altered));
    let mut malformed = Vec::new();
    let mut altered = accumulator.clone();
    altered.matrix_claims.clear();
    malformed.push(altered);
    let mut altered = accumulator.clone();
    altered.matrix_claims.pop();
    malformed.push(altered);
    let mut altered = accumulator.clone();
    altered
        .matrix_claims
        .push(accumulator.matrix_claims[0].clone());
    malformed.push(altered);
    let mut altered = accumulator.clone();
    altered.matrix_claims[0].point.pop();
    malformed.push(altered);
    let mut altered = accumulator.clone();
    altered.matrix_claims[0].point.push(F::from(2u64));
    malformed.push(altered);
    let mut altered = accumulator.clone();
    altered.setup_digest[0] ^= 1;
    malformed.push(altered);
    for candidate in &malformed {
        assert!(rejects(candidate));
        assert!(pc
            .prove_accumulators(&vk, &setup, std::slice::from_ref(candidate), &[&state])
            .is_err());
    }
    let honest = pc
        .prove_accumulators(&vk, &setup, std::slice::from_ref(&accumulator), &[&state])
        .unwrap();
    for candidate in &malformed {
        assert!(FacsPC::<F, VerifierOnlyBase>::verify_accumulators(
            &vk,
            std::slice::from_ref(candidate),
            &honest.reduction,
        )
        .is_err());
    }
    assert!(pc.prove_accumulators(&vk, &setup, &[], &[]).is_err());
    assert!(pc
        .prove_accumulators(&vk, &setup, std::slice::from_ref(&accumulator), &[])
        .is_err());
    assert!(
        FacsPC::<F, VerifierOnlyBase>::verify_accumulators(&vk, &[], &honest.reduction).is_err()
    );
}

#[test]
fn facs_matrix_decide_requires_the_matching_locally_bound_setup() {
    let mut rng = StdRng::seed_from_u64(0x4d41_5452_4b45_5953);
    let pc = FacsPC::new(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap(), 32).unwrap();
    let (vk, setup) = pc.setup().unwrap();
    let (accumulator, _, proof) = facs_matrix_opening(&pc, &vk, &setup, 41);
    let other_pc =
        FacsPC::new(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap(), 32).unwrap();
    assert!(!matches!(
        other_pc.decide(&accumulator, &proof.decider_message),
        Ok(true)
    ));
    let (other_vk, _) = other_pc.setup().unwrap();
    assert_ne!(vk.setup_digest, other_vk.setup_digest);
    assert!(!matches!(
        other_pc.decide(&accumulator, &proof.decider_message),
        Ok(true)
    ));
    assert!(pc.decide(&accumulator, &proof.decider_message).unwrap());
}
