//! Degree-one direct-interleaved merged PCS and standalone RF regression tests.

use super::*;
use super::super::decide::{
    reduce_qa_rfc_generator_claim_prover, reduce_qa_rfc_generator_claim_verifier,
    verify_base_t_claims,
};
use crate::qafold_short::{Mersenne127, ShortQaDecideSetupMode, ShortQaRandomFoldableCode};
use ark_std::rand::{rngs::StdRng, SeedableRng};

type B = Mersenne127;

struct Fixture {
    pc: ShortQaNonaccPC<B>,
    pp: ShortQaNonaccParameters<B>,
    setup: ShortQaNonaccSetupCommitments<B>,
    commitment: ShortQaNonaccCommitment,
    point: Vec<B>,
    value: B,
    proof: ShortQaNonaccProof<B>,
}

fn point(log_size: usize) -> Vec<B> {
    (0..log_size).map(|index| B::from_u64(index as u64 + 3)).collect()
}

fn witness(size: usize) -> Vec<B> {
    (0..size).map(|index| B::from_u64(index as u64 + 7)).collect()
}

fn fixture(size: usize, columns: usize, seed: u64) -> Fixture {
    let pc = ShortQaNonaccPC::<B>::new(size, columns, 2, 8).unwrap();
    let mut rng = StdRng::seed_from_u64(seed);
    let (pp, setup) = pc.setup(&mut rng).unwrap();
    let input = witness(size);
    let point = point(size.ilog2() as usize);
    let direct_value = mle_eval(&input, &point).unwrap();
    let (commitment, cache) = pc.commit_owned(&pp, input).unwrap();
    let (value, proof) = pc.open(&pp, &setup, &commitment, &point, cache).unwrap();
    assert_eq!(value, direct_value);
    assert!(pc.verify(&pp, &setup, &commitment, &point, value, &proof).unwrap());
    Fixture { pc, pp, setup, commitment, point, value, proof }
}

fn reject(f: &Fixture, proof: &ShortQaNonaccProof<B>) {
    assert!(!matches!(
        f.pc.verify(&f.pp, &f.setup, &f.commitment, &f.point, f.value, proof),
        Ok(true)
    ));
}

fn carry_columns(rows: &ShortQaExtensionRows<B>) -> usize {
    match rows {
        ShortQaExtensionRows::Partial(queries) => queries[0].row.len(),
        ShortQaExtensionRows::AllRows { n_cols, .. } => *n_cols,
    }
}

#[test]
fn mersenne127_direct_nonacc_accepts_and_roundtrips_t4_and_t32() {
    for (size, columns, seed) in [(1024, 4, 401), (32768, 32, 409)] {
        let f = fixture(size, columns, seed);
        assert!(f.pp.derived_parameters().is_direct_interleaved());
        assert!(f.pp.derived_parameters().iter().all(|source| source.is_none()));
        assert_eq!(f.pp.sequence.proximity_rf_layers(), 0);
        assert_eq!(f.proof.rounds.len(), f.pp.sequence.codes().len() - 1);
        for round in &f.proof.rounds {
            // One logical carry column is authenticated as t physical columns.
            assert_eq!(carry_columns(round.carry_rows.as_ref().unwrap()), columns);
            let target = &f.pp.sequence.codes()[round.level - 1];
            let current = &f.pp.sequence.codes()[round.level];
            let setup_level = f.setup.level(round.level).unwrap();
            assert!(setup_level.t_columns.is_empty());
            assert_eq!(setup_level.shape.t_cols, 0);
            assert_eq!(setup_level.shape.t_elements, 0);
            assert_eq!(setup_level.shape.t_last_len, 0);
            assert_eq!(setup_level.shape.message_rows, target.message_len());
            assert_eq!(setup_level.shape.encoded_rows, target.codeword_len().unwrap());
            assert_eq!(setup_level.shape.h_cols, current.alphas().len() * columns);
            let available_rows = target.codeword_len().unwrap();
            assert_eq!(
                f.pp.sequence.num_queries(round.level - 1, 8, available_rows).unwrap(),
                target.num_queries(8, 0, available_rows).unwrap(),
            );
        }
        assert_eq!(f.proof.base_vector.len(), f.pp.sequence.codes()[0].message_len());
        let bytes = f.proof.to_bytes().unwrap();
        assert_eq!(bytes.len(), f.proof.encoded_len());
        let decoded = ShortQaNonaccProof::<B>::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, f.proof);
        assert!(f.pc.verify(
            &f.pp, &f.setup, &f.commitment, &f.point, f.value, &decoded,
        ).unwrap());
    }
}

#[test]
fn mersenne127_direct_nonacc_matches_separate_commitment_and_direct_value() {
    let size = 1024;
    let columns = 4;
    let merged = ShortQaNonaccPC::<B>::new(size, columns, 2, 8).unwrap();
    let separate = ShortQaFoldPC::<B>::new(size, columns, 2, 8).unwrap();
    let mut rng = StdRng::seed_from_u64(419);
    let (pp, setup) = merged.setup(&mut rng).unwrap();
    let point = point(size.ilog2() as usize);
    let input = witness(size);
    let direct_value = mle_eval(&input, &point).unwrap();
    let (commitment, cache) = separate.commit_owned(&pp, input.clone()).unwrap();
    let (merged_commitment, merged_cache) = merged.commit_owned(&pp, input).unwrap();
    assert_eq!(commitment.root, merged_commitment.root);
    assert_eq!(cache.encoded_entries, merged_cache.encoded_entries);
    let (value, opening, reduction) =
        separate.open_with_reduction(&pp, &commitment, &point, cache).unwrap();
    let decide = separate.prove_decide(&pp, &setup, &reduction).unwrap();
    let replay = separate.verify_opening_reduction(
        &pp, &commitment, &point, value, &opening,
    ).unwrap();
    assert!(replay.ok);
    assert!(separate.verify_decide(&pp, &setup, &replay, &decide).unwrap());
    let (merged_value, proof) =
        merged.open(&pp, &setup, &merged_commitment, &point, merged_cache).unwrap();
    assert_eq!(value, direct_value);
    assert_eq!(merged_value, direct_value);
    assert!(merged.verify(&pp, &setup, &commitment, &point, merged_value, &proof).unwrap());
}

#[test]
fn mersenne127_direct_nonacc_rejects_authenticated_payload_and_shape_tampering() {
    let f = fixture(1024, 4, 421);
    let one = <B as ShortFieldElement>::one();
    let mut proof = f.proof.clone();
    proof.first_carry_root.as_mut().unwrap()[0] ^= 1;
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.rounds[0].next_carry_root.as_mut().unwrap()[0] ^= 1;
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.rounds[0].carry_rows = None;
    reject(&f, &proof);

    for round_index in 0..f.proof.rounds.len() {
        let mut proof = f.proof.clone();
        match proof.rounds[round_index].carry_rows.as_mut().unwrap() {
            ShortQaExtensionRows::Partial(queries) => queries[0].row[0] += one,
            ShortQaExtensionRows::AllRows { encoded_entries, .. } => encoded_entries[0] += one,
        }
        reject(&f, &proof);
        let mut proof = f.proof.clone();
        match proof.rounds[round_index].carry_rows.as_mut().unwrap() {
            ShortQaExtensionRows::Partial(queries) => { queries[0].row.push(one); }
            ShortQaExtensionRows::AllRows { n_cols, .. } => *n_cols += 1,
        }
        reject(&f, &proof);
    }

    // Direct setup contains only H columns; bind every recursive setup opening.
    for round_index in 0..f.proof.rounds.len() {
        assert_eq!(f.setup.level(f.proof.rounds[round_index].level).unwrap().shape.t_cols, 0);
        let mut proof = f.proof.clone();
        match &mut proof.rounds[round_index].setup_rows {
            ShortQaSetupRows::Partial(queries) => queries[0].row[0] += one,
            ShortQaSetupRows::AllRows { encoded_entries, .. } => encoded_entries[0] += one,
        }
        reject(&f, &proof);
    }
    let mut proof = f.proof.clone();
    proof.rounds.swap(0, 1);
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.rounds.pop();
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.rounds.last_mut().unwrap().next_carry_root = Some([1; DIGEST_BYTES]);
    reject(&f, &proof);
}

#[test]
fn mersenne127_direct_nonacc_rejects_terminal_value_even_with_matching_response() {
    let f = fixture(1024, 4, 431);
    let one = <B as ShortFieldElement>::one();
    let mut proof = f.proof.clone();
    let offset = proof.responses.len() - proof.base_vector.len();
    proof.base_vector[0] += one;
    proof.responses[offset] += one;
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.base_vector.push(one);
    proof.responses.push(one);
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.base_vector.pop();
    proof.responses.pop();
    reject(&f, &proof);
}

#[test]
fn mersenne127_direct_nonacc_rejects_each_response_and_wrong_statement() {
    let f = fixture(64, 4, 433);
    let one = <B as ShortFieldElement>::one();
    for index in 0..f.proof.responses.len() {
        let mut proof = f.proof.clone();
        proof.responses[index] += one;
        assert!(!matches!(
            f.pc.verify(&f.pp, &f.setup, &f.commitment, &f.point, f.value, &proof),
            Ok(true)
        ), "response {index} was not bound");
    }
    assert!(!matches!(
        f.pc.verify(&f.pp, &f.setup, &f.commitment, &f.point, f.value + one, &f.proof),
        Ok(true)
    ));
    let mut changed_point = f.point.clone();
    changed_point[0] += one;
    assert!(!matches!(
        f.pc.verify(&f.pp, &f.setup, &f.commitment, &changed_point, f.value, &f.proof),
        Ok(true)
    ));
    let mut bytes = f.proof.to_bytes().unwrap();
    bytes.pop();
    assert!(ShortQaNonaccProof::<B>::from_bytes(&bytes).is_err());
    let mut bytes = f.proof.to_bytes().unwrap();
    bytes.push(0);
    assert!(ShortQaNonaccProof::<B>::from_bytes(&bytes).is_err());
}

#[test]
fn mersenne127_direct_nonacc_handles_single_level_without_carry() {
    let f = fixture(8, 4, 439);
    assert_eq!(f.pp.sequence.codes().len(), 1);
    assert!(f.proof.first_carry_root.is_none());
    assert!(f.proof.rounds.is_empty());
    let mut proof = f.proof.clone();
    proof.first_carry_root = Some([1; DIGEST_BYTES]);
    reject(&f, &proof);
    let bytes = f.proof.to_bytes().unwrap();
    let decoded = ShortQaNonaccProof::<B>::from_bytes(&bytes).unwrap();
    assert_eq!(f.proof, decoded);
}

#[test]
fn mersenne127_rf_terminal_t_claims_are_complete_and_bound() {
    let target = ShortQaCode::<B>::sample_systematic(1, 4, [23; 32]).unwrap();
    let mut rng = StdRng::seed_from_u64(443);
    let source = ShortQaRandomFoldableCode::<B>::sample(0, &target, 32, &mut rng).unwrap();
    let left = point(source.codeword_len(&target).unwrap().ilog2() as usize);
    let right = point(source.message_len(&target).unwrap().ilog2() as usize);
    let projected = source.left_projection_extension(&target, &tensor_weights(&left)).unwrap();
    let value = inner_product(&projected, &tensor_weights(&right)).unwrap();
    let mut writer = ShortTranscriptWriter::<B>::new();
    let reduction = reduce_qa_rfc_generator_claim_prover(
        &source, &target, 0, value, &left, &right, &mut writer,
    ).unwrap();
    assert_eq!(reduction.1.len(), 5);
    assert!(verify_base_t_claims(&source, &reduction.1).unwrap());
    assert_eq!(target.evaluate_generator_mle_extension(
        &reduction.0.point.0, &reduction.0.point.1,
    ).unwrap(), reduction.0.value);
    let mut reader = ShortTranscriptReader::<B>::new(&writer.responses);
    assert_eq!(reduce_qa_rfc_generator_claim_verifier(
        &source, &target, 0, value, &left, &right, &mut reader,
    ).unwrap(), reduction);
    assert!(reader.is_exhausted());
    let one = <B as ShortFieldElement>::one();
    for index in 0..reduction.1.len() {
        let mut claims = reduction.1.clone();
        claims[index].claim.value += one;
        assert!(!verify_base_t_claims(&source, &claims).unwrap());
        let mut claims = reduction.1.clone();
        claims[index].claim.point[0] += one;
        assert!(!verify_base_t_claims(&source, &claims).unwrap());
    }
    let mut claims = reduction.1.clone();
    claims.swap(0, 1);
    assert!(!verify_base_t_claims(&source, &claims).unwrap());
    let mut claims = reduction.1.clone();
    claims.pop();
    assert!(!verify_base_t_claims(&source, &claims).unwrap());
    let mut claims = reduction.1.clone();
    claims.push(claims[0].clone());
    assert!(!verify_base_t_claims(&source, &claims).unwrap());
}

#[test]
fn mersenne127_degree_one_generator_and_h_reduction_match_explicit_matrix() {
    let size = 8;
    let zero = <B as ShortFieldElement>::zero();
    let one = <B as ShortFieldElement>::one();
    for index in [2, 4] {
        let code = ShortQaCode::<B>::sample_systematic(size, index, [29; 32]).unwrap();
        let left = point(code.codeword_len().unwrap().ilog2() as usize);
        let right = point(size.ilog2() as usize);
        let left_weights = tensor_weights(&left);
        let right_weights = tensor_weights(&right);
        let mut explicit = zero;
        for column in 0..size {
            let mut unit = vec![zero; size];
            unit[column] = one;
            let encoded = code.encode_extension(&unit).unwrap();
            explicit += inner_product(&encoded, &left_weights).unwrap() * right_weights[column];
        }
        assert_eq!(code.evaluate_generator_mle_extension(&left, &right).unwrap(), explicit);
        let claim = ShortQaMatrixClaim { value: explicit, point: (left, right) };
        let reduction = ShortQaCode::<B>::verify_as_subprotocol(size, index, &claim).unwrap();
        assert!(reduction.ok);
        let h_rows = tensor_weights(&reduction.alpha_claim.point.0);
        let h_cols = tensor_weights(&reduction.alpha_claim.point.1);
        let mut h_value = zero;
        for (column, alpha) in code.alphas().iter().enumerate() {
            h_value += inner_product(alpha, &h_rows).unwrap() * h_cols[column];
        }
        assert_eq!(h_value, reduction.alpha_claim.value);
    }
}

#[test]
fn mersenne127_direct_nonacc_t64_accepts_multilevel_and_partial_terminal() {
    for (size, base_rows, seed) in [(1 << 18, 1, 449), (1 << 20, 4, 457)] {
        let f = fixture(size, 64, seed);
        assert_eq!(f.pp.sequence.base_columns().unwrap(), 64);
        assert!(f.pp.derived_parameters().is_direct_interleaved());
        assert!(f.pp.derived_parameters().iter().all(|source| source.is_none()));
        assert_eq!(f.pp.sequence.proximity_rf_layers(), 0);
        assert_eq!(f.pp.sequence.codes().len(), 3);
        assert_eq!(f.pp.sequence.codes()[0].message_len(), base_rows);
        assert_eq!(
            f.pp.sequence.codes().iter().map(ShortQaCode::index).collect::<Vec<_>>(),
            [2, 2, 2]
        );
        assert_eq!(f.proof.rounds.len(), 2);
        assert_eq!(carry_columns(f.proof.rounds[0].carry_rows.as_ref().unwrap()), 64);
        assert_eq!(carry_columns(f.proof.rounds[1].carry_rows.as_ref().unwrap()), 64);
        assert_eq!(f.proof.base_vector.len(), base_rows);
        let encoded = f.proof.to_bytes().unwrap();
        assert_eq!(encoded.len(), f.proof.encoded_len());
        let decoded = ShortQaNonaccProof::<B>::from_bytes(&encoded).unwrap();
        assert_eq!(decoded, f.proof);
        assert!(f.pc.verify(
            &f.pp, &f.setup, &f.commitment, &f.point, f.value, &decoded,
        ).unwrap());
    }
}

#[test]
fn mersenne127_direct_nonacc_t64_matches_separate_commitment_and_direct_value() {
    let size = 1 << 18;
    let merged = ShortQaNonaccPC::<B>::new(size, 64, 2, 8).unwrap();
    let separate = ShortQaFoldPC::<B>::new(size, 64, 2, 8).unwrap();
    let mut rng = StdRng::seed_from_u64(461);
    let (pp, setup) = merged.setup(&mut rng).unwrap();
    let point = point(size.ilog2() as usize);
    let input = witness(size);
    let direct_value = mle_eval(&input, &point).unwrap();
    let (commitment, cache) = separate.commit_owned(&pp, input.clone()).unwrap();
    let (merged_commitment, merged_cache) = merged.commit_owned(&pp, input).unwrap();
    assert_eq!(commitment.root, merged_commitment.root);
    assert_eq!(cache.encoded_entries, merged_cache.encoded_entries);
    let (value, opening, reduction) =
        separate.open_with_reduction(&pp, &commitment, &point, cache).unwrap();
    let decide = separate.prove_decide(&pp, &setup, &reduction).unwrap();
    let replay = separate.verify_opening_reduction(
        &pp, &commitment, &point, value, &opening,
    ).unwrap();
    assert!(replay.ok);
    assert!(separate.verify_decide(&pp, &setup, &replay, &decide).unwrap());
    let (merged_value, proof) =
        merged.open(&pp, &setup, &merged_commitment, &point, merged_cache).unwrap();
    assert_eq!(value, direct_value);
    assert_eq!(merged_value, direct_value);
    assert!(merged.verify(&pp, &setup, &commitment, &point, merged_value, &proof).unwrap());
}

#[test]
fn mersenne127_direct_nonacc_t64_rejects_statement_setup_carry_and_terminal_tampering() {
    let f = fixture(1 << 18, 64, 463);
    let one = <B as ShortFieldElement>::one();
    let mut changed_point = f.point.clone();
    changed_point[0] += one;
    assert!(!matches!(
        f.pc.verify(&f.pp, &f.setup, &f.commitment, &changed_point, f.value, &f.proof),
        Ok(true)
    ));
    assert!(!matches!(
        f.pc.verify(&f.pp, &f.setup, &f.commitment, &f.point, f.value + one, &f.proof),
        Ok(true)
    ));
    let mut commitment = f.commitment.clone();
    commitment.root[0] ^= 1;
    assert!(!matches!(
        f.pc.verify(&f.pp, &f.setup, &commitment, &f.point, f.value, &f.proof),
        Ok(true)
    ));
    let mut rng = StdRng::seed_from_u64(467);
    let (_, other_setup) = f.pc.setup(&mut rng).unwrap();
    assert!(!matches!(
        f.pc.verify(&f.pp, &other_setup, &f.commitment, &f.point, f.value, &f.proof),
        Ok(true)
    ));

    let mut proof = f.proof.clone();
    match &mut proof.top_round.rows {
        ShortQaBaseRows::Partial(queries) => queries[0].row[0] += one,
        ShortQaBaseRows::AllRows { encoded_entries, .. } => encoded_entries[0] += one,
    }
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.first_carry_root.as_mut().unwrap()[0] ^= 1;
    reject(&f, &proof);
    for round_index in 0..f.proof.rounds.len() {
        let mut proof = f.proof.clone();
        match proof.rounds[round_index].carry_rows.as_mut().unwrap() {
            ShortQaExtensionRows::Partial(queries) => queries[0].row[0] += one,
            ShortQaExtensionRows::AllRows { encoded_entries, .. } => encoded_entries[0] += one,
        }
        reject(&f, &proof);
    }
    // Direct setup contains only H columns; bind every recursive setup opening.
    for round_index in 0..f.proof.rounds.len() {
        assert_eq!(f.setup.level(f.proof.rounds[round_index].level).unwrap().shape.t_cols, 0);
        let mut proof = f.proof.clone();
        match &mut proof.rounds[round_index].setup_rows {
            ShortQaSetupRows::Partial(queries) => queries[0].row[0] += one,
            ShortQaSetupRows::AllRows { encoded_entries, .. } => encoded_entries[0] += one,
        }
        reject(&f, &proof);
    }

    // Keep the serialized tail and transcript tail consistent with each other.
    // Rejection must come from the terminal evaluation claim.
    let mut proof = f.proof.clone();
    let offset = proof.responses.len() - proof.base_vector.len();
    proof.base_vector[0] += one;
    proof.responses[offset] += one;
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.base_vector.pop();
    proof.responses.pop();
    reject(&f, &proof);
    let mut proof = f.proof.clone();
    proof.base_vector.push(one);
    proof.responses.push(one);
    reject(&f, &proof);

    let mut bytes = f.proof.to_bytes().unwrap();
    let first_response = NONACC_PROOF_MAGIC.len() + 8;
    bytes[first_response..first_response + 16]
        .copy_from_slice(&<B as ShortBaseField>::MODULUS.to_le_bytes());
    assert!(ShortQaNonaccProof::<B>::from_bytes(&bytes).is_err());
}

#[test]
fn mersenne127_rf_t64_terminal_t_claims_are_complete_and_bound() {
    let target = ShortQaCode::<B>::sample_systematic(4, 4, [31; 32]).unwrap();
    let mut rng = StdRng::seed_from_u64(479);
    let source = ShortQaRandomFoldableCode::<B>::sample(0, &target, 64, &mut rng).unwrap();
    let left = point(source.codeword_len(&target).unwrap().ilog2() as usize);
    let right = point(source.message_len(&target).unwrap().ilog2() as usize);
    let projected = source.left_projection_extension(&target, &tensor_weights(&left)).unwrap();
    let value = inner_product(&projected, &tensor_weights(&right)).unwrap();
    let mut writer = ShortTranscriptWriter::<B>::new();
    let reduction = reduce_qa_rfc_generator_claim_prover(
        &source, &target, 0, value, &left, &right, &mut writer,
    ).unwrap();
    assert_eq!(reduction.1.len(), 6);
    assert!(verify_base_t_claims(&source, &reduction.1).unwrap());
    assert_eq!(target.evaluate_generator_mle_extension(
        &reduction.0.point.0, &reduction.0.point.1,
    ).unwrap(), reduction.0.value);
    let mut reader = ShortTranscriptReader::<B>::new(&writer.responses);
    assert_eq!(reduce_qa_rfc_generator_claim_verifier(
        &source, &target, 0, value, &left, &right, &mut reader,
    ).unwrap(), reduction);
    assert!(reader.is_exhausted());
    let one = <B as ShortFieldElement>::one();
    for index in 0..reduction.1.len() {
        let mut claims = reduction.1.clone();
        claims[index].claim.value += one;
        assert!(!verify_base_t_claims(&source, &claims).unwrap());
        let mut claims = reduction.1.clone();
        claims[index].claim.point[0] += one;
        assert!(!verify_base_t_claims(&source, &claims).unwrap());
    }
    let mut claims = reduction.1.clone();
    claims.swap(0, 1);
    assert!(!verify_base_t_claims(&source, &claims).unwrap());
    let mut claims = reduction.1.clone();
    claims.pop();
    assert!(!verify_base_t_claims(&source, &claims).unwrap());
    let mut claims = reduction.1.clone();
    claims.push(claims[0].clone());
    assert!(!verify_base_t_claims(&source, &claims).unwrap());
}

#[test]
fn mersenne127_historical_rf_mixed_t64_n30_bounds_without_large_allocations() {
    use crate::brakefold::{
        field_modulus_log2, queries_for_relative_distance, rf_extended_relative_distance,
        rf_layers_for_switch,
    };
    use crate::qafold::{qa_distance_bound, qa_distance_bound_with_modulus_log2};

    // Constructing the facade validates the shape without sampling the large codes.
    let pc = ShortQaNonaccPC::<B>::new_with_recursive_index(1 << 30, 64, 2, 4, 100).unwrap();
    assert_eq!(pc.recursive_index(), 4);
    assert_eq!(pc.n_witness(), 1 << 30);
    assert_eq!(pc.extension_columns(), 64);
    assert_eq!(pc.index(), 2);
    assert_eq!(pc.security_bits(), 100);
    assert_eq!(B::EXTENSION_DEGREE, 1);
    assert_eq!(B::TOP_HALF_RATE_LEVELS, 2);
    assert!(B::FINITE_LENGTH_PROXIMITY);
    assert!(!B::NONZERO_QA_SAMPLING);
    assert_eq!(B::DECIDE_SETUP_MODE, ShortQaDecideSetupMode::DirectInterleavedV1);
    // Preserve the old RF query-bound calculation independently of the active mode.
    assert_eq!(rf_layers_for_switch(64, false).unwrap(), 6);

    let sizes = [1 << 24, 1 << 18, 1 << 12, 1 << 6, 1];
    let rates = [2, 2, 4, 4, 4];
    let expected_opening = [578, 536, 272, 256, 4];
    let expected_merged = [536, 272, 271, 256];
    let field_log = (<B as ShortBaseField>::MODULUS as f64).log2();
    assert_eq!(field_log.to_bits(), field_modulus_log2::<B>().unwrap().to_bits());
    for (level, (&size, &rate)) in sizes.iter().zip(&rates).enumerate() {
        let short_bound = qa_distance_bound_with_modulus_log2(size, rate, 100, field_log).unwrap();
        let main_bound = qa_distance_bound::<B>(size, rate, 100).unwrap();
        assert_eq!(short_bound.relative_distance.to_bits(), main_bound.relative_distance.to_bits());
        assert!(short_bound.log2_failure_probability <= -100.0);
        let rf_bound = rf_extended_relative_distance(
            short_bound.relative_distance, size * rate, 6, field_log, 100,
        );
        let queries = match rf_bound {
            Ok(distance) => Some(queries_for_relative_distance(100, distance).unwrap()),
            Err(Error::InvalidParameters(_)) => None,
            Err(error) => panic!("unexpected distance error: {error:?}"),
        };
        let opening_rows = size * rate;
        assert_eq!(queries.map_or(opening_rows, |q| q.min(opening_rows)), expected_opening[level]);
        if level > 0 {
            let merged_rows = opening_rows * 64;
            assert_eq!(queries.map_or(merged_rows, |q| q.min(merged_rows)), expected_merged[level - 1]);
        }
    }
}
