#![cfg(feature = "std")]

use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    PrimeField,
};
use ark_pcs_bench_templates::{Blake2sSponge, FieldToBytesColHasher};
use ark_poly::evaluations::multivariate::DenseMultilinearExtension;
use ark_serialize::{CanonicalSerialize, Compress};
use blake2::Blake2s256;
use poly_commit::{
    linear_codes::{BasefoldPCS, BasefoldParams},
    LabeledPolynomial, PolynomialCommitment,
};
use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng};

use zktools::{
    pcs::{
        multilinear::{Basefold, BasefoldExtParams},
        PolynomialCommitmentScheme,
    },
    poly::multilinear::MultilinearPolynomial,
    util::{
        hash::Blake2s256 as ZkBlake2s256,
        new_fields::Mersenne127 as ZkMersenne127,
        transcript::{
            Blake2sTranscript, FieldTranscript, FieldTranscriptRead, InMemoryTranscript,
            TranscriptRead,
        },
    },
};

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type ArkMersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;
type ArkHasher = FieldToBytesColHasher<ArkMersenne127, Blake2s256>;
type ArkPcs = BasefoldPCS<ArkMersenne127, DenseMultilinearExtension<ArkMersenne127>, ArkHasher>;

#[derive(Debug)]
struct BasefoldSpec;

impl zktools::pcs::multilinear::BasefoldExtParams for BasefoldSpec {
    fn get_reps() -> usize {
        33
    }

    fn get_rate() -> usize {
        3
    }

    fn get_basecode_rounds() -> usize {
        0
    }

    fn get_rs_basecode() -> bool {
        false
    }

    fn get_code_type() -> String {
        "random".to_string()
    }
}

type ZkPcs = Basefold<ZkMersenne127, ZkBlake2s256, BasefoldSpec>;
type ZkCommitmentChunk = <ZkPcs as PolynomialCommitmentScheme<ZkMersenne127>>::CommitmentChunk;

fn ark_from_u64(value: u64) -> ArkMersenne127 {
    ArkMersenne127::from(value)
}

fn zk_from_u64(value: u64) -> ZkMersenne127 {
    <ZkMersenne127 as ff::PrimeField>::from_u128(value as u128)
}

fn ark_to_le_bytes(value: &ArkMersenne127) -> Vec<u8> {
    let bigint = value.into_bigint();
    let mut bytes = Vec::new();
    for limb in bigint.as_ref() {
        bytes.extend_from_slice(&limb.to_le_bytes());
    }
    bytes.truncate(16);
    bytes
}

fn zk_to_le_bytes(value: &ZkMersenne127) -> Vec<u8> {
    <ZkMersenne127 as ff::PrimeField>::to_repr(value)
        .as_ref()
        .to_vec()
}

fn ark_from_zk(value: &ZkMersenne127) -> ArkMersenne127 {
    ArkMersenne127::from_le_bytes_mod_order(&zk_to_le_bytes(value))
}

fn ark_vec_from_zk(values: &[ZkMersenne127]) -> Vec<ArkMersenne127> {
    values.iter().map(ark_from_zk).collect()
}

fn fixed_ark_poly(num_vars: usize) -> DenseMultilinearExtension<ArkMersenne127> {
    let evaluations = (0..(1usize << num_vars))
        .map(|idx| ark_from_u64((idx as u64 * 17 + 5) % 97))
        .collect();
    DenseMultilinearExtension::from_evaluations_vec(num_vars, evaluations)
}

fn fixed_ark_poly_for_zktools_type2_commit(
    num_vars: usize,
) -> DenseMultilinearExtension<ArkMersenne127> {
    let mut evaluations = (0..(1usize << num_vars))
        .map(|idx| ark_from_u64((idx as u64 * 17 + 5) % 97))
        .collect::<Vec<_>>();
    reverse_index_bits_in_place(&mut evaluations);
    DenseMultilinearExtension::from_evaluations_vec(num_vars, evaluations)
}

fn fixed_zk_poly(num_vars: usize) -> MultilinearPolynomial<ZkMersenne127> {
    let evaluations = (0..(1usize << num_vars))
        .map(|idx| zk_from_u64((idx as u64 * 17 + 5) % 97))
        .collect();
    MultilinearPolynomial::new(evaluations)
}

fn fixed_ark_point(num_vars: usize) -> Vec<ArkMersenne127> {
    (0..num_vars)
        .map(|idx| ark_from_u64((idx as u64 * 11 + 3) % 89))
        .collect()
}

fn fixed_zk_point(num_vars: usize) -> Vec<ZkMersenne127> {
    (0..num_vars)
        .map(|idx| zk_from_u64((idx as u64 * 11 + 3) % 89))
        .collect()
}

fn reverse_index_bits_in_place<T>(values: &mut [T]) {
    let bits = values.len().trailing_zeros();
    for i in 0..values.len() {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            values.swap(i, j);
        }
    }
}

fn ark_params_from_zk(
    zk_ck: &<ZkPcs as PolynomialCommitmentScheme<ZkMersenne127>>::ProverParam,
) -> BasefoldParams<ArkMersenne127, ArkHasher> {
    BasefoldParams {
        max_degree: zk_ck.num_vars,
        num_vars: zk_ck.num_vars,
        log_rate: zk_ck.log_rate,
        num_verifier_queries: BasefoldSpec::get_reps(),
        num_rounds: zk_ck.num_vars - BasefoldSpec::get_basecode_rounds(),
        basecode_rounds: BasefoldSpec::get_basecode_rounds(),
        rs_basecode: BasefoldSpec::get_rs_basecode(),
        table_w_weights: zk_ck
            .table_w_weights
            .iter()
            .map(|level| {
                level
                    .iter()
                    .map(|(point, weight)| (ark_from_zk(point), ark_from_zk(weight)))
                    .collect()
            })
            .collect(),
        table: zk_ck
            .table
            .iter()
            .map(|level| ark_vec_from_zk(level))
            .collect(),
        hash_param: (),
    }
}

#[derive(Debug)]
struct ZkOpenProofView {
    round_roots: Vec<Vec<u8>>,
    sumcheck_oracles: Vec<Vec<ArkMersenne127>>,
    eval: ArkMersenne127,
    final_oracle: Vec<ArkMersenne127>,
    query_paths: Vec<Vec<(ArkMersenne127, ArkMersenne127)>>,
}

fn parse_zk_open_proof(proof: &[u8], num_vars: usize, log_rate: usize) -> ZkOpenProofView {
    let mut transcript = Blake2sTranscript::from_proof((), proof);
    let num_rounds = num_vars - BasefoldSpec::get_basecode_rounds();
    let num_queries = BasefoldSpec::get_reps();

    let mut round_roots = Vec::with_capacity(num_rounds);
    let mut sumcheck_oracles = Vec::with_capacity(num_rounds + 1);
    for _ in 0..num_rounds {
        let root: ZkCommitmentChunk =
            <Blake2sTranscript<std::io::Cursor<Vec<u8>>> as TranscriptRead<
                ZkCommitmentChunk,
                ZkMersenne127,
            >>::read_commitment(&mut transcript)
            .unwrap();
        round_roots.push(root.iter().copied().collect());
        let oracle = transcript.read_field_elements(3).unwrap();
        sumcheck_oracles.push(ark_vec_from_zk(&oracle));
        let _: ZkMersenne127 = transcript.squeeze_challenge();
    }
    let last_oracle = transcript.read_field_elements(3).unwrap();
    sumcheck_oracles.push(ark_vec_from_zk(&last_oracle));
    let _: Vec<ZkMersenne127> = transcript.squeeze_challenges(num_queries);

    let eval = ark_from_zk(&transcript.read_field_element().unwrap());
    let final_oracle = ark_vec_from_zk(
        &transcript
            .read_field_elements(1 << (num_vars - num_rounds + log_rate))
            .unwrap(),
    );
    let all_query_fields = transcript
        .read_field_elements(num_queries * 2 * (num_rounds + 1))
        .unwrap();
    let query_paths = all_query_fields
        .chunks(2 * (num_rounds + 1))
        .map(|query| {
            query
                .chunks(2)
                .map(|pair| (ark_from_zk(&pair[0]), ark_from_zk(&pair[1])))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    ZkOpenProofView {
        round_roots,
        sumcheck_oracles,
        eval,
        final_oracle,
        query_paths,
    }
}

#[test]
#[ignore = "cross-crate Basefold comparison; runs zktools and poly-commit implementations"]
fn basefold_matches_zktools_on_fixed_input() {
    let num_vars = 6;

    std::env::set_var("BASEFOLD_LOG_RATE", "3");
    std::env::set_var("BASEFOLD_NUM_QUERIES", "33");
    std::env::set_var("BASEFOLD_NUM_ROUNDS", num_vars.to_string());

    let ark_poly = fixed_ark_poly(num_vars);
    let ark_point = fixed_ark_point(num_vars);
    let ark_labeled = LabeledPolynomial::new("basefold".to_string(), ark_poly, None, None);
    let ark_eval = ark_labeled.evaluate(&ark_point);

    let mut ark_rng = ChaCha20Rng::from_seed([7u8; 32]);
    let ark_pp = ArkPcs::setup(num_vars, Some(num_vars), &mut ark_rng).unwrap();
    let (ark_ck, ark_vk) = ArkPcs::trim(&ark_pp, num_vars, 0, None).unwrap();
    let (ark_comms, ark_states) = ArkPcs::commit(&ark_ck, [&ark_labeled], None).unwrap();
    let ark_proof = ArkPcs::open(
        &ark_ck,
        [&ark_labeled],
        &ark_comms,
        &ark_point,
        &mut Blake2sSponge::default(),
        &ark_states,
        None,
    )
    .unwrap();
    let ark_check = ArkPcs::check(
        &ark_vk,
        &ark_comms,
        &ark_point,
        [ark_eval],
        &ark_proof,
        &mut Blake2sSponge::default(),
        None,
    )
    .unwrap();
    assert!(ark_check);

    let zk_poly = fixed_zk_poly(num_vars);
    let zk_point = fixed_zk_point(num_vars);
    let zk_eval = zk_poly.evaluate(&zk_point);

    let zk_pp = ZkPcs::setup(1 << num_vars, 1, rand::rngs::OsRng).unwrap();
    let (zk_ck, zk_vk) = ZkPcs::trim(&zk_pp, 1 << num_vars, 1).unwrap();
    let zk_comm = ZkPcs::commit(&zk_ck, &zk_poly).unwrap();
    let mut zk_transcript = Blake2sTranscript::new(());
    ZkPcs::open(
        &zk_ck,
        &zk_poly,
        &zk_comm,
        &zk_point,
        &zk_eval,
        &mut zk_transcript,
    )
    .unwrap();
    let zk_proof = zk_transcript.into_proof();
    let mut zk_verify_transcript = Blake2sTranscript::from_proof((), zk_proof.as_slice());
    ZkPcs::verify(
        &zk_vk,
        &zk_comm,
        &zk_point,
        &zk_eval,
        &mut zk_verify_transcript,
    )
    .unwrap();

    assert_eq!(ark_proof.openings[0].eval, ark_eval);

    let ark_root = ark_comms[0].commitment().root.clone();
    let zk_roots: &[<ZkPcs as PolynomialCommitmentScheme<ZkMersenne127>>::CommitmentChunk] =
        zk_comm.as_ref();
    let zk_root: Vec<u8> = zk_roots[0].iter().copied().collect();
    let ark_proof_size = vec![ark_proof].serialized_size(Compress::Yes);
    let zk_proof_size = zk_proof.len();

    println!("poly-commit Basefold root: {}", hex::encode(&ark_root));
    println!("zktools Basefold root: {}", hex::encode(&zk_root));
    println!("poly-commit proof size: {ark_proof_size}");
    println!("zktools proof size: {zk_proof_size}");

    assert_eq!(
        ark_to_le_bytes(&ark_eval),
        zk_to_le_bytes(&zk_eval),
        "poly-commit and zktools must evaluate the same fixed polynomial/point consistently"
    );
}

#[test]
#[ignore = "cross-crate Basefold open comparison; uses shared zktools Basefold tables"]
fn basefold_open_outputs_match_zktools_with_shared_params() {
    let num_vars = 6;

    let zk_poly = fixed_zk_poly(num_vars);
    let zk_point = fixed_zk_point(num_vars);
    let zk_eval = zk_poly.evaluate(&zk_point);
    let zk_pp = ZkPcs::setup(1 << num_vars, 1, rand::rngs::OsRng).unwrap();
    let (zk_ck, zk_vk) = ZkPcs::trim(&zk_pp, 1 << num_vars, 1).unwrap();
    let zk_comm = ZkPcs::commit(&zk_ck, &zk_poly).unwrap();
    let mut zk_transcript = Blake2sTranscript::new(());
    ZkPcs::open(
        &zk_ck,
        &zk_poly,
        &zk_comm,
        &zk_point,
        &zk_eval,
        &mut zk_transcript,
    )
    .unwrap();
    let zk_proof = zk_transcript.into_proof();
    let mut zk_verify_transcript = Blake2sTranscript::from_proof((), zk_proof.as_slice());
    ZkPcs::verify(
        &zk_vk,
        &zk_comm,
        &zk_point,
        &zk_eval,
        &mut zk_verify_transcript,
    )
    .unwrap();

    let ark_pp = ark_params_from_zk(&zk_ck);
    let (ark_ck, ark_vk) = ArkPcs::trim(&ark_pp, num_vars, 0, None).unwrap();
    let ark_poly = fixed_ark_poly_for_zktools_type2_commit(num_vars);
    let ark_point = fixed_ark_point(num_vars);
    let ark_labeled = LabeledPolynomial::new("basefold".to_string(), ark_poly, None, None);
    let ark_eval = ark_from_zk(&zk_eval);
    let (ark_comms, ark_states) = ArkPcs::commit(&ark_ck, [&ark_labeled], None).unwrap();

    let ark_commitment = ark_comms[0].commitment();
    let ark_state = &ark_states[0];
    assert!(
        ark_vec_from_zk(&zk_comm.codeword.poly) == ark_state.codeword,
        "Basefold commit codeword differs between poly-commit and zktools"
    );
    assert!(
        ark_vec_from_zk(&zk_comm.bh_evals.poly) == ark_state.bh_evals,
        "Basefold Boolean-hypercube evaluations differ between poly-commit and zktools"
    );
    let zk_roots: &[<ZkPcs as PolynomialCommitmentScheme<ZkMersenne127>>::CommitmentChunk] =
        zk_comm.as_ref();
    let zk_root: Vec<u8> = zk_roots[0].iter().copied().collect();
    assert_eq!(
        zk_root, ark_commitment.root,
        "Basefold commitment root differs between poly-commit and zktools"
    );

    assert_eq!(ark_to_le_bytes(&ark_eval), zk_to_le_bytes(&zk_eval));

    let ark_proof = ArkPcs::open(
        &ark_ck,
        [&ark_labeled],
        &ark_comms,
        &ark_point,
        &mut Blake2sSponge::default(),
        &ark_states,
        None,
    )
    .unwrap();
    assert!(ArkPcs::check(
        &ark_vk,
        &ark_comms,
        &ark_point,
        [ark_proof.openings[0].eval],
        &ark_proof,
        &mut Blake2sSponge::default(),
        None,
    )
    .unwrap());

    let ark_opening = &ark_proof.openings[0];
    let zk_view = parse_zk_open_proof(&zk_proof, num_vars, zk_ck.log_rate);

    assert!(
        ark_opening.round_roots == zk_view.round_roots,
        "Basefold open round roots differ; folding transcript challenges are not aligned"
    );
    assert!(
        ark_opening.sumcheck_oracles == zk_view.sumcheck_oracles,
        "Basefold open sumcheck oracles differ"
    );
    assert_eq!(
        ark_opening.eval, zk_view.eval,
        "Basefold open evaluation differs"
    );
    assert!(
        ark_opening.final_oracle == zk_view.final_oracle,
        "Basefold open final oracle differs"
    );
    assert!(
        ark_opening.query_paths == zk_view.query_paths,
        "Basefold open query paths differ"
    );
}
