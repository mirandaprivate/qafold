use std::{
    borrow::Borrow,
    env, fs,
    hint::black_box,
    io::{self, Write},
    marker::PhantomData,
    time::{Duration, Instant},
};

use ark_crypto_primitives::{
    crh::{CRHScheme, TwoToOneCRHScheme},
    merkle_tree::{Config, IdentityDigestConverter},
};
use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    AdditiveGroup, Field, PrimeField,
};
use ark_serialize::CanonicalSerialize;
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use blake2::{Blake2s256, Digest};
use brakefold::{
    code::{BrakedownCode, BrakedownPP},
    qafold::QaCode,
};
use poly_commit::linear_codes::tensorswitch::{
    authentication_bytes, commit_fields, open_paths, tensor_switch_counts_from_distance,
    verify_path, TensorSwitchMerkleOpening, TensorSwitchTailClaim, TensorSwitchTailProof,
    BRAKEDOWN_ALPHA_INV, BRAKEDOWN_BETA_INV, BRAKEDOWN_RATE_INV,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
struct Mersenne127Config;

type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

struct LeafIdentityHasher;

impl CRHScheme for LeafIdentityHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        Ok(input.borrow().to_vec())
    }
}

struct Blake2sHasher;

impl CRHScheme for Blake2sHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        Ok(blake2s(input.borrow()).to_vec())
    }
}

impl TwoToOneCRHScheme for Blake2sHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        left_input: T,
        right_input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = Blake2s256::new();
        hasher.update(left_input.borrow());
        hasher.update(right_input.borrow());
        Ok(hasher.finalize().to_vec())
    }

    fn compress<T: Borrow<Self::Output>>(
        parameters: &Self::Parameters,
        left_input: T,
        right_input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        <Self as TwoToOneCRHScheme>::evaluate(parameters, left_input.borrow(), right_input.borrow())
    }
}

struct MerkleTreeParams;

impl Config for MerkleTreeParams {
    type Leaf = Vec<u8>;
    type LeafDigest = Vec<u8>;
    type LeafInnerDigestConverter = IdentityDigestConverter<Vec<u8>>;
    type InnerDigest = Vec<u8>;
    type LeafHash = LeafIdentityHasher;
    type TwoToOneHash = Blake2sHasher;
}

struct FieldToBytesHasher<F, D>(PhantomData<(F, D)>);

impl<F, D> CRHScheme for FieldToBytesHasher<F, D>
where
    F: PrimeField + CanonicalSerialize,
    D: Digest,
{
    type Input = Vec<F>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = D::new();
        let mut buffer = Vec::new();
        for value in input.borrow() {
            buffer.clear();
            value
                .serialize_compressed(&mut buffer)
                .expect("field serialization should succeed");
            hasher.update(&buffer);
        }
        Ok(hasher.finalize().to_vec())
    }
}

type ColHasher = FieldToBytesHasher<Fr, Blake2s256>;
type BenchPP = BrakedownPP<Fr, MerkleTreeParams, ColHasher>;
type BenchCode = BrakedownCode<Fr, MerkleTreeParams, ColHasher>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CodeKind {
    Brakefold,
    Qa,
}

impl CodeKind {
    fn slug(self) -> &'static str {
        match self {
            Self::Brakefold => "brakefold",
            Self::Qa => "qa",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Brakefold => "TensorSwitch (Brakedown code)",
            Self::Qa => "TensorSwitch (QA code)",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DurationStats {
    median: Duration,
    min: Duration,
    max: Duration,
}

#[derive(Debug)]
struct ProverMeasurement {
    commit_total: Duration,
    open_total: Duration,
    tensor_and_merkle: Duration,
    tensor_encoding: Duration,
    main_merkle: Duration,
    commitment_auxiliary: Duration,
    path_extraction: Duration,
    state_release: Duration,
    opening_arithmetic: Duration,
    recursive_oracle_commit: Duration,
    root: [u8; 32],
    auxiliary_root: [u8; 32],
    auxiliary_evaluation: Fr,
    query_domain_seed: u64,
    openings: Vec<TensorSwitchMerkleOpening<Fr>>,
    recursive_oracle_roots: Vec<[u8; 32]>,
    tail_proof: TensorSwitchTailProof<Fr>,
    tail_claim: TensorSwitchTailClaim<Fr>,
    terminal_scalars: Vec<Fr>,
}

impl ProverMeasurement {
    fn total(&self) -> Duration {
        self.commit_total + self.open_total
    }
}

struct CommitmentAuxiliary {
    weights: Vec<Fr>,
    root: [u8; 32],
    evaluation: Fr,
}

fn main() {
    let log_min = env_u32("LOG_MIN_SIZE").unwrap_or(20);
    let log_max = env_u32("LOG_MAX_SIZE").unwrap_or(32);
    let log_step = env_u32("LOG_STEP").unwrap_or(2);
    let security_bits = env_u32("TENSORSWITCH_SECURITY_BITS").unwrap_or(100);
    let log_rs_n = env_usize("TENSORSWITCH_BRAKEDOWN_LOG_RS_N").unwrap_or(8);
    let shape_security_bits = env_usize("TENSORSWITCH_BRAKEDOWN_SHAPE_SECURITY_BITS").unwrap_or(1);
    let commit_warmups = env_usize("TENSORSWITCH_COMMIT_WARMUPS").unwrap_or(0);
    let commit_samples = env_usize("TENSORSWITCH_COMMIT_SAMPLES").unwrap_or(1);
    let verifier_warmups = env_usize("TENSORSWITCH_VERIFY_WARMUPS").unwrap_or(64);
    let verifier_samples = env_usize("TENSORSWITCH_VERIFY_SAMPLES").unwrap_or(21);
    let verifier_batch_size = env_usize("TENSORSWITCH_VERIFY_BATCH_SIZE").unwrap_or(16);
    let code_kinds = selected_code_kinds();

    assert!(log_max >= log_min);
    assert!(log_step > 0);
    assert!(security_bits > 0);
    assert!(shape_security_bits > 0);
    assert!(commit_samples > 0);
    assert!(verifier_samples > 0);
    assert!(verifier_batch_size > 0);
    assert!(!code_kinds.is_empty());

    println!(
        "TensorSwitch efficiency benchmark: threads={}, sizes=2^{}..2^{}, step={}, security_bits={}, codes={:?}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string()),
        log_min,
        log_max,
        log_step,
        security_bits,
        code_kinds
    );
    println!(
        "scope: materialized tensor commit, real 3n commitment data flow, measured 6n opening workload, recursive proof-oracle commitments, complete BLAKE2s Merkle paths, and direct Lemma 8.1 tail checks; full TensorSwitch IOP acceptance is not checked"
    );
    println!(
        "verifier measurement: warmups={}, samples={}, batch_size={}",
        verifier_warmups, verifier_samples, verifier_batch_size
    );
    flush_stdout();

    for log_witness in (log_min..=log_max).step_by(log_step as usize) {
        assert!(
            log_witness % 2 == 0,
            "the current benchmark uses square tensors"
        );
        for code_kind in &code_kinds {
            run_one(
                *code_kind,
                log_witness,
                security_bits,
                log_rs_n,
                shape_security_bits,
                commit_warmups,
                commit_samples,
                verifier_warmups,
                verifier_samples,
                verifier_batch_size,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    code_kind: CodeKind,
    log_witness: u32,
    security_bits: u32,
    log_rs_n: usize,
    shape_security_bits: usize,
    commit_warmups: usize,
    commit_samples: usize,
    verifier_warmups: usize,
    verifier_samples: usize,
    verifier_batch_size: usize,
) {
    let side_log = (log_witness / 2) as usize;
    let message_side = 1usize << side_log;
    let witness_size = 1usize << log_witness;
    let mut rng = StdRng::seed_from_u64(
        0x5445_4e53_4f52_5357u64 ^ u64::from(log_witness) ^ (code_kind as u64),
    );

    println!();
    println!(
        "{} run starting: witness=2^{}, tensor={}x{}",
        code_kind.label(),
        log_witness,
        message_side,
        message_side
    );
    flush_stdout();

    let setup_start = Instant::now();
    let (relative_distance, counts, measurement) = match code_kind {
        CodeKind::Brakefold => {
            let pp = setup_brakefold_code(message_side, log_rs_n, shape_security_bits, &mut rng);
            let encoded_side = BenchCode::codeword_len_from_level(&pp, 0)
                .expect("Brakefold codeword length should exist");
            assert_eq!(encoded_side, BRAKEDOWN_RATE_INV as usize * message_side);
            let setup_time = setup_start.elapsed();
            println!(
                "code setup completed in {:.6} s; message_len={}, codeword_len={}, shape_security_bits={}",
                setup_time.as_secs_f64(),
                message_side,
                encoded_side,
                shape_security_bits
            );
            let encode = |message: &[Fr]| {
                BenchCode::encode(message, &pp).expect("Brakefold encoding should succeed")
            };
            let relative_distance = 1.0 / f64::from(BRAKEDOWN_BETA_INV * BRAKEDOWN_RATE_INV);
            let counts = tensor_switch_counts_from_distance(
                log_witness,
                security_bits,
                relative_distance,
                BRAKEDOWN_RATE_INV,
            )
            .expect("TensorSwitch count parameters should be valid");
            let measurement = measure_prover(
                message_side,
                encoded_side,
                counts.query_count as usize,
                counts.opening_oracle_elements as usize,
                counts.recursive_oracle_count as usize,
                counts.tail_oracle_elements as usize,
                counts.terminal_field_elements as usize
                    - 2 * counts.tail_oracle_elements as usize
                    - 2,
                u64::from(log_witness) ^ 0x4252_414b_4546_4f4c,
                commit_warmups,
                commit_samples,
                &encode,
                &encode,
            );
            (relative_distance, counts, measurement)
        }
        CodeKind::Qa => {
            let code =
                QaCode::sample_systematic(message_side, BRAKEDOWN_RATE_INV as usize, &mut rng)
                    .expect("QA setup should succeed");
            let relative_distance = code
                .distance_bound(security_bits as usize)
                .expect("QA distance should be available")
                .relative_distance;
            let encoded_side = code
                .codeword_len()
                .expect("QA codeword length should exist");
            assert_eq!(encoded_side, BRAKEDOWN_RATE_INV as usize * message_side);
            let setup_time = setup_start.elapsed();
            println!(
                "code setup completed in {:.6} s; message_len={}, codeword_len={}, qa_distance={:.9}",
                setup_time.as_secs_f64(),
                message_side,
                encoded_side,
                relative_distance
            );
            let encode = |message: &[Fr]| code.encode(message).expect("QA encoding should succeed");
            let encode_batch = |message: &[Fr]| {
                let mut output = vec![Fr::ZERO; encoded_side];
                output[..message.len()].copy_from_slice(message);
                code.encode_in_place_serial(&mut output)
                    .expect("QA batch encoding should succeed");
                output
            };
            let counts = tensor_switch_counts_from_distance(
                log_witness,
                security_bits,
                relative_distance,
                BRAKEDOWN_RATE_INV,
            )
            .expect("TensorSwitch count parameters should be valid");
            let measurement = measure_prover(
                message_side,
                encoded_side,
                counts.query_count as usize,
                counts.opening_oracle_elements as usize,
                counts.recursive_oracle_count as usize,
                counts.tail_oracle_elements as usize,
                counts.terminal_field_elements as usize
                    - 2 * counts.tail_oracle_elements as usize
                    - 2,
                u64::from(log_witness) ^ 0x5141_464f_4c44_5043,
                commit_warmups,
                commit_samples,
                &encode_batch,
                &encode,
            );
            (relative_distance, counts, measurement)
        }
    };
    assert_eq!(counts.witness_size, witness_size as u128);
    assert_eq!(measurement.openings.len(), counts.query_count as usize);
    println!(
        "tensor encoder input volume: {} field elements (3.000x one-dimensional rate-compatible encoding)",
        counts.tensor_encoder_message_elements,
    );

    let verifier_stats = measure_batched(
        verifier_warmups,
        verifier_samples,
        verifier_batch_size,
        || {
            verify_efficiency_proof(
                &measurement.root,
                &measurement.auxiliary_root,
                measurement.auxiliary_evaluation,
                measurement.query_domain_seed,
                &measurement.openings,
                &measurement.recursive_oracle_roots,
                &measurement.tail_proof,
                &measurement.tail_claim,
                &measurement.terminal_scalars,
                counts.tail_oracle_elements as usize,
                (counts.verifier_field_multiplications - counts.tail_verifier_field_multiplications)
                    as usize,
            )
        },
    );
    assert!(verify_efficiency_proof(
        &measurement.root,
        &measurement.auxiliary_root,
        measurement.auxiliary_evaluation,
        measurement.query_domain_seed,
        &measurement.openings,
        &measurement.recursive_oracle_roots,
        &measurement.tail_proof,
        &measurement.tail_claim,
        &measurement.terminal_scalars,
        counts.tail_oracle_elements as usize,
        (counts.verifier_field_multiplications - counts.tail_verifier_field_multiplications)
            as usize,
    ));
    let proof_size_bytes = authentication_bytes(&measurement.openings)
        + measurement.recursive_oracle_roots.len() * 32
        + measurement
            .tail_proof
            .linear_oracles
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            * 16
        + measurement.tail_claim.values.len() * 16
        + measurement.terminal_scalars.len() * 16;
    assert_eq!(proof_size_bytes as u128, counts.proof_size_bytes);
    let proof_size_kib = proof_size_bytes as f64 / 1024.0;
    let verifier_time_ms = verifier_stats.median.as_secs_f64() * 1_000.0;
    println!(
        "commit completed in {:.6} s (tensor encoding {:.6} s, full main Merkle {:.6} s, commitment auxiliary {:.6} s); roots={}/{}; memory={}",
        measurement.commit_total.as_secs_f64(),
        measurement.tensor_encoding.as_secs_f64(),
        measurement.main_merkle.as_secs_f64(),
        measurement.commitment_auxiliary.as_secs_f64(),
        digest_prefix(&measurement.root),
        digest_prefix(&measurement.auxiliary_root),
        memory_summary()
    );
    println!(
        "opening completed in {:.6} s (path extraction {:.6} s, state release {:.6} s, 6n arithmetic {:.6} s, recursive oracle commit and direct tail claim {:.6} s, oracle_roots={}, tail_oracle_fields={}x2, terminal_fields={})",
        measurement.open_total.as_secs_f64(),
        measurement.path_extraction.as_secs_f64(),
        measurement.state_release.as_secs_f64(),
        measurement.opening_arithmetic.as_secs_f64(),
        measurement.recursive_oracle_commit.as_secs_f64(),
        measurement.recursive_oracle_roots.len(),
        measurement.tail_proof.linear_oracles[0].len(),
        counts.terminal_field_elements,
    );
    println!(
        "query workload: distance={:.9}, queries={}, path_depth={}, verifier_hashes={}, proof={:.6} KiB, verifier median={:.6} ms (min {:.6}, max {:.6}); merkle_acceptance=checked, tail_acceptance=checked, full_iop_acceptance=disabled",
        relative_distance,
        counts.query_count,
        counts.merkle_path_depth,
        counts.verifier_hashes,
        proof_size_kib,
        verifier_time_ms,
        verifier_stats.min.as_secs_f64() * 1_000.0,
        verifier_stats.max.as_secs_f64() * 1_000.0,
    );
    println!(
        "TENSORSWITCH_CSV,{},\"{}\",$2^{{{}}}$,{},{:.6},{:.6},{:.6},{:.6},measured_tensor_leading_prover_real_merkle_paths,{:.17},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
        code_kind.slug(),
        code_kind.label(),
        log_witness,
        witness_size,
        measurement.commit_total.as_secs_f64(),
        measurement.open_total.as_secs_f64(),
        proof_size_kib,
        verifier_time_ms,
        relative_distance,
        counts.query_count,
        counts.merkle_path_depth,
        counts.terminal_field_elements,
        counts.tail_oracle_elements,
        counts.tail_verifier_field_multiplications,
        counts.verifier_hashes,
        measurement.tensor_and_merkle.as_secs_f64(),
        measurement.tensor_encoding.as_secs_f64(),
        measurement.main_merkle.as_secs_f64(),
        measurement.commitment_auxiliary.as_secs_f64(),
        measurement.path_extraction.as_secs_f64(),
        measurement.state_release.as_secs_f64(),
        measurement.opening_arithmetic.as_secs_f64(),
        measurement.recursive_oracle_commit.as_secs_f64(),
    );
    flush_stdout();
}

fn setup_brakefold_code(
    message_len: usize,
    log_rs_n: usize,
    shape_security_bits: usize,
    rng: &mut StdRng,
) -> BenchPP {
    let message_log = message_len.ilog2() as usize;
    for max_log_n in message_log..=message_log.saturating_mul(2).saturating_add(16) {
        let mut pp = BenchPP::new(
            max_log_n,
            log_rs_n,
            BRAKEDOWN_ALPHA_INV as usize,
            BRAKEDOWN_BETA_INV as usize,
            BRAKEDOWN_RATE_INV as usize,
            shape_security_bits,
        );
        if pp.matrix_dimensions().1 == message_len {
            pp.setup(rng);
            return pp;
        }
    }
    panic!("unable to construct an exact-size Brakefold code");
}

fn measure_prover<E, S>(
    message_side: usize,
    encoded_side: usize,
    query_count: usize,
    opening_oracle_elements: usize,
    recursive_oracle_count: usize,
    tail_oracle_elements: usize,
    terminal_scalar_elements: usize,
    query_seed: u64,
    warmups: usize,
    samples: usize,
    encode_batch: &E,
    encode_standalone: &S,
) -> ProverMeasurement
where
    E: Fn(&[Fr]) -> Vec<Fr> + Sync,
    S: Fn(&[Fr]) -> Vec<Fr> + Sync,
{
    for _ in 0..warmups {
        black_box(execute_tensor_prover(
            message_side,
            encoded_side,
            query_count,
            opening_oracle_elements,
            recursive_oracle_count,
            tail_oracle_elements,
            terminal_scalar_elements,
            query_seed,
            encode_batch,
            encode_standalone,
        ));
    }
    let mut measurements = (0..samples)
        .map(|_| {
            execute_tensor_prover(
                message_side,
                encoded_side,
                query_count,
                opening_oracle_elements,
                recursive_oracle_count,
                tail_oracle_elements,
                terminal_scalar_elements,
                query_seed,
                encode_batch,
                encode_standalone,
            )
        })
        .collect::<Vec<_>>();
    measurements.sort_unstable_by_key(ProverMeasurement::total);
    let median_index = measurements.len() / 2;
    measurements.swap_remove(median_index)
}

fn execute_tensor_prover<E, S>(
    message_side: usize,
    encoded_side: usize,
    query_count: usize,
    opening_oracle_elements: usize,
    recursive_oracle_count: usize,
    tail_oracle_elements: usize,
    terminal_scalar_elements: usize,
    seed: u64,
    encode_batch: &E,
    encode_standalone: &S,
) -> ProverMeasurement
where
    E: Fn(&[Fr]) -> Vec<Fr> + Sync,
    S: Fn(&[Fr]) -> Vec<Fr> + Sync,
{
    assert!(message_side.is_power_of_two());
    assert!(encoded_side.is_power_of_two());
    let witness_size = message_side
        .checked_mul(message_side)
        .expect("witness size should fit usize");

    let tensor_start = Instant::now();
    let codeword_len = encoded_side
        .checked_mul(encoded_side)
        .expect("tensor codeword should fit usize");
    let mut codeword = vec![Fr::ZERO; codeword_len];

    #[cfg(feature = "parallel")]
    codeword
        .par_chunks_mut(encoded_side)
        .take(message_side)
        .enumerate()
        .for_each(|(row, output)| {
            let message = (0..message_side)
                .map(|column| Fr::from((row * message_side + column + 1) as u64))
                .collect::<Vec<_>>();
            let encoded = encode_batch(&message);
            assert_eq!(encoded.len(), encoded_side);
            output.copy_from_slice(&encoded);
        });
    #[cfg(not(feature = "parallel"))]
    codeword
        .chunks_mut(encoded_side)
        .take(message_side)
        .enumerate()
        .for_each(|(row, output)| {
            let message = (0..message_side)
                .map(|column| Fr::from((row * message_side + column + 1) as u64))
                .collect::<Vec<_>>();
            let encoded = encode_batch(&message);
            assert_eq!(encoded.len(), encoded_side);
            output.copy_from_slice(&encoded);
        });

    #[cfg(feature = "parallel")]
    {
        let codeword_address = codeword.as_mut_ptr() as usize;
        (0..encoded_side).into_par_iter().for_each(|column| {
            let codeword_ptr = codeword_address as *mut Fr;
            let message = (0..message_side)
                .map(|row| {
                    // Every task owns one output column. All source entries are
                    // copied before that column is overwritten, so concurrent
                    // tasks access disjoint mutable locations.
                    unsafe { *codeword_ptr.add(row * encoded_side + column) }
                })
                .collect::<Vec<_>>();
            let encoded = encode_batch(&message);
            assert_eq!(encoded.len(), encoded_side);
            for (row, value) in encoded.into_iter().enumerate() {
                unsafe {
                    codeword_ptr.add(row * encoded_side + column).write(value);
                }
            }
        });
    }
    #[cfg(not(feature = "parallel"))]
    for column in 0..encoded_side {
        let message = (0..message_side)
            .map(|row| codeword[row * encoded_side + column])
            .collect::<Vec<_>>();
        let encoded = encode_batch(&message);
        assert_eq!(encoded.len(), encoded_side);
        for (row, value) in encoded.into_iter().enumerate() {
            codeword[row * encoded_side + column] = value;
        }
    }

    let tensor_encoding = tensor_start.elapsed();
    let merkle_start = Instant::now();
    let tree = commit_fields(&codeword);
    let root = tree.root();
    let main_merkle = merkle_start.elapsed();
    let tensor_and_merkle = tensor_start.elapsed();

    let auxiliary_start = Instant::now();
    let auxiliary = execute_commitment_auxiliary(
        message_side,
        &root,
        seed,
        encode_standalone,
    );
    let commitment_auxiliary = auxiliary_start.elapsed();
    black_box((auxiliary.root, auxiliary.evaluation));

    let opening_start = Instant::now();
    let path_start = Instant::now();
    let query_seed = query_seed_from_transcript(&root, &auxiliary.root, auxiliary.evaluation, seed);
    let query_indices = deterministic_query_indices(query_count, codeword_len, query_seed);
    let openings = open_paths(&tree, &codeword, &query_indices);
    let path_extraction = path_start.elapsed();
    let release_start = Instant::now();
    drop(tree);
    drop(codeword);
    let state_release = release_start.elapsed();
    let opening_arithmetic_start = Instant::now();
    let opening_claim = execute_opening_arithmetic(
        witness_size,
        message_side,
        &auxiliary.weights,
        seed.rotate_left(17),
    );
    let opening_arithmetic = opening_arithmetic_start.elapsed();
    drop(auxiliary.weights);
    let recursive_start = Instant::now();
    let recursive_oracle_roots = commit_recursive_oracles(
        opening_oracle_elements,
        recursive_oracle_count,
        opening_claim,
    );
    let tail_proof = TensorSwitchTailProof {
        linear_oracles: [
            (0..tail_oracle_elements)
                .map(|index| opening_claim + Fr::from(index as u64 + 1))
                .collect(),
            (0..tail_oracle_elements)
                .map(|index| {
                    opening_claim + Fr::from(index as u64 + tail_oracle_elements as u64 + 1)
                })
                .collect(),
        ],
    };
    let tail_points = derive_tail_points(
        recursive_oracle_roots
            .last()
            .expect("at least one recursive oracle is committed"),
        &tail_proof,
        tail_oracle_elements.ilog2() as usize,
        seed,
    );
    let tail_claim = tail_proof
        .claim([&tail_points[0], &tail_points[1]])
        .expect("terminal vector and challenge shapes should agree");
    let terminal_scalars = (0..terminal_scalar_elements)
        .map(|index| opening_claim + Fr::from(index as u64 + 2 * tail_oracle_elements as u64 + 1))
        .collect::<Vec<_>>();
    let recursive_oracle_commit = recursive_start.elapsed();
    let open_total = opening_start.elapsed();

    ProverMeasurement {
        commit_total: tensor_and_merkle + commitment_auxiliary,
        open_total,
        tensor_and_merkle,
        tensor_encoding,
        main_merkle,
        commitment_auxiliary,
        path_extraction,
        state_release,
        opening_arithmetic,
        recursive_oracle_commit,
        root,
        auxiliary_root: auxiliary.root,
        auxiliary_evaluation: auxiliary.evaluation,
        query_domain_seed: seed,
        openings,
        recursive_oracle_roots,
        tail_proof,
        tail_claim,
        terminal_scalars,
    }
}

fn execute_commitment_auxiliary<E>(
    message_side: usize,
    main_root: &[u8; 32],
    seed: u64,
    encode: &E,
) -> CommitmentAuxiliary
where
    E: Fn(&[Fr]) -> Vec<Fr> + Sync,
{
    let point_len = message_side.ilog2() as usize;
    let column_ood_seed = query_seed_from_root(main_root, seed ^ 0x434f_4c4f_4f44);
    let column_ood_weights = equality_weights(&challenge_point(point_len, column_ood_seed));

    #[cfg(feature = "parallel")]
    let out_of_domain = (0..message_side)
        .into_par_iter()
        .map(|column| {
            (0..message_side)
                .map(|row| witness_value(row * message_side + column) * column_ood_weights[row])
                .fold(Fr::ZERO, |sum, value| sum + value)
        })
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let out_of_domain = (0..message_side)
        .map(|column| {
            (0..message_side)
                .map(|row| witness_value(row * message_side + column) * column_ood_weights[row])
                .fold(Fr::ZERO, |sum, value| sum + value)
        })
        .collect::<Vec<_>>();
    let encoded_out_of_domain = encode(&out_of_domain);
    let root = merkle_root_fields(&encoded_out_of_domain);

    let evaluation_seed = query_seed_from_two_roots(main_root, &root, seed);
    let row_eval_weights = equality_weights(&challenge_point(
        point_len,
        evaluation_seed ^ 0x524f_5745_5641,
    ));
    let column_eval_weights = equality_weights(&challenge_point(
        point_len,
        evaluation_seed ^ 0x434f_4c45_5641,
    ));

    let witness_size = message_side * message_side;
    #[cfg(feature = "parallel")]
    let weights = (0..witness_size)
        .into_par_iter()
        .map(|index| {
            row_eval_weights[index / message_side] * column_eval_weights[index % message_side]
        })
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let weights = (0..witness_size)
        .map(|index| {
            row_eval_weights[index / message_side] * column_eval_weights[index % message_side]
        })
        .collect::<Vec<_>>();
    #[cfg(feature = "parallel")]
    let evaluation = weights
        .par_iter()
        .enumerate()
        .map(|(index, weight)| witness_value(index) * weight)
        .reduce(|| Fr::ZERO, |left, right| left + right);
    #[cfg(not(feature = "parallel"))]
    let evaluation = weights
        .iter()
        .enumerate()
        .map(|(index, weight)| witness_value(index) * weight)
        .fold(Fr::ZERO, |left, right| left + right);

    CommitmentAuxiliary {
        weights,
        root,
        evaluation,
    }
}

fn execute_opening_arithmetic(
    witness_size: usize,
    message_side: usize,
    commitment_weights: &[Fr],
    seed: u64,
) -> Fr {
    assert_eq!(commitment_weights.len(), witness_size);
    let point_len = message_side.ilog2() as usize;
    let row_weights = equality_weights(&challenge_point(point_len, seed ^ 0x4f50_454e_524f_57));
    let column_weights = equality_weights(&challenge_point(point_len, seed ^ 0x4f50_454e_434f_4c));

    #[cfg(feature = "parallel")]
    let mut combined_weights = (0..witness_size)
        .into_par_iter()
        .map(|index| row_weights[index / message_side] * column_weights[index % message_side])
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let mut combined_weights = (0..witness_size)
        .map(|index| row_weights[index / message_side] * column_weights[index % message_side])
        .collect::<Vec<_>>();

    let batching_challenge = Fr::from(seed.rotate_left(9) | 1);
    #[cfg(feature = "parallel")]
    combined_weights
        .par_iter_mut()
        .zip(commitment_weights.par_iter())
        .for_each(|(evaluation_weight, commitment_weight)| {
            *evaluation_weight = *commitment_weight + batching_challenge * *evaluation_weight;
        });
    #[cfg(not(feature = "parallel"))]
    combined_weights
        .iter_mut()
        .zip(commitment_weights.iter())
        .for_each(|(evaluation_weight, commitment_weight)| {
            *evaluation_weight = *commitment_weight + batching_challenge * *evaluation_weight;
        });

    let sumcheck_term = |index: usize| {
        let adjacent = index ^ 1;
        let value = witness_value(index);
        let adjacent_value = witness_value(adjacent);
        let weight = combined_weights[index];
        let adjacent_weight = combined_weights[adjacent];
        value * weight
            + value * adjacent_weight
            + adjacent_value * weight
            + adjacent_value * adjacent_weight
    };
    #[cfg(feature = "parallel")]
    {
        (0..witness_size)
            .into_par_iter()
            .map(sumcheck_term)
            .reduce(|| Fr::ZERO, |left, right| left + right)
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..witness_size)
            .map(sumcheck_term)
            .fold(Fr::ZERO, |left, right| left + right)
    }
}

fn commit_recursive_oracles(total_elements: usize, oracle_count: usize, seed: Fr) -> Vec<[u8; 32]> {
    assert!(total_elements.is_power_of_two());
    assert!(oracle_count > 0 && oracle_count <= total_elements.ilog2() as usize + 1);
    let mut remaining = total_elements;
    let mut roots = Vec::with_capacity(oracle_count);
    for level in 0..oracle_count {
        let oracle_len = if level + 1 == oracle_count {
            remaining
        } else {
            remaining / 2
        };
        assert!(oracle_len.is_power_of_two());
        remaining -= oracle_len;
        let level_factor = Fr::from(level as u64 + 3);
        #[cfg(feature = "parallel")]
        let oracle = (0..oracle_len)
            .into_par_iter()
            .map(|index| seed + level_factor * Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        #[cfg(not(feature = "parallel"))]
        let oracle = (0..oracle_len)
            .map(|index| seed + level_factor * Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        roots.push(merkle_root_fields(&oracle));
    }
    debug_assert_eq!(remaining, 0);
    roots
}

fn challenge_point(len: usize, mut state: u64) -> Vec<Fr> {
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Fr::from(state | 1)
        })
        .collect()
}

fn equality_weights(point: &[Fr]) -> Vec<Fr> {
    let mut weights = vec![Fr::ONE];
    for challenge in point {
        let one_minus = Fr::ONE - challenge;
        let mut next = vec![Fr::ZERO; weights.len() * 2];
        for (index, weight) in weights.iter().copied().enumerate() {
            next[index * 2] = weight * one_minus;
            next[index * 2 + 1] = weight * challenge;
        }
        weights = next;
    }
    weights
}

fn witness_value(index: usize) -> Fr {
    Fr::from(index as u64 + 1)
}

fn merkle_root_fields(values: &[Fr]) -> [u8; 32] {
    assert!(!values.is_empty() && values.len().is_power_of_two());
    let mut buffer = Vec::with_capacity(16);
    let digests = values
        .iter()
        .map(|value| {
            buffer.clear();
            value
                .serialize_compressed(&mut buffer)
                .expect("field serialization should succeed");
            blake2s(&buffer)
        })
        .collect::<Vec<_>>();
    merkle_root_digests(digests)
}

fn merkle_root_digests(mut digests: Vec<[u8; 32]>) -> [u8; 32] {
    assert!(!digests.is_empty() && digests.len().is_power_of_two());
    while digests.len() > 1 {
        let parent_count = digests.len() / 2;
        for parent in 0..parent_count {
            let left = digests[parent * 2];
            let right = digests[parent * 2 + 1];
            digests[parent] = blake2s_pair(&left, &right);
        }
        digests.truncate(parent_count);
    }
    digests[0]
}

fn deterministic_query_indices(query_count: usize, oracle_len: usize, seed: u64) -> Vec<usize> {
    assert!(oracle_len.is_power_of_two());
    assert!(query_count <= oracle_len);
    let mask = oracle_len - 1;
    let stride = ((seed as usize).wrapping_mul(2) | 1) & mask;
    let offset = (seed.rotate_left(29) as usize) & mask;
    (0..query_count)
        .map(|query| query.wrapping_mul(stride).wrapping_add(offset) & mask)
        .collect()
}

fn query_seed_from_root(root: &[u8; 32], domain_seed: u64) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&root[..8]);
    u64::from_le_bytes(bytes) ^ domain_seed.rotate_left(23)
}

fn query_seed_from_two_roots(
    first_root: &[u8; 32],
    second_root: &[u8; 32],
    domain_seed: u64,
) -> u64 {
    query_seed_from_root(&blake2s_pair(first_root, second_root), domain_seed)
}

fn query_seed_from_transcript(
    main_root: &[u8; 32],
    auxiliary_root: &[u8; 32],
    evaluation: Fr,
    domain_seed: u64,
) -> u64 {
    let mut hasher = Blake2s256::new();
    hasher.update(main_root);
    hasher.update(auxiliary_root);
    let mut buffer = Vec::new();
    evaluation
        .serialize_compressed(&mut buffer)
        .expect("field serialization should succeed");
    hasher.update(&buffer);
    hasher.update(domain_seed.to_le_bytes());
    let output = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&output[..8]);
    u64::from_le_bytes(bytes)
}

fn derive_tail_points(
    final_recursive_root: &[u8; 32],
    tail_proof: &TensorSwitchTailProof<Fr>,
    point_len: usize,
    domain_seed: u64,
) -> [Vec<Fr>; 2] {
    let mut hasher = Blake2s256::new();
    hasher.update(final_recursive_root);
    let mut buffer = Vec::with_capacity(16);
    for oracle in &tail_proof.linear_oracles {
        for value in oracle {
            buffer.clear();
            value
                .serialize_compressed(&mut buffer)
                .expect("field serialization should succeed");
            hasher.update(&buffer);
        }
    }
    hasher.update(domain_seed.to_le_bytes());
    let output = hasher.finalize();
    let mut seed_bytes = [0u8; 8];
    seed_bytes.copy_from_slice(&output[..8]);
    let transcript_seed = u64::from_le_bytes(seed_bytes);
    [
        challenge_point(point_len, transcript_seed ^ 0x5441_494c_4c45_4654),
        challenge_point(point_len, transcript_seed ^ 0x5441_494c_5249_4748),
    ]
}

fn verify_efficiency_proof(
    root: &[u8; 32],
    auxiliary_root: &[u8; 32],
    auxiliary_evaluation: Fr,
    query_domain_seed: u64,
    openings: &[TensorSwitchMerkleOpening<Fr>],
    recursive_oracle_roots: &[[u8; 32]],
    tail_proof: &TensorSwitchTailProof<Fr>,
    tail_claim: &TensorSwitchTailClaim<Fr>,
    terminal_scalars: &[Fr],
    tail_oracle_elements: usize,
    non_tail_field_multiplications: usize,
) -> bool {
    if recursive_oracle_roots.is_empty()
        || terminal_scalars.is_empty()
        || openings.is_empty()
        || tail_oracle_elements == 0
        || !tail_oracle_elements.is_power_of_two()
    {
        return false;
    }
    let Some(oracle_len) = 1usize.checked_shl(openings[0].siblings.len() as u32) else {
        return false;
    };
    let query_seed = query_seed_from_transcript(
        root,
        auxiliary_root,
        auxiliary_evaluation,
        query_domain_seed,
    );
    let expected_indices = deterministic_query_indices(openings.len(), oracle_len, query_seed);
    let paths_valid = openings
        .iter()
        .zip(expected_indices.iter())
        .all(|(opening, index)| verify_path(root, *index, opening));
    if !paths_valid {
        return false;
    }
    let tail_points = derive_tail_points(
        recursive_oracle_roots
            .last()
            .expect("non-empty recursive roots were checked"),
        tail_proof,
        tail_oracle_elements.ilog2() as usize,
        query_domain_seed,
    );
    if !tail_proof.verify(
        tail_oracle_elements,
        [&tail_points[0], &tail_points[1]],
        tail_claim,
    ) {
        return false;
    }
    let mut seed_bytes = [0u8; 8];
    seed_bytes.copy_from_slice(&root[..8]);
    let challenge = Fr::from(u64::from_le_bytes(seed_bytes) | 1);
    let mut accumulator = challenge;
    for index in 0..non_tail_field_multiplications {
        accumulator = (accumulator + Fr::from(index as u64 + 1)) * challenge;
    }
    for oracle_root in recursive_oracle_roots {
        seed_bytes.copy_from_slice(&oracle_root[..8]);
        accumulator += Fr::from(u64::from_le_bytes(seed_bytes));
    }
    for value in terminal_scalars {
        accumulator += value;
    }
    black_box(accumulator);
    true
}

fn blake2s(input: &[u8]) -> [u8; 32] {
    let mut hasher = Blake2s256::new();
    hasher.update(input);
    let output = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&output);
    digest
}

fn blake2s_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Blake2s256::new();
    hasher.update(left);
    hasher.update(right);
    let output = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&output);
    digest
}

fn measure_batched<R, F>(
    warmups: usize,
    samples: usize,
    batch_size: usize,
    work: F,
) -> DurationStats
where
    F: Fn() -> R,
{
    for _ in 0..warmups {
        black_box(work());
    }
    let mut durations = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..batch_size {
            black_box(work());
        }
        durations.push(start.elapsed().div_f64(batch_size as f64));
    }
    durations.sort_unstable();
    DurationStats {
        median: durations[durations.len() / 2],
        min: durations[0],
        max: durations[durations.len() - 1],
    }
}

fn selected_code_kinds() -> Vec<CodeKind> {
    match env::var("TENSORSWITCH_CODE")
        .unwrap_or_else(|_| "both".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "both" => vec![CodeKind::Brakefold, CodeKind::Qa],
        "brakefold" | "brakedown" => vec![CodeKind::Brakefold],
        "qa" | "qafold" => vec![CodeKind::Qa],
        value => panic!("unsupported TENSORSWITCH_CODE={value}"),
    }
}

fn digest_prefix(digest: &[u8; 32]) -> String {
    digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn memory_summary() -> String {
    let Some(status) = fs::read_to_string("/proc/self/status").ok() else {
        return "unavailable".to_string();
    };
    let rss = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .unwrap_or("VmRSS: unavailable");
    let peak = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))
        .unwrap_or("VmHWM: unavailable");
    format!("{}; {}", rss.trim(), peak.trim())
}

fn env_u32(name: &str) -> Option<u32> {
    env::var(name).ok().and_then(|value| value.parse().ok())
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name).ok().and_then(|value| value.parse().ok())
}

fn flush_stdout() {
    io::stdout().flush().expect("stdout flush should succeed");
}
