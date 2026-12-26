use std::{
    borrow::Borrow,
    env, fs,
    marker::PhantomData,
    time::{Duration, Instant},
};

use ark_crypto_primitives::{
    crh::{CRHScheme, TwoToOneCRHScheme},
    merkle_tree::{Config, IdentityDigestConverter, Path},
};
use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    PrimeField,
};
use ark_serialize::{CanonicalSerialize, Compress};
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use blake2::Blake2s256;
use brakefold::quasar::{
    ParallelSumcheckProof, QuasarBatchOpening, QuasarBatchRowQuery, QuasarCommitment, QuasarConfig,
    QuasarPC, QuasarProof,
};
use digest::Digest;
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

    /// Initializes the stateless leaf hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Returns the prehashed leaf bytes unchanged.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        Ok(input.borrow().clone())
    }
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

    /// Initializes the stateless field-vector hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Hashes canonical field encodings with the selected digest.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = D::new();
        let mut bytes = Vec::new();
        for value in input.borrow() {
            bytes.clear();
            value
                .serialize_compressed(&mut bytes)
                .expect("field serialization into Vec should succeed");
            hasher.update(&bytes);
        }
        Ok(hasher.finalize().to_vec())
    }
}

struct Blake2sHasher;

impl CRHScheme for Blake2sHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    /// Initializes the stateless inner-node hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Hashes one byte vector with Blake2s.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = Blake2s256::new();
        hasher.update(input.borrow());
        Ok(hasher.finalize().to_vec())
    }
}

impl TwoToOneCRHScheme for Blake2sHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    /// Initializes the stateless two-to-one hasher.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Hashes two child digests with Blake2s.
    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        left: T,
        right: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = Blake2s256::new();
        hasher.update(left.borrow());
        hasher.update(right.borrow());
        Ok(hasher.finalize().to_vec())
    }

    /// Compresses two child digests into their parent digest.
    fn compress<T: Borrow<Self::Output>>(
        parameters: &Self::Parameters,
        left: T,
        right: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        <Self as TwoToOneCRHScheme>::evaluate(parameters, left.borrow(), right.borrow())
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

type ColHasher = FieldToBytesHasher<Fr, Blake2s256>;
type BenchPC = QuasarPC<Fr, MerkleTreeParams, ColHasher>;

fn main() {
    let cli_log_max = env::args().nth(1).and_then(|value| value.parse().ok());
    let log_min = env_usize("LOG_MIN_SIZE").unwrap_or(20);
    let log_max = env_usize("LOG_MAX_SIZE").or(cli_log_max).unwrap_or(log_min);
    let log_step = env_usize("LOG_STEP").unwrap_or(2);
    let n_rows = env_usize("QUASAR_ROWS").unwrap_or(256);
    let qa_index = env_usize("QUASAR_INDEX").unwrap_or(2);
    let security_bits = env_usize("QUASAR_SECURITY_BITS").unwrap_or(100);
    let basefold_queries = env_usize("QUASAR_BASEFOLD_QUERIES").unwrap_or(249);
    let verify_warmups = env_usize("QUASAR_VERIFY_WARMUPS").unwrap_or(1);
    let verify_samples = env_usize("QUASAR_VERIFY_SAMPLES").unwrap_or(5);
    let verify_batch_size = env_usize("QUASAR_VERIFY_BATCH_SIZE").unwrap_or(1);
    assert!(log_max >= log_min);
    assert!(log_step > 0);
    assert!(verify_samples > 0);
    assert!(verify_batch_size > 0);

    println!(
        "Quasar benchmark: threads={}, sizes=2^{}..2^{}, step={}, rows={}, QA index={}, security_bits={}, BaseFold queries={}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string()),
        log_min,
        log_max,
        log_step,
        n_rows,
        qa_index,
        security_bits,
        basefold_queries,
    );

    for log_witness in (log_min..=log_max).step_by(log_step) {
        run_one(
            log_witness,
            n_rows,
            qa_index,
            security_bits,
            basefold_queries,
            verify_warmups,
            verify_samples,
            verify_batch_size,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    log_witness: usize,
    n_rows: usize,
    qa_index: usize,
    security_bits: usize,
    basefold_queries: usize,
    verify_warmups: usize,
    verify_samples: usize,
    verify_batch_size: usize,
) {
    let witness_len = 1usize
        .checked_shl(log_witness as u32)
        .expect("witness size overflows usize");
    let config = QuasarConfig::new(
        witness_len,
        n_rows,
        qa_index,
        security_bits,
        basefold_queries,
    )
    .expect("invalid Quasar benchmark parameters");
    let pc = BenchPC::new(config.clone());
    let mut rng = StdRng::seed_from_u64(0x5155_4153_4152_0000 ^ log_witness as u64);

    let setup_start = Instant::now();
    let (pp, vk, setup) = pc.setup(&mut rng).expect("Quasar setup failed");
    let setup_time = setup_start.elapsed();

    #[cfg(feature = "parallel")]
    let witness = (0..witness_len)
        .into_par_iter()
        .map(|index| Fr::from(index as u64 + 1))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let witness = (0..witness_len)
        .map(|index| Fr::from(index as u64 + 1))
        .collect::<Vec<_>>();
    let point = (0..log_witness)
        .map(|index| Fr::from(2 * index as u64 + 3))
        .collect::<Vec<_>>();
    let value = evaluate_row_major_mle(&witness, n_rows, config.n_cols(), &point);

    let commit_start = Instant::now();
    let (commitment, state) = pc
        .commit_owned(&pp, witness)
        .expect("Quasar commitment failed");
    let commit_time = commit_start.elapsed();

    let open_start = Instant::now();
    let proof = pc
        .open(&pp, &setup, &commitment, &point, value, state)
        .expect("Quasar opening failed");
    let open_time = open_start.elapsed();
    assert!(pc
        .verify(&vk, &commitment, &point, value, &proof)
        .expect("Quasar verification failed"));
    let verifier_time = benchmark_verifier(
        &pc,
        &vk,
        &commitment,
        &point,
        value,
        &proof,
        verify_warmups,
        verify_samples,
        verify_batch_size,
    );
    let proof_bytes = proof_size(&proof);
    let commitment_bytes = serialized_size(&commitment.root);
    let peak_mib = peak_memory_mib().unwrap_or(f64::NAN);

    println!();
    println!("Quasar experiment for 2^{log_witness}");
    println!("matrix shape: {} x {}", n_rows, config.n_cols());
    println!("QA encoded columns: {}", commitment.encoded_cols);
    println!(
        "QA relative distance: {:.12}",
        vk.distance_bound.relative_distance
    );
    println!("QA column queries: {}", vk.num_queries);
    println!("BaseFold queries: {}", vk.basefold.num_verifier_queries);
    println!("setup time: {}", format_duration(setup_time));
    println!("commit time: {}", format_duration(commit_time));
    println!("open time: {}", format_duration(open_time));
    println!("commitment size: {commitment_bytes} bytes");
    println!("proof size: {proof_bytes} bytes");
    println!("median verifier time: {}", format_duration(verifier_time));
    println!("peak memory: {peak_mib:.2} MiB");
    println!(
        "QUASAR_CSV,$2^{{{log_witness}}}$,{witness_len},{:.9},{:.9},{:.6},{:.6},measured_end_to_end,{:.12},{},{},{},{},{},{:.6},{:.2},mersenne127,{},{},{},{},{},{}",
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_bytes as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1000.0,
        vk.distance_bound.relative_distance,
        vk.num_queries,
        n_rows,
        config.n_cols(),
        commitment.encoded_cols,
        vk.basefold.num_verifier_queries,
        setup_time.as_secs_f64(),
        peak_mib,
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string()),
        security_bits,
        qa_index,
        verify_warmups,
        verify_samples,
        verify_batch_size,
    );
}

#[allow(clippy::too_many_arguments)]
fn benchmark_verifier(
    pc: &BenchPC,
    vk: &brakefold::quasar::QuasarVerifierParameters<Fr, ColHasher>,
    commitment: &QuasarCommitment<MerkleTreeParams>,
    point: &[Fr],
    value: Fr,
    proof: &QuasarProof<Fr, MerkleTreeParams, ColHasher>,
    warmups: usize,
    samples: usize,
    batch_size: usize,
) -> Duration {
    for _ in 0..warmups {
        assert!(pc
            .verify(vk, commitment, point, value, proof)
            .expect("Quasar verification failed"));
    }
    let mut measurements = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..batch_size {
            assert!(pc
                .verify(vk, commitment, point, value, proof)
                .expect("Quasar verification failed"));
        }
        measurements.push(start.elapsed().as_secs_f64() / batch_size as f64);
    }
    measurements.sort_by(f64::total_cmp);
    Duration::from_secs_f64(measurements[measurements.len() / 2])
}

fn evaluate_row_major_mle(witness: &[Fr], n_rows: usize, n_cols: usize, point: &[Fr]) -> Fr {
    let row_log = n_rows.ilog2() as usize;
    assert_eq!(point.len(), row_log + n_cols.ilog2() as usize);
    let row_weights = equality_weights(&point[..row_log]);
    let column_weights = equality_weights(&point[row_log..]);
    #[cfg(feature = "parallel")]
    {
        witness
            .par_chunks_exact(n_cols)
            .zip(row_weights.par_iter())
            .map(|(row, row_weight)| {
                row.iter()
                    .zip(column_weights.iter())
                    .map(|(value, column_weight)| *value * row_weight * column_weight)
                    .sum::<Fr>()
            })
            .sum()
    }
    #[cfg(not(feature = "parallel"))]
    {
        witness
            .chunks_exact(n_cols)
            .zip(row_weights.iter())
            .map(|(row, row_weight)| {
                row.iter()
                    .zip(column_weights.iter())
                    .map(|(value, column_weight)| *value * row_weight * column_weight)
                    .sum::<Fr>()
            })
            .sum()
    }
}

fn equality_weights<F: PrimeField>(point: &[F]) -> Vec<F> {
    let mut weights = vec![F::one()];
    for challenge in point {
        let previous_len = weights.len();
        weights.resize(previous_len << 1, F::zero());
        for index in 0..previous_len {
            let value = weights[index];
            weights[index] = value * (F::one() - challenge);
            weights[index + previous_len] = value * challenge;
        }
    }
    weights
}

fn proof_size<F, C, H>(proof: &QuasarProof<F, C, H>) -> usize
where
    F: PrimeField + CanonicalSerialize,
    C: Config,
    Path<C>: CanonicalSerialize,
    H: CRHScheme,
    H::Output: CanonicalSerialize + ark_serialize::CanonicalDeserialize,
{
    serialized_size(&proof.u_commitments)
        + serialized_size(&proof.q_commitments)
        + 8
        + proof
            .column_queries
            .iter()
            .map(|query| serialized_size(&query.column) + serialized_size(&query.path))
            .sum::<usize>()
        + parallel_sumcheck_size(&proof.selector_sumcheck)
        + serialized_size(&proof.u_at_selector)
        + serialized_size(&proof.q_at_selector)
        + serialized_size(&proof.u_at_gamma)
        + serialized_size(&proof.q_at_gamma)
        + parallel_sumcheck_size(&proof.encoding_sumcheck)
        + serialized_size(&proof.alpha_at_e2)
        + parallel_sumcheck_size(&proof.input_sumcheck)
        + serialized_size(&proof.u1_at_e3)
        + serialized_size(&proof.q1_at_e3)
        + batch_opening_size(&proof.batch_opening)
}

fn parallel_sumcheck_size<F: PrimeField + CanonicalSerialize>(
    proof: &ParallelSumcheckProof<F>,
) -> usize {
    serialized_size(&proof.first_rounds) + serialized_size(&proof.second_rounds)
}

fn batch_opening_size<F, H>(proof: &QuasarBatchOpening<F, H>) -> usize
where
    F: PrimeField + CanonicalSerialize,
    H: CRHScheme,
    H::Output: CanonicalSerialize + ark_serialize::CanonicalDeserialize,
{
    serialized_size(&proof.sumcheck_rounds)
        + serialized_size(&proof.terminal_evals)
        + serialized_size(&proof.virtual_commitment)
        + 8
        + proof
            .row_queries
            .iter()
            .map(batch_row_query_size)
            .sum::<usize>()
        + serialized_size(&proof.basefold_proof)
}

fn batch_row_query_size<F, H>(query: &QuasarBatchRowQuery<F, H>) -> usize
where
    F: PrimeField + CanonicalSerialize,
    H: CRHScheme,
    H::Output: CanonicalSerialize + ark_serialize::CanonicalDeserialize,
{
    serialized_size(&query.virtual_pair.0)
        + serialized_size(&query.virtual_pair.1)
        + serialized_size(&query.virtual_path)
        + serialized_size(&query.source_pairs)
        + serialized_size(&query.source_paths)
}

fn serialized_size<T: CanonicalSerialize>(item: &T) -> usize {
    item.serialized_size(Compress::Yes)
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
}

fn peak_memory_mib() -> Option<f64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse::<f64>().ok())
        .map(|kib| kib / 1024.0)
}

fn format_duration(duration: Duration) -> String {
    format!("{:.6} s", duration.as_secs_f64())
}
