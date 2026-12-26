use std::{
    borrow::Borrow,
    env, fs,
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
    PrimeField,
};
use ark_serialize::{CanonicalSerialize, Compress};
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use blake2::Blake2s256;
use brakefold::qafold_pc::{QaFoldDecideProof, QaFoldOpeningProof, QaFoldPC};
use digest::Digest;
use fsproof::helper_trans::{TransElem, Transcript};
use mat::{utils::linear, xi};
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
        let mut hasher = Blake2s256::new();
        hasher.update(input.borrow());
        Ok(hasher.finalize().to_vec())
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
        left: T,
        right: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut hasher = Blake2s256::new();
        hasher.update(left.borrow());
        hasher.update(right.borrow());
        Ok(hasher.finalize().to_vec())
    }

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

type BenchPC = QaFoldPC<Fr, MerkleTreeParams, FieldToBytesHasher<Fr, Blake2s256>>;

fn main() {
    let cli_log_max = env::args().nth(1).and_then(|value| value.parse().ok());
    let log_min = env_usize("LOG_MIN_SIZE").unwrap_or(20);
    let log_max = env_usize("LOG_MAX_SIZE").or(cli_log_max).unwrap_or(log_min);
    let log_step = env_usize("LOG_STEP").unwrap_or(2);
    let n_cols = env_usize("QAFOLD_COLUMNS").unwrap_or(32);
    let verify_warmups = env_usize("QAFOLD_VERIFY_WARMUPS").unwrap_or(256);
    let verify_samples = env_usize("QAFOLD_VERIFY_SAMPLES").unwrap_or(21);
    let verify_batch_size = env_usize("QAFOLD_VERIFY_BATCH_SIZE").unwrap_or(16);
    assert!(log_max >= log_min);
    assert!(log_step > 0);
    assert!(verify_samples > 0);
    assert!(verify_batch_size > 0);

    println!(
        "QAFold benchmark: threads={}, sizes=2^{}..2^{}, step={}, columns={}, verify_warmups={}, verify_samples={}, verify_batch_size={}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string()),
        log_min,
        log_max,
        log_step,
        n_cols,
        verify_warmups,
        verify_samples,
        verify_batch_size
    );
    flush_stdout();

    for log_witness in (log_min..=log_max).step_by(log_step) {
        run_one(
            log_witness,
            n_cols,
            verify_warmups,
            verify_samples,
            verify_batch_size,
        );
    }
}

fn run_one(
    log_witness: usize,
    n_cols: usize,
    verify_warmups: usize,
    verify_samples: usize,
    verify_batch_size: usize,
) {
    let n_witness = 1usize
        .checked_shl(log_witness as u32)
        .expect("witness size overflows");
    let pc = BenchPC::new(n_witness, n_cols, 2, 100).unwrap();
    let mut rng = StdRng::seed_from_u64(0x5141_464f_4c44);

    println!();
    println!("QAFold run starting: witness=2^{log_witness}");
    let setup_start = Instant::now();
    let (pp, setup_commitments) = pc.setup(&mut rng).unwrap();
    let setup_time = setup_start.elapsed();
    let level_summary = (0..pp.sequence.levels())
        .map(|level| {
            let code = pp.sequence.code(level).unwrap();
            let queries = pp
                .sequence
                .num_queries(level, pp.security_bits, code.codeword_len().unwrap())
                .unwrap();
            format!(
                "level={level}:k={},n={},index={},rate=1/{},rf={},queries={queries}",
                code.message_len(),
                code.codeword_len().unwrap(),
                code.index(),
                code.index(),
                pp.sequence.rf_layers()
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    println!(
        "setup completed in {:.6} s; {level_summary}",
        setup_time.as_secs_f64()
    );
    flush_stdout();

    let n_rows = n_witness / n_cols;
    let mut witness = Vec::with_capacity(
        n_witness
            .checked_mul(2)
            .expect("QA codeword capacity overflows"),
    );
    witness.resize(n_witness, Fr::from(0u64));
    #[cfg(feature = "parallel")]
    witness
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, value)| *value = Fr::from(index as u64 + 1));
    #[cfg(not(feature = "parallel"))]
    witness
        .iter_mut()
        .enumerate()
        .for_each(|(index, value)| *value = Fr::from(index as u64 + 1));

    let point = (0..log_witness)
        .map(|index| Fr::from((2 * index + 3) as u64))
        .collect::<Vec<_>>();
    let col_log = n_cols.ilog2() as usize;
    let col_weights = xi::xi_from_challenges(&point[..col_log]);
    let row_weights = xi::xi_from_challenges(&point[col_log..]);
    let folded = column_major_col_mul(&witness, n_rows, n_cols, &col_weights);
    let claimed_value = linear::inner_product_slice(&row_weights, &folded);
    drop(folded);

    let commit_start = Instant::now();
    let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
    let commit_time = commit_start.elapsed();
    println!(
        "commit completed in {:.6} s; memory={}",
        commit_time.as_secs_f64(),
        memory_summary()
    );
    flush_stdout();

    let opening_prover_start = Instant::now();
    let proof = pc.open(&pp, &commitment, &point, cache).unwrap();
    let opening_prover_time = opening_prover_start.elapsed();
    let decide_prover_start = Instant::now();
    let decide_proof = pc.prove_decide(&pp, &setup_commitments, &proof).unwrap();
    let decide_prover_time = decide_prover_start.elapsed();
    let prover_time = opening_prover_time + decide_prover_time;
    let opening_proof_size = qafold_proof_size(&proof);
    let decide_proof_size = qafold_decide_proof_size(&decide_proof);
    let proof_size = opening_proof_size + decide_proof_size;
    let round_queries = proof
        .reduction
        .rounds
        .iter()
        .map(|round| round.queried_rows.len())
        .collect::<Vec<_>>();
    println!(
        "proof completed in {:.6} s (opening {:.6} s, Decide {:.6} s); proof={} B (opening {} B, Decide {} B); round_queries={round_queries:?}; memory={}",
        prover_time.as_secs_f64(),
        opening_prover_time.as_secs_f64(),
        decide_prover_time.as_secs_f64(),
        proof_size,
        opening_proof_size,
        decide_proof_size,
        memory_summary()
    );
    flush_stdout();

    for _ in 0..verify_warmups {
        let warmup_reduction = pc
            .verify(&pp, &commitment, &point, claimed_value, &proof)
            .unwrap();
        let warmup_ok = warmup_reduction.ok
            && pc
                .verify_decide(&pp, &setup_commitments, &warmup_reduction, &decide_proof)
                .unwrap();
        assert!(warmup_ok);
    }

    let mut full_ok = true;
    let mut opening_verifier_total = Duration::ZERO;
    let mut decide_verifier_total = Duration::ZERO;
    let mut opening_verifier_samples = Vec::with_capacity(verify_samples);
    let mut decide_verifier_samples = Vec::with_capacity(verify_samples);
    for _ in 0..verify_samples {
        let mut opening_batch_total = Duration::ZERO;
        let mut decide_batch_total = Duration::ZERO;
        for _ in 0..verify_batch_size {
            let opening_start = Instant::now();
            let reduction = pc
                .verify(&pp, &commitment, &point, claimed_value, &proof)
                .unwrap();
            opening_batch_total += opening_start.elapsed();
            let decide_start = Instant::now();
            let decide_ok = pc
                .verify_decide(&pp, &setup_commitments, &reduction, &decide_proof)
                .unwrap();
            decide_batch_total += decide_start.elapsed();
            full_ok &= reduction.ok && decide_ok;
        }
        let opening_batch_mean = opening_batch_total / verify_batch_size as u32;
        let decide_batch_mean = decide_batch_total / verify_batch_size as u32;
        opening_verifier_total += opening_batch_mean;
        decide_verifier_total += decide_batch_mean;
        opening_verifier_samples.push(opening_batch_mean);
        decide_verifier_samples.push(decide_batch_mean);
    }
    let opening_verifier_mean = opening_verifier_total / verify_samples as u32;
    let decide_verifier_mean = decide_verifier_total / verify_samples as u32;
    let opening_stats = duration_stats(&opening_verifier_samples);
    let decide_stats = duration_stats(&decide_verifier_samples);
    let opening_verifier_time = opening_stats.median;
    let decide_verifier_time = decide_stats.median;
    let verifier_time = opening_verifier_time + decide_verifier_time;
    println!(
        "full verification completed in {:.6} s median over {} batches of {} runs (opening {:.6} s, Decide {:.6} s); mean={:.6} s; result={full_ok}",
        verifier_time.as_secs_f64(),
        verify_samples,
        verify_batch_size,
        opening_verifier_time.as_secs_f64(),
        decide_verifier_time.as_secs_f64(),
        (opening_verifier_mean + decide_verifier_mean).as_secs_f64(),
    );
    println!(
        "verifier sample distribution: opening median={:.6} s p95={:.6} s min={:.6} s max={:.6} s; Decide median={:.6} s p95={:.6} s min={:.6} s max={:.6} s",
        opening_stats.median.as_secs_f64(),
        opening_stats.p95.as_secs_f64(),
        opening_stats.min.as_secs_f64(),
        opening_stats.max.as_secs_f64(),
        decide_stats.median.as_secs_f64(),
        decide_stats.p95.as_secs_f64(),
        decide_stats.min.as_secs_f64(),
        decide_stats.max.as_secs_f64(),
    );
    println!(
        "QAFOLD_CSV,$2^{{{log_witness}}}$,{n_witness},{:.6},{:.6},{:.6},{:.6}",
        commit_time.as_secs_f64(),
        prover_time.as_secs_f64(),
        proof_size as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1000.0
    );
    flush_stdout();
    assert!(full_ok);
}

struct DurationStats {
    min: Duration,
    median: Duration,
    p95: Duration,
    max: Duration,
}

fn duration_stats(samples: &[Duration]) -> DurationStats {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let p95_index = (sorted.len() * 95).div_ceil(100).saturating_sub(1);
    DurationStats {
        min: sorted[0],
        median,
        p95: sorted[p95_index],
        max: sorted[sorted.len() - 1],
    }
}

fn qafold_proof_size<F, C>(proof: &QaFoldOpeningProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let transcript = transcript_size(&proof.transcript);
    let base = field_vec_size(&proof.reduction.base_vector);
    let rounds = proof
        .reduction
        .rounds
        .iter()
        .map(|round| {
            serialized_size(&round.root)
                + round
                    .queried_rows
                    .iter()
                    .map(|query| field_vec_size(&query.row) + serialized_size(&query.path))
                    .sum::<usize>()
        })
        .sum::<usize>();
    transcript + base + rounds
}

fn qafold_decide_proof_size<F, C>(proof: &QaFoldDecideProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let transcript = transcript_size(&proof.transcript);
    let base = field_vec_size(&proof.base_vector);
    let rounds = proof
        .rounds
        .iter()
        .map(|round| {
            round
                .next_carry_root
                .as_ref()
                .map(serialized_size)
                .unwrap_or(0)
                + round
                    .queried_rows
                    .iter()
                    .map(|query| {
                        field_vec_size(&query.setup_row)
                            + field_vec_size(&query.carry_row)
                            + serialized_size(&query.setup_path)
                            + query.carry_path.as_ref().map(serialized_size).unwrap_or(0)
                    })
                    .sum::<usize>()
        })
        .sum::<usize>();
    transcript + base + rounds
}

fn transcript_size<F>(transcript: &Transcript<F>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
{
    8 + transcript
        .trans_seq
        .iter()
        .map(|element| match element {
            TransElem::Response(value) => 1 + serialized_size(value),
            TransElem::Challenge(_) => 0,
        })
        .sum::<usize>()
}

fn field_vec_size<F>(values: &[F]) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
{
    8 + values.iter().map(serialized_size).sum::<usize>()
}

fn serialized_size<T: CanonicalSerialize>(item: &T) -> usize {
    item.serialized_size(Compress::Yes)
}

fn column_major_col_mul<F: PrimeField + Send + Sync>(
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
    right: &[F],
) -> Vec<F> {
    assert_eq!(entries.len(), n_rows * n_cols);
    assert_eq!(right.len(), n_cols);
    #[cfg(feature = "parallel")]
    {
        return (0..n_rows)
            .into_par_iter()
            .map(|row| {
                (0..n_cols)
                    .map(|column| entries[column * n_rows + row] * right[column])
                    .sum()
            })
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    (0..n_rows)
        .map(|row| {
            (0..n_cols)
                .map(|column| entries[column * n_rows + row] * right[column])
                .sum()
        })
        .collect()
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
}

fn flush_stdout() {
    let _ = io::stdout().flush();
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
