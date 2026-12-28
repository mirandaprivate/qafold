//! Quasar PCS on the same M127 input and claim as QAFold at N = 2^30.
use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, Path},
};
use ark_ff::PrimeField;
use ark_serialize::{CanonicalSerialize, Compress};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use brakefold::{
    qafold_short::Mersenne127 as Fr,
    quasar::{
        m127::{ColHasher, MerkleTreeParams, QuasarM127 as BenchPC},
        ParallelSumcheckProof, QuasarBatchOpening, QuasarBatchRowQuery, QuasarCommitment,
        QuasarConfig, QuasarProof,
    },
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::{
    env, fs,
    time::{Duration, Instant},
};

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
    assert_ne!(
        env::var("QUASAR_FAST_PROVER").as_deref(),
        Ok("1"),
        "This benchmark uses the original BaseFold encoder without precomputed tables."
    );
    println!(
        "quasar_backend={}",
        if pc.supports_panels() {
            "panels_avx512ifma"
        } else {
            "portable"
        }
    );
    assert!(vk.basefold.table.is_empty() && vk.basefold.table_w_weights.is_empty());
    assert!(
        pp.verifier.basefold.table.is_empty() && pp.verifier.basefold.table_w_weights.is_empty()
    );
    println!("basefold_backend=standard_encoding");
    #[cfg(feature = "parallel")]
    println!("basefold_merkle=inline_batched basefold_rounds=parallel basefold_verify=standard");
    #[cfg(not(feature = "parallel"))]
    println!("basefold_merkle=generic basefold_rounds=serial basefold_verify=standard");
    println!("hash_suite=blake3 outer=blake3 selector=blake3 transcript=blake3 basefold=blake3 table=blake3-xof64");
    println!(
        "basefold_log_rate={} precomputed=false",
        vk.basefold.log_rate
    );

    let (witness, point, scale) = if log_witness == 30 {
        input_n30(n_rows)
    } else {
        let witness = (0..witness_len).map(|i| Fr::from(i as u64 + 1)).collect();
        let point = (0..log_witness)
            .map(|i| Fr::from(2 * i as u64 + 3))
            .collect();
        (witness, point, Fr::from(1u64))
    };
    let eval_start = Instant::now();
    let value = evaluate_row_major_mle(&witness, n_rows, config.n_cols(), &point);

    println!("claim_prepare_s={:.9}", eval_start.elapsed().as_secs_f64());
    if log_witness == 30 {
        report_claim(value, scale);
    }
    let commit_start = Instant::now();
    let (commitment, state) = pc
        .commit_m127(&pp, witness)
        .expect("Quasar commitment failed");
    let commit_time = commit_start.elapsed();

    let open_start = Instant::now();
    let mut proof = pc
        .open(&pp, &setup, &commitment, &point, value, state)
        .expect("Quasar opening failed");
    let open_time = open_start.elapsed();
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
    let root_hex: String = commitment.root.iter().map(|b| format!("{b:02x}")).collect();
    println!("verified=true commitment_root={root_hex}");
    if env::var("QUASAR_CHECK").as_deref() == Ok("1") {
        let one = Fr::from(1u64);
        let valid = |proof: &QuasarProof<Fr, MerkleTreeParams, ColHasher>, y| {
            pc.verify(&vk, &commitment, &point, y, proof)
                .unwrap_or(false)
        };
        assert!(!valid(&proof, value + one));
        proof.column_queries[0].column[0] += one;
        assert!(!valid(&proof, value));
        proof.column_queries[0].column[0] -= one;
        proof.batch_opening.row_queries[0].virtual_pair.0 += one;
        assert!(!valid(&proof, value));
        proof.batch_opening.row_queries[0].virtual_pair.0 -= one;
        proof.batch_opening.basefold_proof.openings[0].query_paths[0][0].0 += one;
        assert!(!valid(&proof, value));
        proof.batch_opening.basefold_proof.openings[0].query_paths[0][0].0 -= one;
        assert!(valid(&proof, value));
        println!(
            "reject_claim=true reject_column=true reject_batch=true reject_fold=true restored=true"
        );
    }
    let proof_bytes = proof_size(&proof);
    let mut wire = Vec::new();
    macro_rules! write_fields {
        ($($v:expr),+) => { $( ($v).serialize_compressed(&mut wire).unwrap(); )+ };
    }
    write_fields!(
        proof.u_commitments,
        proof.q_commitments,
        proof.column_queries.len() as u64
    );
    for col in &proof.column_queries {
        write_fields!(col.column, col.path);
    }
    write_fields!(
        proof.selector_sumcheck.first_rounds,
        proof.selector_sumcheck.second_rounds,
        proof.u_at_selector,
        proof.q_at_selector,
        proof.u_at_gamma,
        proof.q_at_gamma,
        proof.encoding_sumcheck.first_rounds,
        proof.encoding_sumcheck.second_rounds,
        proof.alpha_at_e2,
        proof.input_sumcheck.first_rounds,
        proof.input_sumcheck.second_rounds,
        proof.u1_at_e3,
        proof.q1_at_e3
    );
    let batch = &proof.batch_opening;
    write_fields!(
        batch.sumcheck_rounds,
        batch.terminal_evals,
        batch.virtual_commitment,
        batch.row_queries.len() as u64
    );
    for row in &batch.row_queries {
        write_fields!(
            row.virtual_pair.0,
            row.virtual_pair.1,
            row.virtual_path,
            row.source_pairs,
            row.source_paths
        );
    }
    write_fields!(batch.basefold_proof);
    assert_eq!(wire.len(), proof_bytes);
    println!(
        "wire_root={} wire_blake3={} bytes={}",
        blake3::hash(&commitment.root),
        blake3::hash(&wire),
        wire.len()
    );
    if let Some(file) = env::var_os("QUASAR_WRITE_WIRE") {
        // Optional cross-build byte comparison, after the measured verifier.
        use std::io::Write;
        assert_eq!(env::var("QUASAR_CHECK").as_deref(), Ok("1"));
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(file)
            .expect("new wire-check file required");
        output.write_all(&wire).expect("write proof");
    }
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

// The input is the same 2^30-element pseudorandom vector as SHORT_WITNESS=random.
fn input_n30(quasar_rows: usize) -> (Vec<Fr>, Vec<Fr>, Fr) {
    use brakefold::qafold_short::{Mersenne127 as Base, ShortBaseField};
    let n = 1usize << 30;
    let sample = |rng: &mut StdRng| Fr::from(Base::sample_uniform(rng).to_canonical_u128());
    #[cfg(feature = "parallel")]
    let mut witness = brakefold::qafold_row_major::buffer_with_capacity(n);
    #[cfg(feature = "parallel")]
    (0..n)
        .into_par_iter()
        .map(|_| Fr::from(0u64))
        .collect_into_vec(&mut witness);
    #[cfg(not(feature = "parallel"))]
    let mut witness = vec![Fr::from(0u64); n];
    #[cfg(not(feature = "parallel"))]
    let chunks = witness.chunks_mut(1 << 16);
    #[cfg(feature = "parallel")]
    let chunks = witness.par_chunks_mut(1 << 16);
    chunks.enumerate().for_each(|(idx, chunk)| {
        let mut rng = StdRng::seed_from_u64(0x5141_5241_4e44_4f4d ^ n as u64 ^ idx as u64);
        for x in chunk {
            *x = sample(&mut rng);
        }
    });
    let mut rng = StdRng::seed_from_u64(0x504f_494e_542d_5348);
    let u: Vec<_> = (0..30).map(|_| sample(&mut rng)).collect();
    // For these fixed points none of the denominators vanishes. Match QAFold's
    // MSB-first monomial tensor to the Boolean-table MLE in the other drivers.
    let scale = u.iter().map(|x| *x + Fr::from(1u64)).product();
    let mut point: Vec<Fr> = u
        .into_iter()
        .rev()
        .map(|x| x / (Fr::from(1u64) + x))
        .collect();
    if quasar_rows > 0 {
        point.rotate_right(quasar_rows.ilog2() as usize);
    }
    (witness, point, scale)
}

fn report_claim(value: Fr, scale: Fr) {
    let mut claim = Vec::new();
    (scale * value).serialize_compressed(&mut claim).unwrap();
    assert_eq!(claim.len(), 16);
    println!(
        "monomial_claim={}",
        claim.iter().map(|x| format!("{x:02x}")).collect::<String>()
    );
    #[cfg(feature = "parallel")]
    println!("actual_rayon_workers={}", rayon::current_num_threads());
}
