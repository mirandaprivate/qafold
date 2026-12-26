use std::{
    borrow::Borrow,
    env, fs,
    io::{self, Write},
    marker::PhantomData,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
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
use ark_serialize::CanonicalSerialize;
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use blake2::Blake2s256;
use brakefold::{
    code::{BrakedownCode, BrakedownPP},
    pc::{BrakefoldCommitment, BrakefoldDecideProof, BrakefoldInstanceProof, BrakefoldPC},
};
use digest::Digest;
use fsproof::helper_trans::{TransElem, Transcript};
use mat::xi;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;
type Fr = Mersenne127;

const BANNER_LINE: &str =
    "*************************************************************************";
const BOLD: &str = "\x1b[1m";
const RESET: &str = "\x1b[0m";
const VERIFY_SAMPLES: usize = 21;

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

struct FieldToBytesColHasher<F, D>
where
    F: PrimeField + CanonicalSerialize,
    D: Digest,
{
    _phantom: PhantomData<(F, D)>,
}

impl<F, D> CRHScheme for FieldToBytesColHasher<F, D>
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
        let mut digest = D::new();
        let mut buffer = Vec::new();
        for element in input.borrow() {
            buffer.clear();
            element
                .serialize_compressed(&mut buffer)
                .expect("serializing field element into Vec should not fail");
            digest.update(&buffer);
        }
        Ok(digest.finalize().to_vec())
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
        let mut digest = Blake2s256::new();
        digest.update(input.borrow());
        Ok(digest.finalize().to_vec())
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
        let mut digest = Blake2s256::new();
        digest.update(left_input.borrow());
        digest.update(right_input.borrow());
        Ok(digest.finalize().to_vec())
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
    type LeafDigest = <LeafIdentityHasher as CRHScheme>::Output;
    type LeafInnerDigestConverter = IdentityDigestConverter<Self::LeafDigest>;
    type InnerDigest = <Blake2sHasher as TwoToOneCRHScheme>::Output;
    type LeafHash = LeafIdentityHasher;
    type TwoToOneHash = Blake2sHasher;
}

type ColHasher = FieldToBytesColHasher<Fr, Blake2s256>;
type BenchPC = BrakefoldPC<Fr, MerkleTreeParams, ColHasher>;
type BenchPP = BrakedownPP<Fr, MerkleTreeParams, ColHasher>;

struct InstanceReport {
    commit_time: Duration,
    prover_time: Duration,
    recursive_prover_time: Duration,
    accumulation_prover_time: Duration,
    proof_size: usize,
    recursive_proof_size: usize,
    accumulation_proof_size: usize,
    verifier_time: Duration,
    recursive_verifier_time: Duration,
    accumulation_verifier_time: Duration,
    verified: bool,
    recursive_rounds: usize,
    commit_size: usize,
}

fn main() {
    let mut numeric_args = env::args()
        .skip(1)
        .filter_map(|arg| arg.parse::<usize>().ok());
    let cli_log_max = numeric_args.next();
    let stride = numeric_args.next().unwrap_or(4);
    let alpha_inv = numeric_args.next().unwrap_or(4);
    let (log_min_size, log_max_size, log_step) = log_sweep_bounds(cli_log_max, 20);

    println!(
        "RAYON_NUM_THREADS: {}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string())
    );
    flush_stdout();

    for log_witness in (log_min_size..=log_max_size).step_by(log_step) {
        print_run_separator("Brakefold PC Experiment", log_witness);
        run_one(log_witness, stride, alpha_inv);
    }
}

fn log_sweep_bounds(cli_log_max: Option<usize>, default_log_max: usize) -> (usize, usize, usize) {
    let log_min_size = env_usize("LOG_MIN_SIZE").unwrap_or(20);
    let log_max_size = env_usize("LOG_MAX_SIZE")
        .or(cli_log_max)
        .unwrap_or(default_log_max);
    let log_step = env_usize("LOG_STEP").unwrap_or(2);
    assert!(log_step > 0, "LOG_STEP must be positive");
    assert!(
        log_max_size >= log_min_size,
        "LOG_MAX_SIZE must be at least LOG_MIN_SIZE"
    );
    (log_min_size, log_max_size, log_step)
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
}

fn print_run_separator(title: &str, log_size: usize) {
    println!();
    println!();
    println!("{BANNER_LINE}");
    println!("{BANNER_LINE}");
    println!(
        "{}",
        section_line(&format!("Running {title} for witness size 2^{log_size}"))
    );
    println!("{BANNER_LINE}");
    println!("{BANNER_LINE}");
    println!();
    flush_stdout();
}

fn run_one(log_witness: usize, stride: usize, alpha_inv: usize) {
    let num_instances = env_usize("BRAKEFOLD_INSTANCES").unwrap_or(2);
    assert!(num_instances > 0, "BRAKEFOLD_INSTANCES must be positive");

    let n_cols = (1usize)
        .checked_shl(stride as u32)
        .expect("2^stride overflows")
        .checked_mul(alpha_inv)
        .expect("2^stride * alpha_inv overflows");
    assert!(
        n_cols.is_power_of_two(),
        "2^stride * alpha_inv must be a power of two"
    );
    let log_cols = n_cols.ilog2() as usize;
    assert!(
        log_witness >= log_cols,
        "log_witness must be at least log2(2^stride * alpha_inv)"
    );
    let default_pp = BenchPP::default();
    let n_witness = 1usize
        .checked_shl(log_witness as u32)
        .expect("2^log_witness overflows");
    let target_rows = n_witness / n_cols;
    assert_eq!(
        target_rows * n_cols,
        n_witness,
        "witness size must be divisible by t"
    );
    let brakedown_log_n = (default_pp.log_rs_n..=log_witness + 16)
        .find(|max_log_n| {
            BenchPP::new(
                *max_log_n,
                default_pp.log_rs_n,
                alpha_inv,
                default_pp.beta_inv,
                default_pp.rate_inv,
                default_pp.security_param,
            )
            .matrix_dimensions()
            .1 == target_rows
        })
        .expect("could not find Brakedown setup log matching the requested witness size and t");
    let setup_log_n = brakedown_log_n + log_cols;
    let pc = BenchPC::new(n_witness, stride, alpha_inv);
    let mut rng = StdRng::seed_from_u64(0);

    let setup_start = Instant::now();
    let pp = pc.setup(setup_log_n, &mut rng);
    let setup_time = setup_start.elapsed();
    let memory_after_setup = memory_usage();
    let num_query = pp.num_query;
    println!("BRAKEFOLD_PARAMETERS,security_bits={},cn={:?},dn={:?}", pp.security_param, pp.cn_dict, pp.dn_dict);
    let circle_message_len = BrakedownCode::<Fr, MerkleTreeParams, ColHasher>::message_len_from_level(
        &pp, pp.a_mats.len(),
    ).unwrap();
    let circle_distance = brakefold::brakefold::circle_rs_relative_distance(circle_message_len).unwrap();
    let circle_queries = pp.foldable_rs_num_query(circle_message_len).unwrap();
    let rfc_source_levels = pp.rfc_distances.keys().copied().collect::<Vec<_>>();
    let rfc_distances = pp.rfc_distances.values().copied().collect::<Vec<_>>();
    let rfc_queries = rfc_source_levels.iter()
        .map(|level| pp.rfc_num_query(*level).unwrap()).collect::<Vec<_>>();
    println!(
        "BRAKEFOLD_DISTANCE_POLICY_JSON,{{\"schema\":1,\"policy\":\"circle_scalar_finite_v1\",\"sampler_policy\":\"{}\",\"circle_scalar_distance_formula\":\"(k/2+1)/(2*k)\",\"query_formula\":\"ceil(-security_bits/log2(1-distance/3))\",\"security_bits\":{},\"circle_message_len\":{},\"circle_distance\":{:.17},\"circle_queries\":{},\"rfc_source_levels\":{:?},\"rfc_distances\":{:?},\"rfc_queries\":{:?}}}",
        brakefold::utils::SELECT_MAT_SAMPLER_POLICY,
        pp.security_param, circle_message_len, circle_distance, circle_queries,
        rfc_source_levels, rfc_distances, rfc_queries,
    );

    print_progress(
        log_witness,
        &format!("setup completed in {}", format_duration(setup_time)),
    );

    let (_, n_rows) = pp.matrix_dimensions();
    assert_eq!(n_rows * n_cols, n_witness);
    let encoded_witness_capacity =
        BrakedownCode::<Fr, MerkleTreeParams, ColHasher>::codeword_len_from_level(&pp, 0)
            .unwrap()
            .checked_mul(n_cols)
            .expect("encoded witness length must fit usize");
    let witness = build_bench_witness(n_witness, encoded_witness_capacity);
    let point_len = n_cols.ilog2() as usize + n_rows.ilog2() as usize;
    let points = (0..num_instances)
        .map(|instance| {
            (0..point_len)
                .map(|idx| Fr::from((2 * idx + 3 + 17 * instance) as u64))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let values = points
        .iter()
        .map(|point| evaluate_column_major_xi(&witness, n_rows, n_cols, point))
        .collect::<Vec<_>>();
    print_progress(
        log_witness,
        &format!(
            "witness and query values prepared: shape={}x{}, instances={num_instances}",
            n_rows, n_cols
        ),
    );

    let mut prover_accumulator = Vec::new();
    let mut verifier_accumulator = Vec::new();
    let mut instance_proofs = Vec::with_capacity(num_instances);
    let mut instance_reports = Vec::with_capacity(num_instances);
    let commit_start = Instant::now();
    let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
    let commit_time = commit_start.elapsed();
    let commit_size = commitment_size(&commitment);
    let first_round_codeword_rows = cache.n_ext_rows;
    let memory_after_commit = memory_usage();
    print_progress(
        log_witness,
        &format!(
            "commit completed in {}, commitment_size={commit_size} B; witness storage reused",
            format_duration(commit_time)
        ),
    );
    for instance in 0..num_instances {
        let open_start = Instant::now();
        let (proof, prover_phase_timings) = pc
            .open_instance_with_timings(
                &pp,
                &commitment,
                &points[instance],
                &cache,
                &prover_accumulator,
            )
            .unwrap();
        let open_time = open_start.elapsed();
        let recursive_proof_size = recursive_instance_proof_size(&proof);
        let accumulation_proof_size = accumulation_instance_proof_size(&proof);
        let proof_size = instance_proof_size(&proof);
        print_progress(
            log_witness,
            &format!(
                "instance {instance} open completed in {}, proof_size={proof_size} B",
                format_duration(open_time)
            ),
        );

        let mut verified = true;
        let (_, next_accumulator, _) = pc
            .verify_instance_with_timings(
                &pp,
                &commitment,
                &points[instance],
                values[instance],
                &proof,
                &verifier_accumulator,
            )
            .unwrap();
        let mut verify_samples = Vec::with_capacity(VERIFY_SAMPLES);
        let mut recursive_verifier_samples = Vec::with_capacity(VERIFY_SAMPLES);
        let mut accumulation_verifier_samples = Vec::with_capacity(VERIFY_SAMPLES);
        for _ in 0..VERIFY_SAMPLES {
            let verify_start = Instant::now();
            let (sample_verified, sample_accumulator, verifier_timings) = pc
                .verify_instance_with_timings(
                    &pp,
                    &commitment,
                    &points[instance],
                    values[instance],
                    &proof,
                    &verifier_accumulator,
                )
                .unwrap();
            verify_samples.push(verify_start.elapsed());
            recursive_verifier_samples.push(verifier_timings.recursive);
            accumulation_verifier_samples.push(verifier_timings.accumulation);
            verified &= sample_verified;
            if sample_accumulator != next_accumulator {
                verified = false;
            }
        }
        let verify_time = median_duration(verify_samples);
        let recursive_verifier_time = median_duration(recursive_verifier_samples);
        let accumulation_verifier_time = median_duration(accumulation_verifier_samples);
        print_progress(
            log_witness,
            &format!(
                "instance {instance} verify completed in {} median, samples={VERIFY_SAMPLES}, result={verified}",
                format_duration(verify_time),
            ),
        );
        let next_prover_accumulator = proof.accumulator.clone();
        let recursive_rounds = proof.recursive.rounds.len();
        verifier_accumulator = next_accumulator;
        instance_reports.push(InstanceReport {
            commit_time,
            prover_time: open_time,
            recursive_prover_time: prover_phase_timings.recursive,
            accumulation_prover_time: prover_phase_timings.accumulation,
            proof_size,
            recursive_proof_size,
            accumulation_proof_size,
            verifier_time: verify_time,
            recursive_verifier_time,
            accumulation_verifier_time,
            verified,
            recursive_rounds,
            commit_size,
        });
        prover_accumulator = next_prover_accumulator;
        instance_proofs.push(proof);
    }

    drop(cache);
    drop(commitment);
    print_progress(log_witness, "commit cache dropped before decide");

    let memory_before_decide = memory_usage();
    let decide_rss_sampler = RssPeakSampler::start(Duration::from_millis(2));
    let decide_prover_start = Instant::now();
    let decide_proof = pc.decide(&pp, &prover_accumulator).unwrap();
    let decide_prover_time = decide_prover_start.elapsed();
    let decide_prover_peak_rss = decide_rss_sampler.stop();
    let memory_after_decide_prover = memory_usage();
    let decide_size = decide_proof_size(&decide_proof);
    print_decide_round_proof_sizes(log_witness, &decide_proof);
    print_progress(
        log_witness,
        &format!(
            "decide prover completed in {}, proof_size={decide_size} B",
            format_duration(decide_prover_time)
        ),
    );

    let mut decide_verified = true;
    decide_verified &= pc
        .verify_decide(&pp, &verifier_accumulator, &decide_proof)
        .unwrap();
    let mut decide_verify_samples = Vec::with_capacity(VERIFY_SAMPLES);
    for _ in 0..VERIFY_SAMPLES {
        let decide_verify_start = Instant::now();
        let sample_verified = pc
            .verify_decide(&pp, &verifier_accumulator, &decide_proof)
            .unwrap();
        decide_verify_samples.push(decide_verify_start.elapsed());
        decide_verified &= sample_verified;
    }
    let decide_verify_time = median_duration(decide_verify_samples);
    print_progress(
        log_witness,
        &format!(
            "decide verify completed in {} median, samples={VERIFY_SAMPLES}, result={decide_verified}",
            format_duration(decide_verify_time),
        ),
    );
    drop(decide_proof);
    drop(instance_proofs);
    drop(prover_accumulator);
    drop(verifier_accumulator);
    drop(points);
    drop(values);
    drop(pp);
    drop(pc);
    let memory_after_open = memory_usage();

    let recursive_rounds_per_instance = instance_reports
        .first()
        .map(|report| report.recursive_rounds)
        .unwrap_or_default();
    let reported_instance = if instance_reports.len() > 1 { 1 } else { 0 };
    let reported_commit_time = instance_reports
        .get(reported_instance)
        .map(|report| report.commit_time)
        .unwrap_or_default();
    let reported_commit_size = instance_reports
        .get(reported_instance)
        .map(|report| report.commit_size)
        .unwrap_or_default();

    print_section_start("Brakefold PC Experiment Results");
    println!(
        "🧾  {BOLD}RAYON_NUM_THREADS: {}{RESET}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string())
    );
    println!("🧾  {BOLD}Witness log_n: {log_witness}{RESET}");
    println!("🧾  {BOLD}Setup log_n: {setup_log_n}{RESET}");
    println!("🧾  {BOLD}Brakedown log_n: {brakedown_log_n}{RESET}");
    println!("🧾  {BOLD}Stride gamma: {stride}{RESET}");
    println!("🧾  {BOLD}T columns: {n_cols}{RESET}");
    println!("🧾  {BOLD}Witness length: {n_witness}{RESET}");
    println!("🧾  {BOLD}Witness matrix shape: {n_rows} x {n_cols}{RESET}");
    println!("🧾  {BOLD}First-round codeword rows: {first_round_codeword_rows}{RESET}");
    println!("🧾  {BOLD}Instances: {num_instances}{RESET}");
    println!("🧾  {BOLD}Verifier samples: {VERIFY_SAMPLES}{RESET}");
    println!("🧾  {BOLD}Recursive rounds per instance: {recursive_rounds_per_instance}{RESET}");
    println!("🧾  {BOLD}Queries: {num_query}{RESET}");
    println!(
        "🕒  {BOLD}Setup time: {}{RESET}",
        format_duration(setup_time)
    );
    println!(
        "🕒  {BOLD}Commit time: {}{RESET}",
        format_duration(reported_commit_time)
    );
    println!("⬜  {BOLD}Commitment size: {reported_commit_size} B{RESET}");
    print_section_end("Brakefold PC Experiment Results");

    print_section_start("Opening Results");
    for (idx, report) in instance_reports.iter().enumerate() {
        print_subsection(&format!("Instance {idx}"));
        println!(
            "🕒  {BOLD}Commit time: {}{RESET}",
            format_duration(report.commit_time)
        );
        println!(
            "🕒  {BOLD}Proving time: {} total, {} recursive, {} accumulation{RESET}",
            format_duration(report.prover_time),
            format_duration(report.recursive_prover_time),
            format_duration(report.accumulation_prover_time)
        );
        println!(
            "🕒  {BOLD}Verification time: {} total, {} recursive, {} accumulation{RESET}",
            format_duration(report.verifier_time),
            format_duration(report.recursive_verifier_time),
            format_duration(report.accumulation_verifier_time)
        );
        println!(
            "⬜  {BOLD}Proof size: {} B total, {} B recursive, {} B accumulation{RESET}",
            report.proof_size, report.recursive_proof_size, report.accumulation_proof_size
        );
        println!(
            "{}  {BOLD}Verify result: {}{RESET}",
            result_icon(report.verified),
            report.verified
        );
    }
    print_section_end("Opening Results");

    print_section_start("Decide Results");
    println!(
        "🕒  {BOLD}Proving time: {}{RESET}",
        format_duration(decide_prover_time)
    );
    println!(
        "🕒  {BOLD}Verification time: {}{RESET}",
        format_duration(decide_verify_time)
    );
    println!("⬜  {BOLD}Proof size: {decide_size} B{RESET}");
    println!(
        "{}  {BOLD}Verify result: {decide_verified}{RESET}",
        result_icon(decide_verified)
    );
    print_section_end("Decide Results");

    print_section_start("Memory Results");
    print_memory("Memory after setup", memory_after_setup);
    print_memory("Memory after commit", memory_after_commit);
    print_memory("Memory before decide", memory_before_decide);
    print_memory("Memory after decide prover", memory_after_decide_prover);
    print_rss_peak("Decide prover sampled peak RSS", decide_prover_peak_rss);
    print_memory("Memory after openings and decide", memory_after_open);
    print_peak_ram_usage(memory_after_open);
    print_section_end("Memory Results");
    for (instance, report) in instance_reports.iter().enumerate() {
        println!(
            "BRAKEFOLD_CSV,{log_witness},{num_instances},{instance},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{}",
            setup_time.as_secs_f64(),
            report.commit_time.as_secs_f64(),
            report.prover_time.as_secs_f64(),
            decide_prover_time.as_secs_f64(),
            report.verifier_time.as_secs_f64(),
            decide_verify_time.as_secs_f64(),
            report.proof_size,
            decide_size,
            report.verified && decide_verified
        );
    }
    flush_stdout();
    assert!(decide_verified && instance_reports.iter().all(|report| report.verified));
}

fn print_progress(log_size: usize, message: &str) {
    println!("[progress] log_size={log_size} {message}");
    flush_stdout();
}

fn flush_stdout() {
    let _ = io::stdout().flush();
}

fn build_bench_witness(n_witness: usize, capacity: usize) -> Vec<Fr> {
    assert!(capacity >= n_witness);
    let mut witness = Vec::with_capacity(capacity);
    witness.resize(n_witness, Fr::from(0u64));
    #[cfg(feature = "parallel")]
    witness
        .par_iter_mut()
        .enumerate()
        .for_each(|(idx, value)| *value = Fr::from((idx as u64).wrapping_add(1)));
    #[cfg(not(feature = "parallel"))]
    witness
        .iter_mut()
        .enumerate()
        .for_each(|(idx, value)| *value = Fr::from((idx as u64).wrapping_add(1)));
    witness
}

fn evaluate_column_major_xi(witness: &[Fr], n_rows: usize, n_cols: usize, point: &[Fr]) -> Fr {
    let col_log = n_cols.ilog2() as usize;
    let row_log = n_rows.ilog2() as usize;
    assert_eq!(point.len(), col_log + row_log, "point length mismatch");

    let col_weights = xi::xi_from_challenges(&point[..col_log]);
    let row_weights = xi::xi_from_challenges(&point[col_log..]);
    #[cfg(feature = "parallel")]
    {
        return (0..n_rows)
            .into_par_iter()
            .map(|row| {
                let row_weight = row_weights[row];
                (0..n_cols)
                    .map(|col| witness[col * n_rows + row] * row_weight * col_weights[col])
                    .sum::<Fr>()
            })
            .sum();
    }
    #[cfg(not(feature = "parallel"))]
    (0..n_rows)
        .map(|row| {
            let row_weight = row_weights[row];
            (0..n_cols)
                .map(|col| witness[col * n_rows + row] * row_weight * col_weights[col])
                .sum::<Fr>()
        })
        .sum()
}

fn commitment_size<C>(commitment: &BrakefoldCommitment<C>) -> usize
where
    C: Config,
    C::InnerDigest: CanonicalSerialize,
{
    serialized_size(&commitment.root)
}

fn instance_proof_size<F, C>(proof: &BrakefoldInstanceProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    recursive_instance_proof_size(proof) + accumulation_instance_proof_size(proof)
}

fn recursive_instance_proof_size<F, C>(proof: &BrakefoldInstanceProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    transcript_size(&proof.recursive_transcript) + recursive_openings_size(&proof.recursive)
}

fn accumulation_instance_proof_size<F, C>(proof: &BrakefoldInstanceProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
{
    transcript_size(&proof.accumulation_transcript)
}

fn recursive_openings_size<F, C>(proof: &brakefold::recursive::RecursiveReduction<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let base_size = field_vec_size(&proof.base_vector);
    let rounds_size = proof
        .rounds
        .iter()
        .map(|round| {
            let queried_rows_size = round
                .queried_rows
                .iter()
                .map(|query| field_vec_size(&query.row) + serialized_size(&query.path))
                .sum::<usize>();
            serialized_size(&round.root) + queried_rows_size
        })
        .sum::<usize>();
    base_size + rounds_size
}

fn decide_proof_size<F, C>(proof: &BrakefoldDecideProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let root_response_duplicates = proof
        .reduction
        .rounds
        .iter()
        .filter(|round| round.recursive_code_switch_proof.is_some())
        .count()
        * 3
        * field_response_size::<F>();
    let terminal_root_response_duplicate = usize::from(
        proof
            .reduction
            .terminal_rs_opening
            .as_ref()
            .is_some_and(|opening| !opening.reduction.rounds.is_empty()),
    ) * field_response_size::<F>();
    let transcript = transcript_size(&proof.transcript)
        .saturating_sub(root_response_duplicates + terminal_root_response_duplicate);
    let terminal_rs_size = proof
        .reduction
        .terminal_rs_opening
        .as_ref()
        .map(|opening| {
            transcript_size(&opening.transcript) + recursive_openings_size(&opening.reduction)
        })
        .unwrap_or(0);
    let terminal_t_rs_size = proof
        .reduction
        .terminal_t_rs_opening
        .as_ref()
        .map(|opening| {
            transcript_size(&opening.transcript) + recursive_openings_size(&opening.reduction)
        })
        .unwrap_or(0);
    #[cfg(feature = "parallel")]
    {
        return transcript
            + terminal_rs_size
            + terminal_t_rs_size
            + proof
                .reduction
                .rounds
                .par_iter()
                .map(|round| {
                    round
                        .recursive_code_switch_proof
                        .as_ref()
                        .map(recursive_code_switch_proof_size)
                        .unwrap_or(0)
                })
                .sum::<usize>();
    }
    #[cfg(not(feature = "parallel"))]
    {
        transcript
            + terminal_rs_size
            + terminal_t_rs_size
            + proof
                .reduction
                .rounds
                .iter()
                .map(|round| {
                    round
                        .recursive_code_switch_proof
                        .as_ref()
                        .map(recursive_code_switch_proof_size)
                        .unwrap_or(0)
                })
                .sum::<usize>()
    }
}

fn recursive_code_switch_proof_size<F, C>(
    proof: &brakefold::decide::RecursiveCodeSwitchProof<F, C>,
) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    recursive_code_switch_proof_size_breakdown(proof).total()
}

#[derive(Clone, Copy, Debug, Default)]
struct RecursiveCodeSwitchProofSizeBreakdown {
    commitments: usize,
    row_values: usize,
    merkle_paths: usize,
}

impl RecursiveCodeSwitchProofSizeBreakdown {
    fn total(self) -> usize {
        self.commitments + self.row_values + self.merkle_paths
    }
}

fn recursive_code_switch_proof_size_breakdown<F, C>(
    proof: &brakefold::decide::RecursiveCodeSwitchProof<F, C>,
) -> RecursiveCodeSwitchProofSizeBreakdown
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let commitment_size = serialized_size(&proof.setup_commitment.root)
        + serialized_size(&proof.dynamic_commitment.root);
    let row_values = proof
        .queried_rows
        .iter()
        .map(|row| field_vec_size(&row.setup_row) + field_vec_size(&row.dynamic_row))
        .sum::<usize>();
    let merkle_paths = proof
        .queried_rows
        .iter()
        .map(|row| serialized_size(&row.setup_path) + serialized_size(&row.dynamic_path))
        .sum::<usize>();
    RecursiveCodeSwitchProofSizeBreakdown {
        commitments: commitment_size,
        row_values,
        merkle_paths,
    }
}

fn print_decide_round_proof_sizes<F, C>(log_witness: usize, proof: &BrakefoldDecideProof<F, C>)
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let mut recursive_total = 0usize;
    for (round_index, round) in proof.reduction.rounds.iter().enumerate() {
        let Some(recursive) = round.recursive_code_switch_proof.as_ref() else {
            continue;
        };
        let breakdown = recursive_code_switch_proof_size_breakdown(recursive);
        recursive_total += breakdown.total();
        let first_query = recursive.queried_rows.first();
        print_progress(
            log_witness,
            &format!(
                "decide round {round_index} proof: total={} B, commitments={} B, \
                 row_values={} B, merkle_paths={} B, queries={}, row_widths=setup:{}/dynamic:{}",
                breakdown.total(),
                breakdown.commitments,
                breakdown.row_values,
                breakdown.merkle_paths,
                recursive.queried_rows.len(),
                first_query.map_or(0, |query| query.setup_row.len()),
                first_query.map_or(0, |query| query.dynamic_row.len()),
            ),
        );
    }
    for (label, terminal) in [
        (
            "terminal T RS",
            proof.reduction.terminal_t_rs_opening.as_ref(),
        ),
        ("terminal RS", proof.reduction.terminal_rs_opening.as_ref()),
    ] {
        let Some(terminal) = terminal else {
            continue;
        };
        for (round_index, round) in terminal.reduction.rounds.iter().enumerate() {
            let round_size = serialized_size(&round.root)
                + round
                    .queried_rows
                    .iter()
                    .map(|query| field_vec_size(&query.row) + serialized_size(&query.path))
                    .sum::<usize>();
            print_progress(
                log_witness,
                &format!(
                    "{label} round {round_index}: level={}, proof={} B, queries={}, \
                     codeword_rows={}, row_width={}",
                    round.level,
                    round_size,
                    round.queried_rows.len(),
                    round.n_ext_rows,
                    round.n_cols,
                ),
            );
        }
        print_progress(
            log_witness,
            &format!(
                "{label} base: {} field elements",
                terminal.reduction.base_vector.len()
            ),
        );
    }
    let total = decide_proof_size(proof);
    let terminal_rs_total = proof
        .reduction
        .terminal_rs_opening
        .as_ref()
        .map(|opening| {
            transcript_size(&opening.transcript) + recursive_openings_size(&opening.reduction)
        })
        .unwrap_or(0);
    let terminal_t_rs_total = proof
        .reduction
        .terminal_t_rs_opening
        .as_ref()
        .map(|opening| {
            transcript_size(&opening.transcript) + recursive_openings_size(&opening.reduction)
        })
        .unwrap_or(0);
    print_progress(
        log_witness,
        &format!(
            "decide proof accounting: recursive_rounds={recursive_total} B, \
             terminal_t_rs={terminal_t_rs_total} B, terminal_rs={terminal_rs_total} B, \
             transcript_and_nonrecursive={} B, total={total} B",
            total.saturating_sub(recursive_total + terminal_t_rs_total + terminal_rs_total),
        ),
    );
}

fn transcript_size<F>(transcript: &Transcript<F>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
{
    8 + transcript
        .trans_seq
        .iter()
        .map(|elem| match elem {
            TransElem::Response(value) => 1 + serialized_size(value),
            TransElem::Challenge(_) => 0,
        })
        .sum::<usize>()
}

fn field_response_size<F>() -> usize
where
    F: PrimeField + CanonicalSerialize,
{
    1 + serialized_size(&F::zero())
}

fn field_vec_size<F>(values: &[F]) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
{
    8 + values.iter().map(serialized_size).sum::<usize>()
}

fn serialized_size<T: CanonicalSerialize>(item: &T) -> usize {
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes).unwrap();
    bytes.len()
}

fn memory_usage() -> Option<(usize, usize)> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let mut rss_kib = None;
    let mut peak_rss_kib = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kib = parse_status_kib(rest);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            peak_rss_kib = parse_status_kib(rest);
        }
    }
    Some((rss_kib?, peak_rss_kib?))
}

fn current_rss_kib() -> Option<usize> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:").and_then(parse_status_kib))
}

fn parse_status_kib(value: &str) -> Option<usize> {
    value
        .split_whitespace()
        .next()
        .and_then(|number| number.parse::<usize>().ok())
}

fn print_section_start(title: &str) {
    println!("{BANNER_LINE}");
    println!("{}", section_line(title));
}

fn print_section_end(title: &str) {
    let title = format!("End {title}");
    println!("{}", section_line(&title));
    println!("{BANNER_LINE}");
}

fn print_subsection(title: &str) {
    println!("{}", section_line(title));
}

fn section_line(title: &str) -> String {
    const WIDTH: usize = 73;
    let prefix = format!("========{title}");
    if prefix.len() >= WIDTH {
        prefix
    } else {
        format!("{}{}", prefix, "=".repeat(WIDTH - prefix.len()))
    }
}

fn result_icon(result: bool) -> &'static str {
    if result {
        "✅"
    } else {
        "❌"
    }
}

fn print_memory(label: &str, usage: Option<(usize, usize)>) {
    match usage {
        Some((rss, peak)) => println!(
            "⬜  {BOLD}{label}: rss {:.2} MiB, peak rss {:.2} MiB{RESET}",
            rss as f64 / 1024.0,
            peak as f64 / 1024.0
        ),
        None => println!("⬜  {BOLD}{label}: unavailable{RESET}"),
    }
}

fn print_rss_peak(label: &str, usage: Option<usize>) {
    match usage {
        Some(rss) => println!("⬜  {BOLD}{label}: {:.2} MiB{RESET}", rss as f64 / 1024.0),
        None => println!("⬜  {BOLD}{label}: unavailable{RESET}"),
    }
}

fn print_peak_ram_usage(usage: Option<(usize, usize)>) {
    match usage {
        Some((_, peak)) => println!(
            "⬜  {BOLD}Peak RAM Usage: {} KiB ({:.2} MiB){RESET}",
            peak,
            peak as f64 / 1024.0
        ),
        None => println!("⬜  {BOLD}Peak RAM Usage: unavailable{RESET}"),
    }
}

fn format_duration(duration: Duration) -> String {
    format!("{:.6} s", duration.as_secs_f64())
}

fn median_duration(mut samples: Vec<Duration>) -> Duration {
    assert!(!samples.is_empty(), "sample set must be non-empty");
    samples.sort_unstable();
    samples[samples.len() / 2]
}

struct RssPeakSampler {
    stop: Arc<AtomicBool>,
    max_rss_kib: Arc<AtomicUsize>,
    handle: Option<JoinHandle<()>>,
}

impl RssPeakSampler {
    fn start(interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let max_rss_kib = Arc::new(AtomicUsize::new(current_rss_kib().unwrap_or_default()));
        let thread_stop = Arc::clone(&stop);
        let thread_max = Arc::clone(&max_rss_kib);
        let handle = thread::spawn(move || {
            while !thread_stop.load(Ordering::Acquire) {
                if let Some(rss) = current_rss_kib() {
                    update_atomic_max(&thread_max, rss);
                }
                thread::sleep(interval);
            }
            if let Some(rss) = current_rss_kib() {
                update_atomic_max(&thread_max, rss);
            }
        });
        Self {
            stop,
            max_rss_kib,
            handle: Some(handle),
        }
    }

    fn stop(mut self) -> Option<usize> {
        if let Some(rss) = current_rss_kib() {
            update_atomic_max(&self.max_rss_kib, rss);
        }
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let rss = self.max_rss_kib.load(Ordering::Acquire);
        (rss != 0).then_some(rss)
    }
}

fn update_atomic_max(target: &AtomicUsize, value: usize) {
    let mut current = target.load(Ordering::Relaxed);
    while value > current {
        match target.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => current = next,
        }
    }
}
