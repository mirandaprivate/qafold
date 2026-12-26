use std::{borrow::Borrow, env, marker::PhantomData, time::Instant};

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
use digest::Digest;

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
fn available_memory() -> Option<u128> {
    let status = std::fs::read_to_string("/proc/meminfo").ok()?;
    let host = status
        .lines()
        .find(|s| s.starts_with("MemAvailable:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u128>()
        .ok()?
        * 1024;
    let quota = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .and_then(|v| v.trim().parse::<u128>().ok());
    let used = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
        .ok()
        .and_then(|v| v.trim().parse::<u128>().ok())
        .unwrap_or(0);
    Some(quota.map_or(host, |q| host.min(q.saturating_sub(used))))
}

fn run<B: brakefold::facs::FacsBaseCode<Fr>>(name: &str, base: B, log_n: usize, bits: usize) {
    use ark_ff::UniformRand;
    use atomic_proof::atomic_protocol::EvalWithPointVec;
    use brakefold::{facs::boolean_mle_eval, facs_pc::{FacsPC, FACS_PROTOCOL_VERSION}};
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    println!("FACS_PROTOCOL_VERSION,{name},protocol_version={FACS_PROTOCOL_VERSION}");
    let sampling_profile = env::var("FACS_SAMPLING_PROFILE")
        .unwrap_or_else(|_| if name == "brakedown" { "joint20" } else { "midpoint" }.into());
    assert!(
        matches!(sampling_profile.as_str(), "joint20" | "midpoint"),
        "FACS_SAMPLING_PROFILE must be joint20 or midpoint"
    );
    let joint20 = sampling_profile == "joint20";
    let batch_slack_divisor = env::var("FACS_BATCH_SLACK_DIVISOR")
        .map(|value| {
            value
                .parse::<usize>()
                .expect("integer FACS_BATCH_SLACK_DIVISOR")
        })
        .unwrap_or(if joint20 { 20 } else { 32 });
    if joint20 {
        assert_eq!(batch_slack_divisor, 20, "joint20 requires a batch slack divisor of 20");
    }
    let verify_runs = env::var("FACS_VERIFY_RUNS")
        .map(|value| value.parse::<usize>().expect("integer FACS_VERIFY_RUNS"))
        .unwrap_or(1);
    let verify_warmups = env::var("FACS_VERIFY_WARMUPS")
        .map(|value| value.parse::<usize>().expect("integer FACS_VERIFY_WARMUPS"))
        .unwrap_or(0);
    assert!(verify_runs > 0, "FACS_VERIFY_RUNS must be positive");
    let verify_thread_counts = match env::var("FACS_VERIFY_THREAD_COUNTS") {
        Ok(value) => {
            let counts = value
                .split(",")
                .map(|count| {
                    let count = count
                        .trim()
                        .parse::<usize>()
                        .expect("comma-separated integers in FACS_VERIFY_THREAD_COUNTS");
                    assert!(count > 0, "verifier thread counts must be positive");
                    Some(count)
                })
                .collect::<Vec<_>>();
            assert!(!counts.is_empty());
            counts
        }
        Err(_) => vec![None],
    };
    #[cfg(feature = "parallel")]
    let default_threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let default_threads = 1;
    #[cfg(not(feature = "parallel"))]
    assert!(verify_thread_counts
        .iter()
        .all(|count| count.unwrap_or(1) == 1));
    let primary_threads = verify_thread_counts
        .last()
        .unwrap()
        .unwrap_or(default_threads);
    let profile_enabled = env::var("FACS_PROFILE").as_deref() == Ok("1");
    println!(
        "FACS_VERIFY_CONFIG,{name},runs={verify_runs},warmups={verify_warmups},thread_counts={},primary_threads={primary_threads},primary_statistic=upper_median,decider_runs=1,decider_threads={default_threads},profile_enabled={profile_enabled}",
        verify_thread_counts
            .iter()
            .map(|count| count.unwrap_or(default_threads).to_string())
            .collect::<Vec<_>>()
            .join("|")
    );
    if profile_enabled && (verify_runs > 1 || verify_warmups > 0 || verify_thread_counts.len() > 1)
    {
        println!("FACS_PROFILE_NOTE,{name},stage traces include all verifier warmups and measured runs; set FACS_PROFILE=0 for timing comparisons");
    }
    let pc = if joint20 {
        let internal_bits = bits.checked_add(8).expect("sampling target fits usize");
        let delta = base.relative_distance(internal_bits).expect("base distance").powi(2);
        FacsPC::with_radius(base, bits, delta / 20.0, 31.0 * delta / 240.0)
    } else {
        FacsPC::with_batch_slack_divisor(base, bits, batch_slack_divisor)
    }
    .expect("valid FACS parameters");
    let resources = pc.single_input_resources().expect("resource estimate");
    let dimensions = pc.code().dimensions();
    let proximity = pc.code().proximity();
    // Report the Figure 6 budget before setup, including memory-only preflights.
    let batch_queries = (proximity.security_bits as f64
        / -(1.0 - proximity.batch_distance_loss / 2.0).log2())
        .ceil() as usize;
    println!("FACS_PARAMETERS,{name},base_message={},base_codeword={},epsilon={},epsilon_b={},source_queries={},batch_queries={},batch_slack_divisor={batch_slack_divisor},sampling_profile={sampling_profile},base_relative_distance={},tensor_relative_distance={},sampling_internal_bits={}",
        dimensions.base_message_len, dimensions.base_codeword_len, proximity.proximity_radius,
        proximity.batch_distance_loss, proximity.query_count.min(dimensions.codeword_len),
        batch_queries.min(dimensions.codeword_len), proximity.base_relative_distance,
        proximity.tensor_relative_distance, proximity.security_bits);
    let gib = (1u128 << 30) as f64;
    let available = available_memory();
    let requested = env::var("FACS_MAX_MEMORY_GIB")
        .ok()
        .map(|v| v.parse::<u128>().expect("integer memory budget") << 30);
    let limit = match (available, requested) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    println!("FACS_PREFLIGHT,{name},log_n={log_n},generator_gib={:.3},resident_gib={:.3},encoding_scratch_gib={:.3},queries_gib={:.3},estimated_peak_gib={:.3},available_gib={:.3}",
        resources.generator_message_bytes as f64/gib, resources.resident_bytes as f64/gib,
        resources.encoding_scratch_bytes as f64/gib, resources.query_storage_bytes as f64/gib,
        resources.estimated_peak_bytes as f64/gib, limit.unwrap_or(0) as f64/gib);
    if env::var("FACS_DRY_RUN").as_deref() == Ok("1") {
        return;
    }
    assert!(
        limit.is_some_and(|limit| resources.estimated_peak_bytes <= limit),
        "insufficient available memory for FACS; use a larger host or a smaller FACS_LOG_SIZE"
    );
    let clock = Instant::now();
    let (vk, setup) = pc.setup().expect("commit generator index");
    let setup_s = clock.elapsed().as_secs_f64();
    println!("FACS_PHASE,{name},setup,{setup_s:.6}");
    assert_eq!(batch_queries, vk.batch_queries());
    let clock = Instant::now();
    let mut message = vec![Fr::from(0u64); 1usize << log_n];
    let input_pattern = env::var("FACS_INPUT").unwrap_or_else(|_| "random".into());
    assert!(matches!(input_pattern.as_str(), "random" | "sequential"));
    let sequential_input = input_pattern == "sequential";
    println!("FACS_INPUT,pattern={input_pattern}");
    // The sequential option matches the folding benchmark input vectors.
    // The default uses deterministic streams independent of worker count.
    #[cfg(feature = "parallel")]
    let iter = message.par_chunks_mut(4096);
    #[cfg(not(feature = "parallel"))]
    let iter = message.chunks_mut(4096);
    iter.enumerate().for_each(|(chunk, values)| {
        if sequential_input {
            for (local, value) in values.iter_mut().enumerate() {
                *value = Fr::from((chunk * 4096 + local + 1) as u64);
            }
        } else {
            let mut rng = StdRng::seed_from_u64(0x46414353 ^ chunk as u64);
            for value in values {
                *value = Fr::rand(&mut rng);
            }
        }
    });
    let mut rng = StdRng::seed_from_u64(0x46414353504f494e);
    let point = (0..log_n)
        .map(|j| {
            if sequential_input {
                Fr::from((2 * j + 3) as u64)
            } else {
                Fr::rand(&mut rng)
            }
        })
        .collect::<Vec<_>>();
    let value = boolean_mle_eval(&message, &point).unwrap();
    let claim = EvalWithPointVec { point, value };
    println!(
        "FACS_PHASE,{name},input,{:.6}",
        clock.elapsed().as_secs_f64()
    );
    let clock = Instant::now();
    let (commitment, state) = pc.commit(message).expect("commit");
    let commit_s = clock.elapsed().as_secs_f64();
    println!("FACS_PHASE,{name},commit,{commit_s:.6}");
    let clock = Instant::now();
    let (proof, prover_timing) = pc
        .prove_with_timing(&vk, &setup, &commitment, &state, &claim)
        .expect("prove");
    let prove_elapsed = clock.elapsed();
    let prove_s = prove_elapsed.as_secs_f64();
    let terminal_witness_handoff_s = prover_timing.terminal_witness_handoff.as_secs_f64();
    let accumulation_prove_s = prove_elapsed
        .checked_sub(prover_timing.terminal_witness_handoff)
        .expect("witness handoff is within prover call")
        .as_secs_f64();
    println!("FACS_PHASE,{name},prove,{prove_s:.6}");
    println!("FACS_PROVER_TIMING,{name},commit_s={commit_s:.9},accumulation_prove_s={accumulation_prove_s:.9},terminal_witness_handoff_s={terminal_witness_handoff_s:.9},total_prove_s={prove_s:.9},accumulation_commit_prove_s={:.9},total_commit_prove_s={:.9},terminal_handoff_kind=owned_message_transfer,terminal_serialization_timed=false",
        commit_s + accumulation_prove_s, commit_s + prove_s);
    // Paper Section 10 separates accumulation V from the final linear D.
    // V returns a pending claim; only V followed by D gives complete acceptance.
    // Verification owns no prover cache. Do not keep the witness/index alive.
    drop(state);
    drop(setup);
    let mut accumulator = None;
    let mut verify_s = 0.0;
    for (configuration, requested_threads) in verify_thread_counts.iter().enumerate() {
        let threads = requested_threads.unwrap_or(default_threads);
        // Pool construction is outside the timing; every pool sees the same proof.
        #[cfg(feature = "parallel")]
        let pool = requested_threads.map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("verifier Rayon pool")
        });
        let verify =
            || FacsPC::<Fr, B>::verify_reduction(&vk, &commitment, &claim, &proof.reduction);
        let verify_once = || {
            #[cfg(feature = "parallel")]
            let result = match &pool {
                Some(pool) => pool.install(&verify),
                None => verify(),
            };
            #[cfg(not(feature = "parallel"))]
            let result = verify();
            result.expect("verify reduction")
        };
        for _ in 0..verify_warmups {
            std::hint::black_box(verify_once());
        }
        let mut samples = Vec::with_capacity(verify_runs);
        for sample in 0..verify_runs {
            let clock = Instant::now();
            let verified = verify_once();
            let elapsed = clock.elapsed().as_secs_f64();
            accumulator = Some(verified);
            samples.push(elapsed);
            println!(
                "FACS_VERIFY_SAMPLE,{name},threads={threads},run={sample},seconds={elapsed:.6}"
            );
        }
        samples.sort_unstable_by(f64::total_cmp);
        let median = samples[samples.len() / 2];
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let primary = configuration + 1 == verify_thread_counts.len();
        println!(
            "FACS_VERIFY_STATS,{name},threads={threads},runs={verify_runs},warmups={verify_warmups},median_s={median:.6},mean_s={mean:.6},min_s={:.6},max_s={:.6},primary={primary}",
            samples[0],
            samples[samples.len() - 1]
        );
        // The last configured pool supplies the existing positional CSV V column.
        if primary {
            verify_s = median;
        }
    }
    let accumulator = accumulator.expect("at least one verified reduction");
    println!("FACS_MATRIX_ACCUMULATION,{name},matrix_claim_count={},matrix_check_location=decide,online_matrix_batch_paths=0", accumulator.matrix_claims.len());
    println!("FACS_PHASE,{name},verify_reduction,{verify_s:.6}");
    let clock = Instant::now();
    let (accepted, decider_timing) = pc
        .decide_with_timing(&accumulator, &proof.decider_message)
        .expect("decide");
    assert!(accepted);
    let decide_s = clock.elapsed().as_secs_f64();
    let message_check_s = decider_timing.message_check.as_secs_f64();
    let matrix_check_s = decider_timing.matrix_check.as_secs_f64();
    println!("FACS_PHASE,{name},final_decide,{decide_s:.6}");
    println!("FACS_DECIDER_TIMING,{name},message_check_s={message_check_s:.9},matrix_check_s={matrix_check_s:.9},total_decide_s={decide_s:.9},matrix_check_kind=exact_component_matrix_mle,terminal_matrix_witness_bytes=0");
    // Preserve the existing positional CSV schema and add explicit paper roles.
    println!("FACS_VERIFICATION,{name},accumulation_verify_s={verify_s:.6},final_decide_s={decide_s:.6},complete_check_s={:.6},accepted=true", verify_s + decide_s);
    // Round-trip serialization and the wrapper are exercised by unit tests.
    // At N=2^30 the decider alone is 16 GiB; count canonical bytes without cloning it.
    let size = proof.reduction.size_breakdown();
    let terminal_witness_bytes = proof.decider_message.compressed_size();
    let full_bytes = size.reduction_bytes + terminal_witness_bytes;
    println!("FACS_PROOF_SIZE_BREAKDOWN,{name},field_element_bytes={},field_message_vectors={},field_message_elements={},field_message_bytes={},root_count={},root_bytes={},query_records={},query_value_elements={},query_value_bytes={},sibling_hashes={},sibling_hash_bytes={},serialization_overhead_bytes={},reduction_bytes={},terminal_witness_bytes={terminal_witness_bytes},full_bytes={full_bytes},primary_proof_bytes={},primary_excludes_terminal_witness=true",
        size.field_element_bytes, size.field_message_vectors, size.field_message_elements,
        size.field_message_bytes, size.root_count, size.root_bytes, size.query_records,
        size.query_value_elements, size.query_value_bytes, size.sibling_hashes,
        size.sibling_hash_bytes, size.serialization_overhead_bytes, size.reduction_bytes,
        size.reduction_bytes);
    println!("FACS_CSV,{name},{log_n},{bits},{setup_s:.6},{commit_s:.6},{prove_s:.6},{verify_s:.6},{decide_s:.6},{},{},true",
        size.reduction_bytes, terminal_witness_bytes);
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(peak) = status.lines().find(|s| s.starts_with("VmHWM:")) {
            println!("FACS_PEAK_RSS,{name},{peak}");
        }
    }
}

fn main() {
    use brakefold::{facs_brakedown::FacsOptimizedBrakedown, qafold::QaCode};
    let log_n = env::var("FACS_LOG_SIZE")
        .map(|s| s.parse::<usize>().expect("integer FACS_LOG_SIZE"))
        .unwrap_or(10);
    let bits = env::var("SECURITY_BITS")
        .map(|s| s.parse::<usize>().expect("integer SECURITY_BITS"))
        .unwrap_or(80);
    let mode = env::var("FACS_CODE").unwrap_or_else(|_| "both".into());
    assert!(
        log_n >= 2 && log_n <= 60 && log_n % 2 == 0,
        "two-wise square tensor requires an even log size"
    );
    assert!(["both", "brakedown", "qa"].contains(&mode.as_str()));
    println!("scheme,backend,log_n,sampling_security_bits,setup_s,commit_s,prove_s,verify_reduction_s,exact_decide_s,reduction_bytes,decider_message_bytes,accepted");
    let mut rng = StdRng::seed_from_u64(0x46414353434f4445);
    if mode == "both" || mode == "brakedown" {
        let base =
            FacsOptimizedBrakedown::<Fr, MerkleTreeParams, ColHasher>::sample(log_n / 2, &mut rng)
                .unwrap();
        println!("FACS_BRAKEDOWN_DEGREES,{:?}", base.sparse_degrees());
        run("brakedown", base, log_n, bits);
    }
    if mode == "both" || mode == "qa" {
        let base = QaCode::<Fr>::sample_systematic(1usize << (log_n / 2), 2, &mut rng).unwrap();
        run("qa", base, log_n, bits);
    }
}
