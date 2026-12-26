//! Complete single-instance BrakeFold benchmark with merged recursion.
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
    pc::BrakefoldPC,
    single_instance::BrakefoldSingleInstanceProof,
};
use digest::Digest;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::{
    borrow::Borrow,
    env, fs,
    io::{self, Write},
    marker::PhantomData,
    time::Instant,
};

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;
type Fr = Mersenne127;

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

fn setting(name: &str, default: usize) -> usize {
    match env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("invalid {name}: {value}")),
        Err(env::VarError::NotPresent) => default,
        Err(error) => panic!("invalid {name}: {error}"),
    }
}

fn main() {
    let log_min = setting("LOG_MIN_SIZE", 20);
    let log_max = setting("LOG_MAX_SIZE", log_min);
    let step = setting("LOG_STEP", 2);
    let columns = setting("BRAKEFOLD_SINGLE_T", 64);
    let security = setting("BRAKEFOLD_SINGLE_SECURITY_BITS", 100);
    let warmups = setting("BRAKEFOLD_SINGLE_VERIFY_WARMUPS", 8);
    let samples = setting("BRAKEFOLD_SINGLE_VERIFY_SAMPLES", 21);
    let batch_size = setting("BRAKEFOLD_SINGLE_VERIFY_BATCH_SIZE", 16);
    assert!(log_min <= log_max && step > 0);
    assert!(columns >= 8 && columns.is_power_of_two());
    assert!(security > 0 && samples > 0 && batch_size > 0);
    assert!(batch_size <= u32::MAX as usize);
    println!("Authenticated BrakeFold single-instance merged opening-plus-Decide benchmark");
    println!("sizes=2^{log_min}..2^{log_max} step={step}");
    println!("field_filter=mersenne127");
    println!("folding_parameter={columns} security_bits={security}");
    println!(
        "RAYON_NUM_THREADS={} rayon_workers={}",
        env::var("RAYON_NUM_THREADS").unwrap_or_default(),
        workers()
    );
    println!(
        "verifier_warmups={warmups} verifier_samples={samples} verifier_batch_size={batch_size}"
    );
    println!("scope=commit plus authenticated merged opening; complete verifier; no cross-instance accumulation");
    println!(
        "setup, witness generation, proof serialization, and proof parsing are reported separately"
    );
    println!("security_scope=sampling_target_not_an_equal_total_soundness_certificate");
    println!("SINGLE_INSTANCE_CSV_HEADER,log_2 p,Label num,num,Commit time(s),Opening+Decide time (s),Proof bytes,Verifier time (ms),Field,Provenance,Threads,Folding parameter,Query security bits,Setup time(s),Serialize time(s),Parse time(s),Verifier accepted");
    flush();
    for log_witness in (log_min..=log_max).step_by(step) {
        run(log_witness, columns, security, warmups, samples, batch_size);
    }
}

fn run(
    log_witness: usize,
    columns: usize,
    security: usize,
    warmups: usize,
    samples: usize,
    batch_size: usize,
) {
    let n = 1usize
        .checked_shl(log_witness.try_into().unwrap())
        .expect("witness size overflow");
    assert!(n >= columns && n % columns == 0);
    let rows = n / columns;
    let alpha_inv: usize = 4;
    let stride = columns.ilog2() as usize - alpha_inv.ilog2() as usize;
    let default = BenchPP::default();
    let setup_log = (default.log_rs_n..=log_witness + 16)
        .find(|&log| {
            BenchPP::new(
                log,
                default.log_rs_n,
                alpha_inv,
                default.beta_inv,
                default.rate_inv,
                security,
            )
            .matrix_dimensions()
            .1 == rows
        })
        .expect("witness too small for the selected query budget; use LOG_MIN_SIZE=20 or larger");
    let pc = BenchPC::new(n, stride, alpha_inv);
    let mut rng = StdRng::seed_from_u64(0);
    println!("run_start field=Mersenne127 witness=2^{log_witness}={n} extension_degree=1");
    let started = Instant::now();
    let mut pp = BenchPP::new(
        setup_log,
        default.log_rs_n,
        alpha_inv,
        default.beta_inv,
        default.rate_inv,
        security,
    );
    pp.setup(&mut rng);
    brakefold::gen_reduce::populate_h_roots::<Fr, MerkleTreeParams, ColHasher>(&mut pp).unwrap();
    let setup_time = started.elapsed();
    assert_eq!(pp.matrix_dimensions().1, rows);
    println!(
        "setup_completed time={:.9}s sparse_levels={} top_rows={} columns={} terminal_rows={}",
        setup_time.as_secs_f64(),
        pp.a_mats.len(),
        rows,
        columns,
        BrakedownCode::<Fr, MerkleTreeParams, ColHasher>::message_len_from_level(
            &pp,
            pp.a_mats.len()
        )
        .unwrap()
    );
    println!(
        "BRAKEFOLD_PARAMETERS,security_bits={},cn={:?},dn={:?}",
        pp.security_param, pp.cn_dict, pp.dn_dict
    );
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

    flush();

    let started = Instant::now();
    let encoded_rows =
        BrakedownCode::<Fr, MerkleTreeParams, ColHasher>::codeword_len_from_level(&pp, 0).unwrap();
    let capacity = encoded_rows
        .checked_mul(columns)
        .expect("codeword size overflow");
    let mut witness = Vec::with_capacity(capacity);
    witness.resize(n, Fr::from(0u64));
    #[cfg(feature = "parallel")]
    witness
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = Fr::from(i as u64 + 1));
    #[cfg(not(feature = "parallel"))]
    witness
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = Fr::from(i as u64 + 1));
    let point = (0..log_witness)
        .map(|i| Fr::from((2 * i + 3) as u64))
        .collect::<Vec<_>>();
    let expected_value = index_witness_value(&point);
    println!(
        "witness_and_point_generated time={:.9}s",
        started.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
    let commit_time = started.elapsed();
    println!("commit_completed time={:.9}s", commit_time.as_secs_f64());
    flush();
    let started = Instant::now();
    let (claimed_value, proof) = pc
        .open_single_instance(&pp, &commitment, &point, cache)
        .unwrap();
    let opening_time = started.elapsed();
    assert_eq!(
        claimed_value, expected_value,
        "opening must match independent coefficient evaluation"
    );
    println!(
        "merged_open_completed time={:.9}s",
        opening_time.as_secs_f64()
    );
    println!(
        "statement root={} point={} value={}",
        hex(&commitment.root),
        canonical_hex(&point),
        canonical_hex(&claimed_value)
    );
    flush();

    let expected_bytes = proof.encoded_len();
    let started = Instant::now();
    let bytes = proof.to_bytes().unwrap();
    let serialize_time = started.elapsed();
    assert_eq!(bytes.len(), expected_bytes);
    drop(proof);
    let started = Instant::now();
    let proof = BrakefoldSingleInstanceProof::<Fr, MerkleTreeParams>::from_bytes(&bytes).unwrap();
    let parse_time = started.elapsed();
    assert_eq!(
        proof.to_bytes().unwrap(),
        bytes,
        "canonical proof must round trip exactly"
    );
    println!(
        "proof_wire bytes={} kib={:.9} serialize={:.9}s parse={:.9}s",
        bytes.len(),
        bytes.len() as f64 / 1024.0,
        serialize_time.as_secs_f64(),
        parse_time.as_secs_f64()
    );
    let proof_bytes = bytes.len();
    drop(bytes);
    for _ in 0..warmups {
        assert!(pc
            .verify_single_instance(&pp, &commitment, &point, claimed_value, &proof)
            .unwrap());
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let started = Instant::now();
        for _ in 0..batch_size {
            assert!(pc
                .verify_single_instance(&pp, &commitment, &point, claimed_value, &proof)
                .unwrap());
        }
        times.push(started.elapsed() / batch_size as u32);
    }
    times.sort_unstable();
    let median = times[times.len() / 2];
    println!("verification_completed median={:.9}s min={:.9}s max={:.9}s samples={samples} batch_size={batch_size} result=true",
        median.as_secs_f64(), times[0].as_secs_f64(), times[times.len()-1].as_secs_f64());
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status
            .lines()
            .filter(|line| line.starts_with("VmHWM:") || line.starts_with("VmRSS:"))
        {
            println!("memory {line}");
        }
    }
    println!("SINGLE_INSTANCE_CSV,127,$2^{{{log_witness}}}$,{n},{:.9},{:.9},{proof_bytes},{:.9},Mersenne127,measured_authenticated_merged_single_instance_brakefold,{},{columns},{security},{:.9},{:.9},{:.9},true",
        commit_time.as_secs_f64(), opening_time.as_secs_f64(), median.as_secs_f64()*1000.0,
        workers(), setup_time.as_secs_f64(), serialize_time.as_secs_f64(), parse_time.as_secs_f64());
    flush();
}

// Coefficients are index+1, with xi=[1,x] and the first variable most significant.
fn index_witness_value(point: &[Fr]) -> Fr {
    let one = Fr::from(1u64);
    let mut prefix = vec![one; point.len() + 1];
    let mut suffix = vec![one; point.len() + 1];
    for i in 0..point.len() {
        prefix[i + 1] = prefix[i] * (one + point[i]);
    }
    for i in (0..point.len()).rev() {
        suffix[i] = suffix[i + 1] * (one + point[i]);
    }
    let mut value = prefix[point.len()];
    for (i, x) in point.iter().enumerate() {
        value += Fr::from(1u64 << (point.len() - 1 - i)) * *x * prefix[i] * suffix[i + 1];
    }
    value
}
fn canonical_hex<T: CanonicalSerialize>(value: &T) -> String {
    let mut out = Vec::new();
    value.serialize_compressed(&mut out).unwrap();
    hex(&out)
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn workers() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}
fn flush() {
    io::stdout().flush().unwrap();
}
