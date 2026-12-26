use std::{
    borrow::Borrow,
    env, fs,
    marker::PhantomData,
    time::{Duration, Instant},
};

use ark_crypto_primitives::{
    crh::{CRHScheme, TwoToOneCRHScheme},
    merkle_tree::{Config, IdentityDigestConverter},
    sponge::{Absorb, CryptographicSponge, FieldElementSize},
};
#[cfg(not(feature = "parallel"))]
use ark_ff::Zero;
use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    PrimeField,
};
use ark_serialize::CanonicalSerialize;
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use blake2::Blake2s256;
use brakefold::{
    code::BrakedownPP,
    pc_brakedown::{BrakedownCommitment, BrakedownPC, BrakedownProof},
};
use digest::Digest;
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

#[derive(Clone, Debug, Default)]
struct BenchSponge {
    state: Vec<u8>,
    counter: u64,
    squeezing: bool,
}

impl BenchSponge {
    fn begin_squeeze(&mut self) {
        if self.squeezing {
            return;
        }

        let mut hasher = Blake2s256::new();
        hasher.update(b"brakefold-bench-sponge-state");
        hasher.update((self.state.len() as u64).to_le_bytes());
        hasher.update(&self.state);
        self.state = hasher.finalize().to_vec();
        self.counter = 0;
        self.squeezing = true;
    }

    fn squeeze_block(&mut self) -> Vec<u8> {
        self.begin_squeeze();
        let mut hasher = Blake2s256::new();
        hasher.update(b"brakefold-bench-sponge-output");
        hasher.update(&self.state);
        hasher.update(self.counter.to_le_bytes());
        self.counter += 1;
        hasher.finalize().to_vec()
    }
}

impl CryptographicSponge for BenchSponge {
    type Config = ();

    fn new(_: &Self::Config) -> Self {
        Self::default()
    }

    fn absorb(&mut self, input: &impl Absorb) {
        let bytes = input.to_sponge_bytes_as_vec();
        self.state
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.state.extend_from_slice(&bytes);
        self.counter = 0;
        self.squeezing = false;
    }

    fn squeeze_bytes(&mut self, num_bytes: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(num_bytes);
        while out.len() < num_bytes {
            out.extend_from_slice(&self.squeeze_block());
        }
        out.truncate(num_bytes);
        out
    }

    fn squeeze_bits(&mut self, num_bits: usize) -> Vec<bool> {
        let bytes = self.squeeze_bytes(num_bits.div_ceil(8));
        let mut bits = Vec::with_capacity(num_bits);
        for byte in bytes {
            for bit in 0..8 {
                if bits.len() == num_bits {
                    return bits;
                }
                bits.push(((byte >> bit) & 1) == 1);
            }
        }
        bits
    }

    fn squeeze_field_elements<F: PrimeField>(&mut self, num_elements: usize) -> Vec<F> {
        let num_bytes = (F::MODULUS_BIT_SIZE as usize).div_ceil(8);
        (0..num_elements)
            .map(|_| F::from_le_bytes_mod_order(&self.squeeze_bytes(num_bytes)))
            .collect()
    }

    fn squeeze_field_elements_with_sizes<F: PrimeField>(
        &mut self,
        sizes: &[FieldElementSize],
    ) -> Vec<F> {
        sizes
            .iter()
            .map(|size| {
                let num_bits = match size {
                    FieldElementSize::Full => F::MODULUS_BIT_SIZE as usize,
                    FieldElementSize::Truncated(num_bits) => *num_bits,
                };
                F::from_le_bytes_mod_order(&self.squeeze_bytes(num_bits.div_ceil(8)))
            })
            .collect()
    }
}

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
type BenchPC = BrakedownPC<Fr, MerkleTreeParams, ColHasher>;
type BenchPP = BrakedownPP<Fr, MerkleTreeParams, ColHasher>;

fn main() {
    let mut numeric_args = env::args()
        .skip(1)
        .filter_map(|arg| arg.parse::<usize>().ok());
    let cli_log_max = numeric_args.next();
    let log_rs_n = numeric_args.next().unwrap_or(8);
    let (log_min_size, log_max_size, log_step) = log_sweep_bounds(cli_log_max, 20);

    for num_vars in (log_min_size..=log_max_size).step_by(log_step) {
        print_run_separator("Brakedown PC Experiment", num_vars);
        run_one(num_vars, log_rs_n);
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

fn run_one(num_vars: usize, log_rs_n: usize) {
    let mut rng = StdRng::seed_from_u64(0);
    let mut pp = BenchPP::new(num_vars, log_rs_n, 4, 8, 2, 100);
    let setup_start = Instant::now();
    pp.setup(&mut rng);
    let setup_time = setup_start.elapsed();
    let memory_after_setup = memory_usage();

    #[cfg(feature = "parallel")]
    let coeffs = (0..(1usize << num_vars))
        .into_par_iter()
        .map(|idx| Fr::from((idx as u64).wrapping_add(1)))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let coeffs = (0..(1usize << num_vars))
        .map(|idx| Fr::from((idx as u64).wrapping_add(1)))
        .collect::<Vec<_>>();
    let (n_rows, n_cols) = BenchPC::matrix_dimensions(&pp, coeffs.len()).unwrap();
    let point_len = n_cols.ilog2() as usize + n_rows.ilog2() as usize;
    #[cfg(feature = "parallel")]
    let point = (0..point_len)
        .into_par_iter()
        .map(|idx| Fr::from((2 * idx + 3) as u64))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let point = (0..point_len)
        .map(|idx| Fr::from((2 * idx + 3) as u64))
        .collect::<Vec<_>>();
    let value = evaluate_row_major_mle(&coeffs, n_rows, n_cols, &point);

    let commit_start = Instant::now();
    let (commitment, state) = BenchPC::commit(&pp, &coeffs, &(), &(), &()).unwrap();
    let commit_time = commit_start.elapsed();
    let commit_size = commitment_size(&commitment);
    let memory_after_commit = memory_usage();

    let mut open_sponge = BenchSponge::default();
    let open_start = Instant::now();
    let proof = BenchPC::open(&pp, &commitment, &point, &mut open_sponge, &state).unwrap();
    let open_time = open_start.elapsed();
    let proof_size = proof_size(&proof);
    let memory_after_open = memory_usage();

    let mut verify_sponge = BenchSponge::default();
    let verify_start = Instant::now();
    let verified = BenchPC::verify(
        &pp,
        &commitment,
        &point,
        value,
        &proof,
        &mut verify_sponge,
        &(),
        &(),
        &(),
    )
    .unwrap();
    let verify_time = verify_start.elapsed();
    assert!(verified, "Brakedown verifier rejected the benchmark proof");
    let memory_after_verify = memory_usage();

    println!("Brakedown PC experiment");
    println!("num variables: 2^{num_vars}");
    println!("polynomial length: {}", coeffs.len());
    println!("message matrix shape: {} x {}", n_rows, n_cols);
    println!("codeword rows: {}", commitment.n_ext_cols);
    println!("queries: {}", pp.num_query);
    println!("setup time: {}", format_duration(setup_time));
    println!("commit time: {}", format_duration(commit_time));
    println!("commit size: {commit_size} bytes");
    println!("open time: {}", format_duration(open_time));
    println!("verify time: {}", format_duration(verify_time));
    println!("proof size: {proof_size} bytes");
    println!("verify result: {verified}");
    print_memory("memory after setup", memory_after_setup);
    print_memory("memory after commit", memory_after_commit);
    print_memory("memory after open", memory_after_open);
    print_memory("memory after verify", memory_after_verify);
}

fn evaluate_row_major_mle(coeffs: &[Fr], n_rows: usize, n_cols: usize, point: &[Fr]) -> Fr {
    let col_log = n_cols.ilog2() as usize;
    let row_log = n_rows.ilog2() as usize;
    assert_eq!(point.len(), col_log + row_log, "point length mismatch");

    let col_weights = tensor_vec(&point[..col_log]);
    let row_weights = tensor_vec(&point[col_log..]);
    #[cfg(feature = "parallel")]
    {
        return (0..n_rows)
            .into_par_iter()
            .map(|row| {
                let row_weight = row_weights[row];
                (0..n_cols)
                    .map(|col| {
                        let coeff = coeffs.get(row * n_cols + col).copied().unwrap_or_default();
                        coeff * row_weight * col_weights[col]
                    })
                    .sum::<Fr>()
            })
            .sum();
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut value = Fr::zero();
        for row in 0..n_rows {
            let row_weight = row_weights[row];
            for col in 0..n_cols {
                let coeff = coeffs.get(row * n_cols + col).copied().unwrap_or_default();
                value += coeff * row_weight * col_weights[col];
            }
        }
        value
    }
}

fn tensor_vec<F: PrimeField>(values: &[F]) -> Vec<F> {
    let mut layer = vec![F::one()];
    for value in values {
        let mut next_layer = Vec::with_capacity(layer.len() * 2);
        for item in &layer {
            next_layer.push(*item * (F::one() - *value));
        }
        for item in &layer {
            next_layer.push(*item * *value);
        }
        layer = next_layer;
    }
    layer
}

fn commitment_size<C>(commitment: &BrakedownCommitment<C>) -> usize
where
    C: Config,
    C::InnerDigest: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(commitment.n_rows as u64).to_le_bytes());
    bytes.extend_from_slice(&(commitment.n_cols as u64).to_le_bytes());
    bytes.extend_from_slice(&(commitment.n_ext_cols as u64).to_le_bytes());
    commitment.root.serialize_compressed(&mut bytes).unwrap();
    bytes.len()
}

fn proof_size<F, C>(proof: &BrakedownProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let prefix_size = 8 + 8 + 8;
    #[cfg(feature = "parallel")]
    {
        let path_size = proof.paths.par_iter().map(serialized_size).sum::<usize>();
        let v_size = proof.v.par_iter().map(serialized_size).sum::<usize>();
        let columns_size = proof
            .columns
            .par_iter()
            .map(|column| 8 + column.iter().map(serialized_size).sum::<usize>())
            .sum::<usize>();
        return prefix_size + path_size + v_size + columns_size;
    }
    #[cfg(not(feature = "parallel"))]
    {
        let path_size = proof.paths.iter().map(serialized_size).sum::<usize>();
        let v_size = proof.v.iter().map(serialized_size).sum::<usize>();
        let columns_size = proof
            .columns
            .iter()
            .map(|column| 8 + column.iter().map(serialized_size).sum::<usize>())
            .sum::<usize>();
        prefix_size + path_size + v_size + columns_size
    }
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

fn parse_status_kib(value: &str) -> Option<usize> {
    value
        .split_whitespace()
        .next()
        .and_then(|number| number.parse::<usize>().ok())
}

fn print_memory(label: &str, usage: Option<(usize, usize)>) {
    match usage {
        Some((rss, peak)) => println!(
            "{label}: rss {:.2} MiB, peak rss {:.2} MiB",
            rss as f64 / 1024.0,
            peak as f64 / 1024.0
        ),
        None => println!("{label}: unavailable"),
    }
}

fn format_duration(duration: Duration) -> String {
    format!("{:.6} s", duration.as_secs_f64())
}
