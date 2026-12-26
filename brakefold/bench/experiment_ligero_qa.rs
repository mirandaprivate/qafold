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
use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    PrimeField,
};
use ark_serialize::{CanonicalSerialize, Compress};
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use blake2::Blake2s256;
use brakefold::pc_brakedown::{BrakedownCommitment, BrakedownProof, QaLigeroPC, QaLigeroPP};
use digest::Digest;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
struct Mersenne127Config;

type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

#[derive(Clone, Debug, Default)]
struct BenchSponge {
    state: Vec<u8>,
    counter: u64,
    squeezing: bool,
}

impl BenchSponge {
    fn squeeze_block(&mut self) -> Vec<u8> {
        if !self.squeezing {
            let mut hasher = Blake2s256::new();
            hasher.update(b"ligero-qa-bench-sponge-state");
            hasher.update((self.state.len() as u64).to_le_bytes());
            hasher.update(&self.state);
            self.state = hasher.finalize().to_vec();
            self.counter = 0;
            self.squeezing = true;
        }
        let mut hasher = Blake2s256::new();
        hasher.update(b"ligero-qa-bench-sponge-output");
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
        let mut output = Vec::with_capacity(num_bytes);
        while output.len() < num_bytes {
            output.extend_from_slice(&self.squeeze_block());
        }
        output.truncate(num_bytes);
        output
    }

    fn squeeze_bits(&mut self, num_bits: usize) -> Vec<bool> {
        let bytes = self.squeeze_bytes(num_bits.div_ceil(8));
        let mut output = Vec::with_capacity(num_bits);
        for byte in bytes {
            for bit in 0..8 {
                if output.len() == num_bits {
                    return output;
                }
                output.push(((byte >> bit) & 1) == 1);
            }
        }
        output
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
                let bits = match size {
                    FieldElementSize::Full => F::MODULUS_BIT_SIZE as usize,
                    FieldElementSize::Truncated(bits) => *bits,
                };
                F::from_le_bytes_mod_order(&self.squeeze_bytes(bits.div_ceil(8)))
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

type ColHasher = FieldToBytesHasher<Fr, Blake2s256>;
type BenchPC = QaLigeroPC<Fr, MerkleTreeParams, ColHasher>;

fn main() {
    let cli_log_max = env::args().nth(1).and_then(|value| value.parse().ok());
    let log_min = env_usize("LOG_MIN_SIZE").unwrap_or(20);
    let log_max = env_usize("LOG_MAX_SIZE").or(cli_log_max).unwrap_or(log_min);
    let log_step = env_usize("LOG_STEP").unwrap_or(2);
    let verify_warmups = env_usize("LIGERO_QA_VERIFY_WARMUPS").unwrap_or(1);
    let verify_samples = env_usize("LIGERO_QA_VERIFY_SAMPLES").unwrap_or(5);
    let verify_batch_size = env_usize("LIGERO_QA_VERIFY_BATCH_SIZE").unwrap_or(1);
    assert!(log_max >= log_min);
    assert!(log_step > 0);
    assert!(verify_samples > 0);
    assert!(verify_batch_size > 0);

    println!(
        "Ligero-style QA benchmark: threads={}, sizes=2^{}..2^{}, step={}, verify_warmups={}, verify_samples={}, verify_batch_size={}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string()),
        log_min,
        log_max,
        log_step,
        verify_warmups,
        verify_samples,
        verify_batch_size,
    );
    for log_witness in (log_min..=log_max).step_by(log_step) {
        run_one(
            log_witness,
            verify_warmups,
            verify_samples,
            verify_batch_size,
        );
    }
}

fn run_one(
    log_witness: usize,
    verify_warmups: usize,
    verify_samples: usize,
    verify_batch_size: usize,
) {
    let witness_len = 1usize
        .checked_shl(log_witness as u32)
        .expect("witness size overflows");
    let mut rng = StdRng::seed_from_u64(0x4c49_4745_524f_5141 ^ log_witness as u64);
    let setup_start = Instant::now();
    let pp = QaLigeroPP::setup(witness_len, 2, 100, &mut rng).unwrap();
    let setup_time = setup_start.elapsed();

    #[cfg(feature = "parallel")]
    let coeffs = (0..witness_len)
        .into_par_iter()
        .map(|index| Fr::from(index as u64 + 1))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let coeffs = (0..witness_len)
        .map(|index| Fr::from(index as u64 + 1))
        .collect::<Vec<_>>();
    let point = (0..log_witness)
        .map(|index| Fr::from((2 * index + 3) as u64))
        .collect::<Vec<_>>();
    let value = evaluate_row_major_mle(&coeffs, pp.n_rows, pp.n_cols, &point);

    let commit_start = Instant::now();
    let (commitment, state) = BenchPC::commit(&pp, &coeffs, &(), &(), &()).unwrap();
    let commit_time = commit_start.elapsed();

    let mut open_sponge = BenchSponge::default();
    let open_start = Instant::now();
    let proof = BenchPC::open(&pp, &commitment, &point, &mut open_sponge, &state).unwrap();
    let open_time = open_start.elapsed();
    let proof_bytes = proof_size(&proof);

    assert!(verify_once(&pp, &commitment, &point, value, &proof));
    let verifier_time = benchmark_verifier(
        &pp,
        &commitment,
        &point,
        value,
        &proof,
        verify_warmups,
        verify_samples,
        verify_batch_size,
    );
    let peak_mib = peak_memory_mib().unwrap_or(f64::NAN);

    println!();
    println!("Ligero-Style (QA Code) experiment for 2^{log_witness}");
    println!("matrix shape: {} x {}", pp.n_rows, pp.n_cols);
    println!("QA codeword rows: {}", commitment.n_ext_cols);
    println!(
        "QA relative distance: {:.12}",
        pp.distance_bound.relative_distance
    );
    println!("queries: {}", pp.num_query);
    println!("setup time: {}", format_duration(setup_time));
    println!("commit time: {}", format_duration(commit_time));
    println!("open time: {}", format_duration(open_time));
    println!("proof size: {proof_bytes} bytes");
    println!("median verifier time: {}", format_duration(verifier_time));
    println!("peak memory: {peak_mib:.2} MiB");
    println!(
        "LIGERO_QA_CSV,$2^{{{log_witness}}}$,{witness_len},{:.9},{:.9},{:.6},{:.6},measured_end_to_end,{:.12},{},{},{},{},{:.6},{:.2}",
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_bytes as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1000.0,
        pp.distance_bound.relative_distance,
        pp.num_query,
        pp.n_rows,
        pp.n_cols,
        commitment.n_ext_cols,
        setup_time.as_secs_f64(),
        peak_mib,
    );
}

fn verify_once(
    pp: &QaLigeroPP<Fr>,
    commitment: &BrakedownCommitment<MerkleTreeParams>,
    point: &[Fr],
    value: Fr,
    proof: &BrakedownProof<Fr, MerkleTreeParams>,
) -> bool {
    let mut sponge = BenchSponge::default();
    BenchPC::verify(
        pp,
        commitment,
        point,
        value,
        proof,
        &mut sponge,
        &(),
        &(),
        &(),
    )
    .unwrap()
}

fn benchmark_verifier(
    pp: &QaLigeroPP<Fr>,
    commitment: &BrakedownCommitment<MerkleTreeParams>,
    point: &[Fr],
    value: Fr,
    proof: &BrakedownProof<Fr, MerkleTreeParams>,
    warmups: usize,
    samples: usize,
    batch_size: usize,
) -> Duration {
    for _ in 0..warmups {
        assert!(verify_once(pp, commitment, point, value, proof));
    }
    let mut measurements = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..batch_size {
            assert!(verify_once(pp, commitment, point, value, proof));
        }
        measurements.push(start.elapsed().as_secs_f64() / batch_size as f64);
    }
    measurements.sort_by(f64::total_cmp);
    Duration::from_secs_f64(measurements[measurements.len() / 2])
}

fn evaluate_row_major_mle(coeffs: &[Fr], n_rows: usize, n_cols: usize, point: &[Fr]) -> Fr {
    let col_log = n_cols.ilog2() as usize;
    let col_weights = tensor_vec(&point[..col_log]);
    let row_weights = tensor_vec(&point[col_log..]);
    #[cfg(feature = "parallel")]
    {
        (0..n_rows)
            .into_par_iter()
            .map(|row| {
                let row_weight = row_weights[row];
                (0..n_cols)
                    .map(|col| coeffs[row * n_cols + col] * row_weight * col_weights[col])
                    .sum::<Fr>()
            })
            .sum()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n_rows)
            .map(|row| {
                let row_weight = row_weights[row];
                (0..n_cols)
                    .map(|col| coeffs[row * n_cols + col] * row_weight * col_weights[col])
                    .sum::<Fr>()
            })
            .sum()
    }
}

fn tensor_vec<F: PrimeField>(values: &[F]) -> Vec<F> {
    let mut layer = vec![F::one()];
    for value in values {
        let mut next = Vec::with_capacity(layer.len() * 2);
        next.extend(layer.iter().map(|item| *item * (F::one() - *value)));
        next.extend(layer.iter().map(|item| *item * *value));
        layer = next;
    }
    layer
}

fn proof_size<F, C>(proof: &BrakedownProof<F, C>) -> usize
where
    F: PrimeField + CanonicalSerialize + Sync,
    C: Config,
    C::InnerDigest: CanonicalSerialize + Sync,
    C::LeafDigest: CanonicalSerialize + Sync,
{
    let prefix_size = 24;
    #[cfg(feature = "parallel")]
    {
        let path_size = proof
            .paths
            .par_iter()
            .map(|path| path.serialized_size(Compress::Yes))
            .sum::<usize>();
        let v_size = proof
            .v
            .par_iter()
            .map(|value| value.serialized_size(Compress::Yes))
            .sum::<usize>();
        let rows_size = proof
            .columns
            .par_iter()
            .map(|row| {
                8 + row
                    .iter()
                    .map(|value| value.serialized_size(Compress::Yes))
                    .sum::<usize>()
            })
            .sum::<usize>();
        prefix_size + path_size + v_size + rows_size
    }
    #[cfg(not(feature = "parallel"))]
    {
        let path_size = proof
            .paths
            .iter()
            .map(|path| path.serialized_size(Compress::Yes))
            .sum::<usize>();
        let v_size = proof
            .v
            .iter()
            .map(|value| value.serialized_size(Compress::Yes))
            .sum::<usize>();
        let rows_size = proof
            .columns
            .iter()
            .map(|row| {
                8 + row
                    .iter()
                    .map(|value| value.serialized_size(Compress::Yes))
                    .sum::<usize>()
            })
            .sum::<usize>();
        prefix_size + path_size + v_size + rows_size
    }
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
