// Isolated locality probe; excluded from the frozen N30 source bundle.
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

use brakefold::facs::{FacsBaseCode, FacsTensorCode};
use brakefold::facs_brakedown::FacsOptimizedBrakedown;
use brakefold::qafold::QaCode;
use rayon::prelude::*;

// This candidate is diagnostic only; production tensor encoding is unchanged.
// Disjoint blocks of output rows follow build_generator_index's tile layout.
fn transpose_into(input: &[Fr], output: &mut [Fr], rows: usize, cols: usize) {
    assert_eq!(input.len(), rows.checked_mul(cols).unwrap());
    assert_eq!(input.len(), output.len());
    const TILE: usize = 32;
    output.par_chunks_mut(TILE * rows).enumerate().for_each(|(block, dest)| {
        let output_rows = dest.len() / rows;
        for row_start in (0..rows).step_by(TILE) {
            for row in row_start..(row_start + TILE).min(rows) {
                let input_start = row * cols + block * TILE;
                for local in 0..output_rows {
                    dest[local * rows + row] = input[input_start + local];
                }
            }
        }
    });
}

fn blocked_encode<B: FacsBaseCode<Fr>>(
    code: &FacsTensorCode<Fr, B>,
    message: &[Fr],
) -> Result<Vec<Fr>, poly_commit::Error> {
    let d = code.dimensions();
    let k = d.base_message_len;
    let n = d.base_codeword_len;
    let mut transposed_input = vec![Fr::from(0u64); message.len()];
    transpose_into(message, &mut transposed_input, k, k);

    let mut first_pass = vec![Fr::from(0u64); k * n];
    first_pass.par_chunks_mut(n).zip(transposed_input.par_chunks(k))
        .try_for_each(|(out, row)| code.base_code().encode_into(row, out))?;
    drop(transposed_input);

    let mut second_messages = vec![Fr::from(0u64); k * n];
    transpose_into(&first_pass, &mut second_messages, k, n);
    drop(first_pass);

    let mut output = vec![Fr::from(0u64); d.codeword_len];
    output.par_chunks_mut(n).zip(second_messages.par_chunks(k))
        .try_for_each(|(out, row)| code.base_code().encode_into(row, out))?;
    Ok(output)
}

fn probe<B: FacsBaseCode<Fr>>(name: &str, base: B, log_n: usize) {
    let code = FacsTensorCode::new(base, 95, 0.0).unwrap();
    let message = (0..1usize << log_n)
        .into_par_iter()
        .map(|i| Fr::from(i as u64 + 1))
        .collect::<Vec<_>>();
    for round in 0..2 {
        let (current, candidate, current_s, blocked_s) = if round == 0 {
            let clock = Instant::now();
            let current = code.encode(&message).unwrap();
            let current_s = clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            let candidate = blocked_encode(&code, &message).unwrap();
            (current, candidate, current_s, clock.elapsed().as_secs_f64())
        } else {
            let clock = Instant::now();
            let candidate = blocked_encode(&code, &message).unwrap();
            let blocked_s = clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            let current = code.encode(&message).unwrap();
            (current, candidate, clock.elapsed().as_secs_f64(), blocked_s)
        };
        assert_eq!(current.len(), candidate.len());
        assert!(current.par_iter().zip(candidate.par_iter()).all(|(a, b)| a == b));
        let d = code.dimensions();
        let scratch = (d.base_message_len * d.base_codeword_len + d.codeword_len)
            * std::mem::size_of::<Fr>();
        println!(
            "TENSOR_LOCALITY_PROBE,backend={name},log_n={log_n},round={round},order={},threads={},current_s={current_s:.9},blocked_s={blocked_s:.9},speedup={:.6},all_symbols_equal=true,symbols={},candidate_main_peak_scratch_bytes={scratch}",
            if round == 0 { "current_then_blocked" } else { "blocked_then_current" },
            rayon::current_num_threads(), current_s / blocked_s, current.len(),
        );
    }
}

fn main() {
    let log_n = env::var("PROBE_LOG_N").unwrap_or_else(|_| "22".into())
        .parse::<usize>().unwrap();
    assert!(matches!(log_n, 22 | 24));
    let mut rng = StdRng::seed_from_u64(0x4641_4353_5452_414e);
    let base = FacsOptimizedBrakedown::<Fr, MerkleTreeParams, ColHasher>::sample(log_n / 2, &mut rng).unwrap();
    println!("TENSOR_LOCALITY_CONFIG,input=sequential,base_field=Mersenne127,brakedown_sparse_degrees={:?},tile=32,measurement_scope=tensor_encode_only", base.sparse_degrees());
    probe("brakedown", base, log_n);
    let base = QaCode::<Fr>::sample_systematic(1 << (log_n / 2), 2, &mut rng).unwrap();
    probe("qa", base, log_n);
}
