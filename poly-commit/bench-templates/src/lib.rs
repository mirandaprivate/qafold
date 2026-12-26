use ark_crypto_primitives::{
    crh::{sha256::digest::Digest, CRHScheme, TwoToOneCRHScheme},
    sponge::{Absorb, CryptographicSponge, FieldElementSize},
};
use ark_ff::PrimeField;
use ark_poly::Polynomial;
use ark_serialize::{CanonicalSerialize, Compress};
use ark_std::{test_rng, vec::Vec, UniformRand};
use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng};

use core::time::Duration;
use std::{borrow::Borrow, marker::PhantomData, time::Instant};

use poly_commit::{LabeledPolynomial, PolynomialCommitment};

pub use criterion::*;
pub use paste::paste;

/// Measure the time cost of `method` (i.e., commit/open/verify) of a
/// multilinear PCS for all `num_vars` specified in `nv_list`.
/// `rand_poly` is a function that outputs a random multilinear polynomial.
/// `rand_point` is a function that outputs a random point in the domain of polynomial.
pub fn bench_pcs_method<F: PrimeField, P: Polynomial<F>, PCS: PolynomialCommitment<F, P>>(
    c: &mut Criterion,
    nv_list: Vec<usize>,
    msg: &str,
    method: impl Fn(
        &PCS::CommitterKey,
        &PCS::VerifierKey,
        usize,
        fn(usize, &mut ChaCha20Rng) -> P,
        fn(usize, &mut ChaCha20Rng) -> P::Point,
    ) -> Duration,
    rand_poly: fn(usize, &mut ChaCha20Rng) -> P,
    rand_point: fn(usize, &mut ChaCha20Rng) -> P::Point,
) {
    let mut group = c.benchmark_group(msg);

    for num_vars in nv_list {
        let pp = PCS::setup(num_vars, Some(num_vars), &mut test_rng()).unwrap();
        let (ck, vk) = PCS::trim(&pp, num_vars, num_vars, None).unwrap();

        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, num_vars| {
                b.iter_custom(|i| {
                    let mut time = Duration::from_nanos(0);
                    for _ in 0..i {
                        time += method(&ck, &vk, *num_vars, rand_poly, rand_point);
                    }
                    time
                });
            },
        );
    }

    group.finish();
}

/// Report the time cost of a commitment
pub fn commit<F: PrimeField, P: Polynomial<F>, PCS: PolynomialCommitment<F, P>>(
    ck: &PCS::CommitterKey,
    _vk: &PCS::VerifierKey,
    num_vars: usize,
    rand_poly: fn(usize, &mut ChaCha20Rng) -> P,
    _rand_point: fn(usize, &mut ChaCha20Rng) -> P::Point,
) -> Duration {
    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

    let labeled_poly = LabeledPolynomial::new(
        "test".to_string(),
        rand_poly(num_vars, &mut rng),
        None,
        None,
    );

    let start = Instant::now();
    let (_, _) = PCS::commit(&ck, [&labeled_poly], Some(&mut test_rng())).unwrap();
    start.elapsed()
}

/// Report the size of a commitment
pub fn commitment_size<F, P, PCS>(
    num_vars: usize,
    rand_poly: fn(usize, &mut ChaCha20Rng) -> P,
    _rand_point: fn(usize, &mut ChaCha20Rng) -> P::Point,
) -> usize
where
    F: PrimeField,
    P: Polynomial<F>,
    PCS: PolynomialCommitment<F, P>,
{
    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

    let pp = PCS::setup(num_vars, Some(num_vars), &mut test_rng()).unwrap();

    let (ck, _) = PCS::trim(&pp, num_vars, num_vars, None).unwrap();

    let labeled_poly = LabeledPolynomial::new(
        "test".to_string(),
        rand_poly(num_vars, &mut rng),
        None,
        None,
    );

    let (coms, _) = PCS::commit(&ck, [&labeled_poly], Some(&mut test_rng())).unwrap();

    coms[0].commitment().serialized_size(Compress::No)
}

/// Report the time cost of an opening
pub fn open<F, P, PCS>(
    ck: &PCS::CommitterKey,
    _vk: &PCS::VerifierKey,
    num_vars: usize,
    rand_poly: fn(usize, &mut ChaCha20Rng) -> P,
    rand_point: fn(usize, &mut ChaCha20Rng) -> P::Point,
) -> Duration
where
    F: PrimeField,
    P: Polynomial<F>,
    PCS: PolynomialCommitment<F, P>,
{
    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

    let labeled_poly = LabeledPolynomial::new(
        "test".to_string(),
        rand_poly(num_vars, &mut rng),
        None,
        None,
    );

    let (coms, states) = PCS::commit(&ck, [&labeled_poly], Some(&mut test_rng())).unwrap();
    let point = rand_point(num_vars, &mut rng);

    let start = Instant::now();
    let _ = PCS::open(
        &ck,
        [&labeled_poly],
        &coms,
        &point,
        &mut test_sponge::<F>(),
        &states,
        Some(&mut test_rng()),
    )
    .unwrap();
    start.elapsed()
}

/// Report the size of a proof
pub fn proof_size<F, P, PCS>(num_vars: usize, rand_poly: fn(usize, &mut ChaCha20Rng) -> P) -> usize
where
    F: PrimeField,
    P: Polynomial<F>,
    PCS: PolynomialCommitment<F, P>,
    P::Point: UniformRand,
{
    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

    let pp = PCS::setup(num_vars, Some(num_vars), &mut test_rng()).unwrap();

    let (ck, _) = PCS::trim(&pp, num_vars, num_vars, None).unwrap();
    let labeled_poly = LabeledPolynomial::new(
        "test".to_string(),
        rand_poly(num_vars, &mut rng),
        None,
        None,
    );

    let (coms, states) = PCS::commit(&ck, [&labeled_poly], Some(&mut test_rng())).unwrap();
    let point = P::Point::rand(&mut test_rng());

    let proofs = PCS::open(
        &ck,
        [&labeled_poly],
        &coms,
        &point,
        &mut test_sponge::<F>(),
        &states,
        Some(&mut test_rng()),
    )
    .unwrap();

    let bproof: PCS::BatchProof = vec![proofs].into();

    bproof.serialized_size(Compress::No)
}

/// Report the time cost of a verification
pub fn verify<F, P, PCS>(
    ck: &PCS::CommitterKey,
    vk: &PCS::VerifierKey,
    num_vars: usize,
    rand_poly: fn(usize, &mut ChaCha20Rng) -> P,
    rand_point: fn(usize, &mut ChaCha20Rng) -> P::Point,
) -> Duration
where
    F: PrimeField,
    P: Polynomial<F>,
    PCS: PolynomialCommitment<F, P>,
{
    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

    let labeled_poly = LabeledPolynomial::new(
        "test".to_string(),
        rand_poly(num_vars, &mut rng),
        None,
        None,
    );

    let (coms, states) = PCS::commit(&ck, [&labeled_poly], Some(&mut test_rng())).unwrap();
    let point = rand_point(num_vars, &mut rng);
    let claimed_eval = labeled_poly.evaluate(&point);
    let proof = PCS::open(
        &ck,
        [&labeled_poly],
        &coms,
        &point,
        &mut test_sponge::<F>(),
        &states,
        Some(&mut test_rng()),
    )
    .unwrap();

    let start = Instant::now();
    let verified = PCS::check(
        &vk,
        &coms,
        &point,
        [claimed_eval],
        &proof,
        &mut test_sponge::<F>(),
        None,
    )
    .unwrap();
    let elapsed = start.elapsed();
    assert!(verified, "PCS verifier rejected the benchmark proof");
    elapsed
}

pub fn experiment<F, P, PCS>(
    num_vars: usize,
    rand_poly: fn(usize, &mut ChaCha20Rng) -> P,
    rand_point: fn(usize, &mut ChaCha20Rng) -> P::Point,
) where
    F: PrimeField,
    P: Polynomial<F>,
    PCS: PolynomialCommitment<F, P>,
{
    let setup_start = Instant::now();
    let pp = PCS::setup(num_vars, Some(num_vars), &mut test_rng()).unwrap();
    let (ck, vk) = PCS::trim(&pp, num_vars, num_vars, None).unwrap();

    let srs_size = ck.serialized_size(Compress::No);

    println!("SRS size: {} B", srs_size);

    let setup_time = setup_start.elapsed().as_secs_f32() * 1000.0;
    println!("Setup time: {} ms", setup_time);

    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);
    let p = rand_poly(num_vars, &mut rng);

    let labeled_poly = LabeledPolynomial::new("test".to_string(), p, None, None);

    let start_commit = Instant::now();
    let (coms, states) = PCS::commit(&ck, [&labeled_poly], Some(&mut test_rng())).unwrap();
    let commit_time = start_commit.elapsed().as_secs_f32();
    println!("Commit time: {} s", commit_time);

    let commit_size = coms[0].commitment().serialized_size(Compress::No);
    println!("Commitment size: {} B", commit_size);

    let point = rand_point(num_vars, &mut rng);
    let claimed_eval = labeled_poly.evaluate(&point);

    let start_open = Instant::now();
    let proof = PCS::open(
        &ck,
        [&labeled_poly],
        &coms,
        &point,
        &mut test_sponge::<F>(),
        &states,
        Some(&mut test_rng()),
    )
    .unwrap();
    let open_time = start_open.elapsed().as_secs_f32();
    println!("Open time: {} s", open_time);

    let start_verify = Instant::now();
    let verified = PCS::check(
        &vk,
        &coms,
        &point,
        [claimed_eval],
        &proof,
        &mut test_sponge::<F>(),
        None,
    )
    .unwrap();
    let verify_time = start_verify.elapsed().as_secs_f32() * 1000.0;
    assert!(verified, "PCS verifier rejected the benchmark proof");
    println!("Verify time: {} ms", verify_time);

    let bproof: PCS::BatchProof = vec![proof].into();
    let proof_size = bproof.serialized_size(Compress::Yes);
    println!("Proof size: {} B", proof_size);
}

/*************** Auxiliary functions ***************/

#[derive(Clone, Debug, Default)]
pub struct Blake2sSponge {
    state: Vec<u8>,
    counter: u64,
    squeezing: bool,
}

impl Blake2sSponge {
    fn begin_squeeze(&mut self) {
        if self.squeezing {
            return;
        }

        use blake2::Blake2s256;

        let mut hasher = Blake2s256::new();
        hasher.update(b"poly-commit-blake2s-sponge-state");
        hasher.update((self.state.len() as u64).to_le_bytes());
        hasher.update(&self.state);
        self.state = hasher.finalize().to_vec();
        self.counter = 0;
        self.squeezing = true;
    }

    fn squeeze_block(&mut self) -> Vec<u8> {
        use blake2::Blake2s256;

        self.begin_squeeze();
        let mut hasher = Blake2s256::new();
        hasher.update(b"poly-commit-blake2s-sponge-output");
        hasher.update(&self.state);
        hasher.update(self.counter.to_le_bytes());
        self.counter += 1;
        hasher.finalize().to_vec()
    }
}

impl CryptographicSponge for Blake2sSponge {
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
        let bytes = self.squeeze_bytes((num_bits + 7) / 8);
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
        let num_bytes = ((F::MODULUS_BIT_SIZE as usize) + 7) / 8;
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
                let num_bytes = (num_bits + 7) / 8;
                F::from_le_bytes_mod_order(&self.squeeze_bytes(num_bytes))
            })
            .collect()
    }
}

fn test_sponge<F: PrimeField>() -> Blake2sSponge {
    Blake2sSponge::new(&())
}

#[macro_export]
macro_rules! bench_method {
    ($c:expr, $method:ident, $scheme_type:ty, $rand_poly:ident, $rand_point:ident) => {
        let scheme_type_str = stringify!($scheme_type);
        let bench_name = format!("{} {}", stringify!($method), scheme_type_str);
        bench_pcs_method::<_, _, $scheme_type>(
            $c,
            (MIN_NUM_VARS..MAX_NUM_VARS).step_by(2).collect(),
            &bench_name,
            $method::<_, _, $scheme_type>,
            $rand_poly::<_>,
            $rand_point::<_>,
        );
    };
}

#[macro_export]
macro_rules! bench {
    (
        $scheme_type:ty, $rand_poly:ident, $rand_point:ident
    ) => {
        fn custom_criterion() -> Criterion {
            Criterion::default().sample_size(10) // Set sample size to 10
        }

        fn bench_pcs(c: &mut Criterion) {
            bench_method!(c, commit, $scheme_type, $rand_poly, $rand_point);
            bench_method!(c, open, $scheme_type, $rand_poly, $rand_point);
            // bench_method!(c, proof_size, $scheme_type, $rand_poly, $rand_point);
            bench_method!(c, verify, $scheme_type, $rand_poly, $rand_point);
        }

        criterion_group! {
            name = benches;
            config = custom_criterion();
            targets = bench_pcs
        }

        paste! {
            criterion_main!(
                benches
            );
        }
    };
}

/**** Auxiliary methods for linear-code-based PCSs ****/

/// Needed for benches and tests.
pub struct LeafIdentityHasher;

impl CRHScheme for LeafIdentityHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: ark_std::rand::Rng>(
        _: &mut R,
    ) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        Ok(input.borrow().to_vec().into())
    }
}

/// Needed for benches and tests.
pub struct FieldToBytesColHasher<F, D>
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

    fn setup<R: ark_std::rand::Rng>(
        _rng: &mut R,
    ) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _parameters: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut dig = D::new();
        for elem in input.borrow() {
            let repr = elem.into_bigint();
            for limb in repr.as_ref() {
                dig.update(limb.to_le_bytes());
            }
        }
        Ok(dig.finalize().to_vec())
    }
}

/// Needed for benches and tests.
pub struct Blake2sHasher;

impl CRHScheme for Blake2sHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: ark_std::rand::Rng>(
        _: &mut R,
    ) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut dig = blake2::Blake2s256::new();
        dig.update(input.borrow());
        Ok(dig.finalize().to_vec())
    }
}

impl TwoToOneCRHScheme for Blake2sHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    fn setup<R: ark_std::rand::Rng>(
        _: &mut R,
    ) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    fn evaluate<T: Borrow<Self::Input>>(
        _: &Self::Parameters,
        left_input: T,
        right_input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut dig = blake2::Blake2s256::new();
        dig.update(left_input.borrow());
        dig.update(right_input.borrow());
        Ok(dig.finalize().to_vec())
    }

    fn compress<T: Borrow<Self::Output>>(
        parameters: &Self::Parameters,
        left_input: T,
        right_input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        <Self as TwoToOneCRHScheme>::evaluate(parameters, left_input.borrow(), right_input.borrow())
    }
}
