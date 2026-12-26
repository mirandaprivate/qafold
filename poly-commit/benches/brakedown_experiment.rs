use ark_crypto_primitives::{
    crh::{CRHScheme, TwoToOneCRHScheme},
    merkle_tree::{Config, IdentityDigestConverter},
};
use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    Field, PrimeField,
};
use ark_pcs_bench_templates::{
    experiment, Blake2sHasher, FieldToBytesColHasher, LeafIdentityHasher,
};
use ark_poly::evaluations::multivariate::{MultilinearExtension, SparseMultilinearExtension};
use ark_std::test_rng;
use blake2::Blake2s256;
use poly_commit::linear_codes::{LinearCodePCS, MultilinearBrakedown};
use rand_chacha::ChaCha20Rng;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;

type LeafH = LeafIdentityHasher;
type CompressH = Blake2sHasher;
type ColHasher<F, D> = FieldToBytesColHasher<F, D>;

struct MerkleTreeParams;

impl Config for MerkleTreeParams {
    type Leaf = Vec<u8>;
    type LeafDigest = <LeafH as CRHScheme>::Output;
    type LeafInnerDigestConverter = IdentityDigestConverter<Self::LeafDigest>;
    type InnerDigest = <CompressH as TwoToOneCRHScheme>::Output;
    type LeafHash = LeafH;
    type TwoToOneHash = CompressH;
}

type MTConfig = MerkleTreeParams;

type BrakedownPCS<F> = LinearCodePCS<
    MultilinearBrakedown<F, MTConfig, SparseMultilinearExtension<F>, ColHasher<F, Blake2s256>>,
    F,
    SparseMultilinearExtension<F>,
    MTConfig,
    ColHasher<F, Blake2s256>,
>;

fn rand_brakedown_poly<F: PrimeField>(
    num_vars: usize,
    _rng: &mut ChaCha20Rng,
) -> SparseMultilinearExtension<F> {
    SparseMultilinearExtension::rand(num_vars, &mut test_rng())
}

fn rand_point<F: Field>(num_vars: usize, _rng: &mut ChaCha20Rng) -> Vec<F> {
    (0..num_vars).map(|_| F::rand(&mut test_rng())).collect()
}

fn max_rss_kb() -> u64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc == 0 {
            let usage = unsafe { usage.assume_init() };
            #[cfg(target_os = "macos")]
            {
                return (usage.ru_maxrss as u64) / 1024;
            }
            return usage.ru_maxrss as u64;
        }
    }
    0
}

fn main() {
    let num_vars = std::env::var("BRAKEDOWN_NUM_VARS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(20);

    println!("Running Brakedown experiment for 2^{num_vars} variables");
    println!();
    println!("Brakedown on Mersenne127:");

    experiment::<Mersenne127, SparseMultilinearExtension<Mersenne127>, BrakedownPCS<Mersenne127>>(
        num_vars,
        rand_brakedown_poly::<Mersenne127>,
        rand_point::<Mersenne127>,
    );

    println!();
    println!(" ****Max RAM: {} KB", max_rss_kb());
}
