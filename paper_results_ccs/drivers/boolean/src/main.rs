//! Native Boolean MLE interfaces only. One packed table, one random point, no trace.
use p3_binary_field::{BinaryChallenger, BinaryField128};
use p3_binary_pcs::whir::{CommitmentParams, preset::keccak64};
use p3_binary_pcs::{
    BinaryPcsConfig, BinaryPcsParams, BooleanMultilinearPcs, BooleanPcs, PackedWords,
};
use p3_challenger::HashChallenger;
use p3_field::PrimeCharacteristicRing;
use p3_keccak::Keccak256Hash;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use std::time::Instant;

type F = BinaryField128;
type H = SerializingHasher<Keccak256Hash>;
type C = CompressionFunctionFromHasher<Keccak256Hash, 2, 32>;
type M = MerkleTreeMmcs<F, u8, H, C, 2, 32>;
type Ch = BinaryChallenger<F, HashChallenger<u8, Keccak256Hash, 32>>;
const K: usize = 37;

fn mmcs() -> M {
    M::new(H::new(Keccak256Hash), C::new(Keccak256Hash), 0)
}

macro_rules! bench {
    ($pcs:expr, $val:ty, $ef:ty, $ch:ty, $name:expr) => {{
        let pcs = $pcs;
        let mut rng = SmallRng::seed_from_u64(0xB001);
        let mut packed = PackedWords::<$val>::zeroed(1 << (K - 6)).unwrap();
        let bytes = std::mem::size_of_val(packed.words_mut());
        assert_eq!(bytes, 1usize << 34);
        for word in packed.words_mut() {
            *word = rng.random::<u64>();
        }
        let points = [Point::<$ef>::rand(&mut rng, K)];
        let challenger = || <$ch>::from_hasher(Vec::new(), Keccak256Hash);
        let mut p = challenger();
        let start = Instant::now();
        let (cm, state) = pcs.commit_packed(packed, &mut p).unwrap();
        let commit = start.elapsed().as_secs_f64();
        eprintln!("commit={commit}");
        let start = Instant::now();
        let (mut values, proof) = pcs.open_at_points(state, &points, &mut p).unwrap();
        let open = start.elapsed().as_secs_f64();
        let mut v = challenger();
        let start = Instant::now();
        pcs.observe_commitment(&cm, &mut v);
        pcs.verify_at_points(&cm, &points, &values, &proof, &mut v)
            .unwrap();
        let verify = start.elapsed().as_secs_f64() * 1000.0;
        let mut v = challenger();
        pcs.observe_commitment(&cm, &mut v);
        values[0] += <$ef>::ONE;
        assert!(
            pcs.verify_at_points(&cm, &points, &values, &proof, &mut v)
                .is_err()
        );
        let root = postcard::to_allocvec(&cm).unwrap().len();
        let size = postcard::to_allocvec(&proof).unwrap().len();
        println!(
            "P3BIT16,{},{bytes},32,{commit},{open},{verify},{root},{size},true,true",
            $name
        );
    }};
}

fn main() {
    assert_eq!(rayon::current_num_threads(), 32);
    let mode = std::env::args().nth(1).unwrap();
    if mode == "whir" || mode == "config" {
        let params = CommitmentParams {
            security_bits: 100,
            ..Default::default()
        };
        let cm = keccak64::witness_commitment(K, &params, 1).unwrap();
        let pcs = cm.pcs();
        assert_eq!(pcs.committed_bytes(), 1usize << 34);
        println!(
            "whir {params:?}, opening_bits={}",
            pcs.readings_security(1, false).unwrap().error().bits()
        );
        if mode == "whir" {
            bench!(
                pcs,
                keccak64::Val,
                keccak64::Challenge,
                keccak64::Challenger,
                "whir"
            );
        }
    }
    if mode == "fri" || mode == "config" {
        let params = BinaryPcsParams {
            log_inv_rate: 1,
            pow_bits: 0,
            security_level: 94,
        };
        if mode == "config" {
            println!(
                "FRI 100-bit API request = {:?}",
                BinaryPcsConfig::try_new::<F, F>(
                    K - 7,
                    BinaryPcsParams {
                        security_level: 100,
                        ..params
                    }
                )
            );
        }
        let config = BinaryPcsConfig::try_new::<F, F>(K - 7, params).unwrap();
        let pcs = BooleanPcs::new(config, mmcs(), mmcs(), K).unwrap();
        println!(
            "fri {params:?}, opening_bits={}",
            pcs.opening_security(1).error().bits()
        );
        if mode == "fri" {
            bench!(pcs, F, F, Ch, "fri");
        }
    }
    assert!(matches!(mode.as_str(), "fri" | "whir" | "config"));
}
