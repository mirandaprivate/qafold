use super::*;
use ark_crypto_primitives::{
    crh::{CRHScheme, TwoToOneCRHScheme},
    merkle_tree::{Config, IdentityDigestConverter},
};
use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    PrimeField,
};
use ark_serialize::CanonicalSerialize;
use ark_std::{borrow::Borrow, rand::RngCore, test_rng};
use blake2::Blake2s256;
use digest::Digest;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

struct LeafIdentityHasher;

impl CRHScheme for LeafIdentityHasher {
    type Input = Vec<u8>;
    type Output = Vec<u8>;
    type Parameters = ();

    /// Initializes the parameters required by this implementation.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Evaluates this implementation on the supplied input.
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

    /// Initializes the parameters required by this implementation.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Evaluates this implementation on the supplied input.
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

    /// Initializes the parameters required by this implementation.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Evaluates this implementation on the supplied input.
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

    /// Initializes the parameters required by this implementation.
    fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
        Ok(())
    }

    /// Evaluates this implementation on the supplied input.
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

    /// Combines two child digests into one parent digest.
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

type ColHasher<F, D> = FieldToBytesColHasher<F, D>;
type TestPP = BrakedownPP<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>;
type TestPC = BrakefoldPC<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>;

/// Converts a small integer into the test field.
fn fr(value: u64) -> Fr {
    Fr::from(value)
}

use std::marker::PhantomData;

type TestProof = BrakefoldSingleInstanceProof<Fr, MerkleTreeParams>;

fn parameters(rows: usize, cols: usize, log_rs: usize) -> (TestPC, TestPP) {
    let stride = (cols / 4).ilog2() as usize;
    let pc = TestPC::new(rows * cols, stride, 4);
    // Select the encoder message size directly so query-budget rounding
    // cannot silently exclude small pure-RS or sparse parser fixtures.
    let mut pp = TestPP::for_message_len(rows.ilog2() as usize, log_rs, 4, 8, 2, 8);
    assert_eq!(pp.matrix_dimensions().1, rows);
    pp.setup(&mut test_rng());
    gen_reduce::populate_h_roots(&mut pp).unwrap();
    (pc, pp)
}

fn opening_fixture(
    rows: usize,
    cols: usize,
    log_rs: usize,
) -> (
    TestPC,
    TestPP,
    BrakefoldCommitment<MerkleTreeParams>,
    Vec<Fr>,
    Fr,
    TestProof,
) {
    let (pc, pp) = parameters(rows, cols, log_rs);
    let witness = (0..rows * cols)
        .map(|i| fr((i % 97 + 1) as u64))
        .collect::<Vec<_>>();
    let point = (0..(rows * cols).ilog2())
        .map(|i| fr(i as u64 + 2))
        .collect::<Vec<_>>();
    let expected = mle_eval_from_point(&witness, &point).unwrap();
    let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
    let (value, proof) = pc
        .open_single_instance(&pp, &commitment, &point, cache)
        .unwrap();
    assert_eq!(value, expected);
    assert!(pc
        .verify_single_instance(&pp, &commitment, &point, value, &proof)
        .unwrap());
    (pc, pp, commitment, point, value, proof)
}

#[test]
fn merged_sparse_roundtrip_and_binding() {
    let (pc, pp, commitment, point, value, proof) = opening_fixture(512, 8, 3);
    assert_eq!(proof.rounds.len(), 1);
    assert!(!proof.rs_rounds.is_empty());
    assert!(proof.terminal_w.len() <= BASE_ENTRIES);
    let bytes = proof.to_bytes().unwrap();
    assert_eq!(bytes.len(), proof.encoded_len());
    let decoded = TestProof::from_bytes(&bytes).unwrap();
    assert_eq!(bytes, decoded.to_bytes().unwrap());
    assert!(pc
        .verify_single_instance(&pp, &commitment, &point, value, &decoded)
        .unwrap());
    let reject = |p: &TestProof| {
        assert!(!pc
            .verify_single_instance(&pp, &commitment, &point, value, p)
            .unwrap_or(false));
    };
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.head_queries[0].row[0] += fr(1);
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.head_queries[0].path.auth_path.pop();
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.head_w_root[0] ^= 1;
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.rounds[0].s_root[0] ^= 1;
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.rounds[0].w_queries[0].row[0] += fr(1);
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.rounds[0].next_w_root[0] ^= 1;
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.rs_rounds[0].setup_queries[0].row[0] += fr(1);
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.terminal_w[0] += fr(1);
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.rs_rounds.pop();
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.events.push((false, fr(0)));
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.events
        .iter_mut()
        .find(|(challenge, _)| *challenge)
        .unwrap()
        .1 = fr(0);
    reject(&p);
    let mut p = TestProof::from_bytes(&bytes).unwrap();
    p.events
        .iter_mut()
        .find(|(challenge, _)| *challenge)
        .unwrap()
        .0 = false;
    reject(&p);
    assert!(!pc
        .verify_single_instance(&pp, &commitment, &point, value + fr(1), &proof)
        .unwrap_or(false));
    let mut wrong_point = point.clone();
    wrong_point[0] += fr(1);
    assert!(!pc
        .verify_single_instance(&pp, &commitment, &wrong_point, value, &proof)
        .unwrap_or(false));
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(TestProof::from_bytes(&extra).is_err());
    for cut in [0, 7, bytes.len() / 2, bytes.len() - 1] {
        assert!(TestProof::from_bytes(&bytes[..cut]).is_err());
    }
}

#[test]
fn merged_t64_and_pure_rs_roundtrips() {
    let (_, _, _, _, _, proof) = opening_fixture(512, 64, 3);
    assert_eq!(proof.rounds.len(), 1);
    let (_, pp, _, _, _, proof) = opening_fixture(128, 8, 8);
    assert!(pp.a_mats.is_empty());
    assert!(proof.rounds.is_empty());
    assert!(proof.rs_rounds.len() >= 2);
}

#[test]
fn every_truncated_sparse_event_prefix_is_rejected() {
    let (pc, pp, commitment, point, value, proof) = opening_fixture(32, 8, 2);
    assert_eq!(proof.rounds.len(), 1);
    // Every prefix of a valid FS transcript is itself FS-valid. Reuse the
    // validated stream to isolate and exhaustively exercise the parser boundary.
    let transcript = checked_transcript(&proof.events).unwrap();
    for cut in 1..transcript.trans_seq.len() {
        let mut truncated = transcript.clone();
        truncated.trans_seq.truncate(cut);
        truncated.reset_pointer();
        assert!(
            !pc.verify_single_replay(&pp, &commitment, &point, value, &proof, truncated)
                .unwrap_or(false),
            "accepted prefix {cut}"
        );
    }
    for (index, event) in transcript.trans_seq.iter().enumerate() {
        if let TransElem::Challenge(challenge) = event {
            let mut invalid = transcript.clone();
            invalid.trans_seq[index] = TransElem::Response(*challenge);
            invalid.reset_pointer();
            assert!(
                !pc.verify_single_replay(&pp, &commitment, &point, value, &proof, invalid)
                    .unwrap_or(false),
                "accepted challenge tag substitution {index}"
            );
        }
    }
    let bytes = proof.to_bytes().unwrap();
    for cut in [0, 1, proof.events.len() / 2, proof.events.len() - 1] {
        let mut p = TestProof::from_bytes(&bytes).unwrap();
        p.events.truncate(cut);
        assert!(!pc
            .verify_single_instance(&pp, &commitment, &point, value, &p)
            .unwrap_or(false));
    }
}

#[test]
fn setup_tree_only_oracles_match_retained_oracles() {
    let (pc, mut pp) = parameters(512, 8, 3);
    for oracle in pp.h_setup_oracles.as_mut().unwrap().values_mut() {
        oracle.encoded_cols.clear();
    }
    for oracle in pp.joint_setup_oracles.as_mut().unwrap().values_mut() {
        oracle.encoded_cols.clear();
    }
    let witness = (0..pc.n_witness)
        .map(|i| fr((i % 113 + 1) as u64))
        .collect::<Vec<_>>();
    let point = vec![fr(3); pc.n_witness.ilog2() as usize];
    let expected = mle_eval_from_point(&witness, &point).unwrap();
    let (commitment, cache) = pc.commit_owned(&pp, witness).unwrap();
    let (value, proof) = pc
        .open_single_instance(&pp, &commitment, &point, cache)
        .unwrap();
    assert_eq!(value, expected);
    assert!(pc
        .verify_single_instance(&pp, &commitment, &point, value, &proof)
        .unwrap());
}
