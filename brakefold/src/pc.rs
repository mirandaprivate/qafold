use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, TwoToOneParam},
    sponge::Absorb,
};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use ark_std::{borrow::Borrow, marker::PhantomData, rand::RngCore};
use fsproof::Transcript;
use mat::xi;
use poly_commit::{linear_codes::encode_foldable_circle_rs_in_place, Error};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::{Duration, Instant};

use crate::{
    accumulate,
    code::{BrakedownCode, BrakedownPP},
    decide::{self, DecideReduction},
    recursive::{self, GeneratorMatrixClaim, RecursiveReduction},
};

pub struct BrakefoldPC<F: PrimeField, C: Config, H: CRHScheme> {
    pub n_witness: usize,
    pub stride: usize,
    pub alpha_inv: usize,
    _phantom: PhantomData<(F, C, H)>,
}

#[derive(Clone, Debug)]
pub struct BrakefoldCommitment<C: Config> {
    pub root: C::InnerDigest,
}

#[derive(Clone)]
pub struct BrakefoldCommitmentCache<F: PrimeField, C: Config, H: CRHScheme> {
    pub witness: Vec<F>,
    pub encoded_entries: Vec<F>,
    pub n_ext_rows: usize,
    pub n_cols: usize,
    pub col_tree: MerkleTree<C>,
    _hash: PhantomData<fn() -> H>,
}

pub type BrakefoldCommitmentState<F, C, H> = BrakefoldCommitmentCache<F, C, H>;

impl<F: PrimeField, C: Config, H: CRHScheme> BrakefoldCommitmentCache<F, C, H> {
    /// Consumes the cache wrapper and returns its column Merkle tree.
    pub(crate) fn into_col_tree(self) -> MerkleTree<C> {
        self.col_tree
    }
}

#[derive(Clone, Debug)]
pub struct BrakefoldInstancePhaseTimings {
    pub recursive: Duration,
    pub accumulation: Duration,
}

#[derive(Clone, Debug)]
pub struct BrakefoldInstanceProof<F: PrimeField, C: Config> {
    pub value: F,
    pub point: Vec<F>,
    pub recursive: RecursiveReduction<F, C>,
    pub recursive_transcript: Transcript<F>,
    pub accumulation_transcript: Transcript<F>,
    pub accumulator: Vec<GeneratorMatrixClaim<F>>,
}

#[derive(Clone, Debug)]
pub struct BrakefoldDecideProof<F: PrimeField, C: Config, BFCommitment = Vec<u8>, BFProof = Vec<u8>>
{
    pub reduction: DecideReduction<F, C, BFCommitment, BFProof>,
    pub transcript: Transcript<F>,
}

#[derive(Clone, Debug)]
pub struct BrakefoldProof<F: PrimeField, C: Config, BFCommitment = Vec<u8>, BFProof = Vec<u8>> {
    pub instances: Vec<BrakefoldInstanceProof<F, C>>,
    pub accumulator: Vec<GeneratorMatrixClaim<F>>,
    pub decide: Option<BrakefoldDecideProof<F, C, BFCommitment, BFProof>>,
}

pub(crate) struct EncodedMatrix<F: PrimeField, C: Config, H: CRHScheme> {
    pub(crate) commitment: BrakefoldCommitment<C>,
    pub(crate) cache: BrakefoldCommitmentCache<F, C, H>,
}

pub(crate) struct EncodedColumnMatrix<F: PrimeField, C: Config> {
    pub(crate) commitment: BrakefoldCommitment<C>,
    pub(crate) encoded_cols: Vec<Vec<F>>,
    pub(crate) n_ext_rows: usize,
    pub(crate) n_cols: usize,
    pub(crate) col_tree: MerkleTree<C>,
}

enum MatrixEntries<'a, F: PrimeField> {
    Borrowed(&'a [F]),
    Owned(Vec<F>),
    ImplicitColumns(Vec<Vec<F>>),
}

#[derive(Copy, Clone)]
enum MatrixEncoding {
    Brakedown { level: usize },
    FoldableCircleRs,
}

impl<F, C, H> BrakefoldPC<F, C, H>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default + Send,
    TwoToOneParam<C>: Default + Send,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    /// Constructs a new instance from the supplied parameters.
    pub fn new(n_witness: usize, stride: usize, alpha_inv: usize) -> Self {
        assert!(
            n_witness.is_power_of_two(),
            "witness size must be a power of two"
        );
        assert!(stride > 0, "stride must be positive");
        assert!(alpha_inv > 0, "alpha_inv must be positive");
        Self {
            n_witness,
            stride,
            alpha_inv,
            _phantom: PhantomData,
        }
    }

    /// Generates standard Brakedown public parameters for this PCS instance.
    pub fn setup<R: RngCore>(&self, log_n: usize, rng: &mut R) -> BrakedownPP<F, C, H>
    where
        H: 'static,
        H::Output: CanonicalSerialize + CanonicalDeserialize,
        H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
    {
        let mut pp = self.setup_parameters(log_n, rng);
        crate::gen_reduce::populate_h_roots::<F, C, H>(&mut pp)
            .expect("populate_h_roots should succeed after setup");
        pp
    }

    /// Initializes public parameters for selected auxiliary-code tail levels.
    pub(crate) fn setup_with_tail_levels<R: RngCore>(
        &self,
        log_n: usize,
        rng: &mut R,
        tail_levels: Option<&[usize]>,
    ) -> BrakedownPP<F, C, H>
    where
        H: 'static,
        H::Output: CanonicalSerialize + CanonicalDeserialize,
        H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
    {
        let mut pp = self.setup_parameters(log_n, rng);
        if let Some(tail_levels) = tail_levels {
            crate::gen_reduce::populate_h_roots_for_tail_levels::<F, C, H>(&mut pp, tail_levels)
                .expect("populate_h_roots_for_tail_levels should succeed after setup");
        } else {
            crate::gen_reduce::populate_h_roots_for_all_tail_levels::<F, C, H>(&mut pp)
                .expect("populate_h_roots_for_all_tail_levels should succeed after setup");
        }
        pp
    }

    /// Builds the Brakedown public parameters used by this PCS instance.
    fn setup_parameters<R: RngCore>(&self, log_n: usize, rng: &mut R) -> BrakedownPP<F, C, H> {
        let n_cols = (1usize)
            .checked_shl(self.stride as u32)
            .expect("2^stride overflows")
            .checked_mul(self.alpha_inv)
            .expect("2^stride * alpha_inv overflows");
        assert!(
            n_cols.is_power_of_two(),
            "2^stride * alpha_inv must be a power of two"
        );
        assert!(
            self.n_witness % n_cols == 0,
            "witness size must be divisible by 2^stride * alpha_inv"
        );
        assert!(
            log_n >= n_cols.ilog2() as usize,
            "log_n must be at least log2(2^stride * alpha_inv)"
        );

        let default_pp = BrakedownPP::<F, C, H>::default();
        let max_log_n = log_n - n_cols.ilog2() as usize;
        let mut pp = BrakedownPP::new(
            max_log_n,
            default_pp.log_rs_n,
            self.alpha_inv,
            default_pp.beta_inv,
            default_pp.rate_inv,
            default_pp.security_param,
        );
        let n_rows = self.n_witness / n_cols;
        assert_eq!(
            pp.matrix_dimensions().1,
            n_rows,
            "Brakedown message rows must match the witness matrix rows"
        );
        pp.setup(rng);
        pp
    }

    /// Commits to the encoded witness and returns the prover-side state.
    pub fn commit(
        &self,
        pp: &BrakedownPP<F, C, H>,
        witness: &[F],
    ) -> Result<(BrakefoldCommitment<C>, BrakefoldCommitmentCache<F, C, H>), Error> {
        let (n_rows, n_cols) = self.matrix_shape(pp)?;
        if witness.len() != n_rows * n_cols || witness.len() != self.n_witness {
            return Err(Error::EncodingError);
        }

        let encoded = encode_borrowed_matrix_at_level::<F, C, H>(pp, 0, witness, n_rows, n_cols)?;
        Ok((encoded.commitment, encoded.cache))
    }

    /// Commits an owned witness while allowing its storage to be consumed.
    pub fn commit_owned(
        &self,
        pp: &BrakedownPP<F, C, H>,
        witness: Vec<F>,
    ) -> Result<(BrakefoldCommitment<C>, BrakefoldCommitmentCache<F, C, H>), Error> {
        let (n_rows, n_cols) = self.matrix_shape(pp)?;
        if witness.len() != n_rows * n_cols || witness.len() != self.n_witness {
            return Err(Error::EncodingError);
        }

        let encoded = encode_owned_matrix_at_level::<F, C, H>(pp, 0, witness, n_rows, n_cols)?;
        Ok((encoded.commitment, encoded.cache))
    }

    /// Produces an opening proof for the committed polynomial or matrix.
    pub fn open(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        cache: &BrakefoldCommitmentCache<F, C, H>,
    ) -> Result<BrakefoldProof<F, C>, Error> {
        let instance = self.open_instance(pp, commitment, point, cache, &[])?;
        let accumulator = instance.accumulator.clone();
        let decide = self.decide(pp, &accumulator)?;
        Ok(BrakefoldProof {
            instances: vec![instance],
            accumulator,
            decide: Some(decide),
        })
    }

    /// Opens one polynomial instance and updates the claim accumulator.
    pub fn open_instance(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        cache: &BrakefoldCommitmentCache<F, C, H>,
        previous_accumulator: &[GeneratorMatrixClaim<F>],
    ) -> Result<BrakefoldInstanceProof<F, C>, Error> {
        let (proof, _) =
            self.open_instance_with_timings(pp, commitment, point, cache, previous_accumulator)?;
        Ok(proof)
    }

    /// Opens one instance while reporting detailed prover timings.
    pub fn open_instance_with_timings(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        cache: &BrakefoldCommitmentCache<F, C, H>,
        previous_accumulator: &[GeneratorMatrixClaim<F>],
    ) -> Result<(BrakefoldInstanceProof<F, C>, BrakefoldInstancePhaseTimings), Error> {
        let total_start = Instant::now();
        let (n_rows, n_cols) = self.matrix_shape(pp)?;
        println!("Brakefold instance prover internal timings");
        println!(
            "  shape: rows={}, cols={}, previous claims={}",
            n_rows,
            n_cols,
            previous_accumulator.len()
        );

        let mut recursive_transcript = Transcript::new(F::zero());
        let input = if !cache.witness.is_empty() {
            recursive::ProverInput::BorrowedWitness(&cache.witness)
        } else {
            let (_, base_rows) = recursive::switchfold_base_level(pp, n_cols)?;
            if n_rows >= base_rows {
                if !n_cols.is_power_of_two() || point.len() < n_cols.ilog2() as usize {
                    return Err(Error::InvalidNumberOfVariables);
                }
                let col_log = n_cols.ilog2() as usize;
                let col_weights = xi::xi_from_challenges(&point[..col_log]);
                let start = Instant::now();
                let initial_folded = systematic_fold_from_encoded_entries(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_rows,
                    n_cols,
                    &col_weights,
                )?;
                println!(
                    "  fold systematic witness from encoded entries: {:.6} s",
                    start.elapsed().as_secs_f64()
                );
                recursive::ProverInput::InitialFold(initial_folded)
            } else {
                let start = Instant::now();
                let witness = systematic_witness_from_encoded_entries(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_rows,
                    n_cols,
                )?;
                println!(
                    "  reconstruct witness from encoded entries: {:.6} s",
                    start.elapsed().as_secs_f64()
                );
                recursive::ProverInput::OwnedWitness(witness)
            }
        };
        let recursive_start = Instant::now();
        let recursive = recursive::reduce_prover_compact(
            pp,
            input,
            n_rows,
            n_cols,
            point,
            Some(recursive::InitialCommitment::Borrowed(commitment, cache)),
            &mut recursive_transcript,
        )?;
        let recursive_prover_time = recursive_start.elapsed();
        println!(
            "  recursive reduce_prover: {:.6} s",
            recursive_prover_time.as_secs_f64()
        );

        Self::finish_open_instance(
            pp,
            point,
            previous_accumulator,
            recursive,
            recursive_transcript,
            recursive_prover_time,
            total_start,
        )
    }

    /// Opens one instance while consuming its commitment cache to reduce memory.
    pub fn open_instance_with_timings_consuming_cache(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        mut cache: BrakefoldCommitmentCache<F, C, H>,
        previous_accumulator: &[GeneratorMatrixClaim<F>],
    ) -> Result<(BrakefoldInstanceProof<F, C>, BrakefoldInstancePhaseTimings), Error> {
        let total_start = Instant::now();
        let (n_rows, n_cols) = self.matrix_shape(pp)?;
        println!("Brakefold instance prover internal timings");
        println!(
            "  shape: rows={}, cols={}, previous claims={}",
            n_rows,
            n_cols,
            previous_accumulator.len()
        );

        let mut recursive_transcript = Transcript::new(F::zero());
        let input = if !cache.witness.is_empty() {
            recursive::ProverInput::OwnedWitness(std::mem::take(&mut cache.witness))
        } else {
            let (_, base_rows) = recursive::switchfold_base_level(pp, n_cols)?;
            if n_rows >= base_rows {
                if !n_cols.is_power_of_two() || point.len() < n_cols.ilog2() as usize {
                    return Err(Error::InvalidNumberOfVariables);
                }
                let col_log = n_cols.ilog2() as usize;
                let col_weights = xi::xi_from_challenges(&point[..col_log]);
                let start = Instant::now();
                let initial_folded = systematic_fold_from_encoded_entries(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_rows,
                    n_cols,
                    &col_weights,
                )?;
                println!(
                    "  fold systematic witness from encoded entries: {:.6} s",
                    start.elapsed().as_secs_f64()
                );
                recursive::ProverInput::InitialFold(initial_folded)
            } else {
                let start = Instant::now();
                let witness = systematic_witness_from_encoded_entries(
                    &cache.encoded_entries,
                    cache.n_ext_rows,
                    n_rows,
                    n_cols,
                )?;
                println!(
                    "  reconstruct witness from encoded entries: {:.6} s",
                    start.elapsed().as_secs_f64()
                );
                recursive::ProverInput::OwnedWitness(witness)
            }
        };
        let recursive_start = Instant::now();
        let recursive = recursive::reduce_prover_compact(
            pp,
            input,
            n_rows,
            n_cols,
            point,
            Some(recursive::InitialCommitment::Owned(commitment, cache)),
            &mut recursive_transcript,
        )?;
        let recursive_prover_time = recursive_start.elapsed();
        println!(
            "  recursive reduce_prover: {:.6} s",
            recursive_prover_time.as_secs_f64()
        );

        Self::finish_open_instance(
            pp,
            point,
            previous_accumulator,
            recursive,
            recursive_transcript,
            recursive_prover_time,
            total_start,
        )
    }

    /// Finishes one instance opening from the recursive and accumulation reductions.
    fn finish_open_instance(
        pp: &BrakedownPP<F, C, H>,
        point: &[F],
        previous_accumulator: &[GeneratorMatrixClaim<F>],
        recursive: RecursiveReduction<F, C>,
        mut recursive_transcript: Transcript<F>,
        recursive_prover_time: Duration,
        total_start: Instant,
    ) -> Result<(BrakefoldInstanceProof<F, C>, BrakefoldInstancePhaseTimings), Error> {
        let start = Instant::now();
        let fresh_claims = recursive
            .rounds
            .iter()
            .filter(|round| round.level == 0)
            .map(|round| round.generator_claim.clone())
            .collect::<Vec<_>>();
        println!(
            "  collect fresh claims: {:.6} s",
            start.elapsed().as_secs_f64()
        );
        for round in recursive.rounds.iter().filter(|round| round.level > 0) {
            crate::rs_gen_reduce::prove_generator_claim(
                &round.generator_claim,
                &mut recursive_transcript,
            )?;
        }

        let mut accumulation_transcript = Transcript::new(F::zero());
        let accumulation_start = Instant::now();
        let accumulation = accumulate::accumulate_prover(
            pp,
            previous_accumulator,
            &fresh_claims,
            &mut accumulation_transcript,
        )?;
        let accumulation_prover_time = accumulation_start.elapsed();
        println!(
            "  accumulation reduce_prover: {:.6} s",
            accumulation_prover_time.as_secs_f64()
        );
        if !accumulation.ok {
            return Err(Error::InvalidCommitment);
        }

        let start = Instant::now();
        let accumulator = accumulation.accumulator.clone();
        println!(
            "  clone accumulator: {:.6} s",
            start.elapsed().as_secs_f64()
        );
        println!(
            "  total inside open_instance: {:.6} s",
            total_start.elapsed().as_secs_f64()
        );

        Ok((
            BrakefoldInstanceProof {
                value: recursive.initial_value,
                point: point.to_vec(),
                recursive,
                recursive_transcript,
                accumulator,
                accumulation_transcript,
            },
            BrakefoldInstancePhaseTimings {
                recursive: recursive_prover_time,
                accumulation: accumulation_prover_time,
            },
        ))
    }

    /// Runs the decide phase over the accumulated generator claims.
    pub fn decide(
        &self,
        pp: &BrakedownPP<F, C, H>,
        accumulator: &[GeneratorMatrixClaim<F>],
    ) -> Result<BrakefoldDecideProof<F, C>, Error> {
        let mut transcript = Transcript::new(F::zero());
        let reduction = decide::reduce_prover(pp, accumulator.to_vec(), &mut transcript)?;
        if !reduction.ok {
            return Err(Error::InvalidCommitment);
        }
        Ok(BrakefoldDecideProof {
            reduction,
            transcript,
        })
    }

    /// Verifies the supplied opening proof and claimed evaluation.
    pub fn verify(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakefoldProof<F, C>,
    ) -> Result<bool, Error> {
        if proof.instances.len() != 1 {
            return Ok(false);
        }
        let (ok, accumulator) =
            self.verify_instance(pp, commitment, point, value, &proof.instances[0], &[])?;
        if !ok || accumulator != proof.accumulator {
            return Ok(false);
        }
        let Some(decide) = &proof.decide else {
            return Ok(false);
        };
        self.verify_decide(pp, &accumulator, decide)
    }

    /// Verifies one recursive instance proof and returns its accumulator claims.
    pub fn verify_instance(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakefoldInstanceProof<F, C>,
        previous_accumulator: &[GeneratorMatrixClaim<F>],
    ) -> Result<(bool, Vec<GeneratorMatrixClaim<F>>), Error> {
        let (ok, accumulator, _) = self.verify_instance_with_timings(
            pp,
            commitment,
            point,
            value,
            proof,
            previous_accumulator,
        )?;
        Ok((ok, accumulator))
    }

    /// Verifies one instance proof while reporting detailed timings.
    pub fn verify_instance_with_timings(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakefoldInstanceProof<F, C>,
        previous_accumulator: &[GeneratorMatrixClaim<F>],
    ) -> Result<
        (
            bool,
            Vec<GeneratorMatrixClaim<F>>,
            BrakefoldInstancePhaseTimings,
        ),
        Error,
    > {
        if proof.value != value || proof.point != point {
            return Ok((
                false,
                Vec::new(),
                BrakefoldInstancePhaseTimings {
                    recursive: Duration::default(),
                    accumulation: Duration::default(),
                },
            ));
        }
        if let Some(first_round) = proof.recursive.rounds.first() {
            if serialized_digest(&first_round.root)? != serialized_digest(&commitment.root)? {
                return Ok((
                    false,
                    Vec::new(),
                    BrakefoldInstancePhaseTimings {
                        recursive: Duration::default(),
                        accumulation: Duration::default(),
                    },
                ));
            }
        }
        let (n_rows, n_cols) = self.matrix_shape(pp)?;
        let mut recursive_transcript = proof.recursive_transcript.clone();
        recursive_transcript.reset_pointer();
        let recursive_start = Instant::now();
        let recursive = recursive::verify_as_subprotocol(
            pp,
            n_rows,
            n_cols,
            point,
            value,
            &proof.recursive,
            &mut recursive_transcript,
        )?;
        let mut direct_rs_claims_valid = true;
        for round in recursive.rounds.iter().filter(|round| round.level > 0) {
            direct_rs_claims_valid &= crate::rs_gen_reduce::verify_generator_claim(
                &round.generator_claim,
                &mut recursive_transcript,
            )?;
        }
        let recursive_verifier_time = recursive_start.elapsed();
        let fresh_claims = recursive
            .rounds
            .iter()
            .filter(|round| round.level == 0)
            .map(|round| round.generator_claim.clone())
            .collect::<Vec<_>>();
        let mut accumulation_transcript = proof.accumulation_transcript.clone();
        accumulation_transcript.reset_pointer();
        let accumulation_start = Instant::now();
        let accumulation = accumulate::verify_as_subprotocol(
            previous_accumulator,
            &fresh_claims,
            &mut accumulation_transcript,
        )?;
        let accumulation_verifier_time = accumulation_start.elapsed();
        // Reject proofs with trailing unverified transcript entries: every
        // element the prover pushed must have been consumed by verification.
        let recursive_exhausted =
            recursive_transcript.pointer == recursive_transcript.trans_seq.len();
        let accumulation_exhausted =
            accumulation_transcript.pointer == accumulation_transcript.trans_seq.len();
        let ok = direct_rs_claims_valid
            && accumulation.ok
            && accumulation.accumulator == proof.accumulator
            && recursive_exhausted
            && accumulation_exhausted;
        Ok((
            ok,
            accumulation.accumulator,
            BrakefoldInstancePhaseTimings {
                recursive: recursive_verifier_time,
                accumulation: accumulation_verifier_time,
            },
        ))
    }

    /// Verifies the final decide proof for the accumulated claims.
    pub fn verify_decide(
        &self,
        pp: &BrakedownPP<F, C, H>,
        accumulator: &[GeneratorMatrixClaim<F>],
        proof: &BrakefoldDecideProof<F, C>,
    ) -> Result<bool, Error> {
        let mut transcript = proof.transcript.clone();
        transcript.reset_pointer();
        let reduction =
            decide::verify_with_proof(pp, accumulator.to_vec(), &proof.reduction, &mut transcript)?;
        // Reject proofs with trailing unverified transcript entries.
        let exhausted = transcript.pointer == transcript.trans_seq.len();
        Ok(reduction.ok && exhausted)
    }

    /// Derives the witness matrix shape from the public parameters.
    fn matrix_shape(&self, pp: &BrakedownPP<F, C, H>) -> Result<(usize, usize), Error> {
        let n_cols = (1usize)
            .checked_shl(self.stride as u32)
            .ok_or(Error::EncodingError)?
            .checked_mul(self.alpha_inv)
            .ok_or(Error::EncodingError)?;
        if n_cols == 0 || self.n_witness % n_cols != 0 {
            return Err(Error::EncodingError);
        }
        let n_rows = self.n_witness / n_cols;
        if BrakedownCode::<F, C, H>::message_len_from_level(pp, 0)? != n_rows {
            return Err(Error::EncodingError);
        }
        Ok((n_rows, n_cols))
    }
}

/// Encodes a borrowed matrix at one level without retaining plaintext witness data.
pub(crate) fn encode_matrix_at_level_without_witness<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
) -> Result<EncodedMatrix<F, C, H>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_borrowed_matrix_at_level(pp, level, entries, n_rows, n_cols)
}

/// Encodes a borrowed matrix column-wise with the rate-1/2 foldable Circle-RS code.
pub(crate) fn encode_foldable_rs_matrix_without_witness<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
) -> Result<EncodedMatrix<F, C, H>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_matrix_entries_with_code(
        pp,
        MatrixEncoding::FoldableCircleRs,
        MatrixEntries::Borrowed(entries),
        n_rows,
        n_cols,
    )
}

/// Encodes owned, implicitly zero-padded columns with the foldable Circle-RS code.
pub(crate) fn encode_owned_foldable_rs_columns_without_witness<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    columns: Vec<Vec<F>>,
    n_rows: usize,
) -> Result<EncodedMatrix<F, C, H>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let n_cols = columns.len();
    encode_matrix_entries_with_code(
        pp,
        MatrixEncoding::FoldableCircleRs,
        MatrixEntries::ImplicitColumns(columns),
        n_rows,
        n_cols,
    )
}

/// Encodes owned matrix columns at one level without retaining plaintext witness data.
pub(crate) fn encode_owned_matrix_columns_at_level_without_witness<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    columns: Vec<Vec<F>>,
    n_rows: usize,
) -> Result<EncodedColumnMatrix<F, C>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_owned_matrix_columns_with_code::<F, C, H>(pp, Some(level), columns, n_rows, false)
}

/// Encodes owned matrix columns with one random-foldable source code.
pub(crate) fn encode_owned_rfc_matrix_columns_without_witness<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    source_level: usize,
    columns: Vec<Vec<F>>,
    n_rows: usize,
) -> Result<EncodedColumnMatrix<F, C>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_owned_matrix_columns_with_code::<F, C, H>(pp, Some(source_level), columns, n_rows, true)
}

/// Encodes Circle-RS columns without flattening or duplicating a full codeword matrix.
pub(crate) fn encode_owned_circle_rs_column_oracle<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    columns: Vec<Vec<F>>,
    n_rows: usize,
) -> Result<EncodedColumnMatrix<F, C>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_owned_matrix_columns_with_code::<F, C, H>(pp, None, columns, n_rows, false)
}

/// Shared column encoder for native Brakedown and RFC source codes.
fn encode_owned_matrix_columns_with_code<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: Option<usize>,
    mut columns: Vec<Vec<F>>,
    n_rows: usize,
    use_rfc: bool,
) -> Result<EncodedColumnMatrix<F, C>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    if n_rows == 0 || columns.iter().any(|column| column.len() > n_rows) {
        return Err(Error::EncodingError);
    }

    #[cfg(feature = "std")]
    let timings_enabled = std::env::var_os("BRAKEFOLD_TIMINGS").is_some();
    #[cfg(feature = "std")]
    let total_start = Instant::now();
    #[cfg(feature = "std")]
    let mut start = Instant::now();
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("Brakefold commit internal timings");
        println!(
            "  level={:?}, rows={}, cols={}, entries={}",
            level,
            n_rows,
            columns.len(),
            n_rows * columns.len()
        );
    }

    let n_cols = columns.len();
    let n_ext_cols = match level {
        Some(level) => BrakedownCode::<F, C, H>::codeword_len_from_level(pp, level)?,
        None => n_rows.checked_mul(2).ok_or(Error::EncodingError)?,
    };
    if n_cols == 0 || n_ext_cols == 0 {
        return Err(Error::EncodingError);
    }
    // Grow one column at a time before entering Rayon. The owned encoder
    // extends each message column to the full codeword length; reserving here
    // prevents every worker from reallocating a large column concurrently.
    for column in &mut columns {
        if column.capacity() < n_ext_cols {
            column.reserve_exact(n_ext_cols - column.len());
        }
    }
    #[cfg(feature = "parallel")]
    let encoded_cols = columns
        .into_par_iter()
        .map(|mut column| {
            column.resize(n_rows, F::zero());
            let encoded = match level {
                Some(level) if use_rfc =>
                    BrakedownCode::<F, C, H>::rfc_encode_owned_from_level(column, pp, level)?,
                Some(level) =>
                    BrakedownCode::<F, C, H>::encode_owned_from_level_serial_projection(column, pp, level)?,
                None => {
                    column.resize(n_ext_cols, F::zero());
                    encode_foldable_circle_rs_in_place(&mut column, n_rows)?;
                    column
                }
            };
            if encoded.len() != n_ext_cols {
                return Err(Error::EncodingError);
            }
            Ok(encoded)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    #[cfg(not(feature = "parallel"))]
    let encoded_cols = {
        let mut encoded_cols = Vec::with_capacity(n_cols);
        for mut column in columns {
            column.resize(n_rows, F::zero());
            let encoded = match level {
                Some(level) if use_rfc =>
                    BrakedownCode::<F, C, H>::rfc_encode_owned_from_level(column, pp, level)?,
                Some(level) =>
                    BrakedownCode::<F, C, H>::encode_owned_from_level_serial_projection(column, pp, level)?,
                None => {
                    column.resize(n_ext_cols, F::zero());
                    encode_foldable_circle_rs_in_place(&mut column, n_rows)?;
                    column
                }
            };
            if encoded.len() != n_ext_cols {
                return Err(Error::EncodingError);
            }
            encoded_cols.push(encoded);
        }
        encoded_cols
    };
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("  encode columns: {:.6} s", start.elapsed().as_secs_f64());
    }
    #[cfg(feature = "std")]
    {
        start = Instant::now();
    }

    let col_hash_params = H::Parameters::default();
    #[cfg(feature = "parallel")]
    let merkle_leaves = (0..n_ext_cols)
        .into_par_iter()
        .map(|row| {
            H::evaluate(&col_hash_params, encoded_column_row(&encoded_cols, row))
                .map(Into::into)
                .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let merkle_leaves = (0..n_ext_cols)
        .map(|row| {
            H::evaluate(&col_hash_params, encoded_column_row(&encoded_cols, row))
                .map(Into::into)
                .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("  hash leaves: {:.6} s", start.elapsed().as_secs_f64());
    }
    #[cfg(feature = "std")]
    {
        start = Instant::now();
    }

    let leaf_hash_param = LeafParam::<C>::default();
    let two_to_one_hash_param = TwoToOneParam::<C>::default();
    let col_tree =
        create_merkle_tree::<C>(merkle_leaves, &leaf_hash_param, &two_to_one_hash_param)?;
    #[cfg(feature = "std")]
    if timings_enabled {
        println!(
            "  build Merkle tree: {:.6} s",
            start.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "std")]
    {
        start = Instant::now();
    }

    let commitment = BrakefoldCommitment {
        root: col_tree.root(),
    };
    let encoded = EncodedColumnMatrix {
        commitment,
        encoded_cols,
        n_ext_rows: n_ext_cols,
        n_cols,
        col_tree,
    };
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("  build cache: {:.6} s", start.elapsed().as_secs_f64());
        println!(
            "  total inside commit: {:.6} s",
            total_start.elapsed().as_secs_f64()
        );
    }
    Ok(encoded)
}

/// Encodes a borrowed row-major matrix from the requested code level.
fn encode_borrowed_matrix_at_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
) -> Result<EncodedMatrix<F, C, H>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_matrix_entries_with_code(
        pp,
        MatrixEncoding::Brakedown { level },
        MatrixEntries::Borrowed(entries),
        n_rows,
        n_cols,
    )
}

/// Encodes an owned row-major matrix from the requested code level.
fn encode_owned_matrix_at_level<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    level: usize,
    entries: Vec<F>,
    n_rows: usize,
    n_cols: usize,
) -> Result<EncodedMatrix<F, C, H>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    encode_matrix_entries_with_code(
        pp,
        MatrixEncoding::Brakedown { level },
        MatrixEntries::Owned(entries),
        n_rows,
        n_cols,
    )
}

/// Implements shared owned/borrowed matrix encoding and commitment construction.
fn encode_matrix_entries_with_code<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    encoding: MatrixEncoding,
    entries: MatrixEntries<'_, F>,
    n_rows: usize,
    n_cols: usize,
) -> Result<EncodedMatrix<F, C, H>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Default + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let entries_len = match &entries {
        MatrixEntries::Borrowed(entries) => entries.len(),
        MatrixEntries::Owned(entries) => entries.len(),
        MatrixEntries::ImplicitColumns(columns) => {
            if columns.len() != n_cols || columns.iter().any(|column| column.len() > n_rows) {
                return Err(Error::EncodingError);
            }
            n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?
        }
    };
    if entries_len != n_rows * n_cols {
        return Err(Error::EncodingError);
    }

    #[cfg(feature = "std")]
    let timings_enabled = std::env::var_os("BRAKEFOLD_TIMINGS").is_some();
    #[cfg(feature = "std")]
    let total_start = Instant::now();
    #[cfg(feature = "std")]
    let mut start = Instant::now();
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("Brakefold commit internal timings");
        let code = match encoding {
            MatrixEncoding::Brakedown { .. } => "Brakedown",
            MatrixEncoding::FoldableCircleRs => "foldable Circle-RS",
        };
        println!(
            "  code={code}, rows={}, cols={}, entries={}",
            n_rows, n_cols, entries_len
        );
    }

    let n_ext_cols = match encoding {
        MatrixEncoding::Brakedown { level } => {
            BrakedownCode::<F, C, H>::codeword_len_from_level(pp, level)?
        }
        MatrixEncoding::FoldableCircleRs => n_rows.checked_mul(2).ok_or(Error::EncodingError)?,
    };
    if n_ext_cols < n_rows {
        return Err(Error::EncodingError);
    }
    let encoded_len = n_cols.checked_mul(n_ext_cols).ok_or(Error::EncodingError)?;
    let encoded_col_entries = match entries {
        MatrixEntries::Borrowed(entries) => {
            let mut encoded = vec![F::zero(); encoded_len];
            #[cfg(feature = "parallel")]
            encoded
                .par_chunks_mut(n_ext_cols)
                .enumerate()
                .try_for_each(|(col, output)| {
                    let start = col * n_rows;
                    output[..n_rows].copy_from_slice(&entries[start..start + n_rows]);
                    match encoding {
                        MatrixEncoding::Brakedown { level } => {
                            BrakedownCode::<F, C, H>::encode_from_level_serial_projection_in_place(
                                output, pp, level,
                            )?;
                        }
                        MatrixEncoding::FoldableCircleRs => {
                            encode_foldable_circle_rs_in_place(output, n_rows)?;
                        }
                    }
                    Ok::<(), Error>(())
                })?;
            #[cfg(not(feature = "parallel"))]
            for (col, output) in encoded.chunks_mut(n_ext_cols).enumerate() {
                let start = col * n_rows;
                output[..n_rows].copy_from_slice(&entries[start..start + n_rows]);
                match encoding {
                    MatrixEncoding::Brakedown { level } => {
                        BrakedownCode::<F, C, H>::encode_from_level_serial_projection_in_place(
                            output, pp, level,
                        )?;
                    }
                    MatrixEncoding::FoldableCircleRs => {
                        encode_foldable_circle_rs_in_place(output, n_rows)?;
                    }
                }
            }
            encoded
        }
        MatrixEntries::Owned(mut entries) => {
            entries.resize(encoded_len, F::zero());
            for col in (0..n_cols).rev() {
                let source_start = col * n_rows;
                let target_start = col * n_ext_cols;
                entries.copy_within(source_start..source_start + n_rows, target_start);
            }
            #[cfg(feature = "parallel")]
            entries
                .par_chunks_mut(n_ext_cols)
                .try_for_each(|output| match encoding {
                    MatrixEncoding::Brakedown { level } => {
                        BrakedownCode::<F, C, H>::encode_from_level_serial_projection_in_place(
                            output, pp, level,
                        )
                    }
                    MatrixEncoding::FoldableCircleRs => {
                        encode_foldable_circle_rs_in_place(output, n_rows)
                    }
                })?;
            #[cfg(not(feature = "parallel"))]
            for output in entries.chunks_mut(n_ext_cols) {
                match encoding {
                    MatrixEncoding::Brakedown { level } => {
                        BrakedownCode::<F, C, H>::encode_from_level_serial_projection_in_place(
                            output, pp, level,
                        )?;
                    }
                    MatrixEncoding::FoldableCircleRs => {
                        encode_foldable_circle_rs_in_place(output, n_rows)?;
                    }
                }
            }
            entries
        }
        MatrixEntries::ImplicitColumns(columns) => {
            let mut encoded = vec![F::zero(); encoded_len];
            #[cfg(feature = "parallel")]
            encoded
                .par_chunks_mut(n_ext_cols)
                .zip(columns.into_par_iter())
                .try_for_each(|(output, column)| {
                    output[..column.len()].copy_from_slice(&column);
                    match encoding {
                        MatrixEncoding::Brakedown { level } => {
                            BrakedownCode::<F, C, H>::encode_from_level_serial_projection_in_place(
                                output, pp, level,
                            )
                        }
                        MatrixEncoding::FoldableCircleRs => {
                            encode_foldable_circle_rs_in_place(output, n_rows)
                        }
                    }
                })?;
            #[cfg(not(feature = "parallel"))]
            for (output, column) in encoded.chunks_mut(n_ext_cols).zip(columns) {
                output[..column.len()].copy_from_slice(&column);
                match encoding {
                    MatrixEncoding::Brakedown { level } => {
                        BrakedownCode::<F, C, H>::encode_from_level_serial_projection_in_place(
                            output, pp, level,
                        )?;
                    }
                    MatrixEncoding::FoldableCircleRs => {
                        encode_foldable_circle_rs_in_place(output, n_rows)?;
                    }
                }
            }
            encoded
        }
    };
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("  encode columns: {:.6} s", start.elapsed().as_secs_f64());
    }
    #[cfg(feature = "std")]
    {
        start = Instant::now();
    }

    let col_hash_params = H::Parameters::default();
    #[cfg(feature = "parallel")]
    let merkle_leaves = (0..n_ext_cols)
        .into_par_iter()
        .map(|row| {
            H::evaluate(
                &col_hash_params,
                encoded_row(&encoded_col_entries, n_ext_cols, n_cols, row),
            )
            .map(Into::into)
            .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let merkle_leaves = (0..n_ext_cols)
        .map(|row| {
            H::evaluate(
                &col_hash_params,
                encoded_row(&encoded_col_entries, n_ext_cols, n_cols, row),
            )
            .map(Into::into)
            .map_err(|_| Error::HashingError)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("  hash leaves: {:.6} s", start.elapsed().as_secs_f64());
    }
    #[cfg(feature = "std")]
    {
        start = Instant::now();
    }

    let leaf_hash_param = LeafParam::<C>::default();
    let two_to_one_hash_param = TwoToOneParam::<C>::default();
    let col_tree =
        create_merkle_tree::<C>(merkle_leaves, &leaf_hash_param, &two_to_one_hash_param)?;
    #[cfg(feature = "std")]
    if timings_enabled {
        println!(
            "  build Merkle tree: {:.6} s",
            start.elapsed().as_secs_f64()
        );
    }
    #[cfg(feature = "std")]
    {
        start = Instant::now();
    }

    let commitment = BrakefoldCommitment {
        root: col_tree.root(),
    };
    let cache = BrakefoldCommitmentCache {
        witness: Vec::new(),
        encoded_entries: encoded_col_entries,
        n_ext_rows: n_ext_cols,
        n_cols,
        col_tree,
        _hash: PhantomData,
    };
    #[cfg(feature = "std")]
    if timings_enabled {
        println!("  build cache: {:.6} s", start.elapsed().as_secs_f64());
        println!(
            "  total inside commit: {:.6} s",
            total_start.elapsed().as_secs_f64()
        );
    }
    Ok(EncodedMatrix { commitment, cache })
}

/// Extracts one logical row from flattened column-major encoded entries.
pub(crate) fn encoded_row<F: PrimeField>(
    encoded_entries: &[F],
    n_ext_rows: usize,
    n_cols: usize,
    row: usize,
) -> Vec<F> {
    (0..n_cols)
        .map(|col| encoded_entries[col * n_ext_rows + row])
        .collect()
}

/// Extracts one logical row from separately stored encoded columns.
pub(crate) fn encoded_column_row<F: PrimeField>(encoded_cols: &[Vec<F>], row: usize) -> Vec<F> {
    encoded_cols.iter().map(|column| column[row]).collect()
}

/// Extracts the systematic witness values from encoded matrix storage.
fn systematic_witness_from_encoded_entries<F: PrimeField + Send + Sync>(
    encoded_entries: &[F],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<F>, Error> {
    if n_rows > n_ext_rows
        || n_cols == 0
        || encoded_entries.len() != n_ext_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }

    let mut witness = vec![F::zero(); n_rows * n_cols];
    #[cfg(feature = "parallel")]
    witness
        .par_chunks_mut(n_rows)
        .enumerate()
        .for_each(|(col, output)| {
            let start = col * n_ext_rows;
            output.clone_from_slice(&encoded_entries[start..start + n_rows]);
        });
    #[cfg(not(feature = "parallel"))]
    {
        for col in 0..n_cols {
            let start = col * n_ext_rows;
            let output = &mut witness[col * n_rows..(col + 1) * n_rows];
            output.clone_from_slice(&encoded_entries[start..start + n_rows]);
        }
    }
    Ok(witness)
}

/// Folds the systematic encoded entries by the supplied column weights.
pub(crate) fn systematic_fold_from_encoded_entries<F: PrimeField + Send + Sync>(
    encoded_entries: &[F],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    col_weights: &[F],
) -> Result<Vec<F>, Error> {
    if n_rows > n_ext_rows
        || n_cols == 0
        || col_weights.len() != n_cols
        || encoded_entries.len() != n_ext_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }

    const FOLD_CHUNK_ROWS: usize = 4096;
    let mut folded = vec![F::zero(); n_rows];
    #[cfg(feature = "parallel")]
    folded
        .par_chunks_mut(FOLD_CHUNK_ROWS)
        .enumerate()
        .for_each(|(chunk, output)| {
            let row_start = chunk * FOLD_CHUNK_ROWS;
            let row_end = row_start + output.len();
            for (col, weight) in col_weights.iter().copied().enumerate() {
                let col_start = col * n_ext_rows + row_start;
                let source = &encoded_entries[col_start..col_start + (row_end - row_start)];
                for (dst, src) in output.iter_mut().zip(source.iter().copied()) {
                    *dst += src * weight;
                }
            }
        });
    #[cfg(not(feature = "parallel"))]
    {
        for output in folded.chunks_mut(FOLD_CHUNK_ROWS).enumerate() {
            let (chunk, output) = output;
            let row_start = chunk * FOLD_CHUNK_ROWS;
            let row_end = row_start + output.len();
            for (col, weight) in col_weights.iter().copied().enumerate() {
                let col_start = col * n_ext_rows + row_start;
                let source = &encoded_entries[col_start..col_start + (row_end - row_start)];
                for (dst, src) in output.iter_mut().zip(source.iter().copied()) {
                    *dst += src * weight;
                }
            }
        }
    }
    Ok(folded)
}

/// Validates encoded storage length and matrix shape invariants.
pub(crate) fn validate_encoded_entries<F: PrimeField>(
    encoded_entries: &[F],
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    expected_rows
        .checked_mul(expected_cols)
        .is_some_and(|expected_len| encoded_entries.len() == expected_len)
}

#[cfg(test)]
/// Flattens column-encoded storage into the commitment leaf order.
fn flatten_encoded_entries<F: PrimeField + Send + Sync>(
    encoded_cols: &[Vec<F>],
    n_ext_rows: usize,
    n_cols: usize,
) -> Vec<F> {
    let mut encoded_col_entries = vec![F::zero(); n_ext_rows * n_cols];
    for col in 0..n_cols {
        encoded_col_entries[col * n_ext_rows..(col + 1) * n_ext_rows]
            .clone_from_slice(&encoded_cols[col]);
    }
    encoded_col_entries
}

/// Builds the Merkle tree over encoded matrix leaves.
pub(crate) fn create_merkle_tree<C>(
    mut leaves: Vec<C::Leaf>,
    leaf_hash_param: &LeafParam<C>,
    two_to_one_hash_param: &TwoToOneParam<C>,
) -> Result<MerkleTree<C>, Error>
where
    C: Config,
    C::Leaf: Default + Clone + Send + AsRef<C::Leaf>,
{
    leaves.resize(leaves.len().next_power_of_two(), C::Leaf::default());
    MerkleTree::<C>::new(leaf_hash_param, two_to_one_hash_param, leaves)
        .map_err(|_| Error::HashingError)
}

/// Serializes a digest into its canonical byte representation.
fn serialized_digest<T: CanonicalSerialize>(item: &T) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::TranscriptError)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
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
            <Self as TwoToOneCRHScheme>::evaluate(
                parameters,
                left_input.borrow(),
                right_input.borrow(),
            )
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

    /// Computes the setup size needed for the requested witness dimensions.
    fn setup_log_for_witness(n_witness: usize, stride: usize, alpha_inv: usize) -> usize {
        let n_cols = (1usize << stride) * alpha_inv;
        let target_rows = n_witness / n_cols;
        assert_eq!(target_rows * n_cols, n_witness);
        let default_pp = TestPP::default();
        let brakedown_log_n = (default_pp.log_rs_n..=n_witness.ilog2() as usize + 16)
            .find(|max_log_n| {
                TestPP::new(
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
            .expect("test parameters should admit an exact Brakedown row count");
        brakedown_log_n + n_cols.ilog2() as usize
    }

    /// Evaluates a column-major test witness at a multilinear point.
    fn evaluate_column_major_mle(witness: &[Fr], n_rows: usize, n_cols: usize, point: &[Fr]) -> Fr {
        assert!(n_cols.is_power_of_two() && n_rows.is_power_of_two());
        let col_log = n_cols.ilog2() as usize;
        assert_eq!(point.len(), col_log + n_rows.ilog2() as usize);
        let col_weights = xi::xi_from_challenges(&point[..col_log]);
        let row_weights = xi::xi_from_challenges(&point[col_log..]);
        (0..n_rows)
            .map(|row| {
                let row_weight = row_weights[row];
                (0..n_cols)
                    .map(|col| witness[col * n_rows + row] * row_weight * col_weights[col])
                    .sum::<Fr>()
            })
            .sum()
    }

    #[test]
    /// Covers the `recursive_commit_open_verify` regression scenario.
    fn test_recursive_commit_open_verify() {
        let stride = 2;
        let alpha_inv = 4;
        let n_witness = 1usize << 16;
        let pc = TestPC::new(n_witness, stride, alpha_inv);
        let mut rng = test_rng();
        let pp = pc.setup(
            setup_log_for_witness(n_witness, stride, alpha_inv),
            &mut rng,
        );
        assert!(pp.h_roots.is_some());
        assert!(pp.tail_h_star_roots.is_none());
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = (1usize << stride) * alpha_inv;
        assert_eq!(n_rows * n_cols, n_witness);

        let witness = (0..n_witness)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..(n_cols.ilog2() as usize + n_rows.ilog2() as usize))
            .map(|idx| fr((idx as u64) * 2 + 3))
            .collect::<Vec<_>>();
        let value = evaluate_column_major_mle(&witness, n_rows, n_cols, &point);

        let (borrowed_commitment, borrowed_cache) = pc.commit(&pp, &witness).unwrap();
        let encoded_len = BrakedownCode::<
            Fr,
            MerkleTreeParams,
            ColHasher<Fr, Blake2s256>,
        >::codeword_len_from_level(&pp, 0)
        .unwrap()
            * n_cols;
        let mut owned_witness = Vec::with_capacity(encoded_len);
        owned_witness.extend_from_slice(&witness);
        let (commitment, cache) = pc.commit_owned(&pp, owned_witness).unwrap();
        assert_eq!(commitment.root, borrowed_commitment.root);
        assert_eq!(cache.encoded_entries, borrowed_cache.encoded_entries);
        assert_eq!(cache.n_ext_rows, borrowed_cache.n_ext_rows);
        assert_eq!(cache.n_cols, borrowed_cache.n_cols);
        let mut proof = pc.open(&pp, &commitment, &point, &cache).unwrap();
        assert_eq!(proof.instances.len(), 1);
        assert!(!proof.instances[0].recursive.rounds.is_empty());
        let (base_level, _) = recursive::switchfold_base_level(&pp, n_cols).unwrap();
        assert_eq!(proof.instances[0].recursive.rounds.len(), base_level + 1);
        assert!(proof.decide.is_some());

        assert!(pc.verify(&pp, &commitment, &point, value, &proof).unwrap());

        let response = proof
            .decide
            .as_mut()
            .expect("decide proof")
            .transcript
            .trans_seq
            .iter_mut()
            .skip(1)
            .rev()
            .find(|element| matches!(element, fsproof::helper_trans::TransElem::Response(_)))
            .expect("generator reduction response");
        if let fsproof::helper_trans::TransElem::Response(value) = response {
            *value += fr(1);
        }
        assert!(
            !pc.verify(&pp, &commitment, &point, value, &proof)
                .unwrap_or(false),
            "tampered RS generator reduction must be rejected"
        );
    }

    #[test]
    /// Covers the `column_major_commit_matches_row_major_brakedown_commit` regression scenario.
    fn test_column_major_commit_matches_row_major_brakedown_commit() {
        let stride = 2;
        let alpha_inv = 4;
        let n_witness = 1usize << 16;
        let pc = TestPC::new(n_witness, stride, alpha_inv);
        let mut rng = test_rng();
        let pp = pc.setup(
            setup_log_for_witness(n_witness, stride, alpha_inv),
            &mut rng,
        );
        let (_, n_rows) = pp.matrix_dimensions();
        let n_cols = (1usize << stride) * alpha_inv;
        assert_eq!(n_rows * n_cols, n_witness);

        let column_major_witness = (0..n_witness)
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let row_major_witness = (0..n_rows)
            .flat_map(|row| {
                let witness = &column_major_witness;
                (0..n_cols).map(move |col| witness[col * n_rows + row])
            })
            .collect::<Vec<_>>();

        let row_encoded_cols = (0..n_cols)
            .map(|col| {
                let column = (0..n_rows)
                    .map(|row| row_major_witness[row * n_cols + col])
                    .collect::<Vec<_>>();
                BrakedownCode::<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>::encode_serial_projection(
                    &column,
                    &pp,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let row_n_ext_rows = row_encoded_cols.first().map_or(0, Vec::len);
        let row_encoded_entries =
            flatten_encoded_entries(&row_encoded_cols, row_n_ext_rows, n_cols);
        let col_hash_params = ();
        let row_merkle_leaves = (0..row_n_ext_rows)
            .map(|row| {
                ColHasher::<Fr, Blake2s256>::evaluate(
                    &col_hash_params,
                    encoded_row(&row_encoded_entries, row_n_ext_rows, n_cols, row),
                )
                .map(Into::into)
                .unwrap()
            })
            .collect::<Vec<_>>();
        let leaf_hash_param = LeafParam::<MerkleTreeParams>::default();
        let two_to_one_hash_param = TwoToOneParam::<MerkleTreeParams>::default();
        let row_tree = create_merkle_tree::<MerkleTreeParams>(
            row_merkle_leaves,
            &leaf_hash_param,
            &two_to_one_hash_param,
        )
        .unwrap();

        let (column_commitment, column_cache) = pc.commit(&pp, &column_major_witness).unwrap();

        assert_eq!(column_commitment.root, row_tree.root());
        assert_eq!(column_cache.n_ext_rows, row_n_ext_rows);
        assert_eq!(column_cache.n_cols, n_cols);
        assert_eq!(column_cache.encoded_entries, row_encoded_entries);
    }
}
