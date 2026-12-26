//! Authenticated FACS tensor CodeSwitch with Homogenize, Batch and an exact decider.
//!
//! Uses Sections 6.1--6.3 and the tensor identity of Section 7 of ePrint
//! 2025/737, specialized to `C' = C = TC[B, 2]`. A direct degree-two sumcheck
//! replaces Figure 8's lifted generator oracles: its terminal evaluations bind
//! to the fixed setup index through bounded matrix claims checked by Decide.
//! See FACS.md for the specialized reduction and its scope.
//! `verify_reduction` checks the succinct
//! reduction (paper verifier V) only; `verify` composes V with the linear-time
//! exact decider D. V reads committed-index evaluations from the proof and
//! reduces them to pending MEP claims; it never evaluates the dense generator.
//! The final message is a decider witness, NOT a succinct terminal proof.
//! This is the polynomial-opening layer, not the R1CS CAST compiler of Section 10.

use ark_ff::{BigInteger, PrimeField};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use blake2::{Blake2s256, Digest};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::{
    borrow::Cow,
    collections::HashSet,
    sync::OnceLock,
    time::{Duration, Instant},
};

use crate::facs::{
    boolean_mle_eval, equality_tensor_weights, FacsBaseCode, FacsProximityParameters,
    FacsTensorCode, FacsTensorDimensions,
};
#[path = "facs_merkle.rs"]
mod merkle;
use merkle::{absorb_framed, verify_merkle_siblings, Blake2sMerkleTree};
use atomic_proof::atomic_protocol::EvalWithPointVec;

#[path = "facs_tables.rs"]
mod tables;
use tables::{round_polynomial, Table};

type Root = [u8; 32];
const LEAF_SYMBOLS: usize = 32;

/// Transcript domain and benchmark identifier for the fixed-index reduction.
/// Proofs and verifier parameters from v1 and v2 are incompatible.
pub const FACS_PROTOCOL_VERSION: &str = "FACS-PC-v3-matrix-decide";

/// Root of the encoded tensor message. Dimensions are fixed by the verifier key.
#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct FacsCommitment {
    pub root: Root,
}

/// A packed authenticated oracle query; indices are derived by the verifier.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct FacsOracleQuery<F: PrimeField> {
    pub values: Vec<F>,
    pub siblings: Vec<Root>,
}

/// Response-only reduction proof. No prover-selected challenges are accepted.
#[derive(Clone, Debug, Default, CanonicalSerialize, CanonicalDeserialize)]
pub struct FacsReductionProof<F: PrimeField> {
    pub fields: Vec<Vec<F>>,
    pub roots: Vec<Root>,
    pub queries: Vec<FacsOracleQuery<F>>,
}

/// Canonical compressed reduction bytes, excluding the terminal witness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FacsReductionSizeBreakdown {
    pub field_element_bytes: usize,
    pub field_message_vectors: usize,
    pub field_message_elements: usize,
    pub field_message_bytes: usize,
    pub root_count: usize,
    pub root_bytes: usize,
    pub query_records: usize,
    pub query_value_elements: usize,
    pub query_value_bytes: usize,
    pub sibling_hashes: usize,
    pub sibling_hash_bytes: usize,
    pub serialization_overhead_bytes: usize,
    pub reduction_bytes: usize,
}

impl<F: PrimeField> FacsReductionProof<F> {
    /// Counts the current canonical representation without allocating proof bytes.
    /// Repeated packed leaves and Merkle siblings are counted as transmitted.
    pub fn size_breakdown(&self) -> FacsReductionSizeBreakdown {
        let field_element_bytes = F::from(0u64).compressed_size();
        let field_message_elements = self.fields.iter().map(Vec::len).sum::<usize>();
        let query_value_elements = self
            .queries
            .iter()
            .map(|query| query.values.len())
            .sum::<usize>();
        let sibling_hashes = self
            .queries
            .iter()
            .map(|query| query.siblings.len())
            .sum::<usize>();
        let field_message_bytes = field_message_elements * field_element_bytes;
        let root_bytes = self.roots.len() * 32;
        let query_value_bytes = query_value_elements * field_element_bytes;
        let sibling_hash_bytes = sibling_hashes * 32;
        let reduction_bytes = self.compressed_size();
        let payload_bytes =
            field_message_bytes + root_bytes + query_value_bytes + sibling_hash_bytes;
        FacsReductionSizeBreakdown {
            field_element_bytes,
            field_message_vectors: self.fields.len(),
            field_message_elements,
            field_message_bytes,
            root_count: self.roots.len(),
            root_bytes,
            query_records: self.queries.len(),
            query_value_elements,
            query_value_bytes,
            sibling_hashes,
            sibling_hash_bytes,
            serialization_overhead_bytes: reduction_bytes - payload_bytes,
            reduction_bytes,
        }
    }
}

/// Incremental terminal-witness work after the accumulation proof is complete.
/// All final-message construction, encoding and authentication are accumulation
/// work. This handoff only moves its already-owned vector; it does not serialize
/// a terminal witness or execute the verifier-side decider D.
#[derive(Clone, Copy, Debug, Default)]
pub struct FacsProverTiming {
    pub terminal_witness_handoff: Duration,
}

/// Complete opening, including the explicit linear-size decider witness.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct FacsProof<F: PrimeField> {
    pub reduction: FacsReductionProof<F>,
    pub decider_message: Vec<F>,
}

/// A dynamic MEP and bounded fixed-index claims remaining for the exact decider.
/// Matrix claims are ordered by setup block and share the Homogenize point.
#[derive(Clone, Debug)]
pub struct FacsAccumulator<F: PrimeField> {
    pub commitment: FacsCommitment,
    pub claim: EvalWithPointVec<F>,
    pub matrix_claims: Vec<EvalWithPointVec<F>>,
    setup_digest: Root,
}

/// Exact final checks, both excluded from accumulation-verifier time.
#[derive(Clone, Copy, Debug, Default)]
pub struct FacsDeciderTiming {
    pub message_check: Duration,
    pub matrix_check: Duration,
}

/// Succinct verification metadata; contains no generator or witness tables.
#[derive(Clone, Debug)]
pub struct FacsVerifierParameters {
    dimensions: FacsTensorDimensions,
    proximity: FacsProximityParameters,
    index_roots: Vec<Root>,
    setup_digest: Root,
    batch_queries: usize,
}

impl FacsVerifierParameters {
    pub fn dimensions(&self) -> FacsTensorDimensions {
        self.dimensions
    }
    pub fn proximity(&self) -> FacsProximityParameters {
        self.proximity
    }
    pub fn batch_queries(&self) -> usize {
        self.batch_queries
    }
}

#[derive(Clone)]
struct Oracle<F: PrimeField> {
    message: Table<F>,
    word: Option<Table<F>>,
    tree: Blake2sMerkleTree,
}

/// Prover-only setup index and its authenticated codewords.
pub struct FacsSetupCache<F: PrimeField> {
    oracles: Vec<Oracle<F>>,
}

/// Prover-only original message, codeword and authentication tree.
pub struct FacsCommitmentState<F: PrimeField> {
    oracle: Oracle<F>,
}

/// FACS polynomial-opening facade, usable with either existing base-code adapter.
pub struct FacsPC<F: PrimeField, B> {
    code: FacsTensorCode<F, B>,
    // Bound only by setup generated with this object's immutable base code.
    setup_digest: OnceLock<Root>,
}

impl<F: PrimeField + Send + Sync, B: FacsBaseCode<F>> FacsPC<F, B> {
    /// Selects delta_C/32 batching slack and reserves eight sampling bits.
    pub fn new(base: B, security_bits: usize) -> Result<Self, Error> {
        Self::with_batch_slack_divisor(base, security_bits, 32)
    }

    /// Selects epsilon_b = delta_C/divisor; divisor 64 reproduces the old profile.
    /// The midpoint radius and every intermediate IMEP must satisfy Appendix E.1.
    pub fn with_batch_slack_divisor(
        base: B,
        security_bits: usize,
        divisor: usize,
    ) -> Result<Self, Error> {
        // With epsilon = 11*delta_C/48 - epsilon_b, the largest IMEP radius
        // is epsilon + 2*epsilon_b. Its printed range requires divisor > 144/5.
        if divisor < 29 {
            return Err(Error::InvalidParameters(
                "FACS midpoint profile requires a batch slack divisor of at least 29".into(),
            ));
        }
        if security_bits == 0
            || security_bits
                .checked_add(32)
                .is_none_or(|bits| bits > F::MODULUS_BIT_SIZE as usize)
        {
            return Err(Error::InvalidParameters(
                "FACS requires at least 32 field-size margin bits".into(),
            ));
        }
        let distance = base.relative_distance(security_bits + 8)?;
        let loss = distance * distance / divisor as f64;
        let code = FacsTensorCode::new(base, security_bits + 8, loss)?;
        let p = code.proximity();
        if !(p.proximity_radius + 2.0 * loss < p.tensor_relative_distance / 3.0 - 2.0 * loss) {
            return Err(Error::InvalidParameters(
                "FACS intermediate IMEP radius exceeds the Appendix E.1 range".into(),
            ));
        }
        Ok(Self {
            code,
            setup_digest: OnceLock::new(),
        })
    }

    /// Selects epsilon_b and epsilon jointly while preserving the sampling
    /// reserve and every intermediate IMEP range in Appendix E.1.
    pub fn with_radius(
        base: B,
        security_bits: usize,
        batch_distance_loss: f64,
        proximity_radius: f64,
    ) -> Result<Self, Error> {
        if security_bits == 0
            || security_bits
                .checked_add(32)
                .is_none_or(|bits| bits > F::MODULUS_BIT_SIZE as usize)
        {
            return Err(Error::InvalidParameters(
                "FACS requires at least 32 field-size margin bits".into(),
            ));
        }
        if !batch_distance_loss.is_finite() || batch_distance_loss <= 0.0 {
            return Err(Error::InvalidParameters(
                "FACS Batch requires a finite positive distance loss".into(),
            ));
        }
        let code = FacsTensorCode::with_radius(
            base,
            security_bits + 8,
            batch_distance_loss,
            proximity_radius,
        )?;
        let p = code.proximity();
        query_count(p.security_bits, batch_distance_loss / 2.0)?;
        if !(p.proximity_radius + 4.0 * batch_distance_loss < p.tensor_relative_distance / 3.0) {
            return Err(Error::InvalidParameters(
                "FACS intermediate IMEP radius exceeds the Appendix E.1 range".into(),
            ));
        }
        Ok(Self {
            code,
            setup_digest: OnceLock::new(),
        })
    }

    pub fn code(&self) -> &FacsTensorCode<F, B> {
        &self.code
    }

    /// Commits the full row-major base-generator index during setup.
    pub fn setup(&self) -> Result<(FacsVerifierParameters, FacsSetupCache<F>), Error> {
        let mut trace = StageTrace::new("setup");
        let index = self.code.build_generator_index()?;
        trace.mark("generator-index");
        let oracles = index
            .into_messages()
            .into_iter()
            .map(|message| Oracle::new(Table::shared(message), &self.code, false))
            .collect::<Result<Vec<_>, Error>>()?;
        trace.mark("commit-index-blocks");
        let index_roots = oracles
            .iter()
            .map(|oracle| oracle.tree.root())
            .collect::<Vec<_>>();
        let dimensions = self.code.dimensions();
        let proximity = self.code.proximity();
        let batch_queries =
            query_count(proximity.security_bits, proximity.batch_distance_loss / 2.0)?;
        let mut vk = FacsVerifierParameters {
            dimensions,
            proximity,
            index_roots,
            setup_digest: [0u8; 32],
            batch_queries,
        };
        vk.setup_digest = verifier_key_digest::<F>(&vk);
        if self.setup_digest.get_or_init(|| vk.setup_digest) != &vk.setup_digest {
            return Err(Error::InvalidCommitment);
        }
        Ok((vk, FacsSetupCache { oracles }))
    }

    /// Encodes and commits an owned message without an example-side witness clone.
    pub fn commit(
        &self,
        message: Vec<F>,
    ) -> Result<(FacsCommitment, FacsCommitmentState<F>), Error> {
        let oracle = Oracle::new(Table::shared(message), &self.code, true)?;
        Ok((
            FacsCommitment {
                root: oracle.tree.root(),
            },
            FacsCommitmentState { oracle },
        ))
    }

    /// Produces the authenticated CodeSwitch and final exact-decider witness.
    pub fn prove(
        &self,
        vk: &FacsVerifierParameters,
        setup: &FacsSetupCache<F>,
        commitment: &FacsCommitment,
        state: &FacsCommitmentState<F>,
        claim: &EvalWithPointVec<F>,
    ) -> Result<FacsProof<F>, Error> {
        self.prove_many(
            vk,
            setup,
            std::slice::from_ref(commitment),
            &[state],
            std::slice::from_ref(claim),
        )
    }

    /// Produces the same proof as `prove` and measures terminal witness handoff.
    pub fn prove_with_timing(
        &self,
        vk: &FacsVerifierParameters,
        setup: &FacsSetupCache<F>,
        commitment: &FacsCommitment,
        state: &FacsCommitmentState<F>,
        claim: &EvalWithPointVec<F>,
    ) -> Result<(FacsProof<F>, FacsProverTiming), Error> {
        self.prove_many_with_timing(
            vk,
            setup,
            std::slice::from_ref(commitment),
            &[state],
            std::slice::from_ref(claim),
        )
    }

    /// Runs the paper verifier V, returning its still-pending MEP claim.
    /// Uses only the verifier key and proof; no base code or generator table is read.
    /// Acceptance of the original opening additionally requires the exact decider D.
    pub fn verify_reduction(
        vk: &FacsVerifierParameters,
        commitment: &FacsCommitment,
        claim: &EvalWithPointVec<F>,
        proof: &FacsReductionProof<F>,
    ) -> Result<FacsAccumulator<F>, Error> {
        Self::verify_reduction_many(
            vk,
            std::slice::from_ref(commitment),
            std::slice::from_ref(claim),
            proof,
        )
    }

    /// FOLD for multiple committed MEP inputs: Homogenize, Batch, CodeSwitch.
    pub fn prove_many(
        &self,
        vk: &FacsVerifierParameters,
        setup: &FacsSetupCache<F>,
        commitments: &[FacsCommitment],
        states: &[&FacsCommitmentState<F>],
        claims: &[EvalWithPointVec<F>],
    ) -> Result<FacsProof<F>, Error> {
        self.prove_many_with_timing(vk, setup, commitments, states, claims)
            .map(|(proof, _)| proof)
    }

    /// Measures only ownership transfer beyond the shared accumulation work.
    pub fn prove_many_with_timing(
        &self,
        vk: &FacsVerifierParameters,
        setup: &FacsSetupCache<F>,
        commitments: &[FacsCommitment],
        states: &[&FacsCommitmentState<F>],
        claims: &[EvalWithPointVec<F>],
    ) -> Result<(FacsProof<F>, FacsProverTiming), Error> {
        self.prove_many_internal(vk, setup, commitments, states, claims, &[])
    }

    /// Continues verified accumulators, preserving every pending matrix claim.
    /// The states encode the corresponding final messages; `commit` can rebuild
    /// them from owned decider messages without deciding the incoming claims.
    pub fn prove_accumulators(
        &self,
        vk: &FacsVerifierParameters,
        setup: &FacsSetupCache<F>,
        accumulators: &[FacsAccumulator<F>],
        states: &[&FacsCommitmentState<F>],
    ) -> Result<FacsProof<F>, Error> {
        let commitments = accumulators
            .iter()
            .map(|a| a.commitment.clone())
            .collect::<Vec<_>>();
        let claims = accumulators
            .iter()
            .map(|a| a.claim.clone())
            .collect::<Vec<_>>();
        self.prove_many_internal(vk, setup, &commitments, states, &claims, accumulators)
            .map(|(proof, _)| proof)
    }

    fn prove_many_internal(
        &self,
        vk: &FacsVerifierParameters,
        setup: &FacsSetupCache<F>,
        commitments: &[FacsCommitment],
        states: &[&FacsCommitmentState<F>],
        claims: &[EvalWithPointVec<F>],
        accumulators: &[FacsAccumulator<F>],
    ) -> Result<(FacsProof<F>, FacsProverTiming), Error> {
        if self.setup_digest.get() != Some(&vk.setup_digest)
            || commitments.is_empty()
            || states.len() != commitments.len()
            || claims.len() != commitments.len()
            || vk.dimensions != self.code.dimensions()
            || setup.oracles.len() != vk.index_roots.len()
            || setup
                .oracles
                .iter()
                .zip(&vk.index_roots)
                .any(|(o, r)| o.tree.root() != *r)
        {
            return Err(Error::InvalidCommitment);
        }
        for ((commitment, state), claim) in commitments.iter().zip(states).zip(claims) {
            if state.oracle.tree.root() != commitment.root
                || state.oracle.message.evaluate(&claim.point)? != claim.value
            {
                return Err(Error::InvalidCommitment);
            }
        }
        let mut session = Session::new(
            vk,
            commitments,
            claims,
            Cow::Owned(FacsReductionProof::default()),
        )?;
        session.code = Some(&self.code);
        session
            .oracles
            .extend(states.iter().map(|state| Cow::Borrowed(&state.oracle)));
        session
            .oracles
            .extend(setup.oracles.iter().map(Cow::Borrowed));
        let matrix_pending = session.bind_accumulators(accumulators, commitments.len())?;
        let (_, final_message) = session.run(claims, matrix_pending)?;
        let final_message = final_message.ok_or(Error::EncodingError)?;
        // The final message was required to commit and authenticate the last
        // accumulator. Handing it to D is an ownership move, not another proof.
        let clock = Instant::now();
        let decider_message = final_message.into_vec()?;
        let timing = FacsProverTiming {
            terminal_witness_handoff: clock.elapsed(),
        };
        Ok((
            FacsProof {
                reduction: session.proof.into_owned(),
                decider_message,
            },
            timing,
        ))
    }

    /// Runs the many-to-one paper verifier V without witness or generator tables.
    /// The returned accumulator is pending until the exact decider D accepts.
    pub fn verify_reduction_many(
        vk: &FacsVerifierParameters,
        commitments: &[FacsCommitment],
        claims: &[EvalWithPointVec<F>],
        proof: &FacsReductionProof<F>,
    ) -> Result<FacsAccumulator<F>, Error> {
        Self::verify_many_internal(vk, commitments, claims, proof, &[])
    }

    /// Verifies a continuation with the full prior accumulators as public inputs.
    /// Raw `verify_reduction_many` inputs do not represent prior accumulators.
    pub fn verify_accumulators(
        vk: &FacsVerifierParameters,
        accumulators: &[FacsAccumulator<F>],
        proof: &FacsReductionProof<F>,
    ) -> Result<FacsAccumulator<F>, Error> {
        let commitments = accumulators
            .iter()
            .map(|a| a.commitment.clone())
            .collect::<Vec<_>>();
        let claims = accumulators
            .iter()
            .map(|a| a.claim.clone())
            .collect::<Vec<_>>();
        Self::verify_many_internal(vk, &commitments, &claims, proof, accumulators)
    }

    fn verify_many_internal(
        vk: &FacsVerifierParameters,
        commitments: &[FacsCommitment],
        claims: &[EvalWithPointVec<F>],
        proof: &FacsReductionProof<F>,
        accumulators: &[FacsAccumulator<F>],
    ) -> Result<FacsAccumulator<F>, Error> {
        let mut session = Session::<F, B>::new(vk, commitments, claims, Cow::Borrowed(proof))?;
        let matrix_pending = session.bind_accumulators(accumulators, commitments.len())?;
        let (accumulator, _) = session.run(claims, matrix_pending)?;
        if session.field_cursor != session.proof.fields.len()
            || session.root_cursor != session.proof.roots.len()
            || session.query_cursor != session.proof.queries.len()
        {
            return Err(Error::InvalidCommitment);
        }
        Ok(accumulator)
    }

    /// Composes many-to-one accumulation verification with the exact decider D.
    pub fn verify_many(
        &self,
        vk: &FacsVerifierParameters,
        commitments: &[FacsCommitment],
        claims: &[EvalWithPointVec<F>],
        proof: &FacsProof<F>,
    ) -> Result<bool, Error> {
        if vk.dimensions != self.code.dimensions() {
            return Ok(false);
        }
        let accumulator =
            match Self::verify_reduction_many(vk, commitments, claims, &proof.reduction) {
                Ok(accumulator) => accumulator,
                Err(_) => return Ok(false),
            };
        self.decide(&accumulator, &proof.decider_message)
    }

    /// Closes the dynamic MEP and the fixed-matrix claims exactly.
    /// `setup()` must have bound this object's base code to the accumulator key.
    pub fn decide(&self, accumulator: &FacsAccumulator<F>, message: &[F]) -> Result<bool, Error> {
        self.decide_with_timing(accumulator, message)
            .map(|(accepted, _)| accepted)
    }

    /// Separately times the final dynamic-message and component-matrix checks.
    pub fn decide_with_timing(
        &self,
        accumulator: &FacsAccumulator<F>,
        message: &[F],
    ) -> Result<(bool, FacsDeciderTiming), Error> {
        let mut timing = FacsDeciderTiming::default();
        let d = self.code.dimensions();
        let blocks = d.base_codeword_len / d.base_message_len;
        let clock = Instant::now();
        if self.setup_digest.get() != Some(&accumulator.setup_digest)
            || message.len() != d.message_len
            || accumulator.claim.point.len() != d.message_len.ilog2() as usize
            || accumulator.matrix_claims.len() != blocks
            || accumulator
                .matrix_claims
                .iter()
                .any(|claim| claim.point != accumulator.claim.point)
            || boolean_mle_eval(message, &accumulator.claim.point)? != accumulator.claim.value
        {
            timing.message_check = clock.elapsed();
            return Ok((false, timing));
        }
        let word = self.code.encode(message)?;
        let message_ok = word_tree(&word)?.root() == accumulator.commitment.root;
        drop(word);
        timing.message_check = clock.elapsed();
        if !message_ok {
            return Ok((false, timing));
        }
        // The same shared point serves every block, so one base encoding closes
        // all fixed-matrix obligations. No matrix witness or Merkle Batch is needed.
        let clock = Instant::now();
        let values = self.matrix_evaluations(&accumulator.claim.point)?;
        let matrix_ok = values
            .iter()
            .zip(&accumulator.matrix_claims)
            .all(|(value, claim)| *value == claim.value);
        timing.matrix_check = clock.elapsed();
        Ok((matrix_ok, timing))
    }

    fn matrix_evaluations(&self, point: &[F]) -> Result<Vec<F>, Error> {
        let d = self.code.dimensions();
        let log_base = d.base_message_len.ilog2() as usize;
        if point.len() != 2 * log_base {
            return Err(Error::InvalidNumberOfVariables);
        }
        let column_weights = equality_tensor_weights(&point[log_base..]);
        let mut encoded = vec![F::zero(); d.base_codeword_len];
        self.code
            .base_code()
            .encode_into(&column_weights, &mut encoded)?;
        let row_weights = equality_tensor_weights(&point[..log_base]);
        Ok(encoded
            .chunks_exact(d.base_message_len)
            .map(|rows| rows.iter().zip(&row_weights).map(|(a, b)| *a * b).sum())
            .collect())
    }

    /// Complete opening acceptance: paper verifier V AND the final exact decider D.
    pub fn verify(
        &self,
        vk: &FacsVerifierParameters,
        commitment: &FacsCommitment,
        claim: &EvalWithPointVec<F>,
        proof: &FacsProof<F>,
    ) -> Result<bool, Error> {
        if vk.dimensions != self.code.dimensions() {
            return Ok(false);
        }
        let accumulator = match Self::verify_reduction(vk, commitment, claim, &proof.reduction) {
            Ok(accumulator) => accumulator,
            Err(_) => return Ok(false),
        };
        self.decide(&accumulator, &proof.decider_message)
    }
}

impl<F: PrimeField + Send + Sync> Oracle<F> {
    fn new<B: FacsBaseCode<F>>(
        message: Table<F>,
        code: &FacsTensorCode<F, B>,
        keep_word: bool,
    ) -> Result<Self, Error> {
        let word = message.encode(code)?;
        let tree = table_tree(&word)?;
        let word = if keep_word || word.is_factored() {
            Some(word)
        } else {
            None
        };
        Ok(Self {
            message,
            word,
            tree,
        })
    }

    fn query(&self, word: &Table<F>, index: usize) -> Result<FacsOracleQuery<F>, Error> {
        let width = LEAF_SYMBOLS.min(word.len());
        let start = index / width * width;
        Ok(FacsOracleQuery {
            values: (start..start + width).map(|i| word.at(i)).collect(),
            siblings: self.tree.path(index / width)?.siblings,
        })
    }
}

fn table_tree<F: PrimeField + Send + Sync>(word: &Table<F>) -> Result<Blake2sMerkleTree, Error> {
    if let Some(dense) = word.as_slice() {
        return word_tree(dense);
    }
    let width = LEAF_SYMBOLS.min(word.len());
    #[cfg(feature = "parallel")]
    let leaves = (0..word.len() / width)
        .into_par_iter()
        .map_init(
            || vec![F::zero(); width],
            |values, leaf| {
                for (j, v) in values.iter_mut().enumerate() {
                    *v = word.at(leaf * width + j);
                }
                leaf_digest(values)
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let leaves = (0..word.len() / width)
        .map(|leaf| {
            let values = (0..width)
                .map(|j| word.at(leaf * width + j))
                .collect::<Vec<_>>();
            leaf_digest(&values)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Blake2sMerkleTree::from_leaves(leaves)
}

fn leaf_digest<F: PrimeField>(values: &[F]) -> Result<Root, Error> {
    leaf_digest_with_buffer(values, &mut Vec::new())
}

fn leaf_digest_with_buffer<F: PrimeField>(
    values: &[F],
    bytes: &mut Vec<u8>,
) -> Result<Root, Error> {
    bytes.clear();
    values
        .serialize_compressed(&mut *bytes)
        .map_err(|_| Error::HashingError)?;
    let mut hasher = Blake2s256::new();
    absorb_framed(&mut hasher, b"domain", b"facs-tensor-leaf-v1");
    absorb_framed(&mut hasher, b"symbols", &bytes);
    Ok(hasher.finalize().into())
}

fn word_tree<F: PrimeField + Send + Sync>(word: &[F]) -> Result<Blake2sMerkleTree, Error> {
    if word.is_empty() || !word.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let width = LEAF_SYMBOLS.min(word.len());
    #[cfg(feature = "parallel")]
    let leaves = word
        .par_chunks(width)
        .map_init(Vec::new, |bytes, values| {
            leaf_digest_with_buffer(values, bytes)
        })
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let leaves = {
        let mut bytes = Vec::new();
        word.chunks(width)
            .map(|values| leaf_digest_with_buffer(values, &mut bytes))
            .collect::<Result<Vec<_>, _>>()?
    };
    Blake2sMerkleTree::from_leaves(leaves)
}

struct Transcript {
    state: Blake2s256,
    counter: u64,
    field_bytes: Vec<u8>,
}
impl Transcript {
    fn new() -> Self {
        let mut t = Self {
            state: Blake2s256::new(),
            counter: 0,
            field_bytes: Vec::new(),
        };
        t.bytes(b"domain", FACS_PROTOCOL_VERSION.as_bytes());
        t
    }
    fn bytes(&mut self, label: &[u8], bytes: &[u8]) {
        absorb_framed(&mut self.state, label, bytes);
    }
    fn fields<F: PrimeField>(&mut self, values: &[F]) -> Result<(), Error> {
        self.field_bytes.clear();
        values
            .serialize_compressed(&mut self.field_bytes)
            .map_err(|_| Error::HashingError)?;
        absorb_framed(&mut self.state, b"fields", &self.field_bytes);
        Ok(())
    }
    fn digest(&self) -> Root {
        self.state.clone().finalize().into()
    }
    fn challenge_bytes(&mut self) -> Root {
        self.bytes(b"challenge-counter", &self.counter.to_le_bytes());
        self.counter += 1;
        let bytes = self.digest();
        self.bytes(b"challenge", &bytes);
        bytes
    }
    fn challenge<F: PrimeField>(&mut self) -> F {
        loop {
            let mut bytes = Vec::new();
            while bytes.len() < F::MODULUS_BIT_SIZE.div_ceil(8) as usize {
                bytes.extend(self.challenge_bytes());
            }
            bytes.truncate(F::MODULUS_BIT_SIZE.div_ceil(8) as usize);
            let last = bytes.len() - 1;
            bytes[last] &= 255 >> ((8 - F::MODULUS_BIT_SIZE % 8) % 8);
            if let Some(value) = F::from_random_bytes(&bytes) {
                return value;
            }
        }
    }
    fn point<F: PrimeField>(&mut self, size: usize) -> Vec<F> {
        (0..size).map(|_| self.challenge()).collect()
    }
    fn indices(&mut self, count: usize, domain: usize) -> Vec<usize> {
        if count >= domain {
            return (0..domain).collect();
        }
        // Only membership is used; output remains in transcript challenge order.
        let mut seen = HashSet::with_capacity(count);
        let mut indices = Vec::with_capacity(count);
        while indices.len() < count {
            let bytes = self.challenge_bytes();
            let index = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize & (domain - 1);
            if seen.insert(index) {
                indices.push(index);
            }
        }
        indices
    }
}

fn verifier_key_digest<F: PrimeField>(vk: &FacsVerifierParameters) -> Root {
    let mut transcript = Transcript::new();
    transcript.bytes(b"field", &F::MODULUS.to_bytes_le());
    for size in [
        vk.dimensions.base_message_len,
        vk.dimensions.base_codeword_len,
        vk.proximity.security_bits,
        vk.batch_queries,
    ] {
        transcript.bytes(b"parameter", &(size as u64).to_le_bytes());
    }
    transcript.bytes(b"epsilon", &vk.proximity.proximity_radius.to_le_bytes());
    transcript.bytes(
        b"epsilon-b",
        &vk.proximity.batch_distance_loss.to_le_bytes(),
    );
    for root in &vk.index_roots {
        transcript.bytes(b"index-root", root);
    }
    transcript.digest()
}

struct Pending<F: PrimeField> {
    oracle: usize,
    claim: EvalWithPointVec<F>,
}

struct Session<'a, F: PrimeField, B> {
    vk: &'a FacsVerifierParameters,
    code: Option<&'a FacsTensorCode<F, B>>,
    oracles: Vec<Cow<'a, Oracle<F>>>,
    roots: Vec<Root>,
    proof: Cow<'a, FacsReductionProof<F>>,
    field_cursor: usize,
    root_cursor: usize,
    query_cursor: usize,
    authenticated_until: usize,
    transcript: Transcript,
}

impl<'a, F: PrimeField + Send + Sync, B: FacsBaseCode<F>> Session<'a, F, B> {
    fn new(
        vk: &'a FacsVerifierParameters,
        commitments: &[FacsCommitment],
        claims: &[EvalWithPointVec<F>],
        proof: Cow<'a, FacsReductionProof<F>>,
    ) -> Result<Self, Error> {
        if verifier_key_digest::<F>(vk) != vk.setup_digest {
            return Err(Error::InvalidCommitment);
        }
        if commitments.is_empty()
            || commitments.len() != claims.len()
            || claims
                .iter()
                .any(|claim| claim.point.len() != vk.dimensions.message_len.ilog2() as usize)
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        let mut transcript = Transcript::new();
        transcript.bytes(b"setup", &vk.setup_digest);
        transcript.bytes(b"input-count", &(commitments.len() as u64).to_le_bytes());
        for (commitment, claim) in commitments.iter().zip(claims) {
            transcript.bytes(b"commitment", &commitment.root);
            transcript.fields(&claim.point)?;
            transcript.fields(&[claim.value])?;
        }
        let mut roots = commitments.iter().map(|c| c.root).collect::<Vec<_>>();
        roots.extend(&vk.index_roots);
        Ok(Self {
            vk,
            code: None,
            oracles: Vec::new(),
            roots,
            proof,
            field_cursor: 0,
            root_cursor: 0,
            query_cursor: 0,
            authenticated_until: 0,
            transcript,
        })
    }
    fn bind_accumulators(
        &mut self,
        accumulators: &[FacsAccumulator<F>],
        inputs: usize,
    ) -> Result<Vec<Pending<F>>, Error> {
        if !accumulators.is_empty() && accumulators.len() != inputs {
            return Err(Error::InvalidCommitment);
        }
        self.transcript.bytes(
            b"accumulated-input-count",
            &(accumulators.len() as u64).to_le_bytes(),
        );
        let mut pending = Vec::new();
        for accumulator in accumulators {
            if accumulator.setup_digest != self.vk.setup_digest
                || accumulator.matrix_claims.len() != self.vk.index_roots.len()
                || accumulator
                    .matrix_claims
                    .iter()
                    .any(|claim| claim.point != accumulator.claim.point)
            {
                return Err(Error::InvalidCommitment);
            }
            self.transcript
                .bytes(b"accumulator-setup", &accumulator.setup_digest);
            for (block, claim) in accumulator.matrix_claims.iter().enumerate() {
                self.transcript.fields(&claim.point)?;
                self.transcript.fields(&[claim.value])?;
                pending.push(Pending {
                    oracle: inputs + block,
                    claim: claim.clone(),
                });
            }
        }
        Ok(pending)
    }

    fn values(&mut self, values: Option<Vec<F>>, len: usize) -> Result<Vec<F>, Error> {
        let values = if self.code.is_some() {
            let values = values.ok_or(Error::EncodingError)?;
            self.proof.to_mut().fields.push(values.clone());
            values
        } else {
            let values = self
                .proof
                .fields
                .get(self.field_cursor)
                .ok_or(Error::InvalidCommitment)?;
            // Reject malformed response lengths before copying untrusted field data.
            if values.len() != len {
                return Err(Error::InvalidCommitment);
            }
            values.clone()
        };
        self.field_cursor += 1;
        if values.len() != len {
            return Err(Error::InvalidCommitment);
        }
        self.transcript.fields(&values)?;
        Ok(values)
    }
    fn oracle(&mut self, message: Option<Table<F>>, keep_word: bool) -> Result<usize, Error> {
        let root = if let Some(code) = self.code {
            let oracle = Oracle::new(message.ok_or(Error::EncodingError)?, code, keep_word)?;
            let root = oracle.tree.root();
            self.oracles.push(Cow::Owned(oracle));
            self.proof.to_mut().roots.push(root);
            root
        } else {
            *self
                .proof
                .roots
                .get(self.root_cursor)
                .ok_or(Error::InvalidCommitment)?
        };
        self.root_cursor += 1;
        self.transcript.bytes(b"oracle-root", &root);
        let id = self.roots.len();
        self.roots.push(root);
        Ok(id)
    }
    fn evals(&mut self, ids: &[usize], point: &[F]) -> Result<Vec<F>, Error> {
        let values = if self.code.is_some() {
            Some(
                ids.iter()
                    .map(|id| self.oracles[*id].message.evaluate(point))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        self.values(values, ids.len())
    }
    // Re-encode one oracle at a time after query challenges are fixed. Only
    // the selected packed leaves and paths survive; no extra codeword is cached.
    fn prepare_queries(
        &self,
        id: usize,
        indices: &[usize],
    ) -> Result<Vec<FacsOracleQuery<F>>, Error> {
        let code = self.code.ok_or(Error::EncodingError)?;
        let oracle = &self.oracles[id];
        let recomputed;
        let word = match &oracle.word {
            Some(word) => word,
            None => {
                recomputed = oracle.message.encode(code)?;
                &recomputed
            }
        };
        #[cfg(feature = "parallel")]
        let iter = indices.par_iter();
        #[cfg(not(feature = "parallel"))]
        let iter = indices.iter();
        iter.map(|index| oracle.query(word, *index)).collect()
    }

    // All indices and roots in a query phase are fixed before any response is
    // consumed. Authenticate its immutable proof slice independently, then let
    // query() absorb responses in order when further challenges follow.
    fn authenticate_queries(&mut self, ids: &[usize], indices: &[usize]) -> Result<(), Error> {
        if self.code.is_some() {
            return Ok(());
        }
        if ids.is_empty() {
            return Err(Error::InvalidCommitment);
        }
        let count = ids
            .len()
            .checked_mul(indices.len())
            .ok_or(Error::InvalidCommitment)?;
        let end = self
            .query_cursor
            .checked_add(count)
            .ok_or(Error::InvalidCommitment)?;
        let queries = self
            .proof
            .queries
            .get(self.query_cursor..end)
            .ok_or(Error::InvalidCommitment)?;
        let n = self.vk.dimensions.codeword_len;
        let width = LEAF_SYMBOLS.min(n);
        let leaves = n / width;
        let height = leaves.ilog2() as usize;
        let validate = |bytes: &mut Vec<u8>, offset: usize, query: &FacsOracleQuery<F>| {
            if query.values.len() != width || query.siblings.len() != height {
                return Err(Error::InvalidCommitment);
            }
            let id = ids[offset % ids.len()];
            let index = indices[offset / ids.len()];
            if !verify_merkle_siblings(
                leaf_digest_with_buffer(&query.values, bytes)?,
                index / width,
                leaves,
                &query.siblings,
                &self.roots[id],
            ) {
                return Err(Error::InvalidCommitment);
            }
            Ok(())
        };
        #[cfg(feature = "parallel")]
        let parallel = queries.len() >= 256 && rayon::current_num_threads() > 1;
        #[cfg(not(feature = "parallel"))]
        let parallel = false;
        #[cfg(feature = "parallel")]
        if parallel {
            // Bound scheduler jobs while retaining several chunks per worker.
            // Authenticate every query in each contiguous slice with one buffer.
            let chunk_len = queries
                .len()
                .div_ceil(rayon::current_num_threads().saturating_mul(4));
            let leaf_bytes = 8 + width * F::zero().compressed_size();
            queries
                .par_chunks(chunk_len)
                .enumerate()
                .try_for_each(|(chunk_index, chunk)| {
                    let mut bytes = Vec::with_capacity(leaf_bytes);
                    for (local, query) in chunk.iter().enumerate() {
                        validate(&mut bytes, chunk_index * chunk_len + local, query)?;
                    }
                    Ok::<_, Error>(())
                })?;
        }
        if !parallel {
            let mut bytes = Vec::new();
            for (offset, query) in queries.iter().enumerate() {
                validate(&mut bytes, offset, query)?;
            }
        }
        self.authenticated_until = end;
        Ok(())
    }

    fn query(
        &mut self,
        id: usize,
        index: usize,
        prepared: Option<FacsOracleQuery<F>>,
        absorb_response: bool,
    ) -> Result<F, Error> {
        let n = self.vk.dimensions.codeword_len;
        let width = LEAF_SYMBOLS.min(n);
        if self.code.is_some() {
            let query = match prepared {
                Some(query) => query,
                None => {
                    let oracle = &self.oracles[id];
                    oracle.query(oracle.word.as_ref().ok_or(Error::EncodingError)?, index)?
                }
            };
            self.proof.to_mut().queries.push(query);
        }
        let query = self
            .proof
            .queries
            .get(self.query_cursor)
            .ok_or(Error::InvalidCommitment)?;
        let needs_authentication = self.query_cursor >= self.authenticated_until;
        self.query_cursor += 1;
        if query.values.len() != width
            || (self.code.is_none()
                && needs_authentication
                && !verify_merkle_siblings(
                    leaf_digest(&query.values)?,
                    index / width,
                    n / width,
                    &query.siblings,
                    &self.roots[id],
                ))
        {
            return Err(Error::InvalidCommitment);
        }
        if absorb_response {
            self.transcript.fields(&query.values)?;
        }
        Ok(query.values[index % width])
    }
    fn sumcheck(
        &mut self,
        mut claim: F,
        mut terms: Option<Vec<Vec<Table<F>>>>,
        degree: usize,
        rounds: usize,
    ) -> Result<(Vec<F>, F), Error> {
        let mut point = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let polynomial = terms.as_ref().map(|terms| round_polynomial(terms, degree));
            let polynomial = self.values(polynomial, degree + 1)?;
            if polynomial[0] + polynomial.iter().copied().sum::<F>() != claim {
                return Err(Error::InvalidCommitment);
            }
            let challenge = self.transcript.challenge();
            point.push(challenge);
            claim = polynomial
                .iter()
                .rev()
                .fold(F::zero(), |v, c| v * challenge + c);
            if let Some(terms) = &mut terms {
                for term in terms {
                    for table in term {
                        table.fold(challenge);
                    }
                }
            }
        }
        Ok((point, claim))
    }

    fn homogenize_batch(
        &mut self,
        pending: &[Pending<F>],
        ids: &[usize],
        deferred_ids: &[usize],
        keep_word: bool,
        absorb_responses: bool,
    ) -> Result<(usize, EvalWithPointVec<F>, Vec<EvalWithPointVec<F>>), Error> {
        let mut trace = StageTrace::new(match (self.code.is_some(), absorb_responses) {
            (true, true) => "prove-initial-batch",
            (true, false) => "prove-final-batch",
            (false, true) => "verify-initial-batch",
            (false, false) => "verify-final-batch",
        });
        let k = self.vk.dimensions.message_len;
        let n = self.vk.dimensions.codeword_len;
        self.transcript.bytes(b"ior", b"homogenize-batch");
        let weights = powers(self.transcript.challenge::<F>(), pending.len());
        let initial = pending
            .iter()
            .zip(&weights)
            .map(|(p, w)| p.claim.value * w)
            .sum();
        let terms = self.code.map(|_| {
            ids.iter()
                .map(|id| {
                    let points = pending
                        .iter()
                        .zip(&weights)
                        .filter(|(p, _)| p.oracle == *id)
                        .map(|(p, w)| (p.claim.point.as_slice(), *w))
                        .collect::<Vec<_>>();
                    vec![
                        Table::equality_sum(&points, k.ilog2() as usize),
                        self.oracles[*id].message.clone(),
                    ]
                })
                .collect()
        });
        let (point, terminal) = self.sumcheck(initial, terms, 2, k.ilog2() as usize)?;
        let values = self.evals(ids, &point)?;
        // Oracle IDs index session roots. Build the lookup once so verifying
        // many input claims does not perform a quadratic number of ID searches.
        let mut local_by_oracle = vec![None; self.roots.len()];
        for (local, id) in ids.iter().enumerate() {
            local_by_oracle[*id] = Some(local);
        }
        let expected = pending
            .iter()
            .zip(&weights)
            .map(|(p, w)| {
                let local = local_by_oracle[p.oracle].expect("internal pending oracle");
                *w * eq_points(&p.claim.point, &point) * values[local]
            })
            .sum::<F>();
        if terminal != expected {
            return Err(Error::InvalidCommitment);
        }
        // Homogenize binds all terminal claims. Fixed-index claims survive as
        // bounded accumulator components and are closed exactly by Decide.
        let matrix_claims = deferred_ids
            .iter()
            .map(|id| EvalWithPointVec {
                point: point.clone(),
                value: values[local_by_oracle[*id].expect("internal deferred oracle")],
            })
            .collect();
        let dynamic_ids = ids
            .iter()
            .copied()
            .filter(|id| !deferred_ids.contains(id))
            .collect::<Vec<_>>();
        let ids = dynamic_ids.as_slice();
        let weights = self.transcript.point::<F>(ids.len());
        let value = ids
            .iter()
            .zip(&weights)
            .map(|(id, w)| values[local_by_oracle[*id].expect("internal dynamic oracle")] * w)
            .sum();
        let message = self
            .code
            .map(|_| linear_combination(&self.oracles, ids, &weights));
        // Reuse this codeword for its own queries before releasing it. The
        // remaining oracles are re-encoded only after this allocation is freed.
        let combined = self.oracle(message, true)?;
        let rows = self.transcript.indices(self.vk.batch_queries, n);
        let mut query_ids = vec![combined];
        query_ids.extend(ids);
        let mut prepared = Vec::new();
        if self.code.is_some() {
            self.proof
                .to_mut()
                .queries
                .reserve(rows.len() * query_ids.len());
            for id in &query_ids {
                prepared.push(self.prepare_queries(*id, &rows)?.into_iter());
                if *id == combined && !keep_word {
                    match &mut self.oracles[*id] {
                        Cow::Owned(oracle) => oracle.word = None,
                        Cow::Borrowed(_) => return Err(Error::EncodingError),
                    }
                }
            }
        }
        trace.mark("prepare");
        self.authenticate_queries(&query_ids, &rows)?;
        trace.mark("authentication");
        for index in rows {
            let response = if self.code.is_some() {
                prepared[0].next()
            } else {
                None
            };
            let actual = self.query(combined, index, response, absorb_responses)?;
            let mut expected = F::zero();
            for (local, (id, weight)) in ids.iter().zip(&weights).enumerate() {
                let response = if self.code.is_some() {
                    prepared[local + 1].next()
                } else {
                    None
                };
                expected += self.query(*id, index, response, absorb_responses)? * weight;
            }
            if actual != expected {
                return Err(Error::InvalidCommitment);
            }
        }
        trace.mark("linear-relation");
        Ok((combined, EvalWithPointVec { point, value }, matrix_claims))
    }

    fn run(
        &mut self,
        inputs: &[EvalWithPointVec<F>],
        matrix_pending: Vec<Pending<F>>,
    ) -> Result<(FacsAccumulator<F>, Option<Table<F>>), Error> {
        let mut trace = StageTrace::new(if self.code.is_some() {
            "prove"
        } else {
            "verify-reduction"
        });
        let d = self.vk.dimensions;
        let k = d.message_len;
        let n = d.codeword_len;
        let log_k = k.ilog2() as usize;
        let log_n = n.ilog2() as usize;
        let row_log = d.base_codeword_len.ilog2() as usize;
        let col_log = d.base_message_len.ilog2() as usize;
        let index_ids =
            (inputs.len()..inputs.len() + self.vk.index_roots.len()).collect::<Vec<_>>();
        let (source, input) = if inputs.len() == 1 {
            (0, inputs[0].clone())
        } else {
            let pending = inputs
                .iter()
                .enumerate()
                .map(|(i, claim)| Pending {
                    oracle: i,
                    claim: claim.clone(),
                })
                .collect::<Vec<_>>();
            let (source, claim, _) = self.homogenize_batch(
                &pending,
                &(0..inputs.len()).collect::<Vec<_>>(),
                &[],
                true,
                true,
            )?;
            (source, claim)
        };
        let mut pending = matrix_pending;
        pending.push(Pending {
            oracle: source,
            claim: input,
        });

        // Figure 7: C' = C, so the target encoding has the original root.
        self.transcript.bytes(b"target-root", &self.roots[source]);
        let indices = self.transcript.indices(self.vk.proximity.query_count, n);
        self.authenticate_queries(&[source], &indices)?;
        let samples = indices
            .iter()
            .map(|index| self.query(source, *index, None, true))
            .collect::<Result<Vec<_>, _>>()?;

        // Figure 8: commit encodings of the source codeword blocks before beta,r.
        let mut word_ids = Vec::new();
        for block in 0..n / k {
            let message = if self.code.is_some() {
                Some(
                    self.oracles[source]
                        .word
                        .as_ref()
                        .ok_or(Error::EncodingError)?
                        .slice(block * k, k)?,
                )
            } else {
                None
            };
            word_ids.push(self.oracle(message, false)?);
        }
        trace.mark(if self.code.is_some() {
            "commit-codeword-blocks"
        } else {
            "check-source-and-read-blocks"
        });
        let beta = self.transcript.challenge::<F>();
        let r = self.transcript.point::<F>(log_n);
        let word_at_r = self.evals(&word_ids, &r[log_n - log_k..])?;
        let tau = boolean_mle_eval(&word_at_r, &r[..log_n - log_k])?;
        add_claims(&mut pending, &word_ids, &r[log_n - log_k..], &word_at_r);
        trace.mark("source-codeword-evaluation");

        // These factors are partial evaluations of the already committed G_B.
        // Keep only two base-message-length vectors; do not create new oracles.
        // Their tensor product is multilinear because its variable sets are disjoint.
        let generator_product = self.code.map(|_| {
            Table::product(
                generator_rows(&self.oracles, &index_ids, d.base_message_len, &r[..row_log]),
                generator_rows(&self.oracles, &index_ids, d.base_message_len, &r[row_log..]),
            )
        });
        if self.code.is_some() {
            trace.mark("prepare-generator-factors");
        }

        // SEP1: sparse selector consistency against authenticated source samples.
        let powers = powers(beta, indices.len());
        let selected_sum = samples.iter().zip(&powers).map(|(v, w)| *v * w).sum();
        let terms = self.code.map(|_| {
            let mut selectors = vec![vec![F::zero(); k]; word_ids.len()];
            for (index, weight) in indices.iter().zip(&powers) {
                selectors[index / k][index % k] += weight;
            }
            selectors
                .into_iter()
                .zip(&word_ids)
                .map(|(selector, id)| {
                    vec![Table::Owned(selector), self.oracles[*id].message.clone()]
                })
                .collect()
        });
        let (a, terminal) = self.sumcheck(selected_sum, terms, 2, log_k)?;
        let values = self.evals(&word_ids, &a)?;
        let expected = indices
            .iter()
            .zip(&powers)
            .map(|(index, weight)| *weight * eq_index(&a, index % k) * values[index / k])
            .sum::<F>();
        if terminal != expected {
            return Err(Error::InvalidCommitment);
        }
        add_claims(&mut pending, &word_ids, &a, &values);

        trace.mark("sep1");
        // Direct tensor sumcheck: m(Y) * b(r_1,Y_1) * b(r_2,Y_2).
        // The two short factors form one multilinear table, so each round has
        // degree at most two. No auxiliary e_i roots or consistency challenge s
        // are needed: the terminal factors are opened against the fixed index.
        self.transcript
            .bytes(b"ior", b"tensor-generator-short-factors");
        let terms = generator_product
            .map(|product| vec![vec![product, self.oracles[source].message.clone()]]);
        let (a, terminal) = self.sumcheck(tau, terms, 2, log_k)?;
        let message_value = self.evals(&[source], &a)?;
        add_claims(&mut pending, &[source], &a, &message_value);
        let mut expected = message_value[0];
        for i in 0..2 {
            let mut point = r[i * row_log..(i + 1) * row_log].to_vec();
            point.extend(&a[i * col_log..(i + 1) * col_log]);
            let split = point.len() - log_k;
            let block_values = self.evals(&index_ids, &point[split..])?;
            expected *= boolean_mle_eval(&block_values, &point[..split])?;
            // Every block evaluation survives through Homogenize into the
            // matrix accumulator; Decide binds it to this setup's exact matrix.
            add_claims(&mut pending, &index_ids, &point[split..], &block_values);
        }
        if terminal != expected {
            return Err(Error::InvalidCommitment);
        }

        trace.mark("tensor-generator-sumcheck");
        // Retain all fixed-index terminal claims; Batch only dynamic oracles.
        let ids = (0..self.roots.len()).collect::<Vec<_>>();
        // Final Batch has no subsequent challenge or exported transcript state.
        // Its responses still undergo authentication and the linear check.
        let (combined, claim, matrix_claims) =
            self.homogenize_batch(&pending, &ids, &index_ids, false, false)?;
        trace.mark("homogenize-batch");
        let final_message = if self.code.is_some() {
            match self.oracles.pop() {
                Some(Cow::Owned(oracle)) => Some(oracle.message),
                _ => return Err(Error::EncodingError),
            }
        } else {
            None
        };
        Ok((
            FacsAccumulator {
                commitment: FacsCommitment {
                    root: self.roots[combined],
                },
                claim,
                matrix_claims,
                setup_digest: self.vk.setup_digest,
            },
            final_message,
        ))
    }
}

/// Conservative working-set estimate for a single-input opening (not an RSS measurement).
#[derive(Clone, Copy, Debug)]
pub struct FacsResources {
    pub generator_message_bytes: u128,
    pub resident_bytes: u128,
    pub encoding_scratch_bytes: u128,
    pub query_storage_bytes: u128,
    pub estimated_peak_bytes: u128,
}

impl<F: PrimeField + Send + Sync, B: FacsBaseCode<F>> FacsPC<F, B> {
    /// Estimates large allocations before setup. Includes a 5% or 8 GiB reserve.
    /// Multiple-input accumulation needs additional input storage and is not covered.
    pub fn single_input_resources(&self) -> Result<FacsResources, Error> {
        let d = self.code.dimensions();
        let p = self.code.proximity();
        let symbol = std::mem::size_of::<F>() as u128;
        let k = d.message_len as u128;
        let n = d.codeword_len as u128;
        let index_blocks = (d.base_codeword_len / d.base_message_len) as u128;
        let word_blocks = n / k;
        let oracle_count = 1 + index_blocks + word_blocks + 1;
        let batch_oracle_count = 1 + word_blocks + 1;
        let width = LEAF_SYMBOLS.min(d.codeword_len) as u128;
        let leaves = n / width;
        let tree = (2 * leaves - 1) * 32;
        // Source message/codeword, shared index blocks, final message, and all trees.
        let resident_bytes = (2 * k + n + index_blocks * k) * symbol + oracle_count * tree;
        let encoding_scratch_bytes =
            (n + d.base_message_len as u128 * d.base_codeword_len as u128) * symbol;
        let source_queries = p.query_count.min(d.codeword_len) as u128;
        let batch_queries =
            query_count(p.security_bits, p.batch_distance_loss / 2.0)?.min(d.codeword_len) as u128;
        // Packed values, authentication paths, both staging/proof Vec headers,
        // and allocation overhead. Reduction responses are negligible beside queries.
        let query_storage_bytes = (source_queries + batch_oracle_count * batch_queries)
            * (width * symbol + leaves.ilog2() as u128 * 32 + 128);
        let sep1_scratch = (word_blocks * k + word_blocks * k / 2) * symbol;
        let homogenize_scratch = (1 + index_blocks + word_blocks) * k / 2 * symbol;
        let raw_peak = resident_bytes
            + encoding_scratch_bytes
                .max(sep1_scratch)
                .max(homogenize_scratch)
            + query_storage_bytes;
        let reserve = (raw_peak / 20).max(8u128 << 30);
        Ok(FacsResources {
            generator_message_bytes: index_blocks * k * symbol,
            resident_bytes,
            encoding_scratch_bytes,
            query_storage_bytes,
            estimated_peak_bytes: raw_peak + reserve,
        })
    }
}

struct StageTrace {
    enabled: bool,
    scope: &'static str,
    clock: std::time::Instant,
}
impl StageTrace {
    fn new(scope: &'static str) -> Self {
        Self {
            enabled: std::env::var("FACS_PROFILE").as_deref() == Ok("1"),
            scope,
            clock: std::time::Instant::now(),
        }
    }
    fn mark(&mut self, stage: &str) {
        if self.enabled {
            let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let rss = status
                .lines()
                .find(|s| s.starts_with("VmRSS:"))
                .unwrap_or("VmRSS: unavailable");
            eprintln!(
                "FACS_STAGE,{},{},{:.6},{}",
                self.scope,
                stage,
                self.clock.elapsed().as_secs_f64(),
                rss
            );
        }
        self.clock = std::time::Instant::now();
    }
}

fn query_count(bits: usize, rejection: f64) -> Result<usize, Error> {
    let count = (bits as f64 / -(1.0 - rejection).log2()).ceil();
    if !(count.is_finite() && count > 0.0 && count < usize::MAX as f64) {
        return Err(Error::InvalidParameters("invalid FACS query budget".into()));
    }
    Ok(count as usize)
}
fn add_claims<F: PrimeField>(
    pending: &mut Vec<Pending<F>>,
    ids: &[usize],
    point: &[F],
    values: &[F],
) {
    pending.extend(ids.iter().zip(values).map(|(id, value)| Pending {
        oracle: *id,
        claim: EvalWithPointVec {
            point: point.to_vec(),
            value: *value,
        },
    }));
}
fn powers<F: PrimeField>(base: F, count: usize) -> Vec<F> {
    let mut value = F::one();
    (0..count)
        .map(|_| {
            let old = value;
            value *= base;
            old
        })
        .collect()
}
fn eq_index<F: PrimeField>(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if index >> (point.len() - 1 - i) & 1 == 1 {
                *r
            } else {
                F::one() - r
            }
        })
        .product()
}
fn eq_points<F: PrimeField>(left: &[F], right: &[F]) -> F {
    left.iter()
        .zip(right)
        .map(|(a, b)| *a * b + (F::one() - a) * (F::one() - b))
        .product()
}
fn linear_combination<F: PrimeField + Send + Sync>(
    oracles: &[Cow<'_, Oracle<F>>],
    ids: &[usize],
    weights: &[F],
) -> Table<F> {
    let mut output = vec![F::zero(); oracles[ids[0]].message.len()];
    for (id, weight) in ids.iter().zip(weights) {
        let source = &oracles[*id].message;
        #[cfg(feature = "parallel")]
        let iter = output.par_iter_mut();
        #[cfg(not(feature = "parallel"))]
        let iter = output.iter_mut();
        iter.enumerate()
            .for_each(|(i, out)| *out += *weight * source.at(i));
    }
    Table::shared(output)
}

fn generator_rows<F: PrimeField + Send + Sync>(
    oracles: &[Cow<'_, Oracle<F>>],
    ids: &[usize],
    k: usize,
    point: &[F],
) -> Vec<F> {
    let weights = equality_tensor_weights(point);
    let mut output = vec![F::zero(); k];
    #[cfg(feature = "parallel")]
    let iter = output.par_chunks_mut(128);
    #[cfg(not(feature = "parallel"))]
    let iter = output.chunks_mut(128);
    iter.enumerate().for_each(|(chunk, out)| {
        for (row, weight) in weights.iter().enumerate() {
            let table = &oracles[ids[row / k]].message;
            let start = (row % k) * k + chunk * 128;
            for (j, target) in out.iter_mut().enumerate() {
                *target += *weight * table.at(start + j);
            }
        }
    });
    output
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{facs_brakedown::FacsOptimizedBrakedown, qafold::QaCode};
    use ark_crypto_primitives::{
        crh::{CRHScheme, TwoToOneCRHScheme},
        merkle_tree::{Config, IdentityDigestConverter},
    };
    use ark_ff::{Fp128, MontBackend, MontConfig};
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
    use std::borrow::Borrow;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    struct FieldConfig;
    type F = Fp128<MontBackend<FieldConfig, 2>>;

    // The inherited Brakedown parameter type carries hash markers but the
    // encoder never invokes them. Actual FACS commitments use BLAKE2s above.
    struct Hash;
    impl CRHScheme for Hash {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();
        fn setup<R: RngCore>(_: &mut R) -> Result<(), ark_crypto_primitives::Error> {
            Ok(())
        }
        fn evaluate<T: Borrow<Vec<u8>>>(
            _: &(),
            input: T,
        ) -> Result<Vec<u8>, ark_crypto_primitives::Error> {
            Ok(Blake2s256::digest(input.borrow()).to_vec())
        }
    }
    impl TwoToOneCRHScheme for Hash {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();
        fn setup<R: RngCore>(_: &mut R) -> Result<(), ark_crypto_primitives::Error> {
            Ok(())
        }
        fn evaluate<T: Borrow<Vec<u8>>>(
            _: &(),
            l: T,
            r: T,
        ) -> Result<Vec<u8>, ark_crypto_primitives::Error> {
            let mut h = Blake2s256::new();
            h.update(l.borrow());
            h.update(r.borrow());
            Ok(h.finalize().to_vec())
        }
        fn compress<T: Borrow<Vec<u8>>>(
            p: &(),
            l: T,
            r: T,
        ) -> Result<Vec<u8>, ark_crypto_primitives::Error> {
            <Self as TwoToOneCRHScheme>::evaluate(p, l, r)
        }
    }
    struct Tree;
    impl Config for Tree {
        type Leaf = Vec<u8>;
        type LeafDigest = Vec<u8>;
        type LeafInnerDigestConverter = IdentityDigestConverter<Vec<u8>>;
        type InnerDigest = Vec<u8>;
        type LeafHash = Hash;
        type TwoToOneHash = Hash;
    }
    type Brakedown = FacsOptimizedBrakedown<F, Tree, Hash>;

    // Static reduction verification must work without any usable base-code object.
    struct VerifierOnlyBase;
    impl FacsBaseCode<F> for VerifierOnlyBase {
        fn message_len(&self) -> usize {
            panic!("reduction verifier accessed base-code dimensions")
        }
        fn codeword_len(&self) -> Result<usize, Error> {
            panic!("reduction verifier accessed base-code dimensions")
        }
        fn encode_into(&self, _: &[F], _: &mut [F]) -> Result<(), Error> {
            panic!("reduction verifier invoked the encoder")
        }
        fn relative_distance(&self, _: usize) -> Result<f64, Error> {
            panic!("reduction verifier accessed base-code distance")
        }
    }

    fn accumulator_fingerprint(accumulator: &FacsAccumulator<F>) -> [u8; 32] {
        let mut bytes = Vec::new();
        accumulator
            .commitment
            .serialize_compressed(&mut bytes)
            .unwrap();
        accumulator
            .claim
            .point
            .serialize_compressed(&mut bytes)
            .unwrap();
        accumulator
            .claim
            .value
            .serialize_compressed(&mut bytes)
            .unwrap();
        accumulator
            .matrix_claims
            .len()
            .serialize_compressed(&mut bytes)
            .unwrap();
        for claim in &accumulator.matrix_claims {
            claim.point.serialize_compressed(&mut bytes).unwrap();
            claim.value.serialize_compressed(&mut bytes).unwrap();
        }
        accumulator
            .setup_digest
            .serialize_compressed(&mut bytes)
            .unwrap();
        Blake2s256::digest(&bytes).into()
    }

    fn exercise<B: FacsBaseCode<F>>(
        base: B,
        single_hash: [u8; 32],
        many_hash: [u8; 32],
        accumulator_hashes: [[u8; 32]; 2],
    ) {
        // Keep a fixed parameter profile to detect unintended changes to the
        // v3 transcript and serialization after deferring matrix checks to D.
        let pc = FacsPC::with_batch_slack_divisor(base, 32, 64).unwrap();
        let (vk, setup) = pc.setup().unwrap();
        let k = vk.dimensions.message_len;
        let message = (0..k)
            .map(|i| F::from((i * i + 3 * i + 7) as u64))
            .collect::<Vec<_>>();
        let point = (0..k.ilog2())
            .map(|i| F::from((i + 11) as u64))
            .collect::<Vec<_>>();
        let claim = EvalWithPointVec {
            value: boolean_mle_eval(&message, &point).unwrap(),
            point,
        };
        let (commitment, state) = pc.commit(message).unwrap();
        let proof = pc.prove(&vk, &setup, &commitment, &state, &claim).unwrap();
        assert!(pc.verify(&vk, &commitment, &claim, &proof).unwrap());
        // Only four source-codeword roots and the final combined root remain.
        assert_eq!(proof.reduction.roots.len(), 5);
        let n = vk.dimensions.codeword_len;
        assert_eq!(
            proof.reduction.queries.len(),
            vk.proximity.query_count.min(n) + 6 * vk.batch_queries.min(n),
        );
        assert_eq!(proof.reduction.fields.len(), 3 * k.ilog2() as usize + 6);
        let mut fingerprint_bytes = Vec::new();
        proof.serialize_compressed(&mut fingerprint_bytes).unwrap();
        let actual_single_hash = <[u8; 32]>::from(Blake2s256::digest(&fingerprint_bytes));
        let accumulator =
            FacsPC::<F, B>::verify_reduction(&vk, &commitment, &claim, &proof.reduction).unwrap();
        assert!(pc.decide(&accumulator, &proof.decider_message).unwrap());

        let mut bytes = Vec::new();
        proof.serialize_compressed(&mut bytes).unwrap();
        let decoded = FacsProof::deserialize_compressed(bytes.as_slice()).unwrap();
        assert!(pc.verify(&vk, &commitment, &claim, &decoded).unwrap());
        // Exercise the original many-to-one Homogenize -> Batch -> CodeSwitch.
        let second_message = (0..k)
            .map(|i| F::from((i * 5 + 17) as u64))
            .collect::<Vec<_>>();
        let second_point = claim
            .point
            .iter()
            .map(|r| *r + F::from(2u64))
            .collect::<Vec<_>>();
        let second_claim = EvalWithPointVec {
            value: boolean_mle_eval(&second_message, &second_point).unwrap(),
            point: second_point,
        };
        let (second_commitment, second_state) = pc.commit(second_message).unwrap();
        let commitments = vec![commitment.clone(), second_commitment];
        let claims = vec![claim.clone(), second_claim];
        let folded = pc
            .prove_many(&vk, &setup, &commitments, &[&state, &second_state], &claims)
            .unwrap();
        assert!(pc.verify_many(&vk, &commitments, &claims, &folded).unwrap());
        fingerprint_bytes.clear();
        folded.serialize_compressed(&mut fingerprint_bytes).unwrap();
        assert_eq!(
            (
                actual_single_hash,
                <[u8; 32]>::from(Blake2s256::digest(&fingerprint_bytes)),
            ),
            (single_hash, many_hash)
        );
        let mut reordered = commitments.clone();
        reordered.reverse();
        assert!(!pc.verify_many(&vk, &reordered, &claims, &folded).unwrap());
        let mut bad_fold = folded.clone();
        bad_fold.reduction.fields[0][0] += F::from(1u64);
        assert!(!pc
            .verify_many(&vk, &commitments, &claims, &bad_fold)
            .unwrap());
        assert!(!pc.verify_many(&vk, &[], &[], &folded).unwrap());
        assert!(!pc
            .verify_many(&vk, &commitments[..1], &claims, &folded)
            .unwrap());
        // Both the opening value and point must be bound before challenges.
        let mut wrong = claim.clone();
        wrong.value += F::from(1u64);
        assert!(!pc.verify(&vk, &commitment, &wrong, &proof).unwrap());
        assert!(pc.prove(&vk, &setup, &commitment, &state, &wrong).is_err());
        wrong = claim.clone();
        wrong.point[0] += F::from(1u64);
        assert!(!pc.verify(&vk, &commitment, &wrong, &proof).unwrap());
        wrong.point.pop();
        assert!(!pc.verify(&vk, &commitment, &wrong, &proof).unwrap());
        let mut wrong_root = commitment.clone();
        wrong_root.root[0] ^= 1;
        assert!(!pc.verify(&vk, &wrong_root, &claim, &proof).unwrap());

        // Corrupt every coefficient and terminal index-block evaluation,
        // including non-first entries that could otherwise escape binding.
        for (i, response) in proof.reduction.fields.iter().enumerate() {
            for j in 0..response.len() {
                let mut bad = proof.clone();
                bad.reduction.fields[i][j] += F::from(1u64);
                assert!(
                    !pc.verify(&vk, &commitment, &claim, &bad).unwrap(),
                    "response {i}, element {j}"
                );
            }
        }
        for i in 0..proof.reduction.roots.len() {
            let mut bad = proof.clone();
            bad.reduction.roots[i][0] ^= 1;
            assert!(
                !pc.verify(&vk, &commitment, &claim, &bad).unwrap(),
                "root {i}"
            );
        }
        for i in [
            0,
            proof.reduction.queries.len() / 2,
            proof.reduction.queries.len() - 1,
        ] {
            let mut bad = proof.clone();
            bad.reduction.queries[i].values[0] += F::from(1u64);
            assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
            let mut bad = proof.clone();
            bad.reduction.queries[i].siblings.push([0u8; 32]);
            assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
            let mut bad = proof.clone();
            bad.reduction.queries[i].siblings[0][0] ^= 1;
            assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
        }
        // Degree-two messages have exactly three coefficients, even if
        // a supplied cubic coefficient happens to be zero.
        let mut bad = proof.clone();
        bad.reduction.fields[k.ilog2() as usize + 2].push(F::from(0u64));
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());

        // Change both factor evaluations while preserving their product.
        // Their setup-index claims still have to be authenticated downstream.
        let first_index_response = 2 * k.ilog2() as usize + 3;
        let mut bad = proof.clone();
        for value in &mut bad.reduction.fields[first_index_response] {
            *value *= F::from(2u64);
        }
        for value in &mut bad.reduction.fields[first_index_response + 1] {
            *value /= F::from(2u64);
        }
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());

        let mut bad = proof.clone();
        bad.reduction.fields.push(vec![F::from(0u64)]);
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
        let mut bad = proof.clone();
        bad.reduction.queries.pop();
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
        let mut bad = proof.clone();
        bad.decider_message[0] += F::from(1u64);
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
        let mut bad = proof.clone();
        bad.decider_message.pop();
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());

        // Setup-committed b cannot be replaced by a fresh prover matrix.
        let mut other_vk = vk.clone();
        other_vk.index_roots[0][0] ^= 1;
        assert!(!pc.verify(&other_vk, &commitment, &claim, &proof).unwrap());
        assert!(pc
            .prove(&other_vk, &setup, &commitment, &state, &claim)
            .is_err());

        // Neither single-input nor many-input V owns a witness, G_B, or encoder.
        drop(state);
        drop(second_state);
        drop(setup);
        let accumulator = FacsPC::<F, VerifierOnlyBase>::verify_reduction(
            &vk,
            &commitment,
            &claim,
            &proof.reduction,
        )
        .unwrap();
        let folded_accumulator = FacsPC::<F, VerifierOnlyBase>::verify_reduction_many(
            &vk,
            &commitments,
            &claims,
            &folded.reduction,
        )
        .unwrap();
        assert!(pc.decide(&accumulator, &proof.decider_message).unwrap());
        assert!(pc
            .decide(&folded_accumulator, &folded.decider_message)
            .unwrap());
        // Fixed pre-optimization fingerprints cover every accumulator field.
        // The many-input proof golden above also binds the initial Batch's
        // response absorption to every subsequent CodeSwitch challenge.
        assert_eq!(
            [
                accumulator_fingerprint(&accumulator),
                accumulator_fingerprint(&folded_accumulator),
            ],
            accumulator_hashes,
        );

        // An accepted V transcript cannot substitute for D on a bad final witness.
        let mut bad = proof;
        bad.decider_message[0] += F::from(1u64);
        assert!(FacsPC::<F, VerifierOnlyBase>::verify_reduction(
            &vk,
            &commitment,
            &claim,
            &bad.reduction,
        )
        .is_ok());
        assert!(!pc.decide(&accumulator, &bad.decider_message).unwrap());
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
    }

    #[test]
    fn facs_verifier_rejects_oversized_response_before_consumption() {
        let mut rng = StdRng::seed_from_u64(839);
        let pc = FacsPC::new(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap(), 32).unwrap();
        let (vk, setup) = pc.setup().unwrap();
        drop(setup);
        drop(pc);
        let commitments = [FacsCommitment { root: [0u8; 32] }];
        let claims = [EvalWithPointVec {
            point: vec![F::from(2u64); vk.dimensions.message_len.ilog2() as usize],
            value: F::from(0u64),
        }];
        let proof = FacsReductionProof {
            fields: vec![vec![F::from(1u64); 4096]],
            ..FacsReductionProof::default()
        };
        let mut session =
            Session::<F, VerifierOnlyBase>::new(&vk, &commitments, &claims, Cow::Borrowed(&proof))
                .unwrap();
        let before = session.transcript.digest();
        assert!(session.values(None, 3).is_err());
        assert_eq!(session.field_cursor, 0);
        assert_eq!(session.transcript.digest(), before);
    }

    #[test]
    fn facs_qa_complete_and_tampering() {
        let mut rng = StdRng::seed_from_u64(731);
        exercise(
            QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap(),
            [
                247, 100, 180, 121, 173, 80, 116, 242, 92, 127, 82, 145, 96, 179, 149, 129, 166,
                86, 42, 125, 114, 33, 51, 180, 230, 113, 36, 64, 26, 96, 105, 209,
            ],
            [
                160, 196, 135, 67, 30, 94, 117, 97, 79, 77, 176, 227, 97, 135, 153, 161, 226, 181,
                22, 107, 76, 238, 55, 64, 57, 29, 228, 71, 114, 138, 207, 75,
            ],
            [
                [
                    230, 120, 38, 241, 83, 34, 50, 139, 233, 213, 86, 88, 118, 100, 251, 24, 67,
                    68, 198, 82, 227, 123, 178, 139, 116, 207, 49, 209, 10, 53, 2, 155,
                ],
                [
                    115, 136, 63, 95, 214, 244, 49, 22, 153, 140, 173, 70, 106, 161, 199, 49, 133,
                    55, 194, 202, 122, 244, 37, 23, 196, 210, 235, 240, 13, 70, 197, 54,
                ],
            ],
        );
    }

    #[test]
    fn facs_brakedown_family_complete_and_tampering() {
        // Fingerprints include the corrected scalar-coordinate Circle-RS distance.
        let mut rng = StdRng::seed_from_u64(732);
        exercise(
            Brakedown::sample(3, &mut rng).unwrap(),
            [
                162, 22, 234, 214, 101, 84, 31, 83, 93, 169, 216, 150, 126, 180, 56, 147, 22, 231,
                252, 232, 164, 122, 131, 113, 142, 109, 182, 20, 2, 98, 127, 1,
            ],
            [
                250, 175, 70, 89, 223, 100, 220, 94, 81, 53, 17, 107, 198, 180, 23, 14, 91, 10, 83,
                227, 110, 191, 141, 45, 47, 26, 114, 107, 255, 197, 2, 242,
            ],
            [
                [
                    154, 90, 115, 108, 241, 90, 245, 139, 78, 65, 220, 83, 245, 220, 148, 226, 204,
                    49, 213, 133, 5, 160, 112, 144, 203, 171, 22, 235, 189, 205, 222, 121,
                ],
                [
                    106, 225, 220, 242, 34, 50, 178, 79, 196, 33, 103, 185, 57, 13, 217, 214, 0,
                    191, 188, 187, 84, 141, 250, 31, 187, 21, 63, 159, 35, 252, 25, 113,
                ],
            ],
        );
    }

    #[test]
    fn facs_reduction_size_breakdown_matches_serialized_bytes() {
        let reduction = FacsReductionProof::<F> {
            fields: vec![vec![], vec![F::from(1u64), F::from(2u64)]],
            roots: vec![[3u8; 32]],
            queries: vec![
                FacsOracleQuery {
                    values: vec![F::from(4u64), F::from(5u64), F::from(6u64)],
                    siblings: vec![[7u8; 32], [8u8; 32]],
                },
                FacsOracleQuery {
                    values: vec![],
                    siblings: vec![],
                },
            ],
        };
        let size = reduction.size_breakdown();
        assert_eq!(size.field_element_bytes, 16);
        assert_eq!(size.field_message_vectors, 2);
        assert_eq!(size.field_message_elements, 2);
        assert_eq!(size.field_message_bytes, 32);
        assert_eq!(size.root_count, 1);
        assert_eq!(size.root_bytes, 32);
        assert_eq!(size.query_records, 2);
        assert_eq!(size.query_value_elements, 3);
        assert_eq!(size.query_value_bytes, 48);
        assert_eq!(size.sibling_hashes, 2);
        assert_eq!(size.sibling_hash_bytes, 64);
        // Three outer vectors, two field vectors, and two vectors per query.
        assert_eq!(size.serialization_overhead_bytes, (3 + 2 + 2 * 2) * 8);
        let mut bytes = Vec::new();
        reduction.serialize_compressed(&mut bytes).unwrap();
        assert_eq!(size.reduction_bytes, bytes.len());
        assert_eq!(size.reduction_bytes, 32 + 32 + 48 + 64 + 72);
        let proof = FacsProof {
            reduction,
            decider_message: vec![F::from(9u64); 4],
        };
        bytes.clear();
        proof.serialize_compressed(&mut bytes).unwrap();
        assert_eq!(bytes.len(), size.reduction_bytes + 8 + 4 * 16);
        assert_eq!(
            FacsReductionProof::<F>::default()
                .size_breakdown()
                .reduction_bytes,
            24
        );
    }

    #[test]
    fn facs_profiled_prover_preserves_proof_and_verification() {
        fn check<B: FacsBaseCode<F>>(base: B) {
            let pc = FacsPC::new(base, 95).unwrap();
            let (vk, setup) = pc.setup().unwrap();
            let message = (0..vk.dimensions.message_len)
                .map(|i| F::from(i as u64 + 1))
                .collect::<Vec<_>>();
            let point = vec![F::from(3u64); message.len().ilog2() as usize];
            let claim = EvalWithPointVec {
                value: boolean_mle_eval(&message, &point).unwrap(),
                point,
            };
            let (commitment, state) = pc.commit(message).unwrap();
            let reference = pc.prove(&vk, &setup, &commitment, &state, &claim).unwrap();
            let clock = Instant::now();
            let (proof, timing) = pc
                .prove_with_timing(&vk, &setup, &commitment, &state, &claim)
                .unwrap();
            assert!(timing.terminal_witness_handoff <= clock.elapsed());
            let mut expected = Vec::new();
            reference.serialize_compressed(&mut expected).unwrap();
            let mut actual = Vec::new();
            proof.serialize_compressed(&mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(pc.verify(&vk, &commitment, &claim, &proof).unwrap());
            let size = proof.reduction.size_breakdown();
            assert_eq!(
                size.reduction_bytes + proof.decider_message.compressed_size(),
                actual.len()
            );
            assert_eq!(
                size.reduction_bytes,
                size.field_message_bytes
                    + size.root_bytes
                    + size.query_value_bytes
                    + size.sibling_hash_bytes
                    + size.serialization_overhead_bytes
            );
            let (folded, timing) = pc
                .prove_many_with_timing(
                    &vk,
                    &setup,
                    &[commitment.clone(), commitment.clone()],
                    &[&state, &state],
                    &[claim.clone(), claim.clone()],
                )
                .unwrap();
            assert!(pc
                .verify_many(
                    &vk,
                    &[commitment.clone(), commitment],
                    &[claim.clone(), claim],
                    &folded,
                )
                .unwrap());
            assert!(timing.terminal_witness_handoff <= clock.elapsed());
        }
        let mut rng = StdRng::seed_from_u64(0x4641_4353_5449_4d45);
        check(Brakedown::sample(3, &mut rng).unwrap());
        check(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap());
    }

    #[test]
    fn facs_short_factor_sumcheck_matches_dense_generator_identity() {
        fn check<B: FacsBaseCode<F>>(base: B) {
            let pc = FacsPC::new(base, 32).unwrap();
            let d = pc.code.dimensions();
            let index = pc.code.build_generator_index().unwrap();
            let dense_generator = index.messages().concat();
            let (vk, setup) = pc.setup().unwrap();
            let index_oracles = setup.oracles.iter().map(Cow::Borrowed).collect::<Vec<_>>();
            let index_ids = (0..setup.oracles.len()).collect::<Vec<_>>();
            let row_log = d.base_codeword_len.ilog2() as usize;
            let col_log = d.base_message_len.ilog2() as usize;
            let r = (0..2 * row_log)
                .map(|i| F::from((3 * i + 5) as u64))
                .collect::<Vec<_>>();
            let factor = |i: usize| {
                generator_rows(
                    &index_oracles,
                    &index_ids,
                    d.base_message_len,
                    &r[i * row_log..(i + 1) * row_log],
                )
            };
            let product = Table::product(factor(0), factor(1));
            match &product {
                Table::Products(terms) => {
                    assert_eq!(terms.len(), 1);
                    assert_eq!(terms[0].0.len() + terms[0].1.len(), 2 * d.base_message_len);
                }
                _ => panic!("generator factors must remain short"),
            }
            let message = (0..d.message_len)
                .map(|i| F::from((i * i * 7 + 3 * i + 17) as u64))
                .collect::<Vec<_>>();
            let codeword = pc.code.encode(&message).unwrap();
            let initial = message
                .iter()
                .enumerate()
                .map(|(i, value)| *value * product.at(i))
                .sum::<F>();
            assert_eq!(initial, boolean_mle_eval(&codeword, &r).unwrap());

            // Independently evaluate the full G_B MLE, including the split
            // between Y_1 and Y_2. Do not use product.at() in this reference.
            let evaluate_integrand = |point: &[F]| {
                let mut value = boolean_mle_eval(&message, point).unwrap();
                for i in 0..2 {
                    let mut index_point = r[i * row_log..(i + 1) * row_log].to_vec();
                    index_point.extend(&point[i * col_log..(i + 1) * col_log]);
                    value *= boolean_mle_eval(&dense_generator, &index_point).unwrap();
                }
                value
            };
            let mut terms = vec![vec![product, Table::shared(message.clone())]];
            let mut prefix = Vec::new();
            let log_k = d.message_len.ilog2() as usize;
            let mut claim = initial;
            for round in 0..log_k {
                let polynomial = round_polynomial(&terms, 2);
                assert_eq!(round_polynomial(&terms, 3)[3], F::from(0u64));
                assert_eq!(polynomial[0] + polynomial.iter().copied().sum::<F>(), claim);
                for x in [0u64, 1, 2, 7] {
                    let x = F::from(x);
                    let remaining = log_k - round - 1;
                    let expected = (0..1usize << remaining)
                        .map(|index| {
                            let mut point = prefix.clone();
                            point.push(x);
                            point.extend(
                                (0..remaining)
                                    .map(|j| F::from(((index >> (remaining - 1 - j)) & 1) as u64)),
                            );
                            evaluate_integrand(&point)
                        })
                        .sum::<F>();
                    let actual = polynomial
                        .iter()
                        .rev()
                        .fold(F::from(0u64), |v, c| v * x + c);
                    assert_eq!(actual, expected, "round {round}");
                }
                let challenge = F::from((round + 19) as u64);
                claim = polynomial
                    .iter()
                    .rev()
                    .fold(F::from(0u64), |v, c| v * challenge + c);
                prefix.push(challenge);
                for table in &mut terms[0] {
                    table.fold(challenge);
                }
            }
            assert_eq!(claim, evaluate_integrand(&prefix));
            assert_eq!(vk.index_roots.len(), 2);
        }
        let mut rng = StdRng::seed_from_u64(0x5348_4f52_5446_4143);
        check(Brakedown::sample(3, &mut rng).unwrap());
        check(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap());
    }

    #[test]
    fn facs_factored_tables_match_dense_tables() {
        let point = (0u64..8).map(|i| F::from(i + 2)).collect::<Vec<_>>();
        let other = (0u64..8).map(|i| F::from(i + 11)).collect::<Vec<_>>();
        let mut factored = Table::equality_sum(&[(&point, F::from(3)), (&other, F::from(5))], 8);
        let mut dense = Table::Owned((0..256).map(|i| factored.at(i)).collect());
        for round in 0u64..8 {
            assert_eq!(factored.len(), dense.len());
            assert!((0..dense.len()).all(|i| factored.at(i) == dense.at(i)));
            let r = F::from(round + 17);
            factored.fold(r);
            dense.fold(r);
        }
        let mut rng = StdRng::seed_from_u64(837);
        let code =
            FacsPC::new(QaCode::<F>::sample_systematic(16, 2, &mut rng).unwrap(), 32).unwrap();
        let factored = Table::product(
            (0u64..16).map(|i| F::from(i + 2)).collect(),
            (0u64..16).map(|i| F::from(i + 23)).collect(),
        );
        let dense = (0..256).map(|i| factored.at(i)).collect::<Vec<_>>();
        let encoded = factored.encode(code.code()).unwrap();
        let reference = code.code().encode(&dense).unwrap();
        assert!(reference
            .iter()
            .enumerate()
            .all(|(i, v)| *v == encoded.at(i)));
        assert_eq!(
            table_tree(&encoded).unwrap().root(),
            word_tree(&reference).unwrap().root()
        );
        assert_eq!(
            factored.evaluate(&point).unwrap(),
            boolean_mle_eval(&dense, &point).unwrap()
        );
        let direct: F = dense
            .iter()
            .zip(equality_tensor_weights(&point))
            .map(|(v, w)| *v * w)
            .sum();
        assert_eq!(boolean_mle_eval(&dense, &point).unwrap(), direct);
    }

    #[test]
    fn facs_optimized_profile_bounds_and_round_trip() {
        let mut rng = StdRng::seed_from_u64(840);
        let pc = FacsPC::new(Brakedown::sample(15, &mut rng).unwrap(), 95).unwrap();
        let p = pc.code().proximity();
        let delta = p.tensor_relative_distance;
        assert_eq!(p.security_bits, 103);
        assert_eq!(p.batch_distance_loss, delta / 32.0);
        assert!(p.proximity_radius > delta / 8.0);
        assert!(
            p.proximity_radius + 2.0 * p.batch_distance_loss
                < delta / 3.0 - 2.0 * p.batch_distance_loss
        );
        assert_eq!(p.query_count, 92_311);
        assert_eq!(
            query_count(103, p.batch_distance_loss / 2.0).unwrap(),
            1_169_687
        );
        assert!(
            FacsPC::with_batch_slack_divisor(Brakedown::sample(3, &mut rng).unwrap(), 95, 16)
                .is_err()
        );
        assert!(FacsPC::new(Brakedown::sample(3, &mut rng).unwrap(), 96).is_err());

        fn check<B: FacsBaseCode<F>>(base: B) {
            let pc = FacsPC::new(base, 95).unwrap();
            let (vk, setup) = pc.setup().unwrap();
            let message = (0..vk.dimensions.message_len)
                .map(|i| F::from(i as u64 + 1))
                .collect::<Vec<_>>();
            let point = vec![F::from(3u64); message.len().ilog2() as usize];
            let claim = EvalWithPointVec {
                value: boolean_mle_eval(&message, &point).unwrap(),
                point,
            };
            let (commitment, state) = pc.commit(message).unwrap();
            let proof = pc.prove(&vk, &setup, &commitment, &state, &claim).unwrap();
            assert!(pc.verify(&vk, &commitment, &claim, &proof).unwrap());
            #[cfg(feature = "parallel")]
            {
                let verify = || {
                    FacsPC::<F, VerifierOnlyBase>::verify_reduction(
                        &vk,
                        &commitment,
                        &claim,
                        &proof.reduction,
                    )
                    .unwrap()
                };
                let serial = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap()
                    .install(verify);
                let parallel = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap()
                    .install(verify);
                assert_eq!(serial.commitment, parallel.commitment);
                assert_eq!(serial.claim.point, parallel.claim.point);
                assert_eq!(serial.claim.value, parallel.claim.value);
            }
            let mut bad = proof;
            let middle = bad.reduction.queries.len() / 2;
            bad.reduction.queries[middle].siblings[0][0] ^= 1;
            assert!(FacsPC::<F, VerifierOnlyBase>::verify_reduction(
                &vk,
                &commitment,
                &claim,
                &bad.reduction
            )
            .is_err());
        }
        check(Brakedown::sample(3, &mut rng).unwrap());
        check(QaCode::<F>::sample_systematic(8, 2, &mut rng).unwrap());
    }

    #[test]
    fn facs_joint20_parameters_and_invalid_ranges() {
        let mut rng = StdRng::seed_from_u64(841);
        let base = Brakedown::sample(13, &mut rng).unwrap();
        let delta = base.relative_distance(103).unwrap().powi(2);
        let pc = FacsPC::with_radius(base, 95, delta / 20.0, 31.0 * delta / 240.0).unwrap();
        let p = pc.code().proximity();
        assert_eq!(p.security_bits, 103);
        assert_eq!(p.batch_distance_loss, delta / 20.0);
        assert_eq!(p.proximity_radius, 31.0 * delta / 240.0);
        assert!(p.proximity_radius > delta / 8.0);
        assert!(p.proximity_radius + 4.0 * p.batch_distance_loss < delta / 3.0);
        assert_eq!(p.query_count, 141_463);
        assert_eq!(
            query_count(103, p.batch_distance_loss / 2.0).unwrap(),
            731_041
        );

        let delta = Brakedown::sample(3, &mut rng)
            .unwrap()
            .relative_distance(103)
            .unwrap()
            .powi(2);
        let b = delta / 20.0;
        let epsilon = 31.0 * delta / 240.0;
        let mut build = |bits, loss, radius| {
            FacsPC::with_radius(Brakedown::sample(3, &mut rng).unwrap(), bits, loss, radius)
        };
        assert!(build(95, b, epsilon).is_ok());
        for (loss, radius) in [
            (0.0, epsilon),
            (-b, epsilon),
            (f64::NAN, epsilon),
            (f64::INFINITY, epsilon),
            (f64::MIN_POSITIVE, epsilon),
            (b, f64::NAN),
            (b, f64::INFINITY),
            (b, delta / 8.0),
            (b, delta / 8.0 - f64::EPSILON),
            (b, delta / 3.0 - 4.0 * b),
            (b, delta / 3.0 - 3.0 * b),
            (b, delta / 3.0 - 2.0 * b),
        ] {
            assert!(
                build(95, loss, radius).is_err(),
                "loss={loss}, radius={radius}"
            );
        }
        assert!(build(0, b, epsilon).is_err());
        assert!(build(96, b, epsilon).is_err());
        assert!(build(usize::MAX, b, epsilon).is_err());
        assert!(
            FacsPC::with_batch_slack_divisor(Brakedown::sample(3, &mut rng).unwrap(), 95, 20,)
                .is_err()
        );
    }

    #[test]
    fn facs_joint20_complete_tampering_and_parameter_binding() {
        let mut rng = StdRng::seed_from_u64(842);
        let base = Brakedown::sample(3, &mut rng).unwrap();
        let delta = base.relative_distance(103).unwrap().powi(2);
        let b = delta / 20.0;
        let epsilon = 31.0 * delta / 240.0;
        let pc = FacsPC::with_radius(base, 95, b, epsilon).unwrap();
        let (vk, setup) = pc.setup().unwrap();
        let message = (0..vk.dimensions.message_len)
            .map(|i| F::from(i as u64 + 1))
            .collect::<Vec<_>>();
        let point = vec![F::from(3u64); message.len().ilog2() as usize];
        let claim = EvalWithPointVec {
            value: boolean_mle_eval(&message, &point).unwrap(),
            point,
        };
        let (commitment, state) = pc.commit(message).unwrap();
        let proof = pc.prove(&vk, &setup, &commitment, &state, &claim).unwrap();
        let accumulator = FacsPC::<F, VerifierOnlyBase>::verify_reduction(
            &vk,
            &commitment,
            &claim,
            &proof.reduction,
        )
        .unwrap();
        assert!(pc.decide(&accumulator, &proof.decider_message).unwrap());
        assert!(pc.verify(&vk, &commitment, &claim, &proof).unwrap());

        let mut bad = proof.clone();
        bad.reduction.fields[0][0] += F::from(1u64);
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());
        let mut bad = proof.clone();
        bad.decider_message[0] += F::from(1u64);
        assert!(!pc.decide(&accumulator, &bad.decider_message).unwrap());
        assert!(!pc.verify(&vk, &commitment, &claim, &bad).unwrap());

        // Both parameters are bound even when all query positions are opened.
        for (loss, radius) in [(b, epsilon * 1.01), (b * 0.99, epsilon)] {
            let other =
                FacsPC::with_radius(Brakedown::sample(3, &mut rng).unwrap(), 95, loss, radius)
                    .unwrap();
            let (other_vk, _) = other.setup().unwrap();
            assert_eq!(vk.index_roots, other_vk.index_roots);
            assert_ne!(vk.setup_digest, other_vk.setup_digest);
            assert!(!other
                .verify(&other_vk, &commitment, &claim, &proof)
                .unwrap());
        }
    }

    #[test]
    fn facs_n30_preflight_without_witness_allocation() {
        let mut rng = StdRng::seed_from_u64(838);
        let pc = FacsPC::new(Brakedown::sample(15, &mut rng).unwrap(), 80).unwrap();
        let resources = pc.single_input_resources().unwrap();
        assert_eq!(resources.generator_message_bytes, 32u128 << 30);
        assert_eq!(resources.encoding_scratch_bytes, 96u128 << 30);
        assert!(resources.estimated_peak_bytes > 300u128 << 30);
        assert!(resources.estimated_peak_bytes < 360u128 << 30);
    }

    #[test]
    fn facs_optimized_brakedown_sparse_boundary_and_linearity() {
        let mut rng = StdRng::seed_from_u64(733);
        assert_eq!(
            Brakedown::sample(9, &mut rng).unwrap().sparse_degrees(),
            None
        );
        for (log, expected_degrees) in [
            (10, (12, 12)),
            (11, (11, 11)),
            (12, (11, 11)),
            (13, (9, 10)),
            (14, (9, 10)),
            (15, (9, 10)),
        ] {
            let code = Brakedown::sample(log, &mut rng).unwrap();
            assert_eq!(code.sparse_degrees(), Some(expected_degrees));
            let pp = code.parameters().unwrap();
            assert_eq!(pp.matrix_dimensions(), (1, 1 << log));
            assert_eq!(pp.security_param, 100);
            assert_eq!(pp.log_rs_n, 12.min(log - 1));
            assert_eq!(pp.a_mats.len(), 1);
            assert_eq!(pp.b_mats.len(), 1);
            assert_eq!(
                pp.num_query,
                crate::code::BrakedownPP::<F, Tree, Hash>::num_query(100, 8, 2).min(2 << log)
            );
            assert_eq!(code.message_len(), 1 << log);
            assert_eq!(code.relative_distance(108).unwrap(), 1.0 / 16.0);
            let a = (0..code.message_len())
                .map(|i| F::from(i as u64 + 1))
                .collect::<Vec<_>>();
            let b = (0..code.message_len())
                .map(|i| F::from((i * 7) as u64 + 2))
                .collect::<Vec<_>>();
            let sum = a
                .iter()
                .zip(&b)
                .map(|(a, b)| *a + F::from(3u64) * b)
                .collect::<Vec<_>>();
            let mut ea = vec![F::from(0u64); code.codeword_len().unwrap()];
            let mut eb = ea.clone();
            let mut es = ea.clone();
            code.encode_into(&a, &mut ea).unwrap();
            code.encode_into(&b, &mut eb).unwrap();
            code.encode_into(&sum, &mut es).unwrap();
            assert!(ea
                .iter()
                .zip(&eb)
                .zip(&es)
                .all(|((a, b), s)| *a + F::from(3u64) * b == *s));
            assert!(code.relative_distance(111).is_err());
        }
    }
    include!("facs_pc_matrix_tests.rs");
    include!("facs_pc_prover_tests.rs");
    include!("facs_pc_auth_tests.rs");
}
