//! Basefold-style multilinear polynomial commitment adapter.
//!
//! The implementation in this module follows the high-level Basefold commit and
//! open flow from `zktools`: interpolate evaluations over the Boolean hypercube,
//! encode over a foldable domain, run sumcheck/folding rounds, and answer random
//! query paths. It is exposed through this crate's [`crate::PolynomialCommitment`]
//! interface.

use super::basefold_hash::{
    deterministic_table_point, hash_outputs, Transcript as BasefoldTranscript, QUASAR,
};
#[cfg(feature = "parallel")]
use crate::linear_codes::quasar::inline;
#[cfg(feature = "parallel")]
mod rounds;

use crate::{
    Error, LabeledCommitment, LabeledPolynomial, PCCommitment, PCCommitmentState, PCCommitterKey,
    PCUniversalParams, PCVerifierKey, PolynomialCommitment,
};
use ark_crypto_primitives::{
    crh::CRHScheme,
    sponge::{Absorb, CryptographicSponge},
};
use ark_ff::{batch_inversion, PrimeField};
use ark_poly::{MultilinearExtension, Polynomial};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{
    borrow::Borrow, format, marker::PhantomData, rand::RngCore, string::String, vec::Vec,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Public parameters for the Basefold adapter.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
pub struct BasefoldParams<F: PrimeField, H: CRHScheme>
where
    H::Parameters: CanonicalSerialize + CanonicalDeserialize,
{
    /// Maximum supported degree.
    pub max_degree: usize,
    /// Number of variables expected for multilinear polynomials.
    pub num_vars: usize,
    /// Logarithm of the code rate expansion.
    pub log_rate: usize,
    /// Number of random verifier queries in the query phase.
    pub num_verifier_queries: usize,
    /// Number of Basefold folding rounds.
    pub num_rounds: usize,
    /// Number of variables absorbed by the optional RS basecode.
    pub basecode_rounds: usize,
    /// Whether to use the zktools RS basecode path before Basefold encoding.
    pub rs_basecode: bool,
    /// Interpolation points and inverse denominators for each foldable level.
    pub table_w_weights: Vec<Vec<(F, F)>>,
    /// Interpolation points for encoding over the foldable domain.
    pub table: Vec<Vec<F>>,
    /// Hash parameters used to commit to oracle vectors.
    pub hash_param: H::Parameters,
}

impl<F, H> Clone for BasefoldParams<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    fn clone(&self) -> Self {
        Self {
            max_degree: self.max_degree,
            num_vars: self.num_vars,
            log_rate: self.log_rate,
            num_verifier_queries: self.num_verifier_queries,
            num_rounds: self.num_rounds,
            basecode_rounds: self.basecode_rounds,
            rs_basecode: self.rs_basecode,
            table_w_weights: self.table_w_weights.clone(),
            table: self.table.clone(),
            hash_param: self.hash_param.clone(),
        }
    }
}

impl<F, H> core::fmt::Debug for BasefoldParams<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BasefoldParams")
            .field("max_degree", &self.max_degree)
            .field("num_vars", &self.num_vars)
            .field("log_rate", &self.log_rate)
            .field("num_verifier_queries", &self.num_verifier_queries)
            .field("num_rounds", &self.num_rounds)
            .field("basecode_rounds", &self.basecode_rounds)
            .field("rs_basecode", &self.rs_basecode)
            .field("table_w_weights", &self.table_w_weights)
            .field("table", &self.table)
            .field("hash_param", &self.hash_param)
            .finish()
    }
}

impl<F, H> PCUniversalParams for BasefoldParams<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn max_degree(&self) -> usize {
        self.max_degree
    }
}

impl<F, H> PCCommitterKey for BasefoldParams<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn max_degree(&self) -> usize {
        self.max_degree
    }

    fn supported_degree(&self) -> usize {
        self.max_degree
    }
}

impl<F, H> PCVerifierKey for BasefoldParams<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn max_degree(&self) -> usize {
        self.max_degree
    }

    fn supported_degree(&self) -> usize {
        self.max_degree
    }
}

/// A Basefold commitment.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
pub struct BasefoldCommitment<F: PrimeField, H: CRHScheme>
where
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Root digest of the committed codeword oracle.
    pub root: H::Output,
    /// Original Boolean hypercube evaluation length.
    pub len: usize,
    /// Number of variables for the committed multilinear polynomial.
    pub num_vars: usize,
    /// Encoded oracle length.
    pub codeword_len: usize,
    #[doc(hidden)]
    pub _field: PhantomData<F>,
}

impl<F, H> Clone for BasefoldCommitment<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            len: self.len,
            num_vars: self.num_vars,
            codeword_len: self.codeword_len,
            _field: PhantomData,
        }
    }
}

impl<F, H> core::fmt::Debug for BasefoldCommitment<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BasefoldCommitment")
            .field("root", &self.root)
            .field("len", &self.len)
            .field("num_vars", &self.num_vars)
            .field("codeword_len", &self.codeword_len)
            .finish()
    }
}

impl<F, H> Default for BasefoldCommitment<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Default + CanonicalSerialize + CanonicalDeserialize,
{
    fn default() -> Self {
        Self {
            root: H::Output::default(),
            len: 0,
            num_vars: 0,
            codeword_len: 0,
            _field: PhantomData,
        }
    }
}

impl<F, H> PCCommitment for BasefoldCommitment<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + Default + CanonicalSerialize + CanonicalDeserialize,
{
    fn empty() -> Self {
        Self::default()
    }

    fn has_degree_bound(&self) -> bool {
        false
    }
}

/// Commitment state retained by the committer for Basefold opening.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
pub struct BasefoldCommitmentState<F: PrimeField, H: CRHScheme>
where
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Original evaluations over the Boolean hypercube.
    pub evaluations: Vec<F>,
    /// Encoded oracle in Type-1/Basefold order.
    pub codeword: Vec<F>,
    /// Merkle tree for the encoded oracle.
    pub codeword_tree: Vec<Vec<H::Output>>,
    /// Boolean-hypercube evaluations in Type-1/Basefold order.
    pub bh_evals: Vec<F>,
}

impl<F, H> Clone for BasefoldCommitmentState<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    fn clone(&self) -> Self {
        Self {
            evaluations: self.evaluations.clone(),
            codeword: self.codeword.clone(),
            codeword_tree: self.codeword_tree.clone(),
            bh_evals: self.bh_evals.clone(),
        }
    }
}

impl<F, H> core::fmt::Debug for BasefoldCommitmentState<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BasefoldCommitmentState")
            .field("evaluations_len", &self.evaluations.len())
            .field("codeword_len", &self.codeword.len())
            .field("codeword_tree_depth", &self.codeword_tree.len())
            .field("bh_evals_len", &self.bh_evals.len())
            .finish()
    }
}

/// Empty randomness for the non-hiding Basefold adapter.
#[derive(Clone, Debug, Default, CanonicalSerialize, CanonicalDeserialize)]
pub struct BasefoldRandomness;

impl<F, H> PCCommitmentState for BasefoldCommitmentState<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    type Randomness = BasefoldRandomness;

    fn empty() -> Self {
        Self {
            evaluations: Vec::new(),
            codeword: Vec::new(),
            codeword_tree: Vec::new(),
            bh_evals: Vec::new(),
        }
    }

    fn rand<R: RngCore>(
        _num_queries: usize,
        _has_degree_bound: bool,
        _num_vars: Option<usize>,
        _rng: &mut R,
    ) -> Self::Randomness {
        BasefoldRandomness
    }
}

/// A Basefold opening proof.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
pub struct BasefoldProof<F: PrimeField, H: CRHScheme>
where
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Openings for each polynomial in this proof.
    pub openings: Vec<BasefoldSingleProof<F, H>>,
}

impl<F, H> Clone for BasefoldProof<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    fn clone(&self) -> Self {
        Self {
            openings: self.openings.clone(),
        }
    }
}

impl<F, H> core::fmt::Debug for BasefoldProof<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BasefoldProof")
            .field("openings", &self.openings)
            .finish()
    }
}

impl<F, H> From<Vec<BasefoldProof<F, H>>> for BasefoldProof<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    fn from(proofs: Vec<BasefoldProof<F, H>>) -> Self {
        let openings = proofs
            .into_iter()
            .flat_map(|proof| proof.openings)
            .collect();
        Self { openings }
    }
}

impl<F, H> From<BasefoldProof<F, H>> for Vec<BasefoldProof<F, H>>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    fn from(proof: BasefoldProof<F, H>) -> Self {
        vec![proof]
    }
}

/// A single polynomial opening.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
pub struct BasefoldSingleProof<F: PrimeField, H: CRHScheme>
where
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Claimed evaluation reconstructed during the sumcheck phase.
    pub eval: F,
    /// Oracle roots written during folding rounds.
    pub round_roots: Vec<H::Output>,
    /// Degree-2 sumcheck oracle coefficients for each round.
    pub sumcheck_oracles: Vec<Vec<F>>,
    /// Final folded oracle.
    pub final_oracle: Vec<F>,
    /// Residual Boolean-hypercube state after the committed folding rounds.
    pub residual_bh_evals: Vec<F>,
    /// Root of the final folded oracle.
    pub final_root: H::Output,
    /// Queried pairs along the folding path.
    pub query_paths: Vec<Vec<(F, F)>>,
    /// Queried Merkle paths along the folding path.
    pub merkle_paths: Vec<Vec<Vec<(H::Output, H::Output)>>>,
}

impl<F, H> Clone for BasefoldSingleProof<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    fn clone(&self) -> Self {
        Self {
            eval: self.eval,
            round_roots: self.round_roots.clone(),
            sumcheck_oracles: self.sumcheck_oracles.clone(),
            final_oracle: self.final_oracle.clone(),
            residual_bh_evals: self.residual_bh_evals.clone(),
            final_root: self.final_root.clone(),
            query_paths: self.query_paths.clone(),
            merkle_paths: self.merkle_paths.clone(),
        }
    }
}

impl<F, H> core::fmt::Debug for BasefoldSingleProof<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BasefoldSingleProof")
            .field("eval", &self.eval)
            .field("round_roots", &self.round_roots)
            .field("sumcheck_oracles_len", &self.sumcheck_oracles.len())
            .field("final_oracle_len", &self.final_oracle.len())
            .field("residual_bh_evals_len", &self.residual_bh_evals.len())
            .field("final_root", &self.final_root)
            .field("query_paths_len", &self.query_paths.len())
            .field("merkle_paths_len", &self.merkle_paths.len())
            .finish()
    }
}

/// `poly-commit` compatible Basefold PCS.
#[derive(Clone, Debug)]
pub struct BasefoldPCS<F, P, H>
where
    F: PrimeField,
    P: Polynomial<F>,
    H: CRHScheme,
{
    _phantom: PhantomData<(F, P, H)>,
}

impl<F, P, H> BasefoldPCS<F, P, H>
where
    F: PrimeField,
    P: Polynomial<F>,
    H: CRHScheme,
    H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Build the verifier key needed by `check` for commitments produced with
    /// [`Self::deterministic_setup`], without allocating prover interpolation
    /// tables.
    ///
    /// The verifier recomputes only the queried deterministic table entries.
    /// Commitments produced with the ordinary random `setup` path must be
    /// checked with the full verifier key returned by `trim`.
    pub fn verifier_key_from_commitment(
        commitment: &BasefoldCommitment<F, H>,
    ) -> Result<BasefoldParams<F, H>, Error> {
        if commitment.len == 0 || !commitment.len.is_power_of_two() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let num_vars = commitment.num_vars;
        if commitment.len != (1usize << num_vars) {
            return Err(Error::InvalidNumberOfVariables);
        }
        let log_rate = option_from_env("BASEFOLD_LOG_RATE").unwrap_or(if QUASAR { 1 } else { 2 });
        if commitment.codeword_len != (1usize << (num_vars + log_rate)) {
            return Err(Error::InvalidCommitment);
        }
        let num_verifier_queries = option_from_env("BASEFOLD_NUM_QUERIES").unwrap_or(1000);
        let basecode_rounds = option_from_env("BASEFOLD_BASECODE_ROUNDS")
            .unwrap_or(if QUASAR { 2 } else { 1 })
            .min(num_vars);
        let requested_rs_basecode =
            option_bool_from_env("BASEFOLD_RS_BASECODE").unwrap_or(true) && basecode_rounds > 0;
        let default_rounds = num_vars
            - if requested_rs_basecode {
                basecode_rounds
            } else {
                0
            };
        let num_rounds = option_from_env("BASEFOLD_NUM_ROUNDS")
            .unwrap_or(default_rounds)
            .min(num_vars);
        let rs_basecode = requested_rs_basecode && num_rounds < num_vars;
        Ok(BasefoldParams {
            max_degree: num_vars,
            num_vars,
            log_rate,
            num_verifier_queries,
            num_rounds,
            basecode_rounds,
            rs_basecode,
            table_w_weights: Vec::new(),
            table: Vec::new(),
            hash_param: H::Parameters::default(),
        })
    }

    /// Build deterministic Basefold parameters whose interpolation table is
    /// addressable by formula instead of being materialized in memory.
    ///
    /// This is intended for verifier-light adapters that serialize only the
    /// commitment. The ordinary `setup` path remains available when the
    /// verifier key carries the full random table.
    pub fn deterministic_setup(
        max_degree: usize,
        num_vars: usize,
    ) -> Result<BasefoldParams<F, H>, Error>
    where
        F: Send + Sync,
    {
        let log_rate = option_from_env("BASEFOLD_LOG_RATE").unwrap_or(if QUASAR { 1 } else { 2 });
        let num_verifier_queries = option_from_env("BASEFOLD_NUM_QUERIES").unwrap_or(1000);
        let basecode_rounds = option_from_env("BASEFOLD_BASECODE_ROUNDS")
            .unwrap_or(if QUASAR { 2 } else { 1 })
            .min(num_vars);
        let requested_rs_basecode =
            option_bool_from_env("BASEFOLD_RS_BASECODE").unwrap_or(true) && basecode_rounds > 0;
        let default_rounds = num_vars
            - if requested_rs_basecode {
                basecode_rounds
            } else {
                0
            };
        let num_rounds = option_from_env("BASEFOLD_NUM_ROUNDS")
            .unwrap_or(default_rounds)
            .min(num_vars);
        let rs_basecode = requested_rs_basecode && num_rounds < num_vars;
        Ok(BasefoldParams {
            max_degree,
            num_vars,
            log_rate,
            num_verifier_queries,
            num_rounds,
            basecode_rounds,
            rs_basecode,
            table_w_weights: Vec::new(),
            table: Vec::new(),
            hash_param: H::Parameters::default(),
        })
    }

    /// Commit an owned Boolean-hypercube evaluation vector directly.
    ///
    /// This avoids wrapping the vector in a multilinear-extension object only
    /// to clone it back out through the generic [`PolynomialCommitment`]
    /// interface.
    pub fn commit_evaluation_vec(
        ck: &BasefoldParams<F, H>,
        label: String,
        evaluations: Vec<F>,
        degree: usize,
    ) -> Result<
        (
            LabeledCommitment<BasefoldCommitment<F, H>>,
            BasefoldCommitmentState<F, H>,
        ),
        Error,
    >
    where
        F: Send + Sync,
        H: 'static,
        H::Parameters: Sync,
        H::Output: AsRef<[u8]> + Clone + Default + From<Vec<u8>> + Send + Sync,
        Vec<F>: Borrow<H::Input>,
    {
        commit_evaluation_vec_impl(ck, label, evaluations, degree)
    }

    /// Encode an owned Boolean-hypercube evaluation vector into the Basefold
    /// codeword domain without building a commitment tree.
    pub fn encode_evaluation_vec(
        ck: &BasefoldParams<F, H>,
        evaluations: Vec<F>,
    ) -> Result<Vec<F>, Error>
    where
        F: Send + Sync,
        H: 'static,
        H::Parameters: Sync,
    {
        encode_evaluation_vec_impl(ck, evaluations).map(|(codeword, _bh_evals)| codeword)
    }

    /// Open a commitment state by consuming it.
    ///
    /// This path is useful for tail provers that immediately discard the
    /// Basefold state after one opening: the opening phase can release the
    /// initial Merkle tree before building folded-round trees.
    pub fn open_owned_state(
        ck: &BasefoldParams<F, H>,
        commitment: &BasefoldCommitment<F, H>,
        point: Vec<F>,
        state: BasefoldCommitmentState<F, H>,
    ) -> Result<BasefoldProof<F, H>, Error>
    where
        F: Absorb + Send + Sync,
        H: 'static,
        H::Parameters: Sync,
        H::Output: AsRef<[u8]> + Clone + Default + From<Vec<u8>> + PartialEq + Send + Sync,
        Vec<F>: Borrow<H::Input>,
    {
        if point.len() != ck.num_vars {
            return Err(Error::InvalidNumberOfVariables);
        }
        if state.codeword.len() != commitment.codeword_len {
            return Err(Error::IncorrectInputLength(
                "Basefold commitment state codeword length does not match commitment".into(),
            ));
        }
        if merkle_root(&state.codeword_tree)? != commitment.root {
            return Err(Error::HashingError);
        }
        Ok(BasefoldProof {
            openings: vec![commit_phase_owned(ck, state, &point)?],
        })
    }
}

impl<F, P, H> PolynomialCommitment<F, P> for BasefoldPCS<F, P, H>
where
    F: PrimeField + Absorb + Send + Sync,
    P: Polynomial<F> + MultilinearExtension<F>,
    P::Point: Clone + Into<Vec<F>>,
    H: CRHScheme + 'static,
    H::Parameters: Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Sync,
    H::Output: AsRef<[u8]>
        + Clone
        + Default
        + From<Vec<u8>>
        + core::fmt::Debug
        + PartialEq
        + CanonicalSerialize
        + CanonicalDeserialize
        + Send
        + Sync,
    Vec<F>: Borrow<H::Input>,
{
    type UniversalParams = BasefoldParams<F, H>;
    type CommitterKey = BasefoldParams<F, H>;
    type VerifierKey = BasefoldParams<F, H>;
    type Commitment = BasefoldCommitment<F, H>;
    type CommitmentState = BasefoldCommitmentState<F, H>;
    type Proof = BasefoldProof<F, H>;
    type BatchProof = Vec<Self::Proof>;
    type Error = Error;

    fn setup<R: RngCore>(
        max_degree: usize,
        num_vars: Option<usize>,
        rng: &mut R,
    ) -> Result<Self::UniversalParams, Self::Error> {
        let num_vars = num_vars.ok_or(Error::InvalidNumberOfVariables)?;
        let log_rate = option_from_env("BASEFOLD_LOG_RATE").unwrap_or(if QUASAR { 1 } else { 2 });
        let num_verifier_queries = option_from_env("BASEFOLD_NUM_QUERIES").unwrap_or(1000);
        let basecode_rounds = option_from_env("BASEFOLD_BASECODE_ROUNDS")
            .unwrap_or(if QUASAR { 2 } else { 1 })
            .min(num_vars);
        let requested_rs_basecode =
            option_bool_from_env("BASEFOLD_RS_BASECODE").unwrap_or(true) && basecode_rounds > 0;
        let default_rounds = num_vars
            - if requested_rs_basecode {
                basecode_rounds
            } else {
                0
            };
        let num_rounds = option_from_env("BASEFOLD_NUM_ROUNDS")
            .unwrap_or(default_rounds)
            .min(num_vars);
        let rs_basecode = requested_rs_basecode && num_rounds < num_vars;
        let (table_w_weights, table) = make_table::<F, R>(num_vars + log_rate, rng);
        Ok(BasefoldParams {
            max_degree,
            num_vars,
            log_rate,
            num_verifier_queries,
            num_rounds,
            basecode_rounds,
            rs_basecode,
            table_w_weights,
            table,
            hash_param: H::setup(rng).map_err(|_| Error::HashingError)?,
        })
    }

    fn trim(
        pp: &Self::UniversalParams,
        supported_degree: usize,
        _supported_hiding_bound: usize,
        _enforced_degree_bounds: Option<&[usize]>,
    ) -> Result<(Self::CommitterKey, Self::VerifierKey), Self::Error> {
        if supported_degree > pp.max_degree {
            return Err(Error::TrimmingDegreeTooLarge);
        }
        Ok((pp.clone(), pp.clone()))
    }

    fn commit<'a>(
        ck: &Self::CommitterKey,
        polynomials: impl IntoIterator<Item = &'a LabeledPolynomial<F, P>>,
        _rng: Option<&mut dyn RngCore>,
    ) -> Result<
        (
            Vec<LabeledCommitment<Self::Commitment>>,
            Vec<Self::CommitmentState>,
        ),
        Self::Error,
    >
    where
        P: 'a,
    {
        let mut commitments = Vec::new();
        let mut states = Vec::new();

        for labeled_polynomial in polynomials {
            let (commitment, state) = commit_evaluation_vec_impl(
                ck,
                labeled_polynomial.label().clone(),
                labeled_polynomial.polynomial().to_evaluations(),
                labeled_polynomial.degree(),
            )?;
            commitments.push(commitment);
            states.push(state);
        }

        Ok((commitments, states))
    }

    fn open<'a>(
        ck: &Self::CommitterKey,
        _labeled_polynomials: impl IntoIterator<Item = &'a LabeledPolynomial<F, P>>,
        commitments: impl IntoIterator<Item = &'a LabeledCommitment<Self::Commitment>>,
        point: &'a P::Point,
        _sponge: &mut impl CryptographicSponge,
        states: impl IntoIterator<Item = &'a Self::CommitmentState>,
        _rng: Option<&mut dyn RngCore>,
    ) -> Result<Self::Proof, Self::Error>
    where
        P: 'a,
        Self::CommitmentState: 'a,
        Self::Commitment: 'a,
    {
        let point_vec: Vec<F> = point.clone().into();
        let mut openings = Vec::new();
        let commitments = commitments.into_iter().collect::<Vec<_>>();
        let states = states.into_iter().collect::<Vec<_>>();
        if commitments.len() != states.len() {
            return Err(Error::IncorrectInputLength(
                "Basefold open received inconsistent commitment and state lengths".into(),
            ));
        }

        for (labeled_commitment, state) in commitments.into_iter().zip(states.into_iter()) {
            let commitment = labeled_commitment.commitment();
            if state.codeword.len() != commitment.codeword_len {
                return Err(Error::IncorrectInputLength(
                    "Basefold commitment state codeword length does not match commitment".into(),
                ));
            }
            if merkle_root(&state.codeword_tree)? != commitment.root {
                return Err(Error::HashingError);
            }
            openings.push(commit_phase(ck, state, &point_vec)?);
        }

        Ok(BasefoldProof { openings })
    }

    fn check<'a>(
        vk: &Self::VerifierKey,
        commitments: impl IntoIterator<Item = &'a LabeledCommitment<Self::Commitment>>,
        point: &'a P::Point,
        values: impl IntoIterator<Item = F>,
        proof: &Self::Proof,
        _sponge: &mut impl CryptographicSponge,
        _rng: Option<&mut dyn RngCore>,
    ) -> Result<bool, Self::Error>
    where
        Self::Commitment: 'a,
    {
        let commitments = commitments.into_iter().collect::<Vec<_>>();
        let values = values.into_iter().collect::<Vec<_>>();
        if commitments.len() != values.len() || commitments.len() != proof.openings.len() {
            return Err(Error::IncorrectInputLength(
                "Basefold check received inconsistent input lengths".into(),
            ));
        }
        let point_vec: Vec<F> = point.clone().into();
        if point_vec.len() != vk.num_vars {
            return Err(Error::InvalidNumberOfVariables);
        }

        for ((labeled_commitment, value), opening) in commitments
            .into_iter()
            .zip(values.into_iter())
            .zip(proof.openings.iter())
        {
            let commitment = labeled_commitment.commitment();
            if opening.eval != value {
                return Ok(false);
            }

            if opening.round_roots.len() != vk.num_rounds
                || opening.sumcheck_oracles.len() != vk.num_rounds + 1
            {
                return Ok(false);
            }
            if vk.num_rounds == 0 {
                if opening.final_root != commitment.root {
                    return Ok(false);
                }
            } else if opening.round_roots.first() != Some(&commitment.root) {
                return Ok(false);
            }

            let mut transcript = BasefoldTranscript::default();
            let mut fold_challenges = Vec::with_capacity(vk.num_rounds);
            for (_root, oracle) in opening
                .round_roots
                .iter()
                .zip(opening.sumcheck_oracles.iter())
            {
                transcript.absorb_fields(oracle);
                fold_challenges.push(transcript.squeeze_challenge());
            }
            if let Some(last_oracle) = opening.sumcheck_oracles.last() {
                transcript.absorb_fields(last_oracle);
            }
            let query_challenges = transcript.squeeze_challenges::<F>(vk.num_verifier_queries);
            if opening.query_paths.len() != vk.num_verifier_queries
                || opening.merkle_paths.len() != vk.num_verifier_queries
            {
                return Ok(false);
            }

            if degree_2_zero_plus_one(&opening.sumcheck_oracles[0]) != opening.eval {
                return Ok(false);
            }
            let residual_vars_for_chain = vk
                .num_vars
                .checked_sub(vk.num_rounds)
                .ok_or(Error::InvalidNumberOfVariables)?;
            let chain_rounds = if residual_vars_for_chain == 0 {
                fold_challenges.len().saturating_sub(1)
            } else {
                fold_challenges.len()
            };
            for round in 0..chain_rounds {
                if degree_2_eval(&opening.sumcheck_oracles[round], fold_challenges[round])
                    != degree_2_zero_plus_one(&opening.sumcheck_oracles[round + 1])
                {
                    return Ok(false);
                }
            }

            let expected_final_len = commitment.codeword_len >> vk.num_rounds;
            if expected_final_len == 0 || opening.final_oracle.len() != expected_final_len {
                return Ok(false);
            }
            if merkle_root(&merkelize::<F, H>(&vk.hash_param, &opening.final_oracle)?)?
                != opening.final_root
            {
                return Ok(false);
            }
            if !verify_residual_opening_state(vk, &point_vec, &fold_challenges, opening)? {
                return Ok(false);
            }

            let roots = opening
                .round_roots
                .iter()
                .cloned()
                .chain(core::iter::once(opening.final_root.clone()))
                .collect::<Vec<_>>();
            for ((challenge, query_path), merkle_path) in query_challenges
                .iter()
                .zip(opening.query_paths.iter())
                .zip(opening.merkle_paths.iter())
            {
                if query_path.len() != vk.num_rounds + 1 || merkle_path.len() != vk.num_rounds + 1 {
                    return Ok(false);
                }
                let mut index = field_to_index(challenge, commitment.codeword_len);
                for (round, ((left, right), path)) in
                    query_path.iter().zip(merkle_path.iter()).enumerate()
                {
                    if !authenticate_merkle_path::<F, H>(
                        &vk.hash_param,
                        path,
                        (*left, *right),
                        index,
                        &roots[round],
                    ) {
                        return Ok(false);
                    }
                    if round < vk.num_rounds {
                        let pair_index = index >> 1;
                        let (point, weight) = basefold_query_weight(vk, round, pair_index)?;
                        let folded = interpolate2_weights(
                            [(point, *left), (F::zero() - point, *right)],
                            weight,
                            fold_challenges[round],
                        );
                        let next_index = index >> 1;
                        let next_pair = query_path[round + 1];
                        let next_value = if next_index & 1 == 0 {
                            next_pair.0
                        } else {
                            next_pair.1
                        };
                        if folded != next_value {
                            return Ok(false);
                        }
                    }
                    index >>= 1;
                }
            }
        }

        Ok(true)
    }
}

fn commit_evaluation_vec_impl<F, H>(
    ck: &BasefoldParams<F, H>,
    label: String,
    evaluations: Vec<F>,
    degree: usize,
) -> Result<
    (
        LabeledCommitment<BasefoldCommitment<F, H>>,
        BasefoldCommitmentState<F, H>,
    ),
    Error,
>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters: Sync + CanonicalSerialize + CanonicalDeserialize,
    H::Output: AsRef<[u8]>
        + Clone
        + Default
        + From<Vec<u8>>
        + CanonicalSerialize
        + CanonicalDeserialize
        + Send
        + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let evaluations_len = evaluations.len();
    check_num_vars(ck.num_vars, evaluations_len)?;
    if degree > ck.max_degree {
        return Err(Error::PolynomialDegreeTooLarge {
            poly_degree: degree,
            supported_degree: ck.max_degree,
            label,
        });
    }

    let mut clock = Probe::new("bf_commit");
    let (codeword, bh_evals) = encode_evaluation_vec_impl(ck, evaluations)?;
    clock.lap("encode");
    let codeword_tree = merkelize::<F, H>(&ck.hash_param, &codeword)?;
    clock.lap("merkle");
    let root = merkle_root(&codeword_tree)?;
    let commitment = BasefoldCommitment {
        root,
        len: evaluations_len,
        num_vars: ck.num_vars,
        codeword_len: codeword.len(),
        _field: PhantomData,
    };

    let labeled_commitment = LabeledCommitment::new(label, commitment, None);
    let state = BasefoldCommitmentState {
        evaluations: Vec::new(),
        codeword,
        codeword_tree,
        bh_evals,
    };
    Ok((labeled_commitment, state))
}

fn encode_evaluation_vec_impl<F, H>(
    ck: &BasefoldParams<F, H>,
    mut evaluations: Vec<F>,
) -> Result<(Vec<F>, Vec<F>), Error>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme,
    H::Parameters: Sync + CanonicalSerialize + CanonicalDeserialize,
{
    check_num_vars(ck.num_vars, evaluations.len())?;
    let mut clock = Probe::new("bf_encode");
    reverse_index_bits_in_place(&mut evaluations);
    clock.lap("reverse");
    let (coeffs, bh_evals) = interpolate_over_boolean_hypercube_owned(evaluations);
    clock.lap("interpolate");
    let codeword = if ck.rs_basecode {
        let message_size = 1usize << (ck.num_vars - ck.num_rounds);
        let basecode = encode_rs_basecode(&coeffs, 1usize << ck.log_rate, message_size);
        evaluate_over_foldable_domain_with_basecode(
            ck.num_vars - ck.num_rounds + ck.log_rate,
            basecode,
            &ck.table,
        )
    } else {
        evaluate_over_foldable_domain(ck.log_rate, coeffs, &ck.table)
    };
    clock.lap("encode");
    Ok((codeword, bh_evals))
}

fn commit_phase<F, H>(
    pp: &BasefoldParams<F, H>,
    state: &BasefoldCommitmentState<F, H>,
    point: &[F],
) -> Result<BasefoldSingleProof<F, H>, Error>
where
    F: PrimeField + Absorb + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters: Sync,
    H::Output: AsRef<[u8]>
        + Clone
        + Default
        + From<Vec<u8>>
        + CanonicalSerialize
        + CanonicalDeserialize
        + Send
        + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let mut round_roots = Vec::with_capacity(pp.num_rounds);
    let mut sumcheck_oracles = Vec::with_capacity(pp.num_rounds + 1);
    let mut fold_challenges = Vec::with_capacity(pp.num_rounds);

    let mut eq = build_eq_x_r_vec(point);
    let mut bh_evals = state.bh_evals.clone();
    let eval = inner_product(&bh_evals, &eq);

    let mut sumcheck_oracle = sumcheck_first_round(&mut eq, &mut bh_evals);
    sumcheck_oracles.push(sumcheck_oracle.clone());

    let mut current_oracle = Vec::new();
    let mut current_tree: Option<Vec<Vec<H::Output>>> = None;
    let mut transcript = BasefoldTranscript::default();
    for round in 0..pp.num_rounds {
        let root = if let Some(tree) = current_tree.take() {
            merkle_root(&tree)?
        } else {
            merkle_root(&state.codeword_tree)?
        };
        transcript.absorb_fields(&sumcheck_oracle);
        let challenge = transcript.squeeze_challenge();

        round_roots.push(root);
        fold_challenges.push(challenge);
        sumcheck_oracle = sumcheck_challenge_round(&mut eq, &mut bh_evals, challenge);
        sumcheck_oracles.push(sumcheck_oracle.clone());

        let round_table = basefold_round_table::<F, H>(pp, round)?;
        if round == 0 {
            current_oracle = basefold_one_round(&round_table, &state.codeword, challenge);
        } else {
            basefold_one_round_in_place(&round_table, &mut current_oracle, challenge);
        }
        current_tree = Some(merkelize::<F, H>(&pp.hash_param, &current_oracle)?);
    }

    transcript.absorb_fields(&sumcheck_oracle);
    let query_challenges = transcript.squeeze_challenges::<F>(pp.num_verifier_queries);
    let final_root = if let Some(tree) = current_tree.as_ref() {
        merkle_root(tree)?
    } else {
        merkle_root(&state.codeword_tree)?
    };
    drop(current_tree);

    let mut query_indices = query_challenges
        .iter()
        .map(|challenge| field_to_index(challenge, state.codeword.len()))
        .collect::<Vec<_>>();
    let mut query_paths = (0..pp.num_verifier_queries)
        .map(|_| Vec::with_capacity(pp.num_rounds + 1))
        .collect::<Vec<_>>();
    let mut merkle_paths = (0..pp.num_verifier_queries)
        .map(|_| Vec::with_capacity(pp.num_rounds + 1))
        .collect::<Vec<_>>();

    append_basefold_query_layer::<F, H>(
        &state.codeword,
        &state.codeword_tree,
        &query_indices,
        &mut query_paths,
        &mut merkle_paths,
    );

    let mut replay_oracle = Vec::new();
    for (round, challenge) in fold_challenges.iter().copied().enumerate() {
        for index in &mut query_indices {
            *index >>= 1;
        }
        let round_table = basefold_round_table::<F, H>(pp, round)?;
        if round == 0 {
            replay_oracle = basefold_one_round(&round_table, &state.codeword, challenge);
        } else {
            basefold_one_round_in_place(&round_table, &mut replay_oracle, challenge);
        }
        let replay_tree = merkelize::<F, H>(&pp.hash_param, &replay_oracle)?;
        append_basefold_query_layer::<F, H>(
            &replay_oracle,
            &replay_tree,
            &query_indices,
            &mut query_paths,
            &mut merkle_paths,
        );
    }
    drop(query_indices);
    drop(replay_oracle);

    Ok(BasefoldSingleProof {
        eval,
        round_roots,
        sumcheck_oracles,
        final_oracle: if pp.num_rounds == 0 {
            state.codeword.clone()
        } else {
            current_oracle
        },
        residual_bh_evals: bh_evals,
        final_root,
        query_paths,
        merkle_paths,
    })
}

fn commit_phase_owned<F, H>(
    pp: &BasefoldParams<F, H>,
    state: BasefoldCommitmentState<F, H>,
    point: &[F],
) -> Result<BasefoldSingleProof<F, H>, Error>
where
    F: PrimeField + Absorb + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters: Sync + CanonicalSerialize + CanonicalDeserialize,
    H::Output: AsRef<[u8]>
        + Clone
        + Default
        + From<Vec<u8>>
        + CanonicalSerialize
        + CanonicalDeserialize
        + Send
        + Sync,
    Vec<F>: Borrow<H::Input>,
{
    let BasefoldCommitmentState {
        evaluations: _,
        codeword,
        codeword_tree,
        mut bh_evals,
    } = state;
    let codeword_len = codeword.len();

    let mut round_roots = Vec::with_capacity(pp.num_rounds);
    let mut sumcheck_oracles = Vec::with_capacity(pp.num_rounds + 1);
    let mut fold_challenges = Vec::with_capacity(pp.num_rounds);

    let mut clock = Probe::new("bf_open");
    let mut eq = build_eq_x_r_vec(point);
    let eval = inner_product(&bh_evals, &eq);

    let mut sumcheck_oracle = sumcheck_first_round(&mut eq, &mut bh_evals);
    sumcheck_oracles.push(sumcheck_oracle.clone());

    clock.lap("init");
    let mut transcript = BasefoldTranscript::default();
    for _round in 0..pp.num_rounds {
        transcript.absorb_fields(&sumcheck_oracle);
        let challenge = transcript.squeeze_challenge();
        fold_challenges.push(challenge);
        sumcheck_oracle = sumcheck_challenge_round(&mut eq, &mut bh_evals, challenge);
        sumcheck_oracles.push(sumcheck_oracle.clone());
    }

    transcript.absorb_fields(&sumcheck_oracle);
    clock.lap("sumcheck");
    let query_challenges = transcript.squeeze_challenges::<F>(pp.num_verifier_queries);
    let mut query_indices = query_challenges
        .iter()
        .map(|challenge| field_to_index(challenge, codeword_len))
        .collect::<Vec<_>>();
    let mut query_paths = (0..pp.num_verifier_queries)
        .map(|_| Vec::with_capacity(pp.num_rounds + 1))
        .collect::<Vec<_>>();
    let mut merkle_paths = (0..pp.num_verifier_queries)
        .map(|_| Vec::with_capacity(pp.num_rounds + 1))
        .collect::<Vec<_>>();

    let initial_root = merkle_root(&codeword_tree)?;
    let mut codeword = Some(codeword);
    append_basefold_query_layer::<F, H>(
        codeword.as_ref().ok_or(Error::InvalidCommitment)?,
        &codeword_tree,
        &query_indices,
        &mut query_paths,
        &mut merkle_paths,
    );
    drop(codeword_tree);

    clock.lap("initial_layer");
    let mut current_oracle = Vec::new();
    let mut current_root = initial_root.clone();
    for (round, challenge) in fold_challenges.iter().copied().enumerate() {
        round_roots.push(current_root.clone());
        let round_table = basefold_round_table::<F, H>(pp, round)?;
        if round == 0 {
            let source = codeword.take().ok_or(Error::InvalidCommitment)?;
            current_oracle = basefold_one_round(&round_table, &source, challenge);
        } else {
            basefold_one_round_in_place(&round_table, &mut current_oracle, challenge);
        }
        let current_tree = merkelize::<F, H>(&pp.hash_param, &current_oracle)?;
        current_root = merkle_root(&current_tree)?;
        for index in &mut query_indices {
            *index >>= 1;
        }
        append_basefold_query_layer::<F, H>(
            &current_oracle,
            &current_tree,
            &query_indices,
            &mut query_paths,
            &mut merkle_paths,
        );
    }
    clock.lap("fold_layers");
    drop(query_indices);

    let final_oracle = if pp.num_rounds == 0 {
        codeword.take().ok_or(Error::InvalidCommitment)?
    } else {
        current_oracle
    };

    Ok(BasefoldSingleProof {
        eval,
        round_roots,
        sumcheck_oracles,
        final_oracle,
        residual_bh_evals: bh_evals,
        final_root: current_root,
        query_paths,
        merkle_paths,
    })
}

fn append_basefold_query_layer<F, H>(
    oracle: &[F],
    tree: &[Vec<H::Output>],
    query_indices: &[usize],
    query_paths: &mut [Vec<(F, F)>],
    merkle_paths: &mut [Vec<Vec<(H::Output, H::Output)>>],
) where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone,
{
    debug_assert_eq!(query_indices.len(), query_paths.len());
    debug_assert_eq!(query_indices.len(), merkle_paths.len());
    for (index, (query_path, merkle_path)) in query_indices
        .iter()
        .zip(query_paths.iter_mut().zip(merkle_paths.iter_mut()))
    {
        let mut left = *index;
        let mut right = left ^ 1;
        if right < left {
            core::mem::swap(&mut left, &mut right);
        }
        query_path.push((oracle[left], oracle[right]));
        merkle_path.push(get_merkle_path(tree, left));
    }
}

fn option_from_env(name: &str) -> Option<usize> {
    #[cfg(feature = "std")]
    {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = name;
        None
    }
}

fn option_bool_from_env(name: &str) -> Option<bool> {
    #[cfg(feature = "std")]
    {
        std::env::var(name)
            .ok()
            .and_then(|value| match value.as_str() {
                "1" | "true" | "TRUE" | "True" | "yes" | "YES" | "on" | "ON" => Some(true),
                "0" | "false" | "FALSE" | "False" | "no" | "NO" | "off" | "OFF" => Some(false),
                _ => None,
            })
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = name;
        None
    }
}

fn make_table<F: PrimeField + Send + Sync, R: RngCore>(
    levels: usize,
    rng: &mut R,
) -> (Vec<Vec<(F, F)>>, Vec<Vec<F>>) {
    let mut table = Vec::with_capacity(levels);
    for level in 0..levels {
        let level_len = 1usize << level;
        table.push((0..level_len).map(|_| F::rand(rng)).collect::<Vec<_>>());
    }

    #[cfg(feature = "parallel")]
    let table_w_weights = table
        .par_iter()
        .map(|points| make_level_weights(points))
        .collect::<Vec<_>>();

    #[cfg(not(feature = "parallel"))]
    let table_w_weights = table
        .iter()
        .map(|points| make_level_weights(points))
        .collect::<Vec<_>>();

    (table_w_weights, table)
}

fn deterministic_table_weight<F: PrimeField>(level: usize, index: usize) -> (F, F) {
    let raw_index = reverse_bits(index, level);
    let point = deterministic_table_point::<F>(level, raw_index);
    let weight = (F::zero() - point - point)
        .inverse()
        .expect("deterministic Basefold table points are non-zero");
    (point, weight)
}

fn table_weight_from_points<F: PrimeField>(points: &[F], index: usize) -> Result<(F, F), Error> {
    let level = log2_strict(points.len());
    if index >= points.len() {
        return Err(Error::InvalidCommitment);
    }
    let raw_index = reverse_bits(index, level);
    let point = points[raw_index];
    let weight = (F::zero() - point - point)
        .inverse()
        .expect("Basefold table points are non-zero");
    Ok((point, weight))
}

enum RoundTable<'a, F> {
    Weights(&'a [(F, F)]),
    Points { points: &'a [F], level_log: usize },
    Deterministic { level_log: usize },
}

impl<'a, F> RoundTable<'a, F> {
    fn len(&self) -> usize {
        match self {
            RoundTable::Weights(weights) => weights.len(),
            RoundTable::Points { points, .. } => points.len(),
            RoundTable::Deterministic { level_log } => 1usize << level_log,
        }
    }
}

fn basefold_round_table<'a, F, H>(
    pp: &'a BasefoldParams<F, H>,
    round: usize,
) -> Result<RoundTable<'a, F>, Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: CanonicalSerialize + CanonicalDeserialize,
{
    let total_levels = pp
        .num_vars
        .checked_add(pp.log_rate)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if round >= total_levels {
        return Err(Error::InvalidCommitment);
    }
    let level = total_levels - 1 - round;
    if !pp.table_w_weights.is_empty() {
        return pp
            .table_w_weights
            .get(level)
            .map(|weights| RoundTable::Weights(weights.as_slice()))
            .ok_or(Error::InvalidCommitment);
    }
    if !pp.table.is_empty() {
        return pp
            .table
            .get(level)
            .map(|points| RoundTable::Points {
                points,
                level_log: level,
            })
            .ok_or(Error::InvalidCommitment);
    }
    Ok(RoundTable::Deterministic { level_log: level })
}

fn basefold_query_weight<F, H>(
    vk: &BasefoldParams<F, H>,
    round: usize,
    pair_index: usize,
) -> Result<(F, F), Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: CanonicalSerialize + CanonicalDeserialize,
{
    let total_levels = vk
        .num_vars
        .checked_add(vk.log_rate)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if round >= total_levels {
        return Err(Error::InvalidCommitment);
    }
    let level = total_levels - 1 - round;
    if pair_index >= (1usize << level) {
        return Err(Error::InvalidCommitment);
    }
    if vk.table_w_weights.is_empty() {
        if vk.table.is_empty() {
            return Ok(deterministic_table_weight(level, pair_index));
        }
        return vk
            .table
            .get(level)
            .ok_or(Error::InvalidCommitment)
            .and_then(|points| table_weight_from_points(points, pair_index));
    }
    vk.table_w_weights
        .get(level)
        .and_then(|weights| weights.get(pair_index))
        .copied()
        .ok_or(Error::InvalidCommitment)
}

fn verify_residual_opening_state<F, H>(
    vk: &BasefoldParams<F, H>,
    point: &[F],
    fold_challenges: &[F],
    opening: &BasefoldSingleProof<F, H>,
) -> Result<bool, Error>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme,
    H::Parameters: CanonicalSerialize + CanonicalDeserialize,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    let residual_vars = vk
        .num_vars
        .checked_sub(vk.num_rounds)
        .ok_or(Error::InvalidNumberOfVariables)?;
    let residual_len = 1usize << residual_vars;
    if opening.residual_bh_evals.len() != residual_len {
        return Ok(false);
    }

    let residual_eq = residual_eq_state(point, fold_challenges, residual_vars)?;
    if residual_eq.len() != opening.residual_bh_evals.len() {
        return Ok(false);
    }
    let expected_sumcheck = sumcheck_oracle(&opening.residual_bh_evals, &residual_eq);
    if opening.sumcheck_oracles.last() != Some(&expected_sumcheck) {
        return Ok(false);
    }

    let coeffs = residual_coefficients_from_state(&opening.residual_bh_evals);
    if vk.rs_basecode {
        let expected = encode_rs_basecode(&coeffs, 1usize << vk.log_rate, residual_len);
        let mut final_oracle_type2 = opening.final_oracle.clone();
        reverse_index_bits_in_place(&mut final_oracle_type2);
        return Ok(final_oracle_type2 == expected);
    }

    let expected = evaluate_over_foldable_domain(vk.log_rate, coeffs, &vk.table);
    Ok(opening.final_oracle == expected)
}

fn residual_eq_state<F: PrimeField + Send + Sync>(
    point: &[F],
    fold_challenges: &[F],
    residual_vars: usize,
) -> Result<Vec<F>, Error> {
    if fold_challenges.len() + residual_vars != point.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    let mut prefix = F::one();
    for (challenge, point_value) in fold_challenges.iter().zip(point.iter()) {
        prefix *=
            (*challenge * *point_value) + ((F::one() - *challenge) * (F::one() - *point_value));
    }

    let mut eq = if residual_vars == 0 {
        vec![F::one()]
    } else {
        build_eq_x_r_vec(&point[fold_challenges.len()..])
    };
    for value in &mut eq {
        *value *= prefix;
    }
    one_level_interp_hc(&mut eq);
    Ok(eq)
}

fn residual_coefficients_from_state<F: PrimeField + Send + Sync>(residual: &[F]) -> Vec<F> {
    let mut evals = residual.to_vec();
    one_level_reverse_interp_hc(&mut evals);
    reverse_index_bits_in_place(&mut evals);
    if evals.len() == 1 {
        evals
    } else {
        interpolate_over_boolean_hypercube(&evals).0
    }
}

fn make_level_weights<F: PrimeField>(points: &[F]) -> Vec<(F, F)> {
    let mut weights = points
        .iter()
        .map(|point| F::zero() - *point - point)
        .collect::<Vec<_>>();
    batch_inversion(&mut weights);
    let mut level_weights = points
        .iter()
        .copied()
        .zip(weights)
        .map(|(point, weight)| {
            let weight = if weight.is_zero() { F::one() } else { weight };
            (point, weight)
        })
        .collect::<Vec<_>>();
    reverse_index_bits_in_place(&mut level_weights);
    level_weights
}

fn check_num_vars(num_vars: usize, len: usize) -> Result<(), Error> {
    if len != (1usize << num_vars) {
        return Err(Error::IncorrectInputLength(format!(
            "Basefold expected 2^{num_vars} evaluations, got {len}"
        )));
    }
    Ok(())
}

fn log2_strict(n: usize) -> usize {
    let log = n.trailing_zeros() as usize;
    assert_eq!(n, 1usize << log);
    log
}

fn reverse_index_bits_in_place<F: Copy>(values: &mut [F]) {
    let log_len = log2_strict(values.len());
    for i in 0..values.len() {
        let j = reverse_bits(i, log_len);
        if i < j {
            values.swap(i, j);
        }
    }
}

fn reverse_bits(value: usize, bits: usize) -> usize {
    value
        .reverse_bits()
        .overflowing_shr(usize::BITS - bits as u32)
        .0
}

fn interpolate_over_boolean_hypercube<F: PrimeField + Send + Sync>(
    evals: &[F],
) -> (Vec<F>, Vec<F>) {
    let n = log2_strict(evals.len());
    let mut coeffs = vec![F::zero(); evals.len()];
    let mut bh_evals = vec![F::zero(); evals.len()];

    let mut idx = 0;
    while idx < coeffs.len() {
        bh_evals[idx] = evals[idx];
        bh_evals[idx + 1] = evals[idx + 1];
        coeffs[idx] = evals[idx];
        coeffs[idx + 1] = evals[idx + 1] - evals[idx];
        idx += 2;
    }
    for level in 2..=n {
        let chunk_size = 1usize << level;
        subtract_lower_half_chunks(&mut coeffs, chunk_size);
    }

    reverse_index_bits_in_place(&mut bh_evals);
    (coeffs, bh_evals)
}

fn interpolate_over_boolean_hypercube_owned<F: PrimeField + Send + Sync>(
    mut bh_evals: Vec<F>,
) -> (Vec<F>, Vec<F>) {
    let n = log2_strict(bh_evals.len());
    let mut coeffs = vec![F::zero(); bh_evals.len()];

    let mut idx = 0;
    while idx < coeffs.len() {
        coeffs[idx] = bh_evals[idx];
        coeffs[idx + 1] = bh_evals[idx + 1] - bh_evals[idx];
        idx += 2;
    }
    for level in 2..=n {
        let chunk_size = 1usize << level;
        subtract_lower_half_chunks(&mut coeffs, chunk_size);
    }

    reverse_index_bits_in_place(&mut bh_evals);
    (coeffs, bh_evals)
}

fn subtract_lower_half_chunks<F: PrimeField + Send>(values: &mut [F], chunk_size: usize) {
    #[cfg(feature = "parallel")]
    values.par_chunks_mut(chunk_size).for_each(|chunk| {
        let half = chunk_size >> 1;
        for idx in half..chunk_size {
            chunk[idx] -= chunk[idx - half];
        }
    });

    #[cfg(not(feature = "parallel"))]
    for chunk in values.chunks_mut(chunk_size) {
        let half = chunk_size >> 1;
        for idx in half..chunk_size {
            chunk[idx] -= chunk[idx - half];
        }
    }
}

fn evaluate_over_foldable_domain<F: PrimeField + Send + Sync>(
    log_rate: usize,
    coeffs: Vec<F>,
    table: &[Vec<F>],
) -> Vec<F> {
    let k = coeffs.len();
    let log_k = log2_strict(k);
    let rate = 1usize << log_rate;
    let mut codeword = vec![F::zero(); k * rate];

    for (idx, coeff) in coeffs.into_iter().enumerate() {
        for rep in 0..rate {
            codeword[idx * rate + rep] = coeff;
        }
    }

    let mut chunk_size = rate;
    for level in 0..log_k {
        let table_level_index = level + log_rate;
        chunk_size <<= 1;
        if table.is_empty() {
            encode_foldable_level_deterministic(&mut codeword, chunk_size, table_level_index);
        } else {
            let table_level = &table[table_level_index];
            encode_foldable_level(&mut codeword, chunk_size, table_level);
        }
    }

    reverse_index_bits_in_place(&mut codeword);
    codeword
}

fn evaluate_over_foldable_domain_with_basecode<F: PrimeField + Send + Sync>(
    log_chunk_size: usize,
    mut coeffs: Vec<F>,
    table: &[Vec<F>],
) -> Vec<F> {
    let mut chunk_size = 1usize << log_chunk_size;
    let levels = log2_strict(coeffs.len()) - log_chunk_size;

    for level in 0..levels {
        let table_level_index = level + log_chunk_size;
        chunk_size <<= 1;
        if table.is_empty() {
            encode_foldable_level_deterministic(&mut coeffs, chunk_size, table_level_index);
        } else {
            let table_level = &table[table_level_index];
            encode_foldable_level(&mut coeffs, chunk_size, table_level);
        }
    }

    reverse_index_bits_in_place(&mut coeffs);
    coeffs
}

fn encode_foldable_level<F: PrimeField + Send + Sync>(
    values: &mut [F],
    chunk_size: usize,
    table_level: &[F],
) {
    assert_eq!(table_level.len(), chunk_size >> 1);

    #[cfg(feature = "parallel")]
    values.par_chunks_mut(chunk_size).for_each(|chunk| {
        let half = chunk_size >> 1;
        for j in half..chunk_size {
            let rhs = chunk[j] * table_level[j - half];
            chunk[j] = chunk[j - half] - rhs;
            chunk[j - half] += rhs;
        }
    });

    #[cfg(not(feature = "parallel"))]
    for chunk in values.chunks_mut(chunk_size) {
        let half = chunk_size >> 1;
        for j in half..chunk_size {
            let rhs = chunk[j] * table_level[j - half];
            chunk[j] = chunk[j - half] - rhs;
            chunk[j - half] += rhs;
        }
    }
}

fn encode_foldable_level_deterministic<F: PrimeField + Send + Sync>(
    values: &mut [F],
    chunk_size: usize,
    table_level: usize,
) {
    let half = chunk_size >> 1;
    let mut points = Vec::with_capacity(BASEFOLD_WEIGHT_CHUNK_LEN.min(half));
    for start in (0..half).step_by(BASEFOLD_WEIGHT_CHUNK_LEN) {
        let end = (start + BASEFOLD_WEIGHT_CHUNK_LEN).min(half);
        points.clear();
        points.reserve(end - start);
        for index in start..end {
            points.push(deterministic_table_point::<F>(table_level, index));
        }

        #[cfg(feature = "parallel")]
        values.par_chunks_mut(chunk_size).for_each(|chunk| {
            for (offset, point) in points.iter().enumerate() {
                let rhs_index = half + start + offset;
                let lhs_index = start + offset;
                let rhs = chunk[rhs_index] * *point;
                chunk[rhs_index] = chunk[lhs_index] - rhs;
                chunk[lhs_index] += rhs;
            }
        });

        #[cfg(not(feature = "parallel"))]
        for chunk in values.chunks_mut(chunk_size) {
            for (offset, point) in points.iter().enumerate() {
                let rhs_index = half + start + offset;
                let lhs_index = start + offset;
                let rhs = chunk[rhs_index] * *point;
                chunk[rhs_index] = chunk[lhs_index] - rhs;
                chunk[lhs_index] += rhs;
            }
        }
    }
}

fn encode_rs_basecode<F: PrimeField + Send + Sync>(
    poly: &[F],
    rate: usize,
    message_size: usize,
) -> Vec<F> {
    let codeword_size = message_size * rate;
    let mut domain = Vec::with_capacity(message_size * rate);
    let mut point = F::one();
    for _ in 0..codeword_size {
        domain.push(point);
        point += F::one();
    }

    #[cfg(feature = "parallel")]
    {
        let mut result = vec![F::zero(); (poly.len() / message_size) * codeword_size];
        result
            .par_chunks_mut(codeword_size)
            .zip(poly.par_chunks_exact(message_size))
            .for_each(|(target, chunk)| {
                for (idx, value) in target.iter_mut().enumerate() {
                    *value = eval_dense_coeffs(chunk, domain[idx]);
                }
            });
        result
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut result = vec![F::zero(); (poly.len() / message_size) * codeword_size];
        for (target, chunk) in result
            .chunks_mut(codeword_size)
            .zip(poly.chunks_exact(message_size))
        {
            for (idx, value) in target.iter_mut().enumerate() {
                *value = eval_dense_coeffs(chunk, domain[idx]);
            }
        }
        result
    }
}

#[inline(always)]
fn eval_dense_coeffs<F: PrimeField>(coeffs: &[F], point: F) -> F {
    if coeffs.len() == 2 {
        coeffs[1] * point + coeffs[0]
    } else {
        coeffs
            .iter()
            .rev()
            .fold(F::zero(), |acc, coeff| acc * point + coeff)
    }
}

fn build_eq_x_r_vec<F: PrimeField + Send + Sync>(point: &[F]) -> Vec<F> {
    assert!(!point.is_empty(), "Basefold point must not be empty");
    #[cfg(feature = "parallel")]
    if QUASAR && point.len() >= 15 {
        return rounds::eq_table(point);
    }
    let mut evals = Vec::new();
    build_eq_x_r_helper(point, &mut evals);
    evals
}

fn build_eq_x_r_helper<F: PrimeField + Send + Sync>(point: &[F], evals: &mut Vec<F>) {
    if point.len() == 1 {
        evals.push(F::one() - point[0]);
        evals.push(point[0]);
        return;
    }

    build_eq_x_r_helper(&point[1..], evals);
    let prev = core::mem::take(evals);
    evals.resize(prev.len() << 1, F::zero());

    #[cfg(feature = "parallel")]
    evals.par_iter_mut().enumerate().for_each(|(idx, value)| {
        let bi = prev[idx >> 1];
        let tmp = point[0] * bi;
        *value = if idx & 1 == 0 { bi - tmp } else { tmp };
    });

    #[cfg(not(feature = "parallel"))]
    for (idx, value) in evals.iter_mut().enumerate() {
        let bi = prev[idx >> 1];
        let tmp = point[0] * bi;
        *value = if idx & 1 == 0 { bi - tmp } else { tmp };
    }
}

fn inner_product<F: PrimeField>(left: &[F], right: &[F]) -> F {
    #[cfg(feature = "parallel")]
    if QUASAR && left.len() >= 32768 {
        return left
            .par_iter()
            .zip(right.par_iter())
            .map(|(&x, y)| x * y)
            .sum();
    }
    left.iter()
        .zip(right)
        .map(|(left, right)| *left * right)
        .sum()
}

fn sumcheck_first_round<F: PrimeField>(eq: &mut Vec<F>, bh_evals: &mut Vec<F>) -> Vec<F> {
    one_level_interp_hc(eq);
    one_level_interp_hc(bh_evals);
    sumcheck_oracle(bh_evals, eq)
}

fn sumcheck_challenge_round<F: PrimeField>(
    eq: &mut Vec<F>,
    bh_evals: &mut Vec<F>,
    challenge: F,
) -> Vec<F> {
    one_level_eval_hc(bh_evals, challenge);
    one_level_eval_hc(eq, challenge);
    one_level_interp_hc(eq);
    one_level_interp_hc(bh_evals);
    sumcheck_oracle(bh_evals, eq)
}

fn one_level_interp_hc<F: PrimeField>(evals: &mut [F]) {
    #[cfg(feature = "parallel")]
    if QUASAR && evals.len() >= 32768 {
        evals
            .par_chunks_exact_mut(2)
            .with_min_len(512)
            .for_each(|v| v[1] -= v[0]);
        return;
    }
    for chunk in evals.chunks_mut(2) {
        if chunk.len() == 2 {
            chunk[1] -= chunk[0];
        }
    }
}

fn one_level_reverse_interp_hc<F: PrimeField>(evals: &mut [F]) {
    for chunk in evals.chunks_mut(2) {
        if chunk.len() == 2 {
            chunk[1] += chunk[0];
        }
    }
}

fn one_level_eval_hc<F: PrimeField>(evals: &mut Vec<F>, challenge: F) {
    #[cfg(feature = "parallel")]
    if QUASAR && evals.len() >= 32768 {
        *evals = evals
            .par_chunks_exact(2)
            .map(|v| v[0] + challenge * v[1])
            .collect();
        return;
    }
    let half = evals.len() >> 1;
    for i in 0..half {
        evals[i] = evals[2 * i] + challenge * evals[2 * i + 1];
    }
    evals.truncate(half);
}

fn sumcheck_oracle<F: PrimeField>(evals: &[F], eq: &[F]) -> Vec<F> {
    #[cfg(feature = "parallel")]
    if QUASAR && evals.len() >= 32768 {
        return rounds::oracle(evals, eq);
    }
    if evals.len() == 1 {
        return vec![evals[0], evals[0], evals[0]];
    }

    let mut coeffs = vec![F::zero(), F::zero(), F::zero()];
    for i in (0..evals.len()).step_by(2) {
        coeffs[0] += evals[i] * eq[i];
        coeffs[1] += evals[i + 1] * eq[i] + evals[i] * eq[i + 1];
        coeffs[2] += evals[i + 1] * eq[i + 1];
    }
    coeffs
}

fn degree_2_zero_plus_one<F: PrimeField>(poly: &[F]) -> F {
    poly[0] + poly[0] + poly[1] + poly[2]
}

fn degree_2_eval<F: PrimeField>(poly: &[F], point: F) -> F {
    poly[0] + point * poly[1] + point * point * poly[2]
}

fn interpolate2_weights<F: PrimeField>(points: [(F, F); 2], weight: F, x: F) -> F {
    let (x0, y0) = points[0];
    let (_x1, y1) = points[1];
    y0 + (x - x0) * (y1 - y0) * weight
}

const BASEFOLD_WEIGHT_CHUNK_LEN: usize = 1 << 15;

fn basefold_one_round<F: PrimeField>(
    table: &RoundTable<'_, F>,
    values: &[F],
    challenge: F,
) -> Vec<F> {
    #[cfg(feature = "parallel")]
    if QUASAR && values.len() >= 32768 {
        return rounds::fold(table, values, challenge);
    }
    let half = values.len() >> 1;
    assert_eq!(table.len(), half);
    let mut output = vec![F::zero(); half];
    basefold_one_round_into(table, values, &mut output, challenge);
    output
}

fn basefold_one_round_in_place<F: PrimeField>(
    table: &RoundTable<'_, F>,
    values: &mut Vec<F>,
    challenge: F,
) {
    #[cfg(feature = "parallel")]
    if QUASAR && values.len() >= 32768 {
        *values = rounds::fold(table, values, challenge);
        return;
    }
    let half = values.len() >> 1;
    assert_eq!(table.len(), half);
    match table {
        RoundTable::Weights(weights) => fold_weighted_level_in_place(weights, values, challenge),
        RoundTable::Points { points, level_log } => {
            fold_point_level_in_place(points, *level_log, values, challenge)
        }
        RoundTable::Deterministic { level_log } => {
            fold_deterministic_level_in_place(*level_log, values, challenge)
        }
    }
    values.truncate(half);
}

fn basefold_one_round_into<F: PrimeField>(
    table: &RoundTable<'_, F>,
    values: &[F],
    output: &mut [F],
    challenge: F,
) {
    match table {
        RoundTable::Weights(weights) => {
            fold_weighted_level_into(weights, values, output, challenge)
        }
        RoundTable::Points { points, level_log } => {
            fold_point_level_into(points, *level_log, values, output, challenge)
        }
        RoundTable::Deterministic { level_log } => {
            fold_deterministic_level_into(*level_log, values, output, challenge)
        }
    }
}

fn fold_weighted_level_into<F: PrimeField>(
    level: &[(F, F)],
    values: &[F],
    output: &mut [F],
    challenge: F,
) {
    for (idx, ys) in values.chunks_exact(2).enumerate() {
        output[idx] = fold_basefold_pair(level[idx].0, level[idx].1, ys[0], ys[1], challenge);
    }
}

fn fold_weighted_level_in_place<F: PrimeField>(level: &[(F, F)], values: &mut [F], challenge: F) {
    for idx in 0..level.len() {
        let left = values[2 * idx];
        let right = values[2 * idx + 1];
        values[idx] = fold_basefold_pair(level[idx].0, level[idx].1, left, right, challenge);
    }
}

fn fold_point_level_into<F: PrimeField>(
    points: &[F],
    level_log: usize,
    values: &[F],
    output: &mut [F],
    challenge: F,
) {
    fold_generated_level_into(level_log, values, output, challenge, |idx| {
        points[reverse_bits(idx, level_log)]
    });
}

fn fold_point_level_in_place<F: PrimeField>(
    points: &[F],
    level_log: usize,
    values: &mut [F],
    challenge: F,
) {
    fold_generated_level_in_place(level_log, values, challenge, |idx| {
        points[reverse_bits(idx, level_log)]
    });
}

fn fold_deterministic_level_into<F: PrimeField>(
    level_log: usize,
    values: &[F],
    output: &mut [F],
    challenge: F,
) {
    fold_generated_level_into(level_log, values, output, challenge, |idx| {
        let raw_index = reverse_bits(idx, level_log);
        deterministic_table_point::<F>(level_log, raw_index)
    });
}

fn fold_deterministic_level_in_place<F: PrimeField>(
    level_log: usize,
    values: &mut [F],
    challenge: F,
) {
    fold_generated_level_in_place(level_log, values, challenge, |idx| {
        let raw_index = reverse_bits(idx, level_log);
        deterministic_table_point::<F>(level_log, raw_index)
    });
}

fn fold_generated_level_into<F, G>(
    level_log: usize,
    values: &[F],
    output: &mut [F],
    challenge: F,
    mut point_at: G,
) where
    F: PrimeField,
    G: FnMut(usize) -> F,
{
    let mut points = Vec::with_capacity(BASEFOLD_WEIGHT_CHUNK_LEN.min(output.len()));
    let mut weights = Vec::with_capacity(BASEFOLD_WEIGHT_CHUNK_LEN.min(output.len()));
    for start in (0..output.len()).step_by(BASEFOLD_WEIGHT_CHUNK_LEN) {
        let end = (start + BASEFOLD_WEIGHT_CHUNK_LEN).min(output.len());
        fill_basefold_weight_chunk(
            level_log,
            start,
            end,
            &mut point_at,
            &mut points,
            &mut weights,
        );
        for idx in start..end {
            let offset = idx - start;
            output[idx] = fold_basefold_pair(
                points[offset],
                weights[offset],
                values[2 * idx],
                values[2 * idx + 1],
                challenge,
            );
        }
    }
}

fn fold_generated_level_in_place<F, G>(
    level_log: usize,
    values: &mut [F],
    challenge: F,
    mut point_at: G,
) where
    F: PrimeField,
    G: FnMut(usize) -> F,
{
    let half = values.len() >> 1;
    let mut points = Vec::with_capacity(BASEFOLD_WEIGHT_CHUNK_LEN.min(half));
    let mut weights = Vec::with_capacity(BASEFOLD_WEIGHT_CHUNK_LEN.min(half));
    for start in (0..half).step_by(BASEFOLD_WEIGHT_CHUNK_LEN) {
        let end = (start + BASEFOLD_WEIGHT_CHUNK_LEN).min(half);
        fill_basefold_weight_chunk(
            level_log,
            start,
            end,
            &mut point_at,
            &mut points,
            &mut weights,
        );
        for idx in start..end {
            let offset = idx - start;
            let left = values[2 * idx];
            let right = values[2 * idx + 1];
            values[idx] =
                fold_basefold_pair(points[offset], weights[offset], left, right, challenge);
        }
    }
}

fn fill_basefold_weight_chunk<F, G>(
    level_log: usize,
    start: usize,
    end: usize,
    point_at: &mut G,
    points: &mut Vec<F>,
    weights: &mut Vec<F>,
) where
    F: PrimeField,
    G: FnMut(usize) -> F,
{
    debug_assert!(end <= (1usize << level_log));
    points.clear();
    weights.clear();
    points.reserve(end - start);
    weights.reserve(end - start);
    for idx in start..end {
        let point = point_at(idx);
        points.push(point);
        weights.push(F::zero() - point - point);
    }
    batch_inversion(weights);
    for weight in weights.iter_mut() {
        if weight.is_zero() {
            *weight = F::one();
        }
    }
}

#[inline(always)]
fn fold_basefold_pair<F: PrimeField>(point: F, weight: F, left: F, right: F, challenge: F) -> F {
    interpolate2_weights(
        [(point, left), (F::zero() - point, right)],
        weight,
        challenge,
    )
}

fn field_to_index<F: PrimeField>(challenge: &F, modulus: usize) -> usize {
    let repr = challenge.into_bigint();
    let limbs = repr.as_ref();
    let first_limb = limbs.first().copied().unwrap_or_default().to_le_bytes();
    let int_bytes = [first_limb[0], first_limb[1], first_limb[2], first_limb[3]];
    (u32::from_be_bytes(int_bytes) as usize) % modulus
}

fn merkelize<F, H>(hash_param: &H::Parameters, values: &[F]) -> Result<Vec<Vec<H::Output>>, Error>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters: Sync,
    H::Output: AsRef<[u8]> + Clone + Default + From<Vec<u8>> + Send + Sync,
    Vec<F>: Borrow<H::Input>,
{
    #[cfg(feature = "parallel")]
    if QUASAR {
        if let Some(tree) = inline::try_tree::<F, H>(values) {
            return Ok(tree);
        }
    }
    let log_v = log2_strict(values.len());
    let mut tree = Vec::with_capacity(log_v);
    #[cfg(feature = "parallel")]
    let mut leaves = values
        .par_chunks_exact(2)
        .map(|pair| H::evaluate(hash_param, pair.to_vec()).map_err(|_| Error::HashingError))
        .collect::<Result<Vec<_>, _>>()?;

    #[cfg(not(feature = "parallel"))]
    let mut leaves = values
        .chunks_exact(2)
        .map(|pair| H::evaluate(hash_param, pair.to_vec()).map_err(|_| Error::HashingError))
        .collect::<Result<Vec<_>, _>>()?;

    if leaves.is_empty() {
        leaves.push(H::Output::default());
    }
    tree.push(leaves);

    while tree.last().map_or(0, Vec::len) > 1 {
        #[cfg(feature = "parallel")]
        let parents = tree
            .last()
            .unwrap()
            .par_chunks_exact(2)
            .map(|pair| hash_outputs::<H>(&pair[0], &pair[1]))
            .collect::<Vec<_>>();

        #[cfg(not(feature = "parallel"))]
        let parents = tree
            .last()
            .unwrap()
            .chunks_exact(2)
            .map(|pair| hash_outputs::<H>(&pair[0], &pair[1]))
            .collect::<Vec<_>>();
        tree.push(parents);
    }

    Ok(tree)
}

fn merkle_root<T: Clone>(tree: &[Vec<T>]) -> Result<T, Error> {
    tree.last()
        .and_then(|level| level.first())
        .cloned()
        .ok_or(Error::HashingError)
}

fn get_merkle_path<T: Clone>(tree: &[Vec<T>], mut index: usize) -> Vec<(T, T)> {
    let mut path = Vec::with_capacity(tree.len());
    index >>= 1;
    for level in tree {
        let mut left = index;
        let mut right = index ^ 1;
        if right < left {
            core::mem::swap(&mut left, &mut right);
        }
        if level.len() == 1 {
            break;
        }
        path.push((level[left].clone(), level[right].clone()));
        index >>= 1;
    }
    path
}

fn authenticate_merkle_path<F, H>(
    hash_param: &H::Parameters,
    path: &[(H::Output, H::Output)],
    leaves: (F, F),
    mut index: usize,
    root: &H::Output,
) -> bool
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: AsRef<[u8]> + Clone + Default + From<Vec<u8>> + PartialEq,
    Vec<F>: Borrow<H::Input>,
{
    if path.is_empty() {
        return false;
    }

    let leaf_hash = match H::evaluate(hash_param, vec![leaves.0, leaves.1]) {
        Ok(hash) => hash,
        Err(_) => return false,
    };
    let expected = if (index >> 1) & 1 == 0 {
        &path[0].0
    } else {
        &path[0].1
    };
    if &leaf_hash != expected {
        return false;
    }
    if path.len() == 1 {
        return &leaf_hash == root;
    }

    let mut current = leaf_hash;
    index >>= 1;
    for level in 0..path.len().saturating_sub(1) {
        current = hash_outputs::<H>(&path[level].0, &path[level].1);
        let expected = if (index >> 1) & 1 == 0 {
            &path[level + 1].0
        } else {
            &path[level + 1].1
        };
        if &current != expected {
            return false;
        }
        index >>= 1;
    }

    if let Some((left, right)) = path.last() {
        current = hash_outputs::<H>(left, right);
    }
    &current == root
}

#[cfg(feature = "std")]
struct Probe {
    section: &'static str,
    mark: Option<std::time::Instant>,
}
#[cfg(feature = "std")]
impl Probe {
    fn new(section: &'static str) -> Self {
        Self {
            section,
            mark: (QUASAR && std::env::var("QUASAR_TIMING").as_deref() == Ok("1"))
                .then(std::time::Instant::now),
        }
    }
    fn lap(&mut self, stage: &'static str) {
        if let Some(t) = self.mark {
            eprintln!(
                "[quasar] section={} stage={} seconds={:.9}",
                self.section,
                stage,
                t.elapsed().as_secs_f64()
            );
            self.mark = Some(std::time::Instant::now());
        }
    }
}

#[cfg(not(feature = "std"))]
struct Probe;
#[cfg(not(feature = "std"))]
impl Probe {
    fn new(_: &'static str) -> Self {
        Self
    }
    fn lap(&mut self, _: &'static str) {}
}
