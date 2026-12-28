//! Quasar PCS built from a systematic quasi-abelian code and BaseFold.
//!
//! This module follows Algorithms 1--3 of the Quasar paper. The committed
//! polynomial is arranged as an `N_1 x N_2` row-major matrix, every row is
//! encoded by the same QA code, and a Merkle tree commits to the encoded
//! columns. Evaluation uses the paper's selector checks, the two-layer
//! WHT/pointwise-product reduction, and one batched BaseFold opening of a
//! virtual linear combination.

use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, Path, TwoToOneParam},
    sponge::{Absorb, CryptographicSponge, FieldElementSize},
};
use ark_ff::{PrimeField, UniformRand};
use ark_poly::DenseMultilinearExtension;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::{borrow::Borrow, format, marker::PhantomData, rand::RngCore, vec, vec::Vec};
use digest::Digest;
use fsproof::Blake3Digest;
type Transcript<F> = fsproof::FiatShamir<F, Blake3Digest>;
use poly_commit::{
    linear_codes::quasar::{
        BasefoldCommitment, BasefoldCommitmentState, BasefoldPCS, BasefoldParams, BasefoldProof,
    },
    Error, LabeledCommitment, PolynomialCommitment,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    pc::create_merkle_tree,
    qafold::{wht_in_place, QaCode, QaDistanceBound},
    utils::SelectMat,
};

type QuasarBasefoldPCS<F, H> = BasefoldPCS<F, DenseMultilinearExtension<F>, H>;

/// Fixed shape and soundness choices for one Quasar instance.
#[derive(Clone, Debug)]
pub struct QuasarConfig {
    /// Number of field elements in the committed polynomial.
    pub witness_len: usize,
    /// Number of short rows in the outer QA matrix.
    pub n_rows: usize,
    /// QA inverse rate.
    pub qa_index: usize,
    /// Target online soundness in bits.
    pub security_bits: usize,
    /// Number of BaseFold query repetitions.
    pub basefold_queries: usize,
}

impl QuasarConfig {
    /// Builds and validates one power-of-two Quasar shape.
    pub fn new(
        witness_len: usize,
        n_rows: usize,
        qa_index: usize,
        security_bits: usize,
        basefold_queries: usize,
    ) -> Result<Self, Error> {
        if witness_len == 0
            || !witness_len.is_power_of_two()
            || n_rows == 0
            || !n_rows.is_power_of_two()
            || witness_len % n_rows != 0
            || qa_index <= 1
            || !qa_index.is_power_of_two()
            || security_bits == 0
            || basefold_queries == 0
        {
            return Err(Error::InvalidParameters(
                "invalid Quasar shape or soundness parameter".into(),
            ));
        }
        let n_cols = witness_len / n_rows;
        if n_cols == 0 || !n_cols.is_power_of_two() {
            return Err(Error::InvalidParameters(
                "Quasar row length must be a non-zero power of two".into(),
            ));
        }
        Ok(Self {
            witness_len,
            n_rows,
            qa_index,
            security_bits,
            basefold_queries,
        })
    }

    /// Returns the QA message length `N_2`.
    pub fn n_cols(&self) -> usize {
        self.witness_len / self.n_rows
    }
}

/// Prover parameters containing the sampled QA encoder.
pub struct QuasarProverParameters<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Public verifier parameters embedded for shared metadata.
    pub verifier: QuasarVerifierParameters<F, H>,
    /// Systematic QA code used for every matrix row.
    pub code: QaCode<F>,
}

/// Succinct verifier parameters for Quasar.
pub struct QuasarVerifierParameters<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Original polynomial length.
    pub witness_len: usize,
    /// Outer committed-column height `N_1`.
    pub n_rows: usize,
    /// QA message and BaseFold polynomial length `N_2`.
    pub n_cols: usize,
    /// QA inverse rate `c`.
    pub qa_index: usize,
    /// Number of sampled QA columns.
    pub num_queries: usize,
    /// Finite-length QA distance bound used for query selection.
    pub distance_bound: QaDistanceBound,
    /// BaseFold parameters for all length-`N_2` commitments.
    pub basefold: BasefoldParams<F, H>,
    /// Setup commitments to the scaled QA spectra `2^-n a'_i`, `i >= 2`.
    pub alpha_commitments: Vec<BasefoldCommitment<F, H>>,
}

impl<F, H> Clone for QuasarVerifierParameters<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Parameters: Clone + CanonicalSerialize + CanonicalDeserialize,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    fn clone(&self) -> Self {
        Self {
            witness_len: self.witness_len,
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            qa_index: self.qa_index,
            num_queries: self.num_queries,
            distance_bound: self.distance_bound,
            basefold: self.basefold.clone(),
            alpha_commitments: self.alpha_commitments.clone(),
        }
    }
}

/// Prover-only BaseFold states for the setup-committed QA spectra.
pub struct QuasarSetupCache<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    alpha_states: Vec<BasefoldCommitmentState<F, H>>,
}

/// Merkle commitment to the outer QA-encoded matrix.
#[derive(Clone, Debug)]
pub struct QuasarCommitment<C: Config> {
    /// Root of the column Merkle tree.
    pub root: C::InnerDigest,
    /// Number of unencoded matrix rows.
    pub n_rows: usize,
    /// Number of unencoded matrix columns.
    pub n_cols: usize,
    /// Number of encoded QA columns.
    pub encoded_cols: usize,
}

/// Prover state retained after the outer QA commitment.
pub struct QuasarCommitmentState<F: PrimeField, C: Config> {
    encoded_rows: Vec<Vec<F>>,
    tree: MerkleTree<C>,
}

pub mod m127;
#[cfg(all(feature = "parallel", target_arch = "x86_64"))]
mod packed;

/// Both stores expose the same ordered columns, projections and Merkle paths.
pub trait ColumnStore<F: PrimeField, C: Config> {
    fn rows(&self) -> usize;
    fn projected_word(
        &self,
        code: &QaCode<F>,
        message: &[F],
    ) -> Result<(Vec<Vec<F>>, Vec<F>), Error> {
        let encoded = code.encode(message)?;
        let mut spectrum = message.to_vec();
        wht_in_place(&mut spectrum)?;
        Ok((
            encoded
                .chunks_exact(message.len())
                .map(|b| b.to_vec())
                .collect(),
            spectrum,
        ))
    }
    fn projections(&self, n: usize, r: &[F], z: &[F]) -> Result<(Vec<F>, Vec<F>), Error>;
    fn column(&self, index: usize) -> Result<(Vec<F>, Path<C>), Error>;
}

impl<F: PrimeField + Send + Sync, C: Config> ColumnStore<F, C> for QuasarCommitmentState<F, C> {
    fn rows(&self) -> usize {
        self.encoded_rows.len()
    }
    fn projections(&self, n: usize, r: &[F], z: &[F]) -> Result<(Vec<F>, Vec<F>), Error> {
        project_systematic_rows(&self.encoded_rows, n, r, z)
    }
    fn column(&self, index: usize) -> Result<(Vec<F>, Path<C>), Error> {
        let values = self.encoded_rows.iter().map(|row| row[index]).collect();
        let proof = self
            .tree
            .generate_proof(index)
            .map_err(|_| Error::TranscriptError)?;
        Ok((values, proof))
    }
}

/// One authenticated column from the outer QA commitment.
#[derive(Clone, Debug)]
pub struct QuasarColumnQuery<F: PrimeField, C: Config> {
    /// Full encoded column of height `N_1`.
    pub column: Vec<F>,
    /// Authentication path to the outer commitment root.
    pub path: Path<C>,
}

/// Two sumchecks executed in parallel with shared verifier challenges.
#[derive(Clone, Debug)]
pub struct ParallelSumcheckProof<F: PrimeField> {
    /// Round polynomials for the proximity branch.
    pub first_rounds: Vec<Vec<F>>,
    /// Round polynomials for the evaluation branch.
    pub second_rounds: Vec<Vec<F>>,
}

/// One sampled BaseFold leaf used to bind a virtual linear combination.
#[derive(Clone, Debug)]
pub struct QuasarBatchRowQuery<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Pair opened from the virtual BaseFold commitment.
    pub virtual_pair: (F, F),
    /// Merkle path for the virtual pair.
    pub virtual_path: Vec<(H::Output, H::Output)>,
    /// Corresponding pairs from all source commitments.
    pub source_pairs: Vec<(F, F)>,
    /// Merkle paths for all source pairs.
    pub source_paths: Vec<Vec<(H::Output, H::Output)>>,
}

/// One batched multipoint BaseFold opening.
#[derive(Clone, Debug)]
pub struct QuasarBatchOpening<F, H>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// Sumcheck reducing all requested points to one common point.
    pub sumcheck_rounds: Vec<Vec<F>>,
    /// Evaluations of every source polynomial at the common point.
    pub terminal_evals: Vec<F>,
    /// Commitment to the random virtual linear combination.
    pub virtual_commitment: BasefoldCommitment<F, H>,
    /// Sampled rows binding the virtual commitment to all source roots.
    pub row_queries: Vec<QuasarBatchRowQuery<F, H>>,
    /// Single BaseFold proof for the virtual polynomial.
    pub basefold_proof: BasefoldProof<F, H>,
}

/// Complete Quasar evaluation proof.
#[derive(Clone, Debug)]
pub struct QuasarProof<F, C, H>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    /// BaseFold commitments to the blocks of `u = QA.Enc(r^T M)`.
    pub u_commitments: Vec<BasefoldCommitment<F, H>>,
    /// BaseFold commitments to the blocks of `q = QA.Enc(z_L^T M)`.
    pub q_commitments: Vec<BasefoldCommitment<F, H>>,
    /// Authenticated columns sampled from the outer QA commitment.
    pub column_queries: Vec<QuasarColumnQuery<F, C>>,
    /// Parallel selector sumchecks for `u` and `q`.
    pub selector_sumcheck: ParallelSumcheckProof<F>,
    /// Evaluations of all `u` blocks at the selector terminal point.
    pub u_at_selector: Vec<F>,
    /// Evaluations of all `q` blocks at the selector terminal point.
    pub q_at_selector: Vec<F>,
    /// Evaluations of all `u` blocks at the encoding-check point `gamma`.
    pub u_at_gamma: Vec<F>,
    /// Evaluations of all `q` blocks at the encoding-check point `gamma`.
    pub q_at_gamma: Vec<F>,
    /// First WHT/pointwise-product sumcheck layer.
    pub encoding_sumcheck: ParallelSumcheckProof<F>,
    /// Claimed evaluations of setup-committed QA spectra at `e_2`.
    pub alpha_at_e2: Vec<F>,
    /// Second WHT sumcheck layer.
    pub input_sumcheck: ParallelSumcheckProof<F>,
    /// Evaluation of the systematic `u_1` block at `e_3`.
    pub u1_at_e3: F,
    /// Evaluation of the systematic `q_1` block at `e_3`.
    pub q1_at_e3: F,
    /// Final batched BaseFold opening for every claimed block evaluation.
    pub batch_opening: QuasarBatchOpening<F, H>,
}

/// Quasar polynomial-commitment facade.
pub struct QuasarPC<F: PrimeField, C: Config, H: CRHScheme> {
    config: QuasarConfig,
    _marker: PhantomData<(F, C, H)>,
}

#[derive(Clone)]
struct BatchClaim<F: PrimeField> {
    polynomial: usize,
    point: Vec<F>,
    value: F,
}

impl<F, C, H> QuasarPC<F, C, H>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq + Send + Sync,
    C::InnerDigest: CanonicalSerialize + Clone + PartialEq + Send + Sync,
    LeafParam<C>: Default,
    TwoToOneParam<C>: Default,
    H: CRHScheme + Sync + 'static,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
    H::Output: AsRef<[u8]>
        + Clone
        + Default
        + From<Vec<u8>>
        + Into<C::Leaf>
        + core::fmt::Debug
        + PartialEq
        + CanonicalSerialize
        + CanonicalDeserialize
        + Send
        + Sync,
    Vec<F>: Borrow<H::Input>,
{
    /// Creates a Quasar PCS for one fixed witness shape.
    pub fn new(config: QuasarConfig) -> Self {
        Self {
            config,
            _marker: PhantomData,
        }
    }

    /// Samples the QA code and commits the public QA spectra with BaseFold.
    pub fn setup<R: RngCore>(
        &self,
        rng: &mut R,
    ) -> Result<
        (
            QuasarProverParameters<F, H>,
            QuasarVerifierParameters<F, H>,
            QuasarSetupCache<F, H>,
        ),
        Error,
    > {
        let n_cols = self.config.n_cols();
        let code = QaCode::sample_systematic(n_cols, self.config.qa_index, rng)?;
        let distance_security = self.config.security_bits.saturating_add(3);
        let distance_bound = code.distance_bound(distance_security)?;
        let num_queries = quasar_query_count(
            distance_security,
            distance_bound.relative_distance,
            code.codeword_len()?,
        )?;
        let num_vars = n_cols.ilog2() as usize;
        let mut basefold = QuasarBasefoldPCS::<F, H>::deterministic_setup(num_vars, num_vars)?;
        basefold.num_verifier_queries = self.config.basefold_queries;

        let mut alpha_commitments = Vec::with_capacity(self.config.qa_index - 1);
        let mut alpha_states = Vec::with_capacity(self.config.qa_index - 1);
        for (index, alpha) in code.fixed_h().data.iter().enumerate().skip(1) {
            let (commitment, state) = QuasarBasefoldPCS::<F, H>::commit_evaluation_vec(
                &basefold,
                format!("quasar_alpha_{index}"),
                alpha.clone(),
                num_vars,
            )?;
            alpha_commitments.push(commitment.commitment().clone());
            alpha_states.push(state);
        }

        let verifier = QuasarVerifierParameters {
            witness_len: self.config.witness_len,
            n_rows: self.config.n_rows,
            n_cols,
            qa_index: self.config.qa_index,
            num_queries,
            distance_bound,
            basefold,
            alpha_commitments,
        };
        let prover = QuasarProverParameters {
            verifier: verifier.clone(),
            code,
        };
        Ok((prover, verifier, QuasarSetupCache { alpha_states }))
    }

    /// Encodes every matrix row with QA and commits to the encoded columns.
    pub fn commit_owned(
        &self,
        pp: &QuasarProverParameters<F, H>,
        witness: Vec<F>,
    ) -> Result<(QuasarCommitment<C>, QuasarCommitmentState<F, C>), Error> {
        validate_parameters(&self.config, &pp.verifier)?;
        if witness.len() != pp.verifier.witness_len {
            return Err(Error::IncorrectInputLength(
                "Quasar witness length does not match setup".into(),
            ));
        }

        let mut clock = Probe::new("outer");
        let encode_row = |row: &[F]| -> Result<Vec<F>, Error> {
            let mut encoded = vec![F::zero(); pp.code.codeword_len()?];
            encoded[..row.len()].copy_from_slice(row);
            pp.code.encode_in_place_serial(&mut encoded)?;
            Ok(encoded)
        };
        #[cfg(feature = "parallel")]
        let encoded_rows = witness
            .par_chunks_exact(pp.verifier.n_cols)
            .map(encode_row)
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let encoded_rows = witness
            .chunks_exact(pp.verifier.n_cols)
            .map(encode_row)
            .collect::<Result<Vec<_>, _>>()?;
        clock.lap("encode");
        drop(witness);

        clock.lap("input_drop");
        let encoded_cols = pp.code.codeword_len()?;
        if encoded_rows.len() != pp.verifier.n_rows
            || encoded_rows.iter().any(|row| row.len() != encoded_cols)
        {
            return Err(Error::EncodingError);
        }
        let hash_param = H::Parameters::default();
        #[cfg(feature = "parallel")]
        let leaves = (0..encoded_cols)
            .into_par_iter()
            .map(|column| {
                H::evaluate(
                    &hash_param,
                    encoded_rows
                        .iter()
                        .map(|row| row[column])
                        .collect::<Vec<_>>(),
                )
                .map(Into::into)
                .map_err(|_| Error::HashingError)
            })
            .collect::<Result<Vec<C::Leaf>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let leaves = (0..encoded_cols)
            .map(|column| {
                H::evaluate(
                    &hash_param,
                    encoded_rows
                        .iter()
                        .map(|row| row[column])
                        .collect::<Vec<_>>(),
                )
                .map(Into::into)
                .map_err(|_| Error::HashingError)
            })
            .collect::<Result<Vec<C::Leaf>, _>>()?;
        clock.lap("leaf_hash");
        let tree = create_merkle_tree::<C>(
            leaves,
            &LeafParam::<C>::default(),
            &TwoToOneParam::<C>::default(),
        )?;
        clock.lap("upper_tree");
        let commitment = QuasarCommitment {
            root: tree.root(),
            n_rows: pp.verifier.n_rows,
            n_cols: pp.verifier.n_cols,
            encoded_cols,
        };
        Ok((commitment, QuasarCommitmentState { encoded_rows, tree }))
    }

    /// Proves one multilinear evaluation using Quasar's two code-switching branches.
    pub fn open(
        &self,
        pp: &QuasarProverParameters<F, H>,
        setup: &QuasarSetupCache<F, H>,
        commitment: &QuasarCommitment<C>,
        point: &[F],
        claimed_value: F,
        state: impl ColumnStore<F, C>,
    ) -> Result<QuasarProof<F, C, H>, Error> {
        let mut clock = Probe::new("opening");
        validate_parameters(&self.config, &pp.verifier)?;
        validate_commitment(&pp.verifier, commitment)?;
        if point.len() != pp.verifier.witness_len.ilog2() as usize
            || setup.alpha_states.len() != pp.verifier.qa_index - 1
            || state.rows() != pp.verifier.n_rows
        {
            return Err(Error::InvalidNumberOfVariables);
        }

        let row_log = pp.verifier.n_rows.ilog2() as usize;
        let col_log = pp.verifier.n_cols.ilog2() as usize;
        let (row_point, col_point) = point.split_at(row_log);
        if col_point.len() != col_log {
            return Err(Error::InvalidNumberOfVariables);
        }

        let mut transcript =
            quasar_transcript::<F, C, H>(&pp.verifier, commitment, point, claimed_value)?;
        let row_challenge = (0..pp.verifier.n_rows)
            .map(|_| transcript.gen_challenge())
            .collect::<Vec<_>>();
        let row_weights = equality_weights(row_point);
        let (v, p) = state.projections(pp.verifier.n_cols, &row_challenge, &row_weights)?;
        clock.lap("project");
        if evaluate_mle(&p, col_point)? != claimed_value {
            return Err(Error::InvalidCommitment);
        }

        clock.lap("check_value");
        let (u, v_prime) = state.projected_word(&pp.code, &v)?;
        let (q, p_prime) = state.projected_word(&pp.code, &p)?;
        clock.lap("encode_vp");
        let (u_commitments, u_states) =
            commit_qa_blocks::<F, H>(&pp.verifier.basefold, u, pp.verifier.n_cols, "quasar_u")?;
        let (q_commitments, q_states) =
            commit_qa_blocks::<F, H>(&pp.verifier.basefold, q, pp.verifier.n_cols, "quasar_q")?;
        clock.lap("blocks");
        absorb_basefold_commitments(&mut transcript, &u_commitments)?;
        absorb_basefold_commitments(&mut transcript, &q_commitments)?;

        let selection_seed = transcript.gen_challenge();
        let selection = SelectMat::<F>::sample_quasar(
            pp.verifier.num_queries.min(commitment.encoded_cols),
            commitment.encoded_cols,
            selection_seed,
        );
        let column_queries = selection
            .selected_indices
            .iter()
            .map(|column| {
                let (values, path) = state.column(*column)?;
                absorb_outer_query(&mut transcript, &values, &path)?;
                Ok(QuasarColumnQuery {
                    column: values,
                    path,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        drop(state);
        let tau = transcript.gen_challenge();
        let (selector_values, selector_rhs_u, selector_rhs_q) = selector_statement(
            true,
            commitment.encoded_cols,
            &selection.selected_indices,
            tau,
            &column_queries,
            &row_challenge,
            &row_weights,
        )?;
        clock.lap("queries");
        let u_concat = concatenate_bh_evals(&u_states);
        let q_concat = concatenate_bh_evals(&q_states);
        let (selector_sumcheck, selector_point, selector_terminal) = prove_parallel_shared_left(
            selector_rhs_u,
            selector_rhs_q,
            selector_values,
            u_concat,
            q_concat,
            &mut transcript,
        )?;
        clock.lap("selector");
        let (selector_inner, selector_block) = selector_point.split_at(col_log);
        let u_at_selector = evaluate_states(&u_states, selector_inner)?;
        let q_at_selector = evaluate_states(&q_states, selector_inner)?;
        absorb_fields(&mut transcript, &u_at_selector);
        absorb_fields(&mut transcript, &q_at_selector);
        let selector_eval =
            sparse_selector_eval(&selector_point, &selection.selected_indices, tau)?;
        let u_selector_eval = combine_block_evals(&u_at_selector, selector_block)?;
        let q_selector_eval = combine_block_evals(&q_at_selector, selector_block)?;
        if selector_terminal.0 != selector_eval * u_selector_eval
            || selector_terminal.1 != selector_eval * q_selector_eval
        {
            return Err(Error::InvalidCommitment);
        }

        let gamma = (0..col_log)
            .map(|_| transcript.gen_challenge())
            .collect::<Vec<_>>();
        let alpha = transcript.gen_challenge();
        let u_at_gamma = evaluate_states(&u_states, &gamma)?;
        let q_at_gamma = evaluate_states(&q_states, &gamma)?;
        absorb_fields(&mut transcript, &u_at_gamma);
        absorb_fields(&mut transcript, &q_at_gamma);
        clock.lap("mle_8");
        let alpha_powers = powers(alpha, pp.verifier.qa_index - 1);
        let encoding_claim_u = inner_product(&alpha_powers, &u_at_gamma[1..])?;
        let encoding_claim_q = inner_product(&alpha_powers, &q_at_gamma[1..])?;
        let alpha_combination = combine_alpha_columns(pp, &alpha_powers)?;
        let h_gamma = wht_kernel_table(&gamma)?;
        clock.lap("wht_tables");
        let (encoding_sumcheck, e2, encoding_terminal) = prove_parallel_shared_two(
            encoding_claim_u,
            encoding_claim_q,
            h_gamma,
            alpha_combination,
            v_prime,
            p_prime,
            &mut transcript,
        )?;
        clock.lap("encoding_sumcheck");
        let alpha_at_e2 = setup
            .alpha_states
            .iter()
            .map(|state| evaluate_mle(&state.bh_evals, &e2))
            .collect::<Result<Vec<_>, _>>()?;
        absorb_fields(&mut transcript, &alpha_at_e2);
        let alpha_e2 = inner_product(&alpha_powers, &alpha_at_e2)?;
        let kappa = wht_kernel_eval(&gamma, &e2)? * alpha_e2;
        let mut h_e2 = wht_kernel_table(&e2)?;
        #[cfg(feature = "parallel")]
        h_e2.par_iter_mut().for_each(|value| *value *= kappa);
        #[cfg(not(feature = "parallel"))]
        h_e2.iter_mut().for_each(|value| *value *= kappa);
        clock.lap("kernel_e2");
        let (input_sumcheck, e3, input_terminal) = prove_parallel_shared_left(
            encoding_terminal.0,
            encoding_terminal.1,
            h_e2,
            v,
            p,
            &mut transcript,
        )?;
        clock.lap("input_sumcheck");
        let u1_at_e3 = evaluate_mle(&u_states[0].bh_evals, &e3)?;
        let q1_at_e3 = evaluate_mle(&q_states[0].bh_evals, &e3)?;
        transcript.push(u1_at_e3);
        transcript.push(q1_at_e3);
        let h_terminal = kappa * wht_kernel_eval(&e2, &e3)?;
        if input_terminal.0 != h_terminal * u1_at_e3 || input_terminal.1 != h_terminal * q1_at_e3 {
            return Err(Error::InvalidCommitment);
        }

        let claims = build_batch_claims(
            pp.verifier.qa_index,
            selector_inner,
            &u_at_selector,
            &q_at_selector,
            &gamma,
            &u_at_gamma,
            &q_at_gamma,
            &e2,
            &alpha_at_e2,
            &e3,
            u1_at_e3,
            q1_at_e3,
            col_point,
            claimed_value,
        )?;
        let source_commitments = collect_source_commitments(
            &u_commitments,
            &q_commitments,
            &pp.verifier.alpha_commitments,
        );
        let source_states = collect_source_states(&u_states, &q_states, &setup.alpha_states);
        clock.lap("claims");
        let batch_opening = prove_basefold_batch(
            &pp.verifier.basefold,
            &source_commitments,
            &source_states,
            &claims,
            &mut transcript,
        )?;

        clock.lap("batch");
        Ok(QuasarProof {
            u_commitments,
            q_commitments,
            column_queries,
            selector_sumcheck,
            u_at_selector,
            q_at_selector,
            u_at_gamma,
            q_at_gamma,
            encoding_sumcheck,
            alpha_at_e2,
            input_sumcheck,
            u1_at_e3,
            q1_at_e3,
            batch_opening,
        })
    }

    /// Verifies a complete Quasar evaluation proof without witness data.
    pub fn verify(
        &self,
        vk: &QuasarVerifierParameters<F, H>,
        commitment: &QuasarCommitment<C>,
        point: &[F],
        claimed_value: F,
        proof: &QuasarProof<F, C, H>,
    ) -> Result<bool, Error> {
        if validate_parameters(&self.config, vk).is_err()
            || validate_commitment(vk, commitment).is_err()
            || point.len() != vk.witness_len.ilog2() as usize
            || proof.u_commitments.len() != vk.qa_index
            || proof.q_commitments.len() != vk.qa_index
            || proof.alpha_at_e2.len() != vk.qa_index - 1
        {
            return Ok(false);
        }
        let row_log = vk.n_rows.ilog2() as usize;
        let col_log = vk.n_cols.ilog2() as usize;
        let (row_point, col_point) = point.split_at(row_log);
        if col_point.len() != col_log {
            return Ok(false);
        }

        let mut transcript = quasar_transcript::<F, C, H>(vk, commitment, point, claimed_value)?;
        let row_challenge = (0..vk.n_rows)
            .map(|_| transcript.gen_challenge())
            .collect::<Vec<_>>();
        let row_weights = equality_weights(row_point);
        absorb_basefold_commitments(&mut transcript, &proof.u_commitments)?;
        absorb_basefold_commitments(&mut transcript, &proof.q_commitments)?;
        let selection_seed = transcript.gen_challenge();
        let selection = SelectMat::<F>::sample_quasar(
            vk.num_queries.min(commitment.encoded_cols),
            commitment.encoded_cols,
            selection_seed,
        );
        if proof.column_queries.len() != selection.selected_indices.len() {
            return Ok(false);
        }
        let expected_column = vk.n_rows;
        #[cfg(feature = "parallel")]
        let jobs = selection
            .selected_indices
            .par_iter()
            .zip(proof.column_queries.par_iter());
        #[cfg(not(feature = "parallel"))]
        let jobs = selection
            .selected_indices
            .iter()
            .zip(proof.column_queries.iter());
        let valid = jobs
            .map(|(index, query)| -> Result<bool, Error> {
                if query.column.len() != expected_column || query.path.leaf_index != *index {
                    return Ok(false);
                }
                let leaf = H::evaluate(&H::Parameters::default(), query.column.clone())
                    .map_err(|_| Error::HashingError)?
                    .into();
                if !query
                    .path
                    .verify(
                        &LeafParam::<C>::default(),
                        &TwoToOneParam::<C>::default(),
                        &commitment.root,
                        leaf,
                    )
                    .map_err(|_| Error::InvalidCommitment)?
                {
                    return Ok(false);
                }
                Ok(true)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !valid.into_iter().all(|x| x) {
            return Ok(false);
        }
        for query in &proof.column_queries {
            absorb_outer_query(&mut transcript, &query.column, &query.path)?;
        }
        let tau = transcript.gen_challenge();
        let (_, selector_rhs_u, selector_rhs_q) = selector_statement(
            false,
            commitment.encoded_cols,
            &selection.selected_indices,
            tau,
            &proof.column_queries,
            &row_challenge,
            &row_weights,
        )?;
        let (selector_terminal, selector_point) = verify_parallel_sumcheck(
            selector_rhs_u,
            selector_rhs_q,
            &proof.selector_sumcheck,
            2,
            commitment.encoded_cols.ilog2() as usize,
            &mut transcript,
        )?;
        let (selector_inner, selector_block) = selector_point.split_at(col_log);
        if proof.u_at_selector.len() != vk.qa_index || proof.q_at_selector.len() != vk.qa_index {
            return Ok(false);
        }
        absorb_fields(&mut transcript, &proof.u_at_selector);
        absorb_fields(&mut transcript, &proof.q_at_selector);
        let selector_eval =
            sparse_selector_eval(&selector_point, &selection.selected_indices, tau)?;
        let u_selector_eval = combine_block_evals(&proof.u_at_selector, selector_block)?;
        let q_selector_eval = combine_block_evals(&proof.q_at_selector, selector_block)?;
        if selector_terminal.0 != selector_eval * u_selector_eval
            || selector_terminal.1 != selector_eval * q_selector_eval
        {
            return Ok(false);
        }

        let gamma = (0..col_log)
            .map(|_| transcript.gen_challenge())
            .collect::<Vec<_>>();
        let alpha = transcript.gen_challenge();
        if proof.u_at_gamma.len() != vk.qa_index || proof.q_at_gamma.len() != vk.qa_index {
            return Ok(false);
        }
        absorb_fields(&mut transcript, &proof.u_at_gamma);
        absorb_fields(&mut transcript, &proof.q_at_gamma);
        let alpha_powers = powers(alpha, vk.qa_index - 1);
        let encoding_claim_u = inner_product(&alpha_powers, &proof.u_at_gamma[1..])?;
        let encoding_claim_q = inner_product(&alpha_powers, &proof.q_at_gamma[1..])?;
        let (encoding_terminal, e2) = verify_parallel_sumcheck(
            encoding_claim_u,
            encoding_claim_q,
            &proof.encoding_sumcheck,
            3,
            col_log,
            &mut transcript,
        )?;
        absorb_fields(&mut transcript, &proof.alpha_at_e2);
        let alpha_e2 = inner_product(&alpha_powers, &proof.alpha_at_e2)?;
        let kappa = wht_kernel_eval(&gamma, &e2)? * alpha_e2;
        let (input_terminal, e3) = verify_parallel_sumcheck(
            encoding_terminal.0,
            encoding_terminal.1,
            &proof.input_sumcheck,
            2,
            col_log,
            &mut transcript,
        )?;
        transcript.push(proof.u1_at_e3);
        transcript.push(proof.q1_at_e3);
        let h_terminal = kappa * wht_kernel_eval(&e2, &e3)?;
        if input_terminal.0 != h_terminal * proof.u1_at_e3
            || input_terminal.1 != h_terminal * proof.q1_at_e3
        {
            return Ok(false);
        }

        let claims = build_batch_claims(
            vk.qa_index,
            selector_inner,
            &proof.u_at_selector,
            &proof.q_at_selector,
            &gamma,
            &proof.u_at_gamma,
            &proof.q_at_gamma,
            &e2,
            &proof.alpha_at_e2,
            &e3,
            proof.u1_at_e3,
            proof.q1_at_e3,
            col_point,
            claimed_value,
        )?;
        let source_commitments = collect_source_commitments(
            &proof.u_commitments,
            &proof.q_commitments,
            &vk.alpha_commitments,
        );
        verify_basefold_batch(
            &vk.basefold,
            &source_commitments,
            &claims,
            &proof.batch_opening,
            &mut transcript,
        )
    }
}

/// Computes the paper's `delta_QA / 3` proximity query count.
fn quasar_query_count(
    security_bits: usize,
    relative_distance: f64,
    available_columns: usize,
) -> Result<usize, Error> {
    if security_bits == 0
        || available_columns == 0
        || !relative_distance.is_finite()
        || !(0.0..1.0).contains(&relative_distance)
    {
        return Err(Error::InvalidParameters(
            "invalid Quasar distance parameters".into(),
        ));
    }
    let denominator = -(1.0 - relative_distance / 3.0).log2();
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(Error::InvalidParameters(
            "invalid Quasar sampling denominator".into(),
        ));
    }
    Ok(((security_bits as f64 / denominator).ceil() as usize).min(available_columns))
}

/// Checks that the local facade and public parameters describe the same shape.
fn validate_parameters<F, H>(
    config: &QuasarConfig,
    vk: &QuasarVerifierParameters<F, H>,
) -> Result<(), Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    if config.witness_len != vk.witness_len
        || config.n_rows != vk.n_rows
        || config.n_cols() != vk.n_cols
        || config.qa_index != vk.qa_index
        || config.basefold_queries != vk.basefold.num_verifier_queries
        || vk.alpha_commitments.len() != vk.qa_index - 1
    {
        return Err(Error::InvalidParameters(
            "Quasar parameter shape mismatch".into(),
        ));
    }
    Ok(())
}

/// Checks the public dimensions of an outer Quasar commitment.
fn validate_commitment<F, C, H>(
    vk: &QuasarVerifierParameters<F, H>,
    commitment: &QuasarCommitment<C>,
) -> Result<(), Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    if commitment.n_rows != vk.n_rows
        || commitment.n_cols != vk.n_cols
        || commitment.encoded_cols != vk.qa_index * vk.n_cols
    {
        return Err(Error::InvalidCommitment);
    }
    Ok(())
}

/// Initializes and domain-separates the Quasar Fiat--Shamir transcript.
fn quasar_transcript<F, C, H>(
    vk: &QuasarVerifierParameters<F, H>,
    commitment: &QuasarCommitment<C>,
    point: &[F],
    claimed_value: F,
) -> Result<Transcript<F>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
    C: Config,
    C::InnerDigest: CanonicalSerialize,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    let mut transcript =
        Transcript::new_with_state(F::zero(), F::zero()).map_err(|_| Error::TranscriptError)?;
    transcript.push(F::from_le_bytes_mod_order(b"quasar-b3-v1"));
    absorb_serialized(&mut transcript, &commitment.root)?;
    for alpha in &vk.alpha_commitments {
        absorb_serialized(&mut transcript, alpha)?;
    }
    absorb_fields(&mut transcript, point);
    transcript.push(claimed_value);
    Ok(transcript)
}

/// Hashes and absorbs a serialized object without truncating its digest.
fn absorb_serialized<F, T>(transcript: &mut Transcript<F>, item: &T) -> Result<(), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
    T: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::TranscriptError)?;
    let digest = Blake3Digest::digest(&bytes);
    let chunk_len = ((F::MODULUS_BIT_SIZE as usize).saturating_sub(1) / 8).max(1);
    transcript.push(F::from(bytes.len() as u64));
    for chunk in digest.chunks(chunk_len) {
        transcript.push(F::from_le_bytes_mod_order(chunk));
    }
    Ok(())
}

/// Absorbs a field slice as explicit prover responses.
fn absorb_fields<F>(transcript: &mut Transcript<F>, values: &[F])
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    values.iter().for_each(|value| transcript.push(*value));
}

/// Absorbs BaseFold commitments before deriving later challenges.
fn absorb_basefold_commitments<F, H>(
    transcript: &mut Transcript<F>,
    commitments: &[BasefoldCommitment<F, H>],
) -> Result<(), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    for commitment in commitments {
        absorb_serialized(transcript, commitment)?;
    }
    Ok(())
}

/// Absorbs one authenticated outer column before the selector challenge.
fn absorb_outer_query<F, C>(
    transcript: &mut Transcript<F>,
    column: &[F],
    path: &Path<C>,
) -> Result<(), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
    C: Config,
    Path<C>: CanonicalSerialize,
{
    absorb_fields(transcript, column);
    absorb_serialized(transcript, path)?;
    Ok(())
}

/// Projects the systematic QA block with the random and evaluation row weights.
fn project_systematic_rows<F: PrimeField + Send + Sync>(
    encoded_rows: &[Vec<F>],
    n_cols: usize,
    random_weights: &[F],
    evaluation_weights: &[F],
) -> Result<(Vec<F>, Vec<F>), Error> {
    if encoded_rows.len() != random_weights.len()
        || encoded_rows.len() != evaluation_weights.len()
        || encoded_rows.iter().any(|row| row.len() < n_cols)
    {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    let projected = (0..n_cols)
        .into_par_iter()
        .map(|column| {
            encoded_rows
                .iter()
                .zip(random_weights.iter())
                .zip(evaluation_weights.iter())
                .fold((F::zero(), F::zero()), |(v, p), ((row, r), z)| {
                    (v + row[column] * r, p + row[column] * z)
                })
        })
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let projected = (0..n_cols)
        .map(|column| {
            encoded_rows
                .iter()
                .zip(random_weights.iter())
                .zip(evaluation_weights.iter())
                .fold((F::zero(), F::zero()), |(v, p), ((row, r), z)| {
                    (v + row[column] * r, p + row[column] * z)
                })
        })
        .collect::<Vec<_>>();
    Ok(projected.into_iter().unzip())
}

/// Commits every contiguous QA block as one BaseFold polynomial.
fn commit_qa_blocks<F, H>(
    basefold: &BasefoldParams<F, H>,
    split_blocks: Vec<Vec<F>>,
    block_len: usize,
    label: &str,
) -> Result<
    (
        Vec<BasefoldCommitment<F, H>>,
        Vec<BasefoldCommitmentState<F, H>>,
    ),
    Error,
>
where
    F: PrimeField + Absorb + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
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
    if block_len == 0
        || split_blocks.is_empty()
        || split_blocks.iter().any(|b| b.len() != block_len)
    {
        return Err(Error::EncodingError);
    }
    let blocks = split_blocks.len();
    let num_vars = block_len.ilog2() as usize;
    let mut commitments = Vec::with_capacity(blocks);
    let mut states = Vec::with_capacity(blocks);
    for (index, evaluations) in split_blocks.into_iter().enumerate() {
        let (commitment, state) = QuasarBasefoldPCS::<F, H>::commit_evaluation_vec(
            basefold,
            format!("{label}_{index}"),
            evaluations,
            num_vars,
        )?;
        commitments.push(commitment.commitment().clone());
        states.push(state);
    }
    Ok((commitments, states))
}

/// Concatenates the original BaseFold evaluation blocks in QA order.
fn concatenate_bh_evals<F, H>(states: &[BasefoldCommitmentState<F, H>]) -> Vec<F>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    #[cfg(feature = "parallel")]
    if states.len() == 2 {
        return states[0]
            .bh_evals
            .par_iter()
            .chain(states[1].bh_evals.par_iter())
            .copied()
            .collect();
    }
    let total = states.iter().map(|state| state.bh_evals.len()).sum();
    let mut result = Vec::with_capacity(total);
    for state in states {
        result.extend_from_slice(&state.bh_evals);
    }
    result
}

/// Evaluates all BaseFold source polynomials at one common point.
fn evaluate_states<F, H>(
    states: &[BasefoldCommitmentState<F, H>],
    point: &[F],
) -> Result<Vec<F>, Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    states
        .iter()
        .map(|state| evaluate_mle(&state.bh_evals, point))
        .collect()
}

/// Constructs the sparse selector and both sampled-column right-hand sides.
fn selector_statement<F, C>(
    materialize: bool,
    domain_len: usize,
    indices: &[usize],
    tau: F,
    queries: &[QuasarColumnQuery<F, C>],
    random_weights: &[F],
    evaluation_weights: &[F],
) -> Result<(Vec<F>, F, F), Error>
where
    F: PrimeField,
    C: Config,
{
    if domain_len == 0
        || !domain_len.is_power_of_two()
        || indices.len() != queries.len()
        || random_weights.len() != evaluation_weights.len()
    {
        return Err(Error::EncodingError);
    }
    // Only the prover needs the full selector for sumcheck. Both parties
    // still compute the sampled equations and validate every opening.
    let size = if materialize { domain_len } else { 0 };
    #[cfg(feature = "parallel")]
    let mut selector: Vec<F> = (0..size).into_par_iter().map(|_| F::zero()).collect();
    #[cfg(not(feature = "parallel"))]
    let mut selector = vec![F::zero(); size];
    let mut rhs_u = F::zero();
    let mut rhs_q = F::zero();
    let mut power = F::one();
    for (index, query) in indices.iter().zip(queries.iter()) {
        if *index >= domain_len || query.column.len() != random_weights.len() {
            return Err(Error::EncodingError);
        }
        if materialize {
            selector[*index] = power;
        }
        rhs_u += power * inner_product(random_weights, &query.column)?;
        rhs_q += power * inner_product(evaluation_weights, &query.column)?;
        power *= tau;
    }
    Ok((selector, rhs_u, rhs_q))
}

/// Evaluates the sparse selector MLE at a sumcheck terminal point.
fn sparse_selector_eval<F: PrimeField>(point: &[F], indices: &[usize], tau: F) -> Result<F, Error> {
    let domain_len = 1usize
        .checked_shl(point.len() as u32)
        .ok_or(Error::EncodingError)?;
    let mut result = F::zero();
    let mut power = F::one();
    for index in indices {
        if *index >= domain_len {
            return Err(Error::EncodingError);
        }
        result += power * equality_weight_at(point, *index);
        power *= tau;
    }
    Ok(result)
}

/// Combines block evaluations using the high-bit block coordinates.
fn combine_block_evals<F: PrimeField>(values: &[F], block_point: &[F]) -> Result<F, Error> {
    if values.len()
        != 1usize
            .checked_shl(block_point.len() as u32)
            .ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    inner_product(&equality_weights(block_point), values)
}

/// Forms the verifier-random linear combination of non-systematic QA spectra.
fn combine_alpha_columns<F, H>(
    pp: &QuasarProverParameters<F, H>,
    weights: &[F],
) -> Result<Vec<F>, Error>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    let columns = &pp.code.fixed_h().data[1..];
    if columns.len() != weights.len()
        || columns
            .iter()
            .any(|column| column.len() != pp.verifier.n_cols)
    {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    {
        return Ok((0..pp.verifier.n_cols)
            .into_par_iter()
            .map(|row| {
                columns
                    .iter()
                    .zip(weights.iter())
                    .map(|(column, weight)| column[row] * weight)
                    .sum()
            })
            .collect::<Vec<_>>());
    }
    #[cfg(not(feature = "parallel"))]
    Ok((0..pp.verifier.n_cols)
        .map(|row| {
            columns
                .iter()
                .zip(weights.iter())
                .map(|(column, weight)| column[row] * weight)
                .sum()
        })
        .collect())
}

/// Builds the Boolean table of `H_tilde(gamma, x)` for the WHT matrix.
fn wht_kernel_table<F: PrimeField + Send + Sync>(gamma: &[F]) -> Result<Vec<F>, Error> {
    #[cfg(feature = "parallel")]
    if gamma.len() >= 16 && gamma.len() <= 30 {
        fn factors<F: PrimeField>(p: &[F]) -> Vec<F> {
            let mut t = Vec::with_capacity(1 << p.len());
            t.push(F::one());
            for x in p {
                let y = F::one() - x.double();
                for i in 0..t.len() {
                    t.push(t[i] * y);
                }
            }
            t
        }
        let (lo, hi) = gamma.split_at(gamma.len() / 2);
        let (a, b) = (factors(lo), factors(hi));
        return Ok((0..1usize << gamma.len())
            .into_par_iter()
            .map(|i| a[i & (a.len() - 1)] * b[i >> lo.len()])
            .collect());
    }
    let len = 1usize
        .checked_shl(gamma.len() as u32)
        .ok_or(Error::EncodingError)?;
    #[cfg(feature = "parallel")]
    {
        return Ok((0..len)
            .into_par_iter()
            .map(|index| {
                gamma
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| (index >> bit) & 1 == 1)
                    .fold(F::one(), |acc, (_, value)| {
                        acc * (F::one() - F::from(2u64) * value)
                    })
            })
            .collect());
    }
    #[cfg(not(feature = "parallel"))]
    Ok((0..len)
        .map(|index| {
            gamma
                .iter()
                .enumerate()
                .filter(|(bit, _)| (index >> bit) & 1 == 1)
                .fold(F::one(), |acc, (_, value)| {
                    acc * (F::one() - F::from(2u64) * value)
                })
        })
        .collect())
}

/// Evaluates `H_tilde(left, right)` locally in logarithmic time.
fn wht_kernel_eval<F: PrimeField>(left: &[F], right: &[F]) -> Result<F, Error> {
    if left.len() != right.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(left
        .iter()
        .zip(right.iter())
        .fold(F::one(), |acc, (left, right)| {
            acc * (F::one() - F::from(2u64) * left * right)
        }))
}

/// Produces two product sumchecks sharing their first factor.
fn prove_parallel_shared_left<F>(
    first_claim: F,
    second_claim: F,
    mut shared: Vec<F>,
    mut first: Vec<F>,
    mut second: Vec<F>,
    transcript: &mut Transcript<F>,
) -> Result<(ParallelSumcheckProof<F>, Vec<F>, (F, F)), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    validate_sumcheck_tables(&[&shared, &first, &second])?;
    let rounds = shared.len().ilog2() as usize;
    let mut first_rounds = Vec::with_capacity(rounds);
    let mut second_rounds = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut current_first = first_claim;
    let mut current_second = second_claim;
    let mut scratch = Vec::new();
    for _ in 0..rounds {
        let (first_message, second_message) =
            shared_rounds::<F, false>(&shared, &[], &first, &second);
        if polynomial_zero_plus_one(&first_message) != current_first
            || polynomial_zero_plus_one(&second_message) != current_second
        {
            return Err(Error::InvalidCommitment);
        }
        absorb_fields(transcript, &first_message);
        absorb_fields(transcript, &second_message);
        let challenge = transcript.gen_challenge();
        current_first = polynomial_eval(&first_message, challenge);
        current_second = polynomial_eval(&second_message, challenge);
        fold_mle_table(&mut scratch, &mut shared, challenge)?;
        fold_mle_table(&mut scratch, &mut first, challenge)?;
        fold_mle_table(&mut scratch, &mut second, challenge)?;
        first_rounds.push(first_message);
        second_rounds.push(second_message);
        point.push(challenge);
    }
    Ok((
        ParallelSumcheckProof {
            first_rounds,
            second_rounds,
        },
        point,
        (current_first, current_second),
    ))
}

/// Produces two degree-three product sumchecks sharing two factors.
fn prove_parallel_shared_two<F>(
    first_claim: F,
    second_claim: F,
    mut shared_a: Vec<F>,
    mut shared_b: Vec<F>,
    mut first: Vec<F>,
    mut second: Vec<F>,
    transcript: &mut Transcript<F>,
) -> Result<(ParallelSumcheckProof<F>, Vec<F>, (F, F)), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    validate_sumcheck_tables(&[&shared_a, &shared_b, &first, &second])?;
    let rounds = shared_a.len().ilog2() as usize;
    let mut first_rounds = Vec::with_capacity(rounds);
    let mut second_rounds = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut current_first = first_claim;
    let mut current_second = second_claim;
    let mut scratch = Vec::new();
    for _ in 0..rounds {
        let (first_message, second_message) =
            shared_rounds::<F, true>(&shared_a, &shared_b, &first, &second);
        if polynomial_zero_plus_one(&first_message) != current_first
            || polynomial_zero_plus_one(&second_message) != current_second
        {
            return Err(Error::InvalidCommitment);
        }
        absorb_fields(transcript, &first_message);
        absorb_fields(transcript, &second_message);
        let challenge = transcript.gen_challenge();
        current_first = polynomial_eval(&first_message, challenge);
        current_second = polynomial_eval(&second_message, challenge);
        fold_mle_table(&mut scratch, &mut shared_a, challenge)?;
        fold_mle_table(&mut scratch, &mut shared_b, challenge)?;
        fold_mle_table(&mut scratch, &mut first, challenge)?;
        fold_mle_table(&mut scratch, &mut second, challenge)?;
        first_rounds.push(first_message);
        second_rounds.push(second_message);
        point.push(challenge);
    }
    Ok((
        ParallelSumcheckProof {
            first_rounds,
            second_rounds,
        },
        point,
        (current_first, current_second),
    ))
}

/// Replays two parallel sumchecks and returns their terminal claims and point.
fn verify_parallel_sumcheck<F>(
    mut first_claim: F,
    mut second_claim: F,
    proof: &ParallelSumcheckProof<F>,
    degree: usize,
    rounds: usize,
    transcript: &mut Transcript<F>,
) -> Result<((F, F), Vec<F>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if proof.first_rounds.len() != rounds || proof.second_rounds.len() != rounds {
        return Err(Error::InvalidCommitment);
    }
    let mut point = Vec::with_capacity(rounds);
    for (first, second) in proof.first_rounds.iter().zip(proof.second_rounds.iter()) {
        if first.len() != degree + 1
            || second.len() != degree + 1
            || polynomial_zero_plus_one(first) != first_claim
            || polynomial_zero_plus_one(second) != second_claim
        {
            return Err(Error::InvalidCommitment);
        }
        absorb_fields(transcript, first);
        absorb_fields(transcript, second);
        let challenge = transcript.gen_challenge();
        first_claim = polynomial_eval(first, challenge);
        second_claim = polynomial_eval(second, challenge);
        point.push(challenge);
    }
    Ok(((first_claim, second_claim), point))
}

/// Form both round messages in the same pass. A shared factor uses degree
/// two. A shared product uses degree three. Absorption remains sequential.
fn shared_rounds<F: PrimeField, const TWO: bool>(
    a: &[F],
    b: &[F],
    first: &[F],
    second: &[F],
) -> (Vec<F>, Vec<F>) {
    debug_assert_eq!(a.len(), first.len());
    debug_assert_eq!(a.len(), second.len());
    debug_assert!(!TWO || a.len() == b.len());
    let op = |mut acc: [[F; 4]; 2], i: usize| {
        let j = i * 2;
        let u = a[j];
        let v = a[j + 1] - u;
        let (low, mid, high) = if TWO {
            let w = b[j];
            let z = b[j + 1] - w;
            (u * w, u * z + v * w, v * z)
        } else {
            (u, v, F::zero())
        };
        for (s, t) in acc.iter_mut().zip([first, second]) {
            let x = t[j];
            let y = t[j + 1] - x;
            s[0] += low * x;
            s[1] += low * y + mid * x;
            s[2] += mid * y;
            if TWO {
                s[2] += high * x;
                s[3] += high * y;
            }
        }
        acc
    };
    let identity = || [[F::zero(); 4]; 2];
    let n = a.len() / 2;
    #[cfg(not(feature = "parallel"))]
    let sum = (0..n).fold(identity(), op);
    #[cfg(feature = "parallel")]
    let sum = if n >= 4096 {
        (0..n)
            .into_par_iter()
            .with_min_len(512)
            .fold(identity, op)
            .reduce(identity, |mut x, y| {
                for (row, add) in x.iter_mut().zip(y) {
                    for (v, w) in row.iter_mut().zip(add) {
                        *v += w;
                    }
                }
                x
            })
    } else {
        (0..n).fold(identity(), op)
    };
    let length = if TWO { 4 } else { 3 };
    (sum[0][..length].to_vec(), sum[1][..length].to_vec())
}

/// Builds one sumcheck round polynomial for a product of multilinear factors.
fn product_round_polynomial<F: PrimeField>(factors: &[&[F]]) -> Result<Vec<F>, Error> {
    validate_sumcheck_tables(factors)?;
    // Coefficient convolution in registers, with parallel accumulation of field sums.
    #[cfg(feature = "parallel")]
    if matches!(factors.len(), 2 | 3) {
        let op = |mut acc: [F; 4], i: usize| {
            let j = 2 * i;
            let a = factors[0][j];
            let b = factors[0][j + 1] - a;
            let c = factors[1][j];
            let d = factors[1][j + 1] - c;
            let low = a * c;
            let mid = a * d + b * c;
            let high = b * d;
            if factors.len() == 2 {
                acc[0] += low;
                acc[1] += mid;
                acc[2] += high;
            } else {
                let e = factors[2][j];
                let f = factors[2][j + 1] - e;
                acc[0] += low * e;
                acc[1] += low * f + mid * e;
                acc[2] += mid * f + high * e;
                acc[3] += high * f;
            }
            acc
        };
        let n = factors[0].len() / 2;
        let mut sum = if n >= 4096 {
            (0..n)
                .into_par_iter()
                .with_min_len(512)
                .fold(|| [F::zero(); 4], op)
                .reduce(
                    || [F::zero(); 4],
                    |mut a, b| {
                        for i in 0..4 {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            (0..n).fold([F::zero(); 4], op)
        }
        .to_vec();
        sum.truncate(factors.len() + 1);
        return Ok(sum);
    }
    let degree = factors.len();
    let mut result = vec![F::zero(); degree + 1];
    for pair in 0..factors[0].len() / 2 {
        let mut product = vec![F::one()];
        for factor in factors {
            let left = factor[2 * pair];
            let delta = factor[2 * pair + 1] - left;
            let mut next = vec![F::zero(); product.len() + 1];
            for (index, coefficient) in product.iter().enumerate() {
                next[index] += *coefficient * left;
                next[index + 1] += *coefficient * delta;
            }
            product = next;
        }
        for (target, coefficient) in result.iter_mut().zip(product.iter()) {
            *target += coefficient;
        }
    }
    Ok(result)
}

/// Validates equal non-empty power-of-two sumcheck tables.
fn validate_sumcheck_tables<F: PrimeField>(tables: &[&[F]]) -> Result<(), Error> {
    let Some(first) = tables.first() else {
        return Err(Error::IncorrectInputLength(
            "sumcheck requires at least one factor".into(),
        ));
    };
    if first.is_empty()
        || !first.len().is_power_of_two()
        || tables.iter().any(|table| table.len() != first.len())
    {
        return Err(Error::IncorrectInputLength(
            "sumcheck factors must have one common power-of-two length".into(),
        ));
    }
    Ok(())
}

/// Folds one multilinear evaluation table at a verifier challenge.
fn fold_mle_table<F: PrimeField>(
    scratch: &mut Vec<F>,
    values: &mut Vec<F>,
    challenge: F,
) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    if values.len() >= 32768 {
        values
            .par_chunks_exact(2)
            .map(|x| x[0] + challenge * (x[1] - x[0]))
            .collect_into_vec(scratch);
        core::mem::swap(values, scratch);
        return Ok(());
    }
    let half = values.len() / 2;
    for index in 0..half {
        let left = values[2 * index];
        values[index] = left + challenge * (values[2 * index + 1] - left);
    }
    values.truncate(half);
    Ok(())
}

/// Evaluates a coefficient-form univariate polynomial.
fn polynomial_eval<F: PrimeField>(coefficients: &[F], point: F) -> F {
    coefficients
        .iter()
        .rev()
        .fold(F::zero(), |acc, coefficient| acc * point + coefficient)
}

/// Returns `g(0) + g(1)` for a coefficient-form round polynomial.
fn polynomial_zero_plus_one<F: PrimeField>(coefficients: &[F]) -> F {
    coefficients.iter().skip(1).fold(
        coefficients.first().copied().unwrap_or_default() * F::from(2u64),
        |acc, value| acc + value,
    )
}

/// Builds the complete list of BaseFold evaluation claims from Algorithm 3.
#[allow(clippy::too_many_arguments)]
fn build_batch_claims<F: PrimeField>(
    qa_index: usize,
    selector_point: &[F],
    u_at_selector: &[F],
    q_at_selector: &[F],
    gamma: &[F],
    u_at_gamma: &[F],
    q_at_gamma: &[F],
    e2: &[F],
    alpha_at_e2: &[F],
    e3: &[F],
    u1_at_e3: F,
    q1_at_e3: F,
    evaluation_point: &[F],
    claimed_value: F,
) -> Result<Vec<BatchClaim<F>>, Error> {
    if u_at_selector.len() != qa_index
        || q_at_selector.len() != qa_index
        || u_at_gamma.len() != qa_index
        || q_at_gamma.len() != qa_index
        || alpha_at_e2.len() != qa_index - 1
    {
        return Err(Error::IncorrectInputLength(
            "Quasar block-evaluation count mismatch".into(),
        ));
    }
    let mut claims = Vec::with_capacity(4 * qa_index + alpha_at_e2.len() + 3);
    for (index, value) in u_at_selector.iter().enumerate() {
        claims.push(BatchClaim {
            polynomial: index,
            point: selector_point.to_vec(),
            value: *value,
        });
    }
    for (index, value) in q_at_selector.iter().enumerate() {
        claims.push(BatchClaim {
            polynomial: qa_index + index,
            point: selector_point.to_vec(),
            value: *value,
        });
    }
    for (index, value) in u_at_gamma.iter().enumerate() {
        claims.push(BatchClaim {
            polynomial: index,
            point: gamma.to_vec(),
            value: *value,
        });
    }
    for (index, value) in q_at_gamma.iter().enumerate() {
        claims.push(BatchClaim {
            polynomial: qa_index + index,
            point: gamma.to_vec(),
            value: *value,
        });
    }
    for (index, value) in alpha_at_e2.iter().enumerate() {
        claims.push(BatchClaim {
            polynomial: 2 * qa_index + index,
            point: e2.to_vec(),
            value: *value,
        });
    }
    claims.push(BatchClaim {
        polynomial: 0,
        point: e3.to_vec(),
        value: u1_at_e3,
    });
    claims.push(BatchClaim {
        polynomial: qa_index,
        point: e3.to_vec(),
        value: q1_at_e3,
    });
    claims.push(BatchClaim {
        polynomial: qa_index,
        point: evaluation_point.to_vec(),
        value: claimed_value,
    });
    Ok(claims)
}

/// Concatenates dynamic and setup BaseFold commitments in canonical order.
fn collect_source_commitments<F, H>(
    u: &[BasefoldCommitment<F, H>],
    q: &[BasefoldCommitment<F, H>],
    alpha: &[BasefoldCommitment<F, H>],
) -> Vec<BasefoldCommitment<F, H>>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    u.iter()
        .chain(q.iter())
        .chain(alpha.iter())
        .cloned()
        .collect()
}

/// Borrows dynamic and setup BaseFold states in canonical commitment order.
fn collect_source_states<'a, F, H>(
    u: &'a [BasefoldCommitmentState<F, H>],
    q: &'a [BasefoldCommitmentState<F, H>],
    alpha: &'a [BasefoldCommitmentState<F, H>],
) -> Vec<&'a BasefoldCommitmentState<F, H>>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    u.iter().chain(q.iter()).chain(alpha.iter()).collect()
}

/// Proves all BaseFold evaluations through one virtual linear combination.
fn prove_basefold_batch<F, H>(
    basefold: &BasefoldParams<F, H>,
    commitments: &[BasefoldCommitment<F, H>],
    states: &[&BasefoldCommitmentState<F, H>],
    claims: &[BatchClaim<F>],
    transcript: &mut Transcript<F>,
) -> Result<QuasarBatchOpening<F, H>, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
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
    let mut clock = Probe::new("batch");
    validate_batch_inputs(basefold, commitments, states, claims)?;
    transcript.push(F::from_le_bytes_mod_order(b"quasar-basefold-batch"));
    let claim_weights = (0..claims.len())
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let initial_claim = claims
        .iter()
        .zip(claim_weights.iter())
        .map(|(claim, weight)| claim.value * weight)
        .sum();
    let groups = merge_batch_claims(states, claims, &claim_weights)?;
    clock.lap("merge");
    let (sumcheck_rounds, common_point, terminal_claim) =
        prove_sum_of_products(initial_claim, groups, transcript)?;

    clock.lap("sumcheck");
    let terminal_evals = states
        .iter()
        .map(|state| evaluate_mle(&state.bh_evals, &common_point))
        .collect::<Result<Vec<_>, _>>()?;
    absorb_fields(transcript, &terminal_evals);
    let expected_terminal = claims
        .iter()
        .zip(claim_weights.iter())
        .map(|(claim, weight)| {
            *weight * equality_eval(&claim.point, &common_point) * terminal_evals[claim.polynomial]
        })
        .sum();
    if terminal_claim != expected_terminal {
        return Err(Error::InvalidCommitment);
    }

    clock.lap("terminal");
    let combination_weights = (0..states.len())
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let virtual_evaluations = linear_combination_evaluations(states, &combination_weights)?;
    clock.lap("virtual");
    let (virtual_commitment, virtual_state) = QuasarBasefoldPCS::<F, H>::commit_evaluation_vec(
        basefold,
        "quasar_virtual_batch".to_string(),
        virtual_evaluations,
        basefold.num_vars,
    )?;
    let virtual_commitment = virtual_commitment.commitment().clone();
    absorb_serialized(transcript, &virtual_commitment)?;
    clock.lap("commit");
    let selection_seed = transcript.gen_challenge();
    let leaf_count = virtual_state.codeword.len() / 2;
    let selection = SelectMat::<F>::sample_quasar(
        basefold.num_verifier_queries.min(leaf_count),
        leaf_count,
        selection_seed,
    );
    let row_queries = build_batch_row_queries(states, &virtual_state, &selection.selected_indices)?;
    clock.lap("query");
    let basefold_proof = QuasarBasefoldPCS::<F, H>::open_owned_state(
        basefold,
        &virtual_commitment,
        common_point,
        virtual_state,
    )?;
    clock.lap("basefold_open");
    Ok(QuasarBatchOpening {
        sumcheck_rounds,
        terminal_evals,
        virtual_commitment,
        row_queries,
        basefold_proof,
    })
}

/// Verifies the common-point sumcheck, virtual binding, and one BaseFold proof.
fn verify_basefold_batch<F, H>(
    basefold: &BasefoldParams<F, H>,
    commitments: &[BasefoldCommitment<F, H>],
    claims: &[BatchClaim<F>],
    proof: &QuasarBatchOpening<F, H>,
    transcript: &mut Transcript<F>,
) -> Result<bool, Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize + Send + Sync,
    H: CRHScheme + 'static,
    H::Parameters:
        Clone + core::fmt::Debug + CanonicalSerialize + CanonicalDeserialize + Default + Sync,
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
    if commitments.is_empty()
        || claims.is_empty()
        || proof.terminal_evals.len() != commitments.len()
        || claims
            .iter()
            .any(|claim| claim.polynomial >= commitments.len())
    {
        return Ok(false);
    }
    transcript.push(F::from_le_bytes_mod_order(b"quasar-basefold-batch"));
    let claim_weights = (0..claims.len())
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    let initial_claim = claims
        .iter()
        .zip(claim_weights.iter())
        .map(|(claim, weight)| claim.value * weight)
        .sum();
    let (terminal_claim, common_point) = verify_sum_of_products(
        initial_claim,
        &proof.sumcheck_rounds,
        2,
        basefold.num_vars,
        transcript,
    )?;
    absorb_fields(transcript, &proof.terminal_evals);
    let expected_terminal = claims
        .iter()
        .zip(claim_weights.iter())
        .map(|(claim, weight)| {
            *weight
                * equality_eval(&claim.point, &common_point)
                * proof.terminal_evals[claim.polynomial]
        })
        .sum();
    if terminal_claim != expected_terminal {
        return Ok(false);
    }

    let combination_weights = (0..commitments.len())
        .map(|_| transcript.gen_challenge())
        .collect::<Vec<_>>();
    absorb_serialized(transcript, &proof.virtual_commitment)?;
    let selection_seed = transcript.gen_challenge();
    let leaf_count = proof.virtual_commitment.codeword_len / 2;
    let selection = SelectMat::<F>::sample_quasar(
        basefold.num_verifier_queries.min(leaf_count),
        leaf_count,
        selection_seed,
    );
    if proof.row_queries.len() != selection.selected_indices.len() {
        return Ok(false);
    }
    for (leaf_index, query) in selection
        .selected_indices
        .iter()
        .zip(proof.row_queries.iter())
    {
        if query.source_pairs.len() != commitments.len()
            || query.source_paths.len() != commitments.len()
            || !authenticate_basefold_path::<F, H>(
                &basefold.hash_param,
                &query.virtual_path,
                query.virtual_pair,
                *leaf_index,
                &proof.virtual_commitment.root,
            )?
        {
            return Ok(false);
        }
        for ((pair, path), commitment) in query
            .source_pairs
            .iter()
            .zip(query.source_paths.iter())
            .zip(commitments.iter())
        {
            if !authenticate_basefold_path::<F, H>(
                &basefold.hash_param,
                path,
                *pair,
                *leaf_index,
                &commitment.root,
            )? {
                return Ok(false);
            }
        }
        let expected_left = query
            .source_pairs
            .iter()
            .zip(combination_weights.iter())
            .map(|(pair, weight)| pair.0 * weight)
            .sum();
        let expected_right = query
            .source_pairs
            .iter()
            .zip(combination_weights.iter())
            .map(|(pair, weight)| pair.1 * weight)
            .sum();
        if query.virtual_pair != (expected_left, expected_right) {
            return Ok(false);
        }
    }

    let expected_value = proof
        .terminal_evals
        .iter()
        .zip(combination_weights.iter())
        .map(|(value, weight)| *value * weight)
        .sum();
    let labeled = LabeledCommitment::new(
        "quasar_virtual_batch".to_string(),
        proof.virtual_commitment.clone(),
        None,
    );
    let mut sponge = QuasarSponge::default();
    QuasarBasefoldPCS::<F, H>::check(
        basefold,
        [&labeled],
        &common_point,
        [expected_value],
        &proof.basefold_proof,
        &mut sponge,
        None,
    )
}

/// Validates source states and batch claim indices before proving.
fn validate_batch_inputs<F, H>(
    basefold: &BasefoldParams<F, H>,
    commitments: &[BasefoldCommitment<F, H>],
    states: &[&BasefoldCommitmentState<F, H>],
    claims: &[BatchClaim<F>],
) -> Result<(), Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    let expected_len = 1usize
        .checked_shl(basefold.num_vars as u32)
        .ok_or(Error::EncodingError)?;
    if commitments.is_empty()
        || commitments.len() != states.len()
        || claims.is_empty()
        || states.iter().any(|state| {
            state.bh_evals.len() != expected_len
                || state.codeword.len()
                    != expected_len
                        .checked_shl(basefold.log_rate as u32)
                        .unwrap_or_default()
        })
        || claims
            .iter()
            .any(|claim| claim.polynomial >= states.len() || claim.point.len() != basefold.num_vars)
    {
        return Err(Error::IncorrectInputLength(
            "invalid Quasar BaseFold batch inputs".into(),
        ));
    }
    Ok(())
}

/// Merges claims at equal points into one polynomial per sumcheck term.
fn merge_batch_claims<F, H>(
    states: &[&BasefoldCommitmentState<F, H>],
    claims: &[BatchClaim<F>],
    weights: &[F],
) -> Result<Vec<(Vec<F>, Vec<F>)>, Error>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    if claims.len() != weights.len() {
        return Err(Error::IncorrectInputLength(
            "batch claim and weight counts differ".into(),
        ));
    }
    let len = states
        .first()
        .map(|state| state.bh_evals.len())
        .ok_or(Error::EncodingError)?;
    let mut groups = Vec::<(Vec<F>, Vec<F>)>::new();
    for (claim, weight) in claims.iter().zip(weights.iter()) {
        let group = if let Some(index) = groups.iter().position(|(point, _)| point == &claim.point)
        {
            index
        } else {
            #[cfg(feature = "parallel")]
            {
                let source = &states[claim.polynomial].bh_evals;
                if source.len() != len {
                    return Err(Error::EncodingError);
                }
                let buffer = source.par_iter().map(|&v| v * weight).collect();
                groups.push((claim.point.clone(), buffer));
                continue;
            }
            #[cfg(not(feature = "parallel"))]
            {
                groups.push((claim.point.clone(), vec![F::zero(); len]));
                groups.len() - 1
            }
        };
        let source = &states[claim.polynomial].bh_evals;
        #[cfg(feature = "parallel")]
        groups[group]
            .1
            .par_iter_mut()
            .zip(source.par_iter())
            .for_each(|(target, value)| *target += *weight * value);
        #[cfg(not(feature = "parallel"))]
        groups[group]
            .1
            .iter_mut()
            .zip(source.iter())
            .for_each(|(target, value)| *target += *weight * value);
    }
    Ok(groups
        .into_iter()
        .map(|(point, polynomial)| (equality_weights(&point), polynomial))
        .collect())
}

/// Proves a sumcheck whose polynomial is a sum of pairwise products.
fn prove_sum_of_products<F>(
    initial_claim: F,
    mut terms: Vec<(Vec<F>, Vec<F>)>,
    transcript: &mut Transcript<F>,
) -> Result<(Vec<Vec<F>>, Vec<F>, F), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if terms.is_empty() {
        return Err(Error::EncodingError);
    }
    for (left, right) in &terms {
        validate_sumcheck_tables(&[left.as_slice(), right.as_slice()])?;
    }
    let rounds = terms[0].0.len().ilog2() as usize;
    let mut proof = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);
    let mut claim = initial_claim;
    let mut scratch = Vec::new();
    for _ in 0..rounds {
        let mut message = vec![F::zero(); 3];
        for (left, right) in &terms {
            let term = product_round_polynomial(&[left, right])?;
            for (target, value) in message.iter_mut().zip(term.iter()) {
                *target += value;
            }
        }
        if polynomial_zero_plus_one(&message) != claim {
            return Err(Error::InvalidCommitment);
        }
        absorb_fields(transcript, &message);
        let challenge = transcript.gen_challenge();
        claim = polynomial_eval(&message, challenge);
        for (left, right) in &mut terms {
            fold_mle_table(&mut scratch, left, challenge)?;
            fold_mle_table(&mut scratch, right, challenge)?;
        }
        proof.push(message);
        point.push(challenge);
    }
    Ok((proof, point, claim))
}

/// Replays one sum-of-products sumcheck.
fn verify_sum_of_products<F>(
    mut claim: F,
    proof: &[Vec<F>],
    degree: usize,
    rounds: usize,
    transcript: &mut Transcript<F>,
) -> Result<(F, Vec<F>), Error>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    if proof.len() != rounds {
        return Err(Error::InvalidCommitment);
    }
    let mut point = Vec::with_capacity(rounds);
    for message in proof {
        if message.len() != degree + 1 || polynomial_zero_plus_one(message) != claim {
            return Err(Error::InvalidCommitment);
        }
        absorb_fields(transcript, message);
        let challenge = transcript.gen_challenge();
        claim = polynomial_eval(message, challenge);
        point.push(challenge);
    }
    Ok((claim, point))
}

/// Forms one evaluation-vector linear combination without cloning source matrices.
fn linear_combination_evaluations<F, H>(
    states: &[&BasefoldCommitmentState<F, H>],
    weights: &[F],
) -> Result<Vec<F>, Error>
where
    F: PrimeField + Send + Sync,
    H: CRHScheme,
    H::Output: CanonicalSerialize + CanonicalDeserialize,
{
    if states.is_empty() || states.len() != weights.len() {
        return Err(Error::IncorrectInputLength(
            "virtual BaseFold combination has inconsistent inputs".into(),
        ));
    }
    let len = states[0].bh_evals.len();
    if states.iter().any(|state| state.bh_evals.len() != len) {
        return Err(Error::IncorrectInputLength(
            "virtual BaseFold sources have different lengths".into(),
        ));
    }
    #[cfg(feature = "parallel")]
    {
        return Ok((0..len)
            .into_par_iter()
            .map(|index| {
                states
                    .iter()
                    .zip(weights.iter())
                    .map(|(state, weight)| state.bh_evals[index] * weight)
                    .sum()
            })
            .collect());
    }
    #[cfg(not(feature = "parallel"))]
    Ok((0..len)
        .map(|index| {
            states
                .iter()
                .zip(weights.iter())
                .map(|(state, weight)| state.bh_evals[index] * weight)
                .sum()
        })
        .collect())
}

/// Materializes the sampled virtual and source BaseFold leaf openings.
fn build_batch_row_queries<F, H>(
    states: &[&BasefoldCommitmentState<F, H>],
    virtual_state: &BasefoldCommitmentState<F, H>,
    leaf_indices: &[usize],
) -> Result<Vec<QuasarBatchRowQuery<F, H>>, Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: Clone + CanonicalSerialize + CanonicalDeserialize,
{
    leaf_indices
        .iter()
        .map(|leaf_index| {
            let left = leaf_index.checked_mul(2).ok_or(Error::EncodingError)?;
            let right = left + 1;
            if right >= virtual_state.codeword.len()
                || states.iter().any(|state| right >= state.codeword.len())
            {
                return Err(Error::EncodingError);
            }
            Ok(QuasarBatchRowQuery {
                virtual_pair: (virtual_state.codeword[left], virtual_state.codeword[right]),
                virtual_path: basefold_merkle_path(&virtual_state.codeword_tree, *leaf_index)?,
                source_pairs: states
                    .iter()
                    .map(|state| (state.codeword[left], state.codeword[right]))
                    .collect(),
                source_paths: states
                    .iter()
                    .map(|state| basefold_merkle_path(&state.codeword_tree, *leaf_index))
                    .collect::<Result<Vec<_>, _>>()?,
            })
        })
        .collect()
}

/// Extracts one Merkle path from the BaseFold pair-leaf tree.
fn basefold_merkle_path<T: Clone>(
    tree: &[Vec<T>],
    mut leaf_index: usize,
) -> Result<Vec<(T, T)>, Error> {
    if tree.is_empty() || leaf_index >= tree[0].len() {
        return Err(Error::InvalidCommitment);
    }
    let mut path = Vec::with_capacity(tree.len().saturating_sub(1));
    for level in tree {
        if level.len() == 1 {
            break;
        }
        let left = leaf_index & !1;
        let right = left + 1;
        if right >= level.len() {
            return Err(Error::InvalidCommitment);
        }
        path.push((level[left].clone(), level[right].clone()));
        leaf_index >>= 1;
    }
    Ok(path)
}

/// Authenticates one BaseFold pair leaf against a source root.
fn authenticate_basefold_path<F, H>(
    hash_param: &H::Parameters,
    path: &[(H::Output, H::Output)],
    leaves: (F, F),
    mut leaf_index: usize,
    root: &H::Output,
) -> Result<bool, Error>
where
    F: PrimeField,
    H: CRHScheme,
    H::Output: AsRef<[u8]> + Clone + From<Vec<u8>> + PartialEq,
    Vec<F>: Borrow<H::Input>,
{
    let Some(first) = path.first() else {
        return Ok(false);
    };
    let leaf_hash =
        H::evaluate(hash_param, vec![leaves.0, leaves.1]).map_err(|_| Error::HashingError)?;
    let expected = if leaf_index & 1 == 0 {
        &first.0
    } else {
        &first.1
    };
    if &leaf_hash != expected {
        return Ok(false);
    }
    let mut current = leaf_hash;
    for (level, pair) in path.iter().enumerate() {
        if level > 0 {
            let expected = if leaf_index & 1 == 0 {
                &pair.0
            } else {
                &pair.1
            };
            if &current != expected {
                return Ok(false);
            }
        }
        current = hash_basefold_outputs::<H>(&pair.0, &pair.1);
        leaf_index >>= 1;
    }
    Ok(&current == root)
}

/// Hashes two BaseFold Merkle children using the adapter's fixed BLAKE3 tree.
fn hash_basefold_outputs<H>(left: &H::Output, right: &H::Output) -> H::Output
where
    H: CRHScheme,
    H::Output: AsRef<[u8]> + From<Vec<u8>>,
{
    let mut hasher = Blake3Digest::new();
    hasher.update(left.as_ref());
    hasher.update(right.as_ref());
    H::Output::from(hasher.finalize().to_vec())
}

/// Expands a multilinear point into its Boolean equality weights.
fn equality_weights<F: PrimeField>(point: &[F]) -> Vec<F> {
    #[cfg(feature = "parallel")]
    if (16..=30).contains(&point.len()) {
        let (lo, hi) = point.split_at(point.len() / 2);
        let (a, b) = (equality_weights(lo), equality_weights(hi));
        return (0..1usize << point.len())
            .into_par_iter()
            .map(|i| a[i & (a.len() - 1)] * b[i >> lo.len()])
            .collect();
    }
    let mut weights = vec![F::one()];
    for challenge in point {
        let previous_len = weights.len();
        weights.resize(previous_len << 1, F::zero());
        for index in 0..previous_len {
            let value = weights[index];
            weights[index] = value * (F::one() - challenge);
            weights[index + previous_len] = value * challenge;
        }
    }
    weights
}

/// Evaluates one Boolean equality basis polynomial without materializing it.
fn equality_weight_at<F: PrimeField>(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .fold(F::one(), |weight, (bit, challenge)| {
            if (index >> bit) & 1 == 1 {
                weight * challenge
            } else {
                weight * (F::one() - challenge)
            }
        })
}

/// Evaluates the multilinear equality polynomial between two points.
fn equality_eval<F: PrimeField>(left: &[F], right: &[F]) -> F {
    if left.len() != right.len() {
        return F::zero();
    }
    left.iter()
        .zip(right.iter())
        .fold(F::one(), |value, (left, right)| {
            value * ((F::one() - left) * (F::one() - right) + *left * right)
        })
}

/// Evaluates a Boolean-hypercube table at one multilinear point.
fn evaluate_mle<F: PrimeField>(values: &[F], point: &[F]) -> Result<F, Error> {
    let expected_len = 1usize
        .checked_shl(point.len() as u32)
        .ok_or(Error::InvalidNumberOfVariables)?;
    if values.len() != expected_len {
        return Err(Error::InvalidNumberOfVariables);
    }
    #[cfg(feature = "parallel")]
    if point.len() >= 16 && point.len() <= 30 {
        let (lo, hi) = point.split_at(point.len() / 2);
        let (a, b) = (equality_weights(lo), equality_weights(hi));
        return Ok(values
            .par_chunks_exact(a.len())
            .zip(b.par_iter())
            .map(|(chunk, &weight)| weight * chunk.iter().zip(&a).map(|(&x, y)| x * y).sum::<F>())
            .sum());
    }
    inner_product(values, &equality_weights(point))
}

/// Computes a checked field inner product.
fn inner_product<F: PrimeField>(left: &[F], right: &[F]) -> Result<F, Error> {
    if left.len() != right.len() {
        return Err(Error::IncorrectInputLength(
            "inner-product input lengths differ".into(),
        ));
    }
    #[cfg(feature = "parallel")]
    if left.len() >= 131072 {
        return Ok(left
            .par_iter()
            .zip(right.par_iter())
            .map(|(a, b)| *a * b)
            .sum());
    }
    Ok(left
        .iter()
        .zip(right.iter())
        .map(|(left, right)| *left * right)
        .sum())
}

/// Returns the first `count` powers beginning with one.
fn powers<F: PrimeField>(base: F, count: usize) -> Vec<F> {
    let mut current = F::one();
    (0..count)
        .map(|_| {
            let value = current;
            current *= base;
            value
        })
        .collect()
}

#[derive(Clone, Default)]
struct QuasarSponge {
    state: Vec<u8>,
    counter: u64,
    squeezing: bool,
}

impl QuasarSponge {
    /// Finalizes the absorbed sponge state before squeezing output.
    fn begin_squeeze(&mut self) {
        if self.squeezing {
            return;
        }
        let mut hasher = Blake3Digest::new();
        hasher.update(b"brakefold-quasar-basefold-sponge-state");
        hasher.update((self.state.len() as u64).to_le_bytes());
        hasher.update(&self.state);
        self.state = hasher.finalize().to_vec();
        self.counter = 0;
        self.squeezing = true;
    }

    /// Derives the next deterministic output block from the sponge state.
    fn squeeze_block(&mut self) -> Vec<u8> {
        self.begin_squeeze();
        let mut hasher = Blake3Digest::new();
        hasher.update(b"brakefold-quasar-basefold-sponge-output");
        hasher.update(&self.state);
        hasher.update(self.counter.to_le_bytes());
        self.counter = self.counter.wrapping_add(1);
        hasher.finalize().to_vec()
    }
}

impl CryptographicSponge for QuasarSponge {
    type Config = ();

    /// Constructs an empty deterministic sponge.
    fn new(_: &Self::Config) -> Self {
        Self::default()
    }

    /// Absorbs one structured value into the sponge state.
    fn absorb(&mut self, input: &impl Absorb) {
        let bytes = input.to_sponge_bytes_as_vec();
        self.state
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.state.extend_from_slice(&bytes);
        self.counter = 0;
        self.squeezing = false;
    }

    /// Squeezes the requested number of bytes.
    fn squeeze_bytes(&mut self, num_bytes: usize) -> Vec<u8> {
        let mut output = Vec::with_capacity(num_bytes);
        while output.len() < num_bytes {
            output.extend_from_slice(&self.squeeze_block());
        }
        output.truncate(num_bytes);
        output
    }

    /// Squeezes the requested number of little-endian bits.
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

    /// Squeezes full-width prime-field elements.
    fn squeeze_field_elements<FF: PrimeField>(&mut self, num_elements: usize) -> Vec<FF> {
        let num_bytes = (FF::MODULUS_BIT_SIZE as usize).div_ceil(8);
        (0..num_elements)
            .map(|_| FF::from_le_bytes_mod_order(&self.squeeze_bytes(num_bytes)))
            .collect()
    }

    /// Squeezes prime-field elements with requested bit sizes.
    fn squeeze_field_elements_with_sizes<FF: PrimeField>(
        &mut self,
        sizes: &[FieldElementSize],
    ) -> Vec<FF> {
        sizes
            .iter()
            .map(|size| {
                let num_bits = match size {
                    FieldElementSize::Full => FF::MODULUS_BIT_SIZE as usize,
                    FieldElementSize::Truncated(num_bits) => *num_bits,
                };
                FF::from_le_bytes_mod_order(&self.squeeze_bytes(num_bits.div_ceil(8)))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_crypto_primitives::{
        crh::{CRHScheme, TwoToOneCRHScheme},
        merkle_tree::IdentityDigestConverter,
    };
    use ark_ff::fields::{Fp128, MontBackend, MontConfig};
    use ark_std::rand::{rngs::StdRng, SeedableRng};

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

        /// Returns the already-hashed leaf bytes unchanged.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            Ok(input.borrow().clone())
        }
    }

    struct FieldToBytesHasher;

    impl CRHScheme for FieldToBytesHasher {
        type Input = Vec<Fr>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the stateless field-vector hasher.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Hashes a field vector using canonical encodings and BLAKE3.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut hasher = Blake3Digest::new();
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

    struct Blake3Hasher;

    impl CRHScheme for Blake3Hasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the stateless inner-node hasher.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Hashes one byte vector with BLAKE3.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            input: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut hasher = Blake3Digest::new();
            hasher.update(input.borrow());
            Ok(hasher.finalize().to_vec())
        }
    }

    impl TwoToOneCRHScheme for Blake3Hasher {
        type Input = Vec<u8>;
        type Output = Vec<u8>;
        type Parameters = ();

        /// Initializes the stateless two-to-one hasher.
        fn setup<R: RngCore>(_: &mut R) -> Result<Self::Parameters, ark_crypto_primitives::Error> {
            Ok(())
        }

        /// Hashes two child digests with BLAKE3.
        fn evaluate<T: Borrow<Self::Input>>(
            _: &Self::Parameters,
            left: T,
            right: T,
        ) -> Result<Self::Output, ark_crypto_primitives::Error> {
            let mut hasher = Blake3Digest::new();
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
        type TwoToOneHash = Blake3Hasher;
    }

    type TestPC = QuasarPC<Fr, MerkleTreeParams, FieldToBytesHasher>;

    /// Evaluates a row-major witness using Quasar's row-then-column point order.
    fn evaluate_witness(witness: &[Fr], n_rows: usize, n_cols: usize, point: &[Fr]) -> Fr {
        let row_log = n_rows.ilog2() as usize;
        let row_weights = equality_weights(&point[..row_log]);
        let column_weights = equality_weights(&point[row_log..]);
        witness
            .chunks_exact(n_cols)
            .zip(row_weights)
            .map(|(row, row_weight)| {
                row.iter()
                    .zip(column_weights.iter())
                    .map(|(value, column_weight)| *value * row_weight * column_weight)
                    .sum::<Fr>()
            })
            .sum()
    }

    /// Exercises the complete Quasar commit, open, and verify flow.
    #[test]
    fn quasar_commit_open_verify_and_rejects_tampering() {
        let config = QuasarConfig::new(512, 4, 2, 8, 2).unwrap();
        let pc = TestPC::new(config.clone());
        let mut rng = StdRng::seed_from_u64(0x5155_4153_4152);
        let (pp, vk, setup) = pc.setup(&mut rng).unwrap();
        let witness = (0..config.witness_len)
            .map(|index| Fr::from(index as u64 + 1))
            .collect::<Vec<_>>();
        let point = (0..config.witness_len.ilog2())
            .map(|index| Fr::from(2 * index as u64 + 3))
            .collect::<Vec<_>>();
        let value = evaluate_witness(&witness, config.n_rows, config.n_cols(), &point);
        let (commitment, state) = pc.commit_owned(&pp, witness).unwrap();
        let mut proof = pc
            .open(&pp, &setup, &commitment, &point, value, state)
            .unwrap();

        assert!(pc.verify(&vk, &commitment, &point, value, &proof).unwrap());
        assert!(!pc
            .verify(&vk, &commitment, &point, value + Fr::from(1u64), &proof)
            .unwrap_or(false));

        let terminal_eval = proof.batch_opening.terminal_evals[0];
        proof.batch_opening.terminal_evals[0] += Fr::from(1u64);
        assert!(!pc
            .verify(&vk, &commitment, &point, value, &proof)
            .unwrap_or(false));
        proof.batch_opening.terminal_evals[0] = terminal_eval;

        let source_value = proof.batch_opening.row_queries[0].source_pairs[0].0;
        proof.batch_opening.row_queries[0].source_pairs[0].0 += Fr::from(1u64);
        assert!(!pc
            .verify(&vk, &commitment, &point, value, &proof)
            .unwrap_or(false));
        proof.batch_opening.row_queries[0].source_pairs[0].0 = source_value;

        proof.u1_at_e3 += Fr::from(1u64);
        assert!(!pc
            .verify(&vk, &commitment, &point, value, &proof)
            .unwrap_or(false));
    }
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
            mark: (std::env::var("QUASAR_TIMING").as_deref() == Ok("1"))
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
