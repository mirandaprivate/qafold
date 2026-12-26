//! A single opening with one shared witness/generator code-switch chain.
//!
//! Each new witness root precedes source-row sampling. Sparse leaf openings
//! join the same MultiEval as the incoming T and witness claims; no PT opening
//! or folded witness claim is discarded. The RS suffix merges T and W once,
//! then recursively opens the carried witness down to a bounded base vector.

use crate::{
    accumulate,
    code::{BrakedownCode, BrakedownPP},
    decide,
    gen_reduce::{self, MatrixClaim},
    pc::{self, BrakefoldCommitment, BrakefoldCommitmentCache, BrakefoldPC, EncodedColumnMatrix},
    recursive::{self, GeneratorMatrixClaim},
    rs_gen_reduce,
    utils::{mle_eval_from_point, SelectMat},
};
use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, Path, TwoToOneParam},
    sponge::Absorb,
};
use ark_ff::{PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress};
use atomic_proof::{atomic_protocol::EvalWithPointVec, EvalClaim, LiteBullet, MultiEval};
use fsproof::{helper_trans::TransElem, Transcript};
use mat::{utils::linear, xi};
use poly_commit::{
    linear_codes::{
        circle_ifft, circle_root_of_unity, encode_foldable_circle_rs, foldable_circle_rs_transpose,
        CirclePoint,
    },
    Error,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const BASE_ENTRIES: usize = 64;
const DOMAIN: u64 = 0x42524653494e4701;
const MAGIC: &[u8; 8] = b"BRFSING1";

#[derive(CanonicalSerialize, CanonicalDeserialize)]
struct RowQuery<F: PrimeField, C: Config + Sync> {
    row: Vec<F>,
    path: Path<C>,
}

#[derive(CanonicalSerialize, CanonicalDeserialize)]
struct Round<F: PrimeField, C: Config + Sync> {
    s_root: C::InnerDigest,
    next_w_root: C::InnerDigest,
    setup_queries: Vec<RowQuery<F, C>>,
    s_queries: Vec<RowQuery<F, C>>,
    w_queries: Vec<RowQuery<F, C>>,
}

#[derive(CanonicalSerialize, CanonicalDeserialize)]
struct RsRound<F: PrimeField, C: Config + Sync> {
    next_w_root: C::InnerDigest,
    setup_queries: Vec<RowQuery<F, C>>,
    w_queries: Vec<RowQuery<F, C>>,
}

/// Complete canonical single-instance proof, including every authentication path.
/// Transcript challenges are included explicitly and independently regenerated
/// before any algebraic verifier replays the transcript.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
pub struct BrakefoldSingleInstanceProof<F: PrimeField, C: Config + Sync> {
    events: Vec<(bool, F)>,
    head_w_root: C::InnerDigest,
    head_queries: Vec<RowQuery<F, C>>,
    rounds: Vec<Round<F, C>>,
    rs_rounds: Vec<RsRound<F, C>>,
    terminal_w: Vec<F>,
}

impl<F: PrimeField, C: Config + Sync> BrakefoldSingleInstanceProof<F, C> {
    /// Returns the complete compressed canonical wire length.
    pub fn encoded_len(&self) -> usize {
        MAGIC.len() + self.serialized_size(Compress::Yes)
    }

    /// Serializes the proof with a versioned domain header.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(MAGIC);
        self.serialize_compressed(&mut out)
            .map_err(|_| Error::InvalidCommitment)?;
        Ok(out)
    }

    /// Rejects invalid canonical encodings, version mismatches and trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
            return Err(Error::InvalidCommitment);
        }
        let mut input = &bytes[MAGIC.len()..];
        let proof =
            Self::deserialize_compressed(&mut input).map_err(|_| Error::InvalidCommitment)?;
        if !input.is_empty() {
            return Err(Error::InvalidCommitment);
        }
        Ok(proof)
    }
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
    Vec<F>: std::borrow::Borrow<H::Input>,
{
    /// Proves an ordinary opening through one merged recursive code-switch flow.
    pub fn open_single_instance(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        cache: BrakefoldCommitmentCache<F, C, H>,
    ) -> Result<(F, BrakefoldSingleInstanceProof<F, C>), Error> {
        let (rows, cols) = self.single_shape(pp, point)?;
        if cache.n_cols != cols
            || cache.n_ext_rows != BrakedownCode::<F, C, H>::codeword_len_from_level(pp, 0)?
            || cache.encoded_entries.len() != cache.n_ext_rows * cols
            || cache.col_tree.root() != commitment.root
        {
            return Err(Error::InvalidCommitment);
        }
        // Recover plaintext only for the pure RS case; sparse Brakedown has a
        // systematic prefix and needs no second N-element witness allocation.
        let decoded;
        let (source, source_stride) = if !cache.witness.is_empty() {
            if cache.witness.len() != rows * cols {
                return Err(Error::EncodingError);
            }
            (&cache.witness[..], rows)
        } else if pp.a_mats.is_empty() {
            decoded = self.decode_rs_columns(&cache.encoded_entries, rows, cols)?;
            (&decoded[..], rows)
        } else {
            (&cache.encoded_entries[..], cache.n_ext_rows)
        };
        let row_point = &point[cols.ilog2() as usize..];
        let row_weights = xi::xi_from_challenges(row_point);
        #[cfg(feature = "parallel")]
        let u = (0..cols)
            .into_par_iter()
            .map(|col| {
                linear::inner_product_slice(
                    &source[col * source_stride..col * source_stride + rows],
                    &row_weights,
                )
            })
            .collect::<Vec<_>>();
        #[cfg(not(feature = "parallel"))]
        let u = (0..cols)
            .map(|col| {
                linear::inner_product_slice(
                    &source[col * source_stride..col * source_stride + rows],
                    &row_weights,
                )
            })
            .collect::<Vec<_>>();
        let value = linear::inner_product_slice(
            &u,
            &xi::xi_from_challenges(&point[..cols.ilog2() as usize]),
        );
        let mut transcript = Transcript::new(F::from(DOMAIN));
        self.bind_statement(pp, commitment, point, value, &mut transcript, false)?;
        for x in &u {
            transcript.push_response(*x);
        }
        let compression_point = (0..cols.ilog2())
            .map(|_| transcript.gen_challenge())
            .collect::<Vec<_>>();
        let right = xi::xi_from_challenges(&compression_point);
        let folded =
            pc::systematic_fold_from_encoded_entries(source, source_stride, rows, cols, &right)?;
        let folded_value = linear::inner_product_slice(&u, &right);
        let mut w_oracle = self.commit_w(pp, 0, &folded, rows)?;
        let head_w_root = w_oracle.commitment.root.clone();
        bind_item(&head_w_root, &mut transcript, false)?;
        let selection = SelectMat::sample(
            pp.num_query.min(cache.n_ext_rows),
            cache.n_ext_rows,
            transcript.gen_challenge(),
        );
        let head_queries = self.flat_queries(
            &cache.encoded_entries,
            cache.n_ext_rows,
            cols,
            &cache.col_tree,
            &selection.selected_indices,
        )?;
        drop(cache);
        let iota = query_products(&head_queries, &right);
        bind_values(&iota, &mut transcript, false)?;
        let (mut g_claim, mut w_eval) = self.plain_carry_prover(
            pp,
            !pp.a_mats.is_empty(),
            &selection,
            &iota,
            &folded,
            folded_value,
            row_point,
            &mut transcript,
        )?;
        let mut w_entries = folded;
        let mut w_rows = rows;
        let mut w_cols = 1;
        let mut incoming_t = None;
        let mut rounds = Vec::new();
        for level in 0..pp.a_mats.len() {
            let mut s_oracle = None;
            let mut reduction = gen_reduce::reduce_prover_with_commit_hook(
                pp,
                g_claim,
                &mut transcript,
                true,
                None,
                |_h, s, transcript| {
                    let s = s.ok_or(Error::InvalidCommitment)?;
                    let encoded = pc::encode_owned_rfc_matrix_columns_without_witness::<F, C, H>(
                        pp,
                        level,
                        std::mem::take(&mut s.data),
                        s.shape.0,
                    )?;
                    bind_item(&encoded.commitment.root, transcript, false)?;
                    s_oracle = Some(encoded);
                    Ok(())
                },
            )?;
            if !reduction.ok {
                return Err(Error::InvalidCommitment);
            }
            let s_oracle = s_oracle.ok_or(Error::InvalidCommitment)?;
            let h = reduction.h_matrix.take().ok_or(Error::InvalidCommitment)?;
            let s = reduction.s_matrix.take().ok_or(Error::InvalidCommitment)?;
            let t = if incoming_t.is_some() {
                Some(gen_reduce::build_incoming_t_matrix_for_level::<F, C, H>(
                    pp, level,
                )?)
            } else {
                None
            };
            let t_cols = t.as_ref().map_or(0, |m| m.shape.1);
            let h_cols = h.shape.1;
            let s_cols = s.shape.1;
            if h.shape.0 != w_rows || s.shape.0 != w_rows {
                return Err(Error::EncodingError);
            }
            let setup = if t_cols == 0 {
                pp.h_setup_oracles.as_ref()
            } else {
                pp.joint_setup_oracles.as_ref()
            }
            .and_then(|o| o.get(&level))
            .ok_or(Error::InvalidCommitment)?;
            let setup_root = if t_cols == 0 {
                pp.h_roots.as_ref()
            } else {
                pp.joint_setup_roots.as_ref()
            }
            .and_then(|o| o.get(&level))
            .ok_or(Error::InvalidCommitment)?;
            bind_item(setup_root, &mut transcript, false)?;
            let pt = reduction
                .combined_eval_reduction
                .as_ref()
                .ok_or(Error::InvalidCommitment)?;
            let w_claim = decide::vector_claim_to_matrix_claim(&w_eval, w_rows, w_cols)?;
            let claims = joint_claims(
                pt,
                incoming_t.as_ref(),
                &w_claim,
                w_rows,
                t_cols,
                h_cols + s_cols,
            )?;
            let mut columns = t
                .as_ref()
                .map(|m| m.data.iter().map(Vec::as_slice).collect::<Vec<_>>())
                .unwrap_or_default();
            columns.extend(h.data.iter().chain(s.data.iter()).map(Vec::as_slice));
            columns.extend(w_entries.chunks(w_rows));
            let total_cols = columns.len();
            let multi = MultiEval::new(
                claims,
                w_rows.ilog2() as usize,
                total_cols.next_power_of_two().ilog2() as usize,
            );
            let reduced = multi.reduce_prover_with_borrowed_columns(&columns, &mut transcript);
            let (merged_value, merged_left, right) = opening(&reduced, w_rows, total_cols)?;
            let next_entries = fold_columns(&columns, w_rows, &right);
            let next_rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, level + 1)?;
            let next_oracle = self.commit_w(pp, level + 1, &next_entries, next_rows)?;
            bind_item(&next_oracle.commitment.root, &mut transcript, false)?;
            // The next W commitment is fixed before selecting any source row.
            let selection = SelectMat::sample(
                pp.rfc_num_query(level)?.min(setup.n_ext_rows),
                setup.n_ext_rows,
                transcript.gen_challenge(),
            );
            let setup_columns = t
                .as_ref()
                .map(|m| m.data.iter().map(Vec::as_slice).collect::<Vec<_>>())
                .unwrap_or_default();
            let setup_columns = setup_columns
                .into_iter()
                .chain(h.data.iter().map(Vec::as_slice))
                .collect::<Vec<_>>();
            let setup_queries = if setup.encoded_cols.is_empty() {
                let selected = decide::reencode_selected_setup_rows(
                    pp,
                    level,
                    &setup_columns,
                    &selection.selected_indices,
                )?;
                selected
                    .into_iter()
                    .zip(&selection.selected_indices)
                    .map(|(row, index)| {
                        Ok(RowQuery {
                            row,
                            path: setup
                                .col_tree
                                .generate_proof(*index)
                                .map_err(|_| Error::InvalidCommitment)?,
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()?
            } else {
                self.column_queries(
                    &setup.encoded_cols,
                    &setup.col_tree,
                    &selection.selected_indices,
                )?
            };
            let s_queries = self.column_queries(
                &s_oracle.encoded_cols,
                &s_oracle.col_tree,
                &selection.selected_indices,
            )?;
            let w_queries = self.column_queries(
                &w_oracle.encoded_cols,
                &w_oracle.col_tree,
                &selection.selected_indices,
            )?;
            let iota = merged_products(&[&setup_queries, &s_queries, &w_queries], &right)?;
            bind_values(&iota, &mut transcript, false)?;
            let carry = decide::prove_code_switch_carry_claim(
                pp,
                level,
                &selection,
                &iota,
                &next_entries,
                merged_value,
                &merged_left,
                &mut transcript,
            )?;
            incoming_t = Some(decide::reduce_packed_t_claims_prover(
                pp,
                level,
                &carry.t_claims,
                &mut transcript,
            )?);
            let next_g = reduction
                .next_generator_claim
                .take()
                .ok_or(Error::InvalidCommitment)?;
            let combined = accumulate::accumulate_prover(
                pp,
                &[next_g],
                &[carry.generator_claim],
                &mut transcript,
            )?;
            if !combined.ok || combined.accumulator.len() != 1 {
                return Err(Error::InvalidCommitment);
            }
            g_claim = combined
                .accumulator
                .into_iter()
                .next()
                .ok_or(Error::InvalidCommitment)?;
            w_eval = carry.folded_claim;
            rounds.push(Round {
                s_root: s_oracle.commitment.root,
                next_w_root: next_oracle.commitment.root.clone(),
                setup_queries,
                s_queries,
                w_queries,
            });
            w_entries = next_entries;
            w_rows = next_rows;
            w_cols = pp.alpha_inv;
            w_oracle = next_oracle;
        }
        // Close the actual terminal generator claim with the logarithmic RS reduction.
        rs_gen_reduce::prove_generator_claim(&g_claim, &mut transcript)?;
        let rs_rounds = self.rs_tail_prover(
            pp,
            &mut w_entries,
            &mut w_rows,
            &mut w_cols,
            &mut w_oracle,
            &mut w_eval,
            incoming_t,
            &mut transcript,
        )?;
        let terminal_w = w_entries;
        if terminal_w.len() > BASE_ENTRIES
            || mle_eval_from_point(&terminal_w, &w_eval.point) != Some(w_eval.value)
        {
            return Err(Error::InvalidCommitment);
        }
        bind_values(&terminal_w, &mut transcript, false)?;
        let events = transcript
            .trans_seq
            .into_iter()
            .skip(1)
            .map(|e| match e {
                TransElem::Response(x) => (false, x),
                TransElem::Challenge(x) => (true, x),
            })
            .collect();
        Ok((
            value,
            BrakefoldSingleInstanceProof {
                events,
                head_w_root,
                head_queries,
                rounds,
                rs_rounds,
                terminal_w,
            },
        ))
    }

    /// Verifies every opening and generator obligation with a bounded base check.
    pub fn verify_single_instance(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakefoldSingleInstanceProof<F, C>,
    ) -> Result<bool, Error> {
        let transcript = checked_transcript(&proof.events)?;
        self.verify_single_replay(pp, commitment, point, value, proof, transcript)
    }

    // Legacy reduction parsers can panic on malformed or truncated events.
    // Keep that compatibility boundary local: an invalid proof is rejected,
    // and a caller never receives a parser panic from this public verifier.
    fn verify_single_replay(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakefoldSingleInstanceProof<F, C>,
        transcript: Transcript<F>,
    ) -> Result<bool, Error> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.verify_single_inner(pp, commitment, point, value, proof, transcript)
        }))
        .unwrap_or(Err(Error::InvalidCommitment))
    }

    fn verify_single_inner(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakefoldSingleInstanceProof<F, C>,
        mut transcript: Transcript<F>,
    ) -> Result<bool, Error> {
        let (rows, cols) = self.single_shape(pp, point)?;
        if proof.rounds.len() != pp.a_mats.len() || proof.terminal_w.len() > BASE_ENTRIES {
            return Ok(false);
        }
        self.bind_statement(pp, commitment, point, value, &mut transcript, true)?;
        let u = (0..cols)
            .map(|_| recursive::read_response(&mut transcript))
            .collect::<Result<Vec<_>, _>>()?;
        if linear::inner_product_slice(&u, &xi::xi_from_challenges(&point[..cols.ilog2() as usize]))
            != value
        {
            return Ok(false);
        }
        let compression_point = (0..cols.ilog2())
            .map(|_| recursive::read_challenge(&mut transcript))
            .collect::<Result<Vec<_>, _>>()?;
        let right = xi::xi_from_challenges(&compression_point);
        let folded_value = linear::inner_product_slice(&u, &right);
        bind_item(&proof.head_w_root, &mut transcript, true)?;
        let n_ext_rows = BrakedownCode::<F, C, H>::codeword_len_from_level(pp, 0)?;
        let selection = SelectMat::sample(
            pp.num_query.min(n_ext_rows),
            n_ext_rows,
            recursive::read_challenge(&mut transcript)?,
        );
        self.verify_queries(
            &proof.head_queries,
            &selection.selected_indices,
            cols,
            n_ext_rows,
            &commitment.root,
        )?;
        let iota = query_products(&proof.head_queries, &right);
        bind_values(&iota, &mut transcript, true)?;
        let (mut g_claim, mut w_eval) = self.plain_carry_verifier(
            !pp.a_mats.is_empty(),
            rows,
            &selection,
            &iota,
            folded_value,
            &point[cols.ilog2() as usize..],
            &mut transcript,
        )?;
        let mut w_root = proof.head_w_root.clone();
        let mut w_rows = rows;
        let mut w_cols = 1;
        let mut incoming_t = None;
        for (level, round) in proof.rounds.iter().enumerate() {
            let mut reduction = gen_reduce::verify_as_subprotocol_with_commit_hook(
                pp,
                g_claim,
                &mut transcript,
                true,
                None,
                true,
                |transcript| bind_item(&round.s_root, transcript, true),
            )?;
            if !reduction.ok {
                return Ok(false);
            }
            let (expected_rows, h_cols) =
                gen_reduce::auxiliary_matrix_shape_for_level::<F, C, H>(pp, level)?;
            if expected_rows != w_rows {
                return Err(Error::EncodingError);
            }
            let s_cols = h_cols;
            let t_cols = if incoming_t.is_some() {
                gen_reduce::incoming_t_cols_for_level::<F, C, H>(pp, level)?
            } else {
                0
            };
            let setup_root = if t_cols == 0 {
                pp.h_roots.as_ref()
            } else {
                pp.joint_setup_roots.as_ref()
            }
            .and_then(|r| r.get(&level))
            .ok_or(Error::InvalidCommitment)?;
            bind_item(setup_root, &mut transcript, true)?;
            let pt = reduction
                .combined_eval_reduction
                .as_ref()
                .ok_or(Error::InvalidCommitment)?;
            let w_claim = decide::vector_claim_to_matrix_claim(&w_eval, w_rows, w_cols)?;
            let claims = joint_claims(
                pt,
                incoming_t.as_ref(),
                &w_claim,
                w_rows,
                t_cols,
                h_cols + s_cols,
            )?;
            let total_cols = t_cols + h_cols + s_cols + w_cols;
            let reduced = MultiEval::new(
                claims,
                w_rows.ilog2() as usize,
                total_cols.next_power_of_two().ilog2() as usize,
            )
            .verify_as_subprotocol(&mut transcript);
            let (merged_value, merged_left, right) = opening(&reduced, w_rows, total_cols)?;
            bind_item(&round.next_w_root, &mut transcript, true)?;
            let n_ext_rows = BrakedownCode::<F, C, H>::codeword_len_from_level(pp, level)?;
            let selection = SelectMat::sample(
                pp.rfc_num_query(level)?.min(n_ext_rows),
                n_ext_rows,
                recursive::read_challenge(&mut transcript)?,
            );
            self.verify_queries(
                &round.setup_queries,
                &selection.selected_indices,
                t_cols + h_cols,
                n_ext_rows,
                setup_root,
            )?;
            self.verify_queries(
                &round.s_queries,
                &selection.selected_indices,
                s_cols,
                n_ext_rows,
                &round.s_root,
            )?;
            self.verify_queries(
                &round.w_queries,
                &selection.selected_indices,
                w_cols,
                n_ext_rows,
                &w_root,
            )?;
            let iota = merged_products(
                &[&round.setup_queries, &round.s_queries, &round.w_queries],
                &right,
            )?;
            bind_values(&iota, &mut transcript, true)?;
            let carry = decide::verify_code_switch_carry_claim(
                pp,
                level,
                &selection,
                &iota,
                merged_value,
                &merged_left,
                &mut transcript,
            )?;
            incoming_t = Some(decide::reduce_packed_t_claims_verifier(
                pp,
                level,
                &carry.t_claims,
                &mut transcript,
            )?);
            let next_g = reduction
                .next_generator_claim
                .take()
                .ok_or(Error::InvalidCommitment)?;
            let combined = accumulate::verify_as_subprotocol(
                &[next_g],
                &[carry.generator_claim],
                &mut transcript,
            )?;
            if !combined.ok || combined.accumulator.len() != 1 {
                return Ok(false);
            }
            g_claim = combined
                .accumulator
                .into_iter()
                .next()
                .ok_or(Error::InvalidCommitment)?;
            w_eval = carry.folded_claim;
            w_root = round.next_w_root.clone();
            w_rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, level + 1)?;
            w_cols = pp.alpha_inv;
        }
        if !rs_gen_reduce::verify_generator_claim(&g_claim, &mut transcript)? {
            return Ok(false);
        }
        self.rs_tail_verifier(
            pp,
            &proof.rs_rounds,
            &mut w_root,
            &mut w_rows,
            &mut w_cols,
            &mut w_eval,
            incoming_t,
            &mut transcript,
        )?;
        if proof.terminal_w.len() != w_rows * w_cols
            || proof.terminal_w.len() > BASE_ENTRIES
            || mle_eval_from_point(&proof.terminal_w, &w_eval.point) != Some(w_eval.value)
        {
            return Ok(false);
        }
        let encoded = self.rs_oracle(pp, &proof.terminal_w, w_rows)?;
        if encoded.commitment.root != w_root {
            return Ok(false);
        }
        bind_values(&proof.terminal_w, &mut transcript, true)?;
        Ok(transcript.pointer == transcript.trans_seq.len())
    }

    fn single_shape(
        &self,
        pp: &BrakedownPP<F, C, H>,
        point: &[F],
    ) -> Result<(usize, usize), Error> {
        let cols = 1usize
            .checked_shl(self.stride as u32)
            .and_then(|x| x.checked_mul(self.alpha_inv))
            .ok_or(Error::EncodingError)?;
        let rows = BrakedownCode::<F, C, H>::message_len_from_level(pp, 0)?;
        if !rows.is_power_of_two()
            || !cols.is_power_of_two()
            || rows.checked_mul(cols) != Some(self.n_witness)
            || point.len() != self.n_witness.ilog2() as usize
            || pp.alpha_inv != self.alpha_inv
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        Ok((rows, cols))
    }

    fn bind_statement(
        &self,
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakefoldCommitment<C>,
        point: &[F],
        value: F,
        tr: &mut Transcript<F>,
        read: bool,
    ) -> Result<(), Error> {
        let dimensions = [
            self.n_witness,
            self.stride,
            self.alpha_inv,
            pp.rate_inv,
            pp.security_param,
            pp.num_query,
            pp.a_mats.len(),
            BASE_ENTRIES,
        ];
        bind_values(
            &dimensions
                .into_iter()
                .map(|x| F::from(x as u64))
                .collect::<Vec<_>>(),
            tr,
            read,
        )?;
        bind_item(&commitment.root, tr, read)?;
        for level in 0..pp.a_mats.len() {
            bind_item(
                pp.h_roots
                    .as_ref()
                    .and_then(|r| r.get(&level))
                    .ok_or(Error::InvalidCommitment)?,
                tr,
                read,
            )?;
            if level > 0 {
                bind_item(
                    pp.joint_setup_roots
                        .as_ref()
                        .and_then(|r| r.get(&level))
                        .ok_or(Error::InvalidCommitment)?,
                    tr,
                    read,
                )?;
            }
        }
        if !pp.a_mats.is_empty() {
            bind_item(
                pp.joint_setup_roots
                    .as_ref()
                    .and_then(|r| r.get(&pp.a_mats.len()))
                    .ok_or(Error::InvalidCommitment)?,
                tr,
                read,
            )?;
        }
        bind_values(point, tr, read)?;
        bind_values(&[value], tr, read)
    }

    fn commit_w(
        &self,
        pp: &BrakedownPP<F, C, H>,
        level: usize,
        entries: &[F],
        rows: usize,
    ) -> Result<EncodedColumnMatrix<F, C>, Error> {
        if level < pp.a_mats.len() {
            pc::encode_owned_rfc_matrix_columns_without_witness::<F, C, H>(
                pp,
                level,
                entries.chunks(rows).map(<[F]>::to_vec).collect(),
                rows,
            )
        } else {
            self.rs_oracle(pp, entries, rows)
        }
    }

    fn rs_oracle(
        &self,
        pp: &BrakedownPP<F, C, H>,
        entries: &[F],
        rows: usize,
    ) -> Result<EncodedColumnMatrix<F, C>, Error> {
        if rows == 0 || entries.len() % rows != 0 {
            return Err(Error::EncodingError);
        }
        pc::encode_owned_circle_rs_column_oracle::<F, C, H>(
            pp,
            entries.chunks(rows).map(<[F]>::to_vec).collect(),
            rows,
        )
    }

    fn column_queries(
        &self,
        columns: &[Vec<F>],
        tree: &MerkleTree<C>,
        indices: &[usize],
    ) -> Result<Vec<RowQuery<F, C>>, Error> {
        indices
            .iter()
            .map(|&index| {
                Ok(RowQuery {
                    row: pc::encoded_column_row(columns, index),
                    path: tree
                        .generate_proof(index)
                        .map_err(|_| Error::InvalidCommitment)?,
                })
            })
            .collect()
    }
    fn flat_queries(
        &self,
        entries: &[F],
        rows: usize,
        cols: usize,
        tree: &MerkleTree<C>,
        indices: &[usize],
    ) -> Result<Vec<RowQuery<F, C>>, Error> {
        indices
            .iter()
            .map(|&index| {
                Ok(RowQuery {
                    row: pc::encoded_row(entries, rows, cols, index),
                    path: tree
                        .generate_proof(index)
                        .map_err(|_| Error::InvalidCommitment)?,
                })
            })
            .collect()
    }
    fn verify_queries(
        &self,
        queries: &[RowQuery<F, C>],
        indices: &[usize],
        cols: usize,
        n_ext_rows: usize,
        root: &C::InnerDigest,
    ) -> Result<(), Error> {
        if !n_ext_rows.is_power_of_two()
            || n_ext_rows < 2
            || queries.iter().any(|q| {
                q.path.leaf_index >= n_ext_rows
                    || q.path.auth_path.len() + 1 != n_ext_rows.ilog2() as usize
            })
        {
            return Err(Error::InvalidCommitment);
        }
        let queries = queries
            .iter()
            .map(|q| recursive::RecursiveRowQuery {
                row: q.row.clone(),
                path: q.path.clone(),
            })
            .collect::<Vec<_>>();
        recursive::verify_queried_rows::<F, C, H>(&queries, indices, cols, root)
    }

    fn decode_rs_columns(&self, entries: &[F], rows: usize, cols: usize) -> Result<Vec<F>, Error> {
        let mut message = Vec::with_capacity(rows * cols);
        for column in entries.chunks(rows * 2) {
            if rows == 1 {
                message.push(column[0]);
                continue;
            }
            let mut values = (0..rows)
                .map(|i| CirclePoint {
                    re: column[i],
                    im: column[rows + i],
                })
                .collect::<Vec<_>>();
            circle_ifft(&mut values, circle_root_of_unity(rows.ilog2() as usize)?)?;
            message.extend(values[..rows / 2].iter().map(|x| x.re));
            message.extend(values[..rows / 2].iter().map(|x| x.im));
        }
        Ok(message)
    }

    fn plain_carry_prover(
        &self,
        pp: &BrakedownPP<F, C, H>,
        brakedown: bool,
        selection: &SelectMat<F>,
        iota: &[F],
        folded: &[F],
        value: F,
        row_point: &[F],
        tr: &mut Transcript<F>,
    ) -> Result<(GeneratorMatrixClaim<F>, EvalWithPointVec<F>), Error> {
        let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
        let selection_point = (0..selection_log)
            .map(|_| tr.gen_challenge())
            .collect::<Vec<_>>();
        let selection_left = xi::xi_prefix_from_challenges(&selection_point, selection.n_rows);
        let pi_left = selection.proj_left_vec(&selection_left);
        let selected = linear::inner_product_slice(&selection_left, iota);
        let gen_left = if brakedown {
            BrakedownCode::<F, C, H>::gen_mat_left_proj_vec_from_level(&pi_left, pp, 0)?
        } else {
            foldable_circle_rs_transpose(&pi_left, folded.len())?
        };
        let rho = tr.gen_challenge();
        let opening_left = xi::xi_from_challenges(row_point);
        if gen_left.len() != folded.len() || opening_left.len() != folded.len() {
            return Err(Error::EncodingError);
        }
        let combined = gen_left
            .into_iter()
            .zip(opening_left)
            .map(|(a, b)| a + rho * b)
            .collect();
        let mut lb = LiteBullet::new(selected + rho * value, folded.len());
        lb.set_input(combined, folded.to_vec());
        let reduced = lb.reduce_prover(tr);
        if !reduced.ok {
            return Err(Error::InvalidCommitment);
        }
        let g_value =
            reduced.a.value - rho * xi::xi_ip_from_challenges(row_point, &reduced.a.point);
        let input = xi::xi_from_challenges(&reduced.a.point);
        let gen_right = if brakedown {
            BrakedownCode::<F, C, H>::gen_mat_right_proj_vec_from_level(&input, pp, 0)?
        } else {
            encode_foldable_circle_rs(&input)?
        };
        let g = recursive::reduce_selection_left_litebullet_prover(
            g_value,
            selection.n_cols,
            &selection.selected_indices,
            &selection_left,
            gen_right,
            tr,
        )?;
        if !g.ok {
            return Err(Error::InvalidCommitment);
        }
        Ok((
            GeneratorMatrixClaim {
                level: if brakedown { 0 } else { 1 },
                value: g.b.value,
                point: (g.b.point, reduced.a.point),
            },
            reduced.b,
        ))
    }

    fn plain_carry_verifier(
        &self,
        brakedown: bool,
        rows: usize,
        selection: &SelectMat<F>,
        iota: &[F],
        value: F,
        row_point: &[F],
        tr: &mut Transcript<F>,
    ) -> Result<(GeneratorMatrixClaim<F>, EvalWithPointVec<F>), Error> {
        let selection_log = selection.n_rows.next_power_of_two().ilog2() as usize;
        let selection_point = (0..selection_log)
            .map(|_| recursive::read_challenge(tr))
            .collect::<Result<Vec<_>, _>>()?;
        let selection_left = xi::xi_prefix_from_challenges(&selection_point, selection.n_rows);
        let selected = linear::inner_product_slice(&selection_left, iota);
        let rho = recursive::read_challenge(tr)?;
        let reduced = LiteBullet::new(selected + rho * value, rows).verify_as_subprotocol(tr);
        if !reduced.ok {
            return Err(Error::InvalidCommitment);
        }
        let g_value =
            reduced.a.value - rho * xi::xi_ip_from_challenges(row_point, &reduced.a.point);
        let g = LiteBullet::new(g_value, selection.n_cols).verify_as_subprotocol(tr);
        if !g.ok || g.a.value != selection.mle_eval(&selection_point, &g.a.point) {
            return Err(Error::InvalidCommitment);
        }
        Ok((
            GeneratorMatrixClaim {
                level: if brakedown { 0 } else { 1 },
                value: g.b.value,
                point: (g.b.point, reduced.a.point),
            },
            reduced.b,
        ))
    }

    fn rs_tail_prover(
        &self,
        pp: &BrakedownPP<F, C, H>,
        entries: &mut Vec<F>,
        rows: &mut usize,
        cols: &mut usize,
        oracle: &mut EncodedColumnMatrix<F, C>,
        w_eval: &mut EvalWithPointVec<F>,
        mut t_claim: Option<MatrixClaim<F>>,
        tr: &mut Transcript<F>,
    ) -> Result<Vec<RsRound<F, C>>, Error> {
        let mut rounds = Vec::new();
        while entries.len() > BASE_ENTRIES || t_claim.is_some() {
            let t_matrix = if t_claim.is_some() {
                Some(gen_reduce::build_incoming_t_matrix_for_level::<F, C, H>(
                    pp,
                    pp.a_mats.len(),
                )?)
            } else {
                None
            };
            let t_cols = t_matrix
                .as_ref()
                .map_or(0, |m| m.shape.1.next_power_of_two());
            let t_oracle = if t_matrix.is_some() {
                let oracle = pp
                    .joint_setup_oracles
                    .as_ref()
                    .and_then(|r| r.get(&pp.a_mats.len()))
                    .ok_or(Error::InvalidCommitment)?;
                let root = pp
                    .joint_setup_roots
                    .as_ref()
                    .and_then(|r| r.get(&pp.a_mats.len()))
                    .ok_or(Error::InvalidCommitment)?;
                if oracle.n_ext_rows != 2 * *rows
                    || oracle.n_cols != t_cols
                    || &oracle.col_tree.root() != root
                {
                    return Err(Error::InvalidCommitment);
                }
                bind_item(root, tr, false)?;
                Some(oracle)
            } else {
                None
            };
            let w_claim = decide::vector_claim_to_matrix_claim(w_eval, *rows, *cols)?;
            let claims = rs_joint_claims(t_claim.as_ref(), &w_claim, t_cols)?;
            let mut columns = t_matrix
                .as_ref()
                .map(|m| m.data.iter().map(Vec::as_slice).collect::<Vec<_>>())
                .unwrap_or_default();
            columns.resize(t_cols, &[]);
            columns.extend(entries.chunks(*rows));
            let total_cols = t_cols + *cols;
            let reduced = MultiEval::new(
                claims,
                rows.ilog2() as usize,
                total_cols.next_power_of_two().ilog2() as usize,
            )
            .reduce_prover_with_borrowed_columns(&columns, tr);
            let (value, left, right) = opening(&reduced, *rows, total_cols)?;
            let next_entries = fold_columns(&columns, *rows, &right);
            let next_rows = self.rs_next_rows(*rows)?;
            let next_oracle = self.rs_oracle(pp, &next_entries, next_rows)?;
            bind_item(&next_oracle.commitment.root, tr, false)?;
            let selection = SelectMat::sample(
                pp.foldable_rs_num_query(*rows)?.min(2 * *rows),
                2 * *rows,
                tr.gen_challenge(),
            );
            let setup_queries = if let Some(t) = t_oracle {
                if t.encoded_cols.is_empty() {
                    let matrix = t_matrix.as_ref().ok_or(Error::InvalidCommitment)?;
                    let mut selected =
                        vec![Vec::with_capacity(t_cols); selection.selected_indices.len()];
                    for column in &matrix.data {
                        let mut message = column.clone();
                        message.resize(*rows, F::zero());
                        let codeword = encode_foldable_circle_rs(&message)?;
                        for (values, index) in selected.iter_mut().zip(&selection.selected_indices)
                        {
                            values.push(codeword[*index]);
                        }
                    }
                    for values in &mut selected {
                        values.resize(t_cols, F::zero());
                    }
                    selected
                        .into_iter()
                        .zip(&selection.selected_indices)
                        .map(|(row, index)| {
                            Ok(RowQuery {
                                row,
                                path: t
                                    .col_tree
                                    .generate_proof(*index)
                                    .map_err(|_| Error::InvalidCommitment)?,
                            })
                        })
                        .collect::<Result<Vec<_>, Error>>()?
                } else {
                    self.column_queries(&t.encoded_cols, &t.col_tree, &selection.selected_indices)?
                }
            } else {
                Vec::new()
            };
            let w_queries = self.column_queries(
                &oracle.encoded_cols,
                &oracle.col_tree,
                &selection.selected_indices,
            )?;
            let iota = if t_cols > 0 {
                merged_products(&[&setup_queries, &w_queries], &right)?
            } else {
                query_products(&w_queries, &right)
            };
            bind_values(&iota, tr, false)?;
            let (g, next_eval) = self.plain_carry_prover(
                pp,
                false,
                &selection,
                &iota,
                &next_entries,
                value,
                &left,
                tr,
            )?;
            rs_gen_reduce::prove_generator_claim(&g, tr)?;
            rounds.push(RsRound {
                next_w_root: next_oracle.commitment.root.clone(),
                setup_queries,
                w_queries,
            });
            *cols = next_entries.len() / next_rows;
            *rows = next_rows;
            *entries = next_entries;
            *oracle = next_oracle;
            *w_eval = next_eval;
            t_claim = None;
        }
        Ok(rounds)
    }

    fn rs_tail_verifier(
        &self,
        pp: &BrakedownPP<F, C, H>,
        rounds: &[RsRound<F, C>],
        root: &mut C::InnerDigest,
        rows: &mut usize,
        cols: &mut usize,
        w_eval: &mut EvalWithPointVec<F>,
        mut t_claim: Option<MatrixClaim<F>>,
        tr: &mut Transcript<F>,
    ) -> Result<(), Error> {
        let mut round_index = 0;
        while rows.checked_mul(*cols).ok_or(Error::EncodingError)? > BASE_ENTRIES
            || t_claim.is_some()
        {
            let round = rounds.get(round_index).ok_or(Error::InvalidCommitment)?;
            round_index += 1;
            let t_cols = if t_claim.is_some() {
                gen_reduce::incoming_t_cols_for_level::<F, C, H>(pp, pp.a_mats.len())?
                    .next_power_of_two()
            } else {
                0
            };
            let setup_root = if t_cols > 0 {
                let root = pp
                    .joint_setup_roots
                    .as_ref()
                    .and_then(|r| r.get(&pp.a_mats.len()))
                    .ok_or(Error::InvalidCommitment)?;
                bind_item(root, tr, true)?;
                Some(root)
            } else {
                None
            };
            let w_claim = decide::vector_claim_to_matrix_claim(w_eval, *rows, *cols)?;
            let claims = rs_joint_claims(t_claim.as_ref(), &w_claim, t_cols)?;
            let total_cols = t_cols + *cols;
            let reduced = MultiEval::new(
                claims,
                rows.ilog2() as usize,
                total_cols.next_power_of_two().ilog2() as usize,
            )
            .verify_as_subprotocol(tr);
            let (value, left, right) = opening(&reduced, *rows, total_cols)?;
            bind_item(&round.next_w_root, tr, true)?;
            let selection = SelectMat::sample(
                pp.foldable_rs_num_query(*rows)?.min(2 * *rows),
                2 * *rows,
                recursive::read_challenge(tr)?,
            );
            if let Some(root) = setup_root {
                self.verify_queries(
                    &round.setup_queries,
                    &selection.selected_indices,
                    t_cols,
                    2 * *rows,
                    root,
                )?;
            } else if !round.setup_queries.is_empty() {
                return Err(Error::InvalidCommitment);
            }
            self.verify_queries(
                &round.w_queries,
                &selection.selected_indices,
                *cols,
                2 * *rows,
                root,
            )?;
            let iota = if t_cols > 0 {
                merged_products(&[&round.setup_queries, &round.w_queries], &right)?
            } else {
                query_products(&round.w_queries, &right)
            };
            bind_values(&iota, tr, true)?;
            let (g, next_eval) =
                self.plain_carry_verifier(false, *rows, &selection, &iota, value, &left, tr)?;
            if !rs_gen_reduce::verify_generator_claim(&g, tr)? {
                return Err(Error::InvalidCommitment);
            }
            let next_rows = self.rs_next_rows(*rows)?;
            *cols = *rows / next_rows;
            *rows = next_rows;
            *root = round.next_w_root.clone();
            *w_eval = next_eval;
            t_claim = None;
        }
        if round_index != rounds.len() {
            return Err(Error::InvalidCommitment);
        }
        Ok(())
    }

    fn rs_next_rows(&self, rows: usize) -> Result<usize, Error> {
        let factor = 1usize
            .checked_shl(self.stride as u32)
            .and_then(|x| x.checked_mul(self.alpha_inv))
            .ok_or(Error::EncodingError)?;
        Ok(if rows <= BASE_ENTRIES {
            rows
        } else {
            rows / factor.min(rows)
        })
    }
}

fn bind_values<F: PrimeField>(values: &[F], tr: &mut Transcript<F>, read: bool) -> Result<(), Error>
where
    F: Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    for value in values {
        if read {
            if recursive::read_response(tr)? != *value {
                return Err(Error::InvalidCommitment);
            }
        } else {
            tr.push_response(*value);
        }
    }
    Ok(())
}

/// Canonical byte chunks smaller than the field modulus bind every digest bit.
fn bind_item<F, T>(item: &T, tr: &mut Transcript<F>, read: bool) -> Result<(), Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize,
    T: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::InvalidCommitment)?;
    bind_values(&[F::from(bytes.len() as u64)], tr, read)?;
    let chunk = (F::MODULUS_BIT_SIZE as usize - 1) / 8;
    if chunk == 0 {
        return Err(Error::EncodingError);
    }
    for part in bytes.chunks(chunk) {
        bind_values(&[F::from_le_bytes_mod_order(part)], tr, read)?;
    }
    Ok(())
}

fn checked_transcript<F>(events: &[(bool, F)]) -> Result<Transcript<F>, Error>
where
    F: PrimeField + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    let mut tr = Transcript::new(F::from(DOMAIN));
    for &(challenge, value) in events {
        if challenge {
            if tr.gen_challenge() != value {
                return Err(Error::InvalidCommitment);
            }
        } else {
            tr.push_response(value);
        }
    }
    tr.reset_pointer();
    Ok(tr)
}

fn query_products<F: PrimeField, C: Config + Sync>(
    queries: &[RowQuery<F, C>],
    right: &[F],
) -> Vec<F> {
    queries
        .iter()
        .map(|q| linear::inner_product_slice(&q.row, right))
        .collect()
}
fn merged_products<F: PrimeField, C: Config + Sync>(
    groups: &[&Vec<RowQuery<F, C>>],
    right: &[F],
) -> Result<Vec<F>, Error> {
    let count = groups.first().map_or(0, |g| g.len());
    if count == 0 || groups.iter().any(|g| g.len() != count) {
        return Err(Error::InvalidCommitment);
    }
    (0..count)
        .map(|i| {
            let mut offset = 0;
            let mut value = F::zero();
            for group in groups {
                let row = &group[i].row;
                if offset + row.len() > right.len() {
                    return Err(Error::InvalidCommitment);
                }
                value += linear::inner_product_slice(row, &right[offset..offset + row.len()]);
                offset += row.len();
            }
            if offset != right.len() {
                return Err(Error::InvalidCommitment);
            }
            Ok(value)
        })
        .collect()
}
fn fold_columns<F: PrimeField + Send + Sync>(columns: &[&[F]], rows: usize, right: &[F]) -> Vec<F> {
    let mut folded = vec![F::zero(); rows];
    #[cfg(feature = "parallel")]
    folded
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(chunk, out)| {
            let start = chunk * 4096;
            for (column, weight) in columns.iter().zip(right) {
                for (index, target) in out.iter_mut().enumerate() {
                    if let Some(value) = column.get(start + index) {
                        *target += *value * weight;
                    }
                }
            }
        });
    #[cfg(not(feature = "parallel"))]
    for (column, weight) in columns.iter().zip(right) {
        for (target, value) in folded.iter_mut().zip(*column) {
            *target += *value * weight;
        }
    }
    folded
}
fn opening<F: PrimeField>(
    reduced: &atomic_proof::MultiEvalReduction<F>,
    rows: usize,
    cols: usize,
) -> Result<(F, Vec<F>, Vec<F>), Error> {
    let col_log = cols.next_power_of_two().ilog2() as usize;
    if !reduced.ok || reduced.reduced.point.len() != col_log + rows.ilog2() as usize {
        return Err(Error::InvalidCommitment);
    }
    Ok((
        reduced.reduced.value,
        reduced.reduced.point[col_log..].to_vec(),
        xi::xi_prefix_from_challenges(&reduced.reduced.point[..col_log], cols),
    ))
}
fn append_matrix_claim<F: PrimeField>(
    claims: &mut Vec<EvalClaim<F>>,
    claim: &MatrixClaim<F>,
    offset: usize,
    cols: usize,
) {
    let mut weights = vec![F::zero(); offset];
    weights.extend(xi::xi_prefix_from_challenges(&claim.right_point, cols));
    claims.push(EvalClaim {
        value: claim.value,
        row_point: claim.left_point.clone(),
        col_weight: weights,
    });
}
fn joint_claims<F: PrimeField>(
    pt: &atomic_proof::MultiEvalReduction<F>,
    t: Option<&MatrixClaim<F>>,
    w: &MatrixClaim<F>,
    rows: usize,
    t_cols: usize,
    hs_cols: usize,
) -> Result<Vec<EvalClaim<F>>, Error> {
    let (value, row_point, right) = opening(pt, rows, hs_cols)?;
    let mut col_weight = vec![F::zero(); t_cols];
    col_weight.extend(right);
    let mut claims = vec![EvalClaim {
        value,
        row_point,
        col_weight,
    }];
    if let Some(t) = t {
        append_matrix_claim(&mut claims, t, 0, t_cols);
    } else if t_cols != 0 {
        return Err(Error::InvalidCommitment);
    }
    append_matrix_claim(
        &mut claims,
        w,
        t_cols + hs_cols,
        1usize << w.right_point.len(),
    );
    Ok(claims)
}
fn rs_joint_claims<F: PrimeField>(
    t: Option<&MatrixClaim<F>>,
    w: &MatrixClaim<F>,
    t_cols: usize,
) -> Result<Vec<EvalClaim<F>>, Error> {
    let mut claims = Vec::new();
    if let Some(t) = t {
        append_matrix_claim(&mut claims, t, 0, t_cols);
    } else if t_cols != 0 {
        return Err(Error::InvalidCommitment);
    }
    append_matrix_claim(&mut claims, w, t_cols, 1usize << w.right_point.len());
    Ok(claims)
}

#[cfg(test)]
#[path = "single_instance_tests.rs"]
mod tests;
