use ark_crypto_primitives::{
    crh::CRHScheme,
    merkle_tree::{Config, LeafParam, MerkleTree, Path, TwoToOneParam},
    sponge::{Absorb, CryptographicSponge},
};
use ark_ff::PrimeField;
use ark_serialize::CanonicalSerialize;
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use ark_std::{borrow::Borrow, marker::PhantomData, rand::RngCore};
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    brakefold::queries_for_relative_distance,
    code::{BrakedownCode, BrakedownPP},
    qafold::{qa_distance_bound, QaCode, QaDistanceBound},
};

pub struct BrakedownPC<F: PrimeField, C: Config, H: CRHScheme> {
    _phantom: PhantomData<(F, C, H)>,
}

/// Ligero-style row-column PCS using a rate-configurable QA code.
pub struct QaLigeroPC<F: PrimeField, C: Config, H: CRHScheme> {
    _phantom: PhantomData<(F, C, H)>,
}

/// Public parameters for a Ligero-style PCS backed by one QA code.
#[derive(Clone, Debug)]
pub struct QaLigeroPP<F: PrimeField> {
    /// QA code used to encode every witness column and the verifier vector.
    pub code: QaCode<F>,
    /// Number of queried encoded rows.
    pub num_query: usize,
    /// Guaranteed relative distance used to derive `num_query`.
    pub distance_bound: QaDistanceBound,
    /// Number of rows in the unencoded witness matrix.
    pub n_rows: usize,
    /// Number of columns in the unencoded witness matrix.
    pub n_cols: usize,
    /// Soundness target used for the finite-length distance and query bounds.
    pub security_bits: usize,
}

impl<F> QaLigeroPP<F>
where
    F: PrimeField + Send + Sync,
{
    /// Selects a power-of-two row-column layout and samples its systematic QA code.
    pub fn setup<R: RngCore>(
        witness_len: usize,
        rate_inv: usize,
        security_bits: usize,
        rng: &mut R,
    ) -> Result<Self, Error> {
        let (n_rows, n_cols, num_query, distance_bound) =
            qa_ligero_matrix_dimensions::<F>(witness_len, rate_inv, security_bits)?;
        let code = QaCode::sample_systematic(n_rows, rate_inv, rng)?;
        Ok(Self {
            code,
            num_query,
            distance_bound,
            n_rows,
            n_cols,
            security_bits,
        })
    }
}

/// Chooses the exact power-of-two layout minimizing the transmitted field elements.
fn qa_ligero_matrix_dimensions<F: PrimeField>(
    witness_len: usize,
    rate_inv: usize,
    security_bits: usize,
) -> Result<(usize, usize, usize, QaDistanceBound), Error> {
    if witness_len == 0
        || !witness_len.is_power_of_two()
        || rate_inv <= 1
        || !rate_inv.is_power_of_two()
        || security_bits == 0
    {
        return Err(Error::EncodingError);
    }

    let log_witness = witness_len.ilog2() as usize;
    let mut best = None::<(u128, usize, usize, usize, QaDistanceBound)>;
    for row_log in 0..=log_witness {
        let n_rows = 1usize
            .checked_shl(row_log as u32)
            .ok_or(Error::EncodingError)?;
        let n_cols = witness_len / n_rows;
        let Ok(distance_bound) = qa_distance_bound::<F>(n_rows, rate_inv, security_bits) else {
            continue;
        };
        let available_rows = n_rows.checked_mul(rate_inv).ok_or(Error::EncodingError)?;
        let num_query =
            queries_for_relative_distance(security_bits, distance_bound.relative_distance)?
                .min(available_rows);
        let transmitted_fields = n_rows as u128 + num_query as u128 * n_cols as u128;
        let candidate = (
            transmitted_fields,
            n_rows,
            n_cols,
            num_query,
            distance_bound,
        );
        if best
            .as_ref()
            .map_or(true, |current| candidate.0 < current.0)
        {
            best = Some(candidate);
        }
    }

    best.map(|(_, n_rows, n_cols, num_query, distance_bound)| {
        (n_rows, n_cols, num_query, distance_bound)
    })
    .ok_or_else(|| {
        Error::InvalidParameters("no QA-code row-column layout meets the requested security".into())
    })
}

#[derive(Clone, Debug)]
pub struct BrakedownCommitment<C: Config> {
    pub n_rows: usize,
    pub n_cols: usize,
    pub n_ext_cols: usize,
    pub root: C::InnerDigest,
}

#[derive(Clone)]
pub struct BrakedownCommitmentState<F: PrimeField, C: Config, H: CRHScheme> {
    pub coeffs: Vec<F>,
    pub encoded_cols: Vec<Vec<F>>,
    pub leaves: Vec<H::Output>,
    pub col_tree: MerkleTree<C>,
}

#[derive(Clone, Debug)]
pub struct BrakedownProof<F: PrimeField, C: Config> {
    pub paths: Vec<Path<C>>,
    pub v: Vec<F>,
    pub columns: Vec<Vec<F>>,
}

/// Extracts one column from row-major matrix storage.
fn row_major_col<F: PrimeField>(entries: &[F], n_rows: usize, n_cols: usize, col: usize) -> Vec<F> {
    assert_eq!(entries.len(), n_rows * n_cols, "matrix dimension mismatch");
    (0..n_rows).map(|row| entries[row * n_cols + col]).collect()
}

/// Extracts one logical row from separately encoded columns.
fn encoded_row<F: PrimeField>(encoded_cols: &[Vec<F>], row: usize) -> Vec<F> {
    encoded_cols.iter().map(|col| col[row]).collect()
}

/// Validates encoded column count and codeword lengths.
fn validate_encoded_cols<F: PrimeField>(
    encoded_cols: &[Vec<F>],
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    encoded_cols.len() == expected_cols && encoded_cols.iter().all(|col| col.len() == expected_rows)
}

/// Derives Brakedown matrix dimensions from the public parameters.
fn brakedown_matrix_dimensions<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    witness_len: usize,
) -> Result<(usize, usize), Error>
where
    F: PrimeField + Send + Sync,
    C: Config,
    H: CRHScheme,
{
    let (default_cols, legal_message_len) = pp.matrix_dimensions();
    let default_matrix_len = default_cols
        .checked_mul(legal_message_len)
        .ok_or(Error::EncodingError)?;
    if witness_len == 0 || !witness_len.is_power_of_two() || witness_len > default_matrix_len {
        return Err(Error::EncodingError);
    }

    let Some(query_power) = pp.num_query.checked_next_power_of_two() else {
        return Err(Error::EncodingError);
    };
    let Some(quotient) = witness_len.checked_div(query_power) else {
        return Err(Error::EncodingError);
    };
    if quotient == 0
        || quotient.checked_mul(query_power) != Some(witness_len)
        || !quotient.is_power_of_two()
    {
        return Ok((legal_message_len, default_cols));
    }

    let quotient_log = quotient.ilog2() as usize;
    if quotient_log % 2 != 0 {
        return Ok((legal_message_len, default_cols));
    }

    let mut n_cols = 1usize
        .checked_shl((quotient_log / 2) as u32)
        .ok_or(Error::EncodingError)?;
    let mut n_rows = n_cols
        .checked_mul(query_power)
        .ok_or(Error::EncodingError)?;

    while n_rows != legal_message_len {
        if n_rows < legal_message_len || n_rows % 2 != 0 {
            return Ok((legal_message_len, default_cols));
        }
        n_rows /= 2;
        n_cols = n_cols.checked_mul(2).ok_or(Error::EncodingError)?;
    }

    if n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)? != witness_len {
        return Err(Error::EncodingError);
    }
    Ok((n_rows, n_cols))
}

/// Multiplies a row-major matrix by a column-weight vector.
fn row_major_col_mul<F: PrimeField + Send + Sync>(
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
    right: &[F],
) -> Vec<F> {
    assert_eq!(entries.len(), n_rows * n_cols, "matrix dimension mismatch");
    assert_eq!(right.len(), n_cols, "right vector length mismatch");
    #[cfg(feature = "parallel")]
    {
        return entries
            .par_chunks(n_cols)
            .map(|row| inner_product(row, right))
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    entries
        .chunks(n_cols)
        .map(|row| inner_product(row, right))
        .collect()
}

#[cfg(test)]
/// Multiplies row weights by a row-major matrix.
fn row_major_row_mul<F: PrimeField + Send + Sync>(
    entries: &[F],
    n_rows: usize,
    n_cols: usize,
    left: &[F],
) -> Vec<F> {
    assert_eq!(entries.len(), n_rows * n_cols, "matrix dimension mismatch");
    assert_eq!(left.len(), n_rows, "left vector length mismatch");
    #[cfg(feature = "parallel")]
    {
        return (0..n_cols)
            .into_par_iter()
            .map(|col| {
                left.iter()
                    .enumerate()
                    .map(|(row, scalar)| *scalar * entries[row * n_cols + col])
                    .sum()
            })
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    (0..n_cols)
        .map(|col| {
            left.iter()
                .enumerate()
                .map(|(row, scalar)| *scalar * entries[row * n_cols + col])
                .sum()
        })
        .collect()
}

impl<F, C, H> BrakedownPC<F, C, H>
where
    F: PrimeField + Absorb + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Send + Sync,
    LeafParam<C>: Sync,
    TwoToOneParam<C>: Sync,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Sync,
    Vec<F>: Borrow<H::Input>,
{
    /// Returns the logical row and column dimensions of the matrix.
    pub fn matrix_dimensions(
        pp: &BrakedownPP<F, C, H>,
        witness_len: usize,
    ) -> Result<(usize, usize), Error> {
        brakedown_matrix_dimensions(pp, witness_len)
    }

    /// Commits to the encoded witness and returns the prover-side state.
    pub fn commit(
        pp: &BrakedownPP<F, C, H>,
        coeffs: &[F],
        leaf_hash_param: &LeafParam<C>,
        two_to_one_hash_param: &TwoToOneParam<C>,
        col_hash_params: &H::Parameters,
    ) -> Result<(BrakedownCommitment<C>, BrakedownCommitmentState<F, C, H>), Error> {
        #[cfg(feature = "std")]
        let timings_enabled = std::env::var_os("BRAKEFOLD_TIMINGS").is_some();
        #[cfg(feature = "std")]
        let mut timer = std::time::Instant::now();

        if coeffs.is_empty() || !coeffs.len().is_power_of_two() {
            return Err(Error::EncodingError);
        }

        let (n_rows, n_cols) = Self::matrix_dimensions(pp, coeffs.len())?;
        if !n_rows.is_power_of_two() || !n_cols.is_power_of_two() {
            return Err(Error::InvalidNumberOfVariables);
        }
        let matrix_len = n_rows.checked_mul(n_cols).ok_or(Error::EncodingError)?;
        if coeffs.len() > matrix_len {
            return Err(Error::EncodingError);
        }

        let mut padded_coeffs = coeffs.to_vec();
        padded_coeffs.resize(matrix_len, F::zero());
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Brakedown commit timing: build input matrix {:.6} s",
                timer.elapsed().as_secs_f64()
            );
            timer = std::time::Instant::now();
        }

        #[cfg(feature = "parallel")]
        let encoded_cols = (0..n_cols)
            .into_par_iter()
            .map(|col| {
                BrakedownCode::<F, C, H>::encode_serial_projection(
                    &row_major_col(&padded_coeffs, n_rows, n_cols, col),
                    pp,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let encoded_cols = (0..n_cols)
            .map(|col| {
                BrakedownCode::<F, C, H>::encode(
                    &row_major_col(&padded_coeffs, n_rows, n_cols, col),
                    pp,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let n_ext_cols = encoded_cols.first().map_or(0, Vec::len);
        if !validate_encoded_cols(&encoded_cols, n_ext_cols, n_cols) {
            return Err(Error::EncodingError);
        }
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Brakedown commit timing: encode columns {:.6} s",
                timer.elapsed().as_secs_f64()
            );
            timer = std::time::Instant::now();
        }

        #[cfg(feature = "parallel")]
        let leaves = (0..n_ext_cols)
            .into_par_iter()
            .map(|row| {
                H::evaluate(col_hash_params, encoded_row(&encoded_cols, row))
                    .map_err(|_| Error::HashingError)
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let leaves = (0..n_ext_cols)
            .map(|row| {
                H::evaluate(col_hash_params, encoded_row(&encoded_cols, row))
                    .map_err(|_| Error::HashingError)
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Brakedown commit timing: hash leaves {:.6} s",
                timer.elapsed().as_secs_f64()
            );
            timer = std::time::Instant::now();
        }

        let mut merkle_leaves = leaves
            .clone()
            .into_iter()
            .map(Into::into)
            .collect::<Vec<C::Leaf>>();
        let col_tree =
            create_merkle_tree::<C>(&mut merkle_leaves, leaf_hash_param, two_to_one_hash_param)?;
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Brakedown commit timing: build Merkle tree {:.6} s",
                timer.elapsed().as_secs_f64()
            );
            timer = std::time::Instant::now();
        }

        let commitment = BrakedownCommitment {
            n_rows,
            n_cols,
            n_ext_cols,
            root: col_tree.root(),
        };
        let state = BrakedownCommitmentState {
            coeffs: padded_coeffs,
            encoded_cols,
            leaves,
            col_tree,
        };
        #[cfg(feature = "std")]
        if timings_enabled {
            println!(
                "Brakedown commit timing: build state {:.6} s",
                timer.elapsed().as_secs_f64()
            );
        }

        Ok((commitment, state))
    }

    /// Produces an opening proof for the committed polynomial or matrix.
    pub fn open<S: CryptographicSponge>(
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakedownCommitment<C>,
        point: &[F],
        sponge: &mut S,
        state: &BrakedownCommitmentState<F, C, H>,
    ) -> Result<BrakedownProof<F, C>, Error> {
        if state.coeffs.len() != commitment.n_rows * commitment.n_cols
            || !validate_encoded_cols(
                &state.encoded_cols,
                commitment.n_ext_cols,
                commitment.n_cols,
            )
        {
            return Err(Error::IncorrectCommitmentSize {
                encountered: state.encoded_cols.first().map_or(0, Vec::len),
                expected: commitment.n_ext_cols,
            });
        }

        let (col_weights, _) = tensor(point, commitment.n_cols, commitment.n_rows)?;
        absorb_serialized(sponge, &commitment.root)?;
        sponge.absorb(&point.to_vec());

        let v = row_major_col_mul(
            &state.coeffs,
            commitment.n_rows,
            commitment.n_cols,
            &col_weights,
        );
        sponge.absorb(&v);
        let indices = get_indices_from_sponge(commitment.n_ext_cols, pp.num_query, sponge)?;

        #[cfg(feature = "parallel")]
        let proof_items = indices
            .par_iter()
            .map(|index| {
                Ok((
                    encoded_row(&state.encoded_cols, *index),
                    state
                        .col_tree
                        .generate_proof(*index)
                        .map_err(|_| Error::TranscriptError)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let proof_items = indices
            .iter()
            .map(|index| {
                Ok((
                    encoded_row(&state.encoded_cols, *index),
                    state
                        .col_tree
                        .generate_proof(*index)
                        .map_err(|_| Error::TranscriptError)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (rows, paths) = proof_items.into_iter().unzip();

        Ok(BrakedownProof {
            paths,
            v,
            columns: rows,
        })
    }

    /// Verifies the supplied opening proof and claimed evaluation.
    pub fn verify<S: CryptographicSponge>(
        pp: &BrakedownPP<F, C, H>,
        commitment: &BrakedownCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakedownProof<F, C>,
        sponge: &mut S,
        leaf_hash_param: &LeafParam<C>,
        two_to_one_hash_param: &TwoToOneParam<C>,
        col_hash_params: &H::Parameters,
    ) -> Result<bool, Error>
    where
        C::LeafDigest: Clone + PartialEq,
        C::InnerDigest: Clone + PartialEq,
    {
        let (col_weights, row_weights) = tensor(point, commitment.n_cols, commitment.n_rows)?;

        absorb_serialized(sponge, &commitment.root)?;
        sponge.absorb(&point.to_vec());
        sponge.absorb(&proof.v);
        let indices = get_indices_from_sponge(commitment.n_ext_cols, pp.num_query, sponge)?;

        if proof.columns.len() != indices.len() || proof.paths.len() != indices.len() {
            return Err(Error::IncorrectCommitmentSize {
                encountered: proof.columns.len().min(proof.paths.len()),
                expected: indices.len(),
            });
        }

        #[cfg(feature = "parallel")]
        indices
            .par_iter()
            .enumerate()
            .try_for_each(|(proof_index, matrix_index)| {
                verify_queried_row::<F, C, H>(
                    &proof.columns[proof_index],
                    &proof.paths[proof_index],
                    *matrix_index,
                    commitment.n_cols,
                    &commitment.root,
                    leaf_hash_param,
                    two_to_one_hash_param,
                    col_hash_params,
                )
            })?;
        #[cfg(not(feature = "parallel"))]
        {
            for (proof_index, matrix_index) in indices.iter().enumerate() {
                verify_queried_row::<F, C, H>(
                    &proof.columns[proof_index],
                    &proof.paths[proof_index],
                    *matrix_index,
                    commitment.n_cols,
                    &commitment.root,
                    leaf_hash_param,
                    two_to_one_hash_param,
                    col_hash_params,
                )?;
            }
        }

        let encoded_v = BrakedownCode::<F, C, H>::encode(&proof.v, pp)?;
        #[cfg(feature = "parallel")]
        indices
            .par_iter()
            .enumerate()
            .try_for_each(|(proof_index, matrix_index)| {
                if inner_product(&col_weights, &proof.columns[proof_index])
                    != encoded_v[*matrix_index]
                {
                    return Err(Error::InvalidCommitment);
                }
                Ok(())
            })?;
        #[cfg(not(feature = "parallel"))]
        {
            for (proof_index, matrix_index) in indices.iter().enumerate() {
                if inner_product(&col_weights, &proof.columns[proof_index])
                    != encoded_v[*matrix_index]
                {
                    return Err(Error::InvalidCommitment);
                }
            }
        }

        Ok(inner_product(&row_weights, &proof.v) == value)
    }
}

impl<F, C, H> QaLigeroPC<F, C, H>
where
    F: PrimeField + Absorb + Send + Sync,
    C: Config + Sync,
    C::Leaf: Default + Clone + Send + Sync + AsRef<C::Leaf>,
    C::LeafDigest: Send + Sync,
    C::InnerDigest: CanonicalSerialize + Send + Sync,
    LeafParam<C>: Sync,
    TwoToOneParam<C>: Sync,
    H: CRHScheme + Sync,
    H::Output: Clone + Into<C::Leaf> + Send,
    H::Parameters: Sync,
    Vec<F>: Borrow<H::Input>,
{
    /// Returns the witness matrix dimensions selected during setup.
    pub fn matrix_dimensions(pp: &QaLigeroPP<F>) -> (usize, usize) {
        (pp.n_rows, pp.n_cols)
    }

    /// Commits to every QA-encoded witness column and its Merkle tree.
    pub fn commit(
        pp: &QaLigeroPP<F>,
        coeffs: &[F],
        leaf_hash_param: &LeafParam<C>,
        two_to_one_hash_param: &TwoToOneParam<C>,
        col_hash_params: &H::Parameters,
    ) -> Result<(BrakedownCommitment<C>, BrakedownCommitmentState<F, C, H>), Error> {
        let matrix_len = pp
            .n_rows
            .checked_mul(pp.n_cols)
            .ok_or(Error::EncodingError)?;
        if coeffs.len() != matrix_len
            || !pp.n_rows.is_power_of_two()
            || !pp.n_cols.is_power_of_two()
            || pp.code.message_len() != pp.n_rows
        {
            return Err(Error::EncodingError);
        }

        let encode_column = |col| {
            let message = row_major_col(coeffs, pp.n_rows, pp.n_cols, col);
            let mut encoded = vec![F::zero(); pp.code.codeword_len()?];
            encoded[..message.len()].copy_from_slice(&message);
            pp.code.encode_in_place_serial(&mut encoded)?;
            Ok(encoded)
        };
        #[cfg(feature = "parallel")]
        let encoded_cols = (0..pp.n_cols)
            .into_par_iter()
            .map(encode_column)
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let encoded_cols = (0..pp.n_cols)
            .map(encode_column)
            .collect::<Result<Vec<_>, Error>>()?;
        let n_ext_cols = pp.code.codeword_len()?;
        if !validate_encoded_cols(&encoded_cols, n_ext_cols, pp.n_cols) {
            return Err(Error::EncodingError);
        }

        #[cfg(feature = "parallel")]
        let leaves = (0..n_ext_cols)
            .into_par_iter()
            .map(|row| {
                H::evaluate(col_hash_params, encoded_row(&encoded_cols, row))
                    .map_err(|_| Error::HashingError)
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let leaves = (0..n_ext_cols)
            .map(|row| {
                H::evaluate(col_hash_params, encoded_row(&encoded_cols, row))
                    .map_err(|_| Error::HashingError)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut merkle_leaves = leaves
            .clone()
            .into_iter()
            .map(Into::into)
            .collect::<Vec<C::Leaf>>();
        let col_tree =
            create_merkle_tree::<C>(&mut merkle_leaves, leaf_hash_param, two_to_one_hash_param)?;
        let commitment = BrakedownCommitment {
            n_rows: pp.n_rows,
            n_cols: pp.n_cols,
            n_ext_cols,
            root: col_tree.root(),
        };
        let state = BrakedownCommitmentState {
            coeffs: coeffs.to_vec(),
            encoded_cols,
            leaves,
            col_tree,
        };
        Ok((commitment, state))
    }

    /// Produces the Ligero-style row queries and Merkle authentication paths.
    pub fn open<S: CryptographicSponge>(
        pp: &QaLigeroPP<F>,
        commitment: &BrakedownCommitment<C>,
        point: &[F],
        sponge: &mut S,
        state: &BrakedownCommitmentState<F, C, H>,
    ) -> Result<BrakedownProof<F, C>, Error> {
        if commitment.n_rows != pp.n_rows
            || commitment.n_cols != pp.n_cols
            || commitment.n_ext_cols != pp.code.codeword_len()?
            || state.coeffs.len() != commitment.n_rows * commitment.n_cols
            || !validate_encoded_cols(
                &state.encoded_cols,
                commitment.n_ext_cols,
                commitment.n_cols,
            )
        {
            return Err(Error::IncorrectCommitmentSize {
                encountered: state.encoded_cols.first().map_or(0, Vec::len),
                expected: commitment.n_ext_cols,
            });
        }

        let (col_weights, _) = tensor(point, commitment.n_cols, commitment.n_rows)?;
        absorb_serialized(sponge, &commitment.root)?;
        sponge.absorb(&point.to_vec());
        let v = row_major_col_mul(
            &state.coeffs,
            commitment.n_rows,
            commitment.n_cols,
            &col_weights,
        );
        sponge.absorb(&v);
        let indices = get_indices_from_sponge(commitment.n_ext_cols, pp.num_query, sponge)?;

        #[cfg(feature = "parallel")]
        let proof_items = indices
            .par_iter()
            .map(|index| {
                Ok((
                    encoded_row(&state.encoded_cols, *index),
                    state
                        .col_tree
                        .generate_proof(*index)
                        .map_err(|_| Error::TranscriptError)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let proof_items = indices
            .iter()
            .map(|index| {
                Ok((
                    encoded_row(&state.encoded_cols, *index),
                    state
                        .col_tree
                        .generate_proof(*index)
                        .map_err(|_| Error::TranscriptError)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (columns, paths) = proof_items.into_iter().unzip();
        Ok(BrakedownProof { paths, v, columns })
    }

    /// Verifies Merkle paths, QA-code consistency, and the final MLE evaluation.
    pub fn verify<S: CryptographicSponge>(
        pp: &QaLigeroPP<F>,
        commitment: &BrakedownCommitment<C>,
        point: &[F],
        value: F,
        proof: &BrakedownProof<F, C>,
        sponge: &mut S,
        leaf_hash_param: &LeafParam<C>,
        two_to_one_hash_param: &TwoToOneParam<C>,
        col_hash_params: &H::Parameters,
    ) -> Result<bool, Error>
    where
        C::LeafDigest: Clone + PartialEq,
        C::InnerDigest: Clone + PartialEq,
    {
        if commitment.n_rows != pp.n_rows
            || commitment.n_cols != pp.n_cols
            || commitment.n_ext_cols != pp.code.codeword_len()?
        {
            return Err(Error::IncorrectCommitmentSize {
                encountered: commitment.n_ext_cols,
                expected: pp.code.codeword_len()?,
            });
        }
        let (col_weights, row_weights) = tensor(point, commitment.n_cols, commitment.n_rows)?;
        absorb_serialized(sponge, &commitment.root)?;
        sponge.absorb(&point.to_vec());
        sponge.absorb(&proof.v);
        let indices = get_indices_from_sponge(commitment.n_ext_cols, pp.num_query, sponge)?;
        if proof.columns.len() != indices.len() || proof.paths.len() != indices.len() {
            return Err(Error::IncorrectCommitmentSize {
                encountered: proof.columns.len().min(proof.paths.len()),
                expected: indices.len(),
            });
        }

        #[cfg(feature = "parallel")]
        indices
            .par_iter()
            .enumerate()
            .try_for_each(|(proof_index, matrix_index)| {
                verify_queried_row::<F, C, H>(
                    &proof.columns[proof_index],
                    &proof.paths[proof_index],
                    *matrix_index,
                    commitment.n_cols,
                    &commitment.root,
                    leaf_hash_param,
                    two_to_one_hash_param,
                    col_hash_params,
                )
            })?;
        #[cfg(not(feature = "parallel"))]
        for (proof_index, matrix_index) in indices.iter().enumerate() {
            verify_queried_row::<F, C, H>(
                &proof.columns[proof_index],
                &proof.paths[proof_index],
                *matrix_index,
                commitment.n_cols,
                &commitment.root,
                leaf_hash_param,
                two_to_one_hash_param,
                col_hash_params,
            )?;
        }

        let encoded_v = pp.code.encode(&proof.v)?;
        #[cfg(feature = "parallel")]
        indices
            .par_iter()
            .enumerate()
            .try_for_each(|(proof_index, matrix_index)| {
                if inner_product(&col_weights, &proof.columns[proof_index])
                    != encoded_v[*matrix_index]
                {
                    return Err(Error::InvalidCommitment);
                }
                Ok(())
            })?;
        #[cfg(not(feature = "parallel"))]
        for (proof_index, matrix_index) in indices.iter().enumerate() {
            if inner_product(&col_weights, &proof.columns[proof_index]) != encoded_v[*matrix_index]
            {
                return Err(Error::InvalidCommitment);
            }
        }

        Ok(inner_product(&row_weights, &proof.v) == value)
    }
}

/// Authenticates one queried column value and checks its folded row relation.
fn verify_queried_row<F, C, H>(
    column: &[F],
    path: &Path<C>,
    expected_row: usize,
    expected_cols: usize,
    root: &C::InnerDigest,
    leaf_hash_param: &LeafParam<C>,
    two_to_one_hash_param: &TwoToOneParam<C>,
    col_hash_params: &H::Parameters,
) -> Result<(), Error>
where
    F: PrimeField + Absorb,
    C: Config,
    C::Leaf: Default + Clone + AsRef<C::Leaf>,
    C::LeafDigest: Clone + PartialEq,
    C::InnerDigest: Clone + PartialEq,
    H: CRHScheme,
    H::Output: Clone + Into<C::Leaf>,
    Vec<F>: Borrow<H::Input>,
{
    if column.len() != expected_cols {
        return Err(Error::IncorrectCommitmentSize {
            encountered: column.len(),
            expected: expected_cols,
        });
    }
    if path.leaf_index != expected_row {
        return Err(Error::InvalidCommitment);
    }

    let leaf = H::evaluate(col_hash_params, column.to_vec())
        .map_err(|_| Error::HashingError)?
        .into();
    let ok = path
        .verify(leaf_hash_param, two_to_one_hash_param, root, leaf)
        .map_err(|_| Error::InvalidCommitment)?;
    if !ok {
        return Err(Error::InvalidCommitment);
    }
    Ok(())
}

/// Builds the Merkle tree over encoded Brakedown leaves.
fn create_merkle_tree<C>(
    leaves: &mut Vec<C::Leaf>,
    leaf_hash_param: &LeafParam<C>,
    two_to_one_hash_param: &TwoToOneParam<C>,
) -> Result<MerkleTree<C>, Error>
where
    C: Config,
    C::Leaf: Default + Clone + Send + AsRef<C::Leaf>,
{
    leaves.resize(leaves.len().next_power_of_two(), C::Leaf::default());
    MerkleTree::<C>::new(leaf_hash_param, two_to_one_hash_param, leaves.clone())
        .map_err(|_| Error::HashingError)
}

/// Samples distinct query indices from the verifier sponge.
fn get_indices_from_sponge<S: CryptographicSponge>(
    n: usize,
    t: usize,
    sponge: &mut S,
) -> Result<Vec<usize>, Error> {
    if n == 0 {
        return Err(Error::TranscriptError);
    }

    let bytes_to_squeeze = ((usize::BITS - n.leading_zeros()) as usize).div_ceil(8);
    let mut indices = Vec::with_capacity(t.min(n));
    for _ in 0..t.min(n) {
        let bytes = sponge.squeeze_bytes(bytes_to_squeeze);
        sponge.absorb(&bytes);
        let index = bytes
            .iter()
            .fold(0, |acc, byte| (acc << 8) + *byte as usize)
            % n;
        indices.push(index);
    }
    Ok(indices)
}

/// Combines two coefficient vectors into their tensor product.
fn tensor<F: PrimeField>(
    point: &[F],
    n_cols: usize,
    n_rows: usize,
) -> Result<(Vec<F>, Vec<F>), Error> {
    if !n_cols.is_power_of_two() || !n_rows.is_power_of_two() {
        return Err(Error::InvalidNumberOfVariables);
    }

    let col_log = n_cols.ilog2() as usize;
    let row_log = n_rows.ilog2() as usize;
    if point.len() != col_log + row_log {
        return Err(Error::MismatchedNumVars {
            poly_nv: col_log + row_log,
            point_nv: point.len(),
        });
    }

    Ok((tensor_vec(&point[..col_log]), tensor_vec(&point[col_log..])))
}

/// Builds the multilinear tensor-equality vector for the supplied values.
fn tensor_vec<F: PrimeField>(values: &[F]) -> Vec<F> {
    let mut layer = vec![F::one()];
    for value in values {
        let mut next_layer = Vec::with_capacity(layer.len() * 2);
        for item in &layer {
            next_layer.push(*item * (F::one() - *value));
        }
        for item in &layer {
            next_layer.push(*item * *value);
        }
        layer = next_layer;
    }
    layer
}

/// Computes the field inner product of two equal-length vectors.
fn inner_product<F: PrimeField>(left: &[F], right: &[F]) -> F {
    left.iter()
        .zip(right.iter())
        .map(|(left, right)| *left * *right)
        .sum()
}

/// Serializes an item and absorbs it into the sponge or transcript.
fn absorb_serialized<S, T>(sponge: &mut S, item: &T) -> Result<(), Error>
where
    S: CryptographicSponge,
    T: CanonicalSerialize,
{
    let mut bytes = Vec::new();
    item.serialize_compressed(&mut bytes)
        .map_err(|_| Error::TranscriptError)?;
    sponge.absorb(&bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_crypto_primitives::{
        crh::{CRHScheme, TwoToOneCRHScheme},
        merkle_tree::IdentityDigestConverter,
        sponge::FieldElementSize,
    };
    use ark_ff::{
        fields::{Fp128, MontBackend, MontConfig},
        PrimeField,
    };
    use ark_serialize::CanonicalSerialize;
    use ark_std::{borrow::Borrow, rand::RngCore, test_rng};
    use blake2::Blake2s256;
    use digest::Digest;

    use crate::code::BrakedownPP;

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    pub struct Mersenne127Config;

    type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

    #[derive(Clone, Debug, Default)]
    struct TestSponge {
        state: Vec<u8>,
        counter: u64,
        squeezing: bool,
    }

    impl TestSponge {
        /// Finalizes the absorbed sponge state before squeezing output.
        fn begin_squeeze(&mut self) {
            if self.squeezing {
                return;
            }

            let mut hasher = Blake2s256::new();
            hasher.update(b"brakefold-test-sponge-state");
            hasher.update((self.state.len() as u64).to_le_bytes());
            hasher.update(&self.state);
            self.state = hasher.finalize().to_vec();
            self.counter = 0;
            self.squeezing = true;
        }

        /// Derives the next deterministic output block from the sponge state.
        fn squeeze_block(&mut self) -> Vec<u8> {
            self.begin_squeeze();
            let mut hasher = Blake2s256::new();
            hasher.update(b"brakefold-test-sponge-output");
            hasher.update(&self.state);
            hasher.update(self.counter.to_le_bytes());
            self.counter += 1;
            hasher.finalize().to_vec()
        }
    }

    impl CryptographicSponge for TestSponge {
        type Config = ();

        /// Constructs a new instance from the supplied parameters.
        fn new(_: &Self::Config) -> Self {
            Self::default()
        }

        /// Absorbs structured input into the sponge state.
        fn absorb(&mut self, input: &impl Absorb) {
            let bytes = input.to_sponge_bytes_as_vec();
            self.state
                .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            self.state.extend_from_slice(&bytes);
            self.counter = 0;
            self.squeezing = false;
        }

        /// Squeezes the requested number of bytes from the sponge.
        fn squeeze_bytes(&mut self, num_bytes: usize) -> Vec<u8> {
            let mut out = Vec::with_capacity(num_bytes);
            while out.len() < num_bytes {
                out.extend_from_slice(&self.squeeze_block());
            }
            out.truncate(num_bytes);
            out
        }

        /// Squeezes the requested number of bits from the sponge.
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

        /// Squeezes field elements using full-width field encoding.
        fn squeeze_field_elements<F: PrimeField>(&mut self, num_elements: usize) -> Vec<F> {
            let num_bytes = (F::MODULUS_BIT_SIZE as usize).div_ceil(8);
            (0..num_elements)
                .map(|_| F::from_le_bytes_mod_order(&self.squeeze_bytes(num_bytes)))
                .collect()
        }

        /// Squeezes field elements with caller-provided bit sizes.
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
                    F::from_le_bytes_mod_order(&self.squeeze_bytes(num_bits.div_ceil(8)))
                })
                .collect()
        }
    }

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
    type TestPC = BrakedownPC<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>;
    type TestPP = BrakedownPP<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>;
    type TestQaPC = QaLigeroPC<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>;

    /// Converts a small integer into the test field.
    fn fr(value: u64) -> Fr {
        Fr::from(value)
    }

    #[test]
    /// Covers the `commit_open_verify` regression scenario.
    fn test_commit_open_verify() {
        let mut rng = test_rng();
        let mut pp = TestPP::new(4, 2, 4, 8, 2, 8);
        pp.setup(&mut rng);

        let coeffs = (0..16).map(|idx| fr(idx + 1)).collect::<Vec<_>>();
        let (n_rows, n_cols) = TestPC::matrix_dimensions(&pp, coeffs.len()).unwrap();
        let point_len = n_cols.ilog2() as usize + n_rows.ilog2() as usize;
        let point = (0..point_len)
            .map(|idx| fr((2 * idx + 3) as u64))
            .collect::<Vec<_>>();
        let (col_weights, row_weights) = tensor(&point, n_cols, n_rows).unwrap();
        let mut padded_coeffs = coeffs.clone();
        padded_coeffs.resize(n_rows * n_cols, Fr::from(0u64));
        let value = inner_product(
            &row_major_row_mul(&padded_coeffs, n_rows, n_cols, &row_weights),
            &col_weights,
        );

        let (commitment, state) = TestPC::commit(&pp, &coeffs, &(), &(), &()).unwrap();
        let mut open_sponge = TestSponge::default();
        let proof = TestPC::open(&pp, &commitment, &point, &mut open_sponge, &state).unwrap();
        let mut verify_sponge = TestSponge::default();
        assert!(TestPC::verify(
            &pp,
            &commitment,
            &point,
            value,
            &proof,
            &mut verify_sponge,
            &(),
            &(),
            &(),
        )
        .unwrap());
    }

    #[test]
    /// Covers the `column_encoded_commit_open_verify` regression scenario.
    fn test_column_encoded_commit_open_verify() {
        let num_vars = 10;
        let coeffs = (0..(1usize << num_vars))
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();

        let mut brakefold_setup_rng = test_rng();
        let mut brakefold_pp = TestPP::new(num_vars, 5, 4, 8, 2, 80);
        brakefold_pp.setup(&mut brakefold_setup_rng);
        assert!(!brakefold_pp.a_mats.is_empty());

        let (n_rows, n_cols) = TestPC::matrix_dimensions(&brakefold_pp, coeffs.len()).unwrap();
        let point_len = n_cols.ilog2() as usize + n_rows.ilog2() as usize;
        let point = (0..point_len)
            .map(|idx| fr((idx as u64) * 2 + 3))
            .collect::<Vec<_>>();
        let (col_weights, row_weights) = tensor(&point, n_cols, n_rows).unwrap();
        let mut padded_coeffs = coeffs.clone();
        padded_coeffs.resize(n_rows * n_cols, Fr::from(0u64));
        let expected_value = inner_product(
            &row_major_row_mul(&padded_coeffs, n_rows, n_cols, &row_weights),
            &col_weights,
        );

        let (brakefold_commitment, brakefold_state) =
            TestPC::commit(&brakefold_pp, &coeffs, &(), &(), &()).unwrap();
        assert_eq!(brakefold_commitment.n_rows, n_rows);
        assert_eq!(brakefold_commitment.n_cols, n_cols);

        let encoded_cols = (0..n_cols)
            .map(|col| {
                BrakedownCode::<Fr, MerkleTreeParams, ColHasher<Fr, Blake2s256>>::encode(
                    &row_major_col(&padded_coeffs, n_rows, n_cols, col),
                    &brakefold_pp,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let encoded_len = encoded_cols[0].len();
        assert_eq!(brakefold_commitment.n_ext_cols, encoded_len);
        assert_eq!(brakefold_state.encoded_cols.len(), n_cols);
        for row in 0..encoded_len {
            assert_eq!(
                encoded_row(&brakefold_state.encoded_cols, row),
                encoded_cols.iter().map(|col| col[row]).collect::<Vec<_>>()
            );
        }

        let mut brakefold_open_sponge = TestSponge::default();
        let brakefold_proof = TestPC::open(
            &brakefold_pp,
            &brakefold_commitment,
            &point,
            &mut brakefold_open_sponge,
            &brakefold_state,
        )
        .unwrap();
        let expected_v = row_major_col_mul(&padded_coeffs, n_rows, n_cols, &col_weights);
        assert_eq!(brakefold_proof.v, expected_v);

        let mut index_sponge = TestSponge::default();
        absorb_serialized(&mut index_sponge, &brakefold_commitment.root).unwrap();
        index_sponge.absorb(&point.clone());
        index_sponge.absorb(&expected_v);
        let indices = get_indices_from_sponge(
            brakefold_commitment.n_ext_cols,
            brakefold_pp.num_query,
            &mut index_sponge,
        )
        .unwrap();
        assert_eq!(brakefold_proof.columns.len(), indices.len());
        for (proof_index, matrix_index) in indices.iter().enumerate() {
            assert_eq!(
                brakefold_proof.columns[proof_index],
                encoded_row(&brakefold_state.encoded_cols, *matrix_index)
            );
        }

        let mut brakefold_verify_sponge = TestSponge::default();
        let brakefold_verified = TestPC::verify(
            &brakefold_pp,
            &brakefold_commitment,
            &point,
            expected_value,
            &brakefold_proof,
            &mut brakefold_verify_sponge,
            &(),
            &(),
            &(),
        )
        .unwrap();
        assert!(brakefold_verified);
    }

    #[test]
    /// Covers an end-to-end Ligero-style opening backed by a rate-one-half QA code.
    fn test_qa_ligero_commit_open_verify() {
        let num_vars = 10;
        let coeffs = (0..(1usize << num_vars))
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let mut setup_rng = test_rng();
        let pp = QaLigeroPP::setup(coeffs.len(), 2, 80, &mut setup_rng).unwrap();

        assert_eq!(pp.code.index(), 2);
        assert_eq!(pp.n_rows * pp.n_cols, coeffs.len());
        assert_eq!(pp.code.message_len(), pp.n_rows);
        assert_eq!(pp.code.codeword_len().unwrap(), 2 * pp.n_rows);

        let point = (0..num_vars)
            .map(|idx| fr((idx as u64) * 2 + 3))
            .collect::<Vec<_>>();
        let (col_weights, row_weights) = tensor(&point, pp.n_cols, pp.n_rows).unwrap();
        let expected_value = inner_product(
            &row_major_row_mul(&coeffs, pp.n_rows, pp.n_cols, &row_weights),
            &col_weights,
        );

        let (commitment, state) = TestQaPC::commit(&pp, &coeffs, &(), &(), &()).unwrap();
        let mut open_sponge = TestSponge::default();
        let proof = TestQaPC::open(&pp, &commitment, &point, &mut open_sponge, &state).unwrap();
        let mut verify_sponge = TestSponge::default();
        assert!(TestQaPC::verify(
            &pp,
            &commitment,
            &point,
            expected_value,
            &proof,
            &mut verify_sponge,
            &(),
            &(),
            &(),
        )
        .unwrap());
    }

    #[test]
    /// Rejects a queried QA-code row whose contents no longer match its Merkle path.
    fn test_qa_ligero_rejects_tampered_row() {
        let num_vars = 10;
        let coeffs = (0..(1usize << num_vars))
            .map(|idx| fr(idx as u64 + 1))
            .collect::<Vec<_>>();
        let mut setup_rng = test_rng();
        let pp = QaLigeroPP::setup(coeffs.len(), 2, 80, &mut setup_rng).unwrap();
        let point = (0..num_vars)
            .map(|idx| fr((idx as u64) * 2 + 3))
            .collect::<Vec<_>>();
        let (col_weights, row_weights) = tensor(&point, pp.n_cols, pp.n_rows).unwrap();
        let expected_value = inner_product(
            &row_major_row_mul(&coeffs, pp.n_rows, pp.n_cols, &row_weights),
            &col_weights,
        );

        let (commitment, state) = TestQaPC::commit(&pp, &coeffs, &(), &(), &()).unwrap();
        let mut open_sponge = TestSponge::default();
        let mut proof = TestQaPC::open(&pp, &commitment, &point, &mut open_sponge, &state).unwrap();
        proof.columns[0][0] += fr(1);

        let mut verify_sponge = TestSponge::default();
        assert!(TestQaPC::verify(
            &pp,
            &commitment,
            &point,
            expected_value,
            &proof,
            &mut verify_sponge,
            &(),
            &(),
            &(),
        )
        .is_err());
    }
}
