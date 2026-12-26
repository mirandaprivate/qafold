//! Code-specific helpers for the BrakeFold instantiation.
//!
//! The top opening round starts from the Brakedown distance. Every later round
//! starts from the distance of the rate-compatible Reed--Solomon code. Query
//! counts use the distance remaining after all RF extensions in that round.
//! The module also implements the single packed `H`/`S` layout from Section 6.

use ark_crypto_primitives::{crh::CRHScheme, merkle_tree::Config};
use ark_ff::{BigInteger, PrimeField};
use ark_std::{collections::BTreeMap, vec, vec::Vec};
use composite::protocols::sparse::{RegularSparseMatrix, SparseAuxiliaryWitness, SparseCommit};
use mat::utils::matdef::DenseMatFieldCM;
use poly_commit::Error;

use crate::code::BrakedownPP;

/// The code family used by one BrakeFold opening round.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BrakefoldCodeFamily {
    /// The top-level Brakedown code.
    Brakedown,
    /// A lower-level Reed--Solomon code.
    ReedSolomon,
}

/// Per-round distance and query-count policy for BrakeFold.
#[derive(Clone, Copy, Debug)]
pub struct BrakefoldDistanceSchedule {
    security_bits: usize,
    brakedown_distance: f64,
    rs_rate_inv: usize,
}

impl BrakefoldDistanceSchedule {
    /// Creates the heterogeneous Brakedown/RS schedule used by BrakeFold.
    pub fn new(security_bits: usize, beta_inv: usize, rate_inv: usize) -> Result<Self, Error> {
        if security_bits == 0 || beta_inv == 0 || rate_inv != 2 {
            return Err(Error::EncodingError);
        }
        let brakedown_distance = 1.0 / (beta_inv * rate_inv) as f64;
        validate_relative_distance(brakedown_distance)?;
        Ok(Self {
            security_bits,
            brakedown_distance,
            rs_rate_inv: rate_inv,
        })
    }

    /// Returns the code family used at an opening round.
    pub fn family(&self, round: usize) -> BrakefoldCodeFamily {
        if round == 0 {
            BrakefoldCodeFamily::Brakedown
        } else {
            BrakefoldCodeFamily::ReedSolomon
        }
    }

    /// Returns the base relative distance before RF extensions.
    pub fn base_relative_distance(&self, round: usize, message_len: usize) -> Result<f64, Error> {
        match self.family(round) {
            BrakefoldCodeFamily::Brakedown => Ok(self.brakedown_distance),
            BrakefoldCodeFamily::ReedSolomon => {
                circle_rs_relative_distance(message_len)
            }
        }
    }

    /// Returns the relative distance after this round's RF extensions.
    pub fn relative_distance_after_rf<F: PrimeField>(
        &self,
        round: usize,
        message_len: usize,
        rf_layers: usize,
    ) -> Result<f64, Error> {
        let base_distance = self.base_relative_distance(round, message_len)?;
        let base_codeword_len = message_len
            .checked_mul(self.rs_rate_inv)
            .ok_or(Error::EncodingError)?;
        rf_extended_relative_distance(
            base_distance,
            base_codeword_len,
            rf_layers,
            field_modulus_log2::<F>()?,
            self.security_bits,
        )
    }

    /// Returns the number of row queries after this round's RF extensions.
    pub fn num_queries<F: PrimeField>(
        &self,
        round: usize,
        message_len: usize,
        rf_layers: usize,
        available_rows: usize,
    ) -> Result<usize, Error> {
        if available_rows == 0 {
            return Err(Error::EncodingError);
        }
        let distance = self.relative_distance_after_rf::<F>(round, message_len, rf_layers)?;
        Ok(queries_for_relative_distance(self.security_bits, distance)?.min(available_rows))
    }
}

/// Computes the exact relative distance of an `[n, k]` Reed--Solomon code.
pub fn reed_solomon_relative_distance(message_len: usize, rate_inv: usize) -> Result<f64, Error> {
    if message_len == 0 || rate_inv <= 1 {
        return Err(Error::EncodingError);
    }
    let codeword_len = message_len
        .checked_mul(rate_inv)
        .ok_or(Error::EncodingError)?;
    let minimum_distance = codeword_len - message_len + 1;
    let distance = minimum_distance as f64 / codeword_len as f64;
    validate_relative_distance(distance)?;
    Ok(distance)
}

/// Bounds scalar-coordinate distance of the rate-1/2 Circle-RS encoding.
///
/// A message of k base-field elements represents k/2 extension coefficients.
/// At least k/2 + 1 of the k extension evaluations are nonzero, and each
/// contributes at least one nonzero coordinate to the 2k-element scalar word.
/// For k=1 the encoder repeats its input; the same formula is conservative.
pub fn circle_rs_relative_distance(message_len: usize) -> Result<f64, Error> {
    if message_len == 0 || !message_len.is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let codeword_len = message_len.checked_mul(2).ok_or(Error::EncodingError)?;
    let distance = (message_len / 2 + 1) as f64 / codeword_len as f64;
    validate_relative_distance(distance)?;
    Ok(distance)
}

/// Converts a relative-distance bound into the Section 4 row-query count.
pub fn queries_for_relative_distance(security_bits: usize, distance: f64) -> Result<usize, Error> {
    if security_bits == 0 {
        return Err(Error::EncodingError);
    }
    validate_relative_distance(distance)?;
    let soundness_base = 1.0 - distance / 3.0;
    if !(soundness_base > 0.0 && soundness_base < 1.0) {
        return Err(Error::EncodingError);
    }
    let queries = -(security_bits as f64) / soundness_base.log2();
    if !queries.is_finite() || queries < 0.0 {
        return Err(Error::EncodingError);
    }
    Ok(queries.ceil() as usize)
}

/// Applies the current RF-extension distance bound for a specified layer count.
pub fn rf_extended_relative_distance(
    base_distance: f64,
    base_codeword_len: usize,
    rf_layers: usize,
    field_log2: f64,
    security_bits: usize,
) -> Result<f64, Error> {
    validate_relative_distance(base_distance)?;
    if base_codeword_len == 0
        || !field_log2.is_finite()
        || field_log2 <= 1.001
        || security_bits == 0
    {
        return Err(Error::EncodingError);
    }
    let denominator = field_log2 - 1.001;
    let mut distance = base_distance;
    let mut codeword_len = base_codeword_len;
    for _ in 0..rf_layers {
        let n = codeword_len as f64;
        let zero_bound = (1.0 - distance) * n + 1.0;
        let distance_loss = 1.0 / n
            + (security_bits as f64 + 2.002 * zero_bound + 1.2 * n) / (2.0 * n * denominator);
        distance -= distance_loss;
        if !distance.is_finite() || distance <= 0.0 {
            return Err(Error::InvalidParameters(
                "RF extensions eliminate the available distance bound".into(),
            ));
        }
        codeword_len = codeword_len.checked_mul(2).ok_or(Error::EncodingError)?;
    }
    validate_relative_distance(distance)?;
    Ok(distance)
}

/// Returns the number of standard RF layers for a power-of-two switch ratio.
pub fn rf_layers_for_switch(
    switch_ratio: usize,
    first_packed_switch: bool,
) -> Result<usize, Error> {
    if switch_ratio <= 1 || !switch_ratio.is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let layers = switch_ratio.ilog2() as usize;
    if first_packed_switch {
        layers.checked_add(1).ok_or(Error::EncodingError)
    } else {
        Ok(layers)
    }
}

/// Returns `log_2(|F|)` using the actual prime-field modulus.
pub fn field_modulus_log2<F: PrimeField>() -> Result<f64, Error> {
    let bytes = F::MODULUS.to_bytes_be();
    if bytes.is_empty() {
        return Err(Error::EncodingError);
    }
    let take = bytes.len().min(8);
    let mut leading = 0u64;
    for byte in bytes.iter().take(take) {
        leading = (leading << 8) | u64::from(*byte);
    }
    if leading == 0 {
        return Err(Error::EncodingError);
    }
    let remaining_bits = (bytes.len() - take) * 8;
    Ok((leading as f64).log2() + remaining_bits as f64)
}

fn validate_relative_distance(distance: f64) -> Result<(), Error> {
    if distance.is_finite() && distance > 0.0 && distance < 1.0 {
        Ok(())
    } else {
        Err(Error::EncodingError)
    }
}

/// Dimensions and column offsets of the packed Brakedown auxiliary matrices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedBrakedownLayout {
    /// Number of rows in `H_{d+1}` and `S_{d+1}`.
    pub rows: usize,
    /// Number of rows occupied by sparse levels before final zero padding.
    pub used_rows: usize,
    /// Maximum `A_i` column degree.
    pub a_degree_columns: usize,
    /// Maximum reshaped `B_i` width.
    pub b_degree_columns: usize,
    /// Number of columns in each packed matrix.
    pub columns: usize,
}

impl PackedBrakedownLayout {
    fn from_layers<F: PrimeField>(
        a_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
        b_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
    ) -> Result<Self, Error> {
        validate_layer_keys(a_mats, b_mats)?;
        let top_message_len = a_mats
            .get(&0)
            .map(|matrix| matrix.m)
            .ok_or(Error::EncodingError)?;
        let rows = top_message_len.checked_mul(2).ok_or(Error::EncodingError)?;
        let mut used_rows = 0usize;
        let mut a_degree_columns = 0usize;
        let mut b_degree_columns = 0usize;

        for level in 0..a_mats.len() {
            let a_mat = a_mats.get(&level).ok_or(Error::EncodingError)?;
            let b_mat = b_mats.get(&level).ok_or(Error::EncodingError)?;
            validate_sparse_storage(a_mat)?;
            validate_sparse_storage(b_mat)?;
            let b_entries = b_mat.e.checked_mul(b_mat.m).ok_or(Error::EncodingError)?;
            if a_mat.m == 0 || b_entries % a_mat.m != 0 {
                return Err(Error::EncodingError);
            }
            let b_width = b_entries / a_mat.m;
            if a_mat.n > a_mat.m || b_mat.n > a_mat.m {
                return Err(Error::EncodingError);
            }
            used_rows = used_rows.checked_add(a_mat.m).ok_or(Error::EncodingError)?;
            a_degree_columns = a_degree_columns.max(a_mat.e);
            b_degree_columns = b_degree_columns.max(b_width);
        }
        if used_rows > rows {
            return Err(Error::EncodingError);
        }
        let columns = a_degree_columns
            .checked_mul(2)
            .and_then(|value| {
                b_degree_columns
                    .checked_mul(2)
                    .and_then(|b_columns| value.checked_add(b_columns))
            })
            .and_then(|value| value.checked_add(2))
            .ok_or(Error::EncodingError)?;
        Ok(Self {
            rows,
            used_rows,
            a_degree_columns,
            b_degree_columns,
            columns,
        })
    }

    fn a_values_offset(&self) -> usize {
        0
    }

    fn a_indices_offset(&self) -> usize {
        self.a_degree_columns
    }

    fn a_multiplicity_offset(&self) -> usize {
        self.a_degree_columns * 2
    }

    fn b_values_offset(&self) -> usize {
        self.a_multiplicity_offset() + 1
    }

    fn b_indices_offset(&self) -> usize {
        self.b_values_offset() + self.b_degree_columns
    }

    fn b_multiplicity_offset(&self) -> usize {
        self.b_indices_offset() + self.b_degree_columns
    }
}

/// Returns the packed Brakedown layout for initialized public parameters.
pub fn packed_brakedown_layout<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
) -> Result<PackedBrakedownLayout, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    PackedBrakedownLayout::from_layers(&pp.a_mats, &pp.b_mats)
}

/// Packs all fixed sparse tables into the single setup matrix `H_{d+1}`.
pub fn pack_brakedown_h<F, C, H>(pp: &BrakedownPP<F, C, H>) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    pack_brakedown_h_from_layers(&pp.a_mats, &pp.b_mats)
}

fn pack_brakedown_h_from_layers<F: PrimeField>(
    a_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
    b_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
) -> Result<DenseMatFieldCM<F>, Error> {
    let layout = PackedBrakedownLayout::from_layers(a_mats, b_mats)?;
    let mut columns = vec![vec![F::zero(); layout.rows]; layout.columns];
    let mut row_offset = 0usize;
    for level in 0..a_mats.len() {
        let a_mat = a_mats.get(&level).ok_or(Error::EncodingError)?;
        let b_mat = b_mats.get(&level).ok_or(Error::EncodingError)?;
        copy_degree_rows(
            &a_mat.values,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.a_values_offset(),
        )?;
        copy_degree_rows(
            &a_mat.row_indices,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.a_indices_offset(),
        )?;
        copy_vector(
            &a_mat.multiplicities,
            row_offset,
            a_mat.m,
            &mut columns[layout.a_multiplicity_offset()],
        )?;
        copy_reshaped_columns(
            &b_mat.values,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.b_values_offset(),
        )?;
        copy_reshaped_columns(
            &b_mat.row_indices,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.b_indices_offset(),
        )?;
        copy_vector(
            &b_mat.multiplicities,
            row_offset,
            a_mat.m,
            &mut columns[layout.b_multiplicity_offset()],
        )?;
        row_offset += a_mat.m;
    }
    Ok(DenseMatFieldCM::from_data(columns))
}

/// Packs claim-dependent lookup witnesses into the single matrix `S_{d+1}`.
pub fn pack_brakedown_s_from_witnesses<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    witnesses: &BTreeMap<usize, (SparseAuxiliaryWitness<F>, SparseAuxiliaryWitness<F>)>,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    let refs = witnesses
        .iter()
        .map(|(level, (a, b))| {
            (
                *level,
                (
                    AuxiliaryRef {
                        lookup_values: &a.lookup_values,
                        target_inverse: &a.target_inverse,
                        table_inverse: &a.table_inverse,
                    },
                    AuxiliaryRef {
                        lookup_values: &b.lookup_values,
                        target_inverse: &b.target_inverse,
                        table_inverse: &b.table_inverse,
                    },
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();
    pack_brakedown_s_from_refs(&pp.a_mats, &pp.b_mats, &refs)
}

/// Packs lookup witnesses directly after all sparse commit phases complete.
pub fn pack_brakedown_s_from_commits<F, C, H>(
    pp: &BrakedownPP<F, C, H>,
    commits: &BTreeMap<usize, (SparseCommit<F>, SparseCommit<F>)>,
) -> Result<DenseMatFieldCM<F>, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    let refs = commits
        .iter()
        .map(|(level, (a, b))| {
            (
                *level,
                (
                    AuxiliaryRef {
                        lookup_values: a.lookup_values(),
                        target_inverse: a.target_inverse(),
                        table_inverse: a.table_inverse(),
                    },
                    AuxiliaryRef {
                        lookup_values: b.lookup_values(),
                        target_inverse: b.target_inverse(),
                        table_inverse: b.table_inverse(),
                    },
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();
    pack_brakedown_s_from_refs(&pp.a_mats, &pp.b_mats, &refs)
}

#[derive(Clone, Copy)]
struct AuxiliaryRef<'a, F: PrimeField> {
    lookup_values: &'a DenseMatFieldCM<F>,
    target_inverse: &'a DenseMatFieldCM<F>,
    table_inverse: &'a [F],
}

fn pack_brakedown_s_from_refs<F: PrimeField>(
    a_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
    b_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
    witnesses: &BTreeMap<usize, (AuxiliaryRef<'_, F>, AuxiliaryRef<'_, F>)>,
) -> Result<DenseMatFieldCM<F>, Error> {
    let layout = PackedBrakedownLayout::from_layers(a_mats, b_mats)?;
    if witnesses.len() != a_mats.len() || witnesses.keys().copied().ne(0..a_mats.len()) {
        return Err(Error::EncodingError);
    }
    let mut columns = vec![vec![F::zero(); layout.rows]; layout.columns];
    let mut row_offset = 0usize;
    for level in 0..a_mats.len() {
        let a_mat = a_mats.get(&level).ok_or(Error::EncodingError)?;
        let (a_witness, b_witness) = witnesses.get(&level).ok_or(Error::EncodingError)?;
        validate_auxiliary_ref(*a_witness, a_mat)?;
        validate_auxiliary_ref(*b_witness, b_mats.get(&level).ok_or(Error::EncodingError)?)?;
        copy_degree_rows(
            a_witness.lookup_values,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.a_values_offset(),
        )?;
        copy_degree_rows(
            a_witness.target_inverse,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.a_indices_offset(),
        )?;
        copy_vector(
            a_witness.table_inverse,
            row_offset,
            a_mat.m,
            &mut columns[layout.a_multiplicity_offset()],
        )?;
        copy_reshaped_columns(
            b_witness.lookup_values,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.b_values_offset(),
        )?;
        copy_reshaped_columns(
            b_witness.target_inverse,
            row_offset,
            a_mat.m,
            &mut columns,
            layout.b_indices_offset(),
        )?;
        copy_vector(
            b_witness.table_inverse,
            row_offset,
            a_mat.m,
            &mut columns[layout.b_multiplicity_offset()],
        )?;
        row_offset += a_mat.m;
    }
    Ok(DenseMatFieldCM::from_data(columns))
}

/// Returns the extra RF depth required by the doubled first packed matrix.
pub fn first_switch_rfc_layers<F, C, H>(pp: &BrakedownPP<F, C, H>) -> Result<usize, Error>
where
    F: PrimeField + Send + Sync,
    C: Config,
    H: CRHScheme,
{
    pp.rfc_layers()?.checked_add(1).ok_or(Error::EncodingError)
}

/// Returns the number of columns carried by the first packed code switch.
pub fn first_switch_carry_columns<F, C, H>(pp: &BrakedownPP<F, C, H>) -> Result<usize, Error>
where
    F: PrimeField,
    C: Config,
    H: CRHScheme,
{
    pp.alpha_inv.checked_mul(2).ok_or(Error::EncodingError)
}

fn validate_layer_keys<F: PrimeField>(
    a_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
    b_mats: &BTreeMap<usize, RegularSparseMatrix<F>>,
) -> Result<(), Error> {
    if a_mats.is_empty()
        || a_mats.len() != b_mats.len()
        || a_mats.keys().copied().ne(0..a_mats.len())
        || b_mats.keys().copied().ne(0..b_mats.len())
    {
        return Err(Error::EncodingError);
    }
    Ok(())
}

fn validate_sparse_storage<F: PrimeField>(matrix: &RegularSparseMatrix<F>) -> Result<(), Error> {
    if matrix.e == 0
        || matrix.m == 0
        || matrix.values.shape != (matrix.e, matrix.m)
        || matrix.row_indices.shape != (matrix.e, matrix.m)
        || matrix.values.data.len() != matrix.m
        || matrix.row_indices.data.len() != matrix.m
        || matrix.multiplicities.len() != matrix.n
        || matrix
            .values
            .data
            .iter()
            .any(|column| column.len() != matrix.e)
        || matrix
            .row_indices
            .data
            .iter()
            .any(|column| column.len() != matrix.e)
    {
        return Err(Error::EncodingError);
    }
    Ok(())
}

fn validate_auxiliary_ref<F: PrimeField>(
    witness: AuxiliaryRef<'_, F>,
    matrix: &RegularSparseMatrix<F>,
) -> Result<(), Error> {
    if witness.lookup_values.shape != matrix.values.shape
        || witness.target_inverse.shape != matrix.values.shape
        || witness.lookup_values.data.len() != matrix.m
        || witness.target_inverse.data.len() != matrix.m
        || witness.table_inverse.len() != matrix.n
    {
        return Err(Error::EncodingError);
    }
    Ok(())
}

fn copy_degree_rows<F: PrimeField>(
    source: &DenseMatFieldCM<F>,
    row_offset: usize,
    segment_rows: usize,
    output: &mut [Vec<F>],
    column_offset: usize,
) -> Result<(), Error> {
    let (degree, columns) = source.shape;
    if columns != segment_rows
        || source.data.len() != columns
        || column_offset + degree > output.len()
    {
        return Err(Error::EncodingError);
    }
    for (row, source_column) in source.data.iter().enumerate() {
        if source_column.len() != degree {
            return Err(Error::EncodingError);
        }
        for (degree_index, value) in source_column.iter().enumerate() {
            let target = output
                .get_mut(column_offset + degree_index)
                .and_then(|column| column.get_mut(row_offset + row))
                .ok_or(Error::EncodingError)?;
            *target = *value;
        }
    }
    Ok(())
}

fn copy_reshaped_columns<F: PrimeField>(
    source: &DenseMatFieldCM<F>,
    row_offset: usize,
    segment_rows: usize,
    output: &mut [Vec<F>],
    column_offset: usize,
) -> Result<(), Error> {
    let entries = source
        .shape
        .0
        .checked_mul(source.shape.1)
        .ok_or(Error::EncodingError)?;
    if segment_rows == 0 || entries % segment_rows != 0 || source.data.len() != source.shape.1 {
        return Err(Error::EncodingError);
    }
    let reshaped_columns = entries / segment_rows;
    if column_offset + reshaped_columns > output.len() {
        return Err(Error::EncodingError);
    }
    for flat_index in 0..entries {
        let source_column = flat_index / source.shape.0;
        let source_row = flat_index % source.shape.0;
        let target_column = flat_index / segment_rows;
        let target_row = flat_index % segment_rows;
        let value = source
            .data
            .get(source_column)
            .and_then(|column| column.get(source_row))
            .ok_or(Error::EncodingError)?;
        output[column_offset + target_column][row_offset + target_row] = *value;
    }
    Ok(())
}

fn copy_vector<F: PrimeField>(
    source: &[F],
    row_offset: usize,
    segment_rows: usize,
    output: &mut [F],
) -> Result<(), Error> {
    if source.len() > segment_rows || row_offset + segment_rows > output.len() {
        return Err(Error::EncodingError);
    }
    output[row_offset..row_offset + source.len()].copy_from_slice(source);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::fields::{Fp128, MontBackend, MontConfig};

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    struct Mersenne127Config;

    type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

    fn sparse_matrix(
        rows: usize,
        columns: usize,
        degree: usize,
        start: u64,
    ) -> RegularSparseMatrix<Fr> {
        let values = (0..columns)
            .map(|column| {
                (0..degree)
                    .map(|entry| Fr::from(start + (column * degree + entry) as u64))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let indices = (0..columns)
            .map(|column| {
                (0..degree)
                    .map(|entry| (column + entry) % rows)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        RegularSparseMatrix::new(rows, values, indices)
    }

    fn test_layers() -> (
        BTreeMap<usize, RegularSparseMatrix<Fr>>,
        BTreeMap<usize, RegularSparseMatrix<Fr>>,
    ) {
        let a_mats = [
            (0, sparse_matrix(4, 16, 2, 10)),
            (1, sparse_matrix(1, 4, 1, 100)),
        ]
        .into_iter()
        .collect();
        let b_mats = [
            (0, sparse_matrix(8, 8, 2, 200)),
            (1, sparse_matrix(2, 2, 2, 300)),
        ]
        .into_iter()
        .collect();
        (a_mats, b_mats)
    }

    #[test]
    fn distance_schedule_switches_from_brakedown_to_rs() {
        let schedule = BrakefoldDistanceSchedule::new(100, 8, 2).unwrap();
        assert_eq!(schedule.family(0), BrakefoldCodeFamily::Brakedown);
        assert_eq!(schedule.family(1), BrakefoldCodeFamily::ReedSolomon);
        assert_eq!(
            schedule.base_relative_distance(0, 1 << 20).unwrap(),
            1.0 / 16.0
        );
        assert_eq!(schedule.base_relative_distance(1, 1 << 20).unwrap(),
            ((1 << 19) + 1) as f64 / (1 << 21) as f64);
        let first_layers = rf_layers_for_switch(4, true).unwrap();
        let later_layers = rf_layers_for_switch(4, false).unwrap();
        assert_eq!(first_layers, 3);
        assert_eq!(later_layers, 2);
        let brakedown_after_rf = schedule
            .relative_distance_after_rf::<Fr>(0, 1 << 20, first_layers)
            .unwrap();
        let rs_after_rf = schedule
            .relative_distance_after_rf::<Fr>(1, 1 << 20, later_layers)
            .unwrap();
        assert!(brakedown_after_rf < 1.0 / 16.0);
        assert!(rs_after_rf < schedule.base_relative_distance(1, 1 << 20).unwrap());
        assert_eq!(
            schedule
                .num_queries::<Fr>(0, 1 << 20, first_layers, 1 << 24)
                .unwrap(),
            8096
        );
        assert_eq!(
            schedule
                .num_queries::<Fr>(1, 1 << 20, later_layers, 1 << 23)
                .unwrap(),
            876
        );
        assert!(
            schedule
                .num_queries::<Fr>(1, 1 << 20, later_layers, 1 << 23)
                .unwrap()
                < schedule
                    .num_queries::<Fr>(0, 1 << 20, first_layers, 1 << 24)
                    .unwrap()
        );
    }

    #[test]
    fn circle_rs_sampling_meets_the_scalar_distance_target() {
        for message_len in [2usize, 4, 8, 32, 512, 1 << 20] {
            let distance = circle_rs_relative_distance(message_len).unwrap();
            let query_count = queries_for_relative_distance(100, distance).unwrap();
            let failure_base = 1.0 - distance / 3.0;
            let target = 2.0f64.powi(-100);
            assert!(failure_base.powi(query_count as i32) <= target);
            assert!(failure_base.powi(query_count as i32 - 1) > target);
            if message_len >= 4 {
                let old_distance = reed_solomon_relative_distance(message_len, 2).unwrap();
                let old_queries = queries_for_relative_distance(100, old_distance).unwrap();
                assert!(failure_base.powi(old_queries as i32) > target);
            }
        }
        assert!(circle_rs_relative_distance(0).is_err());
        assert!(circle_rs_relative_distance(3).is_err());
        assert!(circle_rs_relative_distance(1usize << (usize::BITS - 1)).is_err());
        assert_eq!(circle_rs_relative_distance(1).unwrap(), 0.5);
        assert!(BrakefoldDistanceSchedule::new(100, 8, 4).is_err());
    }

    #[test]
    fn rf_distance_recurrence_uses_the_current_length_at_each_layer() {
        let field_log2 = field_modulus_log2::<Fr>().unwrap();
        let once = rf_extended_relative_distance(0.5, 1 << 21, 1, field_log2, 100).unwrap();
        let twice = rf_extended_relative_distance(0.5, 1 << 21, 2, field_log2, 100).unwrap();
        let second_step = rf_extended_relative_distance(once, 1 << 22, 1, field_log2, 100).unwrap();
        assert_eq!(twice, second_step);
        assert!(twice < once);
    }

    #[test]
    fn packed_h_uses_one_vertical_layout_and_final_zero_suffix() {
        let (a_mats, b_mats) = test_layers();
        let layout = PackedBrakedownLayout::from_layers(&a_mats, &b_mats).unwrap();
        assert_eq!(layout.rows, 32);
        assert_eq!(layout.used_rows, 20);
        assert_eq!(layout.a_degree_columns, 2);
        assert_eq!(layout.b_degree_columns, 1);
        assert_eq!(layout.columns, 8);

        let packed = pack_brakedown_h_from_layers(&a_mats, &b_mats).unwrap();
        assert_eq!(packed.shape, (32, 8));
        let top_a = a_mats.get(&0).unwrap();
        assert_eq!(packed.data[0][0], top_a.values.data[0][0]);
        assert_eq!(packed.data[1][0], top_a.values.data[0][1]);
        let lower_a = a_mats.get(&1).unwrap();
        assert_eq!(packed.data[0][16], lower_a.values.data[0][0]);
        assert!(packed.data.iter().all(|column| column[layout.used_rows..]
            .iter()
            .all(|value| *value == Fr::from(0u64))));
    }

    #[test]
    fn packed_s_matches_the_fixed_h_layout() {
        let (a_mats, b_mats) = test_layers();
        let witnesses = (0..a_mats.len())
            .map(|level| {
                let a = a_mats.get(&level).unwrap();
                let b = b_mats.get(&level).unwrap();
                (
                    level,
                    (
                        SparseAuxiliaryWitness {
                            lookup_values: a.values.clone(),
                            target_inverse: a.row_indices.clone(),
                            table_inverse: a.multiplicities.clone(),
                        },
                        SparseAuxiliaryWitness {
                            lookup_values: b.values.clone(),
                            target_inverse: b.row_indices.clone(),
                            table_inverse: b.multiplicities.clone(),
                        },
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let refs = witnesses
            .iter()
            .map(|(level, (a, b))| {
                (
                    *level,
                    (
                        AuxiliaryRef {
                            lookup_values: &a.lookup_values,
                            target_inverse: &a.target_inverse,
                            table_inverse: &a.table_inverse,
                        },
                        AuxiliaryRef {
                            lookup_values: &b.lookup_values,
                            target_inverse: &b.target_inverse,
                            table_inverse: &b.table_inverse,
                        },
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let packed = pack_brakedown_s_from_refs(&a_mats, &b_mats, &refs).unwrap();
        let fixed = pack_brakedown_h_from_layers(&a_mats, &b_mats).unwrap();
        assert_eq!(packed, fixed);
    }
}
