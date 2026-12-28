use ark_ff::PrimeField;
use ark_std::{
    collections::BTreeMap,
    marker::PhantomData,
    rand::{rngs::StdRng, Rng, RngCore, SeedableRng},
};
use blake2::{Blake2s256, Digest};
use composite::protocols::sparse::RegularSparseMatrix;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
unsafe extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

/// Asks glibc to return freed heap pages to the OS at known memory cliffs.
///
/// This is intentionally a no-op away from Linux/glibc. It does not change any
/// protocol state; it only reduces RSS after large temporary vectors have been
/// dropped.
pub(crate) fn trim_process_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        let _ = malloc_trim(0);
    }
}

/// Evaluates the binary entropy function.
pub(crate) fn ent(x: f64) -> f64 {
    assert!(x >= 0.0 && x <= 1.0, "entropy input must be in [0,1]");

    if x == 0.0 || x == 1.0 {
        return 0.0;
    }

    -x * x.log2() - (1.0 - x) * (1.0 - x).log2()
}

/// Versioned policy for deterministic, full-field row sampling.
pub const SELECT_MAT_SAMPLER_POLICY: &str =
    "full_field_blake2s_stdrng_uniform_without_replacement_v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectMat<F: PrimeField> {
    pub n_rows: usize,
    pub n_cols: usize,
    pub selected_indices: Vec<usize>,
    _phantom: PhantomData<F>,
}

impl<F> SelectMat<F>
where
    F: PrimeField + Send + Sync,
{
    /// Builds a selection matrix from explicit row indices.
    ///
    /// Duplicate indices are allowed so a larger source-domain sample can be
    /// projected onto a smaller target domain.
    pub(crate) fn from_selected_indices(
        n_cols: usize,
        selected_indices: Vec<usize>,
    ) -> Option<Self> {
        if n_cols == 0 || selected_indices.iter().any(|index| *index >= n_cols) {
            return None;
        }
        Some(Self {
            n_rows: selected_indices.len(),
            n_cols,
            selected_indices,
            _phantom: PhantomData,
        })
    }

    /// Samples a deterministic row-selection matrix from the supplied seed.
    pub fn sample(n_rows: usize, n_cols: usize, seed: F) -> Self {
        assert!(
            n_rows <= n_cols,
            "SelectMat cannot select more rows than columns"
        );

        // Hash every canonical field limb instead of collapsing the challenge
        // into a 64-bit seed. Domain separation fixes the sampling interface.
        let mut hasher = Blake2s256::new();
        hasher.update(b"BrakeFold/SelectMat/full-field/v1");
        hasher.update(F::MODULUS_BIT_SIZE.to_le_bytes());
        for limb in seed.into_bigint().as_ref() {
            hasher.update(limb.to_le_bytes());
        }
        let rng_seed: [u8; 32] = hasher.finalize().into();
        Self::sample_with_seed(n_rows,n_cols,rng_seed)
    }

    /// Quasar domain separation and digest. Other callers retain their seed.
    pub(crate) fn sample_quasar(n_rows:usize,n_cols:usize,seed:F)->Self {
        use fsproof::Blake3Digest;
        assert!(n_rows<=n_cols);
        let mut hasher = Blake3Digest::new();
        hasher.update(b"Quasar/SelectMat/full-field/blake3/v1");
        hasher.update(F::MODULUS_BIT_SIZE.to_le_bytes());
        for limb in seed.into_bigint().as_ref() {
            hasher.update(limb.to_le_bytes());
        }
        let rng_seed: [u8; 32] = hasher.finalize().into();
        Self::sample_with_seed(n_rows,n_cols,rng_seed)
    }

    fn sample_with_seed(n_rows:usize,n_cols:usize,rng_seed:[u8;32])->Self {
        let mut rng = StdRng::from_seed(rng_seed);
        let mut swaps = BTreeMap::new();
        let mut selected_indices = Vec::with_capacity(n_rows);

        for offset in 0..n_rows {
            let last = n_cols - 1 - offset;
            let sampled = rng.gen_range(0..n_cols - offset);
            let sampled_value = *swaps.get(&sampled).unwrap_or(&sampled);
            let last_value = *swaps.get(&last).unwrap_or(&last);
            swaps.insert(sampled, last_value);
            selected_indices.push(sampled_value);
        }

        Self {
            n_rows,
            n_cols,
            selected_indices,
            _phantom: PhantomData,
        }
    }

    /// Projects a vector through the selection matrix on the left.
    pub fn proj_left_vec(&self, left: &[F]) -> Vec<F> {
        assert_eq!(left.len(), self.n_rows, "left vector length mismatch");

        let mut result = vec![F::zero(); self.n_cols];
        for (value, &selected_index) in left.iter().zip(self.selected_indices.iter()) {
            result[selected_index] += *value;
        }
        result
    }

    /// Projects a vector through the selection matrix on the right.
    pub fn proj_right_vec(&self, right: &[F]) -> Vec<F> {
        assert_eq!(right.len(), self.n_cols, "right vector length mismatch");

        #[cfg(feature = "parallel")]
        {
            self.selected_indices
                .par_iter()
                .map(|&selected_index| right[selected_index])
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.selected_indices
                .iter()
                .map(|&selected_index| right[selected_index])
                .collect()
        }
    }

    /// Projects a multilinear left point through the selection matrix.
    pub fn proj_left_point(&self, xl: &[F]) -> Vec<F> {
        assert_eq!(xl.len(), log_len(self.n_rows), "left point length mismatch");

        let mut result = vec![F::zero(); self.n_cols];
        for (row, &selected_index) in self.selected_indices.iter().enumerate() {
            result[selected_index] += xi_at_position(xl, row);
        }
        result
    }

    /// Projects a multilinear right point through the selection matrix.
    pub fn proj_right_point(&self, xr: &[F]) -> Vec<F> {
        assert_eq!(
            xr.len(),
            log_len(self.n_cols),
            "right point length mismatch"
        );

        #[cfg(feature = "parallel")]
        {
            self.selected_indices
                .par_iter()
                .map(|&selected_index| xi_at_position(xr, selected_index))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.selected_indices
                .iter()
                .map(|&selected_index| xi_at_position(xr, selected_index))
                .collect()
        }
    }

    /// Evaluates the selection matrix multilinear extension at two points.
    pub fn mle_eval(&self, xl: &[F], xr: &[F]) -> F {
        assert_eq!(xl.len(), log_len(self.n_rows), "left point length mismatch");
        assert_eq!(
            xr.len(),
            log_len(self.n_cols),
            "right point length mismatch"
        );

        #[cfg(feature = "parallel")]
        {
            self.selected_indices
                .par_iter()
                .enumerate()
                .map(|(row, &selected_index)| {
                    xi_at_position(xl, row) * xi_at_position(xr, selected_index)
                })
                .sum()
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.selected_indices
                .iter()
                .enumerate()
                .map(|(row, &selected_index)| {
                    xi_at_position(xl, row) * xi_at_position(xr, selected_index)
                })
                .sum()
        }
    }
}

/// Samples a regular sparse matrix in polynomial order from a deterministic seed.
pub(crate) fn sample_regular_mat_poly_order_from_seed<F>(
    rows: usize,
    cols: usize,
    degree: usize,
    seed: u64,
) -> RegularSparseMatrix<F>
where
    F: PrimeField + Send + Sync,
{
    assert!(degree <= cols, "regular sparse degree exceeds column count");

    let sparse_rows = cols;
    let sparse_cols = rows;

    #[cfg(feature = "parallel")]
    let column_data = (0..sparse_cols)
        .into_par_iter()
        .map(|col| sample_regular_column::<F>(sparse_rows, degree, seed, col))
        .collect::<Vec<_>>();
    #[cfg(not(feature = "parallel"))]
    let column_data = (0..sparse_cols)
        .map(|col| sample_regular_column::<F>(sparse_rows, degree, seed, col))
        .collect::<Vec<_>>();

    let (values_by_column, row_indices_by_column) = column_data.into_iter().unzip();
    RegularSparseMatrix::new(sparse_rows, values_by_column, row_indices_by_column)
}

/// Samples distinct row indices and values for one regular sparse column.
fn sample_regular_column<F>(
    rows: usize,
    degree: usize,
    matrix_seed: u64,
    col: usize,
) -> (Vec<F>, Vec<usize>)
where
    F: PrimeField,
{
    let mut rng = StdRng::seed_from_u64(splitmix64(matrix_seed ^ col as u64));
    let mut swaps = BTreeMap::new();
    let mut values = Vec::with_capacity(degree);
    let mut row_indices = Vec::with_capacity(degree);

    for offset in 0..degree {
        let last = rows - 1 - offset;
        let sampled = rng.next_u64() as usize % (rows - offset);
        let sampled_value = *swaps.get(&sampled).unwrap_or(&sampled);
        let last_value = *swaps.get(&last).unwrap_or(&last);
        swaps.insert(sampled, last_value);

        let value = loop {
            let value = F::rand(&mut rng);
            if value != F::zero() {
                break value;
            }
        };
        values.push(value);
        row_indices.push(sampled_value);
    }

    (values, row_indices)
}

/// Applies one SplitMix64 round to derive deterministic pseudorandom bits.
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

/// Returns the base-two logarithm required to index the given size.
fn log_len(size: usize) -> usize {
    if size <= 1 {
        0
    } else {
        (size - 1).ilog2() as usize + 1
    }
}

/// Evaluates tensor-equality weights at one Boolean position.
pub(crate) fn xi_at_position<F: PrimeField>(point: &[F], position: usize) -> F {
    let mut result = F::one();
    for bit in 0..point.len() {
        if (position >> bit) & 1 == 1 {
            result *= point[point.len() - bit - 1];
        }
    }
    result
}

/// Computes the inner product of two tensor-equality vectors implicitly.
pub(crate) fn xi_ip_from_slices<F: PrimeField>(left: &[F], right: &[F]) -> F {
    let len = left.len().min(right.len());
    let left = &left[left.len() - len..];
    let right = &right[right.len() - len..];
    left.iter()
        .zip(right.iter())
        .fold(F::one(), |acc, (left, right)| {
            acc * (F::one() + *left * *right)
        })
}

/// Evaluates a multilinear table at the supplied point without expansion.
pub(crate) fn mle_eval_from_point<F: PrimeField>(values: &[F], point: &[F]) -> Option<F> {
    if values.len() != (1usize).checked_shl(point.len() as u32)? {
        return None;
    }
    if values.is_empty() {
        return None;
    }

    let mut current = values.to_vec();
    let mut current_len = current.len();
    for challenge in point {
        let half = current_len / 2;
        let (left, right) = current[..current_len].split_at_mut(half);
        for idx in 0..half {
            left[idx] += right[idx] * *challenge;
        }
        current_len = half;
    }
    Some(current[0])
}

/// Computes an inner product with the needed prefix of tensor weights.
pub(crate) fn xi_prefix_inner_product<F: PrimeField>(values: &[F], point: &[F]) -> Option<F> {
    let full_len = (1usize).checked_shl(point.len() as u32)?;
    if values.len() > full_len {
        return None;
    }
    Some(
        values
            .iter()
            .enumerate()
            .map(|(idx, value)| *value * xi_at_position(point, idx))
            .sum(),
    )
}

/// Evaluates tensor weights over one aligned segment of a larger domain.
pub(crate) fn xi_aligned_segment_ip<F: PrimeField>(
    full_point: &[F],
    offset: usize,
    segment_point: &[F],
) -> Option<F> {
    let full_len = (1usize).checked_shl(full_point.len() as u32)?;
    let segment_len = (1usize).checked_shl(segment_point.len() as u32)?;
    if segment_len == 0 || offset.checked_add(segment_len)? > full_len {
        return None;
    }
    if offset % segment_len != 0 {
        return Some(
            (0..segment_len)
                .map(|idx| {
                    xi_at_position(full_point, offset + idx) * xi_at_position(segment_point, idx)
                })
                .sum(),
        );
    }

    let fixed_len = full_point.len().checked_sub(segment_point.len())?;
    let mut fixed = F::one();
    for bit in segment_point.len()..full_point.len() {
        if (offset >> bit) & 1 == 1 {
            fixed *= full_point[full_point.len() - bit - 1];
        }
    }
    Some(fixed * xi_ip_from_slices(&full_point[fixed_len..], segment_point))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{
        fields::{Fp128, MontBackend, MontConfig},
        PrimeField,
    };

    #[derive(MontConfig)]
    #[modulus = "170141183460469231731687303715884105727"]
    #[generator = "7"]
    pub struct Mersenne127Config;

    type Fr = Fp128<MontBackend<Mersenne127Config, 2>>;

    /// Converts a small integer into the test field.
    fn fr(value: u64) -> Fr {
        Fr::from(value)
    }

    /// Expands a challenge point into its tensor-equality vector for testing.
    fn xi_vec<F: PrimeField>(challenges: &[F]) -> Vec<F> {
        let mut xi = vec![F::one()];
        for challenge in challenges.iter().rev() {
            let mut right = xi
                .iter()
                .map(|value| *value * *challenge)
                .collect::<Vec<_>>();
            xi.append(&mut right);
        }
        xi
    }

    #[test]
    /// Covers the `select_mat_vec_projection` regression scenario.
    fn test_select_mat_vec_projection() {
        let mat = SelectMat::<Fr> {
            n_rows: 3,
            n_cols: 5,
            selected_indices: vec![2, 0, 3],
            _phantom: PhantomData,
        };
        let right = vec![fr(10), fr(11), fr(12), fr(13), fr(14)];
        let left = vec![fr(7), fr(11), fr(13)];

        assert_eq!(mat.proj_right_vec(&right), vec![fr(12), fr(10), fr(13)]);
        assert_eq!(
            mat.proj_left_vec(&left),
            vec![fr(11), fr(0), fr(7), fr(13), fr(0)]
        );
    }

    #[test]
    /// Covers the `select_mat_point_projection_matches_expanded_xi` regression scenario.
    fn test_select_mat_point_projection_matches_expanded_xi() {
        let mat = SelectMat::<Fr> {
            n_rows: 3,
            n_cols: 5,
            selected_indices: vec![2, 0, 3],
            _phantom: PhantomData,
        };
        let xl = vec![fr(3), fr(5)];
        let xr = vec![fr(7), fr(11), fr(13)];
        let left_weights = xi_vec(&xl);
        let right_weights = xi_vec(&xr);

        let mut expected_left = vec![fr(0); mat.n_cols];
        for (row, &selected_index) in mat.selected_indices.iter().enumerate() {
            expected_left[selected_index] += left_weights[row];
        }
        let expected_right = mat
            .selected_indices
            .iter()
            .map(|&selected_index| right_weights[selected_index])
            .collect::<Vec<_>>();
        let expected_eval = mat
            .selected_indices
            .iter()
            .enumerate()
            .map(|(row, &selected_index)| left_weights[row] * right_weights[selected_index])
            .sum::<Fr>();

        assert_eq!(mat.proj_left_point(&xl), expected_left);
        assert_eq!(mat.proj_right_point(&xr), expected_right);
        assert_eq!(mat.mle_eval(&xl, &xr), expected_eval);
    }

    #[test]
    /// Covers the `mle_eval_from_point_matches_expanded_xi` regression scenario.
    fn test_mle_eval_from_point_matches_expanded_xi() {
        let point = vec![fr(3), fr(5), fr(7)];
        let values = (0..8).map(|idx| fr(11 + idx)).collect::<Vec<_>>();
        let expanded = xi_vec(&point);
        let expected = values
            .iter()
            .zip(expanded.iter())
            .map(|(value, weight)| *value * *weight)
            .sum::<Fr>();

        assert_eq!(mle_eval_from_point(&values, &point), Some(expected));
    }

    #[test]
    fn select_mat_preserves_challenges_that_collided_in_the_old_u64_seed() {
        let first = fr(19);
        let second = (20u64..4096)
            .find_map(|low| {
                let high = splitmix64(19) ^ splitmix64(low);
                if high >> 63 != 0 {
                    return None;
                }
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&low.to_le_bytes());
                bytes[8..].copy_from_slice(&high.to_le_bytes());
                Some(Fr::from_le_bytes_mod_order(&bytes))
            })
            .expect("a canonical 127-bit collision fixture");
        let old_seed = |value: Fr| value.into_bigint().as_ref().iter()
            .fold(0u64, |acc, limb| splitmix64(acc ^ *limb));
        assert_ne!(first, second);
        assert_eq!(old_seed(first), old_seed(second));
        assert_ne!(SelectMat::sample(64, 1024, first).selected_indices,
                   SelectMat::sample(64, 1024, second).selected_indices);
    }

    #[test]
    fn select_mat_full_domain_visits_every_row_once() {
        for size in [1usize, 13, 128, 797] {
            let selection = SelectMat::<Fr>::sample(size, size, fr(29));
            let mut indices = selection.selected_indices;
            indices.sort_unstable();
            assert_eq!(indices, (0..size).collect::<Vec<_>>());
        }
        assert!(SelectMat::<Fr>::sample(0, 13, fr(29)).selected_indices.is_empty());
    }

    #[test]
    /// Covers the `select_mat_sample_is_deterministic_and_unique` regression scenario.
    fn test_select_mat_sample_is_deterministic_and_unique() {
        let mat = SelectMat::<Fr>::sample(8, 32, fr(19));
        let same = SelectMat::<Fr>::sample(8, 32, fr(19));
        let mut sorted = mat.selected_indices.clone();
        sorted.sort_unstable();
        sorted.dedup();

        assert_eq!(mat, same);
        assert_eq!(mat.n_rows, 8);
        assert_eq!(mat.n_cols, 32);
        assert_eq!(mat.selected_indices.len(), 8);
        assert_eq!(sorted.len(), 8);
        assert!(mat.selected_indices.iter().all(|index| *index < 32));
    }
}
