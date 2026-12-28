//! Top codeword storage. A systematic M127 commitment can retain the input
//! columns and store just the parity rows in the new allocation. Recursive
//! extension caches and the public row order are unchanged.

use super::*;

#[cfg(feature = "parallel")]
pub(super) fn prefer_row_commit<B: ShortBaseField>() -> bool {
    std::any::TypeId::of::<B>() == std::any::TypeId::of::<crate::qafold_short::Mersenne127>()
        && std::env::var("QA_COMMIT_LAYOUT").as_deref() != Ok("columns")
}

#[cfg(feature = "parallel")]
pub(super) fn commit_row_owned<B: ShortBaseField>(
    code: &ShortQaCode<B>,
    witness: Vec<B>,
    n_cols: usize,
) -> Result<(ShortQaFoldCommitment, ShortQaFoldCommitmentCache<B>), Error> {
    use crate::qafold_row_major::{encode_columns_to_rows_consumed_with, RowKernel};
    use crate::qafold_short::Mersenne127;
    use std::any::Any;
    use std::time::Instant;

    let code = (code as &dyn Any)
        .downcast_ref::<ShortQaCode<Mersenne127>>()
        .ok_or(Error::EncodingError)?;
    // Any checks both concrete types before transferring either vector's ownership.
    // No representation cast or full-size copy is needed.
    let witness = *(Box::new(witness) as Box<dyn Any>)
        .downcast::<Vec<Mersenne127>>()
        .map_err(|_| Error::EncodingError)?;
    let n_ext_rows = code.codeword_len()?;
    let start = Instant::now();
    // First-touch full-size digest storage across the workers rather than
    // zeroing a GiB of leaves serially on the calling thread.
    let mut leaves = crate::qafold_row_major::buffer_with_capacity(n_ext_rows);
    (0..n_ext_rows)
        .into_par_iter()
        .map(|_| [0u8; DIGEST_BYTES])
        .collect_into_vec(&mut leaves);
    let kernel = RowKernel::best_available();
    #[cfg(target_arch = "x86_64")]
    let split = crate::qafold_row_major::can_keep_columns(code, n_cols, kernel)
        && std::env::var("QA_COMMIT_LAYOUT").as_deref() != Ok("rows");
    #[cfg(not(target_arch = "x86_64"))]
    let split = false;
    let (encoded_entries, systematic_columns) = {
        let leaf_writer = RowLeafWriter::new(&mut leaves);
        let write = |first_row, rows: &[Mersenne127]| {
            // SAFETY: both encoders publish each final row exactly once,
            // in disjoint ranges, and join the callbacks before returning.
            unsafe { leaf_writer.hash_rows::<Mersenne127>(first_row, rows, n_cols) }
        };
        let encode = || -> Result<_, Error> {
            #[cfg(target_arch = "x86_64")]
            if split {
                let parity = crate::qafold_row_major::encode_parity_with(
                    code, &witness, n_cols, kernel, write,
                )?;
                return Ok((parity, Some(witness)));
            }
            let full = encode_columns_to_rows_consumed_with(code, witness, n_cols, kernel, write)?;
            Ok((full, None::<Vec<Mersenne127>>))
        };
        encode()?
    };
    let encode_leaves = start.elapsed();
    let start = Instant::now();
    let tree = Blake3MerkleTree::from_leaves(leaves)?;
    let tree_top = start.elapsed();
    let restore = |v: Vec<Mersenne127>| {
        (Box::new(v) as Box<dyn Any>).downcast::<Vec<B>>()
            .map(|values| *values).map_err(|_| Error::EncodingError)
    };
    let encoded_entries = restore(encoded_entries)?;
    let systematic_columns = systematic_columns.map(restore).transpose()?;
    if std::env::var_os("QA_COMMIT_TIMING").is_some() {
        let layout = if split { "systematic_columns_parity_rows" } else { "rows" };
        eprintln!(
            "[qa-commit] layout={layout} kernel={kernel:?} encoding_and_leaves={:.6}s tree_top={:.6}s",
            encode_leaves.as_secs_f64(), tree_top.as_secs_f64(),
        );
    }
    let commitment = ShortQaFoldCommitment { root: tree.root() };
    Ok((
        commitment,
        ShortQaFoldCommitmentCache {
            systematic_columns,
            encoded_entries,
            n_ext_rows,
            n_cols,
            row_major: true,
            tree,
        },
    ))
}

#[cfg(feature = "parallel")]
struct RowLeafWriter<'a> {
    pointer: *mut [u8; DIGEST_BYTES],
    len: usize,
    borrow: PhantomData<&'a mut [[u8; DIGEST_BYTES]]>,
}

// SAFETY: no safe method exposes mutable references. hash_rows requires callers
// to prove disjoint ranges, and the lifetime keeps the allocation exclusively borrowed.
#[cfg(feature = "parallel")]
unsafe impl Sync for RowLeafWriter<'_> {}

#[cfg(feature = "parallel")]
impl<'a> RowLeafWriter<'a> {
    fn new(leaves: &'a mut [[u8; DIGEST_BYTES]]) -> Self {
        Self {
            pointer: leaves.as_mut_ptr(),
            len: leaves.len(),
            borrow: PhantomData,
        }
    }

    /// The caller must ensure that concurrent calls never write overlapping rows.
    unsafe fn hash_rows<B: ShortBaseField>(
        &self,
        first_row: usize,
        rows: &[B],
        n_cols: usize,
    ) -> Result<(), Error> {
        if n_cols == 0 || rows.len() % n_cols != 0 {
            return Err(Error::EncodingError);
        }
        let count = rows.len() / n_cols;
        if first_row
            .checked_add(count)
            .filter(|&end| end <= self.len)
            .is_none()
        {
            return Err(Error::EncodingError);
        }
        // SAFETY: allocation lifetime and bounds are established above; exclusive
        // access to this particular range is the caller's documented obligation.
        let output = unsafe { std::slice::from_raw_parts_mut(self.pointer.add(first_row), count) };
        hash_base_rows_into(rows, n_cols, output)
    }
}

pub(super) fn base_encoded_row_with_layout<B: ShortBaseField>(
    entries: &[B],
    n_rows: usize,
    n_cols: usize,
    row: usize,
    row_major: bool,
) -> Vec<B> {
    if row_major {
        entries[row * n_cols..(row + 1) * n_cols].to_vec()
    } else {
        base_encoded_row(entries, n_rows, n_cols, row)
    }
}

pub(super) fn mixed_row_inner_product_with_layout<B: ShortBaseField>(
    entries: &[B],
    n_rows: usize,
    n_cols: usize,
    row: usize,
    weights: &[B::Extension],
    row_major: bool,
) -> Result<B::Extension, Error> {
    if !row_major {
        return mixed_row_inner_product(entries, n_rows, n_cols, row, weights);
    }
    if row >= n_rows || weights.len() != n_cols || n_rows.checked_mul(n_cols) != Some(entries.len())
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(mixed_row_dot::<B>(&entries[row * n_cols..(row + 1) * n_cols], weights))
}

/// The surrounding row helpers validate the common width once per matrix.
/// Four independent sums reduce the dependency chain for wide packed rows.
#[inline]
fn mixed_row_dot<B: ShortBaseField>(row: &[B], weights: &[B::Extension]) -> B::Extension {
    debug_assert_eq!(row.len(), weights.len());
    let mut sums = [B::Extension::zero(); 4];
    let mut chunks = row.chunks_exact(4);
    let mut weight_chunks = weights.chunks_exact(4);
    for (values, weights) in chunks.by_ref().zip(weight_chunks.by_ref()) {
        sums[0] += weights[0].mul_base(values[0]);
        sums[1] += weights[1].mul_base(values[1]);
        sums[2] += weights[2].mul_base(values[2]);
        sums[3] += weights[3].mul_base(values[3]);
    }
    for (&value, &weight) in chunks.remainder().iter().zip(weight_chunks.remainder()) {
        sums[0] += weight.mul_base(value);
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

#[cfg(all(feature = "parallel", target_arch = "x86_64"))]
fn project_wide<B: ShortBaseField>(
    entries: &[B], weights: &[B::Extension], cols: usize, column_sum: bool,
    columns: bool,
) -> Option<Vec<B::Extension>> {
    use std::any::{Any, TypeId};
    use crate::qafold_short::Mersenne127;
    if cols != 64 || entries.len() < 4096
        || TypeId::of::<B>() != TypeId::of::<Mersenne127>()
        || TypeId::of::<B::Extension>() != TypeId::of::<Mersenne127>()
        || !crate::qafold_row_major::RowKernel::Avx512.supported()
        || !std::is_x86_feature_detected!("avx512ifma")
    {
        return None;
    }
    // SAFETY: both element types are exactly the same as Mersenne127.
    let input = unsafe { std::slice::from_raw_parts(entries.as_ptr().cast(), entries.len()) };
    let w = unsafe { std::slice::from_raw_parts(weights.as_ptr().cast(), weights.len()) };
    let out = if columns {
        crate::qafold_row_major::project_columns(input, w, column_sum)
    } else {
        crate::qafold_row_major::project_rows(input, w, column_sum)
    };
    Some(*(Box::new(out) as Box<dyn Any>).downcast::<Vec<B::Extension>>().unwrap())
}

impl<B: ShortBaseField> ShortQaFoldCommitmentCache<B> {
    pub(super) fn valid_top(&self, rows: usize, cols: usize) -> bool {
        if let Some(input) = &self.systematic_columns {
            self.row_major
                && self.n_cols == cols
                && cols == 64
                && rows >= 4096
                && rows.is_power_of_two()
                && rows.checked_mul(2) == Some(self.n_ext_rows)
                && rows.checked_mul(cols) == Some(input.len())
                && self.encoded_entries.len() == input.len()
        } else {
            self.n_ext_rows.checked_mul(cols) == Some(self.encoded_entries.len())
        }
    }

    // Only the systematic block participates in the first two projections.
    pub(super) fn project_systematic(
        &self,
        rows: usize,
        cols: usize,
        weights: &[B::Extension],
        column_sum: bool,
    ) -> Result<Vec<B::Extension>, Error> {
        if weights.len() != if column_sum { rows } else { cols } {
            return Err(Error::EncodingError);
        }
        #[cfg(all(feature = "parallel", target_arch = "x86_64"))]
        if let Some(input) = &self.systematic_columns {
            return project_wide::<B>(input, weights, cols, column_sum, true)
                .ok_or(Error::EncodingError);
        }
        if column_sum {
            base_systematic_row_projection_with_layout::<B>(
                &self.encoded_entries,
                self.n_ext_rows,
                rows,
                cols,
                weights,
                self.row_major,
            )
        } else {
            base_systematic_fold_with_layout::<B>(
                &self.encoded_entries,
                self.n_ext_rows,
                rows,
                cols,
                weights,
                self.row_major,
            )
        }
    }

    pub(super) fn read_top_row(&self, row: usize) -> Vec<B> {
        if let Some(input) = &self.systematic_columns {
            let rows = self.n_ext_rows / 2;
            if row < rows {
                base_encoded_row(input, rows, self.n_cols, row)
            } else {
                let i = (row - rows) * self.n_cols;
                self.encoded_entries[i..i + self.n_cols].to_vec()
            }
        } else {
            base_encoded_row_with_layout(
                &self.encoded_entries,
                self.n_ext_rows,
                self.n_cols,
                row,
                self.row_major,
            )
        }
    }

    // An all-rows proof must send column-major codewords. Reconstitute the
    // same layout used by the original column path only for that wire format.
    pub(super) fn prepare_all_rows(&mut self) {
        if let Some(input) = self.systematic_columns.take() {
            let rows = self.n_ext_rows / 2;
            let cols = self.n_cols;
            let entry = |i: usize| {
                let col = i / self.n_ext_rows;
                let row = i % self.n_ext_rows;
                if row < rows {
                    input[col * rows + row]
                } else {
                    self.encoded_entries[(row - rows) * cols + col]
                }
            };
            #[cfg(feature = "parallel")]
            let all = (0..self.n_ext_rows * cols)
                .into_par_iter()
                .map(entry)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let all = (0..self.n_ext_rows * cols).map(entry).collect();
            self.encoded_entries = all;
            self.row_major = false;
        }
    }
}

pub(super) fn base_systematic_fold_with_layout<B: ShortBaseField>(
    entries: &[B],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    weights: &[B::Extension],
    row_major: bool,
) -> Result<Vec<B::Extension>, Error> {
    if !row_major {
        return base_systematic_fold(entries, n_ext_rows, n_rows, n_cols, weights);
    }
    if n_cols == 0
        || n_rows > n_ext_rows
        || weights.len() != n_cols
        || n_ext_rows.checked_mul(n_cols) != Some(entries.len())
    {
        return Err(Error::EncodingError);
    }
    let started = std::env::var_os("QA_OPEN_TIMING").map(|_| std::time::Instant::now());
    let systematic = &entries[..n_rows * n_cols];
    // An indexed collection writes directly into the final allocation. The
    // dimensions are already checked, so no per-row Result/try-collect is needed.
    #[cfg(feature = "parallel")]
    let result = {
        #[cfg(target_arch = "x86_64")]
        let wide = project_wide::<B>(systematic, weights, n_cols, false, false);
        #[cfg(not(target_arch = "x86_64"))]
        let wide: Option<Vec<B::Extension>> = None;
        wide.unwrap_or_else(|| systematic.par_chunks(n_cols).map(|row| mixed_row_dot::<B>(row, weights)).collect())
    };
    #[cfg(not(feature = "parallel"))]
    let result = systematic.chunks(n_cols).map(|row| mixed_row_dot::<B>(row, weights)).collect();
    if let Some(started) = started {
        eprintln!("[qa-open] detail=top_row_fold rows={n_rows} cols={n_cols} seconds={:.6}", started.elapsed().as_secs_f64());
    }
    Ok(result)
}

pub(super) fn base_systematic_row_projection_with_layout<B: ShortBaseField>(
    entries: &[B],
    n_ext_rows: usize,
    n_rows: usize,
    n_cols: usize,
    weights: &[B::Extension],
    row_major: bool,
) -> Result<Vec<B::Extension>, Error> {
    if !row_major {
        return base_systematic_row_projection(entries, n_ext_rows, n_rows, n_cols, weights);
    }
    if n_cols == 0
        || n_rows > n_ext_rows
        || weights.len() != n_rows
        || n_ext_rows.checked_mul(n_cols) != Some(entries.len())
    {
        return Err(Error::EncodingError);
    }
    let systematic = &entries[..n_rows * n_cols];
    #[cfg(feature = "parallel")]
    {
        #[cfg(target_arch = "x86_64")]
        if let Some(wide) = project_wide::<B>(systematic, weights, n_cols, true, false) {
            return Ok(wide);
        }
        // Each task scans contiguous rows and owns only one column accumulator.
        // Fixed-size chunks avoid per-row allocations and strided full-matrix reads.
        let rows_per_chunk = 1024usize;
        let result = systematic
            .par_chunks(rows_per_chunk * n_cols)
            .zip(weights.par_chunks(rows_per_chunk))
            .fold(
                || vec![B::Extension::zero(); n_cols],
                |mut sums, (rows, weights)| {
                    for (row, &weight) in rows.chunks(n_cols).zip(weights) {
                        for (sum, &entry) in sums.iter_mut().zip(row) {
                            *sum += weight.mul_base(entry);
                        }
                    }
                    sums
                },
            )
            .reduce(
                || vec![B::Extension::zero(); n_cols],
                |mut left, right| {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                    left
                },
            );
        Ok(result)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut sums = vec![B::Extension::zero(); n_cols];
        for (row, &weight) in systematic.chunks(n_cols).zip(weights) {
            for (sum, &entry) in sums.iter_mut().zip(row) {
                *sum += weight.mul_base(entry);
            }
        }
        Ok(sums)
    }
}

pub(super) fn base_wire_entries<B: ShortBaseField>(
    entries: Vec<B>,
    n_rows: usize,
    n_cols: usize,
    row_major: bool,
) -> Vec<B> {
    if !row_major {
        return entries;
    }
    // Only the all-rows wire payload uses this conversion. Sampled top openings
    // retain the row-major cache throughout, including the large benchmark.
    #[cfg(feature = "parallel")]
    let output = (0..entries.len())
        .into_par_iter()
        .map(|index| entries[(index % n_rows) * n_cols + index / n_rows])
        .collect();
    #[cfg(not(feature = "parallel"))]
    let output = (0..entries.len())
        .map(|index| entries[(index % n_rows) * n_cols + index / n_rows])
        .collect();
    output
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;
    use crate::qafold_short::Mersenne127 as F;
    use ark_std::rand::{rngs::StdRng, SeedableRng};


    #[test]
    fn split_cache_preserves_row_and_wire_order() {
        const R: usize = 4096;
        const C: usize = 64;
        let value = |r: usize, c: usize| F::from_u64((r * C + c + 1) as u64);
        let input = (0..R * C).map(|i| value(i % R, i / R)).collect();
        let parity = (0..R * C).map(|i| value(R + i / C, i % C)).collect();
        let mut cache = ShortQaFoldCommitmentCache::<F> {
            systematic_columns: Some(input),
            encoded_entries: parity,
            n_cols: C,
            n_ext_rows: 2 * R,
            row_major: true,
            tree: Blake3MerkleTree { levels: Vec::new() },
        };
        assert!(cache.valid_top(R, C));
        assert!(!cache.valid_top(R / 2, C));
        assert!(!cache.valid_top(R, C / 2));
        assert!(cache.project_systematic(R, C, &[], true).is_err());
        for r in [0, 1, R - 1, R, 2 * R - 1] {
            assert_eq!(
                cache.read_top_row(r),
                (0..C).map(|c| value(r, c)).collect::<Vec<_>>()
            );
        }
        cache.prepare_all_rows();
        assert!(cache.systematic_columns.is_none() && !cache.row_major);
        assert!(cache.valid_top(R, C));
        assert_eq!(cache.encoded_entries.len(), 2 * R * C);
        for (i, &x) in cache.encoded_entries.iter().enumerate() {
            assert_eq!(x, value(i % (2 * R), i / (2 * R)));
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn column_projections_match_scalar_across_chunks() {
        if !crate::qafold_row_major::RowKernel::Avx512.supported()
            || !std::is_x86_feature_detected!("avx512ifma")
        {
            return;
        }
        use ark_std::rand::RngCore;
        const R: usize = 8192;
        const C: usize = 64;
        let mut rng = StdRng::seed_from_u64(0x626c6f636b);
        let p = <F as ShortBaseField>::MODULUS;
        let mut field = |i: usize| {
            let x = match i % 11 {
                0 => 0,
                1 => 1,
                2 => p - 1,
                3 => p - 2,
                4 => 1 << 63,
                5 => 1 << 126,
                _ => (rng.next_u64() as u128 | ((rng.next_u64() as u128) << 64)) % p,
            };
            F::from_canonical_u128_checked(x).unwrap()
        };
        let mut data: Vec<_> = (0..R * C).map(&mut field).collect();
        let mut left: Vec<_> = (0..R).map(&mut field).collect();
        let right: Vec<_> = (0..C).map(&mut field).collect();
        // Maximal limbs across all 512 terms in each lane of the first tile.
        let high = F::from_canonical_u128_checked(p - 1).unwrap();
        data[..4096].fill(high);
        left[..4096].fill(high);
        let a = project_wide::<F>(&data, &left, C, true, true).unwrap();
        let b = project_wide::<F>(&data, &right, C, false, true).unwrap();
        let mut sums = vec![F::zero(); R];
        for (c, column) in data.chunks_exact(R).enumerate() {
            let mut dot = F::zero();
            for (r, &x) in column.iter().enumerate() {
                dot += x * left[r];
                sums[r] += x * right[c];
            }
            assert_eq!(a[c], dot);
        }
        assert_eq!(b, sums);
    }

    #[test]
    fn row_dot_and_indexed_fold_match_scalar_reference() {
        use ark_std::rand::RngCore;
        let mut rng = StdRng::seed_from_u64(0x127_f01d);
        for columns in [1usize, 2, 3, 4, 7, 8, 16, 64, 67, 128] {
            let rows = 257;
            let entries = (0..2 * rows * columns)
                .map(|_| {
                    let raw = rng.next_u64() as u128 | ((rng.next_u64() as u128) << 64);
                    F::from_canonical_u128_checked(raw % <F as ShortBaseField>::MODULUS).unwrap()
                }).collect::<Vec<_>>();
            let weights = (0..columns).map(|_| F::from_u64(rng.next_u64())).collect::<Vec<_>>();
            let actual = base_systematic_fold_with_layout::<F>(&entries, 2 * rows, rows, columns, &weights, true).unwrap();
            for (row, value) in entries.chunks(columns).take(rows).zip(actual) {
                let expected = row.iter().zip(&weights).fold(F::zero(), |sum, (&a, &b)| sum + a * b);
                assert_eq!(mixed_row_dot::<F>(row, &weights), expected);
                assert_eq!(value, expected);
            }
        }
    }

    #[test]
    fn wide_projections_match_scalar_across_accumulator_boundaries() {
        use ark_std::rand::RngCore;
        let mut rng = StdRng::seed_from_u64(0x127_1f4a);
        let p = <F as ShortBaseField>::MODULUS;
        let mut sample = |i: usize| {
            let x = match i % 9 {
                0 => 0,
                1 => 1,
                2 => p - 1,
                3 => p - 2,
                _ => (rng.next_u64() as u128 | ((rng.next_u64() as u128) << 64)) % p,
            };
            F::from_canonical_u128_checked(x).unwrap()
        };
        let rows = 1025;
        let matrix: Vec<_> = (0..rows * 64).map(&mut sample).collect();
        let l: Vec<_> = (0..rows).map(&mut sample).collect();
        let r: Vec<_> = (0..64).map(&mut sample).collect();
        let cols = base_systematic_row_projection_with_layout::<F>(
            &matrix, rows, rows, 64, &l, true,
        ).unwrap();
        let dots = base_systematic_fold_with_layout::<F>(&matrix, rows, rows, 64, &r, true).unwrap();
        let mut expected = vec![F::zero(); 64];
        for (i, row) in matrix.chunks_exact(64).enumerate() {
            for (dst, &x) in expected.iter_mut().zip(row) { *dst += l[i] * x; }
            assert_eq!(dots[i], mixed_row_dot::<F>(row, &r));
        }
        assert_eq!(cols, expected);
    }

    fn check_nonacc_layouts(size: usize, columns: usize, expect_all_rows: bool) {
        let pc = ShortQaNonaccPC::<F>::new(size, columns, 2, 8).unwrap();
        let mut rng = StdRng::seed_from_u64(801 + size as u64);
        let (pp, setup) = pc.setup(&mut rng).unwrap();
        let witness = (0..size)
            .map(|index| F::from_u64((index as u64 + 19) * (index as u64 + 7)))
            .collect::<Vec<_>>();
        let point = (0..size.ilog2())
            .map(|index| F::from_u64(index as u64 + 23))
            .collect::<Vec<_>>();
        let expected_value = mle_eval(&witness, &point).unwrap();
        let code = pp.sequence.top_code().unwrap();
        let n_ext_rows = code.codeword_len().unwrap();
        let n_cols = pp.sequence.base_columns().unwrap();
        let entries =
            encode_columns_first_touch(&witness, code.message_len(), n_ext_rows, |src, dst| {
                code.encode_base_into(src, dst)
            })
            .unwrap();
        let tree = build_base_tree::<F>(&entries, n_ext_rows, n_cols).unwrap();
        let column_commitment = ShortQaFoldCommitment { root: tree.root() };
        let column_cache = ShortQaFoldCommitmentCache {
            systematic_columns: None,
            encoded_entries: entries,
            n_ext_rows,
            n_cols,
            row_major: false,
            tree,
        };
        // Call the fast path directly so this test never mutates process-global
        // environment variables or depends on a caller's ablation settings.
        let (row_commitment, row_cache) = commit_row_owned(code, witness, n_cols).unwrap();
        assert!(row_cache.row_major);
        assert_eq!(row_commitment, column_commitment);
        for row in 0..n_ext_rows {
            assert_eq!(
                base_encoded_row_with_layout(
                    &row_cache.encoded_entries,
                    n_ext_rows,
                    n_cols,
                    row,
                    true
                ),
                base_encoded_row(&column_cache.encoded_entries, n_ext_rows, n_cols, row),
            );
        }
        let (column_value, column_proof) = pc
            .open(&pp, &setup, &column_commitment, &point, column_cache)
            .unwrap();
        let (row_value, row_proof) = pc
            .open(&pp, &setup, &row_commitment, &point, row_cache)
            .unwrap();
        assert_eq!(column_value, expected_value);
        assert_eq!(row_value, expected_value);
        assert_eq!(
            matches!(row_proof.top_round.rows, ShortQaBaseRows::AllRows { .. }),
            expect_all_rows
        );
        assert_eq!(
            row_proof.to_bytes().unwrap(),
            column_proof.to_bytes().unwrap()
        );
        let decoded = ShortQaNonaccProof::<F>::from_bytes(&row_proof.to_bytes().unwrap()).unwrap();
        assert!(pc
            .verify(&pp, &setup, &row_commitment, &point, row_value, &decoded)
            .unwrap());
    }

    #[test]
    fn row_commit_nonacc_all_rows_matches_column_proof_bytes() {
        check_nonacc_layouts(64, 4, true);
    }

    #[test]
    fn row_commit_nonacc_partial_matches_column_proof_bytes() {
        check_nonacc_layouts(1 << 16, 16, false);
    }
}
