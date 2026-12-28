//! Three WHT factors for the 64-column M127 commitment.
//!
//! The parity is H diag(alpha) H. Write a row as (high, middle, low).
//! Transforms on disjoint index bits commute on either side of the diagonal.
//! At 2^24 rows the three factors have 256, 128 and 512 rows respectively.
//! Each worker processes at most 256 strided rows at a time. Only the
//! parity block is transformed. The logical row numbering is unchanged.
use super::*;
use crate::qafold_short::ShortExtensionField;

const COLS: usize = 64;
const LOW: usize = 512;
const CAP: usize = 256;

pub(super) fn enabled(code: &ShortQaCode<F>, cols: usize, kernel: RowKernel) -> bool {
    let rows = code.message_len();
    matches!(kernel, RowKernel::Avx512)
        && cols == COLS
        && code.index() == 2
        && code.has_systematic_first_block()
        && (1 << 19..=1 << 25).contains(&rows)
        && rows.is_power_of_two()
        && stream_tile_rows(rows, cols) == LOW
        && std::env::var("QA_WHT_REGISTER_FUSION").as_deref() != Ok("0")
}

pub(super) fn start(parity: &mut [F]) {
    // Reserve before the optional release of the input allocation.
    // SAFETY: the caller selected the validated AVX-512 path.
    unsafe { avx512::deferred::prepare_stripes(8 * CAP) };
    transform(parity);
}

fn transform(data: &mut [F]) {
    // SAFETY: the encoder validated the selected kernel and shape before
    // invoking any tiled operation. Only complete 64-column rows enter.
    unsafe { avx512::deferred::transform(data, COLS, None) };
}

fn middle(values: &mut [F], count: usize) {
    let stride = LOW * COLS;
    values
        .par_chunks_exact_mut(count * stride)
        .for_each(|slab| {
            for start in (0..stride).step_by(COLS) {
                // SAFETY: the slab is exclusive, with count disjoint stripes.
                // Its last row ends at or before the end of the slab.
                unsafe {
                    avx512::deferred::strided(slab.as_mut_ptr().add(start), stride, count, None)
                };
            }
        });
}

fn high_pair(values: &mut [F], scales: &[F], high: usize, ifma: bool) {
    let stride = values.len() / high;
    let rows = stride / COLS;
    assert_eq!(values.len(), stride * high);
    assert_eq!(scales.len(), rows * high);
    let base = values.as_mut_ptr() as usize;
    (0..rows).into_par_iter().with_min_len(8).for_each(|row| {
        let start = row * COLS;
        let mut diagonal = [F::ZERO; CAP];
        let diagonal = &mut diagonal[..high];
        for (a, block) in diagonal.iter_mut().zip(scales.chunks_exact(rows)) {
            *a = block[row];
        }
        // SAFETY: each job owns exactly [start,start+COLS) in every
        // high slab until the join. finish checked the CPU and the shape.
        let ptr = unsafe { (base as *mut F).add(start) };
        unsafe {
            if ifma {
                avx512::deferred::strided(ptr, stride, high, Some(diagonal));
            } else {
                avx512::deferred::strided(ptr, stride, high, None);
                for (i, &alpha) in diagonal.iter().enumerate() {
                    for value in std::slice::from_raw_parts_mut(ptr.add(i * stride), COLS) {
                        *value = value.mul_base(alpha);
                    }
                }
                avx512::deferred::strided(ptr, stride, high, None);
            }
        }
    });
}

pub(super) fn finish<C>(
    values: &mut [F],
    scales: &[F],
    on_rows: &C,
    profile: Option<&RowEncodeProfile>,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let rows = scales.len();
    let high = 1 << ((rows / LOW).ilog2().div_ceil(2));
    let mid = rows / LOW / high;
    assert!(rows.is_power_of_two() && mid > 0 && mid <= CAP && high <= CAP);
    assert_eq!(values.len(), high * mid * LOW * COLS);
    let t0 = Instant::now();
    middle(values, mid);
    let t1 = Instant::now();
    high_pair(
        values,
        scales,
        high,
        std::is_x86_feature_detected!("avx512ifma"),
    );
    let t2 = Instant::now();
    middle(values, mid);
    values
        .par_chunks_exact_mut(LOW * COLS)
        .enumerate()
        .try_for_each(|(i, tile)| {
            transform(tile);
            on_rows(rows + i * LOW, tile)
        })?;
    if let Some(profile) = profile {
        let timings = [t1 - t0, t2 - t1, t2.elapsed()];
        for (counter, elapsed) in profile.tiles.iter().zip(timings) {
            counter.store(elapsed.as_nanos() as u64, AtomicOrdering::Relaxed);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn three_factors_match_scalar_and_visit_each_tile_once() {
        if !RowKernel::Avx512.supported() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x54494c45);
        let rows = LOW * 8 * 4;
        let alphas: Vec<_> = (0..rows).map(|_| F::rand(&mut rng)).collect();
        let mut values: Vec<_> = (0..rows * COLS).map(|_| F::rand(&mut rng)).collect();
        let mut expected = values.clone();
        wht_rows(&mut expected, COLS, RowKernel::Scalar).unwrap();
        for (row, alpha) in expected.chunks_exact_mut(COLS).zip(&alphas) {
            for value in row {
                *value *= *alpha;
            }
        }
        wht_rows(&mut expected, COLS, RowKernel::Scalar).unwrap();
        values.par_chunks_exact_mut(LOW * COLS).for_each(start);
        let covered: Vec<_> = (0..rows / LOW).map(|_| AtomicUsize::new(0)).collect();
        finish(
            &mut values,
            &alphas,
            &|offset, tile| {
                let i = offset - rows;
                assert_eq!(tile, &expected[i * COLS..(i + LOW) * COLS]);
                assert_eq!(covered[i / LOW].fetch_add(1, Ordering::Relaxed), 0);
                Ok(())
            },
            None,
        )
        .unwrap();
        assert!(covered.iter().all(|x| x.load(Ordering::Relaxed) == 1));
        assert_eq!(values, expected);

        // Check the independent non-IFMA product in the same layout.
        let mut other = values.clone();
        high_pair(&mut values, &alphas, 8, false);
        high_pair(
            &mut other,
            &alphas,
            8,
            std::is_x86_feature_detected!("avx512ifma"),
        );
        assert_eq!(values, other);
    }
}

/// Middle and high factors. Leave the last 512-row transform to the caller,
/// which needs to hash all four panels in the original column order.
pub(super) fn quasar_middle(values: &mut [F], scales: &[F]) {
    let rows = scales.len();
    let high = 1 << ((rows / LOW).ilog2().div_ceil(2));
    let mid = rows / LOW / high;
    assert!(mid > 0 && mid <= CAP && high <= CAP);
    assert_eq!(values.len(), high * mid * LOW * COLS);
    middle(values, mid);
    high_pair(values, scales, high, true);
    middle(values, mid);
}
