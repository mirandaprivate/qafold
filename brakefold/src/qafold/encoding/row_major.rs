//! Row-major Mersenne-127 QA encoding with an optional AVX2 WHT kernel.
//! The logical code and Montgomery representatives match the short-field encoder.

use crate::qafold_short::{Mersenne127 as F, ShortQaCode};
use ark_ff::{AdditiveGroup, BigInt};
use poly_commit::Error;
use rayon::prelude::*;
use std::sync::{atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering}, Mutex};
use std::time::{Duration, Instant};

#[cfg(target_arch = "x86_64")]
#[path = "avx512.rs"]
mod avx512;

#[cfg(target_arch = "x86_64")]
pub(crate) fn project_rows(entries: &[F], weights: &[F], column_sum: bool) -> Vec<F> {
    avx512::deferred::project_rows(entries, weights, column_sum)
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn project_columns(entries: &[F], weights: &[F], column_sum: bool) -> Vec<F> {
    avx512::deferred::project_columns(entries, weights, column_sum)
}

#[cfg(target_arch = "x86_64")]
#[path = "tiles.rs"]
mod tiles;

#[path = "memory.rs"]
mod memory;

#[derive(Clone, Copy, Debug)]
pub enum RowKernel {
    Scalar,
    Avx2,
    Avx512,
}

impl RowKernel {
    /// Selects the best supported kernel without relying on build-host features.
    pub fn best_available() -> Self {
        if Self::Avx512.supported() {
            Self::Avx512
        } else if Self::Avx2.supported() {
            Self::Avx2
        } else {
            Self::Scalar
        }
    }

    pub fn supported(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                {
                    std::is_x86_feature_detected!("avx2")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
            Self::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                {
                    std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && std::is_x86_feature_detected!("avx512dq")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            }
        }
    }
}

fn butterfly(left: &mut [F], right: &mut [F], kernel: RowKernel) {
    assert_eq!(left.len(), right.len());
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel, RowKernel::Avx512) {
        unsafe { avx512::butterfly_512(left, right) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel, RowKernel::Avx2) {
        // The public entry point checks AVX2 support before entering this kernel.
        unsafe { avx2_butterfly(left, right) };
        return;
    }
    for (a, b) in left.iter_mut().zip(right) {
        let x = *a;
        let y = *b;
        *a = x + y;
        *b = x - y;
    }
}

/// Runtime-checked SIMD dispatch shared by row and column encoders.
pub(crate) fn column_butterflies(left: &mut [F], right: &mut [F]) {
    static KERNEL: std::sync::OnceLock<RowKernel> = std::sync::OnceLock::new();
    let kernel = *KERNEL.get_or_init(|| {
        if RowKernel::Avx512.supported() {
            RowKernel::Avx512
        } else if RowKernel::Avx2.supported() {
            RowKernel::Avx2
        } else {
            RowKernel::Scalar
        }
    });
    butterfly(left, right, kernel);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_butterfly(left: &mut [F], right: &mut [F]) {
    use core::arch::x86_64::*;
    let sign = _mm256_set1_epi64x(i64::MIN);
    let one = _mm256_set1_epi64x(1);
    let modulus = _mm256_set_epi64x(i64::MAX, -1, i64::MAX, -1);
    let mut i = 0;
    while i + 2 <= left.len() {
        // Access public limbs explicitly: no assumption about F's Rust struct layout.
        let a = _mm256_set_epi64x(
            left[i + 1].0 .0[1] as i64,
            left[i + 1].0 .0[0] as i64,
            left[i].0 .0[1] as i64,
            left[i].0 .0[0] as i64,
        );
        let b = _mm256_set_epi64x(
            right[i + 1].0 .0[1] as i64,
            right[i + 1].0 .0[0] as i64,
            right[i].0 .0[1] as i64,
            right[i].0 .0[0] as i64,
        );
        let s0 = _mm256_add_epi64(a, b);
        let carry = _mm256_and_si256(
            _mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(s0, sign)),
            one,
        );
        let s = _mm256_add_epi64(s0, _mm256_slli_si256::<8>(carry));
        // Fold bit 127 into bit zero, then canonicalize the possible value p.
        let overflow = _mm256_srli_si256::<8>(_mm256_srli_epi64::<63>(s));
        let masked = _mm256_and_si256(s, modulus);
        let folded = _mm256_add_epi64(masked, overflow);
        let carry2 = _mm256_and_si256(
            _mm256_cmpgt_epi64(
                _mm256_xor_si256(masked, sign),
                _mm256_xor_si256(folded, sign),
            ),
            one,
        );
        let folded = _mm256_add_epi64(folded, _mm256_slli_si256::<8>(carry2));
        let eq = _mm256_cmpeq_epi64(folded, modulus);
        let is_p = _mm256_and_si256(eq, _mm256_permute4x64_epi64::<0xb1>(eq));
        let sum = _mm256_andnot_si256(is_p, folded);

        let d0 = _mm256_sub_epi64(a, b);
        let borrow = _mm256_and_si256(
            _mm256_cmpgt_epi64(_mm256_xor_si256(b, sign), _mm256_xor_si256(a, sign)),
            one,
        );
        let d = _mm256_sub_epi64(d0, _mm256_slli_si256::<8>(borrow));
        // A negative 128-bit difference has bit 127 set. Adding p is equivalent
        // to clearing that bit and subtracting one, with a low-limb borrow.
        let negative = _mm256_srli_si256::<8>(_mm256_srli_epi64::<63>(d));
        let masked_d = _mm256_and_si256(d, modulus);
        let d1 = _mm256_sub_epi64(masked_d, negative);
        let borrow2 = _mm256_and_si256(
            _mm256_cmpeq_epi64(masked_d, _mm256_setzero_si256()),
            negative,
        );
        let diff = _mm256_sub_epi64(d1, _mm256_slli_si256::<8>(borrow2));
        let mut sums = [0u64; 4];
        let mut diffs = [0u64; 4];
        _mm256_storeu_si256(sums.as_mut_ptr().cast(), sum);
        _mm256_storeu_si256(diffs.as_mut_ptr().cast(), diff);
        left[i] = F::new_unchecked(BigInt([sums[0], sums[1]]));
        left[i + 1] = F::new_unchecked(BigInt([sums[2], sums[3]]));
        right[i] = F::new_unchecked(BigInt([diffs[0], diffs[1]]));
        right[i + 1] = F::new_unchecked(BigInt([diffs[2], diffs[3]]));
        i += 2;
    }
    for (a, b) in left[i..].iter_mut().zip(&mut right[i..]) {
        let x = *a;
        let y = *b;
        *a = x + y;
        *b = x - y;
    }
}

/// Transforms the row dimension, with all columns of a row contiguous.
pub fn wht_rows(values: &mut [F], cols: usize, kernel: RowKernel) -> Result<(), Error> {
    if cols == 0
        || values.is_empty()
        || values.len() % cols != 0
        || !(values.len() / cols).is_power_of_two()
        || !kernel.supported()
    {
        return Err(Error::EncodingError);
    }
    let rows = values.len() / cols;
    let tile_rows = 4096usize.min(rows);
    let tile_len = tile_rows * cols;
    values.par_chunks_mut(tile_len).for_each(|tile| {
        // A column strip keeps twelve stages in cache without transposing the
        // row-major matrix. Eight columns occupy 512 KiB across 4096 rows.
        for column in (0..cols).step_by(8) {
            let end = (column + 8).min(cols);
            let mut half = cols;
            while half < tile.len() {
                for block in tile.chunks_mut(half * 2) {
                    let (left, right) = block.split_at_mut(half);
                    for (a, b) in left.chunks_mut(cols).zip(right.chunks_mut(cols)) {
                        butterfly(&mut a[column..end], &mut b[column..end], kernel);
                    }
                }
                half *= 2;
            }
        }
    });
    let mut half = tile_len;
    while half < values.len() {
        values.par_chunks_mut(half * 2).for_each(|block| {
            let (left, right) = block.split_at_mut(half);
            left.par_chunks_mut(4096)
                .zip(right.par_chunks_mut(4096))
                .for_each(|(a, b)| butterfly(a, b, kernel));
        });
        half *= 2;
    }
    Ok(())
}

/// Encodes an already row-major message into an allocated row-major output.
/// Performs the same WHT/product/WHT operations as ShortQaCode::encode_base_into.
pub fn encode_rows(
    code: &ShortQaCode<F>,
    message: &[F],
    cols: usize,
    output: &mut [F],
    kernel: RowKernel,
) -> Result<(), Error> {
    let k = code.message_len();
    if cols == 0
        || message.len() != k.checked_mul(cols).ok_or(Error::EncodingError)?
        || output.len()
            != code
                .codeword_len()?
                .checked_mul(cols)
                .ok_or(Error::EncodingError)?
        || !kernel.supported()
    {
        return Err(Error::EncodingError);
    }
    let (spectrum, rest) = output.split_at_mut(message.len());
    spectrum
        .par_chunks_mut(4096)
        .zip(message.par_chunks(4096))
        .for_each(|(dst, src)| dst.copy_from_slice(src));
    wht_rows(spectrum, cols, kernel)?;
    for (block, alpha) in rest.chunks_mut(message.len()).zip(&code.alphas()[1..]) {
        block
            .par_chunks_mut(cols)
            .zip(spectrum.par_chunks(cols))
            .zip(alpha.par_iter())
            .for_each(|((target, source), a)| {
                for (dst, src) in target.iter_mut().zip(source) {
                    *dst = *src * *a;
                }
            });
        wht_rows(block, cols, kernel)?;
    }
    spectrum
        .par_chunks_mut(cols)
        .zip(code.alphas()[0].par_iter())
        .for_each(|(row, a)| {
            for v in row {
                *v *= *a;
            }
        });
    wht_rows(spectrum, cols, kernel)
}

/// Target working set for the final, independently completed row tiles.
const STREAM_TILE_BYTES: usize = 1 << 19;
/// Each top-pass job touches at most sixteen 2 KiB lane strips.
const STREAM_STRIPE_ELEMENTS: usize = 128;

fn stream_tile_rows(rows: usize, cols: usize) -> usize {
    let target = (STREAM_TILE_BYTES / core::mem::size_of::<F>() / cols).max(1);
    let power = 1usize << (usize::BITS - 1 - target.leading_zeros());
    power.min(rows)
}

/// A single vector has no outer column parallelism. Keep each final
/// 16K-element transform local, including its last three dimensions.
#[cfg(target_arch = "x86_64")]
pub(crate) fn wht_projection_512(values: &mut [F]) -> Result<(), Error> {
    if !values.len().is_power_of_two() || values.len() < 8 || !RowKernel::Avx512.supported() {
        return Err(Error::EncodingError);
    }
    let mut block = values.len();
    while block > 16384 {
        let lanes = 1usize << (block / 16384).trailing_zeros().min(4);
        wht_rows_upper_pass(values, block, lanes, RowKernel::Avx512, true);
        block /= lanes;
    }
    values.par_chunks_exact_mut(block).for_each(|tile| {
        // SAFETY: the kernel is available and each worker owns complete lanes.
        unsafe { avx512::deferred::transform(tile, 1, None) };
    });
    Ok(())
}

/// One upper pass with up to four commuting WHT dimensions fused in a small strip.
fn wht_rows_upper_pass(
    values: &mut [F], block_len: usize, lanes: usize, kernel: RowKernel,
    register_fusion: bool,
) {
    let lane_len = block_len / lanes;
    let stripes = lane_len.div_ceil(STREAM_STRIPE_ELEMENTS);
    let jobs = (values.len() / block_len) * stripes;
    let address = values.as_mut_ptr() as usize;
    (0..jobs).into_par_iter().for_each(|job| {
        let block = job / stripes;
        let offset = (job % stripes) * STREAM_STRIPE_ELEMENTS;
        let width = STREAM_STRIPE_ELEMENTS.min(lane_len - offset);
        #[cfg(target_arch = "x86_64")]
        if register_fusion {
            // SAFETY: the same disjoint (block, stripe) ownership below applies;
            // every lane remains within this initialized, exclusively held block.
            unsafe {
                avx512::fused_strip_512(
                    (address as *mut F).add(block * block_len), lane_len, lanes, offset, width,
                );
            }
            return;
        }
        let mut distance = lanes / 2;
        while distance != 0 {
            for group in (0..lanes).step_by(2 * distance) {
                for lane in group..group + distance {
                    let left_offset = block * block_len + lane * lane_len + offset;
                    let right_offset = left_offset + distance * lane_len;
                    // SAFETY: different jobs own disjoint strips of every lane in
                    // disjoint blocks. Within one job these two lanes differ, and
                    // the views end before the next butterfly. The caller retains
                    // exclusive ownership of the initialized allocation until join.
                    unsafe {
                        let ptr = address as *mut F;
                        let left = core::slice::from_raw_parts_mut(ptr.add(left_offset), width);
                        let right = core::slice::from_raw_parts_mut(ptr.add(right_offset), width);
                        butterfly(left, right, kernel);
                    }
                }
            }
            distance /= 2;
        }
    });
}

/// Optional attribution counters for the unchanged production pipeline.
/// Worker elapsed sums overlap each other and the recorded wall intervals.
#[derive(Default)]
struct RowEncodeProfile {
    systematic: AtomicBool,
    upper_passes: [Mutex<Vec<(usize, usize, u64)>>; 2],
    wht_wall_ns: [AtomicU64; 2],
    low_wht_worker_ns: [AtomicU64; 2],
    scale_worker_ns: [AtomicU64; 2],
    callback_worker_ns: [AtomicU64; 2],
    tile_count: [AtomicU64; 2],
    tiles: [AtomicU64; 3],
    systematic_wall_ns: AtomicU64,
    systematic_callback_worker_ns: AtomicU64,
    systematic_tile_count: AtomicU64,
}

impl RowEncodeProfile {
    fn report(&self, rows: usize, cols: usize, initialization: Duration,
              input_drop: Option<Duration>, encoding_and_drop: Duration) {
        let seconds = |value: &AtomicU64| value.load(AtomicOrdering::Relaxed) as f64 * 1e-9;
        eprintln!("[qa-encode-profile] mode=production_no_extra_barriers rows={rows} cols={cols} systematic_index2={} counters=overlapping_not_additive",
                  self.systematic.load(AtomicOrdering::Relaxed));
        eprintln!("[qa-encode-profile] stage=input_initialization scope=wall seconds={:.9}", initialization.as_secs_f64());
        if let Some(input_drop) = input_drop {
            eprintln!("[qa-encode-profile] stage=input_drop scope=worker_elapsed overlaps=encoding seconds={:.9}", input_drop.as_secs_f64());
            eprintln!("[qa-encode-profile] stage=encoding_and_input_drop_joined scope=wall seconds={:.9}", encoding_and_drop.as_secs_f64());
        } else {
            eprintln!("[qa-encode-profile] stage=parity_finish scope=wall systematic_input=retained_until_open seconds={:.9}", encoding_and_drop.as_secs_f64());
        }
        if self.tiles[0].load(AtomicOrdering::Relaxed) > 0 {
            eprintln!("[qa-encode-profile] input_initialization_includes=transpose,systematic_hash,low_wht");
            for (label, time) in ["middle_wht", "high_wht_scale_wht", "middle_low_wht_and_parity_hash"]
                .iter().zip(&self.tiles)
            {
                eprintln!("[qa-encode-profile] stage={label} scope=wall seconds={:.9}", seconds(time));
            }
            return;
        }
        eprintln!("[qa-encode-profile] stage=systematic_publish scope=wall overlaps=parity_wht_and_input_drop seconds={:.9}", seconds(&self.systematic_wall_ns));
        eprintln!("[qa-encode-profile] stage=systematic_leaf_callback scope=worker_elapsed_sum tiles={} seconds={:.9}",
                  self.systematic_tile_count.load(AtomicOrdering::Relaxed), seconds(&self.systematic_callback_worker_ns));
        for phase in 0..2 {
            let transform = phase + 1;
            eprintln!("[qa-encode-profile] stage=wht{transform}_including_scale_callback scope=wall seconds={:.9}", seconds(&self.wht_wall_ns[phase]));
            for (pass, &(block_rows, lanes, nanos)) in self.upper_passes[phase].lock().unwrap().iter().enumerate() {
                eprintln!("[qa-encode-profile] stage=wht{transform}_upper_pass pass={pass} block_rows={block_rows} fused_lanes={lanes} scope=wall seconds={:.9}", nanos as f64 * 1e-9);
            }
            let tiles = self.tile_count[phase].load(AtomicOrdering::Relaxed);
            for (name, counter) in [("low_wht", &self.low_wht_worker_ns[phase]),
                                    ("alpha_multiply", &self.scale_worker_ns[phase]),
                                    ("callback", &self.callback_worker_ns[phase])] {
                let callback_kind = if phase == 0 { "noop" } else { "leaf_hash" };
                eprintln!("[qa-encode-profile] stage=wht{transform}_{name} scope=worker_elapsed_sum tiles={tiles} callback_kind={callback_kind} seconds={:.9}", seconds(counter));
            }
        }
    }
}

/// Completes a row WHT in high-to-low order, publishing each final tile once.
///
/// Hadamard dimensions commute, so reversing their order preserves the natural
/// output order. The callback may run concurrently and receives disjoint row
/// ranges; no published row is modified again by this transform.
fn wht_rows_stream_with<C>(
    values: &mut [F],
    cols: usize,
    row_offset: usize,
    kernel: RowKernel,
    on_rows: &C,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    wht_rows_stream_scaled_with(values, cols, row_offset, kernel, None, on_rows)
}

/// Optionally applies a diagonal while the last WHT tile is still cache-resident.
fn wht_rows_stream_scaled_with<C>(
    values: &mut [F],
    cols: usize,
    row_offset: usize,
    kernel: RowKernel,
    scales: Option<&[F]>,
    on_rows: &C,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    wht_rows_stream_scaled_profiled_with(values, cols, row_offset, kernel, scales, on_rows, None, 0)
}

fn wht_rows_stream_scaled_profiled_with<C>(
    values: &mut [F], cols: usize, row_offset: usize, kernel: RowKernel,
    scales: Option<&[F]>, on_rows: &C, profile: Option<&RowEncodeProfile>, phase: usize,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let transform_start = profile.map(|_| Instant::now());
    let rows = values.len() / cols;
    debug_assert!(scales.is_none_or(|scales| scales.len() == rows));
    let register_fusion = matches!(kernel, RowKernel::Avx512)
        && std::env::var("QA_WHT_REGISTER_FUSION").as_deref() != Ok("0");
    let tile_rows = stream_tile_rows(rows, cols);
    let mut block_rows = rows;
    while block_rows > tile_rows {
        let remaining = (block_rows / tile_rows).trailing_zeros() as usize;
        let lanes = 1usize << remaining.min(4);
        let started = profile.map(|_| Instant::now());
        wht_rows_upper_pass(values, block_rows * cols, lanes, kernel, register_fusion);
        if let (Some(profile), Some(started)) = (profile, started) {
            profile.upper_passes[phase].lock().unwrap()
                .push((block_rows, lanes, started.elapsed().as_nanos() as u64));
        }
        block_rows /= lanes;
    }
    let result = values
        .par_chunks_mut(tile_rows * cols)
        .enumerate()
        .try_for_each(|(tile_index, tile)| {
            let low_start = profile.map(|_| Instant::now());
            let mut block_len = tile.len();
            while block_len > cols {
                #[cfg(target_arch = "x86_64")]
                if register_fusion {
                    let dimensions = (block_len / cols).trailing_zeros() as usize;
                    let lanes = 1usize << dimensions.min(4);
                    let lane_len = block_len / lanes;
                    for block in tile.chunks_mut(block_len) {
                        // SAFETY: this worker exclusively owns the whole tile;
                        // each lane is an initialized, disjoint slice of block.
                        unsafe {
                            avx512::fused_strip_512(block.as_mut_ptr(), lane_len, lanes, 0, lane_len);
                        }
                    }
                    block_len /= lanes;
                    continue;
                }
                for block in tile.chunks_mut(block_len) {
                    let (left, right) = block.split_at_mut(block_len / 2);
                    butterfly(left, right, kernel);
                }
                block_len /= 2;
            }
            if let (Some(profile), Some(started)) = (profile, low_start) {
                profile.low_wht_worker_ns[phase].fetch_add(started.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
            }
            let scale_start = profile.filter(|_| scales.is_some()).map(|_| Instant::now());
            if let Some(scales) = scales {
                for (row, scale) in tile.chunks_mut(cols).zip(&scales[tile_index * tile_rows..]) {
                    for value in row {
                        *value = <F as crate::qafold_short::ShortExtensionField<F>>::mul_base(*value, *scale);
                    }
                }
            }
            if let (Some(profile), Some(started)) = (profile, scale_start) {
                profile.scale_worker_ns[phase].fetch_add(started.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
            }
            let callback_start = profile.map(|_| Instant::now());
            let result = on_rows(row_offset + tile_index * tile_rows, tile);
            if let (Some(profile), Some(started)) = (profile, callback_start) {
                profile.callback_worker_ns[phase].fetch_add(started.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
                profile.tile_count[phase].fetch_add(1, AtomicOrdering::Relaxed);
            }
            result
        });
    if let (Some(profile), Some(started)) = (profile, transform_start) {
        profile.wht_wall_ns[phase].fetch_add(started.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
    }
    result
}

fn publish_row_tiles<C>(
    values: &[F],
    cols: usize,
    row_offset: usize,
    on_rows: &C,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let tile_rows = stream_tile_rows(values.len() / cols, cols);
    values
        .par_chunks(tile_rows * cols)
        .enumerate()
        .try_for_each(|(i, tile)| on_rows(row_offset + i * tile_rows, tile))
}

fn publish_row_tiles_profiled<C>(
    values: &[F], cols: usize, row_offset: usize, on_rows: &C,
    profile: Option<&RowEncodeProfile>,
) -> Result<(), Error>
where C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let started = profile.map(|_| Instant::now());
    let result = publish_row_tiles(values, cols, row_offset, &|first_row, rows| {
        let callback_start = profile.map(|_| Instant::now());
        let result = on_rows(first_row, rows);
        if let (Some(profile), Some(started)) = (profile, callback_start) {
            profile.systematic_callback_worker_ns.fetch_add(started.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
            profile.systematic_tile_count.fetch_add(1, AtomicOrdering::Relaxed);
        }
        result
    });
    if let (Some(profile), Some(started)) = (profile, started) {
        profile.systematic_wall_ns.fetch_add(started.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
    }
    result
}

fn validate_stream_shape(
    code: &ShortQaCode<F>,
    message_len: usize,
    cols: usize,
    output_len: usize,
    kernel: RowKernel,
) -> Result<(), Error> {
    if cols == 0
        || !kernel.supported()
        || message_len
            != code
                .message_len()
                .checked_mul(cols)
                .ok_or(Error::EncodingError)?
        || output_len
            != code
                .codeword_len()?
                .checked_mul(cols)
                .ok_or(Error::EncodingError)?
    {
        return Err(Error::EncodingError);
    }
    Ok(())
}

/// Encodes row-major blocks initially holding identical copies of the message.
fn encode_initialized_rows_with<C>(
    code: &ShortQaCode<F>,
    cols: usize,
    output: &mut [F],
    kernel: RowKernel,
    on_rows: &C,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    encode_initialized_rows_profiled_with(code, cols, output, kernel, on_rows, None)
}

fn encode_initialized_rows_profiled_with<C>(
    code: &ShortQaCode<F>, cols: usize, output: &mut [F], kernel: RowKernel,
    on_rows: &C, profile: Option<&RowEncodeProfile>,
) -> Result<(), Error>
where C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let rows = code.message_len();
    let matrix_len = rows * cols;
    let (first, rest) = output.split_at_mut(matrix_len);
    if code.index() == 2 && code.has_systematic_first_block() {
        if let Some(profile) = profile {
            profile.systematic.store(true, AtomicOrdering::Relaxed);
        }
        let (published, encoded) = rayon::join(
            || publish_row_tiles_profiled(first, cols, 0, on_rows, profile),
            || {
                wht_rows_stream_scaled_profiled_with(
                    rest,
                    cols,
                    rows,
                    kernel,
                    Some(&code.alphas()[1]),
                    &|_, _| Ok(()),
                    profile, 0,
                )?;
                wht_rows_stream_scaled_profiled_with(rest, cols, rows, kernel, None, on_rows, profile, 1)
            },
        );
        published?;
        encoded?;
        return Ok(());
    }

    // General generators need the original H/alpha/H map in every block.
    wht_rows_stream_with(first, cols, 0, kernel, &|_, _| Ok(()))?;
    for (block_index, (block, alpha)) in rest
        .chunks_mut(matrix_len)
        .zip(&code.alphas()[1..])
        .enumerate()
    {
        block
            .par_chunks_mut(cols)
            .zip(first.par_chunks(cols))
            .zip(alpha.par_iter())
            .for_each(|((dst, src), alpha)| {
                for (dst, src) in dst.iter_mut().zip(src) {
                    *dst = <F as crate::qafold_short::ShortExtensionField<F>>::mul_base(*src, *alpha);
                }
            });
        wht_rows_stream_with(block, cols, (block_index + 1) * rows, kernel, on_rows)?;
    }
    first
        .par_chunks_mut(cols)
        .zip(code.alphas()[0].par_iter())
        .for_each(|(row, alpha)| {
            for value in row {
                *value = <F as crate::qafold_short::ShortExtensionField<F>>::mul_base(*value, *alpha);
            }
        });
    wht_rows_stream_with(first, cols, 0, kernel, on_rows)
}

/// Encodes a column-major input into row-major output and streams final row tiles.
///
/// The output is caller-owned and already initialized. Its previous contents are
/// ignored. The callback receives final rows in unspecified parallel order, with
/// each row covered exactly once on success. No full-size scratch is allocated.
pub fn encode_columns_to_rows_with<C>(
    code: &ShortQaCode<F>,
    message: &[F],
    cols: usize,
    output: &mut [F],
    kernel: RowKernel,
    on_rows: C,
) -> Result<(), Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    validate_stream_shape(code, message.len(), cols, output.len(), kernel)?;
    let rows = code.message_len();
    let matrix_len = message.len();
    let tile_rows = stream_tile_rows(rows, cols);
    output.par_chunks_mut(matrix_len).for_each(|block| {
        block
            .par_chunks_mut(tile_rows * cols)
            .enumerate()
            .for_each(|(tile_index, tile)| {
                let start_row = tile_index * tile_rows;
                for column in 0..cols {
                    for row in 0..tile.len() / cols {
                        tile[row * cols + column] = message[column * rows + start_row + row];
                    }
                }
            });
    });
    encode_initialized_rows_with(code, cols, output, kernel, &on_rows)
}

/// Allocates and first-touches row-major output directly from a column-major input.
///
/// Every output slot is written once before its length is exposed. In particular,
/// the systematic/parity pair is initialized without a prior zero-fill or a
/// full-matrix scratch buffer. Input conversion is part of this call.
pub fn encode_columns_to_rows_owned_with<C>(
    code: &ShortQaCode<F>,
    message: &[F],
    cols: usize,
    kernel: RowKernel,
    on_rows: C,
) -> Result<Vec<F>, Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let mut output = initialize_columns_as_rows(code, message, cols, kernel, |_, _, _| Ok(()))?;
    encode_initialized_rows_with(code, cols, &mut output, kernel, &on_rows)?;
    Ok(output)
}

/// Consumes the source once row initialization has finished, overlapping its
/// deallocation with encoding on the existing Rayon pool. Both operations are
/// joined before returning, so all allocation and destruction costs remain in
/// the caller's Commit boundary, including callback error and panic paths.
pub(crate) fn encode_columns_to_rows_consumed_with<C>(
    code: &ShortQaCode<F>,
    message: Vec<F>,
    cols: usize,
    kernel: RowKernel,
    on_rows: C,
) -> Result<Vec<F>, Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let profile = (std::env::var("QA_COMMIT_PROFILE").as_deref() == Ok("1"))
        .then(RowEncodeProfile::default);
    let initialization_start = profile.as_ref().map(|_| Instant::now());
    #[cfg(target_arch = "x86_64")]
    let tiled = tiles::enabled(code, cols, kernel);
    let mut output = initialize_columns_as_rows(
        code, &message, cols, kernel, |row, systematic, _parity| {
            #[cfg(target_arch = "x86_64")]
            if tiled {
                tiles::start(_parity);
                return on_rows(row, systematic);
            }
            let _ = (row, systematic);
            Ok(())
        },
    )?;
    let initialization = initialization_start.map(|started| started.elapsed());
    let joined_start = profile.as_ref().map(|_| Instant::now());
    let (input_drop, encoded) = rayon::join(
        || {
            let started = profile.as_ref().map(|_| Instant::now());
            drop(message);
            started.map(|started| started.elapsed())
        },
        || {
            #[cfg(target_arch = "x86_64")]
            if tiled {
                let parity = &mut output[code.message_len() * cols..];
                if let Some(profile) = &profile {
                    profile.systematic.store(true, AtomicOrdering::Relaxed);
                }
                return tiles::finish(parity, &code.alphas()[1], &on_rows, profile.as_ref());
            }
            encode_initialized_rows_profiled_with(code, cols, &mut output, kernel, &on_rows, profile.as_ref())
        },
    );
    if let (Some(profile), Some(initialization), Some(input_drop), Some(joined_start)) =
        (profile.as_ref(), initialization, input_drop, joined_start) {
        profile.report(code.message_len(), cols, initialization, Some(input_drop), joined_start.elapsed());
    }
    encoded?;
    Ok(output)
}

/// Allocate capacity without populating pages. Large allocations request the
/// same Linux THP policy as the encoder. There is no fallback cost on failure
/// beyond the hint itself. QA_CODEWORD_HUGEPAGES=0 disables the hint.
pub fn buffer_with_capacity<T>(capacity: usize) -> Vec<T> {
    let mut buffer = Vec::<T>::with_capacity(capacity);
    let bytes = capacity * core::mem::size_of::<T>();
    // SAFETY: the fresh allocation owns the entire range. The helper reads
    // no bytes and only advises complete pages inside that range.
    unsafe {
        let _ = memory::advise_codeword_hugepages(buffer.as_mut_ptr().cast(), bytes);
    }
    buffer
}

fn transpose_tile(
    message: &[F],
    rows: usize,
    cols: usize,
    start_row: usize,
    first: &mut [std::mem::MaybeUninit<F>],
) {
    debug_assert_eq!(first.len() % cols, 0);
    // Complete four adjacent 16-byte fields before moving to the
    // next row. Each source slice is sequential.
    for col in (0..cols).step_by(4) {
        if col + 4 <= cols {
            let i = col * rows + start_row;
            let len = first.len() / cols;
            let a = &message[i..i + len];
            let b = &message[i + rows..i + rows + len];
            let c = &message[i + 2 * rows..i + 2 * rows + len];
            let d = &message[i + 3 * rows..i + 3 * rows + len];
            for (j, row) in first.chunks_exact_mut(cols).enumerate() {
                let dst = &mut row[col..col + 4];
                dst[0].write(a[j]);
                dst[1].write(b[j]);
                dst[2].write(c[j]);
                dst[3].write(d[j]);
            }
        } else {
            for column in col..cols {
                for (j, row) in first.chunks_exact_mut(cols).enumerate() {
                    row[column].write(message[column * rows + start_row + j]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn can_keep_columns(code: &ShortQaCode<F>, cols: usize, kernel: RowKernel) -> bool {
    tiles::enabled(code, cols, kernel)
        && kernel.supported()
        && std::is_x86_feature_detected!("avx512ifma")
}

/// The input already is the systematic codeword. Transpose each tile into the
/// future parity allocation, authenticate its rows, then overwrite just that
/// tile with the low WHT. All systematic callbacks finish before parity output.
#[cfg(target_arch = "x86_64")]
pub(crate) fn encode_parity_with<C>(
    code: &ShortQaCode<F>,
    message: &[F],
    cols: usize,
    kernel: RowKernel,
    on_rows: C,
) -> Result<Vec<F>, Error>
where
    C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let rows = code.message_len();
    if !can_keep_columns(code, cols, kernel)
        || rows.checked_mul(cols) != Some(message.len())
        || rows.checked_mul(2) != Some(code.codeword_len()?)
    {
        return Err(Error::EncodingError);
    }
    let profile =
        (std::env::var("QA_COMMIT_PROFILE").as_deref() == Ok("1")).then(RowEncodeProfile::default);
    let start = profile.as_ref().map(|_| Instant::now());
    let mut parity = buffer_with_capacity::<F>(message.len());
    let tile_rows = stream_tile_rows(rows, cols);
    parity.spare_capacity_mut()[..message.len()]
        .par_chunks_mut(tile_rows * cols)
        .enumerate()
        .try_for_each(|(i, uninit)| {
            let offset = i * tile_rows;
            transpose_tile(message, rows, cols, offset, uninit);
            // SAFETY: transpose_tile initialized all complete rows of this
            // disjoint tile. F is Copy and an error leaves parity.len() at 0.
            let tile = unsafe {
                std::slice::from_raw_parts_mut(uninit.as_mut_ptr().cast::<F>(), uninit.len())
            };
            on_rows(offset, tile)?;
            tiles::start(tile);
            Ok::<(), Error>(())
        })?;
    // SAFETY: all chunks, including the last, have joined successfully.
    unsafe {
        parity.set_len(message.len());
    }
    let first = start.map(|t| t.elapsed());
    let next = profile.as_ref().map(|_| Instant::now());
    tiles::finish(&mut parity, &code.alphas()[1], &on_rows, profile.as_ref())?;
    if let (Some(p), Some(init), Some(t)) = (profile, first, next) {
        p.systematic.store(true, AtomicOrdering::Relaxed);
        p.report(rows, cols, init, None, t.elapsed());
    }
    Ok(parity)
}

fn initialize_columns_as_rows(
    code: &ShortQaCode<F>,
    message: &[F],
    cols: usize,
    kernel: RowKernel,
    finalize: impl Fn(usize, &[F], &mut [F]) -> Result<(), Error> + Sync,
) -> Result<Vec<F>, Error> {
    let output_len = code
        .codeword_len()?
        .checked_mul(cols)
        .ok_or(Error::EncodingError)?;
    validate_stream_shape(code, message.len(), cols, output_len, kernel)?;
    let rows = code.message_len();
    let tile_rows = stream_tile_rows(rows, cols);
    let mut output = Vec::<F>::with_capacity(output_len);
    let allocation_bytes = output_len.checked_mul(core::mem::size_of::<F>())
        .ok_or(Error::EncodingError)?;
    // SAFETY: the fresh allocation owns this complete byte range; the helper
    // only requests a memory policy and never reads uninitialized field values.
    let hugepage_hint = unsafe {
        memory::advise_codeword_hugepages(output.as_mut_ptr().cast::<u8>(), allocation_bytes)
    };
    if std::env::var_os("QA_COMMIT_TIMING").is_some()
        || std::env::var("QA_COMMIT_PROFILE").as_deref() == Ok("1") {
        eprintln!("[qa-commit] detail=codeword_hugepage_hint allocation_bytes={allocation_bytes} result={hugepage_hint:?} hint_only=true");
    }
    let uninitialized = &mut output.spare_capacity_mut()[..output_len];
    if code.index() == 2 {
        // Read each source value once while first-touching both codeword blocks.
        let (first, second) = uninitialized.split_at_mut(message.len());
        first
            .par_chunks_mut(tile_rows * cols)
            .zip(second.par_chunks_mut(tile_rows * cols))
            .enumerate()
            .try_for_each(|(tile_index, (first, second))| {
                let start_row = tile_index * tile_rows;
                transpose_tile(message, rows, cols, start_row, first);
                second.copy_from_slice(first);
                // SAFETY: the loop has written all columns of each row,
                // and the two disjoint tiles are owned by this worker.
                let first = unsafe { std::slice::from_raw_parts(first.as_ptr().cast::<F>(), first.len()) };
                let second = unsafe { std::slice::from_raw_parts_mut(second.as_mut_ptr().cast::<F>(), second.len()) };
                finalize(start_row, first, second)
            })?;
    } else {
        uninitialized
            .par_chunks_mut(message.len())
            .for_each(|block| {
                block.par_chunks_mut(tile_rows * cols).enumerate().for_each(
                    |(tile_index, tile)| {
                        let start_row = tile_index * tile_rows;
                        for column in 0..cols {
                            for row in 0..tile.len() / cols {
                                tile[row * cols + column]
                                    .write(message[column * rows + start_row + row]);
                            }
                        }
                    },
                );
            });
    }
    // SAFETY: every slot in output_len was initialized by a joined task. F is
    // Copy, so a panic before this point leaves no elements requiring drops.
    unsafe { output.set_len(output_len) };
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{Field, UniformRand};
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn reference_from_columns(code: &ShortQaCode<F>, message: &[F], cols: usize) -> Vec<F> {
        let rows = code.message_len();
        let encoded_rows = code.codeword_len().unwrap();
        let mut expected = vec![F::ZERO; encoded_rows * cols];
        for column in 0..cols {
            let mut encoded = vec![F::ZERO; encoded_rows];
            code.encode_base_into(&message[column * rows..(column + 1) * rows], &mut encoded)
                .unwrap();
            for (row, value) in encoded.into_iter().enumerate() {
                expected[row * cols + column] = value;
            }
        }
        expected
    }

    fn check_streamed_code(code: &ShortQaCode<F>, cols: usize, rng: &mut StdRng) {
        let rows = code.message_len();
        let mut message: Vec<F> = (0..rows * cols).map(|_| F::rand(rng)).collect();
        let boundaries = [
            F::ZERO,
            F::ONE,
            -F::ONE,
            F::new_unchecked(BigInt([u64::MAX, 0])),
            F::new_unchecked(BigInt([0, 1])),
        ];
        for (slot, value) in message.iter_mut().zip(boundaries) {
            *slot = value;
        }
        let expected = reference_from_columns(code, &message, cols);
        let coverage: Vec<_> = (0..code.codeword_len().unwrap())
            .map(|_| AtomicUsize::new(0))
            .collect();
        let consume = |start: usize, tile: &[F]| {
            assert_eq!(tile.len() % cols, 0);
            assert_eq!(tile, &expected[start * cols..start * cols + tile.len()]);
            for count in &coverage[start..start + tile.len() / cols] {
                assert_eq!(
                    count.fetch_add(1, Ordering::Relaxed),
                    0,
                    "duplicate callback row"
                );
            }
            Ok(())
        };
        let kernel = RowKernel::best_available();
        let owned =
            encode_columns_to_rows_owned_with(code, &message, cols, kernel, consume).unwrap();
        assert_eq!(owned, expected);
        assert!(coverage
            .iter()
            .all(|count| count.load(Ordering::Relaxed) == 1));
        drop(owned);
        for count in &coverage {
            count.store(0, Ordering::Relaxed);
        }
        let consumed =
            encode_columns_to_rows_consumed_with(code, message.clone(), cols, kernel, consume).unwrap();
        assert_eq!(consumed, expected);
        assert!(coverage
            .iter()
            .all(|count| count.load(Ordering::Relaxed) == 1));
        drop(consumed);
        for count in &coverage {
            count.store(0, Ordering::Relaxed);
        }
        let mut into = vec![F::ONE; expected.len()];
        encode_columns_to_rows_with(code, &message, cols, &mut into, kernel, consume).unwrap();
        assert_eq!(into, expected);
        assert!(coverage
            .iter()
            .all(|count| count.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn streamed_systematic_encoding_matches_reference_and_publishes_once() {
        let mut rng = StdRng::seed_from_u64(0x51337);
        for (rows, cols) in [
            (1, 3),
            (2, 64),
            (64, 1),
            (512, 8),
            (2048, 64),
            (65536, 3),
            (16384, 64),
        ] {
            let code = ShortQaCode::<F>::sample_systematic(rows, 2, [71; 32]).unwrap();
            assert!(code.has_systematic_first_block());
            check_streamed_code(&code, cols, &mut rng);
        }
    }

    #[test]
    fn streamed_general_generators_preserve_nonidentity_first_block() {
        let mut rng = StdRng::seed_from_u64(0x51338);
        for (rows, cols, index) in [(1, 3, 2), (32, 3, 2), (1024, 64, 2), (1024, 3, 4)] {
            let mut coefficients: Vec<Vec<F>> = (0..index)
                .map(|_| (0..rows).map(|_| F::rand(&mut rng)).collect())
                .collect();
            coefficients[0].fill(F::ZERO);
            coefficients[0][0] = F::from(2u64);
            let code = ShortQaCode::<F>::from_group_algebra(coefficients).unwrap();
            assert!(!code.has_systematic_first_block());
            check_streamed_code(&code, cols, &mut rng);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn deferred_tiles_match_scalar_at_limb_boundaries() {
        if !RowKernel::Avx512.supported() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x5141_5449_4c45);
        let p = (1u128 << 127) - 1;
        let raw = [0, 1, (1 << 42) - 1, 1 << 42, (1 << 84) - 1, 1 << 84, p - 2, p - 1];
        for log in 6..=12 {
            let cols = 32;
            let mut v: Vec<_> = (0..cols * (1 << log))
                .map(|i| {
                    if i % cols >= 24 {
                        return F::rand(&mut rng);
                    }
                    let x = match i % cols / 8 {
                        0 => raw[i % 8],
                        1 => raw[(i + i / cols) % 8],
                        _ if (i / cols) % 2 == 0 => p - 1,
                        _ => 0,
                    };
                    F::new_unchecked(BigInt([x as u64, (x >> 64) as u64]))
                })
                .collect();
            let mut expected = v.clone();
            wht_rows(&mut expected, cols, RowKernel::Scalar).unwrap();
            if std::is_x86_feature_detected!("avx512ifma") {
                let scales: Vec<_> = (0..1 << log)
                    .map(|i| if i % 2 == 0 { v[(i / 2) % 8] } else { F::rand(&mut rng) })
                    .collect();
                let mut reference = expected.clone();
                for (row, alpha) in reference.chunks_exact_mut(cols).zip(&scales) {
                    for x in row {
                        *x *= *alpha;
                    }
                }
                wht_rows(&mut reference, cols, RowKernel::Scalar).unwrap();
                let mut fused = v.clone();
                // SAFETY: all required AVX-512 features are detected above.
                unsafe { avx512::deferred::transform(&mut fused, cols, Some(&scales)) };
                assert_eq!(fused, reference, "paired transform log={log}");
            }
            // SAFETY: CPU features and complete eight-column groups checked above.
            unsafe { avx512::deferred::transform(&mut v, cols, None) };
            assert_eq!(v, expected, "log={log}");
        }
    }

    #[test]
    fn streamed_wht_matches_all_supported_kernels() {
        let mut rng = StdRng::seed_from_u64(0x51339);
        let cols = 4;
        let original: Vec<_> = (0..32768 * cols).map(|_| F::rand(&mut rng)).collect();
        let mut reference = original.clone();
        wht_rows(&mut reference, cols, RowKernel::Scalar).unwrap();
        for kernel in [RowKernel::Scalar, RowKernel::Avx2, RowKernel::Avx512] {
            if !kernel.supported() {
                continue;
            }
            let mut actual = original.clone();
            wht_rows_stream_with(&mut actual, cols, 0, kernel, &|_, _| Ok(())).unwrap();
            assert_eq!(actual, reference, "kernel={kernel:?}");
        }
    }

    #[test]
    fn register_fused_wht_strips_match_scalar_with_boundaries_and_tails() {
        #[cfg(target_arch = "x86_64")]
        {
            if !RowKernel::Avx512.supported() {
                return;
            }
            let mut rng = StdRng::seed_from_u64(0x51340);
            let p = (1u128 << 127) - 1;
            let boundary_raw = [0, 1, (1u128 << 64) - 1, 1u128 << 64, (1u128 << 126) - 1, 1u128 << 126, p - 1];
            for lanes in [2, 4, 8, 16] {
                for lane_len in [1, 3, 4, 7, 64, 129] {
                    for offset in 0..lane_len.min(3) {
                        let width = lane_len - offset;
                        let mut input: Vec<F> = (0..lanes * lane_len).map(|_| F::rand(&mut rng)).collect();
                        for (slot, raw) in input.iter_mut().zip(boundary_raw.into_iter().cycle()) {
                            // Half of every case remains random; the rest exercises
                            // signed-high-limb folds and carry/borrow boundaries.
                            if rng.next_u32() & 1 == 0 {
                                *slot = F::new_unchecked(BigInt([raw as u64, (raw >> 64) as u64]));
                            }
                        }
                        let mut expected = input.clone();
                        let mut distance = lanes / 2;
                        while distance != 0 {
                            for group in (0..lanes).step_by(2 * distance) {
                                for lane in group..group + distance {
                                    for i in offset..offset + width {
                                        let a = lane * lane_len + i;
                                        let b = (lane + distance) * lane_len + i;
                                        let x = expected[a];
                                        let y = expected[b];
                                        expected[a] = x + y;
                                        expected[b] = x - y;
                                    }
                                }
                            }
                            distance /= 2;
                        }
                        unsafe {
                            avx512::fused_strip_512(input.as_mut_ptr(), lane_len, lanes, offset, width);
                        }
                        assert_eq!(input, expected, "lanes={lanes}, lane_len={lane_len}, offset={offset}");
                    }
                }
            }
        }
    }

    #[test]
    fn streamed_encoder_rejects_bad_shapes_and_propagates_callback_errors() {
        let code = ShortQaCode::<F>::sample_systematic(16, 2, [72; 32]).unwrap();
        let message = vec![F::ONE; 16 * 3];
        let kernel = RowKernel::best_available();
        assert!(
            encode_columns_to_rows_owned_with(&code, &message, 0, kernel, |_, _| Ok(())).is_err()
        );
        assert!(
            encode_columns_to_rows_owned_with(&code, &message[..47], 3, kernel, |_, _| Ok(()))
                .is_err()
        );
        assert!(
            encode_columns_to_rows_owned_with(&code, &message, 3, kernel, |_, _| Err(
                Error::HashingError
            ))
            .is_err()
        );
        assert!(
            encode_columns_to_rows_consumed_with(&code, message.clone(), 3, kernel, |_, _| Err(
                Error::HashingError
            ))
            .is_err()
        );
        assert!(
            encode_columns_to_rows_consumed_with(&code, message.clone(), 0, kernel, |_, _| Ok(()))
                .is_err()
        );
        let mut short_output = vec![F::ZERO; 95];
        assert!(encode_columns_to_rows_with(
            &code,
            &message,
            3,
            &mut short_output,
            kernel,
            |_, _| Ok(())
        )
        .is_err());
    }

    #[test]
    fn simd_matches_scalar_at_limb_and_modulus_boundaries() {
        if !RowKernel::Avx2.supported() {
            return;
        }
        let p = (1u128 << 127) - 1;
        let raw = [
            0,
            1,
            (1u128 << 64) - 1,
            1u128 << 64,
            (1u128 << 126) - 1,
            1u128 << 126,
            p - 1,
        ];
        let mut rng = StdRng::seed_from_u64(119);
        let mut a = Vec::new();
        let mut b = Vec::new();
        for x in raw {
            for y in raw {
                a.push(F::new_unchecked(BigInt([x as u64, (x >> 64) as u64])));
                b.push(F::new_unchecked(BigInt([y as u64, (y >> 64) as u64])));
            }
        }
        for _ in 0..10001 {
            a.push(F::rand(&mut rng));
            b.push(F::rand(&mut rng));
        }
        let (mut sa, mut sb) = (a.clone(), b.clone());
        butterfly(&mut sa, &mut sb, RowKernel::Scalar);
        for kernel in [RowKernel::Avx2, RowKernel::Avx512] {
            if !kernel.supported() {
                continue;
            }
            let (mut actual_a, mut actual_b) = (a.clone(), b.clone());
            butterfly(&mut actual_a, &mut actual_b, kernel);
            assert_eq!(actual_a, sa);
            assert_eq!(actual_b, sb);
        }
        assert_eq!(F::ZERO + F::ONE, F::ONE);
    }

    #[test]
    fn row_encoding_matches_column_reference() {
        let mut rng = StdRng::seed_from_u64(113);
        for rows in [1, 2, 64, 128, 8192] {
            for cols in [1, 3, 64] {
                let code = ShortQaCode::<F>::sample_systematic(rows, 2, [37; 32]).unwrap();
                let message: Vec<F> = (0..rows * cols).map(|_| F::rand(&mut rng)).collect();
                let mut expected = vec![F::ZERO; rows * 2 * cols];
                for c in 0..cols {
                    let column: Vec<F> = (0..rows).map(|r| message[r * cols + c]).collect();
                    let mut encoded = vec![F::ZERO; rows * 2];
                    code.encode_base_into(&column, &mut encoded).unwrap();
                    for r in 0..rows * 2 {
                        expected[r * cols + c] = encoded[r];
                    }
                }
                for kernel in [RowKernel::Scalar, RowKernel::Avx2, RowKernel::Avx512] {
                    if !kernel.supported() {
                        continue;
                    }
                    let mut actual = vec![F::ZERO; expected.len()];
                    encode_rows(&code, &message, cols, &mut actual, kernel).unwrap();
                    assert_eq!(
                        expected, actual,
                        "rows={rows},cols={cols},kernel={kernel:?}"
                    );
                }
            }
        }
    }
}

// Quasar has 256 logical rows. Each of the four 64-wide panels uses
// the same low, middle and high butterflies as the current QAFold.
#[cfg(target_arch = "x86_64")]
pub(crate) fn quasar_project(input: &[F], width: usize, r: &[F], z: &[F]) -> (Vec<F>, Vec<F>) {
    avx512::deferred::quasar_project(input, width, r, z)
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn quasar_parity<H, C>(
    input: &[F],
    scales: &[F],
    systematic: &mut [[u8; 32]],
    parity_leaves: &mut [[u8; 32]],
    hash: H,
    combine: C,
) -> Result<Vec<F>, Error>
where
    H: Fn(usize, &[F], &mut [[u8; 32]]) + Sync,
    C: Fn([&[[u8; 32]]; 4], &mut [[u8; 32]]) + Sync,
{
    const LOW: usize = 512;
    const PANEL: usize = 64;
    const TILE: usize = LOW * PANEL;
    let width = scales.len();
    if !RowKernel::Avx512.supported()
        || !std::is_x86_feature_detected!("avx512ifma")
        || !width.is_power_of_two()
        || !(1 << 12..=1 << 25).contains(&width)
        || width.checked_mul(256) != Some(input.len())
        || systematic.len() != width
        || parity_leaves.len() != width
    {
        return Err(Error::EncodingError);
    }
    let stride = width * PANEL;
    let mut parity = buffer_with_capacity::<F>(input.len());
    let [a, b, c, d]: [_; 4] = parity.spare_capacity_mut()[..input.len()]
        .chunks_exact_mut(stride)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    (
        a.par_chunks_exact_mut(TILE),
        b.par_chunks_exact_mut(TILE),
        c.par_chunks_exact_mut(TILE),
        d.par_chunks_exact_mut(TILE),
        systematic.par_chunks_exact_mut(LOW),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(i, (a, b, c, d, out))| {
            let mut partial = [[[0; 32]; LOW]; 4];
            for (j, tile) in [a, b, c, d].into_iter().enumerate() {
                let panel = &input[j * stride..(j + 1) * stride];
                transpose_tile(panel, width, PANEL, i * LOW, tile);
                // SAFETY: transpose_tile initialized this disjoint block in full.
                let block =
                    unsafe { std::slice::from_raw_parts_mut(tile.as_mut_ptr().cast::<F>(), TILE) };
                hash(j, block, &mut partial[j]);
                tiles::start(block);
            }
            combine(partial.each_ref().map(|x| x.as_slice()), out);
        });
    // SAFETY: every one of the four panels is tiled exactly. No references
    // into the spare capacity survive the parallel join.
    unsafe {
        parity.set_len(input.len());
    }
    parity
        .par_chunks_exact_mut(stride)
        .for_each(|panel| tiles::quasar_middle(panel, scales));
    let [a, b, c, d]: [_; 4] = parity
        .chunks_exact_mut(stride)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    (
        a.par_chunks_exact_mut(TILE),
        b.par_chunks_exact_mut(TILE),
        c.par_chunks_exact_mut(TILE),
        d.par_chunks_exact_mut(TILE),
        parity_leaves.par_chunks_exact_mut(LOW),
    )
        .into_par_iter()
        .for_each(|(a, b, c, d, out)| {
            let mut partial = [[[0; 32]; LOW]; 4];
            for (j, block) in [a, b, c, d].into_iter().enumerate() {
                tiles::start(block);
                hash(j, block, &mut partial[j]);
            }
            combine(partial.each_ref().map(|x| x.as_slice()), out);
        });
    Ok(parity)
}
