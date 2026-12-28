//! Four-lane Mersenne-127 butterflies using AVX-512 mask carries.
use super::*;
use core::arch::x86_64::*;

// Public limbs avoid depending on the Rust layout of ark_ff::Fp. LLVM can
// combine these adjacent scalar loads/stores into full-width vector accesses.
macro_rules! load_four {
    ($pointer:expr) => {{
        let p = $pointer;
        _mm512_set_epi64(
            (*p.add(3)).0.0[1] as i64, (*p.add(3)).0.0[0] as i64,
            (*p.add(2)).0.0[1] as i64, (*p.add(2)).0.0[0] as i64,
            (*p.add(1)).0.0[1] as i64, (*p.add(1)).0.0[0] as i64,
            (*p).0.0[1] as i64, (*p).0.0[0] as i64,
        )
    }};
}

macro_rules! store_four {
    ($pointer:expr, $value:expr) => {{
        let p = $pointer;
        let mut limbs = [0u64; 8];
        _mm512_storeu_si512(limbs.as_mut_ptr().cast(), $value);
        for j in 0..4 {
            *p.add(j) = F::new_unchecked(BigInt([limbs[2 * j], limbs[2 * j + 1]]));
        }
    }};
}

#[path = "deferred.rs"]
pub(super) mod deferred;

/// Completes up to four high-to-low WHT dimensions entirely in ZMM registers.
/// The caller owns `width` entries at `offset` in every one of the disjoint
/// `lanes` lane slices, whose starting addresses are `lane_len` entries apart.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
pub(super) unsafe fn fused_strip_512(
    pointer: *mut F,
    lane_len: usize,
    lanes: usize,
    offset: usize,
    width: usize,
) {
    debug_assert!(matches!(lanes, 2 | 4 | 8 | 16));
    debug_assert!(offset + width <= lane_len);
    static LAZY_ZERO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let lazy_zero = lanes >= 8
        && *LAZY_ZERO.get_or_init(|| std::env::var("QA_WHT_LAZY_ZERO").as_deref() != Ok("0"));
    match (lanes, lazy_zero) {
        (2, _) => fused_strip_impl::<2, false>(pointer, lane_len, offset, width),
        (4, _) => fused_strip_impl::<4, false>(pointer, lane_len, offset, width),
        (8, false) => fused_strip_impl::<8, false>(pointer, lane_len, offset, width),
        (8, true) => fused_strip_impl::<8, true>(pointer, lane_len, offset, width),
        (16, false) => fused_strip_impl::<16, false>(pointer, lane_len, offset, width),
        (16, true) => fused_strip_impl::<16, true>(pointer, lane_len, offset, width),
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn fused_strip_impl<const LANES: usize, const LAZY_ZERO: bool>(
    pointer: *mut F,
    lane_len: usize,
    offset: usize,
    width: usize,
) {
    let one = _mm512_set1_epi64(1);
    let zero = _mm512_setzero_si512();
    let modulus = _mm512_set_epi64(i64::MAX, -1, i64::MAX, -1, i64::MAX, -1, i64::MAX, -1);
    macro_rules! canonicalize {
        ($value:expr) => {{
            let value = $value;
            let eq = _mm512_cmpeq_epi64_mask(value, modulus);
            let both = eq & (eq >> 1) & 0x55;
            _mm512_mask_mov_epi64(value, both | (both << 1), zero)
        }};
    }
    // With p = 2^127 - 1, the existing folded add/sub operations are closed
    // on [0, p]: sums are at most 2p < 2^128, and negative differences add p.
    // Allow the redundant zero p only in registers between fused dimensions.
    // Every stored field element must be canonical again before F is exposed.
    macro_rules! store_output {
        ($pointer:expr, $value:expr) => {{
            let value = if LAZY_ZERO { canonicalize!($value) } else { $value };
            store_four!($pointer, value);
        }};
    }
    // Keeping each position as a named register makes all radix indices static,
    // so no dynamically indexed register array needs to spill to the stack.
    macro_rules! pair {
        ($a:ident, $b:ident) => {{
            let s0 = _mm512_add_epi64($a, $b);
            let carries = (_mm512_cmplt_epu64_mask(s0, $a) & 0x55) << 1;
            let s = _mm512_mask_add_epi64(s0, carries, s0, one);
            let folds = (_mm512_cmplt_epi64_mask(s, zero) & 0xaa) >> 1;
            let masked_sum = _mm512_and_si512(s, modulus);
            let f0 = _mm512_mask_add_epi64(masked_sum, folds, masked_sum, one);
            let carries = (_mm512_cmplt_epu64_mask(f0, masked_sum) & 0x55) << 1;
            let f = _mm512_mask_add_epi64(f0, carries, f0, one);
            let sum = if LAZY_ZERO { f } else { canonicalize!(f) };
            let d0 = _mm512_sub_epi64($a, $b);
            let borrows = (_mm512_cmplt_epu64_mask($a, $b) & 0x55) << 1;
            let d = _mm512_mask_sub_epi64(d0, borrows, d0, one);
            let negatives = (_mm512_cmplt_epi64_mask(d, zero) & 0xaa) >> 1;
            let masked_diff = _mm512_and_si512(d, modulus);
            let d1 = _mm512_mask_sub_epi64(masked_diff, negatives, masked_diff, one);
            let borrows = (_mm512_cmpeq_epi64_mask(masked_diff, zero) & negatives) << 1;
            let diff = _mm512_mask_sub_epi64(d1, borrows, d1, one);
            $a = sum;
            $b = diff;
        }};
    }
    let mut i = 0;
    while i + 4 <= width {
        let p = pointer.add(offset + i);
        let mut r0 = load_four!(p);
        let mut r1 = load_four!(p.add(lane_len));
        let mut r2 = if LANES >= 4 { load_four!(p.add(2 * lane_len)) } else { zero };
        let mut r3 = if LANES >= 4 { load_four!(p.add(3 * lane_len)) } else { zero };
        let mut r4 = if LANES >= 8 { load_four!(p.add(4 * lane_len)) } else { zero };
        let mut r5 = if LANES >= 8 { load_four!(p.add(5 * lane_len)) } else { zero };
        let mut r6 = if LANES >= 8 { load_four!(p.add(6 * lane_len)) } else { zero };
        let mut r7 = if LANES >= 8 { load_four!(p.add(7 * lane_len)) } else { zero };
        let mut r8 = if LANES == 16 { load_four!(p.add(8 * lane_len)) } else { zero };
        let mut r9 = if LANES == 16 { load_four!(p.add(9 * lane_len)) } else { zero };
        let mut r10 = if LANES == 16 { load_four!(p.add(10 * lane_len)) } else { zero };
        let mut r11 = if LANES == 16 { load_four!(p.add(11 * lane_len)) } else { zero };
        let mut r12 = if LANES == 16 { load_four!(p.add(12 * lane_len)) } else { zero };
        let mut r13 = if LANES == 16 { load_four!(p.add(13 * lane_len)) } else { zero };
        let mut r14 = if LANES == 16 { load_four!(p.add(14 * lane_len)) } else { zero };
        let mut r15 = if LANES == 16 { load_four!(p.add(15 * lane_len)) } else { zero };
        if LANES == 16 {
            pair!(r0, r8); pair!(r1, r9); pair!(r2, r10); pair!(r3, r11);
            pair!(r4, r12); pair!(r5, r13); pair!(r6, r14); pair!(r7, r15);
        }
        if LANES >= 8 {
            pair!(r0, r4); pair!(r1, r5); pair!(r2, r6); pair!(r3, r7);
            if LANES == 16 {
                pair!(r8, r12); pair!(r9, r13); pair!(r10, r14); pair!(r11, r15);
            }
        }
        if LANES >= 4 {
            pair!(r0, r2); pair!(r1, r3);
            if LANES >= 8 {
                pair!(r4, r6); pair!(r5, r7);
                if LANES == 16 {
                    pair!(r8, r10); pair!(r9, r11); pair!(r12, r14); pair!(r13, r15);
                }
            }
        }
        pair!(r0, r1);
        if LANES >= 4 {
            pair!(r2, r3);
            if LANES >= 8 {
                pair!(r4, r5); pair!(r6, r7);
                if LANES == 16 {
                    pair!(r8, r9); pair!(r10, r11); pair!(r12, r13); pair!(r14, r15);
                }
            }
        }
        store_output!(p, r0); store_output!(p.add(lane_len), r1);
        if LANES >= 4 {
            store_output!(p.add(2 * lane_len), r2); store_output!(p.add(3 * lane_len), r3);
            if LANES >= 8 {
                store_output!(p.add(4 * lane_len), r4); store_output!(p.add(5 * lane_len), r5);
                store_output!(p.add(6 * lane_len), r6); store_output!(p.add(7 * lane_len), r7);
                if LANES == 16 {
                    store_output!(p.add(8 * lane_len), r8); store_output!(p.add(9 * lane_len), r9);
                    store_output!(p.add(10 * lane_len), r10); store_output!(p.add(11 * lane_len), r11);
                    store_output!(p.add(12 * lane_len), r12); store_output!(p.add(13 * lane_len), r13);
                    store_output!(p.add(14 * lane_len), r14); store_output!(p.add(15 * lane_len), r15);
                }
            }
        }
        i += 4;
    }
    // Arbitrary column counts can leave one to three elements after SIMD.
    for tail in i..width {
        let mut positions = [F::ZERO; LANES];
        for (lane, value) in positions.iter_mut().enumerate() {
            *value = *pointer.add(lane * lane_len + offset + tail);
        }
        let mut distance = LANES / 2;
        while distance != 0 {
            for group in (0..LANES).step_by(2 * distance) {
                for lane in group..group + distance {
                    let a = positions[lane];
                    let b = positions[lane + distance];
                    positions[lane] = a + b;
                    positions[lane + distance] = a - b;
                }
            }
            distance /= 2;
        }
        for (lane, value) in positions.into_iter().enumerate() {
            *pointer.add(lane * lane_len + offset + tail) = value;
        }
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
pub(super) unsafe fn butterfly_512(left: &mut [F], right: &mut [F]) {
    let one = _mm512_set1_epi64(1);
    let zero = _mm512_setzero_si512();
    let modulus = _mm512_set_epi64(i64::MAX, -1, i64::MAX, -1, i64::MAX, -1, i64::MAX, -1);
    let mut i = 0;
    while i + 4 <= left.len() {
        let a = _mm512_set_epi64(
            left[i+3].0.0[1] as i64, left[i+3].0.0[0] as i64,
            left[i+2].0.0[1] as i64, left[i+2].0.0[0] as i64,
            left[i+1].0.0[1] as i64, left[i+1].0.0[0] as i64,
            left[i].0.0[1] as i64, left[i].0.0[0] as i64);
        let b = _mm512_set_epi64(
            right[i+3].0.0[1] as i64, right[i+3].0.0[0] as i64,
            right[i+2].0.0[1] as i64, right[i+2].0.0[0] as i64,
            right[i+1].0.0[1] as i64, right[i+1].0.0[0] as i64,
            right[i].0.0[1] as i64, right[i].0.0[0] as i64);
        let s0 = _mm512_add_epi64(a, b);
        let carries = (_mm512_cmplt_epu64_mask(s0, a) & 0x55) << 1;
        let s = _mm512_mask_add_epi64(s0, carries, s0, one);
        let folds = (_mm512_cmplt_epi64_mask(s, zero) & 0xaa) >> 1;
        let masked = _mm512_and_si512(s, modulus);
        let f0 = _mm512_mask_add_epi64(masked, folds, masked, one);
        let carries = (_mm512_cmplt_epu64_mask(f0, masked) & 0x55) << 1;
        let f = _mm512_mask_add_epi64(f0, carries, f0, one);
        let eq = _mm512_cmpeq_epi64_mask(f, modulus);
        let both = eq & (eq >> 1) & 0x55;
        let sum = _mm512_mask_mov_epi64(f, both | (both << 1), zero);

        let d0 = _mm512_sub_epi64(a, b);
        let borrows = (_mm512_cmplt_epu64_mask(a, b) & 0x55) << 1;
        let d = _mm512_mask_sub_epi64(d0, borrows, d0, one);
        let negatives = (_mm512_cmplt_epi64_mask(d, zero) & 0xaa) >> 1;
        let masked = _mm512_and_si512(d, modulus);
        let d1 = _mm512_mask_sub_epi64(masked, negatives, masked, one);
        let borrows = (_mm512_cmpeq_epi64_mask(masked, zero) & negatives) << 1;
        let diff = _mm512_mask_sub_epi64(d1, borrows, d1, one);
        let mut sums = [0u64; 8];
        let mut diffs = [0u64; 8];
        _mm512_storeu_si512(sums.as_mut_ptr().cast(), sum);
        _mm512_storeu_si512(diffs.as_mut_ptr().cast(), diff);
        for j in 0..4 {
            left[i+j] = F::new_unchecked(BigInt([sums[2*j], sums[2*j+1]]));
            right[i+j] = F::new_unchecked(BigInt([diffs[2*j], diffs[2*j+1]]));
        }
        i += 4;
    }
    super::avx2_butterfly(&mut left[i..], &mut right[i..]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};

    fn check_lazy_strips<const LANES: usize>() {
        let p = (1u128 << 127) - 1;
        let boundaries = [0, 1, p - 1, p - 2, p / 2, p / 2 + 1, (1u128 << 64) - 1, 1u128 << 64];
        let from_raw = |raw: u128| F::new_unchecked(BigInt([raw as u64, (raw >> 64) as u64]));
        let mut rng = StdRng::seed_from_u64(0x51350 + LANES as u64);
        for lane_len in [1, 3, 4, 7, 64, 129] {
            for offset in 0..lane_len.min(3) {
                let width = lane_len - offset;
                for case in 0..20 {
                    let mut input: Vec<_> = (0..LANES * lane_len)
                        .map(|_| F::rand(&mut rng))
                        .collect();
                    if case == 0 {
                        input.fill(F::ZERO);
                        // The first sum is the redundant zero p. Later fused
                        // dimensions propagate p through both addition and
                        // subtraction against zero before final normalization.
                        for i in offset..offset + width {
                            input[i] = from_raw(1);
                            input[(LANES / 2) * lane_len + i] = from_raw(p - 1);
                        }
                    } else if case == 1 {
                        input.fill(from_raw(p - 1));
                    } else {
                        for value in &mut input {
                            if rng.next_u32() & 1 == 0 {
                                *value = from_raw(boundaries[rng.next_u32() as usize % boundaries.len()]);
                            }
                        }
                    }
                    let mut expected = input.clone();
                    let mut distance = LANES / 2;
                    while distance != 0 {
                        for group in (0..LANES).step_by(2 * distance) {
                            for lane in group..group + distance {
                                for i in offset..offset + width {
                                    let a = lane * lane_len + i;
                                    let b = (lane + distance) * lane_len + i;
                                    let (x, y) = (expected[a], expected[b]);
                                    expected[a] = x + y;
                                    expected[b] = x - y;
                                }
                            }
                        }
                        distance /= 2;
                    }
                    let mut legacy = input.clone();
                    unsafe {
                        fused_strip_impl::<LANES, false>(legacy.as_mut_ptr(), lane_len, offset, width);
                        fused_strip_impl::<LANES, true>(input.as_mut_ptr(), lane_len, offset, width);
                    }
                    assert_eq!(legacy, expected, "legacy lanes={LANES}, length={lane_len}, offset={offset}, case={case}");
                    assert_eq!(input, expected, "lazy lanes={LANES}, length={lane_len}, offset={offset}, case={case}");
                    for value in input {
                        let raw = value.0.0[0] as u128 | ((value.0.0[1] as u128) << 64);
                        assert!(raw < p, "noncanonical representative escaped a fused strip");
                    }
                }
            }
        }
    }

    #[test]
    fn lazy_zero_fused_strips_preserve_canonical_outputs_and_tails() {
        if !RowKernel::Avx512.supported() {
            return;
        }
        check_lazy_strips::<8>();
        check_lazy_strips::<16>();
    }
}
