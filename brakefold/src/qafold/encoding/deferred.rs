//! Carry-free WHT for a cache-resident part of the column transform.
use super::*;
use std::cell::RefCell;

// A row consists of eight field elements split at bits 42 and 84. The limbs
// are signed during the WHT. A 4096-row transform of raw limbs is below
// 2^55 (2^58 after the extra three dimensions of a single column).
// The operations are linear on Montgomery representatives. Carries are
// deferred to the product and the final stores.
type Limbs = [__m512i; 3];
thread_local! {
    static WORK: RefCell<Vec<Limbs>> = const { RefCell::new(Vec::new()) };
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn normalize([a, b, c]: Limbs) -> Limbs {
    let m42 = _mm512_set1_epi64((1 << 42) - 1);
    let m43 = _mm512_set1_epi64((1 << 43) - 1);
    // Floor carries. After the second propagation a positive last carry
    // implies a small low limb and a negative one a nearly full low limb.
    let b = _mm512_add_epi64(b, _mm512_srai_epi64::<42>(a));
    let c = _mm512_add_epi64(c, _mm512_srai_epi64::<42>(b));
    let a = _mm512_add_epi64(_mm512_and_si512(a, m42), _mm512_srai_epi64::<43>(c));
    let b = _mm512_add_epi64(_mm512_and_si512(b, m42), _mm512_srai_epi64::<42>(a));
    let c = _mm512_add_epi64(_mm512_and_si512(c, m43), _mm512_srai_epi64::<42>(b));
    let a = _mm512_add_epi64(_mm512_and_si512(a, m42), _mm512_srai_epi64::<43>(c));
    [a, _mm512_and_si512(b, m42), _mm512_and_si512(c, m43)]
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn load(row: &[F]) -> Limbs {
    assert!(row.len() >= 8);
    let even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let m42 = _mm512_set1_epi64((1 << 42) - 1);
    let p0 = row.as_ptr();
    let x = load_four!(p0);
    let y = load_four!(p0.add(4));
    let lo = _mm512_permutex2var_epi64(x, even, y);
    let hi = _mm512_permutex2var_epi64(x, odd, y);
    let mid = _mm512_or_si512(_mm512_srli_epi64::<42>(lo), _mm512_slli_epi64::<22>(hi));
    [
        _mm512_and_si512(lo, m42),
        _mm512_and_si512(mid, m42),
        _mm512_srli_epi64::<20>(hi),
    ]
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn store(row: &mut [F], [a, b, c]: Limbs) {
    assert!(row.len() >= 8);
    let max = _mm512_set1_epi64(i64::MAX);
    let ones = _mm512_set1_epi64(-1);
    let ix = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    let iy = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    let [a, b, c] = normalize([a, b, c]);
    let lo = _mm512_or_si512(a, _mm512_slli_epi64::<42>(b));
    let hi = _mm512_or_si512(_mm512_srli_epi64::<22>(b), _mm512_slli_epi64::<20>(c));
    let keep = !(_mm512_cmpeq_epi64_mask(hi, max) & _mm512_cmpeq_epi64_mask(lo, ones));
    let lo = _mm512_maskz_mov_epi64(keep, lo);
    let hi = _mm512_maskz_mov_epi64(keep, hi);
    let x = _mm512_permutex2var_epi64(lo, ix, hi);
    let y = _mm512_permutex2var_epi64(lo, iy, hi);
    let p0 = row.as_mut_ptr();
    store_four!(p0, x);
    store_four!(p0.add(4), y);
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn weight(alpha: F) -> Limbs {
    split_weight(alpha).map(|x| _mm512_set1_epi64(x))
}

fn split_weight(alpha: F) -> [i64; 3] {
    const MASK: u64 = (1 << 42) - 1;
    let [lo, hi] = alpha.0 .0;
    // Montgomery R = 2. Rotating the raw scale right once divides by R.
    [
        ((lo >> 1) & ((1 << 43) - 1)) as i64,
        (((lo >> 44) | (hi << 20)) & MASK) as i64,
        ((hi >> 22) | ((lo & 1) << 41)) as i64,
    ]
}

type Products = [__m512i; 6];

// For the first WHT x is split at 42,84. Split the canonical (non-
// Montgomery) scale y at 43,85 instead. Using 2^127 = 1 mod p gives
// xy = ad+bf+ce + 2^42(2ae+bd+cf) + 2^84(2af+2be+cd).
// Each product fits in 86 bits, so three IFMA contributions can be
// accumulated separately below and above bit 52 without a carry.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn mac(acc: &mut Products, [a, b, c]: Limbs, [d, e, f]: Limbs) {
    let aa = _mm512_slli_epi64::<1>(a);
    let bb = _mm512_slli_epi64::<1>(b);
    macro_rules! triple {
        ($i:expr, $x:expr, $y:expr, $z:expr) => {{
            let l0 = _mm512_madd52lo_epu64(acc[2 * $i], $x, d);
            let l1 = _mm512_madd52lo_epu64(l0, $y, e);
            let l2 = _mm512_madd52lo_epu64(l1, $z, f);
            let h0 = _mm512_madd52hi_epu64(acc[2 * $i + 1], $x, d);
            let h1 = _mm512_madd52hi_epu64(h0, $y, e);
            let h2 = _mm512_madd52hi_epu64(h1, $z, f);
            (l2, h2)
        }};
    }
    let (u, uh) = triple!(0, a, c, b);
    let (v, vh) = triple!(1, b, aa, c);
    let (w, wh) = triple!(2, c, bb, aa);
    *acc = [u, uh, v, vh, w, wh];
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn fold([u, uh, v, vh, w, wh]: Products) -> Limbs {
    let m42 = _mm512_set1_epi64((1 << 42) - 1);
    let m43 = _mm512_set1_epi64((1 << 43) - 1);
    let cu = _mm512_add_epi64(_mm512_srli_epi64::<42>(u), _mm512_slli_epi64::<10>(uh));
    let cv = _mm512_add_epi64(_mm512_srli_epi64::<42>(v), _mm512_slli_epi64::<10>(vh));
    let cw = _mm512_add_epi64(_mm512_srli_epi64::<43>(w), _mm512_slli_epi64::<9>(wh));
    // For a single product each limb is below 2^47. A second
    // transform of at most 4096 such products stays below 2^59.
    [
        _mm512_add_epi64(_mm512_and_si512(u, m42), cw),
        _mm512_add_epi64(_mm512_and_si512(v, m42), cu),
        _mm512_add_epi64(_mm512_and_si512(w, m43), cv),
    ]
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn scale(work: &mut [Limbs], alphas: &[F]) {
    for (row, &alpha) in work.iter_mut().zip(alphas) {
        let mut sums = [_mm512_setzero_si512(); 6];
        mac(&mut sums, normalize(*row), weight(alpha));
        *row = fold(sums);
    }
}

// Products of up to 512 rows are accumulated before carrying. The low
// part stays below 512*3*2^52, the folded limbs stay below 2^56.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn project_tile(entries: &[F], weights: &[F]) -> [F; 64] {
    assert!(weights.len() <= 512 && entries.len() == weights.len() * 64);
    let mut sums = [[_mm512_setzero_si512(); 6]; 8];
    for (row, &alpha) in entries.chunks_exact(64).zip(weights) {
        let w = weight(alpha);
        for (v, acc) in row.chunks_exact(8).zip(&mut sums) {
            mac(acc, load(v), w);
        }
    }
    let mut out = [F::ZERO; 64];
    for (v, s) in out.chunks_exact_mut(8).zip(sums) {
        store(v, fold(s));
    }
    out
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn row_dot(row: &[F], weights: &[Limbs; 8]) -> F {
    let mut acc = [_mm512_setzero_si512(); 6];
    for (v, &w) in row.chunks_exact(8).zip(weights) {
        mac(&mut acc, load(v), w);
    }
    let mut out = [F::ZERO; 8];
    store(&mut out, fold(acc));
    out.into_iter().sum()
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn dot_weights(weights: &[F]) -> [Limbs; 8] {
    std::array::from_fn(|i| {
        let v: [[i64; 3]; 8] = std::array::from_fn(|j| split_weight(weights[8 * i + j]));
        std::array::from_fn(|k| {
            _mm512_setr_epi64(
                v[0][k], v[1][k], v[2][k], v[3][k], v[4][k], v[5][k], v[6][k], v[7][k],
            )
        })
    })
}

pub(in super::super) fn project_rows(entries: &[F], weights: &[F], column_sum: bool) -> Vec<F> {
    assert_eq!(entries.len() % 64, 0);
    assert!(RowKernel::Avx512.supported() && std::is_x86_feature_detected!("avx512ifma"));
    if column_sum {
        assert_eq!(entries.len() / 64, weights.len());
        entries
            .par_chunks(512 * 64)
            .zip(weights.par_chunks(512))
            .map(|(tile, w)| unsafe { project_tile(tile, w) })
            .reduce(
                || [F::ZERO; 64],
                |mut x, y| {
                    for (a, b) in x.iter_mut().zip(y) {
                        *a += b;
                    }
                    x
                },
            )
            .to_vec()
    } else {
        assert_eq!(weights.len(), 64);
        let w = unsafe { dot_weights(weights) };
        entries
            .par_chunks_exact(64)
            .map(|row| unsafe { row_dot(row, &w) })
            .collect()
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
pub(in super::super) unsafe fn transform(values: &mut [F], cols: usize, diagonal: Option<&[F]>) {
    assert!(cols > 0);
    let column = cols == 1;
    let cols = if column { 8 } else { cols };
    let rows = values.len() / cols;
    assert_eq!(values.len(), rows * cols);
    assert!(!column || diagonal.is_none());
    assert!(rows.is_power_of_two() && rows <= 4096 && cols % 8 == 0 && cols >= 8);
    WORK.with_borrow_mut(|buf| {
        if buf.len() < rows {
            buf.resize(rows, [_mm512_setzero_si512(); 3]);
        }
        let work = &mut buf[..rows];
        for off in (0..cols).step_by(8) {
            for (row, entry) in values.chunks_exact(cols).zip(work.iter_mut()) {
                *entry = load(&row[off..]);
            }
            butterflies(work);
            if let Some(alphas) = diagonal {
                assert_eq!(rows, alphas.len());
                scale(work, alphas);
                butterflies(work);
            }
            // A single column packs its three remaining dimensions in
            // the lanes. In each pair the odd partner stores even - odd.
            if column {
                for entry in work.iter_mut() {
                    for v in entry {
                        macro_rules! pair {
                            ($perm:expr, $mask:expr) => {{
                                let other = _mm512_permutexvar_epi64($perm, *v);
                                *v = _mm512_mask_sub_epi64(
                                    _mm512_add_epi64(*v, other),
                                    $mask,
                                    other,
                                    *v,
                                );
                            }};
                        }
                        pair!(_mm512_setr_epi64(4, 5, 6, 7, 0, 1, 2, 3), 0xf0);
                        pair!(_mm512_setr_epi64(2, 3, 0, 1, 6, 7, 4, 5), 0xcc);
                        pair!(_mm512_setr_epi64(1, 0, 3, 2, 5, 4, 7, 6), 0xaa);
                    }
                }
            }
            for (row, &entry) in values.chunks_exact_mut(cols).zip(work.iter()) {
                store(&mut row[off..], entry);
            }
        }
    });
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
unsafe fn butterflies(work: &mut [Limbs]) {
    macro_rules! pair {
        ($a:ident,$b:ident) => {
            for k in 0..3 {
                let x = $a[k];
                $a[k] = _mm512_add_epi64(x, $b[k]);
                $b[k] = _mm512_sub_epi64(x, $b[k]);
            }
        };
    }
    let mut n = work.len();
    while n >= 8 {
        let step = n / 8;
        for group in work.chunks_exact_mut(n) {
            for i in 0..step {
                let mut a = group[i];
                let mut b = group[i + step];
                let mut c = group[i + 2 * step];
                let mut d = group[i + 3 * step];
                let mut e = group[i + 4 * step];
                let mut f = group[i + 5 * step];
                let mut g = group[i + 6 * step];
                let mut h = group[i + 7 * step];
                pair!(a, e);
                pair!(b, f);
                pair!(c, g);
                pair!(d, h);
                pair!(a, c);
                pair!(b, d);
                pair!(e, g);
                pair!(f, h);
                pair!(a, b);
                pair!(c, d);
                pair!(e, f);
                pair!(g, h);
                group[i] = a;
                group[i + step] = b;
                group[i + 2 * step] = c;
                group[i + 3 * step] = d;
                group[i + 4 * step] = e;
                group[i + 5 * step] = f;
                group[i + 6 * step] = g;
                group[i + 7 * step] = h;
            }
        }
        n = step;
    }
    while n > 1 {
        for group in work.chunks_exact_mut(n) {
            let (l, r) = group.split_at_mut(n / 2);
            for (a, b) in l.iter_mut().zip(r) {
                pair!(a, b);
            }
        }
        n /= 2;
    }
}

/// Transform 64-column rows at an arbitrary stride without a row-major
/// gather buffer. Store eight vectors for a row in separate streams. Each
/// stream holds eight columns, contiguous in the transform dimension.
///
/// # Safety
/// AVX-512F/BW/DQ and AVX2 must be enabled. With a diagonal, IFMA is
/// additionally required. The caller owns exactly 64 consecutive initialized
/// fields at each base + i * stride, for i in 0..rows. Those ranges must be
/// disjoint from other workers. No references span the gaps between rows.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
pub(in super::super) unsafe fn strided(
    base: *mut F,
    stride: usize,
    rows: usize,
    diagonal: Option<&[F]>,
) {
    assert!(stride >= 64 && rows.is_power_of_two() && rows <= 256);
    assert!(diagonal.is_none_or(|d| d.len() == rows));
    WORK.with_borrow_mut(|buf| {
        if buf.len() < 8 * rows {
            buf.resize(8 * rows, [_mm512_setzero_si512(); 3]);
        }
        let work = &mut buf[..8 * rows];
        for i in 0..rows {
            let row = std::slice::from_raw_parts(base.add(i * stride), 64);
            for (stream, values) in work.chunks_exact_mut(rows).zip(row.chunks_exact(8)) {
                stream[i] = load(values);
            }
        }
        for stream in work.chunks_exact_mut(rows) {
            butterflies(stream);
            if let Some(alphas) = diagonal {
                scale(stream, alphas);
                butterflies(stream);
            }
        }
        for i in 0..rows {
            let row = std::slice::from_raw_parts_mut(base.add(i * stride), 64);
            for (stream, values) in work.chunks_exact(rows).zip(row.chunks_exact_mut(8)) {
                store(values, stream[i]);
            }
        }
    })
}

// Column-major systematic block. Each of the eight accumulation lanes
// receives at most 4096 / 8 = 512 products. This is the same bound as
// project_tile. Reuse these 4096 split scalars across all 64 columns.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn columns_inner(entries: &[F], rows: usize, start: usize, weights: &[F]) -> [F; 64] {
    const S: usize = 4096;
    assert_eq!(weights.len(), S);
    let mut scales = [[_mm512_setzero_si512(); 3]; S / 8];
    for (v, w) in weights.chunks_exact(8).zip(&mut scales) {
        // Vector form of split_weight. Scales are canonical, and the
        // input values and returned sums remain Montgomery representatives.
        let x = load_four!(v.as_ptr());
        let y = load_four!(v.as_ptr().add(4));
        let lo = _mm512_permutex2var_epi64(x, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), y);
        let hi = _mm512_permutex2var_epi64(x, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), y);
        *w = [
            _mm512_and_si512(_mm512_srli_epi64::<1>(lo), _mm512_set1_epi64((1 << 43) - 1)),
            _mm512_and_si512(
                _mm512_or_si512(_mm512_srli_epi64::<44>(lo), _mm512_slli_epi64::<20>(hi)),
                _mm512_set1_epi64((1 << 42) - 1),
            ),
            _mm512_or_si512(
                _mm512_srli_epi64::<22>(hi),
                _mm512_slli_epi64::<41>(_mm512_and_si512(lo, _mm512_set1_epi64(1))),
            ),
        ];
    }
    let mut out = [F::ZERO; 64];
    for (dst, col) in out.iter_mut().zip(entries.chunks_exact(rows)) {
        let mut sums = [[_mm512_setzero_si512(); 6]; 2];
        for (x, w) in col[start..start + S]
            .chunks_exact(16)
            .zip(scales.chunks_exact(2))
        {
            mac(&mut sums[0], load(x), w[0]);
            mac(&mut sums[1], load(&x[8..]), w[1]);
        }
        let mut result = [F::ZERO; 8];
        let merged = std::array::from_fn(|j| _mm512_add_epi64(sums[0][j], sums[1][j]));
        store(&mut result, fold(merged));
        *dst = result.into_iter().sum();
    }
    out
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn columns_fold(entries: &[F], rows: usize, start: usize, weights: &[F], out: &mut [F]) {
    // A block of 512 outputs needs 64 lane groups (24 KiB). Each lane
    // accumulates one product per column, well within the 512-product limit.
    let mut sums = [[_mm512_setzero_si512(); 6]; 64];
    for (&w, col) in weights.iter().zip(entries.chunks_exact(rows)) {
        let scale = weight(w);
        for (x, acc) in col[start..start + 512].chunks_exact(8).zip(sums.iter_mut()) {
            mac(acc, load(x), scale);
        }
    }
    for (v, s) in out.chunks_exact_mut(8).zip(sums) {
        store(v, fold(s));
    }
}

pub(in super::super) fn project_columns(entries: &[F], weights: &[F], column_sum: bool) -> Vec<F> {
    let rows = entries.len() / 64;
    assert!(rows >= 4096 && rows % 4096 == 0 && entries.len() == rows * 64);
    assert!(RowKernel::Avx512.supported() && std::is_x86_feature_detected!("avx512ifma"));
    // SAFETY: both branches check all dimensions and ISA requirements.
    // Chunks divide the matrix exactly and each output range is exclusive.
    if column_sum {
        assert_eq!(weights.len(), rows);
        weights
            .par_chunks_exact(4096)
            .enumerate()
            .map(|(i, w)| unsafe { columns_inner(entries, rows, i * 4096, w) })
            .reduce(
                || [F::ZERO; 64],
                |mut a, b| {
                    for (v, u) in a.iter_mut().zip(b) {
                        *v += u;
                    }
                    a
                },
            )
            .to_vec()
    } else {
        assert_eq!(weights.len(), 64);
        // First-touch the result across the pool. This buffer holds the
        // actual fold needed by the next round, within the Open timer.
        (0..rows / 512)
            .into_par_iter()
            .map(|i| {
                let mut out = [F::ZERO; 512];
                unsafe { columns_fold(entries, rows, i * 512, weights, &mut out) };
                out
            })
            .collect::<Vec<_>>()
            .into_flattened()
    }
}

#[target_feature(enable = "avx512f")]
pub(in super::super) unsafe fn prepare_stripes(rows: usize) {
    WORK.with_borrow_mut(|buf| {
        if buf.len() < rows {
            buf.resize(rows, [_mm512_setzero_si512(); 3]);
        }
    });
}

// Two projections over the original 256 rows. Each lane accumulates 256
// products, within the same 512-product bound used by project_columns.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq,avx512ifma")]
unsafe fn quasar_project_tile(
    input: &[F],
    width: usize,
    start: usize,
    scales: &[(Limbs, Limbs)],
) -> ([F; 256], [F; 256]) {
    let mut a = [[_mm512_setzero_si512(); 6]; 32];
    let mut b = a;
    for (row, &(r, z)) in input.chunks_exact(width).zip(scales) {
        for (i, slice) in row[start..start + 256].chunks_exact(8).enumerate() {
            let x = load(slice);
            mac(&mut a[i], x, r);
            mac(&mut b[i], x, z);
        }
    }
    let mut u = [F::ZERO; 256];
    let mut v = u;
    for i in 0..32 {
        store(&mut u[8 * i..], fold(a[i]));
        store(&mut v[8 * i..], fold(b[i]));
    }
    (u, v)
}

pub(in super::super) fn quasar_project(
    input: &[F],
    width: usize,
    r: &[F],
    z: &[F],
) -> (Vec<F>, Vec<F>) {
    assert!(RowKernel::Avx512.supported() && std::is_x86_feature_detected!("avx512ifma"));
    assert_eq!(r.len(), 256);
    assert_eq!(z.len(), 256);
    assert_eq!(width.checked_mul(256), Some(input.len()));
    assert!(width >= 256 && width % 256 == 0);
    // SAFETY: the kernel checks above cover weight, load, mac and store.
    // Each index refers to a full group of 256 columns in every input row.
    let scales: Vec<_> = r
        .iter()
        .zip(z)
        .map(|(&x, &y)| unsafe { (weight(x), weight(y)) })
        .collect();
    let (a, b): (Vec<_>, Vec<_>) = (0..width / 256)
        .into_par_iter()
        .map(|i| unsafe { quasar_project_tile(input, width, 256 * i, &scales) })
        .unzip();
    (a.into_flattened(), b.into_flattened())
}
