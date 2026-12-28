//! Parallel prefix tables and folds. A fresh half-sized vector prevents
//! aliasing rows that other threads have not consumed yet.
use super::*;

pub(super) fn eq_table<F: PrimeField>(p: &[F]) -> Vec<F> {
    let bits = p.len() / 2;
    let weights = |point: &[F]| {
        let mut w = Vec::with_capacity(1 << point.len());
        w.push(F::one());
        for x in point {
            for i in 0..w.len() {
                let t = w[i] * x;
                w[i] -= t;
                w.push(t);
            }
        }
        w
    };
    let lo = weights(&p[..bits]);
    let hi = weights(&p[bits..]);
    (0..1usize << p.len())
        .into_par_iter()
        .map(|i| lo[i & (lo.len() - 1)] * hi[i >> bits])
        .collect()
}

pub(super) fn oracle<F: PrimeField>(v: &[F], w: &[F]) -> Vec<F> {
    v.par_chunks_exact(2)
        .zip(w.par_chunks_exact(2))
        .with_min_len(512)
        .fold(
            || [F::zero(); 3],
            |mut s, (a, b)| {
                s[0] += a[0] * b[0];
                s[1] += a[1] * b[0] + a[0] * b[1];
                s[2] += a[1] * b[1];
                s
            },
        )
        .reduce(
            || [F::zero(); 3],
            |mut a, b| {
                for i in 0..3 {
                    a[i] += b[i];
                }
                a
            },
        )
        .to_vec()
}

pub(super) fn fold<F: PrimeField>(table: &RoundTable<'_, F>, src: &[F], r: F) -> Vec<F> {
    let n = src.len() / 2;
    assert_eq!(n, table.len());
    if let RoundTable::Weights(weights) = table {
        return src
            .par_chunks_exact(2)
            .zip(weights.par_iter())
            .with_min_len(512)
            .map(|(pair, &(point, weight))| fold_basefold_pair(point, weight, pair[0], pair[1], r))
            .collect();
    }
    // No persistent cache. Reconstruct the same points for a bounded chunk
    // of rows, invert their denominators and discard the temporary arrays.
    let mut out: Vec<F> = (0..n).into_par_iter().map(|_| F::zero()).collect();
    out.par_chunks_mut(4096)
        .enumerate()
        .for_each(|(index, chunk)| {
            let start = index * 4096;
            let mut points = Vec::with_capacity(chunk.len());
            let mut weights = Vec::with_capacity(chunk.len());
            let level = log2_strict(n);
            let mut at = |i| match table {
                RoundTable::Deterministic { level_log } => {
                    deterministic_table_point(*level_log, reverse_bits(i, *level_log))
                }
                RoundTable::Points { points, level_log } => points[reverse_bits(i, *level_log)],
                RoundTable::Weights(_) => unreachable!(),
            };
            fill_basefold_weight_chunk(
                level,
                start,
                start + chunk.len(),
                &mut at,
                &mut points,
                &mut weights,
            );
            for (i, y) in chunk.iter_mut().enumerate() {
                let j = 2 * (start + i);
                *y = fold_basefold_pair(points[i], weights[i], src[j], src[j + 1], r);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr;

    #[test]
    fn cached_and_generated_match_serial_rounds() {
        let p: Vec<Fr> = (0..16u64).map(|i| Fr::from(i + 31)).collect();
        let mut reference = Vec::new();
        build_eq_x_r_helper(&p, &mut reference);
        assert_eq!(eq_table(&p), reference);
        let level = 15;
        let pts: Vec<Fr> = (0..1usize << level)
            .map(|j| deterministic_table_point(level, j))
            .collect();
        let weights = make_level_weights(&pts);
        let cached = RoundTable::Weights(&weights);
        let raw = RoundTable::Points {
            points: &pts,
            level_log: level,
        };
        let generated = RoundTable::Deterministic { level_log: level };
        let mut expected = vec![Fr::from(0u64); 1 << level];
        fold_weighted_level_into(&weights, &reference, &mut expected, p[1]);
        for table in [&cached, &raw, &generated] {
            assert_eq!(fold(table, &reference, p[1]), expected);
        }
    }
}
