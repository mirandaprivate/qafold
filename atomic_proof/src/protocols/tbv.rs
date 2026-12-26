//! Tensor-Bucketed Vector (TBV) over a prime field.
//!
//! A TBV represents a structured vector of length `K = sum_i k_i` (each `k_i`
//! a power of two) as a list of buckets. Bucket `i` carries a scalar `eta_i`
//! and a tensor seed `z_i` of length `log2(k_i)`; its expansion is the dense
//! `eta_i * mat::xi(z_i)`. The TBV abstraction supports inner products with a
//! plain vector (without materialising the dense expansion) and inner products
//! between two TBVs of identical bucket layout.
//!
//! Convention: matches [`mat::utils::xi::xi_from_challenges`] (MSB-first), so
//! a bucket built with `z_i = challenges` produces the same dense vector that
//! `xi_from_challenges(challenges)` does.

use ark_ff::PrimeField;
use mat::utils::linear;
use mat::utils::xi as mxi;
use rayon::prelude::*;

/// One bucket of a [`TBV`].
#[derive(Clone, Debug)]
pub struct Bucket<F: PrimeField> {
    pub k: usize,
    pub eta: F,
    pub z: Vec<F>,
}

#[derive(Clone, Debug)]
pub struct TBV<F: PrimeField> {
    pub k_total: usize,
    pub buckets: Vec<Bucket<F>>,
}

impl<F: PrimeField> TBV<F> {
    pub fn new(k_total: usize, buckets: Vec<Bucket<F>>) -> Self {
        let sum: usize = buckets.iter().map(|b| b.k).sum();
        assert!(
            sum == k_total,
            "bucket lengths sum {} does not match k_total {}",
            sum,
            k_total
        );
        assert!(k_total.is_power_of_two(), "k_total must be power of two");
        for b in &buckets {
            assert!(b.k.is_power_of_two(), "bucket k must be power of two");
            let log_k = if b.k <= 1 { 0 } else { b.k.ilog2() as usize };
            assert_eq!(b.z.len(), log_k, "bucket z length mismatch");
        }
        TBV { k_total, buckets }
    }

    /// `<a, expand(self)>` without materialising `expand(self)`.
    pub fn inner_product(&self, a: &[F]) -> F {
        assert!(
            a.len() == self.k_total,
            "input vector length {} != TBV length {}",
            a.len(),
            self.k_total
        );

        let mut offsets = Vec::with_capacity(self.buckets.len());
        let mut current_offset = 0;
        for b in &self.buckets {
            offsets.push(current_offset);
            current_offset += b.k;
        }

        self.buckets
            .par_iter()
            .zip(offsets.par_iter())
            .map(|(b, &offset)| {
                if b.eta.is_zero() {
                    return F::zero();
                }
                let segment = &a[offset..offset + b.k];
                let folded = if b.z.is_empty() {
                    debug_assert_eq!(segment.len(), 1);
                    segment[0]
                } else {
                    let basis = mxi::xi_from_challenges(&b.z);
                    linear::inner_product_slice(segment, &basis)
                };
                b.eta * folded
            })
            .reduce(|| F::zero(), |acc, val| acc + val)
    }

    /// Materialise the TBV into a dense vector of length `k_total`.
    pub fn expand(&self) -> Vec<F> {
        self.buckets
            .par_iter()
            .flat_map(|b| expand_bucket(b))
            .collect()
    }

    /// `<expand(self), expand(other)>` for two TBVs with matching bucket
    /// layouts. Computed in O(sum_i log k_i) time using the bucket structure.
    pub fn ip_with_tbv(&self, other: &TBV<F>) -> F {
        if self.buckets.len() != other.buckets.len() {
            panic!("TBV bucket counts do not match");
        }

        self.buckets
            .par_iter()
            .zip(other.buckets.par_iter())
            .map(|(b1, b2)| {
                if b1.k != b2.k {
                    panic!("TBV bucket sizes do not match");
                }
                if b1.eta.is_zero() || b2.eta.is_zero() {
                    F::zero()
                } else {
                    let folded = mxi::xi_ip_from_challenges(&b1.z, &b2.z);
                    b1.eta * b2.eta * folded
                }
            })
            .reduce(|| F::zero(), |acc, val| acc + val)
    }

    /// Build a TBV that represents `mat::xi::xi_from_challenges(challenges)`
    /// decomposed across the given bucket layout. Layout must satisfy
    /// `offset_i % k_i == 0`, which holds when `bucket_sizes` is sorted
    /// non-increasing.
    ///
    /// In `mat::xi` (MSB-first) convention, each bucket carries the *low*
    /// challenges (`challenges[m_i..]`) as `z_i`, while the high challenges
    /// (`challenges[..m_i]`) form the bucket selector `eta_i`.
    pub fn new_from_challenges(bucket_sizes: &[usize], challenges: &[F]) -> Self {
        let mut total_k = 0;
        let mut offsets = Vec::with_capacity(bucket_sizes.len());
        for &k in bucket_sizes {
            offsets.push(total_k);
            total_k += k;
        }

        let log_k_total = challenges.len();
        if !total_k.is_power_of_two() || total_k.ilog2() as usize != log_k_total {
            panic!(
                "total_k={total_k} must be power of two with challenges len={}",
                challenges.len()
            );
        }

        let buckets: Vec<Bucket<F>> = bucket_sizes
            .par_iter()
            .zip(offsets.par_iter())
            .map(|(&cur_k, &offset)| {
                if !cur_k.is_power_of_two() || (cur_k > 0 && offset % cur_k != 0) {
                    panic!("invalid bucket sizes / offset alignment");
                }

                let cur_log_k = if cur_k <= 1 {
                    0
                } else {
                    cur_k.ilog2() as usize
                };
                let m_i = log_k_total - cur_log_k;
                let cur_z = challenges[m_i..log_k_total].to_vec();

                let eta_index = if cur_k == 0 { 0 } else { offset / cur_k };
                let mut eta_acc = F::one();
                for j in 0..m_i {
                    // MSB-first within the m_i-bit `eta_index`.
                    let bit = (eta_index >> (m_i - 1 - j)) & 1;
                    if bit == 1 {
                        eta_acc *= challenges[j];
                    }
                }

                Bucket {
                    k: cur_k,
                    eta: eta_acc,
                    z: cur_z,
                }
            })
            .collect();

        TBV::new(total_k, buckets)
    }

    /// `<expand(self), mat::xi(challenges)>` computed via the bucket layout.
    pub fn ip_with_xi_from_challenges(&self, challenges: &[F]) -> F {
        let bucket_sizes: Vec<usize> = self.buckets.iter().map(|b| b.k).collect();
        let tbv_other = TBV::new_from_challenges(&bucket_sizes, challenges);
        self.ip_with_tbv(&tbv_other)
    }
}

fn expand_bucket<F: PrimeField>(b: &Bucket<F>) -> Vec<F> {
    if b.z.is_empty() {
        debug_assert_eq!(b.k, 1);
        return vec![b.eta];
    }
    let basis = mxi::xi_from_challenges(&b.z);
    debug_assert_eq!(basis.len(), b.k);
    basis.iter().map(|x| *x * b.eta).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr;

    fn sample_tbv() -> TBV<Fr> {
        TBV::new(
            8,
            vec![
                Bucket {
                    k: 4,
                    eta: Fr::from(7u64),
                    z: vec![Fr::from(11u64), Fr::from(13u64)],
                },
                Bucket {
                    k: 2,
                    eta: Fr::from(3u64),
                    z: vec![Fr::from(5u64)],
                },
                Bucket {
                    k: 1,
                    eta: Fr::from(1u64),
                    z: vec![],
                },
                Bucket {
                    k: 1,
                    eta: Fr::from(2u64),
                    z: vec![],
                },
            ],
        )
    }

    #[test]
    fn inner_product_matches_dense_expansion() {
        let tbv = sample_tbv();
        let expanded = tbv.expand();
        let a: Vec<Fr> = (1u64..=8u64).map(Fr::from).collect();
        let ip_dense: Fr = expanded.iter().zip(a.iter()).map(|(x, y)| *x * *y).sum();
        assert_eq!(tbv.inner_product(&a), ip_dense);
    }

    #[test]
    fn ip_with_xi_matches_dense_expansion() {
        let tbv = sample_tbv();
        let challenges = vec![Fr::from(2u64), Fr::from(3u64), Fr::from(5u64)];

        let ip_optimized = tbv.ip_with_xi_from_challenges(&challenges);

        let tbv_dense = sample_tbv().expand();
        let xi_dense = mxi::xi_from_challenges(&challenges);
        let ip_dense: Fr = tbv_dense
            .iter()
            .zip(xi_dense.iter())
            .map(|(a, b)| *a * *b)
            .sum();

        assert_eq!(ip_optimized, ip_dense);
    }

    /// Sanity: `new_from_challenges` over a single full-size bucket reproduces
    /// the standard `mat::xi` vector exactly.
    #[test]
    fn new_from_challenges_single_bucket_matches_xi() {
        let challenges = vec![Fr::from(2u64), Fr::from(3u64), Fr::from(5u64)];
        let tbv = TBV::new_from_challenges(&[8], &challenges);
        assert_eq!(tbv.expand(), mxi::xi_from_challenges(&challenges));
    }
}
