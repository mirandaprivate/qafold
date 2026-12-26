//! Shared messages and factored equality tables for memory-bounded FACS.

use crate::facs::{boolean_mle_eval, equality_tensor_weights, FacsBaseCode, FacsTensorCode};
use ark_ff::PrimeField;
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Clone)]
pub(super) enum Table<F: PrimeField> {
    Shared {
        data: Arc<Vec<F>>,
        start: usize,
        len: usize,
    },
    Owned(Vec<F>),
    // Every pair has the same dimensions. The table is their tensor-product sum.
    Products(Vec<(Vec<F>, Vec<F>)>),
}

impl<F: PrimeField + Send + Sync> Table<F> {
    pub(super) fn shared(data: Vec<F>) -> Self {
        let len = data.len();
        Self::Shared {
            data: Arc::new(data),
            start: 0,
            len,
        }
    }

    pub(super) fn product(left: Vec<F>, right: Vec<F>) -> Self {
        Self::Products(vec![(left, right)])
    }

    pub(super) fn equality_sum(points: &[(&[F], F)], log_len: usize) -> Self {
        let split = log_len / 2;
        let mut products = Vec::with_capacity(points.len().max(1));
        for (point, weight) in points {
            let mut left = equality_tensor_weights(&point[..split]);
            for v in &mut left {
                *v *= weight;
            }
            products.push((left, equality_tensor_weights(&point[split..])));
        }
        if products.is_empty() {
            products.push((
                vec![F::zero(); 1 << split],
                vec![F::one(); 1 << (log_len - split)],
            ));
        }
        Self::Products(products)
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Shared { len, .. } => *len,
            Self::Owned(v) => v.len(),
            Self::Products(terms) => terms[0].0.len() * terms[0].1.len(),
        }
    }

    pub(super) fn at(&self, index: usize) -> F {
        match self {
            Self::Shared { data, start, .. } => data[start + index],
            Self::Owned(v) => v[index],
            Self::Products(terms) => terms
                .iter()
                .map(|(a, b)| a[index / b.len()] * b[index % b.len()])
                .sum(),
        }
    }

    pub(super) fn slice(&self, offset: usize, len: usize) -> Result<Self, Error> {
        match self {
            Self::Shared {
                data,
                start,
                len: total,
            } if offset <= *total && len <= total - offset => Ok(Self::Shared {
                data: Arc::clone(data),
                start: start + offset,
                len,
            }),
            _ => Err(Error::EncodingError),
        }
    }

    pub(super) fn as_slice(&self) -> Option<&[F]> {
        match self {
            Self::Shared { data, start, len } => Some(&data[*start..start + len]),
            Self::Owned(v) => Some(v),
            Self::Products(_) => None,
        }
    }

    pub(super) fn evaluate(&self, point: &[F]) -> Result<F, Error> {
        if 1usize.checked_shl(point.len() as u32) != Some(self.len()) {
            return Err(Error::InvalidNumberOfVariables);
        }
        match self {
            Self::Products(terms) => {
                let split = terms[0].0.len().ilog2() as usize;
                terms.iter().try_fold(F::zero(), |sum, (a, b)| {
                    Ok(sum
                        + boolean_mle_eval(a, &point[..split])?
                            * boolean_mle_eval(b, &point[split..])?)
                })
            }
            _ => boolean_mle_eval(self.as_slice().ok_or(Error::EncodingError)?, point),
        }
    }

    pub(super) fn encode<B: FacsBaseCode<F>>(
        &self,
        code: &FacsTensorCode<F, B>,
    ) -> Result<Self, Error> {
        if let Self::Products(terms) = self {
            let d = code.dimensions();
            if terms.len() != 1
                || terms[0].0.len() != d.base_message_len
                || terms[0].1.len() != d.base_message_len
            {
                return Err(Error::EncodingError);
            }
            let mut a = vec![F::zero(); d.base_codeword_len];
            let mut b = vec![F::zero(); d.base_codeword_len];
            code.base_code().encode_into(&terms[0].0, &mut a)?;
            code.base_code().encode_into(&terms[0].1, &mut b)?;
            Ok(Self::product(a, b))
        } else {
            Ok(Self::shared(
                code.encode(self.as_slice().ok_or(Error::EncodingError)?)?,
            ))
        }
    }

    pub(super) fn is_factored(&self) -> bool {
        matches!(self, Self::Products(_))
    }

    pub(super) fn into_vec(self) -> Result<Vec<F>, Error> {
        match self {
            Self::Shared {
                data,
                start: 0,
                len,
            } if len == data.len() => Arc::try_unwrap(data).map_err(|_| Error::EncodingError),
            Self::Owned(v) => Ok(v),
            _ => Err(Error::EncodingError),
        }
    }

    pub(super) fn fold(&mut self, r: F) {
        match self {
            Self::Shared { .. } => {
                let half = self.len() / 2;
                #[cfg(feature = "parallel")]
                let next = (0..half)
                    .into_par_iter()
                    .map(|i| {
                        let a = self.at(i);
                        a + r * (self.at(i + half) - a)
                    })
                    .collect();
                #[cfg(not(feature = "parallel"))]
                let next = (0..half)
                    .map(|i| {
                        let a = self.at(i);
                        a + r * (self.at(i + half) - a)
                    })
                    .collect();
                *self = Self::Owned(next);
            }
            Self::Owned(v) => fold_owned(v, r),
            Self::Products(terms) => {
                for (a, b) in terms {
                    if a.len() > 1 {
                        fold_owned(a, r);
                    } else {
                        fold_owned(b, r);
                    }
                }
            }
        }
    }
}

fn fold_owned<F: PrimeField + Send + Sync>(v: &mut Vec<F>, r: F) {
    let half = v.len() / 2;
    let (a, b) = v.split_at_mut(half);
    #[cfg(feature = "parallel")]
    a.par_iter_mut()
        .zip(b.par_iter())
        .for_each(|(a, b)| *a += r * (*b - *a));
    #[cfg(not(feature = "parallel"))]
    a.iter_mut()
        .zip(b.iter())
        .for_each(|(a, b)| *a += r * (*b - *a));
    v.truncate(half);
    // Release large previous-round allocations without reallocating every round.
    if v.capacity() >= 4 * v.len().max(1) {
        v.shrink_to_fit();
    }
}

pub(super) fn round_polynomial<F: PrimeField + Send + Sync>(
    terms: &[Vec<Table<F>>],
    degree: usize,
) -> Vec<F> {
    let mut out = vec![F::zero(); degree + 1];
    for term in terms {
        let half = term[0].len() / 2;
        let coefficients = |i| {
            let mut product = [F::one(), F::zero(), F::zero(), F::zero()];
            for (d, table) in term.iter().enumerate() {
                let a = table.at(i);
                let b = table.at(i + half) - a;
                for j in (1..=d + 1).rev() {
                    product[j] = product[j] * a + product[j - 1] * b;
                }
                product[0] *= a;
            }
            product
        };
        #[cfg(feature = "parallel")]
        let sums = (0..half).into_par_iter().map(coefficients).reduce(
            || [F::zero(); 4],
            |mut a, b| {
                for j in 0..4 {
                    a[j] += b[j];
                }
                a
            },
        );
        #[cfg(not(feature = "parallel"))]
        let sums = (0..half)
            .map(coefficients)
            .fold([F::zero(); 4], |mut a, b| {
                for j in 0..4 {
                    a[j] += b[j];
                }
                a
            });
        for (target, value) in out.iter_mut().zip(sums) {
            *target += value;
        }
    }
    out
}
