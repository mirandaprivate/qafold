//! LiteBullet inner product reduction.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::{TransElem, Transcript};
use mat::utils::matdef::DenseMatFieldCM;
use mat::MyInt;
use rayon::prelude::*;

use crate::atomic_protocol::{AtomicMatProtocolInput, BinaryVecReduction, EvalWithPointVec, MatOp};

const LITEBULLET_SERIAL_THRESHOLD: usize = 4096;

pub(crate) trait FoldableLiteBulletVector<F: PrimeField> {
    fn len(&self) -> usize;
    fn value(&self, index: usize) -> F;
    fn fold(&mut self, challenge: F);
    fn into_values(self) -> Vec<F>;
}

#[derive(Debug, Clone)]
pub struct LiteBullet<
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
> {
    pub protocol_input: AtomicMatProtocolInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
    LiteBullet<F>
{
    pub fn new(c: F, length: usize) -> Self {
        let protocol_input = AtomicMatProtocolInput {
            op: MatOp::InnerProduct,
            a: DenseMatFieldCM::new(length, 1),
            b: DenseMatFieldCM::new(length, 1),
            hat_c: c,
            point_c: (Vec::new(), Vec::new()),
            shape_a: (length, 1),
            shape_b: (length, 1),
            shape_c: (1, 1),
        };

        Self { protocol_input }
    }

    pub fn set_input(&mut self, vec_a: Vec<F>, vec_b: Vec<F>) {
        self.protocol_input.a.set_data(vec![vec_a]);
        self.protocol_input.b.set_data(vec![vec_b]);
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> BinaryVecReduction<F> {
        let vec_a = std::mem::take(&mut self.protocol_input.a.data)
            .into_iter()
            .next()
            .unwrap_or_default();
        let vec_b = std::mem::take(&mut self.protocol_input.b.data)
            .into_iter()
            .next()
            .unwrap_or_default();
        self.reduce_prover_core(vec_a, vec_b, trans)
    }

    pub fn reduce_prover_with_mixed_input(
        &self,
        trans: &mut Transcript<F>,
        vec_a: Vec<MyInt>,
        vec_b: Vec<F>,
    ) -> BinaryVecReduction<F> {
        let vec_a = if vec_a.len() <= LITEBULLET_SERIAL_THRESHOLD {
            vec_a.into_iter().map(field_from_myint).collect()
        } else {
            vec_a.into_par_iter().map(field_from_myint).collect()
        };
        self.reduce_prover_core(vec_a, vec_b, trans)
    }

    pub fn reduce_prover_core(
        &self,
        vec_a: Vec<F>,
        vec_b: Vec<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F> {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        if vec_a.len() != length || vec_b.len() != length {
            panic!("LiteBullet input vector length does not match protocol length");
        }

        self.reduce_prover_from_round(
            vec_a,
            vec_b,
            0,
            self.protocol_input.hat_c,
            Vec::with_capacity(length.ilog2() as usize),
            Vec::with_capacity(length.ilog2() as usize),
            Vec::with_capacity(length.ilog2() as usize),
            Vec::with_capacity(length.ilog2() as usize),
            trans,
        )
    }

    /// Reduce a column-major A vector from borrowed real columns while
    /// treating all omitted suffix columns as zero. Only the first round reads
    /// the borrowed columns; subsequent rounds use the regular owned in-place
    /// folding path.
    pub fn reduce_prover_with_borrowed_a_columns(
        &self,
        columns: &[&[F]],
        rows: usize,
        vec_b: Vec<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F> {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        if rows == 0
            || !rows.is_power_of_two()
            || length % rows != 0
            || columns.len() > length / rows
            || columns.iter().any(|column| column.len() > rows)
            || vec_b.len() != length
        {
            panic!("LiteBullet borrowed column input does not match protocol length");
        }
        self.reduce_prover_with_generated_b(columns, rows, |index| vec_b[index], trans)
    }

    /// Reduce borrowed A columns while generating B entries on demand for the
    /// first round. Both sides become owned half-length vectors after that
    /// round, so no full padded input vector is required.
    pub fn reduce_prover_with_borrowed_a_and_generated_b<B>(
        &self,
        columns: &[&[F]],
        rows: usize,
        b_value: B,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F>
    where
        B: Fn(usize) -> F + Sync,
    {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        if rows == 0
            || !rows.is_power_of_two()
            || length % rows != 0
            || columns.len() > length / rows
            || columns.iter().any(|column| column.len() > rows)
        {
            panic!("LiteBullet borrowed column input does not match protocol length");
        }
        self.reduce_prover_with_generated_b(columns, rows, b_value, trans)
    }

    /// Keep B in a compact foldable representation for all column-variable
    /// rounds. A becomes an owned half-length vector after the first round;
    /// B is materialized only after the column dimension has folded to one.
    pub(crate) fn reduce_prover_with_foldable_b<B>(
        &self,
        columns: &[&[F]],
        rows: usize,
        column_rounds: usize,
        mut vec_b: B,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F>
    where
        B: FoldableLiteBulletVector<F> + Sync,
    {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        let log_n = length.ilog2() as usize;
        if rows == 0
            || !rows.is_power_of_two()
            || length % rows != 0
            || columns.len() > length / rows
            || columns.iter().any(|column| column.len() > rows)
            || column_rounds > log_n
            || vec_b.len() != length
        {
            panic!("LiteBullet foldable input does not match protocol shape");
        }
        if column_rounds == 0 {
            return self.reduce_prover_with_borrowed_a_columns(
                columns,
                rows,
                vec_b.into_values(),
                trans,
            );
        }

        let half = length / 2;
        let (l_tr, r_tr) =
            litebullet_cross_terms_borrowed(columns, rows, &|index| vec_b.value(index), half);
        trans.push_response(l_tr);
        trans.push_response(r_tr);
        let x = trans.gen_challenge();
        let x_inv = x.inverse().unwrap();
        let mut rhs = self.protocol_input.hat_c + l_tr * x + r_tr * x_inv;

        let build_folded_a = |idx| {
            borrowed_column_value(columns, rows, idx)
                + borrowed_column_value(columns, rows, idx + half) * x_inv
        };
        let mut vec_a_current: Vec<F> = if half <= LITEBULLET_SERIAL_THRESHOLD {
            (0..half).map(build_folded_a).collect()
        } else {
            (0..half).into_par_iter().map(build_folded_a).collect()
        };
        vec_b.fold(x);

        let mut challenges = Vec::with_capacity(log_n);
        let mut challenges_inv = Vec::with_capacity(log_n);
        let mut l_vec = Vec::with_capacity(log_n);
        let mut r_vec = Vec::with_capacity(log_n);
        challenges.push(x);
        challenges_inv.push(x_inv);
        l_vec.push(l_tr);
        r_vec.push(r_tr);

        for round in 1..column_rounds {
            let current_len = length >> round;
            let half = current_len / 2;
            if vec_b.len() != current_len {
                panic!("LiteBullet foldable B length does not match the current round");
            }
            let (l_tr, r_tr) =
                litebullet_cross_terms_foldable_b(&vec_a_current, &vec_b, half, current_len);
            trans.push_response(l_tr);
            trans.push_response(r_tr);
            let x = trans.gen_challenge();
            let x_inv = x.inverse().unwrap();
            rhs += l_tr * x + r_tr * x_inv;

            challenges.push(x);
            challenges_inv.push(x_inv);
            l_vec.push(l_tr);
            r_vec.push(r_tr);
            fold_litebullet_a_in_place(&mut vec_a_current, half, x_inv);
            vec_b.fold(x);
        }

        let vec_b_current = vec_b.into_values();
        self.reduce_prover_from_round(
            vec_a_current,
            vec_b_current,
            column_rounds,
            rhs,
            challenges,
            challenges_inv,
            l_vec,
            r_vec,
            trans,
        )
    }

    /// Keep both vectors in compact foldable representations through the
    /// requested prefix rounds, materializing them only after that prefix has
    /// folded away. This is used for very wide borrowed matrices where even
    /// the first half-length vector would otherwise exceed available memory.
    pub(crate) fn reduce_prover_with_foldable_a_and_b<A, B>(
        &self,
        mut vec_a: A,
        mut vec_b: B,
        fold_rounds: usize,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F>
    where
        A: FoldableLiteBulletVector<F> + Sync,
        B: FoldableLiteBulletVector<F> + Sync,
    {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        let log_n = length.ilog2() as usize;
        if fold_rounds > log_n || vec_a.len() != length || vec_b.len() != length {
            panic!("LiteBullet foldable inputs do not match protocol shape");
        }

        let mut rhs = self.protocol_input.hat_c;
        let mut challenges = Vec::with_capacity(log_n);
        let mut challenges_inv = Vec::with_capacity(log_n);
        let mut l_vec = Vec::with_capacity(log_n);
        let mut r_vec = Vec::with_capacity(log_n);

        for round in 0..fold_rounds {
            let current_len = length >> round;
            let half = current_len / 2;
            if vec_a.len() != current_len || vec_b.len() != current_len {
                panic!("LiteBullet foldable vector length does not match the current round");
            }
            let (l_tr, r_tr) = litebullet_cross_terms_generated(
                &|index| vec_a.value(index),
                &|index| vec_b.value(index),
                half,
            );
            trans.push_response(l_tr);
            trans.push_response(r_tr);
            let x = trans.gen_challenge();
            let x_inv = x.inverse().unwrap();
            rhs += l_tr * x + r_tr * x_inv;

            challenges.push(x);
            challenges_inv.push(x_inv);
            l_vec.push(l_tr);
            r_vec.push(r_tr);
            vec_a.fold(x_inv);
            vec_b.fold(x);
        }

        self.reduce_prover_from_round(
            vec_a.into_values(),
            vec_b.into_values(),
            fold_rounds,
            rhs,
            challenges,
            challenges_inv,
            l_vec,
            r_vec,
            trans,
        )
    }

    /// Reduce A and B from compact value providers for the first round while
    /// keeping B foldable through all column-variable rounds. This is used by
    /// segmented matrix views whose columns are not stored as contiguous
    /// padded vectors. After the first round A occupies only half the original
    /// length; B is materialized after the column dimension has folded away.
    pub(crate) fn reduce_prover_with_generated_a_and_foldable_b<A, B>(
        &self,
        a_value: A,
        column_rounds: usize,
        mut vec_b: B,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F>
    where
        A: Fn(usize) -> F + Sync,
        B: FoldableLiteBulletVector<F> + Sync,
    {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        let log_n = length.ilog2() as usize;
        if column_rounds > log_n || vec_b.len() != length {
            panic!("LiteBullet generated input does not match protocol shape");
        }
        if length == 1 {
            return self.reduce_prover_from_round(
                vec![a_value(0)],
                vec_b.into_values(),
                0,
                self.protocol_input.hat_c,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                trans,
            );
        }

        let half = length / 2;
        let (l_tr, r_tr) =
            litebullet_cross_terms_generated(&a_value, &|index| vec_b.value(index), half);
        trans.push_response(l_tr);
        trans.push_response(r_tr);
        let x = trans.gen_challenge();
        let x_inv = x.inverse().unwrap();
        let mut rhs = self.protocol_input.hat_c + l_tr * x + r_tr * x_inv;

        let build_folded_a = |idx| a_value(idx) + a_value(idx + half) * x_inv;
        let mut vec_a_current: Vec<F> = if half <= LITEBULLET_SERIAL_THRESHOLD {
            (0..half).map(build_folded_a).collect()
        } else {
            (0..half).into_par_iter().map(build_folded_a).collect()
        };
        drop(a_value);
        vec_b.fold(x);

        let mut challenges = Vec::with_capacity(log_n);
        let mut challenges_inv = Vec::with_capacity(log_n);
        let mut l_vec = Vec::with_capacity(log_n);
        let mut r_vec = Vec::with_capacity(log_n);
        challenges.push(x);
        challenges_inv.push(x_inv);
        l_vec.push(l_tr);
        r_vec.push(r_tr);

        for round in 1..column_rounds {
            let current_len = length >> round;
            let half = current_len / 2;
            if vec_b.len() != current_len {
                panic!("LiteBullet foldable B length does not match the current round");
            }
            let (l_tr, r_tr) =
                litebullet_cross_terms_foldable_b(&vec_a_current, &vec_b, half, current_len);
            trans.push_response(l_tr);
            trans.push_response(r_tr);
            let x = trans.gen_challenge();
            let x_inv = x.inverse().unwrap();
            rhs += l_tr * x + r_tr * x_inv;

            challenges.push(x);
            challenges_inv.push(x_inv);
            l_vec.push(l_tr);
            r_vec.push(r_tr);
            fold_litebullet_a_in_place(&mut vec_a_current, half, x_inv);
            vec_b.fold(x);
        }

        let vec_b_current = vec_b.into_values();
        self.reduce_prover_from_round(
            vec_a_current,
            vec_b_current,
            column_rounds.max(1),
            rhs,
            challenges,
            challenges_inv,
            l_vec,
            r_vec,
            trans,
        )
    }

    fn reduce_prover_with_generated_b<B>(
        &self,
        columns: &[&[F]],
        rows: usize,
        b_value: B,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F>
    where
        B: Fn(usize) -> F + Sync,
    {
        let length = self.protocol_input.shape_a.0;
        let log_n = length.ilog2() as usize;
        if length == 1 {
            let a_value = borrowed_column_value(columns, rows, 0);
            return self.reduce_prover_from_round(
                vec![a_value],
                vec![b_value(0)],
                0,
                self.protocol_input.hat_c,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                trans,
            );
        }

        let half = length / 2;
        let (l_tr, r_tr) = litebullet_cross_terms_borrowed(columns, rows, &b_value, half);
        trans.push_response(l_tr);
        trans.push_response(r_tr);
        let x = trans.gen_challenge();
        let x_inv = x.inverse().unwrap();
        let rhs = self.protocol_input.hat_c + l_tr * x + r_tr * x_inv;

        let build_folded_a = |idx| {
            borrowed_column_value(columns, rows, idx)
                + borrowed_column_value(columns, rows, idx + half) * x_inv
        };
        let vec_a_current = if half <= LITEBULLET_SERIAL_THRESHOLD {
            (0..half).map(build_folded_a).collect()
        } else {
            (0..half).into_par_iter().map(build_folded_a).collect()
        };
        let build_folded_b = |idx| b_value(idx) + b_value(idx + half) * x;
        let vec_b_current = if half <= LITEBULLET_SERIAL_THRESHOLD {
            (0..half).map(build_folded_b).collect()
        } else {
            (0..half).into_par_iter().map(build_folded_b).collect()
        };
        drop(b_value);

        let mut challenges = Vec::with_capacity(log_n);
        let mut challenges_inv = Vec::with_capacity(log_n);
        let mut l_vec = Vec::with_capacity(log_n);
        let mut r_vec = Vec::with_capacity(log_n);
        challenges.push(x);
        challenges_inv.push(x_inv);
        l_vec.push(l_tr);
        r_vec.push(r_tr);
        self.reduce_prover_from_round(
            vec_a_current,
            vec_b_current,
            1,
            rhs,
            challenges,
            challenges_inv,
            l_vec,
            r_vec,
            trans,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_prover_from_round(
        &self,
        mut vec_a_current: Vec<F>,
        mut vec_b_current: Vec<F>,
        start_round: usize,
        mut rhs: F,
        mut challenges: Vec<F>,
        mut challenges_inv: Vec<F>,
        mut l_vec: Vec<F>,
        mut r_vec: Vec<F>,
        trans: &mut Transcript<F>,
    ) -> BinaryVecReduction<F> {
        let length = self.protocol_input.shape_a.0;
        let log_n = length.ilog2() as usize;
        if start_round > log_n
            || vec_a_current.len() != length >> start_round
            || vec_b_current.len() != length >> start_round
        {
            panic!("LiteBullet folded input does not match the starting round");
        }

        for round in start_round..log_n {
            let current_len = length >> round;
            let half = current_len / 2;
            let (l_tr, r_tr) =
                litebullet_cross_terms(&vec_a_current, &vec_b_current, half, current_len);

            trans.push_response(l_tr);
            trans.push_response(r_tr);
            let x = trans.gen_challenge();
            let x_inv = x.inverse().unwrap();
            rhs += l_tr * x + r_tr * x_inv;

            challenges.push(x);
            challenges_inv.push(x_inv);
            l_vec.push(l_tr);
            r_vec.push(r_tr);

            fold_litebullet_pair_in_place(&mut vec_a_current, &mut vec_b_current, half, x_inv, x);
        }

        let a_reduce = vec_a_current[0];
        let b_reduce = vec_b_current[0];
        trans.push_response(a_reduce);
        trans.push_response(b_reduce);

        BinaryVecReduction {
            ok: a_reduce * b_reduce - rhs == F::zero(),
            a: EvalWithPointVec {
                value: a_reduce,
                point: challenges_inv,
            },
            b: EvalWithPointVec {
                value: b_reduce,
                point: challenges.clone(),
            },
            challenges,
            responses: [l_vec.as_slice(), r_vec.as_slice()].concat(),
        }
    }

    pub fn verify_as_subprotocol(&self, trans: &mut Transcript<F>) -> BinaryVecReduction<F> {
        self.verify_as_subprotocol_core(trans)
    }

    pub fn verify_as_subprotocol_core(&self, trans: &mut Transcript<F>) -> BinaryVecReduction<F> {
        let length = self.protocol_input.shape_a.0;
        validate_length(length);
        let log_n = length.ilog2() as usize;
        let mut ok = true;
        let mut challenges = Vec::with_capacity(log_n);
        let mut challenges_inv = Vec::with_capacity(log_n);
        let mut l_vec = Vec::with_capacity(log_n);
        let mut r_vec = Vec::with_capacity(log_n);
        let mut rhs = F::zero();

        for _ in 0..log_n {
            let Some(l_tr) = read_response(trans, &mut ok) else {
                return empty_reduction(false);
            };
            let Some(r_tr) = read_response(trans, &mut ok) else {
                return empty_reduction(false);
            };
            let Some(x) = read_challenge(trans, &mut ok) else {
                return empty_reduction(false);
            };
            let Some(x_inv) = x.inverse() else {
                return empty_reduction(false);
            };

            rhs += l_tr * x + r_tr * x_inv;
            l_vec.push(l_tr);
            r_vec.push(r_tr);
            challenges.push(x);
            challenges_inv.push(x_inv);
        }

        let Some(a_reduce) = read_response(trans, &mut ok) else {
            return empty_reduction(false);
        };
        let Some(b_reduce) = read_response(trans, &mut ok) else {
            return empty_reduction(false);
        };

        ok &= a_reduce * b_reduce - rhs == self.protocol_input.hat_c;

        BinaryVecReduction {
            ok,
            a: EvalWithPointVec {
                value: a_reduce,
                point: challenges_inv,
            },
            b: EvalWithPointVec {
                value: b_reduce,
                point: challenges.clone(),
            },
            challenges,
            responses: [l_vec.as_slice(), r_vec.as_slice()].concat(),
        }
    }
}

fn litebullet_cross_terms<F: PrimeField>(
    vec_a: &[F],
    vec_b: &[F],
    half: usize,
    current_len: usize,
) -> (F, F) {
    if half <= LITEBULLET_SERIAL_THRESHOLD {
        let mut left = F::zero();
        let mut right = F::zero();
        for idx in 0..half {
            left += vec_a[idx] * vec_b[idx + half];
            right += vec_a[idx + half] * vec_b[idx];
        }
        return (left, right);
    }

    vec_a[..half]
        .par_iter()
        .zip(vec_a[half..current_len].par_iter())
        .zip(
            vec_b[..half]
                .par_iter()
                .zip(vec_b[half..current_len].par_iter()),
        )
        .map(|((a_left, a_right), (b_left, b_right))| (*a_left * *b_right, *a_right * *b_left))
        .reduce(
            || (F::zero(), F::zero()),
            |(left_acc, right_acc), (left, right)| (left_acc + left, right_acc + right),
        )
}

fn borrowed_column_value<F: PrimeField>(columns: &[&[F]], rows: usize, index: usize) -> F {
    let col = index / rows;
    columns
        .get(col)
        .and_then(|column| column.get(index % rows))
        .copied()
        .unwrap_or_else(F::zero)
}

fn litebullet_cross_terms_borrowed<F, B>(
    columns: &[&[F]],
    rows: usize,
    b_value: &B,
    half: usize,
) -> (F, F)
where
    F: PrimeField,
    B: Fn(usize) -> F + Sync,
{
    if half <= LITEBULLET_SERIAL_THRESHOLD {
        let mut left = F::zero();
        let mut right = F::zero();
        for idx in 0..half {
            left += borrowed_column_value(columns, rows, idx) * b_value(idx + half);
            right += borrowed_column_value(columns, rows, idx + half) * b_value(idx);
        }
        return (left, right);
    }

    (0..half)
        .into_par_iter()
        .map(|idx| {
            (
                borrowed_column_value(columns, rows, idx) * b_value(idx + half),
                borrowed_column_value(columns, rows, idx + half) * b_value(idx),
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |(left_acc, right_acc), (left, right)| (left_acc + left, right_acc + right),
        )
}

fn litebullet_cross_terms_generated<F, A, B>(a_value: &A, b_value: &B, half: usize) -> (F, F)
where
    F: PrimeField,
    A: Fn(usize) -> F + Sync,
    B: Fn(usize) -> F + Sync,
{
    if half <= LITEBULLET_SERIAL_THRESHOLD {
        let mut left = F::zero();
        let mut right = F::zero();
        for idx in 0..half {
            left += a_value(idx) * b_value(idx + half);
            right += a_value(idx + half) * b_value(idx);
        }
        return (left, right);
    }

    (0..half)
        .into_par_iter()
        .map(|idx| {
            (
                a_value(idx) * b_value(idx + half),
                a_value(idx + half) * b_value(idx),
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |(left_acc, right_acc), (left, right)| (left_acc + left, right_acc + right),
        )
}

fn litebullet_cross_terms_foldable_b<F, B>(
    vec_a: &[F],
    vec_b: &B,
    half: usize,
    current_len: usize,
) -> (F, F)
where
    F: PrimeField,
    B: FoldableLiteBulletVector<F> + Sync,
{
    if half <= LITEBULLET_SERIAL_THRESHOLD {
        let mut left = F::zero();
        let mut right = F::zero();
        for idx in 0..half {
            left += vec_a[idx] * vec_b.value(idx + half);
            right += vec_a[idx + half] * vec_b.value(idx);
        }
        return (left, right);
    }

    vec_a[..half]
        .par_iter()
        .zip(vec_a[half..current_len].par_iter())
        .enumerate()
        .map(|(idx, (a_left, a_right))| {
            (
                *a_left * vec_b.value(idx + half),
                *a_right * vec_b.value(idx),
            )
        })
        .reduce(
            || (F::zero(), F::zero()),
            |(left_acc, right_acc), (left, right)| (left_acc + left, right_acc + right),
        )
}

fn fold_litebullet_a_in_place<F: PrimeField>(vec_a: &mut Vec<F>, half: usize, x_inv: F) {
    let (a_left, a_right) = vec_a.split_at_mut(half);
    if half <= LITEBULLET_SERIAL_THRESHOLD {
        for idx in 0..half {
            a_left[idx] += a_right[idx] * x_inv;
        }
    } else {
        a_left
            .par_iter_mut()
            .zip(a_right[..half].par_iter())
            .for_each(|(left, right)| *left += *right * x_inv);
    }
    vec_a.truncate(half);
}

fn fold_litebullet_pair_in_place<F: PrimeField>(
    vec_a: &mut Vec<F>,
    vec_b: &mut Vec<F>,
    half: usize,
    x_inv: F,
    x: F,
) {
    let (a_left, a_right) = vec_a.split_at_mut(half);
    let (b_left, b_right) = vec_b.split_at_mut(half);
    if half <= LITEBULLET_SERIAL_THRESHOLD {
        for idx in 0..half {
            a_left[idx] += a_right[idx] * x_inv;
            b_left[idx] += b_right[idx] * x;
        }
        vec_a.truncate(half);
        vec_b.truncate(half);
        return;
    }

    a_left
        .par_iter_mut()
        .zip(a_right[..half].par_iter())
        .zip(b_left.par_iter_mut().zip(b_right[..half].par_iter()))
        .for_each(|((a_left, a_right), (b_left, b_right))| {
            *a_left += *a_right * x_inv;
            *b_left += *b_right * x;
        });
    vec_a.truncate(half);
    vec_b.truncate(half);
}

fn validate_length(length: usize) {
    if length == 0 || !length.is_power_of_two() {
        panic!("LiteBullet length must be a non-zero power of two");
    }
}

fn field_from_myint<F: PrimeField>(value: MyInt) -> F {
    let value = value as i64;
    if value >= 0 {
        F::from(value as u64)
    } else {
        -F::from((-value) as u64)
    }
}

fn read_response<F: PrimeField>(trans: &mut Transcript<F>, ok: &mut bool) -> Option<F> {
    let elem = trans.trans_seq.get(trans.pointer)?;
    match elem {
        TransElem::Response(value) => {
            trans.pointer += 1;
            Some(*value)
        }
        _ => {
            *ok = false;
            None
        }
    }
}

fn read_challenge<F: PrimeField>(trans: &mut Transcript<F>, ok: &mut bool) -> Option<F> {
    let elem = trans.trans_seq.get(trans.pointer)?;
    match elem {
        TransElem::Challenge(value) => {
            trans.pointer += 1;
            Some(*value)
        }
        _ => {
            *ok = false;
            None
        }
    }
}

fn empty_reduction<F: PrimeField>(ok: bool) -> BinaryVecReduction<F> {
    BinaryVecReduction {
        ok,
        a: EvalWithPointVec {
            value: F::zero(),
            point: Vec::new(),
        },
        b: EvalWithPointVec {
            value: F::zero(),
            point: Vec::new(),
        },
        challenges: Vec::new(),
        responses: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;
    use ark_std::UniformRand;
    use mat::utils::linear;

    #[test]
    fn test_litebullet_creation() {
        let c = BlsFr::from(42u64);
        let length = 8;
        let litebullet = LiteBullet::new(c, length);

        assert_eq!(litebullet.protocol_input.hat_c, c);
        assert_eq!(litebullet.protocol_input.shape_a, (length, 1));
        assert_eq!(litebullet.protocol_input.shape_b, (length, 1));
        assert_eq!(litebullet.protocol_input.shape_c, (1, 1));
        assert!(matches!(litebullet.protocol_input.op, MatOp::InnerProduct));
    }

    #[test]
    fn test_litebullet_set_input() {
        let rng = &mut ark_std::rand::thread_rng();
        let length = 4;
        let c = BlsFr::from(100u64);
        let mut litebullet = LiteBullet::new(c, length);

        let vec_a: Vec<BlsFr> = (0..length).map(|_| BlsFr::rand(rng)).collect();
        let vec_b: Vec<BlsFr> = (0..length).map(|_| BlsFr::rand(rng)).collect();
        litebullet.set_input(vec_a.clone(), vec_b.clone());

        assert_eq!(litebullet.protocol_input.a.data[0], vec_a);
        assert_eq!(litebullet.protocol_input.b.data[0], vec_b);
    }

    #[test]
    fn test_litebullet_reduce_and_verify_core() {
        let rng = &mut ark_std::rand::thread_rng();
        let length = 4;
        let vec_a: Vec<BlsFr> = (0..length).map(|_| BlsFr::rand(rng)).collect();
        let vec_b: Vec<BlsFr> = (0..length).map(|_| BlsFr::rand(rng)).collect();
        let c = linear::inner_product(&vec_a, &vec_b);
        let litebullet = LiteBullet::new(c, length);
        let mut trans = Transcript::new(c);

        let reduction = litebullet.reduce_prover_core(vec_a, vec_b, &mut trans);
        assert!(reduction.ok);

        let log_n = length.ilog2() as usize;
        assert_eq!(reduction.a.point.len(), log_n);
        assert_eq!(reduction.b.point.len(), log_n);
        for i in 0..log_n {
            assert_eq!(
                reduction.a.point[i] * reduction.b.point[i],
                BlsFr::from(1u64)
            );
        }

        let mut verifier_trans = trans.clone();
        verifier_trans.reset_pointer();
        let verifier_reduction = litebullet.verify_as_subprotocol_core(&mut verifier_trans);
        assert!(verifier_reduction.ok);
        assert_eq!(verifier_trans.pointer, verifier_trans.trans_seq.len());
    }

    #[test]
    fn test_litebullet_invalid_length() {
        let c = BlsFr::from(42u64);
        let length = 7;
        let litebullet = LiteBullet::new(c, length);
        let vec_a = vec![BlsFr::from(1u64); length];
        let vec_b = vec![BlsFr::from(1u64); length];
        let mut trans = Transcript::new(c);

        let result = std::panic::catch_unwind(move || {
            litebullet.reduce_prover_core(vec_a, vec_b, &mut trans)
        });
        assert!(result.is_err());
    }
}
