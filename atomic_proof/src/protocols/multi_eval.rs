//! Batched multilinear evaluation reduction.
//!
//! Reduces many evaluation claims about a single committed matrix `W` (viewed
//! column-major as a length-`N = rows·cols` vector, `rows`,`cols` powers of two)
//! to a **single** evaluation `W(pt) = v*` at a transcript-derived point.
//!
//! Each claim is `(row_point_i, col_weight_i, value_i)` and asserts
//! `value_i = ⟨ xi(row_point_i), W · col_weight_i ⟩`, i.e. the `row_point_i`
//! evaluation of the column-combination of `W` by the **explicit** weight vector
//! `col_weight_i` (length `≤ cols`). This exactly captures:
//! - an aggregate opening (`col_weight_i = xi(r)` over the matrix columns), and
//! - a sub-block leaf opening (`col_weight_i = xi(col')` placed at the block's
//!   columns and zero elsewhere).
//!
//! Construction (a thin wrapper over [`LiteBullet`]):
//! - Verifier sends `ρ`; both parties form `w = Σ_i ρ^i · (xi(row_point_i) ⊗
//!   col_weight_i)` (column-major, row inner) and `c = Σ_i ρ^i v_i`, so
//!   `⟨W, w⟩ = c` iff every claim holds (soundness `≤ (k-1)/(|F|-1)` over `ρ`).
//! - One [`LiteBullet`] pass on `⟨W, w⟩ = c` reduces to `W(pt)` (the `a` side,
//!   `pt = challenges_inv`) and `w(pt)` (the `b` side, at `challenges`).
//! - The verifier recomputes `w(pt)` in `O(k · (cols + log rows))` field ops:
//!   splitting `challenges = [col_challenges | row_challenges]`,
//!   `w(pt) = Σ_i ρ^i · ⟨col_weight_i, xi(col_challenges)⟩ ·
//!            xi_ip(row_point_i, row_challenges)`,
//!   and checks it against the prover's folded `w`-value. The surviving
//!   `W(pt) = v*` is the single reduced claim (authenticated against the
//!   commitment downstream).
//!
//! Because the column count is constant in Brakefold's auxiliary matrices, the
//! verifier cost is `O(k · log rows)` up to constants.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
#[cfg(not(feature = "std"))]
use ark_std::vec::Vec;
use ark_std::UniformRand;
use fsproof::helper_trans::{TransElem, Transcript};
use mat::utils::xi;
use rayon::prelude::*;

use crate::atomic_protocol::EvalWithPointVec;
use crate::protocols::litebullet::{FoldableLiteBulletVector, LiteBullet};

/// Maximum first-fold vector materialized by the borrowed-column path.
///
/// Smaller matrices use the faster owned fold after the first round. Larger
/// matrices keep both sides virtual through all column rounds.
const MAX_MATERIALIZED_FIRST_FOLD_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// A single evaluation claim on the committed matrix `W`:
/// `value = ⟨ xi(row_point), W · col_weight ⟩`.
#[derive(Debug, Clone)]
pub struct EvalClaim<F: PrimeField> {
    pub value: F,
    /// Row point, length `log_rows`.
    pub row_point: Vec<F>,
    /// Explicit column-combination weights, length `≤ cols` (`= 1 << log_cols`).
    pub col_weight: Vec<F>,
}

/// An evaluation claim on an aligned row segment of a larger committed
/// matrix. The local matrix has `2^row_point.len()` rows and starts at
/// `row_offset` in the global matrix. Its omitted rows and columns are zero.
#[derive(Debug, Clone)]
pub struct SegmentEvalClaim<F: PrimeField> {
    pub value: F,
    pub row_point: Vec<F>,
    pub row_offset: usize,
    pub col_weight: Vec<F>,
}

/// Result of a [`MultiEval`] reduction: the single surviving evaluation claim
/// `W(reduced.point) = reduced.value`, plus whether every internal check passed.
#[derive(Debug, Clone)]
pub struct MultiEvalReduction<F: PrimeField> {
    pub ok: bool,
    /// The reduced single-point evaluation claim on `W` (point over all
    /// `log_rows + log_cols` variables, column-major with the row bits inner).
    pub reduced: EvalWithPointVec<F>,
}

/// Batched multilinear evaluation reduction over a single committed matrix `W`.
#[derive(Debug, Clone)]
pub struct MultiEval<F: PrimeField> {
    claims: Vec<EvalClaim<F>>,
    log_rows: usize,
    log_cols: usize,
}

/// Batched evaluation reduction over aligned row segments of one global
/// committed matrix. This is the virtual-matrix counterpart of [`MultiEval`]:
/// it never requires the prover to materialize zero padding between segments.
#[derive(Debug, Clone)]
pub struct SegmentedMultiEval<F: PrimeField> {
    claims: Vec<SegmentEvalClaim<F>>,
    log_rows: usize,
    log_cols: usize,
}

struct MultiEvalWeightTerm<F: PrimeField> {
    scale: F,
    col_weights: Vec<F>,
    row_weights: Vec<F>,
    row_offset: usize,
}

struct MultiEvalWeightState<F: PrimeField> {
    rows: usize,
    terms: Vec<MultiEvalWeightTerm<F>>,
}

struct BorrowedColumnFoldState<'a, F: PrimeField> {
    rows: usize,
    columns: Vec<&'a [F]>,
    column_terms: Vec<Vec<(usize, F)>>,
}

impl<'a, F: PrimeField> BorrowedColumnFoldState<'a, F> {
    fn new(columns: &[&'a [F]], rows: usize, padded_cols: usize) -> Self {
        let column_terms = (0..padded_cols)
            .map(|column| {
                if column < columns.len() {
                    vec![(column, F::one())]
                } else {
                    Vec::new()
                }
            })
            .collect();
        Self {
            rows,
            columns: columns.to_vec(),
            column_terms,
        }
    }
}

impl<F: PrimeField> FoldableLiteBulletVector<F> for BorrowedColumnFoldState<'_, F> {
    fn len(&self) -> usize {
        self.rows * self.column_terms.len()
    }

    fn value(&self, index: usize) -> F {
        let column = index / self.rows;
        let row = index % self.rows;
        self.column_terms[column]
            .iter()
            .map(|(source_column, coefficient)| {
                self.columns[*source_column]
                    .get(row)
                    .copied()
                    .unwrap_or_else(F::zero)
                    * *coefficient
            })
            .sum()
    }

    fn fold(&mut self, challenge: F) {
        let half = self.column_terms.len() / 2;
        let right_terms = self.column_terms.split_off(half);
        for (left, right) in self.column_terms.iter_mut().zip(right_terms) {
            left.extend(
                right
                    .into_iter()
                    .map(|(column, coefficient)| (column, coefficient * challenge)),
            );
        }
    }

    fn into_values(self) -> Vec<F> {
        if self.column_terms.len() != 1 {
            panic!("Borrowed matrix columns were not fully folded");
        }
        let terms = &self.column_terms[0];
        (0..self.rows)
            .into_par_iter()
            .map(|row| {
                terms
                    .iter()
                    .map(|(column, coefficient)| {
                        self.columns[*column]
                            .get(row)
                            .copied()
                            .unwrap_or_else(F::zero)
                            * *coefficient
                    })
                    .sum()
            })
            .collect()
    }
}

impl<F: PrimeField> FoldableLiteBulletVector<F> for MultiEvalWeightState<F> {
    fn len(&self) -> usize {
        self.rows
            * self
                .terms
                .first()
                .map(|term| term.col_weights.len())
                .unwrap_or(0)
    }

    fn value(&self, index: usize) -> F {
        let col = index / self.rows;
        let row = index % self.rows;
        self.terms.iter().fold(F::zero(), |acc, term| {
            let local_row = row.checked_sub(term.row_offset);
            let row_weight = local_row
                .and_then(|row| term.row_weights.get(row))
                .copied()
                .unwrap_or_else(F::zero);
            acc + term.scale * (term.col_weights[col] * row_weight)
        })
    }

    fn fold(&mut self, challenge: F) {
        for term in &mut self.terms {
            let half = term.col_weights.len() / 2;
            let (left, right) = term.col_weights.split_at_mut(half);
            for (left, right) in left.iter_mut().zip(right[..half].iter()) {
                *left += *right * challenge;
            }
            term.col_weights.truncate(half);
        }
    }

    fn into_values(self) -> Vec<F> {
        let cols = self
            .terms
            .first()
            .map(|term| term.col_weights.len())
            .unwrap_or(0);
        if cols == 0 || self.terms.iter().any(|term| term.col_weights.len() != cols) {
            panic!("MultiEval weight columns have inconsistent folded lengths");
        }
        let mut values = vec![F::zero(); self.rows * cols];
        for term in self.terms {
            for (col, col_weight) in term.col_weights.iter().enumerate() {
                let scale = term.scale * *col_weight;
                let start = col * self.rows + term.row_offset;
                let end = start + term.row_weights.len();
                for (value, row_weight) in
                    values[start..end].iter_mut().zip(term.row_weights.iter())
                {
                    *value += scale * *row_weight;
                }
            }
        }
        values
    }
}

impl<F> MultiEval<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    /// Create a reduction for a `2^log_rows × 2^log_cols` matrix.
    pub fn new(claims: Vec<EvalClaim<F>>, log_rows: usize, log_cols: usize) -> Self {
        assert!(!claims.is_empty(), "MultiEval: at least one claim required");
        let cols = 1usize << log_cols;
        for claim in &claims {
            assert_eq!(
                claim.row_point.len(),
                log_rows,
                "MultiEval: every row_point must have log_rows coordinates"
            );
            assert!(
                !claim.col_weight.is_empty() && claim.col_weight.len() <= cols,
                "MultiEval: col_weight length must be in 1..=2^log_cols"
            );
        }
        Self {
            claims,
            log_rows,
            log_cols,
        }
    }

    /// Convenience constructor for plain vector evaluations `⟨f, xi(p_i)⟩ = v_i`
    /// (a single column, `log_cols = 0`).
    pub fn new_vector(values: Vec<F>, points: Vec<Vec<F>>, log_n: usize) -> Self {
        assert_eq!(
            values.len(),
            points.len(),
            "MultiEval: number of values and points must match"
        );
        let claims = values
            .into_iter()
            .zip(points)
            .map(|(value, row_point)| EvalClaim {
                value,
                row_point,
                col_weight: vec![F::one()],
            })
            .collect();
        Self::new(claims, log_n, 0)
    }

    fn rows(&self) -> usize {
        1usize << self.log_rows
    }

    fn length(&self) -> usize {
        1usize << (self.log_rows + self.log_cols)
    }

    /// Combined target `c = Σ_i ρ^i v_i` and the powers `[ρ^0, …, ρ^{k-1}]`.
    fn combined_target(&self, rho: F) -> (F, Vec<F>) {
        let mut powers = Vec::with_capacity(self.claims.len());
        let mut power = F::one();
        let mut c = F::zero();
        for claim in &self.claims {
            powers.push(power);
            c += power * claim.value;
            power *= rho;
        }
        (c, powers)
    }

    /// Combined weight `w = Σ_i ρ^i · claim_weight_i`, length `N`.
    fn combined_weight(&self, powers: &[F]) -> Vec<F> {
        let rows = self.rows();
        let mut w = vec![F::zero(); self.length()];
        for (claim, power) in self.claims.iter().zip(powers.iter()) {
            let xi_row = xi::xi_from_challenges(&claim.row_point);
            debug_assert_eq!(xi_row.len(), rows);
            for (col, weight) in claim.col_weight.iter().enumerate() {
                if weight.is_zero() {
                    continue;
                }
                let base = col * rows;
                for (target, xi_value) in w[base..base + rows].iter_mut().zip(xi_row.iter()) {
                    *target += *power * (*weight * *xi_value);
                }
            }
        }
        w
    }

    /// Expected folded `w`-value at `challenges` (the `b`-side point):
    /// `Σ_i ρ^i · ⟨col_weight_i, xi(col_ch)⟩ · xi_ip(row_point_i, row_ch)`,
    /// where `challenges = [col_ch (log_cols) | row_ch (log_rows)]`.
    fn expected_weight_eval(&self, powers: &[F], challenges: &[F]) -> F {
        let (col_challenges, row_challenges) = challenges.split_at(self.log_cols);
        let xi_col = xi::xi_from_challenges(col_challenges);
        self.claims
            .iter()
            .zip(powers.iter())
            .fold(F::zero(), |acc, (claim, power)| {
                let col_eval = claim
                    .col_weight
                    .iter()
                    .zip(xi_col.iter())
                    .fold(F::zero(), |sum, (weight, xi_value)| {
                        sum + *weight * *xi_value
                    });
                acc + *power
                    * col_eval
                    * xi::xi_ip_from_challenges(&claim.row_point, row_challenges)
            })
    }

    /// Prover: `f` is the full column-major length-`N` vector of `W`.
    pub fn reduce_prover(&self, f: Vec<F>, trans: &mut Transcript<F>) -> MultiEvalReduction<F> {
        let n = self.length();
        assert_eq!(
            f.len(),
            n,
            "MultiEval: f length must be 2^(log_rows+log_cols)"
        );
        let rho = trans.gen_challenge();
        let (c, powers) = self.combined_target(rho);
        let w = self.combined_weight(&powers);

        let mut litebullet = LiteBullet::new(c, n);
        litebullet.set_input(f, w);
        let reduction = litebullet.reduce_prover(trans);

        let expected = self.expected_weight_eval(&powers, &reduction.b.point);
        let ok = reduction.ok && reduction.b.value == expected;
        MultiEvalReduction {
            ok,
            reduced: reduction.a,
        }
    }

    /// Prover path for a column-major matrix whose real columns are borrowed
    /// and whose omitted suffix columns are logically zero. It produces the
    /// same transcript as [`Self::reduce_prover`] without materializing the
    /// full padded matrix vector.
    pub fn reduce_prover_with_borrowed_columns(
        &self,
        columns: &[&[F]],
        trans: &mut Transcript<F>,
    ) -> MultiEvalReduction<F> {
        let rows = self.rows();
        let cols = 1usize << self.log_cols;
        assert!(
            columns.len() <= cols && columns.iter().all(|column| column.len() <= rows),
            "MultiEval: borrowed columns do not match the padded matrix shape"
        );
        let rho = trans.gen_challenge();
        let (c, powers) = self.combined_target(rho);
        let terms = self
            .claims
            .iter()
            .zip(powers.iter())
            .map(|(claim, power)| {
                let mut col_weights = claim.col_weight.clone();
                col_weights.resize(cols, F::zero());
                MultiEvalWeightTerm {
                    scale: *power,
                    col_weights,
                    row_weights: xi::xi_from_challenges(&claim.row_point),
                    row_offset: 0,
                }
            })
            .collect::<Vec<_>>();
        let weight_state = MultiEvalWeightState { rows, terms };
        let litebullet = LiteBullet::new(c, self.length());
        let first_fold_bytes = (self.length() / 2)
            .checked_mul(core::mem::size_of::<F>())
            .unwrap_or(usize::MAX);
        let reduction = if first_fold_bytes <= MAX_MATERIALIZED_FIRST_FOLD_BYTES {
            litebullet.reduce_prover_with_foldable_b(
                columns,
                rows,
                self.log_cols,
                weight_state,
                trans,
            )
        } else {
            let matrix_state = BorrowedColumnFoldState::new(columns, rows, cols);
            litebullet.reduce_prover_with_foldable_a_and_b(
                matrix_state,
                weight_state,
                self.log_cols,
                trans,
            )
        };

        let expected = self.expected_weight_eval(&powers, &reduction.b.point);
        let ok = reduction.ok && reduction.b.value == expected;
        MultiEvalReduction {
            ok,
            reduced: reduction.a,
        }
    }

    /// Verifier: replays the transcript, does `O(k · (cols + log rows))` work.
    pub fn verify_as_subprotocol(&self, trans: &mut Transcript<F>) -> MultiEvalReduction<F> {
        let n = self.length();
        // The prover recorded `rho` via `gen_challenge`; the verifier reads it
        // back at the current pointer (matching the LiteBullet/Concat pattern).
        let Some(TransElem::Challenge(rho)) = trans.trans_seq.get(trans.pointer) else {
            return MultiEvalReduction {
                ok: false,
                reduced: EvalWithPointVec { value: F::zero(), point: Vec::new() },
            };
        };
        let rho = *rho;
        trans.pointer += 1;
        let (c, powers) = self.combined_target(rho);

        let litebullet = LiteBullet::new(c, n);
        let reduction = litebullet.verify_as_subprotocol(trans);

        let expected = self.expected_weight_eval(&powers, &reduction.b.point);
        let ok = reduction.ok && reduction.b.value == expected;
        MultiEvalReduction {
            ok,
            reduced: reduction.a,
        }
    }
}

impl<F> SegmentedMultiEval<F>
where
    F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize,
{
    pub fn new(claims: Vec<SegmentEvalClaim<F>>, log_rows: usize, log_cols: usize) -> Self {
        assert!(
            !claims.is_empty(),
            "SegmentedMultiEval: at least one claim required"
        );
        let rows = 1usize << log_rows;
        let cols = 1usize << log_cols;
        for claim in &claims {
            let segment_rows = 1usize << claim.row_point.len();
            assert!(
                claim.row_offset % segment_rows == 0 && claim.row_offset + segment_rows <= rows,
                "SegmentedMultiEval: row segment must be aligned and in range"
            );
            assert!(
                !claim.col_weight.is_empty() && claim.col_weight.len() <= cols,
                "SegmentedMultiEval: col_weight length must be in 1..=2^log_cols"
            );
        }
        Self {
            claims,
            log_rows,
            log_cols,
        }
    }

    fn rows(&self) -> usize {
        1usize << self.log_rows
    }

    fn length(&self) -> usize {
        1usize << (self.log_rows + self.log_cols)
    }

    fn combined_target(&self, rho: F) -> (F, Vec<F>) {
        let mut powers = Vec::with_capacity(self.claims.len());
        let mut power = F::one();
        let mut target = F::zero();
        for claim in &self.claims {
            powers.push(power);
            target += power * claim.value;
            power *= rho;
        }
        (target, powers)
    }

    fn weight_state(&self, powers: &[F]) -> MultiEvalWeightState<F> {
        let cols = 1usize << self.log_cols;
        let terms = self
            .claims
            .iter()
            .zip(powers.iter())
            .map(|(claim, power)| {
                let mut col_weights = claim.col_weight.clone();
                col_weights.resize(cols, F::zero());
                MultiEvalWeightTerm {
                    scale: *power,
                    col_weights,
                    row_weights: xi::xi_from_challenges(&claim.row_point),
                    row_offset: claim.row_offset,
                }
            })
            .collect();
        MultiEvalWeightState {
            rows: self.rows(),
            terms,
        }
    }

    fn expected_weight_eval(&self, powers: &[F], challenges: &[F]) -> F {
        let (col_challenges, row_challenges) = challenges.split_at(self.log_cols);
        let xi_col = xi::xi_from_challenges(col_challenges);
        self.claims
            .iter()
            .zip(powers.iter())
            .fold(F::zero(), |acc, (claim, power)| {
                let col_eval = claim
                    .col_weight
                    .iter()
                    .zip(xi_col.iter())
                    .fold(F::zero(), |sum, (weight, xi_value)| {
                        sum + *weight * *xi_value
                    });
                acc + *power
                    * col_eval
                    * aligned_segment_xi_ip(row_challenges, claim.row_offset, &claim.row_point)
            })
    }

    /// Prove against a virtual column-major matrix. `value(index)` returns the
    /// global matrix cell at flattened column-major `index`.
    pub fn reduce_prover_with_value_fn<A>(
        &self,
        value: A,
        trans: &mut Transcript<F>,
    ) -> MultiEvalReduction<F>
    where
        A: Fn(usize) -> F + Sync,
    {
        assert!(
            self.log_cols > 0,
            "SegmentedMultiEval: generated matrix path requires at least two columns"
        );
        let rho = trans.gen_challenge();
        let (target, powers) = self.combined_target(rho);
        let weight_state = self.weight_state(&powers);
        let litebullet = LiteBullet::new(target, self.length());
        let reduction = litebullet.reduce_prover_with_generated_a_and_foldable_b(
            value,
            self.log_cols,
            weight_state,
            trans,
        );
        let expected = self.expected_weight_eval(&powers, &reduction.b.point);
        MultiEvalReduction {
            ok: reduction.ok && reduction.b.value == expected,
            reduced: reduction.a,
        }
    }

    pub fn verify_as_subprotocol(&self, trans: &mut Transcript<F>) -> MultiEvalReduction<F> {
        let Some(TransElem::Challenge(rho)) = trans.trans_seq.get(trans.pointer) else {
            return MultiEvalReduction {
                ok: false,
                reduced: EvalWithPointVec { value: F::zero(), point: Vec::new() },
            };
        };
        let rho = *rho;
        trans.pointer += 1;
        let (target, powers) = self.combined_target(rho);
        let litebullet = LiteBullet::new(target, self.length());
        let reduction = litebullet.verify_as_subprotocol(trans);
        let expected = self.expected_weight_eval(&powers, &reduction.b.point);
        MultiEvalReduction {
            ok: reduction.ok && reduction.b.value == expected,
            reduced: reduction.a,
        }
    }
}

fn aligned_segment_xi_ip<F: PrimeField>(full_point: &[F], offset: usize, segment_point: &[F]) -> F {
    let segment_rows = 1usize << segment_point.len();
    debug_assert_eq!(offset % segment_rows, 0);
    debug_assert!(segment_point.len() <= full_point.len());
    let fixed_len = full_point.len() - segment_point.len();
    let mut fixed = F::one();
    for bit in segment_point.len()..full_point.len() {
        if (offset >> bit) & 1 == 1 {
            fixed *= full_point[full_point.len() - bit - 1];
        }
    }
    fixed * xi::xi_ip_from_challenges(&full_point[fixed_len..], segment_point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;
    use ark_std::rand::Rng;
    use ark_std::UniformRand;
    use fsproof::helper_trans::TransElem;
    use mat::utils::linear;

    fn eval_vec_at(f: &[BlsFr], point: &[BlsFr]) -> BlsFr {
        let weights = xi::xi_from_challenges(point);
        linear::inner_product_slice(f, &weights)
    }

    /// Column-major `W` (rows × cols) stored as `data[col][row]`.
    fn flatten_col_major(data: &[Vec<BlsFr>], rows: usize) -> Vec<BlsFr> {
        let mut f = Vec::with_capacity(data.len() * rows);
        for col in data {
            assert_eq!(col.len(), rows);
            f.extend_from_slice(col);
        }
        f
    }

    /// `⟨ xi(row_point), W · col_weight ⟩` computed directly.
    fn matrix_claim_value(data: &[Vec<BlsFr>], row_point: &[BlsFr], col_weight: &[BlsFr]) -> BlsFr {
        let xi_row = xi::xi_from_challenges(row_point);
        let mut acc = BlsFr::from(0u64);
        for (col_idx, weight) in col_weight.iter().enumerate() {
            let column = &data[col_idx];
            let col_eval = linear::inner_product_slice(column, &xi_row);
            acc += *weight * col_eval;
        }
        acc
    }

    fn random_points<R: Rng>(rng: &mut R, k: usize, log_n: usize) -> Vec<Vec<BlsFr>> {
        (0..k)
            .map(|_| (0..log_n).map(|_| BlsFr::rand(rng)).collect())
            .collect()
    }

    fn assert_same_transcript(left: &Transcript<BlsFr>, right: &Transcript<BlsFr>) {
        assert_eq!(left.trans_seq.len(), right.trans_seq.len());
        for (left, right) in left.trans_seq.iter().zip(right.trans_seq.iter()) {
            match (left, right) {
                (TransElem::Challenge(left), TransElem::Challenge(right))
                | (TransElem::Response(left), TransElem::Response(right)) => {
                    assert_eq!(left, right)
                }
                _ => panic!("transcript entry kinds differ"),
            }
        }
    }

    #[test]
    fn batch_challenge_rejects_response_tag_and_truncation() {
        let data = vec![BlsFr::from(2u64), BlsFr::from(3u64)];
        let point = vec![BlsFr::from(4u64)];
        let value = eval_vec_at(&data, &point);
        let protocol = MultiEval::new_vector(vec![value], vec![point], 1);
        let mut transcript = Transcript::new(BlsFr::from(9u64));
        assert!(protocol.reduce_prover(data, &mut transcript).ok);
        let challenge = match transcript.trans_seq[1] {
            TransElem::Challenge(value) => value,
            _ => panic!("expected batching challenge"),
        };
        transcript.trans_seq[1] = TransElem::Response(challenge);
        transcript.reset_pointer();
        assert!(!protocol.verify_as_subprotocol(&mut transcript).ok);
        transcript.trans_seq.truncate(1);
        transcript.reset_pointer();
        assert!(!protocol.verify_as_subprotocol(&mut transcript).ok);
    }

    #[test]
    fn vector_case_reduces_multiple_evaluations() {
        let rng = &mut ark_std::test_rng();
        let log_n = 5;
        let n = 1usize << log_n;
        let k = 4;

        let f: Vec<BlsFr> = (0..n).map(|_| BlsFr::rand(rng)).collect();
        let points = random_points(rng, k, log_n);
        let values: Vec<BlsFr> = points.iter().map(|p| eval_vec_at(&f, p)).collect();

        let protocol = MultiEval::new_vector(values, points, log_n);
        let mut trans = Transcript::new(BlsFr::from(7u64));
        let prover = protocol.reduce_prover(f.clone(), &mut trans);
        assert!(prover.ok);
        assert_eq!(prover.reduced.point.len(), log_n);
        assert_eq!(eval_vec_at(&f, &prover.reduced.point), prover.reduced.value);

        let mut vtrans = trans.clone();
        vtrans.reset_pointer();
        let verifier = protocol.verify_as_subprotocol(&mut vtrans);
        assert!(verifier.ok);
        assert_eq!(verifier.reduced.value, prover.reduced.value);
        assert_eq!(vtrans.pointer, vtrans.trans_seq.len());
    }

    #[test]
    fn matrix_case_mixes_aggregate_and_subblock_weights() {
        let rng = &mut ark_std::test_rng();
        let log_rows = 4;
        let log_cols = 3;
        let rows = 1usize << log_rows;
        let cols = 1usize << log_cols;
        let real_cols = 5usize;

        // W as data[col][row], with omitted suffix columns logically zero.
        let data: Vec<Vec<BlsFr>> = (0..real_cols)
            .map(|_| (0..rows).map(|_| BlsFr::rand(rng)).collect())
            .collect();
        let mut f = flatten_col_major(&data, rows);
        f.resize(rows * cols, BlsFr::from(0u64));

        // Mix of claims with different row points and arbitrary (unaligned,
        // non-tensor) explicit column weights of different lengths.
        let mut claims = Vec::new();
        for len in [real_cols, 3usize, 5usize, 1usize] {
            let row_point: Vec<BlsFr> = (0..log_rows).map(|_| BlsFr::rand(rng)).collect();
            let col_weight: Vec<BlsFr> = (0..len).map(|_| BlsFr::rand(rng)).collect();
            let value = matrix_claim_value(&data, &row_point, &col_weight);
            claims.push(EvalClaim {
                value,
                row_point,
                col_weight,
            });
        }

        let protocol = MultiEval::new(claims, log_rows, log_cols);
        let mut trans = Transcript::new(BlsFr::from(11u64));
        let prover = protocol.reduce_prover(f.clone(), &mut trans);
        assert!(prover.ok, "honest matrix-case reduction must be consistent");

        let columns = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut borrowed_trans = Transcript::new(BlsFr::from(11u64));
        let borrowed = protocol.reduce_prover_with_borrowed_columns(&columns, &mut borrowed_trans);
        assert!(borrowed.ok);
        assert_eq!(borrowed.reduced.value, prover.reduced.value);
        assert_eq!(borrowed.reduced.point, prover.reduced.point);
        assert_same_transcript(&trans, &borrowed_trans);

        // Reduced claim is a genuine evaluation of the flat W.
        assert_eq!(prover.reduced.point.len(), log_rows + log_cols);
        assert_eq!(eval_vec_at(&f, &prover.reduced.point), prover.reduced.value);

        let mut vtrans = trans.clone();
        vtrans.reset_pointer();
        let verifier = protocol.verify_as_subprotocol(&mut vtrans);
        assert!(verifier.ok, "verifier must accept honest matrix transcript");
        assert_eq!(verifier.reduced.value, prover.reduced.value);
        assert_eq!(verifier.reduced.point, prover.reduced.point);
        assert_eq!(vtrans.pointer, vtrans.trans_seq.len());
    }

    #[test]
    fn borrowed_columns_treat_short_suffixes_as_implicit_zero() {
        let rng = &mut ark_std::test_rng();
        let log_rows = 4usize;
        let log_cols = 2usize;
        let rows = 1usize << log_rows;
        let cols = 1usize << log_cols;
        let data = [rows, 11usize, 4usize]
            .into_iter()
            .map(|len| (0..len).map(|_| BlsFr::rand(rng)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let row_point = (0..log_rows).map(|_| BlsFr::rand(rng)).collect::<Vec<_>>();
        let col_weight = (0..data.len())
            .map(|_| BlsFr::rand(rng))
            .collect::<Vec<_>>();
        let row_weights = xi::xi_from_challenges(&row_point);
        let value = data
            .iter()
            .zip(col_weight.iter())
            .map(|(column, weight)| {
                *weight
                    * column
                        .iter()
                        .zip(row_weights.iter())
                        .map(|(entry, row_weight)| *entry * row_weight)
                        .sum::<BlsFr>()
            })
            .sum();
        let protocol = MultiEval::new(
            vec![EvalClaim {
                value,
                row_point,
                col_weight,
            }],
            log_rows,
            log_cols,
        );

        let mut explicit_columns = data.clone();
        for column in &mut explicit_columns {
            column.resize(rows, BlsFr::from(0u64));
        }
        explicit_columns.resize_with(cols, || vec![BlsFr::from(0u64); rows]);
        let explicit = flatten_col_major(&explicit_columns, rows);
        let mut explicit_transcript = Transcript::new(BlsFr::from(19u64));
        let explicit_reduction = protocol.reduce_prover(explicit, &mut explicit_transcript);

        let columns = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut implicit_transcript = Transcript::new(BlsFr::from(19u64));
        let implicit_reduction =
            protocol.reduce_prover_with_borrowed_columns(&columns, &mut implicit_transcript);

        assert!(explicit_reduction.ok);
        assert!(implicit_reduction.ok);
        assert_eq!(
            explicit_reduction.reduced.value,
            implicit_reduction.reduced.value
        );
        assert_eq!(
            explicit_reduction.reduced.point,
            implicit_reduction.reduced.point
        );
        assert_same_transcript(&explicit_transcript, &implicit_transcript);
    }

    #[test]
    fn segmented_case_matches_explicit_zero_padded_matrix() {
        let rng = &mut ark_std::test_rng();
        let log_rows = 4;
        let log_cols = 2;
        let rows = 1usize << log_rows;
        let cols = 1usize << log_cols;
        let data: Vec<Vec<BlsFr>> = (0..cols)
            .map(|_| (0..rows).map(|_| BlsFr::rand(rng)).collect())
            .collect();
        let flat = flatten_col_major(&data, rows);

        let mut claims = Vec::new();
        for (row_offset, segment_log) in [(0usize, 2usize), (8usize, 3usize)] {
            let row_point = (0..segment_log)
                .map(|_| BlsFr::rand(rng))
                .collect::<Vec<_>>();
            let col_weight = (0..cols).map(|_| BlsFr::rand(rng)).collect::<Vec<_>>();
            let segment_data = data
                .iter()
                .map(|column| column[row_offset..row_offset + (1 << segment_log)].to_vec())
                .collect::<Vec<_>>();
            claims.push(SegmentEvalClaim {
                value: matrix_claim_value(&segment_data, &row_point, &col_weight),
                row_point,
                row_offset,
                col_weight,
            });
        }

        let protocol = SegmentedMultiEval::new(claims, log_rows, log_cols);
        let mut trans = Transcript::new(BlsFr::from(13u64));
        let prover = protocol.reduce_prover_with_value_fn(|index| flat[index], &mut trans);
        assert!(prover.ok);
        assert_eq!(
            eval_vec_at(&flat, &prover.reduced.point),
            prover.reduced.value
        );

        let mut verifier_transcript = trans.clone();
        verifier_transcript.reset_pointer();
        let verifier = protocol.verify_as_subprotocol(&mut verifier_transcript);
        assert!(verifier.ok);
        assert_eq!(verifier.reduced.value, prover.reduced.value);
        assert_eq!(verifier.reduced.point, prover.reduced.point);
        assert_eq!(
            verifier_transcript.pointer,
            verifier_transcript.trans_seq.len()
        );
    }

    #[test]
    fn rejects_a_tampered_claimed_value() {
        let rng = &mut ark_std::test_rng();
        let log_rows = 3;
        let log_cols = 2;
        let rows = 1usize << log_rows;
        let cols = 1usize << log_cols;

        let data: Vec<Vec<BlsFr>> = (0..cols)
            .map(|_| (0..rows).map(|_| BlsFr::rand(rng)).collect())
            .collect();
        let f = flatten_col_major(&data, rows);

        let mut claims = Vec::new();
        for _ in 0..3 {
            let row_point: Vec<BlsFr> = (0..log_rows).map(|_| BlsFr::rand(rng)).collect();
            let col_weight: Vec<BlsFr> = (0..cols).map(|_| BlsFr::rand(rng)).collect();
            let value = matrix_claim_value(&data, &row_point, &col_weight);
            claims.push(EvalClaim {
                value,
                row_point,
                col_weight,
            });
        }
        // Corrupt one claimed value.
        claims[1].value += BlsFr::from(1u64);

        let protocol = MultiEval::new(claims, log_rows, log_cols);
        let mut trans = Transcript::new(BlsFr::from(9u64));
        let prover = protocol.reduce_prover(f.clone(), &mut trans);
        assert!(!prover.ok, "tampered value must break the reduction");

        let mut vtrans = trans.clone();
        vtrans.reset_pointer();
        let verifier = protocol.verify_as_subprotocol(&mut vtrans);
        assert!(!verifier.ok, "verifier must reject a tampered value");
    }
}
