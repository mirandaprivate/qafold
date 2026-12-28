//! Recursive, rate-1/2 QA switching over GF(2^128).
//!
//! At a switch the cubic check leaves w(r) and A(r) for the *same* r.
//! Commit w before sampling the parent. A is the public diagonal committed
//! during setup. Authenticate both along exactly the same column sample at
//! the next level, combine them before the CRT and recurse on just one w.
//! The terminal spectrum is transmitted and its public diagonal is in the VK.
//!
//! This research implementation reuses Castor's round parameter planner.
//! It does not assert a composed soundness theorem for the new recursion.
use crate::commit::{Code, ColumnVerifier, sample_spectra};
use crate::merkle::write_fields;
use crate::poly::{dot, eq_table, evaluate_rows_at_point, evaluate_rows_at_points, fold_row};
use crate::qa_encode::forward_transform;
use crate::sumcheck;
use crate::tensor_kernel::{add_scaled_inverse_kernels, selector_tables, selector_values};
use crate::{
    CastorCommitment as Commitment, CastorError as Error, ChallengeField as F, CommitTimings,
    CommitmentData, CubicMessage, Digest, JohnsonRadiusMode, MainOpening, PcsParams,
    ProximityBudget, Transcript, inverse_kernel,
};
use rand::Rng;
use std::time::{Duration, Instant};

const DOMAIN: &[u8] = b"SwitchFold/Binary-QA/CRT/v1";
const TAIL_LOG: usize = 12;
type Opening = MainOpening<F, F>;
type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub params: PcsParams,
    pub budget: ProximityBudget,
    pub joint_rows: usize,
}

/// Use the actual total number of rows for the tag budget, including the
/// public generator oracle. Each of the two Merkle trees has width 2^r.
pub fn schedule(m: usize, r: usize, bits: usize) -> Result<Vec<Geometry>> {
    if !(2..=8).contains(&r) || !(r + 2..=30).contains(&m) {
        return Err(Error::InvalidParameters(
            "require 2 <= r <= 8 and r + 2 <= m <= 30",
        ));
    }
    let mut ell = m;
    let mut levels = Vec::new();
    loop {
        let log_cols = ell - r;
        let joint_log = r + usize::from(!levels.is_empty());
        let budget = ProximityBudget::derive(
            joint_log,
            log_cols,
            2,
            JohnsonRadiusMode::Endpoint,
            bits,
            None,
        )?;
        let params = PcsParams::new(ell, r, 1, budget.queries(), budget.outer_tags(), 0)?;
        levels.push(Geometry {
            params,
            budget,
            joint_rows: 1 << joint_log,
        });
        if log_cols <= TAIL_LOG {
            break;
        }
        ell = log_cols;
    }
    Ok(levels)
}

struct Level {
    code: Code,
    // Commitment to the previous level's public QA multipliers.
    fixed: Option<CommitmentData<F>>,
}
struct PublicLevel {
    auth: ColumnVerifier,
    fixed_root: Option<Digest>,
}
pub struct BinaryQaFold {
    levels: Vec<Level>,
    key: Digest,
}
pub struct Verifier {
    levels: Vec<PublicLevel>,
    tail_a: Vec<F>,
    key: Digest,
}
#[derive(Default, Clone, Copy)]
pub struct Timings {
    pub row_eval: Duration,
    pub combine_crt: Duration,
    pub switch: Duration,
    pub paths: Duration,
    pub selectors: Duration,
    pub cubic: Duration,
}
#[derive(Clone)]
enum Next {
    Child {
        dynamic: Commitment,
        fixed_tags: Vec<F>,
    },
    Tail(Vec<F>),
}
#[derive(Clone)]
struct Layer {
    evaluations: Vec<F>,
    next: Next,
    columns: Opening,
    fixed: Option<Opening>,
    cubic: Vec<CubicMessage>,
    endpoints: [F; 2],
}
#[derive(Clone)]
pub struct Proof {
    layers: Vec<Layer>,
}
impl Proof {
    /// Like Castor, use fixed-geometry serialization. All vector lengths and
    /// the multiproof shape follow from the VK and transcript.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for l in &self.layers {
            write_fields(&l.evaluations, &mut out);
            match &l.next {
                Next::Child {
                    dynamic,
                    fixed_tags,
                } => {
                    out.extend_from_slice(&dynamic.to_bytes());
                    write_fields(fixed_tags, &mut out);
                }
                Next::Tail(w) => write_fields(w, &mut out),
            }
            l.columns.write_bytes(&mut out);
            if let Some(fixed) = &l.fixed {
                fixed.write_bytes(&mut out);
            }
            for msg in &l.cubic {
                write_fields(&msg.fields(), &mut out);
            }
            write_fields(&l.endpoints, &mut out);
        }
        out
    }
    pub fn depth(&self) -> usize {
        self.layers.len()
    }
}
fn bind_next(tr: &mut Transcript, next: &Next) {
    match next {
        Next::Child {
            dynamic,
            fixed_tags,
        } => {
            tr.absorb(b"child-root", &dynamic.root);
            tr.absorb_fields(b"child-tags", &dynamic.row_tags);
            tr.absorb_fields(b"fixed-tags", fixed_tags);
        }
        Next::Tail(w) => tr.absorb_fields(b"terminal-spectrum", w),
    }
}
fn start(
    tr: &mut Transcript,
    key: &Digest,
    auth: ColumnVerifier,
    cm: &Commitment,
    point: &[F],
    value: F,
) {
    tr.absorb(b"binary-qa-key", key);
    auth.begin::<F>(tr, DOMAIN, cm, point, value);
}
fn weights(tr: &mut Transcript, rows: &[F]) -> Vec<F> {
    tr.absorb_fields(b"joint-row-evaluations", rows);
    tr.fields(b"joint-row-combination", rows.len())
}
fn sampling(tr: &mut Transcript, p: PcsParams, next: &Next) -> Vec<usize> {
    bind_next(tr, next);
    tr.sorted_columns(b"qa-columns", p.num_queries(), p.encoded_cols())
}
fn selector_challenge(tr: &mut Transcript, cols: &Opening, fixed: Option<&Opening>) -> F {
    tr.absorb_main_columns(cols);
    if let Some(opening) = fixed {
        tr.absorb_main_columns(opening);
    }
    tr.field(b"joint-selector")
}
impl BinaryQaFold {
    pub fn setup(m: usize, r: usize, bits: usize, rng: &mut impl Rng) -> Result<(Self, Verifier)> {
        let mut levels: Vec<Level> = Vec::new();
        let mut public = Vec::new();
        let mut h = blake3::Hasher::new();
        h.update(DOMAIN);
        for g in schedule(m, r, bits)? {
            let p = g.params;
            let code = Code::new(p, sample_spectra(p, rng))?;
            let fixed = if let Some(prev) = levels.last() {
                // Only the root and column paths are fixed. Joint tags are
                // computed at the fresh dynamic commitment's points in Open.
                Some(code.commit_full(prev.code.spectra().to_vec())?.1)
            } else {
                None
            };
            let fixed_root = fixed.as_ref().map(CommitmentData::root);
            for x in [
                p.ell(),
                p.log_rows(),
                p.num_queries(),
                p.num_outer_tags(),
                g.joint_rows,
            ] {
                h.update(&(x as u64).to_le_bytes());
            }
            h.update(&code.verifier.code_id);
            if let Some(root) = &fixed_root {
                h.update(root);
            }
            public.push(PublicLevel {
                auth: code.verifier,
                fixed_root,
            });
            levels.push(Level { code, fixed });
        }
        let tail_a = levels.last().unwrap().code.spectra().to_vec();
        let key = *h.finalize().as_bytes();
        Ok((
            Self { levels, key },
            Verifier {
                levels: public,
                tail_a,
                key,
            },
        ))
    }
    pub fn commit(
        &self,
        witness: Vec<F>,
    ) -> Result<(Commitment, CommitmentData<F>, CommitTimings)> {
        self.levels[0].code.commit_with_timings(witness)
    }

    pub fn open(
        &self,
        data: &CommitmentData<F>,
        point: &[F],
        tr: &mut Transcript,
    ) -> Result<(F, Proof, Timings)> {
        self.levels[0].code.check_input(data, point)?;
        let mut timings = Timings::default();
        let mut x = point.to_vec();
        let mut value = F::ZERO;
        let mut carry: Option<CommitmentData<F>> = None;
        let mut layers = Vec::new();
        for (depth, level) in self.levels.iter().enumerate() {
            let auth = level.code.verifier;
            let p = auth.params;
            let rows = p.rows();
            let current = carry.as_ref().unwrap_or(data);
            let (row_point, col_point) = x.split_at(p.log_rows());
            let now = Instant::now();
            let mut evals = evaluate_rows_at_point(&current.witness, rows, col_point);
            if let Some(fixed) = &level.fixed {
                evals.extend(evaluate_rows_at_point(&fixed.witness, rows, col_point));
            } else {
                value = dot(&eq_table(row_point), &evals);
                start(tr, &self.key, auth, &data.commitment(), point, value);
            }
            let rho = weights(tr, &evals);
            timings.row_eval += now.elapsed();
            let now = Instant::now();
            let mut w = fold_row(&current.witness, &rho[..rows]);
            if let Some(fixed) = &level.fixed {
                let z = fold_row(&fixed.witness, &rho[rows..]);
                for (a, b) in w.iter_mut().zip(z) {
                    *a += b;
                }
            }
            forward_transform(&mut w, 1);
            timings.combine_crt += now.elapsed();
            let now = Instant::now();
            let (next, child) = if let Some(child) = self.levels.get(depth + 1) {
                let (dynamic, preimage) = child.code.commit_full(w)?;
                let cv = child.code.verifier;
                let points = cv.outer_tag_points::<F>(&dynamic.root);
                // Joint tags must be bound *before* parent sampling, including
                // the fixed rows. Using the fixed tree's own zetas is incorrect.
                let fixed_tags =
                    evaluate_rows_at_points(level.code.spectra(), cv.params.rows(), &points);
                (
                    Next::Child {
                        dynamic,
                        fixed_tags,
                    },
                    Some(preimage),
                )
            } else {
                (Next::Tail(w), None)
            };
            timings.switch += now.elapsed();
            let now = Instant::now();
            let ids = sampling(tr, p, &next);
            let columns = current.open_columns(&ids);
            let fixed = level.fixed.as_ref().map(|a| a.open_columns(&ids));
            let tau = selector_challenge(tr, &columns, fixed.as_ref());
            timings.paths += now.elapsed();
            let now = Instant::now();
            let zetas = auth.outer_tag_points::<F>(&current.root());
            let (mut selectors, mut scale) = selector_tables(p.log_cols(), 2, &ids, tau);
            let mut points = vec![col_point];
            let mut powers = vec![scale];
            for zeta in &zetas {
                scale *= tau;
                points.push(zeta);
                powers.push(scale);
            }
            add_scaled_inverse_kernels(&mut selectors[0], &points, &powers);
            timings.selectors += now.elapsed();
            let now = Instant::now();
            let spectrum = match &next {
                Next::Child { .. } => &child.as_ref().unwrap().witness,
                Next::Tail(w) => w,
            };
            let proof = sumcheck::prove(spectrum, selectors, level.code.spectra(), tr);
            let endpoints = [proof.endpoints[0], proof.endpoints[1]];
            tr.absorb_fields(b"qa-endpoints", &endpoints);
            x = proof.point;
            layers.push(Layer {
                evaluations: evals,
                next,
                columns,
                fixed,
                cubic: proof.messages,
                endpoints,
            });
            timings.cubic += now.elapsed();
            carry = child;
        }
        Ok((value, Proof { layers }, timings))
    }
}

/// Evaluate the coefficients of the joint opening in order: the two
/// sets of sampled columns, the common evaluation point and every tag.
/// Both trees use the same indices, so tau advances once per pair.
fn column_claim(l: &Layer, cm: &Commitment, fixed_tags: &[F], rho: &[F], tau: F, rows: usize) -> F {
    let mut power = F::ONE;
    let mut total = F::ZERO;
    let mut add = |a: &[F], b: Option<&[F]>| {
        let mut term = dot(&rho[..rows], a);
        if let Some(v) = b {
            term += dot(&rho[rows..], v);
        }
        total += power * term;
        power *= tau;
    };
    for (a, b) in [
        (
            &l.columns.systematic,
            l.fixed.as_ref().map(|op| &op.systematic),
        ),
        (&l.columns.parity, l.fixed.as_ref().map(|op| &op.parity)),
    ] {
        for (j, v) in a.chunks_exact(rows).enumerate() {
            add(v, b.map(|z| &z[j * rows..(j + 1) * rows]));
        }
    }
    add(
        &l.evaluations[..rows],
        l.fixed.as_ref().map(|_| &l.evaluations[rows..]),
    );
    for (j, v) in cm.row_tags.chunks_exact(rows).enumerate() {
        add(
            v,
            l.fixed
                .as_ref()
                .map(|_| &fixed_tags[j * rows..(j + 1) * rows]),
        );
    }
    total
}

impl Verifier {
    /// Only Merkle roots, code identifiers, geometry and one bounded-size
    /// public diagonal are needed. No witness, tall matrix or parent spectra.
    pub fn verify(
        &self,
        cm: &Commitment,
        point: &[F],
        value: F,
        proof: &Proof,
        tr: &mut Transcript,
    ) -> Result<()> {
        use Error::InvalidProof as bad;
        let first = self.levels[0].auth;
        if point.len() != first.params.ell()
            || proof.layers.len() != self.levels.len()
            || cm.row_tags.len() != first.params.rows() * first.params.num_outer_tags()
        {
            return Err(bad("outer shape"));
        }
        start(tr, &self.key, first, cm, point, value);
        let mut current = cm;
        let mut fixed_tags: &[F] = &[];
        let mut expected = &[value][..];
        let mut x = point.to_vec();
        for (depth, (l, pk)) in proof.layers.iter().zip(&self.levels).enumerate() {
            let p = pk.auth.params;
            let rows = p.rows();
            let count = 1 + usize::from(pk.fixed_root.is_some());
            if l.evaluations.len() != count * rows
                || l.cubic.len() != p.log_cols()
                || l.fixed.is_some() != pk.fixed_root.is_some()
                || expected.len() != count
                || x.len() != p.ell()
            {
                return Err(bad("layer shape"));
            }
            let (row_point, col_point) = x.split_at(p.log_rows());
            let eq = eq_table(row_point);
            for (v, y) in l.evaluations.chunks_exact(rows).zip(expected) {
                if dot(&eq, v) != *y {
                    return Err(bad("child claim"));
                }
            }
            match (&l.next, self.levels.get(depth + 1)) {
                (
                    Next::Child {
                        dynamic,
                        fixed_tags,
                    },
                    Some(child),
                ) => {
                    let cp = child.auth.params;
                    let num = cp.num_outer_tags() * cp.rows();
                    if dynamic.row_tags.len() != num || fixed_tags.len() != num {
                        return Err(bad("child tags"));
                    }
                }
                (Next::Tail(w), None) if w.len() == p.cols() => {}
                _ => return Err(bad("switch shape")),
            }
            let rho = weights(tr, &l.evaluations);
            let ids = sampling(tr, p, &l.next);
            pk.auth
                .verify_columns::<F>(&current.root, &ids, &l.columns)?;
            if let (Some(root), Some(opened)) = (&pk.fixed_root, &l.fixed) {
                pk.auth.verify_columns::<F>(root, &ids, opened)?;
            }
            let tau = selector_challenge(tr, &l.columns, l.fixed.as_ref());
            let initial = column_claim(l, current, fixed_tags, &rho, tau, rows);
            let (final_sum, r) = sumcheck::reduce(&l.cubic, initial, tr);
            let (selectors, mut scale) = selector_values(&r, 2, &ids, tau);
            let mut extra = scale * inverse_kernel(col_point, &r);
            for zeta in pk.auth.outer_tag_points::<F>(&current.root) {
                scale *= tau;
                extra += scale * inverse_kernel(&zeta, &r);
            }
            let [w, a] = l.endpoints;
            if final_sum != w * (selectors[0] + selectors[1] * a + extra) {
                return Err(bad("cubic identity"));
            }
            tr.absorb_fields(b"qa-endpoints", &l.endpoints);
            match &l.next {
                Next::Child {
                    dynamic,
                    fixed_tags: tags,
                } => {
                    current = dynamic;
                    fixed_tags = tags;
                    expected = &l.endpoints;
                    x = r;
                }
                Next::Tail(tail) => {
                    let eq = eq_table(&r);
                    if dot(&eq, tail) != w || dot(&eq, &self.tail_a) != a {
                        return Err(bad("terminal spectrum or diagonal"));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BinaryField;
    use rand::{SeedableRng, rngs::StdRng};

    fn case(m: usize, r: usize, depth: usize) {
        let mut rng = StdRng::seed_from_u64(7764);
        let (prover, verifier) = BinaryQaFold::setup(m, r, 100, &mut rng).unwrap();
        let input: Vec<F> = (0..1 << m).map(|_| F::random(&mut rng)).collect();
        let x: Vec<F> = (0..m).map(|_| F::random(&mut rng)).collect();
        // Direct multilinear evaluation with no QA transforms or row folds.
        let y0 = dot(&eq_table(&x), &input);
        let (cm, data, _) = prover.commit(input).unwrap();
        let tr = || Transcript::new(b"binary-qa-tests");
        let (y, p, _) = prover.open(&data, &x, &mut tr()).unwrap();
        assert_eq!(y0, y);
        assert_eq!(p.depth(), depth);
        let ok = |proof: &Proof| verifier.verify(&cm, &x, y, proof, &mut tr()).is_ok();
        assert!(ok(&p));
        assert_eq!(
            prover.open(&data, &x, &mut tr()).unwrap().1.to_bytes(),
            p.to_bytes()
        );
        assert!(verifier.verify(&cm, &x, y + F::ONE, &p, &mut tr()).is_err());
        assert!(verifier.verify(&cm, &x[1..], y, &p, &mut tr()).is_err());
        let mut other = x.clone();
        other[0] += F::ONE;
        assert!(verifier.verify(&cm, &other, y, &p, &mut tr()).is_err());
        assert!(
            verifier
                .verify(&cm, &x, y, &p, &mut Transcript::new(b"other"))
                .is_err()
        );
        let mut bad = cm.clone();
        bad.root[0] ^= 1;
        assert!(verifier.verify(&bad, &x, y, &p, &mut tr()).is_err());
        let reject = |mutate: &dyn Fn(&mut Proof)| {
            let mut bad = p.clone();
            mutate(&mut bad);
            assert!(!ok(&bad));
        };
        reject(&|b| {
            b.layers.pop();
        });
        reject(&|b| {
            if let Next::Tail(t) = &mut b.layers.last_mut().unwrap().next {
                t[0] += F::ONE;
            }
        });
        for j in 0..depth {
            reject(&|b| b.layers[j].endpoints[1] += F::ONE);
            reject(&|b| b.layers[j].cubic[0].leading += F::ONE);
            reject(&|b| b.layers[j].evaluations[0] += F::ONE);
            reject(&|b| b.layers[j].columns.siblings.push([0; 32]));
            if j > 0 {
                reject(&|b| b.layers[j].fixed = None);
                reject(&|b| b.layers[j].fixed.as_mut().unwrap().parity.clear());
                reject(&|b| b.layers[j].fixed.as_mut().unwrap().siblings.push([0; 32]));
                reject(&|b| {
                    if let Next::Child { fixed_tags, .. } = &mut b.layers[j - 1].next {
                        fixed_tags[0] += F::ONE;
                    }
                });
                reject(&|b| {
                    if let Next::Child { dynamic, .. } = &mut b.layers[j - 1].next {
                        dynamic.root[0] ^= 1;
                    }
                });
            }
        }
    }
    #[test]
    fn terminal() {
        case(14, 5, 1);
    }
    #[test]
    fn one_switch() {
        case(18, 4, 2);
    }
    #[test]
    fn two_switches() {
        case(19, 3, 3);
    }
    #[test]
    fn schedule_at_16_gib() {
        let s = schedule(30, 5, 100).unwrap();
        assert_eq!(
            s.iter().map(|l| l.params.log_cols()).collect::<Vec<_>>(),
            vec![25, 20, 15, 10]
        );
        assert_eq!(s[0].params.num_queries(), 262);
        assert_eq!(s[0].params.num_outer_tags(), 35);
        for g in s {
            assert!(
                g.budget.outer_rbr_bits() >= 100.0 && g.budget.distance_failure_bits() >= 100.0
            );
        }
    }
}
