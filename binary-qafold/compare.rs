//! Paired comparison on identical witnesses, queries, commitments and outer code.
use castor::{
    BinaryField, CastorCommitment, CastorPcs, CastorSecurityBudget, ChallengeField as F,
    CommitTimings, RsBeepConfig, Transcript,
    binary_qafold::{BinaryQaFold, schedule},
};
use clap::Parser;
use rand::{SeedableRng, rngs::StdRng};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 22)]
    m: usize,
    #[arg(long, default_value_t = 5)]
    r: usize,
    #[arg(long, default_value_t = 6)]
    threads: usize,
    #[arg(long, default_value_t = 4)]
    pairs: usize,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long, default_value_t = 20261119)]
    seed: u64,
    #[arg(long, hide = true)]
    bench: bool,
}
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
struct Sample {
    name: &'static str,
    commit: f64,
    open: f64,
    verify: f64,
    cm: CastorCommitment,
    y: F,
    proof: Vec<u8>,
    ct: CommitTimings,
    phases: [f64; 7],
}
impl Sample {
    fn print(&self, i: usize, position: usize, a: &Args, warmup: bool) {
        let hash = blake3::hash(&self.proof).to_hex();
        let root = blake3::Hash::from_bytes(self.cm.root).to_hex();
        let cm_hash = blake3::hash(&self.cm.to_bytes()).to_hex();
        let value = blake3::hash(F::as_bytes(&[self.y])).to_hex();
        let n = self.proof.len();
        let c = self.cm.size_bytes();
        let phases = self.phases.map(|p| format!("{p:.9}")).join(",");
        println!(
            "trial,{},{},{},{},{},{i},{position},{},{:.9},{:.9},{:.9},{:.9},{n},{c},{},{:.9},{:.9},{phases},{root},{cm_hash},{value},{hash},true",
            self.name,
            a.m,
            a.r,
            a.threads,
            a.seed,
            u8::from(warmup),
            self.commit,
            self.open,
            self.commit + self.open,
            self.verify * 1e3,
            n + c,
            self.ct.encode_and_merkle.as_secs_f64(),
            self.ct.outer_tags.as_secs_f64()
        );
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    if !(14..=30).contains(&a.m)
        || a.pairs == 0
        || a.threads == 0
        || a.warmup.checked_add(a.pairs).is_none()
    {
        return Err("check m (14..30), pairs and threads".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads)
        .build_global()?;
    assert_eq!(rayon::current_num_threads(), a.threads);
    let levels = schedule(a.m, a.r, 100)?;
    let p = levels[0].params;
    let mut config = RsBeepConfig {
        log_blowup: 3,
        log_interleave: 3,
        max_final_log_size: 7,
        prelock_points: 2,
        step_tags: 5,
        queries: 1,
        cap_log: 0,
    };
    config.queries = config.derive_queries(p.log_cols(), p.log_inv_rate(), 100)?;
    let budget = CastorSecurityBudget::compute(p, levels[0].budget, config)?;
    if budget.setup_bits < 100. || budget.rbr_bits < 100. {
        return Err("Castor target not met".into());
    }
    eprintln!(
        "F4Poly128 N=2^{} bytes={} threads={} seed={} Castor RS-BEEP queries={} stages={} rbr={:.3}",
        a.m,
        p.num_values() * 16,
        a.threads,
        a.seed,
        config.queries,
        budget.inner.stages.len(),
        budget.rbr_bits
    );
    for (i, l) in levels.iter().enumerate() {
        eprintln!(
            "QA {i} log_K={} joint_rows={} delta={:.9} distance={} queries={} tags={} setup_bits={:.5} outer_rbr={:.4}",
            l.params.log_cols(),
            l.joint_rows,
            l.budget.distance(),
            l.budget.abs_distance(),
            l.params.num_queries(),
            l.params.num_outer_tags(),
            l.budget.distance_failure_bits(),
            l.budget.outer_rbr_bits()
        );
    }
    let mut rng = StdRng::seed_from_u64(a.seed);
    let input: Vec<F> = (0..p.num_values()).map(|_| F::random(&mut rng)).collect();
    let point: Vec<F> = (0..a.m).map(|_| F::random(&mut rng)).collect();
    let start = Instant::now();
    let castor = CastorPcs::setup(p, config, &mut StdRng::seed_from_u64(a.seed ^ 1))?;
    let cv = castor.verifier();
    let castor_setup = start.elapsed();
    let start = Instant::now();
    let (binary, bv) = BinaryQaFold::setup(a.m, a.r, 100, &mut StdRng::seed_from_u64(a.seed ^ 1))?;
    eprintln!(
        "setup_s castor={:.6} binary_qa={:.6}",
        castor_setup.as_secs_f64(),
        start.elapsed().as_secs_f64()
    );
    let transcript = || Transcript::new(b"castor/benchmark");
    let run = |is_binary: bool| -> Result<Sample> {
        let witness = input.clone();
        let t = Instant::now();
        let (cm, data, ct) = if is_binary {
            binary.commit(witness)?
        } else {
            castor.commit_with_timings(witness)?
        };
        let commit = t.elapsed().as_secs_f64();
        let t = Instant::now();
        if is_binary {
            let (y, proof, timing) = binary.open(&data, &point, &mut transcript())?;
            let open = t.elapsed().as_secs_f64();
            let t = Instant::now();
            bv.verify(&cm, &point, y, &proof, &mut transcript())?;
            let verify = t.elapsed().as_secs_f64();
            let phases = [
                timing.row_eval,
                timing.combine_crt,
                timing.switch,
                timing.paths,
                timing.selectors,
                timing.cubic,
                std::time::Duration::ZERO,
            ]
            .map(|t| t.as_secs_f64());
            Ok(Sample {
                name: "Binary-QAFold",
                commit,
                open,
                verify,
                cm,
                y,
                proof: proof.to_bytes(),
                ct,
                phases,
            })
        } else {
            let (y, proof, timing) = castor.eval(&data, &point, &mut transcript())?;
            let open = t.elapsed().as_secs_f64();
            let t = Instant::now();
            cv.verify(&cm, &point, y, &proof, &mut transcript())?;
            let verify = t.elapsed().as_secs_f64();
            let phases = [
                timing.row_evaluations,
                timing.row_combinations,
                timing.spectrum_commit + timing.inner_prelocks,
                timing.main_opening,
                timing.selectors,
                timing.sumcheck,
                timing.inner_opening,
            ]
            .map(|t| t.as_secs_f64());
            let bytes = proof.to_bytes();
            assert_eq!(bytes.len(), proof.size().total_bytes());
            Ok(Sample {
                name: "Castor",
                commit,
                open,
                verify,
                cm,
                y,
                proof: bytes,
                ct,
                phases,
            })
        }
    };
    println!(
        "kind,scheme,m,r,threads,seed,pair,position,warmup,commit_s,open_s,prover_s,verify_ms,opening_bytes,commitment_bytes,full_bytes,encode_merkle_s,outer_tags_s,row_eval_s,combine_crt_s,switch_s,paths_s,selectors_s,cubic_s,rs_inner_s,root,commitment_digest,value_digest,proof_digest,accepted"
    );
    for i in 0..a.warmup + a.pairs {
        let warm = i < a.warmup;
        let n = if warm { i + 1 } else { i + 1 - a.warmup };
        let binary_first = n % 2 == 0;
        let a0 = run(binary_first)?;
        let a1 = run(!binary_first)?;
        if a0.cm != a1.cm || a0.y != a1.y {
            return Err("top commitment or MLE mismatch".into());
        }
        a0.print(n, 1, &a, warm);
        a1.print(n, 2, &a, warm);
    }
    Ok(())
}
