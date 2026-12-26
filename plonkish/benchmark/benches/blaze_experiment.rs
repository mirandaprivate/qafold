use zktools::util::binary_extension_fields::B128;
use zktools::util::blaze_transcript::BlazeBlake2sTranscript;
use zktools::util::transcript::{
    Blake2sTranscript, InMemoryTranscript, TranscriptRead, TranscriptWrite,
};
use itertools::Itertools;
use rayon::prelude::*;
use rand::rngs::OsRng;
use zktools::{
    pcs::multilinear::blaze::{
        self, setup as blaze_setup, trim as blaze_trim, BlazeCommitment,
        CommitmentChunk as BlazeCommitmentChunk,
    },
    util::{
        arithmetic::Field,
        avx_int_types::{u64::Blazeu64, BlazeField},
        hash::{Blake2s, Hash},
    },
};

use std::{
    env::{args, var},
    fmt::Display,
    fs::{create_dir, File, OpenOptions},
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

const OUTPUT_DIR: &str = "./bench_data/pcs";
const DEFAULT_LOG_MIN_SIZE: usize = 20;
const DEFAULT_LOG_STEP: usize = 2;
const DEFAULT_BLAZE_LOG_ROWS: usize = 5;
const VERIFIER_SAMPLE_SIZE: usize = 20;

fn main() {
    let (systems, log_min_size, log_max_size, log_step, blaze_log_rows) = parse_args();
    create_output(&systems);
    println!(
        "RAYON_NUM_THREADS: {}",
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string())
    );
    println!(
        "Running Blaze experiment sweep from 2^{log_min_size} to 2^{log_max_size} step {log_step}"
    );
    println!(
        "bench_sweep pcs=blaze log_min_size={log_min_size} log_max_size={log_max_size} log_step={log_step} log_rows={blaze_log_rows}"
    );
    for log_size in (log_min_size..=log_max_size).step_by(log_step) {
        assert!(
            log_size >= blaze_log_rows,
            "log_size must be at least log_rows"
        );
        print_run_separator(log_size);
        let log_per_row = log_size - blaze_log_rows;
        systems
            .iter()
            .for_each(|system| system.bench(log_per_row, blaze_log_rows));
    }
}

fn average_duration(samples: &[Duration]) -> Duration {
    let window = if samples.len() > 2 {
        &samples[2..]
    } else {
        samples
    };
    let sum = window.iter().copied().sum::<Duration>();
    sum / window.len().max(1) as u32
}

fn average_all_duration(samples: &[Duration]) -> Duration {
    let sum = samples.iter().copied().sum::<Duration>();
    sum / samples.len().max(1) as u32
}

fn print_bench_summary(
    pcs: System,
    log_size: usize,
    proof_size_bytes: usize,
    commit: Duration,
    open: Duration,
    verify: Duration,
) {
    println!("*************************************************************************");
    println!("========Blaze Experiment Results=========================================");
    println!("PCS: {pcs}");
    println!("Witness size: 2^{log_size}");
    println!("Total commit time: {:.6} s", commit.as_secs_f64());
    println!("Total open time: {:.6} s", open.as_secs_f64());
    println!(
        "Total proof size: {} B ({:.6} KB)",
        proof_size_bytes,
        proof_size_bytes as f64 / 1024.0
    );
    println!("Verifier samples: {VERIFIER_SAMPLE_SIZE}");
    println!("Total verifier time: {:.6} s", verify.as_secs_f64());
    println!("========End Blaze Experiment Results=====================================");
    println!("*************************************************************************");
}

fn bench_blaze<F, H, T1, T2>(log_per_row: usize, pcs: System, log_rows: usize, queries: usize)
where
    F: BlazeField,
    H: Hash,
    T1: TranscriptRead<BlazeCommitmentChunk<H>, B128>
        + TranscriptWrite<BlazeCommitmentChunk<H>, B128>
        + InMemoryTranscript<Param = ()>,
    T2: TranscriptRead<BlazeCommitmentChunk<H>, F>
        + TranscriptWrite<BlazeCommitmentChunk<H>, F>
        + InMemoryTranscript<Param = ()>,
{
    let mut b128_transcript = T1::new(());
    let mut blaze_transcript = T2::new(());

    let mut rng = OsRng;
    let log_size = log_per_row + log_rows;
    let num_rows = 1 << log_rows;
    let poly_size = 1 << log_per_row;
    let param = blaze_setup::<H>(poly_size, 2, &mut rng, Some(num_rows), Some(queries));
    let (pp, vp) = blaze_trim::<H>(&param, poly_size, 1);

    let matrix = (0..num_rows)
        .into_par_iter()
        .map(|_| F::rand_vec(poly_size))
        .collect::<Vec<_>>();

    let sample_size = sample_size(log_per_row);
    let mut commit_times = Vec::new();
    let mut prove_times = Vec::new();
    let mut comm = BlazeCommitment::default();
    let mut point = Vec::new();

    for _ in 0..sample_size {
        let commit_start = Instant::now();
        let (new_comm, _) =
            blaze::commit_and_write_with_timings::<F, H>(&pp, &matrix, &mut blaze_transcript);
        comm = new_comm;
        let commit_elapsed = commit_start.elapsed();
        commit_times.push(commit_elapsed);

        point = b128_transcript.squeeze_challenges(log_per_row);
        let prove_start = Instant::now();
        blaze::open(
            &pp,
            &matrix,
            &comm,
            &point,
            &B128::ZERO,
            &mut blaze_transcript,
            &mut b128_transcript,
        )
        .unwrap();
        let prove_elapsed = prove_start.elapsed();
        prove_times.push(prove_elapsed);
    }

    let commit_avg = average_duration(&commit_times);
    let prove_avg = average_duration(&prove_times);

    writeln!(&mut pcs.commit_output(), "{log_size}, {}", commit_avg.as_millis()).unwrap();
    writeln!(&mut pcs.output(), "{log_size}, {}", prove_avg.as_millis()).unwrap();

    let blaze_proof = blaze_transcript.into_proof();
    let b128_proof = b128_transcript.into_proof();
    let proof_size_bytes = blaze_proof.len() + b128_proof.len();
    let proof_size_bits = proof_size_bytes * 8;

    let mut verify_times = Vec::with_capacity(VERIFIER_SAMPLE_SIZE);
    for _ in 0..VERIFIER_SAMPLE_SIZE {
        let blaze_proof = blaze_proof.clone();
        let b128_proof = b128_proof.clone();
        let mut blaze_transcript = T2::from_proof((), blaze_proof.as_slice());
        let mut b128_transcript = T1::from_proof((), b128_proof.as_slice());
        let verify_start = Instant::now();
        let _ = blaze::verify(
            &vp,
            &comm,
            &point,
            &F::zero(),
            &mut b128_transcript,
            &mut blaze_transcript,
        );
        let verify_elapsed = verify_start.elapsed();
        verify_times.push(verify_elapsed);
    }

    let verify_avg = average_all_duration(&verify_times);
    print_bench_summary(
        pcs,
        log_size,
        proof_size_bytes,
        commit_avg,
        prove_avg,
        verify_avg,
    );

    writeln!(&mut pcs.size_output(), "{log_size}, {proof_size_bits}").unwrap();
    writeln!(&mut pcs.verify_output(), "{log_size}, {}", verify_avg.as_millis()).unwrap();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum System {
    Blaze64,
}

impl System {
    fn all() -> Vec<System> {
        vec![System::Blaze64]
    }

    fn output_path(&self) -> String {
        format!("{OUTPUT_DIR}/open_{self}")
    }

    fn output(&self) -> File {
        OpenOptions::new().append(true).open(self.output_path()).unwrap()
    }

    fn commit_output_path(&self) -> String {
        format!("{OUTPUT_DIR}/commit_{self}")
    }

    fn size_output_path(&self) -> String {
        format!("{OUTPUT_DIR}/size_{self}")
    }

    fn verify_output_path(&self) -> String {
        format!("{OUTPUT_DIR}/verify_{self}")
    }

    fn batch_open_output_path(&self) -> String {
        format!("{OUTPUT_DIR}/batch_open_{self}")
    }

    fn batch_commit_output_path(&self) -> String {
        format!("{OUTPUT_DIR}/batch_commit_{self}")
    }

    fn commit_output(&self) -> File {
        OpenOptions::new().append(true).open(self.commit_output_path()).unwrap()
    }

    fn size_output(&self) -> File {
        OpenOptions::new().append(true).open(self.size_output_path()).unwrap()
    }

    fn verify_output(&self) -> File {
        OpenOptions::new().append(true).open(self.verify_output_path()).unwrap()
    }

    fn bench(&self, log_per_row: usize, blaze_log_rows: usize) {
        match self {
            System::Blaze64 => {
                bench_blaze::<Blazeu64, Blake2s, Blake2sTranscript<_>, BlazeBlake2sTranscript<_>>(
                    log_per_row,
                    System::Blaze64,
                    blaze_log_rows,
                    2004,
                );
            }
        }
    }
}

impl Display for System {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            System::Blaze64 => write!(f, "blaze64"),
        }
    }
}

fn parse_args() -> (Vec<System>, usize, usize, usize, usize) {
    let (
        systems,
        cli_log_min,
        cli_log_max,
        cli_log_step,
        cli_log_per_row_min,
        cli_log_per_row_max,
        cli_blaze_log_rows,
    ) = args()
        .chain(Some("".to_string()))
        .tuple_windows()
        .fold(
            (Vec::new(), None, None, None, None, None, None),
            |(
                mut systems,
                mut cli_log_min,
                mut cli_log_max,
                mut cli_log_step,
                mut cli_log_per_row_min,
                mut cli_log_per_row_max,
                mut cli_blaze_log_rows,
            ),
             (key, value)| {
                match key.as_str() {
                    "--system" => match value.as_str() {
                        "all" => systems = System::all(),
                        "blaze64" => systems.push(System::Blaze64),
                        _ => panic!("system should be one of {{all,blaze64}}"),
                    },
                    "--log-per-row" => {
                        if let Some((start, end)) = value.split_once("..") {
                            cli_log_per_row_min =
                                Some(start.parse().expect("log_per_row range start to be usize"));
                            let end = end
                                .parse::<usize>()
                                .expect("log_per_row range end to be usize");
                            cli_log_per_row_max = Some(end.saturating_sub(1));
                        } else {
                            let log_per_row = value.parse().expect("log_per_row to be usize");
                            cli_log_per_row_min = Some(log_per_row);
                            cli_log_per_row_max = Some(log_per_row);
                        }
                    }
                    "--k" | "--log-size" => {
                        if let Some((start, end)) = value.split_once("..") {
                            cli_log_min =
                                Some(start.parse().expect("log size range start to be usize"));
                            let end = end.parse::<usize>().expect("log size range end to be usize");
                            cli_log_max = Some(end.saturating_sub(1));
                        } else {
                            let log_size = value.parse().expect("log size to be usize");
                            cli_log_min = Some(log_size);
                            cli_log_max = Some(log_size);
                        }
                    }
                    "--log-min-size" => {
                        cli_log_min = Some(value.parse().expect("log min size to be usize"));
                    }
                    "--log-max-size" => {
                        cli_log_max = Some(value.parse().expect("log max size to be usize"));
                    }
                    "--log-step" => {
                        cli_log_step = Some(value.parse().expect("log step to be usize"));
                    }
                    "--log-rows" => {
                        cli_blaze_log_rows = Some(value.parse().expect("log_rows to be usize"));
                    }
                    _ => {}
                }
                (
                    systems,
                    cli_log_min,
                    cli_log_max,
                    cli_log_step,
                    cli_log_per_row_min,
                    cli_log_per_row_max,
                    cli_blaze_log_rows,
                )
            },
        );

    let mut systems = systems.into_iter().sorted().dedup().collect_vec();
    if systems.is_empty() {
        systems = System::all();
    }
    let blaze_log_rows = env_usize("BLAZE_LOG_ROWS")
        .or_else(|| env_usize("LOG_ROWS"))
        .or(cli_blaze_log_rows)
        .unwrap_or(DEFAULT_BLAZE_LOG_ROWS);
    let cli_log_min = cli_log_per_row_min
        .map(|log_per_row| log_per_row + blaze_log_rows)
        .or(cli_log_min);
    let cli_log_max = cli_log_per_row_max
        .map(|log_per_row| log_per_row + blaze_log_rows)
        .or(cli_log_max);
    let env_log_min = env_usize("BLAZE_LOG_MIN_SIZE").or_else(|| env_usize("LOG_MIN_SIZE"));
    let env_log_max = env_usize("BLAZE_LOG_MAX_SIZE").or_else(|| env_usize("LOG_MAX_SIZE"));
    let env_log_per_row = env_usize("BLAZE_LOG_PER_ROW").or_else(|| env_usize("LOG_PER_ROW"));
    let has_sweep_bounds = env_log_min.is_some()
        || env_log_max.is_some()
        || cli_log_min.is_some()
        || cli_log_max.is_some();
    let legacy_log_size = if has_sweep_bounds {
        None
    } else {
        env_log_per_row.map(|log_per_row| log_per_row + blaze_log_rows)
    };
    let log_min_size = env_log_min
        .or(cli_log_min)
        .or(legacy_log_size)
        .unwrap_or(DEFAULT_LOG_MIN_SIZE);
    let log_max_size = env_log_max
        .or(cli_log_max)
        .or(legacy_log_size)
        .unwrap_or(log_min_size);
    let log_step = env_usize("BLAZE_LOG_STEP")
        .or_else(|| env_usize("LOG_STEP"))
        .or(cli_log_step)
        .unwrap_or(DEFAULT_LOG_STEP);
    assert!(log_step > 0, "LOG_STEP must be positive");
    assert!(
        log_max_size >= log_min_size,
        "LOG_MAX_SIZE must be at least LOG_MIN_SIZE"
    );
    assert!(
        log_min_size >= blaze_log_rows,
        "LOG_MIN_SIZE must be at least log_rows"
    );
    (systems, log_min_size, log_max_size, log_step, blaze_log_rows)
}

fn env_usize(name: &str) -> Option<usize> {
    var(name).ok().and_then(|value| value.parse().ok())
}

fn print_run_separator(log_size: usize) {
    println!();
    println!("*************************************************************************");
    println!("========Running Blaze Experiment for witness size 2^{log_size}===========");
    println!("*************************************************************************");
    println!();
}

fn create_output(systems: &[System]) {
    if !Path::new(OUTPUT_DIR).exists() {
        create_dir(OUTPUT_DIR).unwrap();
    }
    for system in systems {
        File::create(system.output_path()).unwrap();
        File::create(system.batch_open_output_path()).unwrap();
        File::create(system.commit_output_path()).unwrap();
        File::create(system.batch_commit_output_path()).unwrap();
        File::create(system.size_output_path()).unwrap();
        File::create(system.verify_output_path()).unwrap();
    }
}

fn sample_size(_log_per_row: usize) -> usize {
    1
}
