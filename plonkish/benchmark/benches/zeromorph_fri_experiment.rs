use itertools::Itertools;
use rand::rngs::OsRng;
use zktools::{
    pcs::{multilinear::ZeromorphFri, univariate::Fri, PolynomialCommitmentScheme},
    poly::multilinear::MultilinearPolynomial,
    util::{
        arithmetic::PrimeField,
        hash::Blake2s,
        new_fields::FftFriendly128,
        transcript::{Blake2sTranscript, InMemoryTranscript, TranscriptRead, TranscriptWrite},
    },
};

use std::{
    env::{args, var},
    fmt::Display,
    fs::{create_dir_all, File, OpenOptions},
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

const OUTPUT_DIR: &str = "./bench_data/zeromorph_fri";
const DEFAULT_LOG_MIN_SIZE: usize = 20;
const DEFAULT_LOG_STEP: usize = 2;

fn main() {
    let (systems, log_min_size, log_max_size, log_step) = parse_args();
    create_output(&systems);
    println!(
        "RAYON_NUM_THREADS: {}",
        var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string())
    );
    println!(
        "Running Zeromorph-FRI experiment sweep from 2^{log_min_size} to 2^{log_max_size} step {log_step}"
    );
    println!(
        "bench_sweep pcs=zeromorph_fri log_min_size={log_min_size} log_max_size={log_max_size} log_step={log_step}"
    );

    for log_size in (log_min_size..=log_max_size).step_by(log_step) {
        print_run_separator(log_size);
        systems.iter().for_each(|system| system.bench(log_size));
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

fn print_bench_summary(
    pcs: System,
    log_size: usize,
    proof_size_bytes: usize,
    commit: Duration,
    open: Duration,
    verify: Duration,
) {
    println!("*************************************************************************");
    println!("========Zeromorph-FRI Experiment Results=================================");
    println!("PCS: {pcs}");
    println!("Witness size: 2^{log_size}");
    println!("Total commit time: {:.6} s", commit.as_secs_f64());
    println!("Total open time: {:.6} s", open.as_secs_f64());
    println!(
        "Total proof size: {} B ({:.6} KB)",
        proof_size_bytes,
        proof_size_bytes as f64 / 1024.0
    );
    println!("Total verifier time: {:.6} s", verify.as_secs_f64());
    println!("========End Zeromorph-FRI Experiment Results=============================");
    println!("*************************************************************************");
}

fn bench_pcs<F, Pcs, T>(k: usize, pcs: System)
where
    F: PrimeField,
    Pcs: PolynomialCommitmentScheme<F, Polynomial = MultilinearPolynomial<F>>,
    T: TranscriptRead<Pcs::CommitmentChunk, F>
        + TranscriptWrite<Pcs::CommitmentChunk, F>
        + InMemoryTranscript<Param = ()>,
{
    let mut rng = OsRng;
    let poly_size = 1 << k;
    let param = Pcs::setup(poly_size, 1, &mut rng).unwrap();
    let (pp, vp) = Pcs::trim(&param, poly_size, 1).unwrap();
    let poly = MultilinearPolynomial::rand(k, OsRng);
    let sample_size = sample_size(k);

    let mut commit_times = Vec::new();
    let mut open_times = Vec::new();

    for _ in 0..sample_size {
        let mut transcript = T::new(());

        let commit_start = Instant::now();
        let comm = Pcs::commit_and_write(&pp, &poly, &mut transcript).unwrap();
        let commit_elapsed = commit_start.elapsed();
        commit_times.push(commit_elapsed);

        let point = transcript.squeeze_challenges(k);
        let eval = poly.evaluate(point.as_slice());
        transcript.write_field_element(&eval).unwrap();

        let open_start = Instant::now();
        Pcs::open(&pp, &poly, &comm, &point, &eval, &mut transcript).unwrap();
        let open_elapsed = open_start.elapsed();
        open_times.push(open_elapsed);
    }

    let commit_avg = average_duration(&commit_times);
    let open_avg = average_duration(&open_times);

    writeln!(&mut pcs.commit_output(), "{k}, {}", commit_avg.as_millis()).unwrap();
    writeln!(&mut pcs.output(), "{k}, {}", open_avg.as_millis()).unwrap();

    let mut transcript = T::new(());
    let comm = Pcs::commit_and_write(&pp, &poly, &mut transcript).unwrap();
    let point = transcript.squeeze_challenges(k);
    let eval = poly.evaluate(point.as_slice());
    transcript.write_field_element(&eval).unwrap();
    Pcs::open(&pp, &poly, &comm, &point, &eval, &mut transcript).unwrap();
    let proof = transcript.into_proof();
    let proof_size_bytes = proof.len();
    let proof_size_bits = proof_size_bytes * 8;

    let mut verify_times = Vec::new();
    for _ in 0..sample_size {
        let mut transcript = T::from_proof((), proof.as_slice());
        let verify_start = Instant::now();
        let result = Pcs::verify(
            &vp,
            &Pcs::read_commitment(&vp, &mut transcript).unwrap(),
            &transcript.squeeze_challenges(k),
            &transcript.read_field_element().unwrap(),
            &mut transcript,
        );
        let verify_elapsed = verify_start.elapsed();
        verify_times.push(verify_elapsed);
        assert_eq!(result, Ok(()));
    }

    let verify_avg = average_duration(&verify_times);
    writeln!(&mut pcs.verify_output(), "{k}, {}", verify_avg.as_millis()).unwrap();
    writeln!(&mut pcs.size_output(), "{k}, {proof_size_bits}").unwrap();

    print_bench_summary(pcs, k, proof_size_bytes, commit_avg, open_avg, verify_avg);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum System {
    ZeromorphFri,
}

impl System {
    fn all() -> Vec<System> {
        vec![System::ZeromorphFri]
    }

    fn output_path(&self) -> String {
        format!("{OUTPUT_DIR}/open_{self}")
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

    fn output(&self) -> File {
        OpenOptions::new()
            .append(true)
            .open(self.output_path())
            .unwrap()
    }

    fn commit_output(&self) -> File {
        OpenOptions::new()
            .append(true)
            .open(self.commit_output_path())
            .unwrap()
    }

    fn size_output(&self) -> File {
        OpenOptions::new()
            .append(true)
            .open(self.size_output_path())
            .unwrap()
    }

    fn verify_output(&self) -> File {
        OpenOptions::new()
            .append(true)
            .open(self.verify_output_path())
            .unwrap()
    }

    fn bench(&self, k: usize) {
        type ZeromorphFriPcs = ZeromorphFri<Fri<FftFriendly128, Blake2s>>;

        match self {
            System::ZeromorphFri => {
                bench_pcs::<FftFriendly128, ZeromorphFriPcs, Blake2sTranscript<_>>(k, *self)
            }
        }
    }
}

impl Display for System {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            System::ZeromorphFri => write!(f, "zeromorph_fri"),
        }
    }
}

fn parse_args() -> (Vec<System>, usize, usize, usize) {
    let (systems, cli_log_min, cli_log_max, cli_log_step) =
        args().chain(Some("".to_string())).tuple_windows().fold(
            (Vec::new(), None, None, None),
            |(mut systems, mut cli_log_min, mut cli_log_max, mut cli_log_step), (key, value)| {
                match key.as_str() {
                    "--system" => match value.as_str() {
                        "all" => systems = System::all(),
                        "zeromorph_fri" => systems.push(System::ZeromorphFri),
                        _ => panic!("system should be one of {{all,zeromorph_fri}}"),
                    },
                    "--k" | "--log-size" => {
                        if let Some((start, end)) = value.split_once("..") {
                            cli_log_min = Some(start.parse().expect("k range start to be usize"));
                            let end = end.parse::<usize>().expect("k range end to be usize");
                            cli_log_max = Some(end.saturating_sub(1));
                        } else {
                            let k = value.parse().expect("k to be usize");
                            cli_log_min = Some(k);
                            cli_log_max = Some(k);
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
                    _ => {}
                }
                (systems, cli_log_min, cli_log_max, cli_log_step)
            },
        );

    let mut systems = systems.into_iter().sorted().dedup().collect_vec();
    if systems.is_empty() {
        systems = System::all();
    }
    let env_log_min = env_usize("ZEROMORPH_FRI_LOG_MIN_SIZE").or_else(|| env_usize("LOG_MIN_SIZE"));
    let env_log_max = env_usize("ZEROMORPH_FRI_LOG_MAX_SIZE").or_else(|| env_usize("LOG_MAX_SIZE"));
    let has_sweep_bounds = env_log_min.is_some()
        || env_log_max.is_some()
        || cli_log_min.is_some()
        || cli_log_max.is_some();
    let legacy_single = if has_sweep_bounds {
        None
    } else {
        env_usize("ZEROMORPH_FRI_NUM_VARS")
            .or_else(|| env_usize("ZEROMORPH_NUM_VARS"))
            .or_else(|| env_usize("NUM_VARS"))
    };

    let log_min_size = env_log_min
        .or(cli_log_min)
        .or(legacy_single)
        .unwrap_or(DEFAULT_LOG_MIN_SIZE);
    let log_max_size = env_log_max
        .or(cli_log_max)
        .or(legacy_single)
        .unwrap_or(log_min_size);
    let log_step = env_usize("ZEROMORPH_FRI_LOG_STEP")
        .or_else(|| env_usize("LOG_STEP"))
        .or(cli_log_step)
        .unwrap_or(DEFAULT_LOG_STEP);

    assert!(log_step > 0, "LOG_STEP must be positive");
    assert!(
        log_max_size >= log_min_size,
        "LOG_MAX_SIZE must be at least LOG_MIN_SIZE"
    );

    (systems, log_min_size, log_max_size, log_step)
}

fn env_usize(name: &str) -> Option<usize> {
    var(name).ok().and_then(|value| value.parse().ok())
}

fn print_run_separator(log_size: usize) {
    println!();
    println!("*************************************************************************");
    println!("========Running Zeromorph-FRI Experiment for witness size 2^{log_size}===");
    println!("*************************************************************************");
    println!();
}

fn create_output(systems: &[System]) {
    if !Path::new(OUTPUT_DIR).exists() {
        create_dir_all(OUTPUT_DIR).unwrap();
    }
    for system in systems {
        File::create(system.output_path()).unwrap();
        File::create(system.commit_output_path()).unwrap();
        File::create(system.size_output_path()).unwrap();
        File::create(system.verify_output_path()).unwrap();
    }
}

fn sample_size(k: usize) -> usize {
    if k < 10 {
        5
    } else if k < 16 {
        2
    } else {
        1
    }
}
