use ark_ff::{
    fields::{Fp128, MontBackend, MontConfig},
    Field, PrimeField,
};
use ark_pcs_bench_templates::{experiment, FieldToBytesColHasher};
use ark_poly::evaluations::multivariate::{DenseMultilinearExtension, MultilinearExtension};
use ark_std::test_rng;
use blake2::Blake2s256;
use poly_commit::linear_codes::BasefoldPCS;
use rand_chacha::ChaCha20Rng;

const DEFAULT_LOG_MIN_SIZE: usize = 20;
const DEFAULT_LOG_STEP: usize = 2;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct Mersenne127Config;

type Mersenne127 = Fp128<MontBackend<Mersenne127Config, 2>>;
type BasefoldHasher<F, D> = FieldToBytesColHasher<F, D>;
type BasefoldExperimentPCS<F> =
    BasefoldPCS<F, DenseMultilinearExtension<F>, BasefoldHasher<F, Blake2s256>>;

fn rand_basefold_poly<F: PrimeField>(
    num_vars: usize,
    _rng: &mut ChaCha20Rng,
) -> DenseMultilinearExtension<F> {
    DenseMultilinearExtension::rand(num_vars, &mut test_rng())
}

fn rand_point<F: Field>(num_vars: usize, _rng: &mut ChaCha20Rng) -> Vec<F> {
    (0..num_vars).map(|_| F::rand(&mut test_rng())).collect()
}

fn max_rss_kb() -> u64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc == 0 {
            let usage = unsafe { usage.assume_init() };
            #[cfg(target_os = "macos")]
            {
                return (usage.ru_maxrss as u64) / 1024;
            }
            return usage.ru_maxrss as u64;
        }
    }
    0
}

fn main() {
    set_default_env("BASEFOLD_LOG_RATE", "2");
    set_default_env("BASEFOLD_NUM_QUERIES", "1000");
    set_default_env("BASEFOLD_BASECODE_ROUNDS", "1");
    set_default_env("BASEFOLD_RS_BASECODE", "true");

    let (log_min_size, log_max_size, log_step) = parse_size_sweep();

    println!(
        "RAYON_NUM_THREADS: {}",
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".to_string())
    );
    println!(
        "Running Basefold experiment sweep from 2^{log_min_size} to 2^{log_max_size} step {log_step}"
    );

    for num_vars in (log_min_size..=log_max_size).step_by(log_step) {
        print_run_separator(num_vars);
        println!("Basefold on Mersenne127:");

        experiment::<
            Mersenne127,
            DenseMultilinearExtension<Mersenne127>,
            BasefoldExperimentPCS<Mersenne127>,
        >(
            num_vars,
            rand_basefold_poly::<Mersenne127>,
            rand_point::<Mersenne127>,
        );

        println!();
        println!(" ****Max RAM: {} KB", max_rss_kb());
    }
}

fn parse_size_sweep() -> (usize, usize, usize) {
    let (cli_log_min, cli_log_max, cli_log_step) = parse_cli_args();
    let env_log_min = env_usize("BASEFOLD_LOG_MIN_SIZE").or_else(|| env_usize("LOG_MIN_SIZE"));
    let env_log_max = env_usize("BASEFOLD_LOG_MAX_SIZE").or_else(|| env_usize("LOG_MAX_SIZE"));
    let has_sweep_bounds = env_log_min.is_some()
        || env_log_max.is_some()
        || cli_log_min.is_some()
        || cli_log_max.is_some();
    let legacy_single = if has_sweep_bounds {
        None
    } else {
        env_usize("BASEFOLD_NUM_VARS").or_else(|| env_usize("BRAKEDOWN_NUM_VARS"))
    };

    let log_min_size = env_log_min
        .or(cli_log_min)
        .or(legacy_single)
        .unwrap_or(DEFAULT_LOG_MIN_SIZE);
    let log_max_size = env_log_max
        .or(cli_log_max)
        .or(legacy_single)
        .unwrap_or(log_min_size);
    let log_step = env_usize("BASEFOLD_LOG_STEP")
        .or_else(|| env_usize("LOG_STEP"))
        .or(cli_log_step)
        .unwrap_or(DEFAULT_LOG_STEP);

    assert!(log_step > 0, "LOG_STEP must be positive");
    assert!(
        log_max_size >= log_min_size,
        "LOG_MAX_SIZE must be at least LOG_MIN_SIZE"
    );

    (log_min_size, log_max_size, log_step)
}

fn parse_cli_args() -> (Option<usize>, Option<usize>, Option<usize>) {
    let mut cli_log_min = None;
    let mut cli_log_max = None;
    let mut cli_log_step = None;
    let mut args = std::env::args().skip(1);

    while let Some(key) = args.next() {
        match key.as_str() {
            "--k" | "--log-size" => {
                let value = args.next().expect("missing value after size argument");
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
                let value = args.next().expect("missing value after --log-min-size");
                cli_log_min = Some(value.parse().expect("log min size to be usize"));
            }
            "--log-max-size" => {
                let value = args.next().expect("missing value after --log-max-size");
                cli_log_max = Some(value.parse().expect("log max size to be usize"));
            }
            "--log-step" => {
                let value = args.next().expect("missing value after --log-step");
                cli_log_step = Some(value.parse().expect("log step to be usize"));
            }
            _ => {}
        }
    }

    (cli_log_min, cli_log_max, cli_log_step)
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
}

fn print_run_separator(log_size: usize) {
    println!();
    println!("*************************************************************************");
    println!("========Running Basefold Experiment for witness size 2^{log_size}========");
    println!("*************************************************************************");
    println!();
}

fn set_default_env(name: &str, value: &str) {
    if std::env::var_os(name).is_none() {
        std::env::set_var(name, value);
    }
}
