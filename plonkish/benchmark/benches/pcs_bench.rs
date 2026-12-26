use benchmark::basefold_params::*;
use itertools::Itertools;
use rand::rngs::OsRng;
use zktools::{
    halo2_curves::{
        bn256::{Bn256, Fr},
        secp256k1::Fp,
    },
    pcs::{
        multilinear::{
            Basefold, BasefoldExtParams, Gemini, MultilinearBrakedown, MultilinearKzg,
            ZeromorphFri,
        },
        univariate::{Fri, UnivariateKzg},
        PolynomialCommitmentScheme,
    },
    poly::{
        multilinear::MultilinearPolynomial,
        univariate::{CoefficientBasis, UnivariatePolynomial},
    },
    util::{
        arithmetic::PrimeField,
        code::{BrakedownSpec1, BrakedownSpec6},
        end_timer, start_timer,
        goldilocksMont::GoldilocksMont,
        hash::{Blake2s, Blake2s256, Keccak256},
        new_fields::{FftFriendly128, Mersenne127},
        transcript::{
            Blake2s256Transcript, Blake2sTranscript, InMemoryTranscript, Keccak256Transcript,
            TranscriptRead, TranscriptWrite,
        },
    },
};

use std::{
    env::args,
    fmt::Display,
    fs::{create_dir, File, OpenOptions},
    io::Write,
    iter,
    ops::Range,
    path::Path,
    time::{Duration, Instant},
};

const OUTPUT_DIR: &str = "./bench_data/pcs";

#[derive(Debug)]
struct P {}

impl BasefoldExtParams for P {
    fn get_rate() -> usize {
        return 2;
    }

    fn get_basecode_rounds() -> usize {
        return 2;
    }

    fn get_reps() -> usize {
        return 1000;
    }

    fn get_rs_basecode() -> bool {
        true
    }
    fn get_code_type() -> String {
        "random".to_string()
    }
}
fn main() {
    let (systems, k_range) = parse_args();
    create_output(&systems);
    k_range.for_each(|k| systems.iter().for_each(|system| system.bench(k)));
}

fn bench_pcs<F, Pcs, T>(k: usize, pcs: System)
where
    F: PrimeField,
    Pcs: PolynomialCommitmentScheme<F, Polynomial = MultilinearPolynomial<F>>,
    T: TranscriptRead<Pcs::CommitmentChunk, F>
        + TranscriptWrite<Pcs::CommitmentChunk, F>
        + InMemoryTranscript<Param = ()>,
{
    println!("RUNNING system={pcs} k={k}");
    let timer = start_timer(|| format!("PCS setup and trim -{k}"));
    let mut rng = OsRng;
    let poly_size = 1 << k;
    let param = Pcs::setup(poly_size, 1, &mut rng).unwrap();
    let trim_t = Instant::now();
    let (pp, vp) = Pcs::trim(&param, poly_size, 1).unwrap();

    let timer = start_timer(|| format!("commit -{k}"));

    let poly = MultilinearPolynomial::rand(k, OsRng);

    let sample_size = sample_size(k);

    let mut commit_times = Vec::new();
    let mut times = Vec::new();
    for _ in 0..sample_size {
        let cstart = Instant::now();
        let mut transcript = T::new(());
        let comm = Pcs::commit_and_write(&pp, &poly, &mut transcript).unwrap();
        commit_times.push(cstart.elapsed());

        let start = Instant::now();
        let point = transcript.squeeze_challenges(k);
        let eval = poly.evaluate(point.as_slice());
        transcript.write_field_element(&eval).unwrap();
        Pcs::open(&pp, &poly, &comm, &point, &eval, &mut transcript).unwrap();
        times.push(start.elapsed());
    }
    let sum = times.iter().sum::<Duration>();
    let csum = commit_times.iter().sum::<Duration>();

    let avg = sum / sample_size as u32;
    let cavg = csum / sample_size as u32;

    writeln!(&mut pcs.commit_output(), "{k}, {}", cavg.as_millis()).unwrap();
    writeln!(&mut pcs.output(), "{k}, {}", avg.as_millis()).unwrap();

    let mut transcript = T::new(());
    let comm = Pcs::commit_and_write(&pp, &poly, &mut transcript).unwrap();
    let point = transcript.squeeze_challenges(k);
    let eval = poly.evaluate(point.as_slice());
    transcript.write_field_element(&eval).unwrap();
    Pcs::open(&pp, &poly, &comm, &point, &eval, &mut transcript).unwrap();
    let proof = transcript.into_proof();
    let proof_size_bytes = proof.len();
    let proof_size_bits = proof_size_bytes * 8;

    let timer = start_timer(|| format!("verify-{k}"));
    println!("VERIFYING system={pcs} k={k}");
    let verify_elapsed;
    let result = {
        let mut transcript = T::from_proof((), proof.as_slice());
        let mut start_size = 0;
        while transcript.read_commitment().is_ok() {
            start_size = start_size + 1;
        }

        let mut transcript = T::from_proof((), proof.as_slice());
        let now = Instant::now();
        let b = Pcs::verify(
            &vp,
            &Pcs::read_commitment(&vp, &mut transcript).unwrap(),
            &transcript.squeeze_challenges(k),
            &transcript.read_field_element().unwrap(),
            &mut transcript,
        );
        verify_elapsed = now.elapsed();
        writeln!(
            &mut pcs.verify_output(),
            "{:?}: {:?}",
            k,
            verify_elapsed.as_millis()
        )
        .unwrap();
        let mut end_size = 0;
        while transcript.read_commitment().is_ok() {
            end_size = end_size + 1;
        }
        writeln!(
            &mut pcs.size_output(),
            "{:?} {:?} : {:?}",
            pcs,
            k,
            (start_size - end_size) * 256
        )
        .unwrap();
        b
    };

    println!(
        "bench_summary pcs={} k={} poly_size={} sample_size={} proof_size_bytes={} proof_size_bits={} commit_ms={} open_ms={} verify_ms={}",
        pcs,
        k,
        poly_size,
        sample_size,
        proof_size_bytes,
        proof_size_bits,
        cavg.as_millis(),
        avg.as_millis(),
        verify_elapsed.as_millis()
    );

    end_timer(timer);
    assert_eq!(result, Ok(()));
}

fn bench_univariate_pcs<F, Pcs, T>(k: usize, pcs: System)
where
    F: PrimeField,
    Pcs: PolynomialCommitmentScheme<F, Polynomial = UnivariatePolynomial<F, CoefficientBasis>>,
    T: TranscriptRead<Pcs::CommitmentChunk, F>
        + TranscriptWrite<Pcs::CommitmentChunk, F>
        + InMemoryTranscript<Param = ()>,
{
    println!("RUNNING system={pcs} k={k}");
    let mut rng = OsRng;
    let poly_size = 1 << k;
    let param = Pcs::setup(poly_size, 1, &mut rng).unwrap();
    let (pp, vp) = Pcs::trim(&param, poly_size, 1).unwrap();
    let poly = UnivariatePolynomial::rand(poly_size - 1, OsRng);
    let sample_size = sample_size(k);

    let mut commit_times = Vec::new();
    let mut open_times = Vec::new();
    for _ in 0..sample_size {
        let mut transcript = T::new(());
        let cstart = Instant::now();
        let comm = Pcs::commit_and_write(&pp, &poly, &mut transcript).unwrap();
        commit_times.push(cstart.elapsed());

        let point = transcript.squeeze_challenge();
        let eval = poly.evaluate(&point);
        transcript.write_field_element(&eval).unwrap();

        let start = Instant::now();
        Pcs::open(&pp, &poly, &comm, &point, &eval, &mut transcript).unwrap();
        open_times.push(start.elapsed());
    }

    let open_sum = open_times.iter().sum::<Duration>();
    let commit_sum = commit_times.iter().sum::<Duration>();
    let open_avg = open_sum / sample_size as u32;
    let commit_avg = commit_sum / sample_size as u32;

    writeln!(&mut pcs.commit_output(), "{k}, {}", commit_avg.as_millis()).unwrap();
    writeln!(&mut pcs.output(), "{k}, {}", open_avg.as_millis()).unwrap();

    let mut transcript = T::new(());
    let comm = Pcs::commit_and_write(&pp, &poly, &mut transcript).unwrap();
    let point = transcript.squeeze_challenge();
    let eval = poly.evaluate(&point);
    transcript.write_field_element(&eval).unwrap();
    Pcs::open(&pp, &poly, &comm, &point, &eval, &mut transcript).unwrap();
    let proof = transcript.into_proof();
    let proof_size_bytes = proof.len();
    let proof_size_bits = proof_size_bytes * 8;

    println!("VERIFYING system={pcs} k={k}");
    let mut transcript = T::from_proof((), proof.as_slice());
    let now = Instant::now();
    let comm = Pcs::read_commitment(&vp, &mut transcript).unwrap();
    let point = transcript.squeeze_challenge();
    let eval = transcript.read_field_element().unwrap();
    let result = Pcs::verify(&vp, &comm, &point, &eval, &mut transcript);
    let verify_elapsed = now.elapsed();
    writeln!(
        &mut pcs.verify_output(),
        "{:?}: {:?}",
        k,
        verify_elapsed.as_millis()
    )
    .unwrap();
    writeln!(
        &mut pcs.size_output(),
        "{:?} {:?} : {:?}",
        pcs, k, proof_size_bits
    )
    .unwrap();

    println!(
        "bench_summary pcs={} k={} poly_size={} sample_size={} proof_size_bytes={} proof_size_bits={} commit_ms={} open_ms={} verify_ms={}",
        pcs,
        k,
        poly_size,
        sample_size,
        proof_size_bytes,
        proof_size_bits,
        commit_avg.as_millis(),
        open_avg.as_millis(),
        verify_elapsed.as_millis()
    );

    assert_eq!(result, Ok(()));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum System {
    MultilinearKzg,
    Basefold256,
    Basefold61Mersenne,
    BasefoldBlake2s,
    Brakedown,
    BrakedownBlake2s,
    Fri,
    Gemini,
    ZeromorphFri,
}

impl System {
    fn all() -> Vec<System> {
        vec![
            System::MultilinearKzg,
            System::Basefold61Mersenne,
            System::Basefold256,
            System::Brakedown,
            System::BasefoldBlake2s,
            System::BrakedownBlake2s,
            System::Fri,
            System::Gemini,
            System::ZeromorphFri,
        ]
    }

    fn output_path(&self) -> String {
        format!("{OUTPUT_DIR}/open_{self}")
    }

    fn output(&self) -> File {
        OpenOptions::new()
            .append(true)
            .open(self.output_path())
            .unwrap()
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
        type Kzg = MultilinearKzg<Bn256>;
        type Brakedown = MultilinearBrakedown<Fp, Keccak256, BrakedownSpec6>;
        type BrakedownBlake2s = MultilinearBrakedown<GoldilocksMont, Blake2s, BrakedownSpec1>;
        type RawFri = Fri<FftFriendly128, Blake2s>;
        type GeminiKzg = Gemini<UnivariateKzg<Bn256>>;

        match self {
            System::MultilinearKzg => {
                bench_pcs::<_, Kzg, Blake2sTranscript<_>>(k, System::MultilinearKzg)
            }
            System::Basefold61Mersenne => bench_pcs::<
                Mersenne127,
                Basefold<Mersenne127, Blake2s, P>,
                Blake2sTranscript<_>,
            >(k, System::Basefold61Mersenne),
            System::Basefold256 => bench_pcs::<
                Fr,
                Basefold<Fr, Blake2s256, BasefoldFri>,
                Blake2s256Transcript<_>,
            >(k, System::Basefold256),
            System::Brakedown => {
                bench_pcs::<Fp, Brakedown, Keccak256Transcript<_>>(k, System::Brakedown)
            }
            System::BasefoldBlake2s => match k {
                10 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Ten>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                11 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Eleven>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                12 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Twelve>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                13 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Thirteen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                14 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Fourteen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                15 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Fifteen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                16 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Sixteen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                17 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Seventeen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                18 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Eighteen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                19 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Nineteen>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                20 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, Twenty>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                21 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, TwentyOne>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                22 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, TwentyTwo>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                23 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, TwentyThree>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                24 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, TwentyFour>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                25 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, TwentyFive>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                26 => bench_pcs::<
                    GoldilocksMont,
                    Basefold<GoldilocksMont, Blake2s, TwentySix>,
                    Blake2sTranscript<_>,
                >(k, System::BasefoldBlake2s),
                _ => {}
            },
            System::BrakedownBlake2s => bench_pcs::<
                GoldilocksMont,
                BrakedownBlake2s,
                Blake2sTranscript<_>,
            >(k, System::BrakedownBlake2s),
            System::Fri => {
                bench_univariate_pcs::<FftFriendly128, RawFri, Blake2sTranscript<_>>(k, System::Fri)
            }
            System::Gemini => bench_pcs::<Fr, GeminiKzg, Blake2sTranscript<_>>(k, System::Gemini),
            System::ZeromorphFri => bench_pcs::<
                FftFriendly128,
                ZeromorphFri<Fri<FftFriendly128, Blake2s>>,
                Blake2sTranscript<_>,
            >(k, System::ZeromorphFri),
        }
    }
}

impl Display for System {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            System::Basefold256 => write!(f, "basefold256"),
            System::Basefold61Mersenne => write!(f, "basefold61Mersenne"),
            System::MultilinearKzg => write!(f, "kzg"),
            System::Brakedown => write!(f, "brakedown"),
            System::BrakedownBlake2s => write!(f, "brakedown_blake"),
            System::BasefoldBlake2s => write!(f, "basefold_blake"),
            System::Fri => write!(f, "fri"),
            System::Gemini => write!(f, "gemini"),
            System::ZeromorphFri => write!(f, "zeromorph_fri"),
        }
    }
}

fn parse_args() -> (Vec<System>, Range<usize>) {
    let (systems, k_range) = args().chain(Some("".to_string())).tuple_windows().fold(
        (Vec::new(), 10..24),
        |(mut systems, mut k_range), (key, value)| {
            match key.as_str() {
                "--system" => match value.as_str() {
                    "all" => systems = System::all(),
                    "basefold256" => systems.push(System::Basefold256),
                    "basefold61Mersenne" | "basefold61mersenne" => {
                        systems.push(System::Basefold61Mersenne)
                    }
                    "basefold_blake" => systems.push(System::BasefoldBlake2s),
                    "brakedown" => systems.push(System::Brakedown),
                    "brakedown_blake" => systems.push(System::BrakedownBlake2s),
                    "fri" => systems.push(System::Fri),
                    "gemini" => systems.push(System::Gemini),
                    "multilinearkzg" => systems.push(System::MultilinearKzg),
                    "kzg" => systems.push(System::MultilinearKzg),
                    "zeromorph_fri" => systems.push(System::ZeromorphFri),
                    _ => panic!(
                        "system should be one of {{all, fri, gemini, zeromorph_fri, basefold256, basefold61Mersenne, basefold_blake, brakedown, brakedown_blake, kzg}}"
                    ),
                },
                "--k" => {
                    if let Some((start, end)) = value.split_once("..") {
                        k_range = start.parse().expect("k range start to be usize")
                            ..end.parse().expect("k range end to be usize");
                    } else {
                        k_range.start = value.parse().expect("k to be usize");
                        k_range.end = k_range.start + 1;
                    }
                }
                _ => {}
            }
            (systems, k_range)
        },
    );

    let mut systems = systems.into_iter().sorted().dedup().collect_vec();
    if systems.is_empty() {
        systems = System::all();
    };
    (systems, k_range)
}

fn create_output(systems: &[System]) {
    if !Path::new(OUTPUT_DIR).exists() {
        create_dir(OUTPUT_DIR).unwrap();
    }
    for system in systems {
        File::create(system.output_path()).unwrap();
        File::create(system.commit_output_path()).unwrap();
        File::create(system.size_output_path()).unwrap();
        File::create(system.verify_output_path()).unwrap();
    }
}

fn sample<T>(system: System, k: usize, prove: impl Fn() -> T) -> T {
    let mut proof = None;
    let sample_size = sample_size(k);
    let sum = iter::repeat_with(|| {
        let start = Instant::now();
        proof = Some(prove());
        start.elapsed()
    })
    .take(sample_size)
    .sum::<Duration>();
    let avg = sum / sample_size as u32;
    writeln!(&mut system.output(), "{k}, {}", avg.as_millis()).unwrap();
    proof.unwrap()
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
