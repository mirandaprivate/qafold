//! Native WHIR comparison benchmark owned by the polynomial-commitment crate.

use std::{
    env,
    hint::black_box,
    time::{Duration, Instant},
};

use clap::Parser;
use whir::{
    algebra::{
        embedding::Identity,
        fields::Field192,
        linear_form::{Evaluate, LinearForm, MultilinearExtension},
    },
    bits::Bits,
    buffer::Buffer,
    hash::{self, HASH_COUNTER},
    parameters::ProtocolParameters,
    protocols::{params::DecodingRegime, whir::Config},
    transcript::{codecs::Empty, DomainSeparator, ProverState, VerifierState},
};

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'd', long)]
    num_variables: usize,

    #[arg(long, default_value = "64")]
    verifier_warmups: usize,

    #[arg(long, default_value = "21")]
    verifier_samples: usize,

    #[arg(long, default_value = "16")]
    verifier_batch_size: usize,

    #[arg(long, default_value = "64")]
    verifier_threads: usize,

    #[arg(long)]
    check_parameters_only: bool,
}

fn main() {
    let args = Args::parse();
    let expected_rayon_threads = env::var("RAYON_NUM_THREADS").ok().map(|value| {
        value
            .parse::<usize>()
            .expect("RAYON_NUM_THREADS must be a positive integer")
    });
    #[cfg(feature = "parallel")]
    let actual_rayon_threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let actual_rayon_threads = 1;
    if let Some(expected_rayon_threads) = expected_rayon_threads {
        assert_eq!(
            actual_rayon_threads, expected_rayon_threads,
            "the initialized Rayon pool does not match RAYON_NUM_THREADS"
        );
    }
    assert!(
        args.num_variables < usize::BITS as usize,
        "num_variables must fit usize"
    );
    assert!(
        args.verifier_samples > 0,
        "verifier_samples must be positive"
    );
    assert!(
        args.verifier_batch_size > 0 && args.verifier_batch_size <= u32::MAX as usize,
        "verifier_batch_size must be in 1..=u32::MAX"
    );
    assert!(
        args.verifier_threads > 0,
        "verifier_threads must be positive"
    );

    let num_coefficients = 1usize << args.num_variables;
    let protocol_parameters = ProtocolParameters {
        security_level: 100,
        pow_bits: 20,
        initial_folding_factor: 4,
        folding_factor: 4,
        decoding_regime: DecodingRegime::Johnson,
        starting_log_inv_rate: 1,
        batch_size: 1,
        hash_id: hash::BLAKE3,
    };
    let config = Config::<Identity<Field192>>::new(num_coefficients, &protocol_parameters);
    assert!(
        config.check_max_pow_bits(Bits::new(protocol_parameters.pow_bits as f64)),
        "the selected WHIR parameters require more than 20 PoW bits"
    );
    if args.check_parameters_only {
        println!(
            "WHIR parameters valid for 2^{} with Field192 and 100-bit security",
            args.num_variables
        );
        return;
    }

    let session_label = "brakefold-whir-comparison".to_string();
    let domain_separator = DomainSeparator::protocol(&config)
        .session(&session_label)
        .instance(&Empty);
    let vector = (0..num_coefficients)
        .map(|index| Field192::from(index as u64))
        .collect::<Vec<_>>();

    let evaluation_point = vec![Field192::from(7_u64); args.num_variables];
    let linear_form = MultilinearExtension::new(evaluation_point.clone());
    let evaluation = linear_form.evaluate(config.embedding(), &vector);
    let vector_buffer = Buffer::from(vector);

    let mut prover_state = ProverState::new_std(&domain_separator);
    let commit_start = Instant::now();
    let witness = config.commit(&mut prover_state, &[&vector_buffer]);
    let commit_time = commit_start.elapsed();

    let prove_form: Box<dyn LinearForm<Field192>> =
        Box::new(MultilinearExtension::new(evaluation_point));
    let open_start = Instant::now();
    let _ = config.prove(
        &mut prover_state,
        &[&vector_buffer],
        vec![&witness],
        vec![prove_form],
        Buffer::from([evaluation].as_slice()),
    );
    let open_time = open_start.elapsed();
    let proof = prover_state.proof();
    let proof_size_bytes = proof.narg_string.len() + proof.hints.len();

    let verify_once = || {
        let mut verifier_state = VerifierState::new_std(&domain_separator, &proof);
        let commitment = config
            .receive_commitment(&mut verifier_state)
            .expect("WHIR commitment should deserialize");
        let final_claim = config
            .verify(&mut verifier_state, &[&commitment], &[evaluation])
            .expect("WHIR proof should verify");
        final_claim
            .verify([&linear_form as &dyn LinearForm<Field192>])
            .expect("WHIR final claim should match the MLE");
    };
    #[cfg(feature = "parallel")]
    let (actual_verifier_threads, verifier_hashes, verifier_time) = {
        let verifier_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(args.verifier_threads)
            .build()
            .expect("the verifier Rayon pool should initialize");
        verifier_pool.install(|| {
            let actual_verifier_threads = rayon::current_num_threads();
            HASH_COUNTER.reset();
            verify_once();
            let verifier_hashes = HASH_COUNTER.get();
            let verifier_time = measure_batched_median(
                args.verifier_warmups,
                args.verifier_samples,
                args.verifier_batch_size,
                &verify_once,
            );
            (actual_verifier_threads, verifier_hashes, verifier_time)
        })
    };
    #[cfg(not(feature = "parallel"))]
    let (actual_verifier_threads, verifier_hashes, verifier_time) = {
        assert_eq!(
            args.verifier_threads, 1,
            "a parallel build is required for a multi-thread verifier"
        );
        HASH_COUNTER.reset();
        verify_once();
        let verifier_hashes = HASH_COUNTER.get();
        let verifier_time = measure_batched_median(
            args.verifier_warmups,
            args.verifier_samples,
            args.verifier_batch_size,
            &verify_once,
        );
        (1, verifier_hashes, verifier_time)
    };

    println!(
        "WHIR diagnostics 2^{}: prover_rayon_threads={}, verifier_threads={}, rounds={}, final_size={}, verifier_hashes={}",
        args.num_variables,
        actual_rayon_threads,
        actual_verifier_threads,
        config.n_rounds(),
        config.final_size(),
        verifier_hashes,
    );
    println!(
        "WHIR native 2^{}: commit={:.6} s, open={:.6} s, proof={} B / {:.6} KiB, verifier={:.6} ms",
        args.num_variables,
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_size_bytes,
        proof_size_bytes as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1_000.0,
    );
    println!(
        "WHIR_CSV,$2^{{{}}}$,{},{:.6},{:.6},{:.6},{:.6},measured_end_to_end",
        args.num_variables,
        num_coefficients,
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_size_bytes as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1_000.0,
    );
}

fn measure_batched_median<F>(warmups: usize, samples: usize, batch_size: usize, work: F) -> Duration
where
    F: Fn(),
{
    for _ in 0..warmups {
        black_box(work());
    }

    let mut durations = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..batch_size {
            black_box(work());
        }
        durations.push(start.elapsed() / batch_size as u32);
    }
    durations.sort_unstable();
    durations[durations.len() / 2]
}
