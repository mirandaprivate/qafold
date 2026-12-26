//! Native DeepFold PCS comparison benchmark owned by the polynomial-commitment crate.

use std::{
    env,
    hint::black_box,
    time::{Duration, Instant},
};

use clap::Parser;
use deepfold_arithmetic::{
    field::{
        goldilocks64::{Goldilocks64, Goldilocks64Ext},
        FftField,
    },
    mul_group::Radix2Group,
    poly::MultiLinearPoly,
};
use deepfold_upstream::{
    deepfold::{DeepFoldParam, DeepFoldProver, DeepFoldVerifier, MerkleRoot},
    CommitmentSerde, PolyCommitProver, PolyCommitVerifier,
};
use deepfold_util::fiat_shamir::{Proof, Transcript};

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'd', long)]
    num_variables: usize,

    #[arg(long, default_value = "1")]
    log_inverse_rate: usize,

    #[arg(long, default_value = "100")]
    query_count: usize,

    #[arg(long, default_value = "64")]
    verifier_warmups: usize,

    #[arg(long, default_value = "21")]
    verifier_samples: usize,

    #[arg(long, default_value = "16")]
    verifier_batch_size: usize,

    #[arg(long)]
    check_parameters_only: bool,
}

fn main() {
    let args = Args::parse();
    validate_args(&args);

    let configured_rayon_threads = env::var("RAYON_NUM_THREADS")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .expect("RAYON_NUM_THREADS must be a positive integer")
        })
        .unwrap_or(1);
    assert!(
        configured_rayon_threads > 0,
        "RAYON_NUM_THREADS must be positive"
    );

    let num_coefficients = 1usize << args.num_variables;
    if args.check_parameters_only {
        println!(
            "DeepFold parameters valid for 2^{}: log_inverse_rate={}, queries={}",
            args.num_variables, args.log_inverse_rate, args.query_count
        );
        return;
    }
    let parameters = build_parameters(args.num_variables, args.log_inverse_rate, args.query_count);

    let polynomial = (0..num_coefficients)
        .map(|index| Goldilocks64::from(index as u64 + 1))
        .collect::<Vec<_>>();
    let evaluation_point = (0..args.num_variables)
        .map(|index| Goldilocks64Ext::from(index as u64 + 2))
        .collect::<Vec<_>>();
    let evaluation = MultiLinearPoly::eval_multilinear(&polynomial, &evaluation_point);

    let commit_start = Instant::now();
    let prover = DeepFoldProver::new(&parameters, &[polynomial]);
    let commitment = prover.commit();
    let commit_time = commit_start.elapsed();

    let mut transcript = Transcript::new();
    let mut commitment_bytes = vec![0u8; MerkleRoot::size(args.num_variables, 1)];
    commitment.serialize_into(&mut commitment_bytes);
    transcript.append_u8_slice(&commitment_bytes, commitment_bytes.len());
    transcript.append_f(evaluation);

    let open_start = Instant::now();
    DeepFoldProver::open(
        &parameters,
        vec![&prover],
        evaluation_point.clone(),
        &mut transcript,
    );
    let open_time = open_start.elapsed();
    let mut proof = transcript.proof;
    let proof_size_bytes = proof.bytes.len();

    assert!(
        verify_once(&parameters, &evaluation_point, evaluation, &mut proof,),
        "the generated DeepFold proof must verify"
    );
    let verifier_time = measure_batched_median(
        args.verifier_warmups,
        args.verifier_samples,
        args.verifier_batch_size,
        || {
            assert!(verify_once(
                &parameters,
                &evaluation_point,
                evaluation,
                &mut proof,
            ));
        },
    );

    println!(
        "DeepFold diagnostics 2^{}: configured_rayon_threads={}, deepfold_worker_threads=1, rounds={}, rate=1/{}, queries={}, merkle_hash=BLAKE3, transcript_hash=SHA-256",
        args.num_variables,
        configured_rayon_threads,
        args.num_variables,
        1usize << args.log_inverse_rate,
        args.query_count,
    );
    println!(
        "DeepFold native 2^{}: commit={:.6} s, open={:.6} s, proof={} B / {:.6} KiB, verifier={:.6} ms",
        args.num_variables,
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_size_bytes,
        proof_size_bytes as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1_000.0,
    );
    println!(
        "DEEPFOLD_CSV,$2^{{{}}}$,{},{:.6},{:.6},{:.6},{:.6},measured_end_to_end",
        args.num_variables,
        num_coefficients,
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_size_bytes as f64 / 1024.0,
        verifier_time.as_secs_f64() * 1_000.0,
    );
}

fn validate_args(args: &Args) {
    assert!(args.num_variables > 0, "num_variables must be positive");
    assert!(
        args.num_variables < usize::BITS as usize,
        "num_variables must fit usize"
    );
    assert!(
        args.num_variables + args.log_inverse_rate <= Goldilocks64::LOG_ORDER as usize,
        "the encoded domain exceeds the Goldilocks two-adicity"
    );
    assert!(
        args.log_inverse_rate > 0,
        "log_inverse_rate must be positive"
    );
    assert!(args.query_count > 0, "query_count must be positive");
    assert!(
        args.verifier_samples > 0,
        "verifier_samples must be positive"
    );
    assert!(
        args.verifier_batch_size > 0 && args.verifier_batch_size <= u32::MAX as usize,
        "verifier_batch_size must be in 1..=u32::MAX"
    );
}

fn build_parameters(
    num_variables: usize,
    log_inverse_rate: usize,
    query_count: usize,
) -> DeepFoldParam<Goldilocks64Ext> {
    let mut multiplication_subgroups = vec![Radix2Group::<Goldilocks64>::new(
        (num_variables + log_inverse_rate) as u32,
    )];
    for round in 1..num_variables {
        multiplication_subgroups.push(multiplication_subgroups[round - 1].exp(2));
    }
    DeepFoldParam {
        mult_subgroups: multiplication_subgroups,
        variable_num: num_variables,
        query_num: query_count,
    }
}

fn verify_once(
    parameters: &DeepFoldParam<Goldilocks64Ext>,
    evaluation_point: &[Goldilocks64Ext],
    expected_evaluation: Goldilocks64Ext,
    proof: &mut Proof,
) -> bool {
    proof.rewind();
    let commitment = MerkleRoot::deserialize_from(proof, parameters.variable_num, 1);
    let mut transcript = Transcript::new();
    let mut commitment_bytes = vec![0u8; MerkleRoot::size(parameters.variable_num, 1)];
    commitment.serialize_into(&mut commitment_bytes);
    transcript.append_u8_slice(&commitment_bytes, commitment_bytes.len());

    let claimed_evaluation = proof.get_next_and_step::<Goldilocks64Ext>();
    if claimed_evaluation != expected_evaluation {
        return false;
    }
    transcript.append_f(expected_evaluation);
    let verifier = DeepFoldVerifier::new(parameters, commitment, 1);
    DeepFoldVerifier::verify(
        parameters,
        vec![&verifier],
        evaluation_point.to_vec(),
        vec![vec![expected_evaluation]],
        &mut transcript,
        proof,
    )
}

fn measure_batched_median<F>(
    warmups: usize,
    samples: usize,
    batch_size: usize,
    mut work: F,
) -> Duration
where
    F: FnMut(),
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
