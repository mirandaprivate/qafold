//! Native Binius64 commitment benchmark for packed short-bitwidth values.

use std::{
    collections::HashMap,
    env,
    hint::black_box,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use binius_core::word::Word;
use binius_frontend::{Circuit, CircuitBuilder, Wire};
use binius_m4_prover::{BatchWitnessFiller, Prover, ValueTable};
use binius_m4_verifier::Verifier;
use binius_prover::OptimalPackedB128;
use binius_transcript::{ProverTranscript, VerifierTranscript};
use binius_verifier::config::StdChallenger;
use clap::Parser;
use tracing::{Subscriber, span::Id};
use tracing_subscriber::{layer::Context, prelude::*, registry::LookupSpan};

const LOG_WORD_BITS: usize = 6;
const TRACKED_PHASES: [&str; 3] = ["Prepare trace", "Commit trace", "PCS opening"];

#[derive(Clone, Default)]
struct PhaseTimings {
    state: Arc<Mutex<PhaseTimingState>>,
}

#[derive(Default)]
struct PhaseTimingState {
    active: HashMap<Id, (&'static str, Instant)>,
    elapsed: HashMap<&'static str, Duration>,
}

impl PhaseTimings {
    fn reset(&self) {
        let mut state = self
            .state
            .lock()
            .expect("phase timing lock must not be poisoned");
        state.active.clear();
        state.elapsed.clear();
    }

    fn elapsed(&self, phase: &'static str) -> Duration {
        self.state
            .lock()
            .expect("phase timing lock must not be poisoned")
            .elapsed
            .get(phase)
            .copied()
            .unwrap_or_default()
    }
}

impl<S> tracing_subscriber::Layer<S> for PhaseTimings
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fn enabled(&self, metadata: &tracing::Metadata<'_>, _ctx: Context<'_, S>) -> bool {
        TRACKED_PHASES.contains(&metadata.name())
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        let name = span.metadata().name();
        let Some(&phase) = TRACKED_PHASES.iter().find(|&&phase| phase == name) else {
            return;
        };
        self.state
            .lock()
            .expect("phase timing lock must not be poisoned")
            .active
            .insert(id.clone(), (phase, Instant::now()));
    }

    fn on_exit(&self, id: &Id, _ctx: Context<'_, S>) {
        let mut state = self
            .state
            .lock()
            .expect("phase timing lock must not be poisoned");
        let Some((phase, start)) = state.active.remove(id) else {
            return;
        };
        *state.elapsed.entry(phase).or_default() += start.elapsed();
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Base-2 logarithm of the number of logical values.
    #[arg(short = 'd', long, default_value = "20")]
    log_elements: usize,

    /// Number of binary bit-plane witness wires per logical value.
    #[arg(short = 'b', long, default_value = "2")]
    bit_width: usize,

    /// Base-2 logarithm of the inverse Reed-Solomon rate.
    #[arg(long, default_value = "1")]
    log_inv_rate: usize,

    /// Number of complete witness-generation and proving samples.
    #[arg(long, default_value = "1")]
    prover_samples: usize,

    /// Number of verifier warmup runs excluded from the reported time.
    #[arg(long, default_value = "50")]
    verifier_warmups: usize,

    /// Number of verifier runs used to report median, mean, and p95 time.
    #[arg(long, default_value = "1001")]
    verifier_samples: usize,
}

#[derive(Clone)]
struct BitPlaneInputs {
    planes: Vec<Wire>,
}

fn main() {
    let args = Args::parse();
    let phase_timings = PhaseTimings::default();
    tracing::subscriber::set_global_default(
        tracing_subscriber::registry().with(phase_timings.clone()),
    )
    .expect("the benchmark must install its phase timing subscriber once");
    assert!(
        args.log_elements >= LOG_WORD_BITS,
        "log_elements must be at least {LOG_WORD_BITS} because one Word packs 64 elements"
    );
    assert!(args.log_elements < usize::BITS as usize);
    assert!(
        matches!(args.bit_width, 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128),
        "bit_width must be one of 1, 2, 4, 8, 16, 32, 64, or 128"
    );
    assert!(args.prover_samples > 0, "prover_samples must be positive");
    assert!(
        args.verifier_samples > 0,
        "verifier_samples must be positive"
    );

    let expected_threads = env::var("RAYON_NUM_THREADS")
        .expect("RAYON_NUM_THREADS must be set for a reproducible benchmark")
        .parse::<usize>()
        .expect("RAYON_NUM_THREADS must be a positive integer");
    assert!(expected_threads > 0, "RAYON_NUM_THREADS must be positive");
    let rayon_threads = rayon::current_num_threads();
    assert_eq!(
        rayon_threads, expected_threads,
        "the initialized Rayon pool does not match RAYON_NUM_THREADS"
    );

    let log_instances = args.log_elements - LOG_WORD_BITS;
    let n_elements = 1usize << args.log_elements;
    let n_instances = 1usize << log_instances;
    assert_eq!(
        n_instances
            .checked_mul(Word::BITS)
            .expect("the packed element count must fit usize"),
        n_elements,
        "the packed bit planes must represent exactly 2^log_elements values"
    );
    let raw_witness_bytes = n_elements
        .checked_mul(args.bit_width)
        .expect("the logical witness bit length must fit usize")
        / 8;

    let setup_start = Instant::now();
    let (circuit, inputs) = build_commitment_circuit(args.bit_width);
    let mut constraint_system = circuit.constraint_system().clone();
    assert_eq!(
        constraint_system.value_vec_layout.n_witness, args.bit_width,
        "every bit-plane witness must remain in the committed trace"
    );
    assert_eq!(
        constraint_system.n_and_constraints()
            + constraint_system.n_imul_constraints()
            + constraint_system.n_bmul_constraints(),
        0,
        "the commitment benchmark must not add arithmetic constraints"
    );
    constraint_system
        .validate_and_prepare()
        .expect("the short-bitwidth commitment circuit must be valid");
    let prepared_constraints = constraint_system.n_and_constraints()
        + constraint_system.n_imul_constraints()
        + constraint_system.n_bmul_constraints();
    let verifier = Verifier::setup(&constraint_system, log_instances, args.log_inv_rate);
    let prover = Prover::<OptimalPackedB128>::setup(&verifier);
    let setup_time = setup_start.elapsed();

    let mut witness_time = Duration::ZERO;
    let mut prove_time = Duration::ZERO;
    let mut prepare_trace_time = Duration::ZERO;
    let mut commit_trace_time = Duration::ZERO;
    let mut pcs_opening_core_time = Duration::ZERO;
    let mut proof_bytes = Vec::new();

    for _ in 0..args.prover_samples {
        let witness_start = Instant::now();
        let table = ValueTable::populate_parallel(&circuit, log_instances, |i, filler| {
            fill_instance(&inputs, i, filler)
        })
        .expect("the deterministic bit-plane witness must satisfy the circuit");
        witness_time += witness_start.elapsed();

        phase_timings.reset();
        let prove_start = Instant::now();
        let mut transcript = ProverTranscript::new(StdChallenger::default());
        prover.prove(&table, &mut transcript);
        proof_bytes = transcript.finalize();
        prove_time += prove_start.elapsed();
        prepare_trace_time += phase_timings.elapsed("Prepare trace");
        commit_trace_time += phase_timings.elapsed("Commit trace");
        pcs_opening_core_time += phase_timings.elapsed("PCS opening");
        black_box(&proof_bytes);
    }

    verify_proof(&verifier, proof_bytes.clone());
    for _ in 0..args.verifier_warmups {
        verify_proof(&verifier, proof_bytes.clone());
    }

    let verifier_proofs = (0..args.verifier_samples)
        .map(|_| proof_bytes.clone())
        .collect::<Vec<_>>();
    let mut verifier_times = Vec::with_capacity(args.verifier_samples);
    for proof in verifier_proofs {
        let verifier_start = Instant::now();
        verify_proof(&verifier, proof);
        verifier_times.push(verifier_start.elapsed());
    }
    verifier_times.sort_unstable();
    let verifier_time = verifier_times[verifier_times.len() / 2];
    let verifier_mean_time =
        verifier_times.iter().copied().sum::<Duration>() / args.verifier_samples as u32;
    let verifier_p95_index = (verifier_times.len() * 95).div_ceil(100) - 1;
    let verifier_p95_time = verifier_times[verifier_p95_index];

    let witness_time = witness_time / args.prover_samples as u32;
    let prove_time = prove_time / args.prover_samples as u32;
    let prepare_trace_time = prepare_trace_time / args.prover_samples as u32;
    let commit_trace_time = commit_trace_time / args.prover_samples as u32;
    let pcs_commit_time = prepare_trace_time + commit_trace_time;
    let pcs_opening_core_time = pcs_opening_core_time / args.prover_samples as u32;
    let pcs_open_time = prove_time
        .checked_sub(pcs_commit_time)
        .expect("the measured PCS phases must fit inside total proving time");
    let prover_time = witness_time + prove_time;
    let total_time = setup_time + prover_time;

    println!("Binius64 packed short-bitwidth commitment benchmark");
    println!("  values: {n_elements} (2^{})", args.log_elements);
    println!("  bit width: {}", args.bit_width);
    println!(
        "  representation: {} BinaryField1b bit-plane witness wires",
        args.bit_width
    );
    println!("  packed instances: {n_instances} (2^{log_instances})");
    println!("  committed wires: {}", args.bit_width);
    println!("  raw witness bytes: {raw_witness_bytes}");
    println!("  prepared padding constraints: {prepared_constraints}");
    println!("  Rayon threads: {rayon_threads}");
    println!("  setup time: {:.6} s", setup_time.as_secs_f64());
    println!("  witness generation: {:.6} s", witness_time.as_secs_f64());
    println!("  PCS commit: {:.6} s", pcs_commit_time.as_secs_f64());
    println!(
        "  PCS opening/reduction: {:.6} s",
        pcs_open_time.as_secs_f64()
    );
    println!(
        "  PCS opening core: {:.6} s",
        pcs_opening_core_time.as_secs_f64()
    );
    println!("  PCS prover total: {:.6} s", prove_time.as_secs_f64());
    println!("  prover total: {:.6} s", prover_time.as_secs_f64());
    println!("  setup + prover total: {:.6} s", total_time.as_secs_f64());
    println!("  proof size: {} B", proof_bytes.len());
    println!(
        "  verifier time (median): {:.6} ms",
        verifier_time.as_secs_f64() * 1_000.0
    );
    println!(
        "  verifier time (mean): {:.6} ms",
        verifier_mean_time.as_secs_f64() * 1_000.0
    );
    println!(
        "  verifier time (p95): {:.6} ms",
        verifier_p95_time.as_secs_f64() * 1_000.0
    );
    println!("  verifier warmups: {}", args.verifier_warmups);
    println!("  verifier samples: {}", args.verifier_samples);
    println!("  verification: passed");
    println!(
        "BINIUS_SHORT_RESULT,log_elements={},elements={},bits_per_element={},raw_witness_b={},log_instances={},instances={},committed_wires={},prepared_constraints={},threads={},setup_s={:.9},witness_s={:.9},pcs_prepare_trace_s={:.9},pcs_commit_trace_s={:.9},pcs_commit_s={:.9},pcs_opening_core_s={:.9},pcs_open_s={:.9},pcs_prover_total_s={:.9},prove_s={:.9},prover_total_s={:.9},total_s={:.9},proof_size_b={},verifier_ms={:.9},verifier_mean_ms={:.9},verifier_p95_ms={:.9},verifier_warmups={},verifier_samples={},verifier_stat=median,verified=true",
        args.log_elements,
        n_elements,
        args.bit_width,
        raw_witness_bytes,
        log_instances,
        n_instances,
        args.bit_width,
        prepared_constraints,
        rayon_threads,
        setup_time.as_secs_f64(),
        witness_time.as_secs_f64(),
        prepare_trace_time.as_secs_f64(),
        commit_trace_time.as_secs_f64(),
        pcs_commit_time.as_secs_f64(),
        pcs_opening_core_time.as_secs_f64(),
        pcs_open_time.as_secs_f64(),
        prove_time.as_secs_f64(),
        prove_time.as_secs_f64(),
        prover_time.as_secs_f64(),
        total_time.as_secs_f64(),
        proof_bytes.len(),
        verifier_time.as_secs_f64() * 1_000.0,
        verifier_mean_time.as_secs_f64() * 1_000.0,
        verifier_p95_time.as_secs_f64() * 1_000.0,
        args.verifier_warmups,
        args.verifier_samples,
    );
}

fn build_commitment_circuit(bit_width: usize) -> (Circuit, BitPlaneInputs) {
    let builder = CircuitBuilder::new();
    let planes = (0..bit_width)
        .map(|_| {
            let wire = builder.add_witness();
            builder.force_commit(wire);
            wire
        })
        .collect();

    (builder.build(), BitPlaneInputs { planes })
}

fn fill_instance(
    inputs: &BitPlaneInputs,
    instance: usize,
    filler: &mut BatchWitnessFiller<'_, '_>,
) {
    let seed = splitmix64(instance as u64);
    for (plane, wire) in inputs.planes.iter().enumerate() {
        let plane_seed = (plane as u64).wrapping_mul(0x243f_6a88_85a3_08d3);
        filler[*wire] = Word(splitmix64(seed ^ plane_seed ^ 0x1319_8a2e_0370_7344));
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn verify_proof(verifier: &Verifier, proof_bytes: Vec<u8>) {
    let mut transcript = VerifierTranscript::new(StdChallenger::default(), proof_bytes);
    verifier
        .verify(&mut transcript)
        .expect("the generated proof must verify");
    transcript
        .finalize()
        .expect("the verifier must consume the complete proof");
}
