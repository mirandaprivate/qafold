use std::{
    env,
    io::{self, Write},
    time::{Duration, Instant},
};

use ark_std::rand::{rngs::StdRng, SeedableRng};
use brakefold::{
    qafold::{QAFOLD_RECURSIVE_INDEX, QAFOLD_TOP_INDEX},
    qafold_short::{Mersenne127, ShortBaseField, ShortExtensionField, ShortQaDecideSetupMode},
    qafold_short_nonacc::{ShortQaNonaccPC, ShortQaNonaccProof},
};
use p3_goldilocks::Goldilocks;
use p3_mersenne_31::Mersenne31;
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const DEFAULT_LOG_WITNESS: usize = 30;
const DEFAULT_EXTENSION_COLUMNS: usize = 64;
const DEFAULT_INDEX: usize = QAFOLD_TOP_INDEX;
const DEFAULT_SECURITY_BITS: usize = 100;
const SETUP_SEED: u64 = 0x5141_5348_4f52_5431;
const POINT_SEED: u64 = 0x504f_494e_542d_5348;

#[derive(Clone, Copy, Debug)]
struct VerifyConfig {
    warmups: usize,
    samples: usize,
    batch_size: usize,
}

#[derive(Debug)]
struct DurationStats {
    min: Duration,
    median: Duration,
    max: Duration,
}

#[derive(Debug)]
struct QuerySummary {
    indices: Vec<usize>,
    counts: Vec<usize>,
    merged_counts: Vec<usize>,
    qa_distances: String,
    qa_log2_failure_bounds: String,
    effective_distances: String,
}

fn main() {
    let single_log = env_usize("LOG_WITNESS");
    let log_min = env_usize("LOG_MIN_SIZE")
        .or(single_log)
        .unwrap_or(DEFAULT_LOG_WITNESS);
    let log_max = env_usize("LOG_MAX_SIZE").or(single_log).unwrap_or(log_min);
    let log_step = parse_env("LOG_STEP", 1);
    let extension_columns = parse_env("QAFOLD_COLUMNS", DEFAULT_EXTENSION_COLUMNS);
    let index = parse_env("QAFOLD_INDEX", DEFAULT_INDEX);
    let recursive_index = parse_env("QAFOLD_RECURSIVE_INDEX", QAFOLD_RECURSIVE_INDEX);
    assert!(matches!(recursive_index, 2 | 4), "QAFOLD_RECURSIVE_INDEX must be 2 or 4");
    let security_bits = parse_env("SHORT_SECURITY_BITS", DEFAULT_SECURITY_BITS);
    let verify = VerifyConfig {
        warmups: parse_env("QAFOLD_SHORT_VERIFY_WARMUPS", 0),
        samples: parse_env("QAFOLD_SHORT_VERIFY_SAMPLES", 1),
        batch_size: parse_env("QAFOLD_SHORT_VERIFY_BATCH_SIZE", 1),
    };
    let field_filter =
        env::var("SHORT_FIELD").unwrap_or_else(|_| "mersenne127".to_string());

    assert!(
        log_max >= log_min,
        "LOG_MAX_SIZE must be at least LOG_MIN_SIZE"
    );
    assert!(log_step > 0, "LOG_STEP must be positive");
    assert!(
        verify.samples > 0,
        "QAFOLD_SHORT_VERIFY_SAMPLES must be positive"
    );
    assert!(
        verify.batch_size > 0,
        "QAFOLD_SHORT_VERIFY_BATCH_SIZE must be positive"
    );
    let _ =
        u32::try_from(verify.batch_size).expect("QAFOLD_SHORT_VERIFY_BATCH_SIZE must fit in u32");

    println!(
        "Authenticated short-prime QAFold merged non-accumulated opening-plus-Decide benchmark"
    );
    println!("sizes=2^{log_min}..2^{log_max} step={log_step}");
    println!("field_filter={field_filter}");
    println!("extension_columns={extension_columns}");
    println!("qa_top_index={index}");
    println!("qa_recursive_index={recursive_index}");
    println!("hash_suite=blake3");
    println!("security_bits={security_bits}");
    println!(
        "verifier_warmups={} verifier_samples={} verifier_batch_size={}",
        verify.warmups, verify.samples, verify.batch_size
    );
    println!(
        "RAYON_NUM_THREADS={} rayon_workers={}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
        rayon_workers()
    );
    println!(
        "scope=authenticated QAFold with recursive switching and Decide merged per level: one transcript, one dynamic carry commitment per level, and one shared row-sampling pass that compresses the witness carry together with the setup-committed H columns"
    );
    println!(
        "distance_model=Mersenne127 uses two top rate-1/2 levels, finite-length QA bounds, direct interleaving with zero RF proximity layers, and no slack; other fields use one top rate-1/2 level; remaining levels have rate 1/{recursive_index}; Mersenne31 and Goldilocks use direct interleaving and Appendix B.8 bounds with an 8-bit per-event reserve; Prime65521 retains its entropy-distance model"
    );
    println!(
        "setup, witness generation, proof serialization, and proof parsing are reported separately"
    );
    println!(
        "QAFOLD_SHORT_NONACC_CSV_HEADER,log_2 p,Label num,num,Commit time(s),Opening+Decide time (s),Proof size (KiB),Verifier time (ms),Field,Provenance,Threads,Query and RF security bits,Extension degree,Setup time(s),Serialize time(s),Parse time(s),Opening queries top-to-bottom,QA selected distance top-to-bottom,QA code-generation log2 failure upper bound top-to-bottom,Effective proximity distance top-to-bottom,Decide queries top-to-bottom,H claims discharged by Decide"
    );
    flush_stdout();

    let mut ran_any = false;
    for log_witness in (log_min..=log_max).step_by(log_step) {
        let log_witness_u32 =
            u32::try_from(log_witness).expect("witness-size logarithm must fit in u32");
        let witness_size = 1usize
            .checked_shl(log_witness_u32)
            .expect("witness size does not fit usize");
        if field_selected(&field_filter, &["prime65521", "f65521", "65521"]) {
            println!();
            println!(
                "run_skipped field=Prime65521 witness=2^{log_witness} reason=nonacc_requires_direct_interleaved_setup_mode"
            );
            flush_stdout();
            ran_any = true;
        }
        if field_selected(&field_filter, &["mersenne31", "m31"]) {
            run_one::<Mersenne31>(
                log_witness,
                witness_size,
                extension_columns,
                index,
                recursive_index,
                security_bits,
                verify,
            );
            ran_any = true;
        }
        if field_selected(&field_filter, &["mersenne127", "m127"]) {
            run_one::<Mersenne127>(
                log_witness,
                witness_size,
                extension_columns,
                index,
                recursive_index,
                security_bits,
                verify,
            );
            ran_any = true;
        }
        if field_selected(&field_filter, &["goldilocks", "goldilocks64"]) {
            run_one::<Goldilocks>(
                log_witness,
                witness_size,
                extension_columns,
                index,
                recursive_index,
                security_bits,
                verify,
            );
            ran_any = true;
        }
    }
    assert!(
        ran_any,
        "SHORT_FIELD must select prime65521, mersenne31, goldilocks, mersenne127, or all"
    );
}

fn run_one<B: ShortBaseField>(
    log_witness: usize,
    witness_size: usize,
    extension_columns: usize,
    index: usize,
    recursive_index: usize,
    security_bits: usize,
    verify_config: VerifyConfig,
) {
    println!();
    println!(
        "run_start field={} witness=2^{}={} modulus={} extension_degree={} decide_setup_mode={:?}",
        B::NAME,
        log_witness,
        witness_size,
        B::MODULUS,
        B::EXTENSION_DEGREE,
        B::DECIDE_SETUP_MODE,
    );
    flush_stdout();

    let pc = ShortQaNonaccPC::<B>::new_with_recursive_index(witness_size, extension_columns, index, recursive_index, security_bits)
        .expect("short QAFold nonacc PCS parameters should be valid");
    let mut rng = StdRng::seed_from_u64(SETUP_SEED ^ log_witness as u64 ^ B::MODULUS as u64);
    let setup_start = Instant::now();
    let (pp, setup_commitments) = pc
        .setup(&mut rng)
        .expect("short QAFold nonacc setup should succeed");
    let setup_time = setup_start.elapsed();

    let query_summary = query_and_distance_summary(&pp.sequence, security_bits);
    if B::NONZERO_QA_SAMPLING {
        let code = pp
            .sequence
            .top_code()
            .expect("the top QA code should exist");
        let internal_bits = code.query_security_bits(security_bits).unwrap();
        let codegen_sum: f64 = pp
            .sequence
            .codes()
            .iter()
            .map(|code| {
                code.proximity_distance_bound(security_bits)
                    .unwrap()
                    .log2_failure_probability
                    .exp2()
            })
            .sum();
        println!(
            "qa_distance_certificate=appendix_b8_nonzero_frequency_systematic internal_codegen_bits={internal_bits} internal_query_bits={internal_bits} log2_codegen_union_bound={:.9} scope=code_generation_and_row_sampling_transcript_errors_separate",
            codegen_sum.log2(),
        );
    }
    println!(
        "setup_completed time={:.6}s levels={} qa_indices_top_to_bottom={} top_opening_queries_top_to_bottom={} merged_round_queries_top_to_bottom={} qa_selected_distances_top_to_bottom={} qa_codegen_log2_failure_bounds_top_to_bottom={} effective_distances_top_to_bottom={}",
        setup_time.as_secs_f64(),
        pp.sequence.codes().len(),
        join_usize(&query_summary.indices),
        join_usize(&query_summary.counts),
        join_usize(&query_summary.merged_counts),
        query_summary.qa_distances,
        query_summary.qa_log2_failure_bounds,
        query_summary.effective_distances
    );
    flush_stdout();

    let point = build_point::<B>(log_witness);
    let witness_mode = env::var("SHORT_WITNESS").unwrap_or_else(|_| "random".into());
    assert!(matches!(witness_mode.as_str(), "index" | "random"), "SHORT_WITNESS must be index or random");
    println!("witness_mode={witness_mode}");
    let (commitment, cache, commit_time, witness_generation_time) = if log_witness >= 32 && witness_mode == "index" {
        println!(
            "witness_materialization skipped=true reason=commit_index_witness_avoids_duplicate_base_buffer log_witness={log_witness}"
        );
        flush_stdout();
        let witness_generation_time = Duration::from_secs(0);
        println!(
            "witness_and_point_generated time={:.6}s",
            witness_generation_time.as_secs_f64()
        );
        flush_stdout();
        let commit_start = Instant::now();
        let (commitment, cache) = pc
            .commit_index_witness(&pp)
            .expect("short QAFold nonacc index commitment should succeed");
        let commit_time = commit_start.elapsed();
        println!(
            "commit_completed time={:.6}s root={}",
            commit_time.as_secs_f64(),
            digest_hex(&commitment.root)
        );
        flush_stdout();
        (commitment, cache, commit_time, witness_generation_time)
    } else {
        let witness_start = Instant::now();
        let witness = build_witness::<B>(witness_size, &witness_mode);
        let witness_generation_time = witness_start.elapsed();
        println!(
            "witness_and_point_generated time={:.6}s",
            witness_generation_time.as_secs_f64()
        );
        flush_stdout();
        let commit_start = Instant::now();
        let (commitment, cache) = pc
            .commit_owned(&pp, witness)
            .expect("short QAFold nonacc commitment should succeed");
        let commit_time = commit_start.elapsed();
        println!(
            "commit_completed time={:.6}s root={}",
            commit_time.as_secs_f64(),
            digest_hex(&commitment.root)
        );
        flush_stdout();
        (commitment, cache, commit_time, witness_generation_time)
    };
    let _ = witness_generation_time;

    // Inspect actual huge-page backing after the Commit timer has stopped.
    // This diagnostic does not touch the witness, codeword, or transcript.
    #[cfg(target_os = "linux")]
    if env::var("QA_COMMIT_PROFILE").as_deref() == Ok("1") {
        if let Ok(rollup) = std::fs::read_to_string("/proc/self/smaps_rollup") {
            for line in rollup.lines().filter(|line| {
                line.starts_with("Rss:") || line.starts_with("AnonHugePages:")
            }) {
                println!("[qa-memory] after_commit outside_prover_timer {line}");
            }
        }
    }

    let open_start = Instant::now();
    let (claimed_value, proof) = pc
        .open(&pp, &setup_commitments, &commitment, &point, cache)
        .expect("merged nonacc opening should succeed");
    let open_time = open_start.elapsed();
    let element_bytes = B::Extension::canonical_byte_len();
    let mut point_bytes = vec![0u8; point.len() * element_bytes];
    for (coordinate, bytes) in point.iter().zip(point_bytes.chunks_exact_mut(element_bytes)) {
        ShortExtensionField::<B>::write_canonical_bytes(*coordinate, bytes)
            .expect("opening point should have a canonical encoding");
    }
    let mut value_bytes = vec![0u8; element_bytes];
    ShortExtensionField::<B>::write_canonical_bytes(claimed_value, &mut value_bytes)
        .expect("claimed value should have a canonical encoding");
    println!("statement point={} value={}", digest_hex(&point_bytes), digest_hex(&value_bytes));

    let h_claims_merged = pp.sequence.codes().len().saturating_sub(1);
    let proof_query_counts = proof.round_query_counts();
    let mut expected_counts = Vec::with_capacity(1 + query_summary.merged_counts.len());
    expected_counts.push(query_summary.counts[0]);
    expected_counts.extend_from_slice(&query_summary.merged_counts);
    assert_eq!(
        proof_query_counts, expected_counts,
        "proof query counts must match the top opening row count followed by the merged per-level row counts"
    );
    assert_eq!(
        proof.rounds.len(),
        h_claims_merged,
        "the merged chain must contain exactly one round for every non-base level"
    );
    println!(
        "merged_open_completed time={:.6}s queries_top_to_bottom={} h_claims_merged_inline={}",
        open_time.as_secs_f64(),
        join_usize(&proof_query_counts),
        h_claims_merged
    );
    flush_stdout();

    let proof_bytes_len = proof.encoded_len();
    let serialize_start = Instant::now();
    let proof_bytes = proof
        .to_bytes()
        .expect("merged nonacc proof serialization should succeed");
    let serialize_time = serialize_start.elapsed();
    let proof_digest = blake3::hash(&proof_bytes).to_hex().to_string();
    assert_eq!(
        proof_bytes.len(),
        proof_bytes_len,
        "reported proof length must equal the canonical wire length"
    );
    drop(proof);

    let parse_start = Instant::now();
    let proof = ShortQaNonaccProof::<B>::from_bytes(&proof_bytes)
        .expect("canonical merged nonacc proof should parse");
    let parse_time = parse_start.elapsed();
    drop(proof_bytes);

    println!(
        "proof_wire bytes={} kib={:.6} serialize={:.6}s parse={:.6}s",
        proof_bytes_len,
        proof_bytes_len as f64 / 1024.0,
        serialize_time.as_secs_f64(),
        parse_time.as_secs_f64()
    );
    flush_stdout();

    for _ in 0..verify_config.warmups {
        assert!(
            pc.verify(
                &pp,
                &setup_commitments,
                &commitment,
                &point,
                claimed_value,
                &proof
            )
            .expect("merged nonacc verifier warmup should complete"),
            "merged nonacc verifier warmup rejected the proof"
        );
    }

    let mut accepted = true;
    let mut verifier_samples = Vec::with_capacity(verify_config.samples);
    let batch_size_u32 =
        u32::try_from(verify_config.batch_size).expect("verifier batch size must fit in u32");
    for _ in 0..verify_config.samples {
        let batch_start = Instant::now();
        for _ in 0..verify_config.batch_size {
            accepted &= pc
                .verify(
                    &pp,
                    &setup_commitments,
                    &commitment,
                    &point,
                    claimed_value,
                    &proof,
                )
                .expect("merged nonacc verification should complete");
        }
        verifier_samples.push(batch_start.elapsed() / batch_size_u32);
    }
    assert!(
        accepted,
        "merged nonacc verifier rejected the canonical proof"
    );
    let verifier = duration_stats(&verifier_samples);
    println!(
        "verification_completed median={:.6}s min={:.6}s max={:.6}s samples={} batch_size={} result={accepted}",
        verifier.median.as_secs_f64(),
        verifier.min.as_secs_f64(),
        verifier.max.as_secs_f64(),
        verify_config.samples,
        verify_config.batch_size
    );
    println!("h_claims_merged_inline={h_claims_merged}");

    let message_lengths: Vec<_> = pp.sequence.codes().iter().rev().map(|code| code.message_len()).collect();
    let codeword_lengths: Vec<_> = pp.sequence.codes().iter().rev().map(|code| code.codeword_len().expect("codeword length should fit")).collect();
    println!(
        concat!(
            "QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,{{",
            "\"schema\":1,\"field\":\"{field}\",\"log_witness\":{log_witness},",
            "\"witness_mode\":\"{witness_mode}\",",
            "\"witness_size\":{witness_size},\"extension_columns\":{extension_columns},",
            "\"qa_top_index\":{index},\"qa_recursive_index\":{recursive_index},",
            "\"qa_indices_top_to_bottom\":{indices:?},",
            "\"qa_message_lengths_top_to_bottom\":{message_lengths:?},",
            "\"qa_codeword_lengths_top_to_bottom\":{codeword_lengths:?},",
            "\"query_security_bits\":{security_bits},\"threads\":{threads},",
            "\"commit_s\":{commit:.9},\"opening_decide_s\":{opening:.9},\"prover_s\":{prover:.9},",
            "\"proof_bytes\":{proof_bytes},\"verifier_s\":{verifier:.9},\"accepted\":{accepted},",
            "\"proof_blake3\":\"{proof_digest}\",",
            "\"verifier_min_s\":{verifier_min:.9},\"verifier_max_s\":{verifier_max:.9},",
            "\"cross_instance_accumulator_update_measured\":false,",
            "\"verifier_warmups\":{warmups},\"verifier_samples\":{samples},\"verifier_batch_size\":{batch_size},",
            "\"canonical_proofs_parsed_before_verification\":true,",
            "\"setup_witness_generation_serialization_parsing_in_prover_time\":false",
            "}}"
        ),
        field = B::NAME, log_witness = log_witness, witness_size = witness_size, witness_mode = witness_mode,
        extension_columns = extension_columns, index = index, recursive_index = recursive_index,
        indices = &query_summary.indices, message_lengths = message_lengths, codeword_lengths = codeword_lengths,
        security_bits = security_bits, threads = rayon_workers(), commit = commit_time.as_secs_f64(),
        opening = open_time.as_secs_f64(), prover = (commit_time + open_time).as_secs_f64(),
        proof_bytes = proof_bytes_len, proof_digest = proof_digest, verifier = verifier.median.as_secs_f64(), accepted = accepted,
        verifier_min = verifier.min.as_secs_f64(), verifier_max = verifier.max.as_secs_f64(),
        warmups = verify_config.warmups, samples = verify_config.samples, batch_size = verify_config.batch_size,
    );

    let provenance = match B::DECIDE_SETUP_MODE {
        ShortQaDecideSetupMode::DirectInterleavedV1 if B::FINITE_LENGTH_PROXIMITY => "measured_authenticated_merged_nonacc_opening_plus_decide_single_transcript_mersenne127_two_top_half_rate_finite_length_qa_direct_interleaved_h_one_column_carry_no_rf_t",
        ShortQaDecideSetupMode::DirectInterleavedV1 => "measured_authenticated_merged_nonacc_opening_plus_decide_single_transcript_short_bitwidth_top_rate_half_recursive_rate_quarter_direct_interleaved_h_one_column_carry_no_rf_t",
        ShortQaDecideSetupMode::RfV1 => "measured_authenticated_merged_nonacc_opening_plus_decide_single_transcript_mersenne127_two_top_half_rate_finite_length_qa_rf",
    };
    let provenance = if recursive_index == 2 {
        format!("{}_all_levels_inverse_rate2", provenance
            .replace("two_top_half_rate", "all_levels_half_rate")
            .replace("top_rate_half_recursive_rate_quarter", "all_levels_half_rate"))
    } else {
        provenance.to_string()
    };
    let provenance = if B::NONZERO_QA_SAMPLING {
        format!("{provenance}_b8_nonzero_frequency_distance_slack8")
    } else {
        provenance.to_string()
    };
    println!(
        "QAFOLD_SHORT_NONACC_CSV,{:.13},$2^{{{log_witness}}}$,{witness_size},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{:.6},{:.6},{:.6},{},{},{},{},{},{}",
        (B::MODULUS as f64).log2(),
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        proof_bytes_len as f64 / 1024.0,
        verifier.median.as_secs_f64() * 1000.0,
        B::NAME,
        provenance,
        rayon_workers(),
        security_bits,
        B::EXTENSION_DEGREE,
        setup_time.as_secs_f64(),
        serialize_time.as_secs_f64(),
        parse_time.as_secs_f64(),
        join_usize(&query_summary.counts),
        query_summary.qa_distances,
        query_summary.qa_log2_failure_bounds,
        query_summary.effective_distances,
        join_usize(&query_summary.merged_counts),
        h_claims_merged,
    );
    flush_stdout();
}

fn build_witness<B: ShortBaseField>(witness_size: usize, mode: &str) -> Vec<B> {
    // Keep exactly N raw, column-major field elements. No parity capacity,
    // encoding, permutation, hashes or commitment setup are prepared here.
    #[cfg(feature = "parallel")]
    let mut witness = if std::any::TypeId::of::<B>() == std::any::TypeId::of::<Mersenne127>()
        && witness_size >= 1 << 25
        && env::var("QA_INPUT_HUGEPAGES").as_deref() != Ok("0")
    {
        let mut input = brakefold::qafold_row_major::buffer_with_capacity(witness_size);
        (0..witness_size).into_par_iter().map(|_| B::zero()).collect_into_vec(&mut input);
        input
    } else {
        vec![B::zero(); witness_size]
    };
    #[cfg(not(feature = "parallel"))]
    let mut witness = vec![B::zero(); witness_size];
    if mode == "random" {
        // Fixed chunks and independent seeds make full-width sampling reproducible
        // across worker counts. Input generation remains outside prover timing.
        let fill = |(chunk_index, chunk): (usize, &mut [B])| {
            let mut rng = StdRng::seed_from_u64(
                0x5141_5241_4e44_4f4d ^ witness_size as u64 ^ chunk_index as u64,
            );
            for value in chunk {
                *value = B::sample_uniform(&mut rng);
            }
        };
        #[cfg(feature = "parallel")]
        witness.par_chunks_mut(1 << 16).enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        witness.chunks_mut(1 << 16).enumerate().for_each(fill);
        return witness;
    }
    #[cfg(feature = "parallel")]
    witness
        .par_iter_mut()
        .enumerate()
        .for_each(|(index, value)| *value = B::from_u64(index as u64 + 1));
    #[cfg(not(feature = "parallel"))]
    witness
        .iter_mut()
        .enumerate()
        .for_each(|(index, value)| *value = B::from_u64(index as u64 + 1));
    witness
}

fn build_point<B: ShortBaseField>(log_witness: usize) -> Vec<B::Extension> {
    if B::MODULUS > u64::MAX as u128 {
        let mut rng = StdRng::seed_from_u64(POINT_SEED);
        return (0..log_witness)
            .map(|_| B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut rng)))
            .collect();
    }
    (0..log_witness)
        .map(|coordinate| {
            B::Extension::from_basis_coefficients_fn(|basis| {
                B::from_u64(mix64(
                    POINT_SEED ^ ((coordinate as u64) << 32) ^ basis as u64,
                ))
            })
        })
        .collect()
}

fn query_and_distance_summary<B: ShortBaseField>(
    sequence: &brakefold::qafold_short::ShortQaFold<B>,
    security_bits: usize,
) -> QuerySummary {
    let mut indices = Vec::with_capacity(sequence.codes().len());
    let mut queries = Vec::with_capacity(sequence.codes().len());
    let mut merged_queries = Vec::with_capacity(sequence.codes().len().saturating_sub(1));
    let mut qa_distances = Vec::with_capacity(sequence.codes().len());
    let mut qa_log2_failure_bounds = Vec::with_capacity(sequence.codes().len());
    let mut effective_distances = Vec::with_capacity(sequence.codes().len());
    let effective_rf_layers = sequence.proximity_rf_layers();
    for level in (0..sequence.codes().len()).rev() {
        let code = &sequence.codes()[level];
        indices.push(code.index());
        let available_rows = code
            .codeword_len()
            .expect("short QA codeword length should fit");
        queries.push(
            code.num_queries(security_bits, effective_rf_layers, available_rows)
                .expect("short QA query count should be defined"),
        );
        let entropy_bound = code
            .proximity_distance_bound(security_bits)
            .expect("the selected QA distance should be certified");
        qa_distances.push(format!("{:.12}", entropy_bound.relative_distance));
        qa_log2_failure_bounds.push(format!(
            "{:.6}",
            entropy_bound.log2_failure_probability.min(0.0)
        ));
        effective_distances.push(format_distance(
            code.distance_after_rf(security_bits, effective_rf_layers)
                .map(|bound| bound.relative_distance),
            "effective QA proximity",
        ));
    }
    for level in (1..sequence.codes().len()).rev() {
        let target = &sequence.codes()[level - 1];
        let available_rows = if B::DECIDE_SETUP_MODE == ShortQaDecideSetupMode::DirectInterleavedV1 {
            target.codeword_len().expect("direct target codeword length should fit")
        } else {
            target.codeword_len()
                .and_then(|rows| rows.checked_mul(sequence.switch_ratio()).ok_or(Error::EncodingError))
                .expect("RF source codeword length should fit")
        };
        merged_queries.push(
            target
                .num_queries(security_bits, effective_rf_layers, available_rows)
                .expect("merged round query count should be defined"),
        );
    }
    QuerySummary {
        indices,
        counts: queries,
        merged_counts: merged_queries,
        qa_distances: qa_distances.join("/"),
        qa_log2_failure_bounds: qa_log2_failure_bounds.join("/"),
        effective_distances: effective_distances.join("/"),
    }
}

fn format_distance(result: Result<f64, Error>, label: &str) -> String {
    match result {
        Ok(distance) => format!("{distance:.12}"),
        Err(Error::InvalidParameters(_)) => "vacuous".to_string(),
        Err(error) => panic!("{label} distance calculation failed: {error:?}"),
    }
}

fn duration_stats(samples: &[Duration]) -> DurationStats {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    DurationStats {
        min: sorted[0],
        median: sorted[sorted.len() / 2],
        max: sorted[sorted.len() - 1],
    }
}

fn field_selected(filter: &str, aliases: &[&str]) -> bool {
    filter.split(',').map(str::trim).any(|candidate| {
        candidate.eq_ignore_ascii_case("all")
            || aliases
                .iter()
                .any(|alias| candidate.eq_ignore_ascii_case(alias))
    })
}

fn join_usize(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("/")
}

fn parse_env(name: &str, default: usize) -> usize {
    env_usize(name).unwrap_or(default)
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name).ok().map(|value| {
        value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be an integer"))
    })
}

fn digest_hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[inline]
fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn rayon_workers() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

fn flush_stdout() {
    io::stdout().flush().expect("stdout should flush");
}
