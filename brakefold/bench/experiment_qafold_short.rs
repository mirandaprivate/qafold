use std::{
    env,
    io::{self, Write},
    time::{Duration, Instant},
};

use ark_std::rand::{rngs::StdRng, SeedableRng};
use brakefold::{
    qafold::{QAFOLD_RECURSIVE_INDEX, QAFOLD_TOP_INDEX},
    qafold_short::{Prime65521, Mersenne127, ShortBaseField, ShortExtensionField, ShortQaDecideSetupMode},
    qafold_short_pc::{ShortQaDecideProof, ShortQaFoldOpeningProof, ShortQaFoldPC},
};
use p3_goldilocks::Goldilocks;
use p3_mersenne_31::Mersenne31;
use poly_commit::Error;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const DEFAULT_LOG_WITNESS: usize = 30;
const DEFAULT_EXTENSION_COLUMNS: usize = 32;
const DEFAULT_INDEX: usize = QAFOLD_TOP_INDEX;
const DEFAULT_SECURITY_BITS: usize = 100;
const SETUP_SEED: u64 = 0x5141_5348_4f52_5431;
const POINT_SEED: u64 = 0x504f_494e_542d_5348;

#[derive(Clone, Copy, Debug)]
struct VerifyConfig {
    warmups: usize,
    samples: usize,
    batch_size: usize,
    direct_check_max_log: usize,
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
    message_lengths: Vec<usize>,
    codeword_lengths: Vec<usize>,
    counts: Vec<usize>,
    decide_counts: Vec<usize>,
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
    let security_bits = parse_env("SHORT_SECURITY_BITS", DEFAULT_SECURITY_BITS);
    let verify = VerifyConfig {
        warmups: parse_env("QAFOLD_SHORT_VERIFY_WARMUPS", 0),
        samples: parse_env("QAFOLD_SHORT_VERIFY_SAMPLES", 1),
        batch_size: parse_env("QAFOLD_SHORT_VERIFY_BATCH_SIZE", 1),
        direct_check_max_log: parse_env("QAFOLD_SHORT_DIRECT_VERIFY_MAX_LOG", 20),
    };
    let field_filter =
        env::var("SHORT_FIELD").unwrap_or_else(|_| "mersenne31,goldilocks".to_string());

    assert!(
        log_max >= log_min,
        "LOG_MAX_SIZE must be at least LOG_MIN_SIZE"
    );
    assert!(log_step > 0, "LOG_STEP must be positive");
    assert!(
        matches!(recursive_index, 2 | 4),
        "QAFOLD_RECURSIVE_INDEX must be 2 or 4"
    );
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

    println!("Authenticated short-prime QAFold opening plus Decide benchmark");
    println!("sizes=2^{log_min}..2^{log_max} step={log_step}");
    println!("field_filter={field_filter}");
    println!("extension_columns={extension_columns}");
    println!("qa_top_index={index}");
    println!("qa_recursive_index={recursive_index}");
    println!("security_bits={security_bits}");
    println!(
        "verifier_warmups={} verifier_samples={} verifier_batch_size={} direct_verify_max_log={}",
        verify.warmups, verify.samples, verify.batch_size, verify.direct_check_max_log
    );
    println!(
        "RAYON_NUM_THREADS={} rayon_workers={}",
        env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
        rayon_workers()
    );
    println!(
        "scope=authenticated QAFold opening plus full Decide with field-selected direct-interleaved H or merged T||H setup leaves, BLAKE3 hashing, and canonical proof bytes"
    );
    println!(
        "distance_model=Mersenne127 uses two top rate-1/2 levels, finite-length QA bounds, direct interleaving with zero RF proximity layers, and no slack; other fields use one top rate-1/2 level; remaining levels have rate 1/{recursive_index}; Mersenne31 and Goldilocks use direct interleaving and Appendix B.8 bounds with an 8-bit per-event reserve; Prime65521 retains its entropy-distance model"
    );
    println!(
        "setup, witness generation, proof serialization, and proof parsing are reported separately"
    );
    println!(
        "QAFOLD_SHORT_PCS_CSV_HEADER,log_2 p,Label num,num,Commit time(s),Opening+Decide time (s),Proof size (KiB),Verifier time (ms),Field,Provenance,Threads,Query and RF security bits,Extension degree,Setup time(s),Serialize time(s),Parse time(s),Opening queries top-to-bottom,QA selected distance top-to-bottom,QA code-generation log2 failure upper bound top-to-bottom,Effective proximity distance top-to-bottom,Decide queries top-to-bottom,H claims discharged by Decide"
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
            run_one::<Prime65521>(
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

    let pc = ShortQaFoldPC::<B>::new_with_recursive_index(
        witness_size,
        extension_columns,
        index,
        recursive_index,
        security_bits,
    )
    .expect("short QAFold PCS parameters should be valid");
    let mut rng = StdRng::seed_from_u64(SETUP_SEED ^ log_witness as u64 ^ B::MODULUS as u64);
    let setup_start = Instant::now();
    let (pp, setup_commitments) = pc
        .setup(&mut rng)
        .expect("short QAFold setup should succeed");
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
        "setup_completed time={:.6}s levels={} qa_indices_top_to_bottom={} opening_queries_top_to_bottom={} decide_queries_top_to_bottom={} qa_selected_distances_top_to_bottom={} qa_codegen_log2_failure_bounds_top_to_bottom={} effective_distances_top_to_bottom={}",
        setup_time.as_secs_f64(),
        pp.sequence.codes().len(),
        join_usize(&query_summary.indices),
        join_usize(&query_summary.counts),
        join_usize(&query_summary.decide_counts),
        query_summary.qa_distances,
        query_summary.qa_log2_failure_bounds,
        query_summary.effective_distances
    );
    flush_stdout();

    let witness_start = Instant::now();
    let witness = build_witness::<B>(witness_size);
    let point = build_point::<B>(log_witness);
    let witness_generation_time = witness_start.elapsed();
    println!(
        "witness_and_point_generated time={:.6}s",
        witness_generation_time.as_secs_f64()
    );
    flush_stdout();

    let commit_start = Instant::now();
    let (commitment, cache) = pc
        .commit_owned(&pp, witness)
        .expect("short QAFold commitment should succeed");
    let commit_time = commit_start.elapsed();
    println!(
        "commit_completed time={:.6}s root={}",
        commit_time.as_secs_f64(),
        digest_hex(&commitment.root)
    );
    flush_stdout();

    let opening_start = Instant::now();
    let (claimed_value, proof, prover_reduction) = pc
        .open_with_reduction(&pp, &commitment, &point, cache)
        .expect("short QAFold opening should succeed");
    let opening_time = opening_start.elapsed();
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

    let h_claims_discharged = pp.sequence.codes().len().saturating_sub(1);
    assert!(
        prover_reduction.ok,
        "the prover-local opening reduction must be accepted"
    );
    assert_eq!(
        prover_reduction.pending_h_claims.len(),
        h_claims_discharged,
        "the opening must expose exactly one H claim for every non-base level"
    );
    let proof_query_counts = proof.round_query_counts();
    assert_eq!(
        proof_query_counts, query_summary.counts,
        "proof query counts must match the field-selected effective distance calculation"
    );
    println!(
        "opening_completed time={:.6}s queries_top_to_bottom={}",
        opening_time.as_secs_f64(),
        join_usize(&proof_query_counts)
    );
    flush_stdout();

    let decide_start = Instant::now();
    let decide_proof = pc
        .prove_decide(&pp, &setup_commitments, &prover_reduction)
        .expect("short QAFold Decide proving should succeed");
    let decide_time = decide_start.elapsed();
    let decide_query_counts = decide_proof.round_query_counts();
    assert_eq!(
        decide_query_counts, query_summary.decide_counts,
        "Decide query counts must match the field-selected code distance"
    );
    let open_time = opening_time + decide_time;
    println!(
        "decide_completed time={:.6}s queries_top_to_bottom={} h_claims_discharged={} combined_open_time={:.6}s",
        decide_time.as_secs_f64(),
        join_usize(&decide_query_counts),
        h_claims_discharged,
        open_time.as_secs_f64()
    );
    flush_stdout();

    let opening_proof_bytes = proof.encoded_len();
    let opening_serialize_start = Instant::now();
    let proof_bytes = proof
        .to_bytes()
        .expect("short QAFold opening proof serialization should succeed");
    let opening_serialize_time = opening_serialize_start.elapsed();
    assert_eq!(
        proof_bytes.len(),
        opening_proof_bytes,
        "reported opening proof length must equal the canonical wire length"
    );
    drop(proof);

    let opening_parse_start = Instant::now();
    let proof = ShortQaFoldOpeningProof::<B>::from_bytes(&proof_bytes)
        .expect("canonical short QAFold opening proof should parse");
    let opening_parse_time = opening_parse_start.elapsed();
    drop(proof_bytes);

    let decide_proof_bytes = decide_proof.encoded_len();
    let decide_serialize_start = Instant::now();
    let decide_bytes = decide_proof
        .to_bytes()
        .expect("short QAFold Decide proof serialization should succeed");
    let decide_serialize_time = decide_serialize_start.elapsed();
    assert_eq!(
        decide_bytes.len(),
        decide_proof_bytes,
        "reported Decide proof length must equal the canonical wire length"
    );
    drop(decide_proof);

    let decide_parse_start = Instant::now();
    let decide_proof = ShortQaDecideProof::<B>::from_bytes(&decide_bytes)
        .expect("canonical short QAFold Decide proof should parse");
    let decide_parse_time = decide_parse_start.elapsed();
    drop(decide_bytes);

    let expected_proof_bytes = opening_proof_bytes
        .checked_add(decide_proof_bytes)
        .expect("combined proof length should fit usize");
    let serialize_time = opening_serialize_time + decide_serialize_time;
    let parse_time = opening_parse_time + decide_parse_time;
    println!(
        "proof_wire bytes={} opening_bytes={} decide_bytes={} kib={:.6} serialize={:.6}s opening_serialize={:.6}s decide_serialize={:.6}s parse={:.6}s opening_parse={:.6}s decide_parse={:.6}s",
        expected_proof_bytes,
        opening_proof_bytes,
        decide_proof_bytes,
        expected_proof_bytes as f64 / 1024.0,
        serialize_time.as_secs_f64(),
        opening_serialize_time.as_secs_f64(),
        decide_serialize_time.as_secs_f64(),
        parse_time.as_secs_f64(),
        opening_parse_time.as_secs_f64(),
        decide_parse_time.as_secs_f64()
    );
    flush_stdout();

    for _ in 0..verify_config.warmups {
        let reduction = pc
            .verify_opening_reduction(&pp, &commitment, &point, claimed_value, &proof)
            .expect("short QAFold verifier warmup should complete");
        assert!(
            reduction.ok,
            "short QAFold verifier warmup rejected the proof"
        );
        assert_eq!(
            reduction.pending_h_claims.len(),
            h_claims_discharged,
            "the warmup opening reduction returned an incomplete H claim set"
        );
        assert!(
            pc.verify_decide(&pp, &setup_commitments, &reduction, &decide_proof)
                .expect("short QAFold Decide verifier warmup should complete"),
            "short QAFold Decide verifier warmup rejected the proof"
        );
    }

    let mut accepted = true;
    let mut verifier_samples = Vec::with_capacity(verify_config.samples);
    let batch_size_u32 =
        u32::try_from(verify_config.batch_size).expect("verifier batch size must fit in u32");
    for _ in 0..verify_config.samples {
        let batch_start = Instant::now();
        for _ in 0..verify_config.batch_size {
            let reduction = pc
                .verify_opening_reduction(&pp, &commitment, &point, claimed_value, &proof)
                .expect("short QAFold verification should complete");
            assert_eq!(
                reduction.pending_h_claims.len(),
                h_claims_discharged,
                "the opening reduction returned an incomplete H claim set"
            );
            let decide_ok = pc
                .verify_decide(&pp, &setup_commitments, &reduction, &decide_proof)
                .expect("short QAFold Decide verification should complete");
            accepted &= reduction.ok && decide_ok;
        }
        verifier_samples.push(batch_start.elapsed() / batch_size_u32);
    }
    assert!(
        accepted,
        "short QAFold opening plus Decide verifier rejected the canonical proofs"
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
    println!("h_claims_discharged_by_decide={h_claims_discharged}");

    // Measure the opening reduction independently after the complete verifier.
    // This scope retains pending H claims and does not include Decide.
    for _ in 0..verify_config.warmups {
        let reduction = pc
            .verify_opening_reduction(&pp, &commitment, &point, claimed_value, &proof)
            .expect("short QAFold opening-only verifier warmup should complete");
        assert!(
            reduction.ok,
            "short QAFold opening-only verifier warmup rejected the proof"
        );
        assert_eq!(
            reduction.pending_h_claims.len(),
            h_claims_discharged,
            "the opening-only warmup returned an incomplete H claim set"
        );
    }
    let mut opening_accepted = true;
    let mut opening_verifier_samples = Vec::with_capacity(verify_config.samples);
    for _ in 0..verify_config.samples {
        let batch_start = Instant::now();
        for _ in 0..verify_config.batch_size {
            let reduction = pc
                .verify_opening_reduction(&pp, &commitment, &point, claimed_value, &proof)
                .expect("short QAFold opening-only verification should complete");
            assert_eq!(
                reduction.pending_h_claims.len(),
                h_claims_discharged,
                "the opening-only reduction returned an incomplete H claim set"
            );
            opening_accepted &= reduction.ok;
        }
        opening_verifier_samples.push(batch_start.elapsed() / batch_size_u32);
    }
    assert!(
        opening_accepted,
        "short QAFold opening-only verifier rejected the canonical proof"
    );
    let opening_verifier = duration_stats(&opening_verifier_samples);
    println!(
        "opening_verification_completed median={:.9}s min={:.9}s max={:.9}s samples={} batch_size={} result={opening_accepted} scope=opening_reduction_pending_h_claims",
        opening_verifier.median.as_secs_f64(),
        opening_verifier.min.as_secs_f64(),
        opening_verifier.max.as_secs_f64(),
        verify_config.samples,
        verify_config.batch_size
    );
    println!(
        concat!(
            "QAFOLD_SHORT_PHASE_METRICS_JSON,{{",
            "\"schema\":1,\"field\":\"{field}\",\"log_witness\":{log_witness},",
            "\"witness_size\":{witness_size},\"extension_columns\":{extension_columns},",
            "\"qa_top_index\":{index},\"qa_recursive_index\":{recursive_index},",
            "\"qa_indices_top_to_bottom\":{qa_indices:?},",
            "\"qa_message_lengths_top_to_bottom\":{message_lengths:?},",
            "\"qa_codeword_lengths_top_to_bottom\":{codeword_lengths:?},",
            "\"query_security_bits\":{security_bits},\"threads\":{threads},",
            "\"commit_s\":{commit:.9},\"opening_s\":{opening:.9},\"decide_s\":{decide:.9},",
            "\"excluding_decider_prover_s\":{excluding_prover:.9},",
            "\"including_decider_prover_s\":{including_prover:.9},",
            "\"opening_proof_bytes\":{opening_bytes},\"decide_proof_bytes\":{decide_bytes},",
            "\"including_decider_proof_bytes\":{combined_bytes},",
            "\"excluding_decider_accepted\":{opening_accepted},",
            "\"including_decider_accepted\":{accepted},",
            "\"verifier_warmups\":{warmups},\"verifier_samples\":{samples},",
            "\"verifier_batch_size\":{batch_size},",
            "\"excluding_decider_verifier_min_s\":{opening_min:.9},",
            "\"excluding_decider_verifier_median_s\":{opening_median:.9},",
            "\"excluding_decider_verifier_max_s\":{opening_max:.9},",
            "\"including_decider_verifier_min_s\":{complete_min:.9},",
            "\"including_decider_verifier_median_s\":{complete_median:.9},",
            "\"including_decider_verifier_max_s\":{complete_max:.9},",
            "\"excluding_decider_verify_scope\":\"opening_reduction_pending_h_claims\",",
            "\"including_decider_verify_scope\":\"opening_reduction_plus_full_decide\",",
            "\"pending_h_claims_before_decide\":{h_claims},",
            "\"canonical_proofs_parsed_before_verification\":true,",
            "\"setup_witness_generation_serialization_parsing_in_prover_time\":false,",
            "\"cross_instance_accumulator_update_measured\":false",
            "}}"
        ),
        field = B::NAME,
        log_witness = log_witness,
        witness_size = witness_size,
        extension_columns = extension_columns,
        index = index,
        recursive_index = recursive_index,
        qa_indices = &query_summary.indices,
        message_lengths = &query_summary.message_lengths,
        codeword_lengths = &query_summary.codeword_lengths,
        security_bits = security_bits,
        threads = rayon_workers(),
        commit = commit_time.as_secs_f64(),
        opening = opening_time.as_secs_f64(),
        decide = decide_time.as_secs_f64(),
        excluding_prover = (commit_time + opening_time).as_secs_f64(),
        including_prover = (commit_time + open_time).as_secs_f64(),
        opening_bytes = opening_proof_bytes,
        decide_bytes = decide_proof_bytes,
        combined_bytes = expected_proof_bytes,
        opening_accepted = opening_accepted,
        accepted = accepted,
        warmups = verify_config.warmups,
        samples = verify_config.samples,
        batch_size = verify_config.batch_size,
        opening_min = opening_verifier.min.as_secs_f64(),
        opening_median = opening_verifier.median.as_secs_f64(),
        opening_max = opening_verifier.max.as_secs_f64(),
        complete_min = verifier.min.as_secs_f64(),
        complete_median = verifier.median.as_secs_f64(),
        complete_max = verifier.max.as_secs_f64(),
        h_claims = h_claims_discharged,
    );
    flush_stdout();
    if log_witness <= verify_config.direct_check_max_log {
        let direct_start = Instant::now();
        let direct_ok = pc
            .verify(&pp, &commitment, &point, claimed_value, &proof)
            .expect("direct short QAFold validation should complete");
        let direct_time = direct_start.elapsed();
        assert!(direct_ok, "direct generator validation rejected the proof");
        println!(
            "direct_generator_validation time={:.6}s result={direct_ok} included_in_csv_verifier=false",
            direct_time.as_secs_f64()
        );
    } else {
        println!(
            "direct_generator_validation skipped=true log_witness={log_witness} max_log={} included_in_csv_verifier=false",
            verify_config.direct_check_max_log
        );
    }
    let provenance = match B::DECIDE_SETUP_MODE {
        ShortQaDecideSetupMode::DirectInterleavedV1 if B::FINITE_LENGTH_PROXIMITY => {
            "measured_authenticated_opening_plus_decide_mersenne127_two_top_half_rate_finite_length_qa_direct_interleaved_h_one_column_carry_no_rf_t"
        }
        ShortQaDecideSetupMode::DirectInterleavedV1 => {
            "measured_authenticated_opening_plus_decide_short_bitwidth_top_rate_half_recursive_rate_quarter_direct_interleaved_h_one_column_carry_no_rf_t"
        }
        ShortQaDecideSetupMode::RfV1 if B::FINITE_LENGTH_PROXIMITY => {
            "measured_authenticated_opening_plus_decide_mersenne127_two_top_half_rate_finite_length_qa_rf"
        }
        ShortQaDecideSetupMode::RfV1 => {
            "measured_authenticated_opening_plus_decide_short_bitwidth_top_rate_half_recursive_rate_quarter_entropy_distance_merged_t_h_leaf"
        }
    };
    let provenance = if recursive_index == 2 {
        format!(
            "{}_all_levels_inverse_rate2",
            provenance
                .replace("two_top_half_rate", "all_levels_half_rate")
                .replace("top_rate_half_recursive_rate_quarter", "all_levels_half_rate")
        )
    } else {
        provenance.to_string()
    };
    let provenance = if B::NONZERO_QA_SAMPLING {
        format!("{provenance}_b8_nonzero_frequency_distance_slack8")
    } else {
        provenance.to_string()
    };
    println!(
        "QAFOLD_SHORT_PCS_CSV,{:.13},$2^{{{log_witness}}}$,{witness_size},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{:.6},{:.6},{:.6},{},{},{},{},{},{}",
        (B::MODULUS as f64).log2(),
        commit_time.as_secs_f64(),
        open_time.as_secs_f64(),
        expected_proof_bytes as f64 / 1024.0,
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
        join_usize(&query_summary.decide_counts),
        h_claims_discharged,
    );
    flush_stdout();
}

fn build_witness<B: ShortBaseField>(witness_size: usize) -> Vec<B> {
    let mut witness = vec![B::zero(); witness_size];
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
    let mut message_lengths = Vec::with_capacity(sequence.codes().len());
    let mut codeword_lengths = Vec::with_capacity(sequence.codes().len());
    let mut queries = Vec::with_capacity(sequence.codes().len());
    let mut decide_queries = Vec::with_capacity(sequence.codes().len().saturating_sub(1));
    let mut qa_distances = Vec::with_capacity(sequence.codes().len());
    let mut qa_log2_failure_bounds = Vec::with_capacity(sequence.codes().len());
    let mut effective_distances = Vec::with_capacity(sequence.codes().len());
    let direct_interleaved = B::DECIDE_SETUP_MODE == ShortQaDecideSetupMode::DirectInterleavedV1;
    let effective_rf_layers = sequence.proximity_rf_layers();
    for level in (0..sequence.codes().len()).rev() {
        let code = &sequence.codes()[level];
        indices.push(code.index());
        let available_rows = code
            .codeword_len()
            .expect("short QA codeword length should fit");
        message_lengths.push(code.message_len());
        codeword_lengths.push(available_rows);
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
        let available_rows = if direct_interleaved {
            target
                .codeword_len()
                .expect("direct target codeword length should fit")
        } else {
            target
                .codeword_len()
                .and_then(|rows| {
                    rows.checked_mul(sequence.switch_ratio())
                        .ok_or(Error::EncodingError)
                })
                .expect("RF source codeword length should fit")
        };
        decide_queries.push(
            target
                .num_queries(security_bits, effective_rf_layers, available_rows)
                .expect("Decide query count should be defined"),
        );
    }
    QuerySummary {
        indices,
        message_lengths,
        codeword_lengths,
        counts: queries,
        decide_counts: decide_queries,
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
