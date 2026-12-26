//! Isolated signed-256 WHT benchmark; no production dispatch is changed.
//! Scratch allocation, prefill, reference construction and validation are outside trials.
#[path = "support/qacode_wht_lazy256.rs"]
mod lazy;

use ark_ff::{AdditiveGroup, BigInt, Field, PrimeField, UniformRand};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use blake2::{Blake2s256, Digest};
use brakefold::qafold_short::{short_wht_in_place, Mersenne127 as F, ShortQaCode};
use rayon::prelude::*;
use std::{hint::black_box, time::Instant};

const COLS: usize = 64;
const INPUT_SEED: u64 = 0x514157485450524f;
const CODE_SEED: [u8; 32] = [0x37; 32];

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Original,
    Blocked12,
    WideTile12,
    WideFull12,
}
const MODES: [Mode; 4] = [
    Mode::Original,
    Mode::Blocked12,
    Mode::WideTile12,
    Mode::WideFull12,
];

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Blocked12 => "blocked12",
            Self::WideTile12 => "wide256_tile12",
            Self::WideFull12 => "wide256_full12",
        }
    }
}

fn wht(values: &mut [F], scratch: &mut [BigInt<4>], mode: Mode) {
    match mode {
        Mode::Original => short_wht_in_place(values).unwrap(),
        Mode::Blocked12 => lazy::blocked12(values),
        Mode::WideTile12 => lazy::wide256_tile12(values, scratch),
        Mode::WideFull12 => lazy::wide256_full12(values, scratch),
    }
}

fn encode_column(
    code: &ShortQaCode<F>,
    input: &[F],
    output: &mut [F],
    scratch: &mut [BigInt<4>],
    mode: Mode,
) {
    if mode == Mode::Original {
        code.encode_base_into(input, output).unwrap();
        return;
    }
    let k = input.len();
    assert_eq!(code.index(), 2);
    assert_eq!(code.message_len(), k);
    assert_eq!(output.len(), 2 * k);
    output[..k].copy_from_slice(input);
    let (spectrum, remaining) = output.split_at_mut(k);
    wht(spectrum, scratch, mode);
    // All three candidates use the same serial handling of the one remaining block.
    // The original encoder retains its production Rayon wrapper for this block.
    remaining
        .iter_mut()
        .zip(spectrum.iter())
        .zip(&code.alphas()[1])
        .for_each(|((target, value), alpha)| *target = *value * *alpha);
    wht(remaining, scratch, mode);
    spectrum
        .iter_mut()
        .zip(&code.alphas()[0])
        .for_each(|(value, alpha)| *value *= *alpha);
    wht(spectrum, scratch, mode);
}

fn encode_all(
    code: &ShortQaCode<F>,
    input: &[F],
    output: &mut [F],
    scratch: &mut [Vec<BigInt<4>>],
    mode: Mode,
) {
    let k = code.message_len();
    assert_eq!(input.len(), COLS * k);
    assert_eq!(output.len(), COLS * 2 * k);
    assert_eq!(scratch.len(), COLS);
    output
        .par_chunks_mut(2 * k)
        .zip(input.par_chunks(k))
        .zip(scratch.par_iter_mut())
        .for_each(|((target, message), work)| {
            encode_column(code, message, target, work, mode);
        });
}

fn canonical_digest(values: &[F]) -> [u8; 32] {
    let mut hasher = Blake2s256::new();
    hasher.update((values.len() as u64).to_le_bytes());
    for value in values {
        let words = value.into_bigint().0;
        hasher.update(words[0].to_le_bytes());
        hasher.update(words[1].to_le_bytes());
    }
    hasher.finalize().into()
}

fn encoded_digest(values: &[F], stride: usize) -> String {
    let digests: Vec<[u8; 32]> = values.par_chunks(stride).map(canonical_digest).collect();
    let mut hasher = Blake2s256::new();
    hasher.update(b"qacode-wht-profile/ordered-column-digests/v1");
    hasher.update((digests.len() as u64).to_le_bytes());
    for digest in digests {
        hasher.update(digest);
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn smoke() {
    for log_k in [0u32, 1, 6, 12, 13] {
        let k = 1usize << log_k;
        let mut rng = StdRng::seed_from_u64(INPUT_SEED ^ u64::from(log_k));
        let input: Vec<F> = (0..k).map(|_| F::rand(&mut rng)).collect();
        let mut reference = input.clone();
        short_wht_in_place(&mut reference).unwrap();
        let mut scratch = vec![BigInt([0; 4]); k];
        for mode in MODES {
            let mut candidate = input.clone();
            wht(&mut candidate, &mut scratch, mode);
            assert_eq!(candidate, reference);
            wht(&mut candidate, &mut scratch, mode);
            assert!(candidate
                .iter()
                .zip(&input)
                .all(|(a, b)| *a == *b * F::from(k as u64)));
        }
        let code = ShortQaCode::<F>::sample_systematic(k, 2, CODE_SEED).unwrap();
        let mut reference = vec![F::ZERO; 2 * k];
        code.encode_base_into(&input, &mut reference).unwrap();
        for mode in MODES {
            let mut candidate = vec![F::ZERO; 2 * k];
            encode_column(&code, &input, &mut candidate, &mut scratch, mode);
            assert_eq!(candidate, reference);
        }
        println!("{{\"event\":\"check\",\"log_k\":{log_k},\"wht_equal\":true,\"involution\":true,\"encode_equal\":true}}");
    }
    println!("{{\"event\":\"smoke\",\"cases\":5,\"verified\":true}}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 2 || args.len() == 3,
        "usage: qacode_wht_lazy256 <20|30> [1|3 trials]"
    );
    let log_n: u32 = args[1].parse().unwrap();
    let trials: usize = args.get(2).map(|arg| arg.parse().unwrap()).unwrap_or(3);
    assert!([20, 30].contains(&log_n));
    assert!([1, 3].contains(&trials));
    let n = 1usize << log_n;
    let k = n / COLS;
    let log_k = log_n - 6;
    rayon::ThreadPoolBuilder::new()
        .num_threads(COLS)
        .build_global()
        .unwrap();
    rayon::broadcast(|_| black_box(1));
    assert_eq!(std::mem::size_of::<F>(), 16);
    assert_eq!(std::mem::size_of::<BigInt<4>>(), 32);
    println!("{{\"event\":\"metadata\",\"schema\":1,\"field\":\"Mersenne127\",\"log_n\":{log_n},\"n\":{n},\"log_k\":{log_k},\"k\":{k},\"columns\":64,\"index\":2,\"workers\":64,\"trials\":{trials},\"tile_elements\":4096,\"field_bytes\":16,\"wide_bytes\":32,\"input_seed\":\"514157485450524f\",\"code_seed_byte\":55,\"whts_per_column\":3,\"multiplications\":{},\"candidate_remaining_block\":\"serial_single_block\",\"original_remaining_block\":\"production_rayon\",\"modes\":[\"original\",\"blocked12\",\"wide256_tile12\",\"wide256_full12\"]}}", 2*n);
    smoke();
    let started = Instant::now();
    let code = ShortQaCode::<F>::sample_systematic(k, 2, CODE_SEED).unwrap();
    let code_setup_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut input = vec![F::ZERO; n];
    let mut output = vec![F::ZERO; 2 * n];
    let mut reference = vec![F::ZERO; 2 * n];
    let allocation_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    input
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(column, values)| {
            let mut rng = StdRng::seed_from_u64(INPUT_SEED.wrapping_add(column as u64));
            for value in values {
                *value = F::rand(&mut rng);
            }
        });
    let input_generation_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut scratch: Vec<Vec<BigInt<4>>> = (0..COLS)
        .into_par_iter()
        .map(|_| vec![BigInt([0; 4]); k])
        .collect();
    let scratch_allocation_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    // Explicitly write every scratch entry before any trial, one independent column per job.
    // black_box prevents this prefill from being removed as a redundant zero initialization.
    scratch.par_iter_mut().for_each(|column| {
        column.fill(black_box(BigInt([0; 4])));
        black_box(column.as_slice());
    });
    let scratch_pretouch_s = started.elapsed().as_secs_f64();
    println!("{{\"event\":\"setup\",\"code_setup_s\":{code_setup_s:.9},\"allocation_s\":{allocation_s:.9},\"input_generation_s\":{input_generation_s:.9},\"scratch_allocation_s\":{scratch_allocation_s:.9},\"scratch_pretouch_s\":{scratch_pretouch_s:.9},\"fixed_buffer_elements\":{},\"fixed_buffer_bytes\":{},\"scratch_elements\":{n},\"scratch_bytes\":{},\"alpha_elements\":{},\"allocation\":\"serial_vec_zero\",\"input_generation\":\"parallel_by_column\",\"scratch_allocation\":\"parallel_by_column_vec_zero\",\"scratch_pretouch\":\"parallel_full_fill\"}}", 5*n, 80*n, 32*n, 2*k);
    let started = Instant::now();
    encode_all(&code, &input, &mut reference, &mut scratch, Mode::Original);
    let coding_reference_s = started.elapsed().as_secs_f64();
    let digest = encoded_digest(&reference, 2 * k);
    assert!(reference
        .par_chunks(2 * k)
        .zip(input.par_chunks(k))
        .all(|(column, values)| &column[..k] == values));
    println!("{{\"event\":\"reference\",\"coding_seconds\":{coding_reference_s:.9},\"encoded_digest\":\"{digest}\",\"systematic_verified\":true}}");
    let started = Instant::now();
    output
        .par_chunks_mut(2 * k)
        .zip(reference.par_chunks(2 * k))
        .for_each(|(target, source)| target.copy_from_slice(source));
    let pretouch_s = started.elapsed().as_secs_f64();
    println!("{{\"event\":\"pretouch\",\"method\":\"parallel_copy_reference\",\"seconds\":{pretouch_s:.9},\"elements\":{}}}", 2*n);
    for trial in 1..=trials {
        for position in 0..MODES.len() {
            let mode = MODES[(position + trial - 1) % MODES.len()];
            let started = Instant::now();
            encode_all(&code, &input, &mut output, &mut scratch, mode);
            let seconds = started.elapsed().as_secs_f64();
            assert!(output
                .par_iter()
                .zip(reference.par_iter())
                .all(|(a, b)| a == b));
            println!("{{\"event\":\"fullcoding_trial\",\"trial\":{trial},\"position\":{position},\"mode\":\"{}\",\"seconds\":{seconds:.9},\"verified\":true,\"encoded_digest\":\"{digest}\"}}", mode.name());
        }
    }
    println!("{{\"event\":\"completed\",\"log_n\":{log_n},\"trials\":{trials},\"fullcoding_samples\":{},\"verified\":true}}", 4*trials);
}
