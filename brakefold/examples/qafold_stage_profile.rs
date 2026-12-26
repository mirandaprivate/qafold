//! Controlled phase-barrier profile; timings are wall times, not summed worker timers.
use ark_ff::{AdditiveGroup, UniformRand};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use brakefold::{
    qafold_short::{short_wht_blocked_in_place as wht, Mersenne127 as F, ShortQaCode},
    qafold_short_pc::profile_base_tree,
};
use rayon::prelude::*;
use std::time::Instant;

fn timed(name: &str, run: impl FnOnce()) -> f64 {
    let t = Instant::now();
    run();
    let seconds = t.elapsed().as_secs_f64();
    println!("PHASE name={name} seconds={seconds:.9}");
    seconds
}

fn main() {
    let log_n: u32 = std::env::args().nth(1).expect("log N").parse().unwrap();
    assert!((18..=30).contains(&log_n));
    let n = 1usize << log_n;
    let k = n / 64;
    println!("config log_n={log_n} columns=64 inverse_rate=2 field=Mersenne127 threads={} phase_barriers=true", rayon::current_num_threads());
    let t = Instant::now();
    let code = ShortQaCode::<F>::sample_systematic(k, 2, [37; 32]).unwrap();
    println!("setup_s={:.9}", t.elapsed().as_secs_f64());
    let mut input = vec![F::ZERO; n];
    input.par_chunks_mut(k).enumerate().for_each(|(c, column)| {
        let mut rng = StdRng::seed_from_u64(113+c as u64);
        for v in column { *v = F::rand(&mut rng); }
    });
    let t = Instant::now();
    let mut output = vec![F::ZERO; 2*n];
    println!("allocation_s={:.9}", t.elapsed().as_secs_f64());
    let copy = timed("copy", || {
        output.par_chunks_mut(2*k).zip(input.par_chunks(k))
            .for_each(|(out, src)| out[..k].copy_from_slice(src));
    });
    let first = timed("input_wht", || {
        output.par_chunks_mut(2*k).for_each(|out| wht(&mut out[..k]).unwrap());
    });
    let multiply = timed("parity_multiply", || {
        output.par_chunks_mut(2*k).for_each(|out| {
            let (spectrum, parity) = out.split_at_mut(k);
            for ((dst, src), alpha) in parity.iter_mut().zip(spectrum).zip(&code.alphas()[1]) {
                *dst = *src * *alpha;
            }
        });
    });
    let parity = timed("parity_wht", || {
        output.par_chunks_mut(2*k).for_each(|out| wht(&mut out[k..]).unwrap());
    });
    let scale = timed("systematic_scale", || {
        output.par_chunks_mut(2*k).for_each(|out| {
            for (dst, alpha) in out[..k].iter_mut().zip(&code.alphas()[0]) { *dst *= *alpha; }
        });
    });
    let last = timed("systematic_wht", || {
        output.par_chunks_mut(2*k).for_each(|out| wht(&mut out[..k]).unwrap());
    });
    // The actual codeword must preserve every systematic input element.
    assert!(output.par_chunks(2*k).zip(input.par_chunks(k)).all(|(out, src)| &out[..k] == src));
    drop(input);
    let (root, leaves, inner) = profile_base_tree(&output, 2*k, 64, false).unwrap();
    let hex: String = root.iter().map(|b| format!("{b:02x}")).collect();
    if log_n == 30 {
        assert_eq!(hex, "ac80b654caf75cbf71ded92d04cb0c9704ba42ca97726fd7f0cc94f44a536386");
    }
    println!("PROFILE copy_s={copy:.9} wht_s={:.9} multiply_s={:.9} encoding_s={:.9} leaf_hash_s={leaves:.9} inner_hash_s={inner:.9} root={hex}", first+parity+last, multiply+scale, copy+first+multiply+parity+scale+last);

    // This is an arithmetic/locality control, NOT another valid QA encoder.
    // At N=2^30, two 12-stage transforms on each 4096-element tile have the
    // same addition count as one 24-stage full-column transform.
    if log_n == 30 {
        let local = timed("cache_local_equal_add_count_control", || {
            output.par_chunks_mut(2*k).for_each(|out| {
                for tile in out[..k].chunks_mut(4096) {
                    wht(tile).unwrap();
                    wht(tile).unwrap();
                }
            });
        });
        std::hint::black_box(&output);
        println!("CONTROL full_input_wht_s={first:.9} cache_local_same_add_count_s={local:.9} additions={}", 24*n);
    }
}
