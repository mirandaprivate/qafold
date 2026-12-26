// Added only to the disposable copies of the local comparison drivers.
// The input is the same 2^30-element pseudorandom vector as SHORT_WITNESS=random.
fn input_n30(quasar_rows: usize) -> (Vec<Fr>, Vec<Fr>, Fr) {
    use brakefold::qafold_short::{Mersenne127 as Base,ShortBaseField};
    let n = 1usize << 30;
    let sample = |rng: &mut StdRng| Fr::from(Base::sample_uniform(rng).to_canonical_u128());
    let mut witness = vec![Fr::from(0u64); n];
    witness.par_chunks_mut(1 << 16).enumerate().for_each(|(idx, chunk)| {
        let mut rng = StdRng::seed_from_u64(0x5141_5241_4e44_4f4d ^ n as u64 ^ idx as u64);
        for x in chunk { *x = sample(&mut rng); }
    });
    let mut rng = StdRng::seed_from_u64(0x504f_494e_542d_5348);
    let u: Vec<_> = (0..30).map(|_| sample(&mut rng)).collect();
    // For these fixed points none of the denominators vanishes. Match QAFold's
    // MSB-first monomial tensor to the Boolean-table MLE in the other drivers.
    let scale = u.iter().map(|x| *x + Fr::from(1u64)).product();
    let mut point: Vec<Fr> = u.into_iter().rev().map(|x| x / (Fr::from(1u64) + x)).collect();
    if quasar_rows > 0 { point.rotate_right(quasar_rows.ilog2() as usize); }
    (witness, point, scale)
}

fn report_claim(value: Fr, scale: Fr) {
    let mut claim = Vec::new();
    (scale * value).serialize_compressed(&mut claim).unwrap();
    assert_eq!(claim.len(), 16);
    println!("monomial_claim={}", claim.iter().map(|x| format!("{x:02x}")).collect::<String>());
    println!("actual_rayon_workers={}", rayon::current_num_threads());
}
