"""Adjust only the scratch Quasar target. The verifier still uses uncached parameters."""
from pathlib import Path
D=Path(__file__).resolve().parent
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
bf=Path('poly-commit/src/linear_codes/basefold/mod.rs')
s=bf.read_text()
i=s.index('    /// Commit an owned Boolean-hypercube evaluation vector directly.')
s=s[:i]+"""    /// Materialize, for the prover only, the public points otherwise
    /// rederived from the same deterministic seed on every encoding pass.
    #[cfg(feature = "parallel")]
    pub fn precompute_prover(pp: &mut BasefoldParams<F, H>) {
        assert!(pp.table.is_empty() && pp.table_w_weights.is_empty());
        let levels = pp.num_vars + pp.log_rate;
        pp.table = (0..levels).map(|level|
            (0..(1usize<<level)).into_par_iter()
                .map(|i| deterministic_table_point(level,i)).collect()
        ).collect();
        pp.table_w_weights = pp.table.par_iter().map(|p| make_level_weights(p)).collect();
    }

"""+s[i:]
bf.write_text(s)
q=Path('brakefold/src/quasar.rs')
s=q.read_text()
i=s.index('        Ok((prover, verifier, QuasarSetupCache { alpha_states }))')
s=s[:i]+"""        #[cfg(feature = "parallel")]
        let prover = if use_precomputation() {
            let mut result = prover;
            QuasarBasefoldPCS::<F, H>::precompute_prover(&mut result.verifier.basefold);
            result
        } else {prover};
"""+s[i:]
i=s.index('    let degree = factors.len();',s.index('fn product_round_polynomial<'))
s=s[:i]+"""    // Coefficient convolution in registers, with parallel accumulation of field sums.
    #[cfg(feature = "parallel")]
    if use_precomputation() && matches!(factors.len(),2|3) && factors[0].len()>=8192 {
        let mut sum=(0..factors[0].len()/2).into_par_iter().with_min_len(1024).fold(
            ||[F::zero();4], |mut acc,i| {
                let j=2*i;
                let a=factors[0][j];
                let b=factors[0][j+1]-a;
                let c=factors[1][j];
                let d=factors[1][j+1]-c;
                let low=a*c;
                let mid=a*d+b*c;
                let high=b*d;
                if factors.len()==2 {
                    acc[0]+=low; acc[1]+=mid; acc[2]+=high;
                } else {
                    let e=factors[2][j];
                    let f=factors[2][j+1]-e;
                    acc[0]+=low*e;
                    acc[1]+=low*f+mid*e;
                    acc[2]+=mid*f+high*e;
                    acc[3]+=high*f;
                }
                acc
            }).reduce(||[F::zero();4], |mut a,b|{for i in 0..4 { a[i]+=b[i]; } a}).to_vec();
        sum.truncate(factors.len()+1);
        return Ok(sum);
    }
"""+s[i:]
i=s.index('    let half = values.len() / 2;',s.index('fn fold_mle_table<'))
s=s[:i]+"""    #[cfg(feature = "parallel")]
    if use_precomputation() && values.len()>=131072 {
        *values=values.par_chunks_exact(2).map(|x|x[0]+challenge*(x[1]-x[0])).collect();
        return Ok(());
    }
"""+s[i:]
i=s.index('    Ok(left',s.index('fn inner_product<'))
s=s[:i]+"""    #[cfg(feature = "parallel")]
    if use_precomputation() && left.len()>=131072 {
        return Ok(left.par_iter().zip(right.par_iter()).map(|(a,b)| *a * b).sum());
    }
"""+s[i:]
q.write_text(s+"""
#[cfg(feature = "parallel")]
fn use_precomputation() -> bool {
    std::env::var("QUASAR_FAST_PROVER").as_deref()==Ok("1")
}
""")
b=Path('brakefold/bench/experiment_quasar.rs')
s=b.read_text()
i=s.index('    let setup_time = setup_start.elapsed();')+len('    let setup_time = setup_start.elapsed();')
s=s[:i]+"""
    let fast = env::var("QUASAR_FAST_PROVER").as_deref()==Ok("1");
    assert_eq!(vk.basefold.log_rate,1);
    assert_eq!(vk.num_queries,492);
    assert!(vk.basefold.table.is_empty() && vk.basefold.table_w_weights.is_empty());
    assert_eq!(!pp.verifier.basefold.table.is_empty(),fast);
    println!("basefold_log_rate={} precomputed={fast}",vk.basefold.log_rate);
"""+s[i:]
i=s.index('    let commitment_bytes = serialized_size(&commitment.root);')
s=s[:i]+"""    let mut wire = Vec::new();
    macro_rules! write_fields {
        ($($v:expr),+) => { $( ($v).serialize_compressed(&mut wire).unwrap(); )+ };
    }
    write_fields!(proof.u_commitments, proof.q_commitments, proof.column_queries.len() as u64);
    for col in &proof.column_queries {write_fields!(col.column,col.path);}
    write_fields!(proof.selector_sumcheck.first_rounds,proof.selector_sumcheck.second_rounds,
        proof.u_at_selector,proof.q_at_selector,proof.u_at_gamma,proof.q_at_gamma,
        proof.encoding_sumcheck.first_rounds,proof.encoding_sumcheck.second_rounds,proof.alpha_at_e2,
        proof.input_sumcheck.first_rounds,proof.input_sumcheck.second_rounds,proof.u1_at_e3,proof.q1_at_e3);
    let batch=&proof.batch_opening;
    write_fields!(batch.sumcheck_rounds,batch.terminal_evals,batch.virtual_commitment,batch.row_queries.len() as u64);
    for row in &batch.row_queries {
        write_fields!(row.virtual_pair.0,row.virtual_pair.1,row.virtual_path,row.source_pairs,row.source_paths);
    }
    write_fields!(batch.basefold_proof);
    assert_eq!(wire.len(),proof_bytes);
    println!("wire_root={} wire_blake3={} bytes={}", blake3::hash(&commitment.root), blake3::hash(&wire), wire.len());
"""+s[i:]
b.write_text(s)
