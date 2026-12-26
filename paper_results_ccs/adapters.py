"""Adapt benchmark glue only in the scratch build tree; check exact source inputs."""
import sys,json,runpy
from pathlib import Path
D=Path(__file__).resolve().parent
root=Path.cwd()
assert root.name=='src' and not (root/'.git').exists() and __debug__
sys.path.insert(0,str(root/'artifact'))
import qafold_run
def sources():
    return {p:h for p,h in qafold_run.source_hashes().items() if not p.startswith('.cargo/')}
recorded=json.loads((D/'sources.json').read_text())
assert recorded==sources(), sorted(k for k in set(recorded)|set(sources()) if recorded.get(k)!=sources().get(k))[:7]
runpy.run_path(str(D/'add_controls.py'))
bench=Path('brakefold/bench')
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
common=(D/'common_input.rs').read_text()
for name in ['brake','quasar','ligero_qa','ligero_qa_b3']:
    f=bench/f'experiment_{name}.rs'
    s=f.read_text()
    i=s.index('    #[cfg(feature = "parallel")]',s.index('fn run_one('))
    j=s.index('    let value = evaluate_row_major_mle',i)
    if name=='brake':
        init="""    assert_eq!(num_vars, 30);
    let (coeffs, point, scale) = input_n30(0);
    let (n_rows, n_cols) = BenchPC::matrix_dimensions(&pp, coeffs.len()).unwrap();
    assert_eq!(n_rows * n_cols, coeffs.len());
"""
    elif name=='quasar':
        init="""    assert_eq!(log_witness, 30);
    let (witness, point, scale) = input_n30(n_rows);
"""
    else:
        init="""    assert_eq!(log_witness, 30);
    let (coeffs, point, scale) = input_n30(0);
"""
    # Record statement preparation independently, outside the native PCS timers.
    s=s[:i]+init+'    let eval_start = Instant::now();\n'+s[j:]
    s=once(s,'    let commit_start = Instant::now();','    println!("claim_prepare_s={:.9}", eval_start.elapsed().as_secs_f64());\n    let commit_start = Instant::now();')
    s=once(s,'    let commit_start = Instant::now();','    report_claim(value, scale);\n    let commit_start = Instant::now();')
    if name=='quasar':
        i=s.index('    assert!(pc\n        .verify(&vk,')
        s=s[:i]+s[s.index('    let verifier_time = benchmark_verifier',i):]
    elif name.startswith('ligero'):
        s=once(s,'    assert!(verify_once(&pp, &commitment, &point, value, &proof));\n','')
    if name!='quasar':
        # Post-verification wire check. The measured byte formula must agree
        # with actual serialization, including the lengths of all nested rows.
        at=s.index('    let peak_mib =',s.index('    let verifier_time =')) if name!='brake' else s.index('    println!("verify result: {verified}");')
        marker='proof_size' if name=='brake' else 'proof_bytes'
        s=s[:at]+"""    let mut wire=Vec::new();
    proof.paths.serialize_compressed(&mut wire).unwrap();
    proof.v.serialize_compressed(&mut wire).unwrap();
    proof.columns.serialize_compressed(&mut wire).unwrap();
    assert_eq!(wire.len(), """+marker+""");
    println!("wire_root={} wire_blake3={} bytes={}", blake3::hash(&commitment.root), blake3::hash(&wire), wire.len());
"""+s[at:]
    f.write_text(s+'\n'+common)

pc=Path('brakefold/src/pc_brakedown.rs')
s=pc.read_text()
i=s.index('    /// Commits to every QA-encoded witness column')
j=s.index('    /// Produces the Ligero-style row queries',i)
k=s.index('    /// Verifies Merkle paths, QA-code consistency',j)
# Ownership control. Only the borrowed argument and the final clone change.
own=s[i:j].replace('pub fn commit(', 'pub fn commit_owned(').replace('coeffs: &[F],','coeffs: Vec<F>,')
own=once(own,'row_major_col(coeffs,','row_major_col(&coeffs,')
own=once(own,'coeffs: coeffs.to_vec(),','coeffs,')
# Generate the very same opening, replacing only access to the systematic
# block, extraction of encoded rows, and the retained tree.
rows=s[j:k].replace('pub fn open<','pub fn open_rows<')
rows=once(rows,'state: &BrakedownCommitmentState<F, C, H>,','state: &(Vec<F>, MerkleTree<C>),')
a=rows.index('            || state.coeffs.len()')
b=rows.index('        let (col_weights',a)
rows=rows[:a]+"""            || state.0.len() != commitment.n_ext_cols * commitment.n_cols
        {
            return Err(Error::EncodingError);
        }
        let at = |i:usize| state.0[i*commitment.n_cols..(i+1)*commitment.n_cols].to_vec();
"""+rows[b:]
rows=rows.replace('&state.coeffs,','&state.0[..commitment.n_rows * commitment.n_cols],')
rows=rows.replace('encoded_row(&state.encoded_cols, *index)','at(*index)').replace('.col_tree','.1')
assert 'encoded_cols' not in rows and 'state.coeffs' not in rows and rows.count('at(*index)')==2
pc.write_text(s[:k]+own+rows+s[k:])
row_src=Path('brakefold/src/qafold/encoding/row_major.rs')
row_src.write_text(row_src.read_text()+'\n'+(D/'row_layout.rs').read_text())

b3=(bench/'experiment_ligero_qa_b3.rs').read_text()
cm='BenchPC::commit(&pp, &coeffs, &(), &(), &()).unwrap()'
for tag in ['owned','rows']:
    name='experiment_ligero_qa_'+tag
    if tag=='owned':
        s=once(b3,cm,'BenchPC::commit_owned(&pp, coeffs, &(), &(), &()).unwrap()')
    else:
        # Use the same field type as the SIMD backend. The Montgomery modulus
        # and canonical little-endian wire values agree with the column driver.
        a=b3.index('#[derive(MontConfig)]')
        b=b3.index('#[derive(Clone, Debug, Default)]',a)
        s=b3[:a]+'type Fr=brakefold::qafold_short::Mersenne127;\n\n'+b3[b:]
        s=s.replace('    fields::{Fp128, MontBackend, MontConfig},\n','')
        s=once(s,'    let setup_time = setup_start.elapsed();','    let code=row_code(&pp);\n    let setup_time = setup_start.elapsed();')
        s=once(s,cm,'commit_rows(&pp, &code, coeffs)')
        s=once(s,'BenchPC::open(&pp,','BenchPC::open_rows(&pp,')
        s+='\n'+(D/'direct.rs').read_text()
    (bench/(name+'.rs')).write_text(s)
    with Path('brakefold/Cargo.toml').open('a') as f:
        f.write(f'\n[[bench]]\nname = "{name}"\npath = "bench/{name}.rs"\nharness = false\n')

runpy.run_path(str(D/'quasar_control.py'))
after=sources()
diff={k:v for k,v in after.items() if recorded.get(k)!=v}
assert len(diff)==11,len(diff)
print('Scratch source changes:',sorted(diff))
(root.parent/'adapters.json').write_text(json.dumps(diff,indent=2,sort_keys=True)+'\n')
