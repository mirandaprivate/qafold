"""Independent SPIN-Brakedown comparison with two matrix shapes and matched calibration runs."""
from pathlib import Path
import csv,hashlib,json,statistics as st,math,sys
import audit,spin_runs
from audit import ROOT

def published(source=None):
    """The reference rows are only for calibration at their actual 512 MiB input."""
    records=list(csv.DictReader((ROOT/'published/spin.csv').read_text().splitlines()))
    assert len(records)==4
    out={}
    for r in records:
        mode=r['scheme'].removeprefix('spin-')
        fast=mode=='turbo'
        assert mode in spin_runs.PROFILES and (r['k'],r['threads'],r['pooled_trials'])==('32','1','14' if fast else '10')
        k=int(r['configuration'][1:3])
        assert r['configuration']==f'k{k}-w{1 if fast else 2}' and k in (16,18)
        if source:
            f=(source/'research/paper/data'/r['source'].split('/')[-1]).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(f)).encode()+b'\x00'+f).hexdigest()==r['git_blob']
            pcs=json.loads(f)['pcs']
            raw=(pcs if fast else pcs['rows'])[r['configuration']]
            assert int(r['pooled_trials'])==raw.get('trials',raw.get('samples'))
            assert all(float(r[key])==raw[key] for key in ['commit_ms','open_ms','total_ms','verify_ms','proof_bytes'])
        out[mode,k]=r
    assert len(out)==4
    return out

def collect(data,main=()):
    assert (data/'spin.done').is_file()
    trials=[]
    procs=[]
    for tag,argv,workers in spin_runs.cases():
        proc=audit.receipt(data,tag)
        d=spin_runs.decode((data/(tag+'.log')).read_text(),argv,workers)
        audit.check_build(data,'spin-'+d['profile'],tag)
        assert proc['physical_cores']==workers
        if data==ROOT/'data':
            assert d['wide512']==1 and d['backend']=='avx512'
        primary=(d['log_bits'],d['log_k'],d['workers'])==spin_runs.PRIMARY
        trials.append(dict(tag=tag,main_profile=primary,warmup=d['trial']==0,**d))
        procs.append(proc)
    assert len(trials)==48
    spin_runs.compare(trials)
    # These AVX2 results were measured separately on a development machine.
    # None of its timings enter the comparison. Use only deterministic outputs.
    with (ROOT/'drivers/spin/avx2-check.csv').open() as f:
        known_answers=list(csv.DictReader(f))
    assert len(known_answers)==8
    outputs={(d['profile'],d['log_k']):d for d in trials if d['log_bits']==32 and d['workers']==32 and d['trial']==0}
    assert {(a['profile'],int(a['log_k']),int(a['workers'])) for a in known_answers}=={
        (m,k,t) for m in spin_runs.PROFILES for k in (16,18) for t in (1,4)}
    for a in known_answers:
        assert a['backend']=='avx2' and a['log_bits']=='32' and a['trial']=='0'
        result=outputs[a['profile'],int(a['log_k'])]
        assert all(a[key]==str(result[key]) for key in ['cm_hash','proof_hash','proof_bytes','claim'])
    audit.annotate_load(data,procs)
    known={r['tag']:r for r in main}
    if main:
        shared={r['tag'] for r in trials if r['main_profile']}
        assert set(known)&{r['tag'] for r in trials}==shared
        assert all(known[p['tag']]==p for p in procs if p['tag'] in shared)
    combined=sorted([*main,*(p for p in procs if p['tag'] not in known)],key=lambda p:p['started'])
    assert all(x['ended']<=y['started'] for x,y in zip(combined,combined[1:]))
    return trials,procs

def summary(trials):
    refs=published()
    rows=[]
    for bits,k,w in spin_runs.CASES:
        for mode in spin_runs.PROFILES:
            records=[t for t in trials if (t['log_bits'],t['log_k'],t['workers'],t['profile'])==(bits,k,w,mode) and not t['warmup']]
            assert sorted(r['trial'] for r in records)==[1,2,3]
            med=lambda field:st.median(r[field] for r in records)
            res=dict(profile=mode,log_bits=bits,log_k=k,log_rows=bits-k,workers=w,main_profile=(bits,k,w)==spin_runs.PRIMARY,
                     reps=3,with_claim_s=st.median(r['prover_s']+r['claim_s'] for r in records))
            for key in ['setup_s','claim_s','encode_s','leaves_s','parents_s','commit_s','fold_s','auth_s','open_s','prover_s',
                        'proof_bytes','verifier_ms','unique','path_hashes']:
                res[key]=med(key)
            res.update(proof_mib=res['proof_bytes']/2**20,lo_s=min(t['prover_s'] for t in records),hi_s=max(t['prover_s'] for t in records))
            if bits==32 and w==1:
                ref=refs[mode,k]
                res.update(author_commit_s=float(ref['commit_ms'])/1000,author_open_s=float(ref['open_ms'])/1000,
                           author_prover_s=float(ref['total_ms'])/1000,author_verifier_ms=float(ref['verify_ms']),
                           author_bytes=int(ref['proof_bytes']),author_trials=int(ref['pooled_trials']))
                res.update(time_ratio=res['prover_s']/res['author_prover_s'],
                           byte_delta_pct=100*(res['proof_bytes']/res['author_bytes']-1))
            rows.append(res)
    return rows

def name(r):return 'IMT' if r['profile']=='imt' else 'Turbo'

def text(rows):
    out=['# SPIN-Brakedown on the comparison host','',
         'We use the [published SPIN encoder](https://github.com/ladnir/spin_codes/tree/bac3385df939a3fc2842229c6993d1c80c24c6b9/spin) in an [independent PCS implementation](../drivers/spin/spin_pcs.cpp) that follows the [protocol appendix](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/pcs.tex). The public data identify Hypercat as the original benchmark. We could not locate that driver in the release. The transcript encoding, tree layout and timings below belong to our driver.',
         '', 'The same Brakedown opening uses two half-rate encoders. '
         '[BCH–IMT](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/finite_certificates.tex#L30-L67) '
         'uses a fixed binary [256,128] outer code, single-bit routing, and 128-bit steps with a 19-bit state. '
         '[Turbo](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/turbo_spin.tex#L12-L38) '
         'uses eight RS[8,4] rows over GF(16), randomized column maps, four-bit packets, and 64-bit steps with a 22-bit state. '
         'The proof format and number of draws are unchanged.',
         '', '## Measured 16 GiB inputs','',
         'Each opening concerns 2³⁷ Boolean coefficients. The main table uses the longer rows (K = 2¹⁸) of the two published dimensions. We also run K = 2¹⁶. Both shapes have R = 2³⁷/K rows, inverse rate two and 2,045 draws with replacement. All runs use 32 workers. The two shapes map the same bit string and point to the same evaluation.',
         '',
         '| Code | log₂ K | log₂ R | Commit (s) | Open (s) | P (s) | E + P (s) | Proof (MiB) | V (ms) |',
         '|:--|--:|--:|--:|--:|--:|--:|--:|--:|']
    for r in rows:
        if r['log_bits']==37:
            out.append('| '+' | '.join([name(r),str(r['log_k']),str(r['log_rows'])]+[f"{r[k]:.3f}" for k in ['commit_s','open_s','prover_s','with_claim_s','proof_mib','verifier_ms']])+' |')
    out+=['','P adds Commit and Open per trial. E evaluates the claim independently. The QAFold timer includes its own evaluation. SPIN follows the published boundary and takes this value as input. E + P includes that additional work. We exclude reusable setup, buffer allocation before Commit, outer serialization and decoding. The verifier receives the deserialized opening. Every timed proof passes a serialize–decode–verify round trip. Times are medians of three fresh processes after one discarded run. Columns are aggregated separately.',
          '', '## Cost by phase at 16 GiB','',
          '| Code | log₂ K | Encode (s) | Column hashes (s) | Parents (s) | Two folds (s) | Queries and paths (s) | P range (s) |',
          '|:--|--:|--:|--:|--:|--:|--:|--:|']
    for r in rows:
        if r['log_bits']==37:
            out.append('| '+' | '.join([name(r),str(r['log_k'])]+[f"{r[k]:.3f}" for k in ['encode_s','leaves_s','parents_s','fold_s','auth_s']]+[f"{r['lo_s']:.3f}–{r['hi_s']:.3f}"])+' |')
    out+=['', 'The commitment is a separate 32-byte root. The wire proof contains two length-K vectors over GF(2¹²⁸), one packed R-bit column per distinct query, and one 32-byte digest per missing sibling in the shared Merkle proof. The verifier reconstructs the sorted query indices from the transcript. The byte count is 32K + R × unique/8 + 32 × path_hashes. No repetition of the same column is necessary.',
          '', '## Check at the published 512 MiB scale','',
          'The [author records](../published/spin.csv) report one Ryzen 9 7950X worker with a requested 4.5 GHz clock. Here the single worker uses one Xeon Gold 6342 core on the shared host. The reference medians pool 10 IMT and 14 Turbo trials. Here each median uses three trials. A difference in time combines hardware, load, packing, memory traffic and driver choices.',
          '',
          '| Code | log₂ K | Authors P (s) | Our 1-core P (s) | Our 32-core P (s) | 1-core ratio | Authors bytes | Our bytes | Δ bytes (%) | Authors V (ms) | Our 1-core V (ms) |',
          '|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    for r in rows:
        if 'author_bytes' in r:
            other,=[a for a in rows if a['log_bits']==32 and a['profile']==r['profile'] and a['log_k']==r['log_k'] and a['workers']==32]
            out.append(f"| {name(r)} | {r['log_k']} | {r['author_prover_s']:.3f} | {r['prover_s']:.3f} | {other['prover_s']:.3f} | {r['time_ratio']:.2f}× | {r['author_bytes']} | {r['proof_bytes']} | {r['byte_delta_pct']:+.3f} | {r['author_verifier_ms']:.2f} | {r['verifier_ms']:.2f} |")
    out+=['','Each paired 1- and 32-core run agrees on the claim, commitment digest, serialized proof digest and byte count. The four 512 MiB checks with trial index zero also agree with [independent AVX2 results](../drivers/spin/avx2-check.csv) on a second CPU using one and four threads. We cannot check wire compatibility with Hypercat. Query collisions and the authentication encoding affect byte counts. Each excluded run also checks changes to the statement, both folds, a column, a path digest and the wire length.',
          '', 'See the [trial logs](spin-trials.csv), [medians](spin-comparison.csv), [process records](spin-processes.csv) and [benchmark guide](../README.md).','']
    return '\n'.join(out)

def export(data,out,main=(),table=None):
    trials,procs=collect(data,main)
    rows=summary(trials)
    for r in rows:
        if table and r['main_profile']:
            a=table['spin-'+r['profile']]
            assert a['origin']=='fresh' and a['status']=='measured' and a['k']==37 and a['workers']==32
            for k in ('commit_s','open_s','prover_s','proof_bytes','verifier_ms','with_claim_s'):
                assert math.isclose(r[k],a[k],rel_tol=1e-12)
    audit.write_csv(out/'spin-trials.csv',trials)
    audit.write_csv(out/'spin-processes.csv',procs)
    audit.write_csv(out/'spin-comparison.csv',rows)
    (out/'spin-results.md').write_text(text(rows),encoding='utf8')
    return rows

def stage(work,cache=None):
    import shutil,subprocess,urllib.request
    import prepare
    if work.is_relative_to(ROOT.parent):raise ValueError('Choose a new directory outside the artifact.')
    work.mkdir(parents=True,exist_ok=False)
    prepare.checkout(work,cache,only={'spin-src'})
    shutil.copytree(ROOT/'drivers/spin',work/'spin-driver')
    for name in ['observe.py','host_load.py','spin_runs.py']:
        shutil.copyfile(ROOT/name,work/name)
    (work/'src').mkdir()
    shutil.copyfile(ROOT/'interleave.c',work/'src/interleave.c')
    subprocess.run(['cc','-O2','interleave.c','-o','interleave'],cwd=work/'src',check=True)
    # Use Cargo's pinned Flock dependency if cached. The build script also
    # checks the archive digest independently before extracting any sources.
    h='0aa83c34e62843d924f905e0f5c866eb1dd6545fc4d719e803d9ba6030371fce'
    crate=work/'blake3-1.8.5.crate'
    cached=next((f for f in sorted(Path.home().glob('.cargo/registry/cache/*/'+crate.name)) if audit.sha(f)==h),None)
    if cached:shutil.copyfile(cached,crate)
    else:
        with urllib.request.urlopen('https://static.crates.io/crates/blake3/'+crate.name,timeout=120) as fp:
            crate.write_bytes(fp.read(2**21))
    if audit.sha(crate)!=h:raise ValueError('Unexpected BLAKE3 archive')

def rerun(work):
    import subprocess
    from integrity import inventory
    inventory()
    stage(work)
    py=[sys.executable,'-B']
    subprocess.run([*py,'spin-driver/build.py'],cwd=work,check=True)
    (work/'data').mkdir()
    with subprocess.Popen([*py,'spin_runs.py'],cwd=work) as p:
        with subprocess.Popen([*py,'host_load.py',str(p.pid)],cwd=work) as monitor:
            rc=p.wait()
            mon=monitor.wait()
    if rc or mon:raise RuntimeError('Execution failed. See the logs in the working directory.')
    out=work/'generated'
    out.mkdir()
    export(work/'data',out)
    print('Results:',out/'spin-results.md')

if __name__=='__main__':
    import argparse
    if not __debug__:raise SystemExit('Python assertions are required.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True,help='new scratch directory on the benchmark host')
    rerun(ap.parse_args().run.resolve())
