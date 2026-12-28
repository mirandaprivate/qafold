"""One-core SPIN calibration at K = 2^16 on 512 MiB."""
from pathlib import Path
import csv,hashlib,json,statistics as st,math,sys
import audit,spin_runs
from audit import ROOT

def published(source=None):
    """The reference rows are only for calibration at their actual 512 MiB input."""
    records=list(csv.DictReader((ROOT/'published/spin.csv').read_text().splitlines()))
    assert len(records)==2
    out={}
    for r in records:
        mode=r['scheme'].removeprefix('spin-')
        fast=mode=='turbo'
        assert mode in spin_runs.PROFILES and (r['k'],r['threads'],r['pooled_trials'])==('32','1','14' if fast else '10')
        k=int(r['configuration'][1:3])
        assert r['configuration']==f'k{k}-w{1 if fast else 2}' and k==16
        if source:
            f=(source/'research/paper/data'/r['source'].split('/')[-1]).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(f)).encode()+b'\x00'+f).hexdigest()==r['git_blob']
            pcs=json.loads(f)['pcs']
            raw=(pcs if fast else pcs['rows'])[r['configuration']]
            assert int(r['pooled_trials'])==raw.get('trials',raw.get('samples'))
            assert all(float(r[key])==raw[key] for key in ['commit_ms','open_ms','total_ms','verify_ms','proof_bytes'])
        out[mode,k]=r
    assert len(out)==2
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
        trials.append(dict(tag=tag, warmup=d['trial']==0,**d))
        procs.append(proc)
    assert len(trials)==8
    spin_runs.compare(trials)
    audit.annotate_load(data,procs)
    assert not {r['tag'] for r in main}&{r['tag'] for r in procs}
    combined=sorted([*main,*procs],key=lambda p:p['started'])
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
            res=dict(profile=mode,log_bits=bits,log_k=k,log_rows=bits-k,workers=w,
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

def name(r):return r['profile'].capitalize()

def export(data,out,procs):
    from render import number
    trials, processes=collect(data,procs)
    rows=summary(trials)
    audit.write_csv(out/'spin-trials.csv',trials)
    audit.write_csv(out/'spin-processes.csv',processes)
    audit.write_csv(out/'spin-comparison.csv',rows)
    return ''.join(r'\newcommand{\swSpin'+name(r)+suffix+'}{'+number(r[k])+'}\n'
                   for r in rows for suffix,k in [('Calibration','prover_s'),('Reference','author_prover_s')])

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
