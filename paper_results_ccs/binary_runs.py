"""16 GiB binary workloads. Run sequentially and preserve native timing boundaries."""
import csv, json, os, re, subprocess, resource, sys
from pathlib import Path
from observe import sha, run, P, HERE, utc, start
B=HERE/'binary'
V='nightly-2026-03-21'
SPEC={
    'Castor':('bench_pcs',''),
    'binary-hyperfold':('bench_pcs','--no-default-features --features parallel'),
    'upstream-flock':('pcs_full','-p flock-prover'),
    'binius2':('binius2-bench',''),
    'bolt-rs':('quick_bench','')
}
def build():
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',LC_ALL='C',CARGO_BUILD_JOBS='12')
    for k in ['CARGO_ENCODED_RUSTFLAGS','CARGO_TARGET_DIR']:env.pop(k,None)
    info=json.loads((B/'adapters.json').read_text())
    for f,h in info.items(): assert sha(f)==h[1]
    exe={}
    meta=dict(build={},adapters=info,flags=env['RUSTFLAGS'],
              compiler=subprocess.check_output(['rustc','+'+V,'-Vv'],text=True),
              julia_sha256=sha(B/'julia/julia-1.11.2/bin/julia'),
              julia_driver=sha('ligerito.jl'),julia_manifest=sha(B/'julia/source/Manifest.toml'),
              flock_fast37=sha(B/'upstream-flock/crates/flock-core/configs/ligerito/m37_fast.toml'),
              flock_driver=sha(B/'upstream-flock/crates/flock-prover/benches/pcs_full.rs'),
              binius_driver=sha(B/'binius2/src/main.rs'))
    for d,(target,more) in SPEC.items():
        print(utc(),'building',d,flush=True)
        cmd=['cargo','+'+V,*('bench --no-run --bench' if d=='upstream-flock' else 'build --release --bin').split(),
             target,*more.split(),'--locked','--offline','--message-format=json-render-diagnostics']
        result=subprocess.run(cmd,cwd=B/d,env=env,text=True,stdout=subprocess.PIPE,check=True)
        exe[d],=[Path(o['executable']) for o in map(json.loads,result.stdout.splitlines()) if o.get('executable') and o['target']['name']==target]
        meta['build'][d]={'command':cmd,'exe_sha256':sha(exe[d]),'lock_sha256':sha(B/d/'Cargo.lock')}
    f=P/'binary.json'
    if f.exists():assert json.loads(f.read_text())==meta
    else:f.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    return {d:'./'+str(x.relative_to(HERE)) for d,x in exe.items()}

def rows(tag,path=P):
    log=(path/(tag+'.log')).read_text()
    def one(pattern):
        m,=re.findall(pattern,log,re.M)
        return m
    def row(i,c,o,v,cm,proof,native=None,**kw):
        return dict(rep=i,commit_s=c,open_s=o,prover_s=c+o if None not in (c,o) else None,
            verifier_ms=v,cm_bytes=cm,proof_bytes=proof,native_bytes=proof if native is None else native,**kw)
    if tag=='castor':
        assert 'CASTOR16,1073741824,17179869184' in log and 'threads=32 ' in log
        root=int(one(r'Outer commitment root\s+(\d+) B'))
        tags=re.findall(r'Outer row tags \(B_0\)\s+(\d+) B',log)
        cm=root+sum(map(int,tags))
        matches=re.findall(r'^sample=(\d+) commit_ms=(\S+) open_ms=(\S+) verify_ms=(\S+) .*proof_bytes=(\d+)$',log,re.M)
        assert [int(t[0]) for t in matches]==[1,2,3]
        return [row(int(i),float(c)/1000,float(o)/1000,float(v),cm,int(b)-cm,int(b)) for i,c,o,v,b in matches]
    if tag=='binary-hyperfold':
        trials=list(csv.DictReader((path/(tag+'.csv')).read_text().splitlines(keepends=True)))
        schedule,=json.loads((path/'binary-schedule.json').read_text())
        mode=schedule['params']['distance_mode']
        assert mode in ('PrimalDual','Analytic')
        q=2001 if mode=='PrimalDual' else 1281
        assert schedule['queries']==q and schedule['mu_0']==9
        assert schedule['params']['matrix_kind']=='Specialized'
        out=[]
        assert len(trials)==3
        for i,r in enumerate(trials):
            assert tuple(r[k] for k in ('mu','r','c','base_field_bits','security_bits','trial','storage'))==('30','8','2','128','100',str(i),'bf128')
            assert int(r['queries'])==q and (r['d'],r['mu0'])==('7','9')
            cm,cw=map(int,one(fr'^BINARY16,{i},32,17179869184,(\d+),(\d+)$'))
            # Save both the native field/digest count and bincode wire size.
            b=int(r['proof_bytes'])
            out.append(row(i+1,float(r['commit_ms'])/1000,float(r['open_ms'])/1000,float(r['verify_ms']),cm,b-cm,b,
                           wire_open_bytes=int(r['wire_proof_bytes'])-cw,wire_cm_bytes=cw,
                           distance_mode=mode,queries=q))
        return out
    if tag=='ligerito':
        out=[]
        for i in range(4):
            p,b,cm,v=one(fr'^LIGERITO16,{i},32,17179869184,[^,]+,[^,]+,([^,]+),(\d+),(\d+),([^,]+),true$')
            if i:
                a=row(i,None,None,float(v)*1000,int(cm),int(b)-int(cm),int(b))
                a['prover_s']=float(p)
                out.append(a)
        return out
    name,ix=tag.rsplit('-',1)
    i=int(ix)
    if name=='flock':
        d=json.loads(one('^FLOCK_PCS_METRICS_JSON,(.*)$'))
        m=json.loads(one('^FLOCK_PCS_METADATA_JSON,(.*)$'))
        assert (m['packed_input_bytes'],m['all_core_threads'],d['threads'],d['log_bits'],d['binary_bits'])==(2**34,32,32,37,2**37)
        assert all(d[k] is True for k in ['accepted','transcript_match','wrong_claim_rejected','claim_prepare_included_in_open','proof_deserialized_before_verify'])
        assert abs(d['open_s']-d['open_core_s']-d['claim_prepare_s'])<1e-6
        return [row(i,d['commit_s'],d['open_s'],1000*d['verifier_s'],d['commitment_bytes'],d['proof_bytes'],
                    helpers=m['native_hash_helpers'],claim_prepare_s=d['claim_prepare_s'])]
    if name=='binius64':
        d=dict(t.split('=',1) for t in one('^BINIUS_SHORT_RESULT,(.*)$').split(','))
        assert (d['verified'],d['threads'],d['log_elements'],d['bits_per_element'],d['raw_witness_b'])==('true','32','30','128',str(1<<34))
        assert 'verification: passed' in log
        assert abs(float(d['prove_s'])-float(d['pcs_commit_s'])-float(d['pcs_open_s']))<1e-6
        return [row(i,float(d['pcs_commit_s']),float(d['pcs_open_s']),float(d['verifier_ms']),None,
                    int(d['proof_size_b']),opening_core_s=float(d['pcs_opening_core_s']),prepare_trace_s=float(d['pcs_prepare_trace_s']))]
    assert name in ('bolt-xor','bolt32')
    degree,parts=one(fr'^BOLT16,{name},17179869184,(\d+),32,(.*)$')
    x,r,h,c=parts.split(',')
    assert int(degree)==(8 if name=='bolt-xor' else 16)
    assert abs(float(c)-float(x)-float(r)-float(h))<1e-6 and 'blake3' in log.lower()
    return [row(i,float(c),None,None,None,None,expander_s=float(x),rs_s=float(r),merkle_s=float(h))]

def main():
    assert __debug__
    exe=build()
    start()
    def case(tag,d,opts,env=None,**kw):
        if not (P/(tag+'.json')).exists():
            run(tag,[exe.get(d,d),*opts.split()],extra=env,**kw)
        print(tag,rows(tag),flush=True)
    # Process-wide virtual allocation guard for all subsequent children.
    resource.setrlimit(resource.RLIMIT_AS,(335<<30,335<<30))
    case('castor','Castor','--m 30 --r 5 --c 2 --witness-bits 128 --threads 32 --warmup 1 --iters 3 --rbr-bits 100 --radius-mode endpoint --seed 20261119')
    case('binary-hyperfold','binary-hyperfold','--mu 30 --r 8 --c 2 --base-field-bits 128 --threads 32 --security-bits 100 --distance-mode primal-dual --warmup 1 --iters 3 --csv data/binary-hyperfold.csv --schedule-json data/binary-schedule.json')
    # Cross-check the chosen public profile with the authors' verifier.
    sys.path.insert(0,str(B/'binary-hyperfold/scripts'))
    from derive_params import certify_schedule
    schedule,=json.loads((P/'binary-schedule.json').read_text())
    assert schedule['params']['distance_mode']=='PrimalDual'
    assert certify_schedule(schedule)['queries']==2001
    for i in range(4):
        case('flock-'+str(i),'upstream-flock','',dict(FLOCK_PCS_M=37))
        for name in ('bolt-xor','bolt32'):
            case(name+'-'+str(i),'bolt-rs','--no-isolation --hasher blake3 '+name)
        case('binius64-'+str(i),'binius2','-d 30 --bit-width 128 --verifier-warmups 0 --verifier-samples 1')
    case('ligerito','./binary/julia/julia-1.11.2/bin/julia',
        '--project=binary/julia/source --startup-file=no --threads=32 --gcthreads=1 ligerito.jl',
        dict(JULIA_DEPOT_PATH='binary/julia/depot',JULIA_PKG_OFFLINE='true',JULIA_NUM_PRECOMPILE_TASKS=1,OPENBLAS_NUM_THREADS=1))
    (P/'binary.done').write_text(utc()+'\n')

if __name__=='__main__': main()
