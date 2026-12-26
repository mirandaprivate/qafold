"""One-bit integer MLEs and single-core lattice controls, outside the M127 ranking."""
import json,os,subprocess,re,resource,sys
from pathlib import Path
from observe import start,run,run_bounded,sha,utc,HERE,P

def bitz(tag,path=P):
    s=(path/(tag+'.log')).read_text()
    _,k,i=tag.split('-')
    n=int(k)
    assert n in (31,33,35)
    line,=[x for x in s.splitlines() if x.strip().startswith('RESULT schema=') and ' bench=pcs ' in x]
    kv=dict(t.split('=',1) for t in line.split() if '=' in t)
    assert kv['n']==k and kv['threads']=='32' and kv['reps']==kv['verified_samples']=='1'
    assert f'data={1<<(int(k)-13)} KiB' in s and int(k)==sum(map(int,kv['shape'].split(':')[:2]))
    assert kv['shape']==f'{(n+7)//2}:{(n-7)//2}:1'
    assert kv['proof_open_bytes']==kv['proof_bytes']
    c=float(kv['s1_commit_ms'])/1000
    o=float(kv['s5_open_ms'])/1000
    b=int(kv['proof_bytes'])
    assert abs(c+o-float(kv['prove_ms'])/1000)<5e-6
    return dict(rep=int(i),commit_s=c,open_s=o,prover_s=c+o,verifier_ms=float(kv['verify_ms']),
                proof_bytes=b,cm_bytes=None,native_bytes=b)

def la(tag,path=P):
    # Native program prints sums of stage medians, with sizes rounded to 0.1 KiB.
    s=(path/(tag+'.log')).read_text()
    assert s.count('verification: accepted')==2 and 'tampered fold: rejected' in s
    res=[]
    for arm in s.split('=== plain-bd ==='):
        prover=arm.split('\nPROVER\n')[1].split('\nSTATEMENT')[0]
        verifier=arm.split('\nVERIFIER\n')[1].split('\nwire:')[0]
        def tm(part,key):
            return float(re.search(r'^  '+key+r'\s+([.\d]+) ms',part,re.M)[1])
        c=tm(prover,r'commit(?: \(with the digits\))?')/1000
        # Match upstream crates/bench/tables.py. Preserve the wire-inclusive cost too.
        p=tm(prover,'total except encode')/1000
        v=tm(verifier,'total except decode')
        full=tm(prover,'total')/1000
        full_v=tm(verifier,'total')
        assert full>=p>c and full_v>=v>0
        wire=arm.split('\nwire:')[1].splitlines()[0]
        cm,r,w,b=map(float,re.findall(r'([\d.]+) KB',wire))
        assert abs(cm+r+w-b)<0.21
        res.append(dict(rep=1,commit_s=c,open_s=p-c,prover_s=p,verifier_ms=v,
                        proof_bytes=round((r+w)*1024),cm_bytes=round(cm*1024),native_bytes=round(b*1024),
                        wire_inclusive_prover_s=full,wire_inclusive_verify_ms=full_v))
    assert len(res)==2
    return res

def main():
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',CARGO_BUILD_JOBS='12')
    for k in ['CARGO_ENCODED_RUSTFLAGS','CARGO_TARGET_DIR']:env.pop(k,None)
    logs={}
    exes={}
    for d,v,name,opts in [('lattice','nightly-2026-03-21','labinius','build --release -p labinius-bench --bin labinius'),
        ('BitZ-PoC','1.98.1','pcs','bench --no-run --bench pcs --features span-metrics,bench-peak-memory')]:
        if d=='BitZ-PoC' and (HERE/'rust-bit').is_dir():env['RUSTUP_HOME']=str(HERE/'rust-bit')
        cmd=['cargo','+'+v,*opts.split(),'--locked','--offline','--message-format=json-render-diagnostics']
        proc=subprocess.run(cmd,cwd=d,env=env,stdout=subprocess.PIPE,text=True,check=True)
        exe,=[Path(o['executable']) for o in map(json.loads,proc.stdout.splitlines()) if o.get('executable') and o['target']['name']==name]
        exes[d]='./'+str(exe.relative_to(HERE))
        logs[d]=dict(build=cmd,flags=env['RUSTFLAGS'],lock_sha256=sha(HERE/d/'Cargo.lock'),executable=sha(exe),
                compiler=subprocess.check_output(['rustc','+'+v,'-Vv'],env=env,text=True))
    f=P/'additional.json'
    if f.exists():assert json.loads(f.read_text())==logs
    else:f.write_text(json.dumps(logs,indent=2,sort_keys=True)+'\n')
    start()
    resource.setrlimit(resource.RLIMIT_AS,(341<<30,341<<30))
    for k,suite in [(18,'s'),(20,'m'),(22,'l'),(24,'xl')]:
        tag='labinius-'+str(k)
        if not (P/(tag+'.json')).exists():
            run(tag,[exes['lattice'],'--suite',suite],dict(BENCH_CPU=3),interval=.1,one=True)
        print(utc(),tag,la(tag),flush=True)
    # The release requires 20 <= t + s <= 35. Keep t - s = 7 throughout.
    for k in [31,33,35]:
        for i in range(4):
            tag=f'bitz-{k}-{i}'
            if not (P/(tag+'.json')).exists():
                run_bounded(tag,[exes['BitZ-PoC']],dict(BITZ_BENCH_SHAPES=f'{(k+7)//2}:{(k-7)//2}:1',BITZ_BENCH_REPS=1,
                    BITZ_BENCH_FILL=1,BITZ_LIG_PROFILE='custom:1:4',MALLOC_ARENA_MAX=4),ceiling=341,reserve=11)
            print(utc(),tag,bitz(tag),flush=True)
    (P/'additional.done').write_text(utc()+'\n')

if __name__=='__main__':main()
