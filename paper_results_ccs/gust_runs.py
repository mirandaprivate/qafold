"""Extrapolation inputs only. No unsupported Gust profile is synthesized."""
import csv, json, os, subprocess, resource
from observe import HERE,P,start,run,sha,utc
src=HERE/'Gust'
rev='1084f80bb7c3a4d5ebf55df4790f984d7bc3fe58'
seed='0123456789abcdef'*4
def decode(tag,path=P):
    log=(path/(tag+'.log')).read_text().splitlines()
    header,=[l for l in log if l.startswith('backend,field,code,')]
    trials=list(csv.DictReader([header]+[s for s in log if s.startswith('gust,')]))
    parts=tag.split('-')
    field,rate,k=parts[1:4]
    binary=field=='binary128'
    assert len(trials)==(1 if binary else 4),tag
    assert [int(r['trial']) for r in trials]==([int(parts[4])] if binary else list(range(4)))
    setups=[float(r['pp_setup_ms'])/1000 for r in trials if r['pp_setup_ms']]
    assert len(setups)==1 and setups[0]>=0
    res=[]
    for r in trials:
        assert r['field'].lower()==field and r['rate']==rate and r['mu']==k
        assert r['workers']=='32' and r['pow_requested']=='0' and r['source_sha']==rev
        assert r['verify_mode']=='dedup' and r['variant']=='gust'
        assert r['setup_lifecycle']=='once-per-process' and r['security_bits']=='100' and r['pow_effective']=='0'
        assert r['code']==('add-rs' if binary else 'p8qa') and int(r['pp_bytes'])>0
        assert float(r['verify_ms'])>0 and int(r['verify_hashes'])>0
        i=int(r['trial'])
        assert int(r['warmup'])==int(not i)
        c,o=float(r['commit_ms'])/1000,float(r['open_ms'])/1000
        assert abs(c+o-float(r['prove_ms'])/1000)<2e-8
        cm,b=int(r['commitment_bytes']),int(r['proof_bytes'])
        res.append(dict(rep=i,commit_s=c,open_s=o,prover_s=c+o,verifier_ms=float(r['verify_ms']),
                        cm_bytes=cm,proof_bytes=b if binary else b-cm,native_bytes=b,queries=int(r['queries_total']),
                        process_pp_setup_s=setups[0],public_parameter_bytes=int(r['pp_bytes']),
                        parity_s=float(r['parity_ms'])/1000 if r['parity_ms'] else None,verify_hashes=int(r['verify_hashes'])))
    return res

def main():
    nightly='+nightly-2026-03-21'
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',GUST_SOURCE_SHA=rev,CARGO_BUILD_JOBS='12')
    for k in ['CARGO_ENCODED_RUSTFLAGS','CARGO_TARGET_DIR']:env.pop(k,None)
    cmd=['cargo',nightly,'build','--release','--locked','--offline','--bin','benchmark']
    subprocess.run(cmd,cwd=src,env=env,check=True)
    exe='./target/release/benchmark'
    meta=dict(build=cmd,flags=env['RUSTFLAGS'],rev=rev,lock_sha256=sha(src/'Cargo.lock'),
              compiler=subprocess.check_output(['rustc',nightly,'-Vv'],text=True),
              executable=sha(src/exe))
    f=P/'gust.json'
    if f.exists():assert json.loads(f.read_text())==meta
    else:f.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    start()
    resource.setrlimit(resource.RLIMIT_AS,(335<<30,335<<30))
    for k in [24,26,28]:
        for field in ('m127','binary128'):
            for rate in ('inflated','fixed'):
                for ix in (range(4) if field=='binary128' else [None]):
                    tag=f'gust-{field}-{rate}-{k}'
                    args=f'--run --backend gust --field {field} --rate {rate} --mu {k} --pow 0 --reps 1 --seed {seed} --threads 32'
                    if ix is not None:
                        args+=f' --trials 1 --warmup 0 --trial-index {ix}'
                        tag+='-'+str(ix)
                    else:args+=' --trials 3 --warmup 1'
                    if not (P/(tag+'.json')).exists():
                        run(tag,[exe,*args.split()],cwd=src,interval={24:.02,26:.1,28:.5}[k])
                    d=decode(tag)
                    print(utc(),tag,[round(r['prover_s'],3) for r in d],flush=True)
    (P/'gust.done').write_text(utc()+'\n')

if __name__=='__main__':main()
