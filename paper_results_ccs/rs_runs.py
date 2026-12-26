"""Goldilocks controls. The ReedWeave opening is univariate."""
import csv, json, os, re, resource, subprocess
from observe import HERE, P, start, run, sha, utc

SEEDS={1:5906189436823077632,2:5906189436823143168}
SIFT=('sift-2','sift-4')
RW=('reedweave-ub','reedweave-jb')

def decode(tag,path=P):
    log=(path/(tag+'.log')).read_text()
    if tag.startswith('sift-'):
        _,rate,rep=tag.split('-')
        r,i=int(rate).bit_length()-1,int(rep)
        d=json.loads((path/(tag+'.metrics.json')).read_text())
        assert (d['num_variables'],d['threads'],d['rate'],d['seed'])==(30,32,r,SEEDS[r]+i)
        # Sift writes plan_ref.security (a floating-point estimate), not the integer request.
        assert d['verifier_reps']==100 and d['regime']=='Sift' and d['security_bits']>=100
        assert d['policy']=='mem:128g' and d['initial_rate_den']==1<<r
        assert 'PoW=0' in log and '(avg over 100 reps)' in log
        assert d['verify_merkle_nodes']+d['verify_fs_hashes']==d['verify_total_hashes']
        assert d['hash'].lower()=='blake3' and d['ext_degree']==3
        assert d['r_schedule']==([1,6,10,14,17,21] if r==1 else [2,7,11,15,19])
        assert d['commit_bytes']+d['open_bytes']==d['total_bytes']
        c,o,p=[d[k+'_total_ms']/1000 for k in ('commit','open','prover')]
        assert abs(c+o-p)<1e-7
        # A run has both a JSON record and a human-readable receipt. Compare them
        # at the precision printed by src/bin/main.rs, including the time-unit suffix.
        times,=re.findall(r'^Prover time:\s+([\d.]+)ms \+ ([\d.]+)ms = ([\d.]+)ms$',log,re.M)
        assert all(abs(float(x)-y*1000)<=.050001 for x,y in zip(times,(c,o,p)))
        size,=re.findall(r'^Proof size:\s+([\d.]+) KiB \((\d+) B commit \+ ([\d.]+) KiB open\)$',log,re.M)
        assert int(size[1])==d['commit_bytes']
        assert all(abs(float(x)-d[k]/1024)<=.005001 for x,k in zip(size[::2],('total_bytes','open_bytes')))
        (v,unit),=re.findall(r'^Verifier time:\s+([\d.]+)(ns|µs|us|ms|s) ',log,re.M)
        factor={'ns':1e-6,'µs':1e-3,'us':1e-3,'ms':1,'s':1e3}[unit]
        assert abs(float(v)*factor-d['verify_avg_total_ms'])<=factor*.005001+1e-6
        assert f'Saved JSON:    data/{tag}.metrics.json' in log
        return [dict(rep=i,commit_s=c,open_s=o,prover_s=p,verifier_ms=d['verify_avg_total_ms'],
                     cm_bytes=d['commit_bytes'],proof_bytes=d['open_bytes'],native_bytes=d['total_bytes'],
                     plan_bits=d['security_bits'],verify_hashes=d['verify_total_hashes'],verifier_reps=d['verifier_reps'])]
    assert tag in RW
    ub=tag==RW[0]
    sub='ReedWeave_'+tag[-2:].upper()
    res=[]
    assert log.count('WARMUP VERIFIED ')==1
    assert 'threads=32 timing_model=core-hot-verify verify_repetitions=32 verify_warmups=1' in log
    assert re.findall(r'^VERIFIED .*? repetition=(\d+) ',log,re.M)==['1','2','3']
    for i,d in enumerate(csv.DictReader((path/sub/'goldilocks.csv').read_text().splitlines(keepends=True)),1):
        assert d['base_field']=='goldilocks'
        assert [int(d[k]) for k in ['log_d','blowup','m','extension_degree','threads','num_queries','terminal_coefficients']]==[30,4,64,3,32,148 if ub else 101,256]
        if not ub:assert d['agreement_numerator']=='501' and d['agreement_denominator']=='1000'
        b=int(re.search(r'VERIFIED .*? repetition='+str(i)+r' proof_size=([0-9]+)',log)[1])
        assert abs(float(d['proof_size_KiB'])*1024-b)<.52
        c,o,v=[float(d[k+'_time_ms']) for k in ('commit','open','verify')]
        res.append(dict(rep=i,commit_s=c/1000,open_s=o/1000,prover_s=(c+o)/1000,
                        verifier_ms=v,proof_bytes=b,native_bytes=b,verifier_reps=32))
    assert len(res)==3
    return res

def main():
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',CARGO_BUILD_JOBS='12')
    for k in ['CARGO_ENCODED_RUSTFLAGS','CARGO_TARGET_DIR']:env.pop(k,None)
    build={}
    exes={}
    for d,opts,names in [('sift','--bin main',['main']),
                         ('ReedWeave','-p reedweave-ub-bench -p reedweave-jb-bench',[n+'-bench' for n in RW])]:
        cmd=['cargo','+1.95.0','build','--release','--locked','--offline',*opts.split()]
        subprocess.run(cmd,cwd=d,env=env,check=True)
        for n in names:exes[n]='./'+d+'/target/release/'+n
        build[d]=dict(build=cmd,flags=env['RUSTFLAGS'],lock_sha256=sha(HERE/d/'Cargo.lock'),
                     compiler=subprocess.check_output(['rustc','+1.95.0','-Vv'],text=True),
                     executables={n:sha(exes[n]) for n in names})
    start()
    f=P/'rs.json'
    if f.exists():assert json.loads(f.read_text())==build
    else:f.write_text(json.dumps(build,indent=2,sort_keys=True)+'\n')
    resource.setrlimit(resource.RLIMIT_AS,(330<<30,330<<30))
    for i in range(4):
        for r in ([1,2] if i%2==0 else [2,1]):
            tag=f'sift-{1<<r}-{i}'
            if not (P/(tag+'.json')).exists():
                run(tag,[exes['main'],'-d','30','-r',str(r),'--threads','32','--schedule','mem:128g',
                    '--prover-weight','10','--seed',str(SEEDS[r]+i),'--reps','100',
                    '--out-json','data/'+tag+'.metrics.json'])
            print(utc(),tag,decode(tag),flush=True)
    for tag in RW:
        ub=tag==RW[0]
        if not (P/(tag+'.json')).exists():
            # The top-level command normally starts the very same worker in a child.
            # Direct invocation includes all threads in the external process sampler.
            run(tag,[exes[tag+'-bench'],'run','--worker','--threads','32','--no-binding',
                '--config','ReedWeave/configs/reedweave_'+tag[-2:]+'.toml','--out','data',
                '--log-d','30','--m','64','--extension-degree','3','--blowup','4',
                '--terminal-coefficients','256','--num-queries','148' if ub else '101',
                '--repetitions','3','--verify-repetitions','32',
                *([] if ub else ['--agreement-numerator','501','--agreement-denominator','1000'])])
        print(utc(),tag,decode(tag),flush=True)
    (P/'rs.done').write_text(utc()+'\n')
if __name__=='__main__':main()
