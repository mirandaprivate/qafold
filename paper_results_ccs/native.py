"""Run one full throwaway pass, then three measured, cyclically rotated passes."""
import json, os, re, subprocess, sys
from pathlib import Path
from observe import HERE, P, start, run, sha, utc
from metrics import parse

src=HERE/'native'/'src'
targets=dict(ligero='experiment_ligero_qa',b3='experiment_ligero_qa_b3',
             owned='experiment_ligero_qa_owned',brakedown='experiment_brake')
order=['owned','b3','ligero','brakedown']

def config(s):
    cfg=dict(LOG_WITNESS=30,LOG_MIN_SIZE=30,LOG_MAX_SIZE=30,LOG_STEP=1)
    if s in ('ligero','b3','owned'):
        cfg.update(LIGERO_QA_VERIFY_WARMUPS=0,LIGERO_QA_VERIFY_SAMPLES=1,LIGERO_QA_VERIFY_BATCH_SIZE=1)
    return cfg

def build():
    assert __debug__ and (P/'hf.done').is_file()
    assert not any(k.startswith(('QA_', 'QAFOLD_', 'RAYON_', 'SHORT_')) for k in os.environ)
    cmd=['cargo','bench','--locked','--offline','-p','brakefold','--no-run','--message-format=json-render-diagnostics']
    for b in sorted(targets.values()):cmd.extend(['--bench',b])
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',LC_ALL='C',CARGO_BUILD_JOBS='12')
    env.pop('CARGO_TARGET_DIR',None)
    env.pop('CARGO_ENCODED_RUSTFLAGS',None)
    print(utc(),'building',flush=True)
    result=subprocess.run(cmd,cwd=src,env=env,stdout=subprocess.PIPE,text=True,check=True)
    exe={d['target']['name']:Path(d['executable']) for d in map(json.loads,result.stdout.splitlines()) if d.get('executable')}
    meta=dict(build=cmd,flags=env['RUSTFLAGS'],targets=targets,
              compiler=subprocess.check_output(['rustc','-Vv'],cwd=src,text=True),
              binaries={s:sha(exe[b]) for s,b in targets.items()},
              source_manifest='native-inputs.json',sources_sha256=sha('native-inputs.json'),lock_sha256=sha(src/'Cargo.lock'))
    f=P/'native.json'
    if f.exists(): assert json.loads(f.read_text())==meta
    else: f.write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    return {s:exe[b] for s,b in targets.items()}

def decode(s,log):
    r=parse('ligero' if s in ('owned','b3') else s,30,32,log)
    claim=re.search(r'^monomial_claim=([0-9a-f]{32})$',log,re.M)[1]
    assert 'actual_rayon_workers=32' in log
    cm,digest,b=re.search(r'^wire_root=([0-9a-f]{64}) wire_blake3=([0-9a-f]{64}) bytes=(\d+)$',log,re.M).groups()
    assert int(b)==r['proof_bytes']
    r.update(scheme=s,claim=claim,cm_hash=cm,proof_hash=digest)
    return r

def main():
    executable=build()
    start()
    common=None
    control=None
    for rep in range(4):
        offset=(0,0,2,0)[rep]
        for s in order[offset:]+order[:offset]:
            tag=f'{s}-{rep}'
            if not (P/(tag+'.json')).exists():
                run(tag,[str(executable[s])],config(s),cwd=src,minimum=210)
            log=(P/(tag+'.log')).read_text()
            r=decode(s,log)
            print(tag,r['prover_s'],r['proof_bytes'],r['claim'],flush=True)
            if common is None: common=r['claim']
            assert common==r['claim'],s
            if s in ('b3','owned'):
                key=(r['cm_hash'],r['proof_hash'],r['proof_bytes'])
                if control is None: control=key
                assert control==key,s
    (P/'native.done').write_text(utc()+'\n')

if __name__=='__main__': main()
