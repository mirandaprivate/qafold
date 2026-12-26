"""Run one full throwaway pass, then three measured, cyclically rotated passes."""
import json, os, re, subprocess, sys
from pathlib import Path
from observe import HERE, P, start, run, sha, utc
from metrics import parse

src=HERE/'native'/'src'
targets=dict(qa64='experiment_qafold_short_nonacc',ligero='experiment_ligero_qa',
             b3='experiment_ligero_qa_b3',owned='experiment_ligero_qa_owned',
             direct='experiment_ligero_qa_rows',brakedown='experiment_brake',quasar='experiment_quasar')
order=['qa64','direct','owned','b3','ligero','brakedown','quasar','qcached']

def config(s):
    cfg=dict(LOG_WITNESS=30,LOG_MIN_SIZE=30,LOG_MAX_SIZE=30,LOG_STEP=1)
    if s=='qa64':
        cfg.update(SHORT_FIELD='mersenne127',SHORT_WITNESS='random',SHORT_SECURITY_BITS=100,
                   QAFOLD_COLUMNS=64,QAFOLD_INDEX=2,QAFOLD_RECURSIVE_INDEX=2,
                   QAFOLD_SHORT_VERIFY_WARMUPS=0,QAFOLD_SHORT_VERIFY_SAMPLES=1,QAFOLD_SHORT_VERIFY_BATCH_SIZE=1)
    if s in ('ligero','b3','owned','direct'):
        cfg.update(LIGERO_QA_VERIFY_WARMUPS=0,LIGERO_QA_VERIFY_SAMPLES=1,LIGERO_QA_VERIFY_BATCH_SIZE=1)
    if s in ('quasar','qcached'):
        # At rate 1/2 the implementation accepts the 4-symbol RS base message.
        # The 2-symbol setting rejects valid proofs in its terminal Merkle check.
        cfg.update(QUASAR_ROWS=256,QUASAR_INDEX=2,QUASAR_SECURITY_BITS=100,QUASAR_BASEFOLD_QUERIES=249,
                   QUASAR_VERIFY_WARMUPS=0,QUASAR_VERIFY_SAMPLES=1,QUASAR_VERIFY_BATCH_SIZE=1,
                   QUASAR_FAST_PROVER=int(s=="qcached"),BASEFOLD_LOG_RATE=1,BASEFOLD_BASECODE_ROUNDS=2,BASEFOLD_RS_BASECODE='true')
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
              adapters=json.loads((src.parent/'adapters.json').read_text()),
              sources_sha256=sha('sources.json'),lock_sha256=sha(src/'Cargo.lock'))
    f=P/'native.json'
    if f.exists(): assert json.loads(f.read_text())==meta
    else: f.write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    return {s:exe[b] for s,b in targets.items()}

def decode(s,log):
    r=parse('ligero' if s in ('direct','owned','b3') else ('quasar' if s=='qcached' else s),30,32,log)
    if s=='qa64':
        d=json.loads(re.search('^QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,(.*)',log,re.M)[1])
        assert (d['witness_mode'],d['verifier_warmups'],d['verifier_samples'],d['verifier_batch_size'])==('random',0,1,1)
        assert 'RAYON_NUM_THREADS=32 rayon_workers=32' in log and 'hash_suite=blake3' in log
        point,claim=re.search(r'^statement point=([0-9a-f]{960}) value=([0-9a-f]{32})$',log,re.M).groups()
        assert all(int.from_bytes(bytes.fromhex(point[i:i+32]),'little')!=2**127-2 for i in range(0,len(point),32))
    else:
        claim=re.search(r'^monomial_claim=([0-9a-f]{32})$',log,re.M)[1]
        assert 'actual_rayon_workers=32' in log
    r.update(scheme=s,claim=claim,cm_hash='')
    if s in ('quasar','qcached'):
        assert 'basefold_log_rate=1 precomputed='+str(s=='qcached').lower() in log
    if s!='qa64':
        cm,digest,b=re.search(r'^wire_root=([0-9a-f]{64}) wire_blake3=([0-9a-f]{64}) bytes=(\d+)$',log,re.M).groups()
        assert int(b)==r['proof_bytes']
        r.update(cm_hash=cm,proof_hash=digest)
    return r

def main():
    executable=build()
    executable['qcached']=executable['quasar']
    qcontrol=None
    start()
    common=None
    control=None
    for rep in range(4):
        offset=(rep*2)%len(order)
        for s in order[offset:]+order[:offset]:
            tag=f'{s}-{rep}'
            if not (P/(tag+'.json')).exists():
                run(tag,[str(executable[s])],config(s),cwd=src,minimum=210)
            log=(P/(tag+'.log')).read_text()
            r=decode(s,log)
            print(tag,r['prover_s'],r['proof_bytes'],r['claim'],flush=True)
            if common is None: common=r['claim']
            assert common==r['claim'],s
            if s in ('quasar','qcached'):
                pair=(r['cm_hash'],r['proof_hash'],r['proof_bytes'])
                if qcontrol is None:qcontrol=pair
                assert qcontrol==pair,s
            if s in ('b3','owned','direct'):
                key=(r['cm_hash'],r['proof_hash'],r['proof_bytes'])
                if control is None: control=key
                assert control==key,s
    (P/'native.done').write_text(utc()+'\n')

if __name__=='__main__': main()
