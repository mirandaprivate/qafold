"""Run the local SPIN-Brakedown driver after building the two public SPIN backends."""
import json, math, re, resource
from pathlib import Path
from observe import P,HERE,sha,run,start,utc

PROFILES=('imt','turbo')
# (log of input bits, log of dimension K, physical worker budget)
PRIMARY=(37,18,32)
CASES=((32,16,1),(32,16,32),(32,18,1),(32,18,32),PRIMARY,(37,16,32))
EXE='spin-build/spin-pcs'
def cases():
    for bits,k,workers in CASES:
        for i in range(4):
            # Alternate encoder order. Pass zero checks tampering and is discarded.
            for mode in (PROFILES if i%2==0 else PROFILES[::-1]):
                tag=f'spin-{mode}-{bits}-{k}-{workers}-{i}'
                argv=[EXE,mode,str(bits),str(k),str(i),'check' if i==0 else 'time']
                yield tag,argv,workers

def decode(raw,argv,workers):
    d=json.loads(raw)
    _,mode,bits,k,rep,trial=argv
    bits,k,rep=map(int,[bits,k,rep])
    assert d['profile']==mode and mode in PROFILES
    assert d['workers']==workers and d['log_bits']==bits and d['log_k']==k and d['trial']==rep
    assert d['accepted'] is True and d['extra_checks']==(trial=='check')==(rep==0)
    assert d['row_count']==2**(bits-k) and d['input_bytes']==2**(bits-3)
    assert d['packed_rows']==512 and d['queries']==2045 and 0<d['unique']<=2045
    assert 0<d['path_hashes']<=d['unique']*(k+1)
    assert d['proof_bytes']==32*2**k+d['unique']*2**(bits-k-3)+32*d['path_hashes']
    assert all(re.fullmatch('[0-9a-f]{64}',d[x]) for x in ('proof_hash','cm_hash'))
    assert re.fullmatch('[0-9a-f]{32}',d['claim'])
    for field in ('encode_s','leaves_s','parents_s','fold_s','auth_s','claim_s','setup_s','verifier_ms'):
        assert 0<d[field]<1e6
    assert math.isclose(d['prover_s'],d['commit_s']+d['open_s'],abs_tol=1e-7)
    assert abs(d['encode_s']+d['leaves_s']+d['parents_s']-d['commit_s'])<.01
    assert abs(d['fold_s']+d['auth_s']-d['open_s'])<.01
    return d

def compare(checked):
    # At a fixed input and point, even a change of row dimension preserves
    # the multilinear claim. Worker counts must preserve every wire byte.
    claims={}
    proofs={}
    for d in checked:
        key=d['log_bits'],d['trial']
        assert claims.setdefault(key,d['claim'])==d['claim']
        key+=d['profile'],d['log_k']
        values=tuple(d[x] for x in ('cm_hash','proof_hash','proof_bytes'))
        assert proofs.setdefault(key,values)==values

def main():
    start()
    assert __debug__
    build=HERE/'spin-build/build.json'
    metadata=json.loads(build.read_text())
    assert metadata['executable_sha256']==sha(HERE/EXE)
    assert metadata['driver_sha256']==sha(HERE/'spin-driver/spin_pcs.cpp')
    assert metadata['build_py_sha256']==sha(HERE/'spin-driver/build.py')
    metadata['runner_sha256']=sha(Path(__file__))
    receipt=P/'spin-build.json'
    if receipt.exists():assert json.loads(receipt.read_text())==metadata
    else:receipt.write_text(json.dumps(metadata,sort_keys=True,indent=2)+'\n')
    resource.setrlimit(resource.RLIMIT_AS,(100<<30,100<<30))
    checked=[]
    for tag,argv,workers in cases():
        log=P/(tag+'.log')
        if not (P/(tag+'.json')).exists():
            run(tag,argv,minimum=110 if argv[2]=='37' else 12,one=workers==1,interval=.2 if argv[2]=='37' else .025)
        raw=json.loads((P/(tag+'.json')).read_text())
        assert raw['binary_sha256']==metadata['executable_sha256'] and raw['exit']==0
        assert raw['argv']==argv and raw['log_sha256']==sha(log)
        d=decode(log.read_text(),argv,workers)
        checked.append(d)
        compare(checked)
        print(tag, d['prover_s'],d['proof_bytes'],d['verifier_ms'],d['backend'],flush=True)
    assert len(checked)==48
    (P/'spin.done').write_text(utc()+'\n')
if __name__=='__main__':main()
