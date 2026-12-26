"""Memory-bounded, local, rate-one-half BaseFold-RS comparison at N=2^30."""
import json,os,re,resource,subprocess
from pathlib import Path
from observe import run,start,sha,HERE,P,utc
from native import decode

def main():
    assert __debug__ and (P/'native.done').exists()
    src=HERE/'bf'/'src'
    name='experiment_basefold_n30'
    cmd=['cargo','bench','--locked','--offline','-p','brakefold','--no-run','--message-format=json-render-diagnostics','--bench',name]
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',LC_ALL='C',CARGO_BUILD_JOBS='12')
    env.pop('CARGO_TARGET_DIR',None)
    env.pop('CARGO_ENCODED_RUSTFLAGS',None)
    print(utc(),'building local BaseFold',flush=True)
    result=subprocess.run(cmd,cwd=src,env=env,stdout=subprocess.PIPE,text=True,check=True)
    exe,=[Path(d['executable']) for d in map(json.loads,result.stdout.splitlines()) if d.get('executable') and d['target']['name']==name]
    meta=dict(build=cmd,flags=env['RUSTFLAGS'],executable=sha(exe),
              compiler=subprocess.check_output(['rustc','-Vv'],cwd=src,text=True),
              adapters=json.loads((src.parent/'adapters.json').read_text()),
              sources_sha256=sha('sources.json'),lock_sha256=sha(src/'Cargo.lock'),virtual_limit_gib=335)
    f=P/'basefold.json'
    if f.exists(): assert json.loads(f.read_text())==meta
    else: f.write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    start()
    common=decode('qa64',(P/'qa64-1.log').read_text())['claim']
    cfg=dict(BASEFOLD_LOG_RATE=1,BASEFOLD_BASECODE_ROUNDS=6,BASEFOLD_NUM_ROUNDS=24,
             BASEFOLD_NUM_QUERIES=740,BASEFOLD_RS_BASECODE='true')
    resource.setrlimit(resource.RLIMIT_AS,(335<<30,335<<30))
    digest=None
    for i in range(4):
        tag=f'basefold-{i}'
        if not (P/(tag+'.json')).exists():
            run(tag,[str(exe)],cfg,cwd=src,minimum=344)
        log=(P/(tag+'.log')).read_text()
        assert 'monomial_claim='+common in log and 'actual_rayon_workers=32' in log
        fields=re.search('^BASEFOLD_N30,(.*)$',log,re.M)[1].split(',')
        assert fields[-1]=='true'
        if digest is None:digest=fields[5]
        assert digest==fields[5]
        print(utc(),tag,fields,flush=True)
    (P/'bf.done').write_text(utc()+'\n')

if __name__=='__main__':main()
