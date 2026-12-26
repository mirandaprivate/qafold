"""The two single-point Boolean PCS interfaces in Plonky3."""
import json,os,re,resource,subprocess
from pathlib import Path
from observe import HERE,P,start,run_bounded,sha,utc

def decode(tag,path=P):
    log=(path/(tag+'.log')).read_text()
    mode,ix=tag[3:].split('-')
    assert mode in ('fri','whir')
    v,=re.findall(fr'^P3BIT16,{mode},17179869184,32,(.*),true,true$',log,re.M)
    c,o,t,cm,b=v.split(',')
    bits,=re.findall(r'opening_bits=([\d.]+)',log)
    assert float(bits)>=(100 if mode=='whir' else 94)
    return dict(rep=int(ix),commit_s=float(c),open_s=float(o),prover_s=float(c)+float(o),
        verifier_ms=float(t),cm_bytes=int(cm),proof_bytes=int(b),native_bytes=int(b),opening_bits=float(bits))

def main():
    src=HERE/'binary/boolean'
    nightly='+nightly-2026-03-21'
    cmd=['cargo',nightly,'build','--release','--offline','--locked','--bin','boolean-pcs-16g']
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',CARGO_BUILD_JOBS='12')
    for k in ['CARGO_ENCODED_RUSTFLAGS','CARGO_TARGET_DIR']:env.pop(k,None)
    subprocess.run(cmd,cwd=src,env=env,check=True)
    exe='./binary/boolean/target/release/boolean-pcs-16g'
    meta=dict(build=cmd,driver_sha256=sha(src/'src/main.rs'),flags=env['RUSTFLAGS'],
              compiler=subprocess.check_output(['rustc',nightly,'-Vv'],text=True),
              executable=sha(exe),lock_sha256=sha(src/'Cargo.lock'),
              config_check=subprocess.check_output(['taskset','-c','0-15,24-39',exe,'config'],env=dict(env,RAYON_NUM_THREADS='32'),text=True))
    f=P/'boolean.json'
    if f.exists():assert json.loads(f.read_text())==meta
    else:f.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    start()
    resource.setrlimit(resource.RLIMIT_AS,(348<<30,348<<30))
    for mode in ['whir','fri']:
        for i in range(4):
            tag=f'p3-{mode}-{i}'
            if not (P/(tag+'.json')).exists():
                run_bounded(tag,[exe,mode],dict(MALLOC_ARENA_MAX=2),ceiling=348,reserve=8)
            print(utc(),tag,decode(tag),flush=True)
    (P/'boolean.done').write_text(utc()+'\n')

if __name__=='__main__': main()
