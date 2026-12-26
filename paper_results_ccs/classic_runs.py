"""Last Binius TensorPCS revision, for a single external Boolean-table evaluation."""
import json, os, re, resource, subprocess
from pathlib import Path
from observe import HERE, P, start, run, sha, utc
def decode(tag,path=P):
    log=(path/(tag+'.log')).read_text()
    assert 'tensor_params log_m=37 row_log=19 column_log=18 rate=1/4 bits=100 workers=32' in log
    fields,=re.findall(r'^TENSOR16,17179869184,32,(.*),true,true$',log,re.M)
    c,o,v,cm,b,q,ev=fields.split(',')
    assert int(b)==159421440 and int(cm)>0 and int(q)>0
    measured_c,measured_cm=re.search(r'tensor_committed c_s=([\d.]+) cm_bytes=(\d+)',log).groups()
    measured_ev=re.search(r'tensor_evaluated claim_prepare_s=([\d.]+)',log)[1]
    assert abs(float(c)-float(measured_c))<1e-8 and cm==measured_cm
    assert abs(float(ev)-float(measured_ev))<1e-8
    return dict(rep=int(tag.split('-')[-1]),commit_s=float(c),open_s=float(o),
                prover_s=float(c)+float(o),verifier_ms=float(v),proof_bytes=int(b),
                cm_bytes=int(cm),native_bytes=int(cm)+int(b),queries=int(q),
                claim_prepare_s=float(ev),with_claim_s=float(ev)+float(c)+float(o))
def main():
    start()
    old=HERE/'classic'
    env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',CARGO_BUILD_JOBS='12')
    for key in ['CARGO_TARGET_DIR','CARGO_ENCODED_RUSTFLAGS']:env.pop(key,None)
    cmd=['cargo','+nightly-2026-03-21','bench','--no-run','--offline','--locked','-p','binius_core',
          '--bench','tensor_boolean','--message-format=json-render-diagnostics']
    x=subprocess.run(cmd,cwd=old,env=env,stdout=subprocess.PIPE,text=True,check=True)
    exe,=[Path(j['executable']) for j in map(json.loads,x.stdout.splitlines())
           if j.get('executable') and j['target']['name']=='tensor_boolean']
    meta=dict(build=cmd,flags=env['RUSTFLAGS'],executable=sha(exe),lock_sha256=sha(old/'Cargo.lock'),
              driver=sha(old/'crates/core/benches/tensor_boolean.rs'),
              compiler=subprocess.check_output(['rustc','+nightly-2026-03-21','-Vv'],text=True))
    f=P/'classic.json'
    if f.exists():assert json.loads(f.read_text())==meta
    else:f.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    resource.setrlimit(resource.RLIMIT_AS,(238<<30,238<<30))
    for i in range(4):
        tag='tensor-binius-'+str(i)
        if not (P/(tag+'.json')).exists():
            run(tag,[str(exe)],minimum=243)
        print(utc(),tag,decode(tag),flush=True)
    (P/'classic.done').write_text(utc()+'\n')
if __name__=='__main__':main()
