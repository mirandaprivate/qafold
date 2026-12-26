"""Use the authors' stock release executable, one warmup and three measured trials."""
import csv,subprocess
from pathlib import Path
from observe import start,run,sha,P,utc
start()
if not (P/'machine.txt').exists():
    with (P/'machine.txt').open('x') as f:
        for a in (['lscpu'],['free','-h'],['rustc','+nightly-2026-03-21','-Vv'],['sha256sum','src/Cargo.lock','hf/Cargo.lock','src/interleave.c','hf/target/release/bench']):
            subprocess.run(a,stdout=f,check=True,env={**__import__('os').environ,'LC_ALL':'C'})
assert sha('hf/Cargo.lock')=='5f6bbc3d17e6753559072b8f4ee92273dcc299695398accb23977dfd3447147c'
for backend in ['qa','rs']:
    for protocol in ['hyperfold','beep']:
        tag=protocol+'-'+backend
        csvpath=P/(tag+'.csv')
        if not (P/(tag+'.json')).exists():
            run(tag,['hf/target/release/bench','--protocol',protocol,'--beep-profile','min',
                     '--fields','m127','--backends',backend,'--matrix','specialized','--mu','30',
                     '--r','8','--c','2','--threads','32','--repetitions','3','--output',str(csvpath.relative_to(Path.cwd()))])
        rows=list(csv.DictReader(csvpath.read_text().splitlines(keepends=True)))
        assert len(rows)==3 and all((r['mu'],r['threads'])==('30','32') for r in rows)
        print(tag,[round((float(r['commit_ms'])+float(r['open_ms']))/1000,3) for r in rows],flush=True)
(P/'hf.done').write_text(utc()+'\n')
