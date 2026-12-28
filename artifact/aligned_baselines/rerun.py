"""Replay by default. Use full to run six balanced trials per configuration."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

import measure
import report
import stage
from stage import HERE, ROOT, read, sha

PAPER = ROOT/'paper_results_ccs'


def setup(work):
    # Resolve the original dependencies before building any measured driver.
    flags=set(Path('/proc/cpuinfo').read_text().split())
    required={'avx512f','avx512bw','avx512dq','avx512ifma','avx512vbmi','gfni','vpclmulqdq'}
    if not required<=flags:
        raise RuntimeError('Missing CPU flags: '+', '.join(sorted(required-flags)))
    missing=[tool for tool in ('readelf','cc','g++','taskset','git','bash') if not shutil.which(tool)]
    if missing:
        raise RuntimeError('Missing tools: '+', '.join(missing))
    stage.stage(work)
    spin=runpy.run_path(str(ROOT/'spinfold/bench.py'))['dependencies']()
    env=dict(os.environ,LC_ALL='C',SPIN_BUILD=str(spin))
    for sub in ['src','bin','data','logs']:
        (work/sub).mkdir()
    for f in ['build.sh','measure.py','tools.py']:
        shutil.copyfile(HERE/f,work/f)
    shutil.copyfile(PAPER/'observe.py',work/'observe.py')
    subprocess.run(['cc','-O2',PAPER/'interleave.c','-o',work/'src/interleave'],check=True)
    subprocess.run(['bash', ROOT/'spinfold/src/build.sh',work/'bin/sf-opt'],env=env,check=True)
    subprocess.run(['bash','build.sh'],cwd=work,env=env,check=True)
    params=read(HERE/'params.json')
    params.update(host=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                            if s.startswith('model name')),
                  spin=read(spin/'build.json')['libraries'],
                  binaries={n:sha(work/'bin'/n) for n in ('sp-fast','sf-opt')})
    (work/'params.json').write_text(json.dumps(params,indent=2,sort_keys=True)+'\n')
    subprocess.run([sys.executable,'-B','tools.py'],cwd=work,env=env,check=True)
    return env


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('check','build','full'),nargs='?',default='check')
    ap.add_argument('--work',type=Path,help='new driver directory outside the repository')
    args=ap.parse_args()
    if not __debug__:
        ap.error('Enable Python assertions.')
    if args.mode=='check':
        if args.work:
            ap.error('--work applies only to build or full.')
        subprocess.run([sys.executable,'-B',HERE/'report.py'],check=True)
        return
    for key in os.environ:
        if key.startswith(('OMP_', 'QA_', 'QAFOLD_', 'SPINFOLD_', 'LIGERO_', 'GOMP_', 'RAYON_', 'SHORT_')) or key in (
                'SANITIZE', 'CARGO_ENCODED_RUSTFLAGS', 'LOG_WITNESS', 'LOG_MIN_SIZE', 'LOG_MAX_SIZE', 'LOG_STEP'):
            ap.error('Unset '+key+' before building or benchmarking.')
    report.configure(ROOT)
    report.verify_manifest()
    if args.work:
        work=args.work.resolve()
        if work.is_relative_to(ROOT):
            ap.error('Choose a new directory outside this checkout.')
        work.mkdir(parents=True,exist_ok=False)
    else:
        work=Path(tempfile.mkdtemp(prefix='switchfold-aligned-')).resolve()
    print('Scratch and result directory',work,flush=True)
    env=setup(work)
    if args.mode=='build':
        print('Built both executables in',work/'bin')
        return
    subprocess.run([sys.executable,'-B','-u','measure.py'],cwd=work,env=env,check=True)
    subprocess.run([sys.executable,'-B',HERE/'report.py','--data',work/'data','--out',work/'results'],check=True)
    print('New comparison',work/'results/RESULTS.md')


if __name__=='__main__':
    main()
