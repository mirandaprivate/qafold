"""Check stored results or build and run a new Quasar comparison."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from stage_quasar import HERE, ROOT, materialize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','build','full'),nargs='?',default='check')
    parser.add_argument('--work',type=Path)
    args=parser.parse_args()
    if not __debug__:
        parser.error('Enable Python assertions.')
    command=[sys.executable,'-B',str(HERE/'verify.py')]
    if args.action=='check':
        subprocess.run(command,check=True)
        return
    if any(not shutil.which(t) for t in ('cc','git','cargo','rustc','taskset')):
        parser.error('Install the Linux build tools in the guide.')
    if args.action=='full':
        features=set(Path('/proc/cpuinfo').read_text().split())
        if not {'avx2','avx512f','avx512bw','avx512dq','avx512ifma'}<=features:
            parser.error('The full experiment uses x86-64 AVX-512 with IFMA.')
        if not {*range(17),*range(24,40)}<=os.sched_getaffinity(0):
            parser.error('The full experiment needs the CPU set in README.md.')
    if args.work:
        work=args.work.resolve()
        if work.is_relative_to(ROOT) or work.exists():
            parser.error('Use a new work directory outside the repository.')
        work.mkdir(parents=True)
    else:
        work=Path(tempfile.mkdtemp(prefix='quasar-b3-'))
    print('Work directory',work,flush=True)
    materialize(work)
    env=dict(os.environ)
    env.pop('CARGO_ENCODED_RUSTFLAGS',None)
    subprocess.run([sys.executable,'-B','build.py'],cwd=work,env=env,check=True)
    if args.action=='full':
        subprocess.run([sys.executable,'-B','run.py'],cwd=work,env=env,check=True)
        subprocess.run([*command,'--data',str(work/'data'),'--out',str(work/'report')],check=True)


if __name__=='__main__':
    main()
