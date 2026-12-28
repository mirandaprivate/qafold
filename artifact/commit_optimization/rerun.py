"""Verify the stored run by default. Use full to remeasure the comparison."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import drivers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',choices=['check','build','full'],default='check')
    p.add_argument('--work',type=Path)
    args=p.parse_args()
    verify=[sys.executable,'-B',str(drivers.HERE/'verify.py')]
    if args.action=='check':
        return subprocess.run(verify,check=True)
    if not __debug__:
        p.error('Enable Python assertions.')
    if any(not shutil.which(t) for t in ('cc','cargo','rustc','taskset','git')):
        p.error('Install the Linux build tools in the guide.')
    features=set(Path('/proc/cpuinfo').read_text().split())
    if not {'avx512f','avx512dq','avx512bw','avx512ifma'}<=features:
        p.error('The matched drivers need AVX-512 with IFMA.')
    if args.work:
        work=args.work.resolve()
        if work.is_relative_to(drivers.ROOT):
            p.error('Choose a new directory outside the repository.')
        work.mkdir(parents=True)
    else:
        work=Path(tempfile.mkdtemp(prefix='qafold-commit-'))
    print('Build directory',work,flush=True)
    drivers.stage(work)
    subprocess.run([sys.executable,'-B','build.py'],cwd=work,check=True)
    if args.action=='full':
        subprocess.run([sys.executable,'-B','-u','run.py'],cwd=work,check=True)
        subprocess.run([*verify,'--data',work/'data','--out',work/'report'],check=True)


if __name__=='__main__':
    main()
