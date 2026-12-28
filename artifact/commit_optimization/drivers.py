"""Create independent native builds. Everything generated here is disposable."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALIGNED = HERE.parent / 'aligned_baselines'
PAPER = ROOT / 'paper_results_ccs'
sys.path[:0] = [str(ALIGNED), str(PAPER)]
import integrity
from stage import read, sha

PROJECTS = ('current','shared')


def stage(work):
    if not __debug__ or work.resolve().is_relative_to(ROOT) or any(work.iterdir()):
        raise ValueError('Use a fresh directory outside the checkout with assertions on.')
    integrity.inventory()
    projects = {k: integrity.fingerprint(integrity.materialize(k,work/k)) for k in PROJECTS}
    files = (ALIGNED/'measure.py', HERE/'params.json', PAPER/'observe.py', PAPER/'interleave.c',
             HERE/'build.py', HERE/'run.py')
    for f in files:
        shutil.copyfile(f,work/f.name)
    spec = dict(projects=projects,drivers={f.name:sha(work/f.name) for f in files})
    (work/'sources.json').write_text(json.dumps(spec,sort_keys=True,indent=2)+'\n')
    return spec


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    args = p.parse_args()
    args.work.mkdir(parents=True)
    stage(args.work.resolve())
