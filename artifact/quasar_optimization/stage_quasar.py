"""Stage the pinned native sources for the two M127 benchmarks."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / 'paper_results_ccs'
ALIGNED = HERE.parent / 'aligned_baselines'
sys.path[:0] = [str(ALIGNED), str(PAPER)]
import integrity
from stage import read, sha


def fingerprint(path):
    files = {f.relative_to(path).as_posix(): sha(f) for f in path.rglob('*') if f.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def materialize(work):
    if not __debug__ or work.resolve().is_relative_to(ROOT) or any(work.iterdir()):
        raise ValueError('Use an empty directory outside the repository with assertions on.')
    bound = {k:h for k,h in integrity.sources().items() if not k.startswith('spinfold/')}
    integrity.benchmark_receipt(bound)
    native = work / 'native'
    for name, expected in bound.items():
        path = integrity.safe(ROOT, name)
        assert sha(path) == expected, name
        dst = native / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
    for path in (PAPER/'observe.py', PAPER/'interleave.c', ALIGNED/'measure.py',
                 HERE/'build.py', HERE/'run.py', HERE/'data/params.json'):
        shutil.copyfile(path, work/path.name)
    drivers = {f.name: sha(f) for f in work.iterdir() if f.is_file()}
    result = dict(projects={'native': fingerprint(native)}, drivers=drivers)
    assert result['projects']['native'] == integrity.fingerprint(bound)
    (work/'sources.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    output = parser.parse_args().directory.resolve()
    if output.is_relative_to(ROOT):
        parser.error('Use a fresh directory outside the repository.')
    output.mkdir()
    materialize(output)
