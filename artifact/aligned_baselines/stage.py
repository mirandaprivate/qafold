"""Build inputs for the SPIN-Brakedown and SPINFold timings."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def inputs():
    return {**{'spinfold/src/'+p.name: p for p in (ROOT/'spinfold/src').glob('*') if p.is_file()},
            'spinfold/src/aligned.cpp':HERE/'aligned.cpp',
            'spinfold/src/spin_pcs.cpp':HERE/'spin_pcs.cpp'}


def stage(work):
    if work.resolve().is_relative_to(ROOT):
        raise ValueError('Choose an empty directory outside the artifact.')
    files = inputs()
    for name,path in files.items():
        dest = work/'fast'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    hashes={k:sha(f) for k,f in files.items()}
    (work/'fast.json').write_text(json.dumps(hashes,indent=2,sort_keys=True)+'\n')
