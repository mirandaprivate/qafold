"""Verify the distributed record bundle and the native code closure."""
from pathlib import Path
import hashlib, json, re, runpy, shutil, subprocess, tempfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def safe(base,name):
    p=base/name
    if not name or Path(name).is_absolute() or '..' in Path(name).parts or not p.resolve().is_relative_to(base) or p.is_symlink():
        raise ValueError('Invalid artifact path '+name)
    return p

def inventory():
    if not __debug__:raise SystemExit('Checked reproduction requires Python without -O.')
    records={}
    for line in (HERE/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        h,name=line.split('  ',1)
        p=safe(HERE,name)
        if name in records or not re.fullmatch('[0-9a-f]{64}',h) or not p.is_file() or sha(p)!=h:
            raise ValueError('Missing, duplicate or changed file '+name)
        records[name]=h
    required = {'sources.json','profiles/inputs.json','archive/sources.json','reproduce.py',
                'data/machine.txt','published/goldilocks.csv','diagnostics/analytic/binary-schedule.json'}
    if not required <= set(records):
        raise ValueError('Incomplete release manifest')
    # A partial download or an extra log cannot silently change a table.
    for group in ('profiles','data','published','archive','drivers','diagnostics'):
        actual={f.relative_to(HERE).as_posix() for f in (HERE/group).rglob('*') if f.is_file() and '__pycache__' not in f.parts}
        if actual!={k for k in records if k.startswith(group+'/')}:
            raise ValueError('Unexpected inventory in '+group)
    sources()
    return records

def _read_sources(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def fingerprint(files):
    return hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def sources(repo=ROOT):
    """Bind every Cargo input and the native SPINFold sources to the release."""
    expected = _read_sources('sources.json')
    helper = safe(repo,'artifact/qafold_run.py')
    if sha(helper) != expected['artifact/qafold_run.py']:
        raise ValueError('Changed build helper')
    find = runpy.run_path(str(helper))['source_hashes']
    found = {k:v for k,v in find().items() if not k.startswith('.cargo/')}
    spin = [repo/'spinfold/bench.py', *(repo/'spinfold/src').rglob('*')]
    found.update({f.relative_to(repo).as_posix():sha(f) for f in spin if f.is_file()})
    if found != expected:
        diff = sorted(k for k in found.keys()|expected.keys() if found.get(k)!=expected.get(k))
        raise ValueError('Source mismatch: '+', '.join(diff[:8]))
    for k in found:
        safe(repo,k)
    return found


def recorded(data, name):
    """Recognize an exact build receipt even when checked from a copy."""
    return sha(data/name) == sha(HERE/'data'/name)


def receipt(name):
    return _read_sources('profiles/inputs.json')['receipts'][name]


def benchmark_receipt(native):
    """Bind the two measured targets to the full source list in their build record."""
    metadata=_read_sources('profiles/inputs.json')['benchmark_metadata']
    # The release changed benchmark registrations outside the two targets.
    if set(native) & set(metadata) != {'brakefold/Cargo.toml','plonkish/benchmark/Cargo.toml',
                                       'plonkish/benchmark/src/lib.rs','poly-commit/Cargo.toml'}:
        raise ValueError('Unexpected benchmark metadata')
    digest=fingerprint({**native,**metadata})
    if digest!=receipt('benchmark'):
        raise ValueError('Measured benchmark sources do not match')
    return digest


def _config(name):
    return _read_sources('profiles/inputs.json')['profiles'][name]


def profile(name):
    """Hashes of the exact sources compiled for one paper target."""
    spec = _config(name)
    spin = spec['group']=='spin'
    inputs = {k:h for k,h in _read_sources('sources.json').items()
              if k.startswith('spinfold/') == spin and k not in spec['exclude']}
    inputs.update(spec['inputs'])
    if fingerprint(inputs)!=spec['sha256']:
        raise ValueError('Incomplete build profile '+name)
    return inputs


def spinfold_sources():
    return profile('layout')


def materialize(name, dst, repo=ROOT):
    """Apply only the differences for this experiment in a new build directory."""
    dst = dst.resolve()
    if dst.is_relative_to(repo) or not __debug__:
        raise ValueError('Use a new, external build directory and enable assertions.')
    spec = _config(name)
    expected = profile(name)
    available = sources(repo)
    dst.mkdir(parents=True)
    for key in expected.keys() & available.keys():
        out = safe(dst,key)
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(safe(repo,key),out)
    diffs = b''.join(safe(HERE/'profiles',f).read_bytes() for f in spec['patches'])
    subprocess.run(['git','apply','--no-index','--unidiff-zero','--whitespace=nowarn','-'],
                   input=diffs,cwd=dst,check=True)
    result = {f.relative_to(dst).as_posix():sha(f) for f in dst.rglob('*') if f.is_file()}
    if result != expected:
        raise ValueError('Build inputs differ for '+name)
    return result
