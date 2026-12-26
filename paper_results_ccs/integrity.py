"""Verify the distributed record bundle and the native code closure."""
from pathlib import Path
import hashlib, json, re, sys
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
    if not {'sources.json','spinfold-sources.json','archive/sources.json','reproduce.py','data/machine.txt','published/goldilocks.csv','diagnostics/analytic/binary-schedule.json'}<=set(records):
        raise ValueError('Incomplete release manifest')
    # A partial download or an extra log cannot silently change a table.
    for group in ('data','published','archive','drivers','diagnostics'):
        actual={f.relative_to(HERE).as_posix() for f in (HERE/group).rglob('*') if f.is_file() and '__pycache__' not in f.parts}
        if actual!={k for k in records if k.startswith(group+'/')}:
            raise ValueError('Unexpected inventory in '+group)
    spinfold_sources()
    return records

def sources(repo=ROOT):
    declared=json.loads((HERE/'sources.json').read_text())
    for name,h in declared.items():
        if sha(safe(repo,name))!=h:raise ValueError('Source mismatch in '+name)
    sys.path.insert(0,str(repo/'artifact'))
    import qafold_run
    found={k:v for k,v in qafold_run.source_hashes().items() if not k.startswith('.cargo/')}
    if found!=declared:
        raise ValueError('The native source list has changed. Use the recorded revision.')
    return declared


def spinfold_sources(repo=ROOT):
    """Keep the original QAFold source fingerprints independent of the C++ driver."""
    declared=json.loads((HERE/'spinfold-sources.json').read_text())
    base=repo/'spinfold'
    names={'spinfold/'+n for n in ('Cargo.lock','Cargo.toml','bench.rs','bench.py','README.md','tests/compare_commit.cpp')}
    names.update(f.relative_to(repo).as_posix() for f in (base/'src').rglob('*')
                 if f.is_file() and '__pycache__' not in f.parts)
    if set(declared)!=names or not {'spinfold/src/spinfold.cpp','spinfold/src/build.sh'}<=names:
        raise ValueError('Unexpected SPINFold source inventory')
    for name,h in declared.items():
        if sha(safe(repo,name))!=h:raise ValueError('Source mismatch in '+name)
    return declared
