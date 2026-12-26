"""Stage only fingerprinted inputs and checkout immutable upstream revisions."""
import argparse,json,shutil,sys,subprocess
from pathlib import Path
from observe import sha
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent

def run(args,cwd=None):
    subprocess.run(args,cwd=cwd,check=True)

def native_sources(work,repo=REPO):
    recorded=json.loads((ROOT/'sources.json').read_text())
    sys.path.insert(0,str(repo/'artifact'))
    import qafold_run
    current={k:v for k,v in qafold_run.source_hashes().items() if not k.startswith('.cargo/')}
    if current!=recorded:raise ValueError('Source inventory differs: '+str([k for k in set(current)|set(recorded) if current.get(k)!=recorded.get(k)][:8]))
    for kind,script in [('native','adapters.py'),('bf','bf_adapter.py')]:
        dst=work/kind/'src'
        dst.mkdir(parents=True)
        for rel,h in recorded.items():
            assert (repo/rel).resolve().is_relative_to(repo) and not (repo/rel).is_symlink()
            (dst/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(repo/rel,dst/rel)
            assert sha(dst/rel)==h
        run([sys.executable,'-B',str(work/script)],dst)
        meta=ROOT/'data'/('native.json' if kind=='native' else 'basefold.json')
        if meta.exists():
            delta=json.loads((dst.parent/'adapters.json').read_text())
            assert delta==json.loads(meta.read_text())['adapters']
    d=work/'src'
    d.mkdir()
    shutil.copyfile(work/'native/src/Cargo.lock',d/'Cargo.lock')
    shutil.copyfile(ROOT/'interleave.c',d/'interleave.c')
    run(['cc','-O2','interleave.c','-o','interleave'],d)

def checkout(work,cache=None,only=None):
    for dest,(repo,rev) in json.loads((ROOT/'revisions.json').read_text()).items():
        if only is not None and dest not in only:continue
        target=work/dest
        target.mkdir(parents=True)
        url='https://github.com/'+repo+'.git'
        if cache is not None:url=str(Path(cache[dest]).resolve())
        run(['git','init','-q'],target)
        if dest=='spin-src':
            run(['git','remote','add','origin',url],target)
            run(['git','sparse-checkout','init','--cone'],target)
            run(['git','sparse-checkout','set','spin'],target)
        run(['git','-c','protocol.file.allow=always','fetch','--depth','1','--no-tags',url,rev] if cache is not None
            else ['git','fetch','--depth','1','--no-tags',*(['--filter=blob:none','origin'] if dest=='spin-src' else [url]),rev],target)
        run(['git','-c','core.autocrlf=false','checkout','-q','--detach','FETCH_HEAD'],target)
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=target,text=True).strip()!=rev:raise ValueError(repo)

def third_party(work):
    d=ROOT/'drivers'
    shutil.copytree(d/'spin',work/'spin-driver')
    import classic_stage
    classic_stage.attach(work/'classic')
    shutil.copyfile(d/'classic/Cargo.lock',work/'classic/Cargo.lock')
    shutil.copyfile(d/'classic/tensor_boolean.rs',work/'classic/crates/core/benches/tensor_boolean.rs')
    for k in ['binius2','boolean']:
        shutil.copytree(d/k,work/'binary'/k)
    for k in ['Cargo.toml','Cargo.lock']:
        shutil.copyfile(d/'lattice'/k,work/'lattice'/k)
    shutil.copyfile(d/'bolt/Cargo.lock',work/'binary/bolt-rs/Cargo.lock')
    for k in ['Project.toml','Manifest.toml']:
        assert sha(d/'ligerito'/k)==sha(work/'binary/julia/source'/k)
    flock=work/'binary/upstream-flock'
    manifest=flock/'crates/flock-prover/Cargo.toml'
    s=manifest.read_text()
    assert s.count('[dev-dependencies]\n')==1
    s=s.replace('[dev-dependencies]\n','[dev-dependencies]\nserde_json = "1"\n')
    manifest.write_text(s+'\n[[bench]]\nname = "pcs_full"\nharness = false\n')
    shutil.copyfile(d/'flock/Cargo.lock',flock/'Cargo.lock')
    shutil.copyfile(d/'flock/pcs_full.rs',flock/'crates/flock-prover/benches/pcs_full.rs')
    run([sys.executable,'-B','flock_profile.py','binary/upstream-flock',str(d/'flock/m37_fast.toml')],work)
    run([sys.executable,'-B','binary_adapter.py'],work)
    assert json.loads((work/'binary/adapters.json').read_text())==json.loads((ROOT/'data/binary.json').read_text())['adapters']
    versions=json.loads((ROOT/'locks.json').read_text())
    assert all(sha(work/rel)==h for rel,h in versions.items())
    run([sys.executable,'-B','check_profiles.py','hf','binary/Castor','binary/binary-hyperfold'],work)
    run([sys.executable,'-B','rs_reference.py','.'],work)
    for f in (work/'published').glob('*.csv'):
        assert f.read_bytes()==(ROOT/'published'/f.name).read_bytes(),f

def main():
    if not __debug__:raise SystemExit('Disable -O for checked reproduction.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--cache',type=Path,help='Optional JSON map of local Git mirrors keyed by checkout directory')
    args=ap.parse_args()
    work=args.directory.resolve()
    if work.is_relative_to(REPO):raise SystemExit('Use an empty destination outside the repository.')
    work.mkdir(parents=True,exist_ok=False)
    for pat in ['*.py','*.rs','*.jl','sources.json']:
        for src in ROOT.glob(pat):shutil.copyfile(src,work/src.name)
    from integrity import spinfold_sources
    for name,h in spinfold_sources().items():
        dst=work/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/name,dst)
        assert sha(dst)==h
    native_sources(work)
    checkout(work,json.loads(args.cache.read_text()) if args.cache else None)
    third_party(work)
    print('Staged and checked all benchmark inputs.')
if __name__=='__main__':main()
