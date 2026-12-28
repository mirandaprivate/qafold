"""Materialize Castor's pinned library, never the source checkout's working tree."""
from pathlib import Path
import argparse
import subprocess as sp
import tempfile

PIN = '590ca8f954c5a9224c10f92308b0faea9e8a18d8'
URL = 'https://github.com/jjllzhang/Castor.git'
ROOT = Path(__file__).resolve().parent

def materialize(repo: Path) -> None:
    def git(*args):
        return sp.check_output(['git', '-C', str(repo), *args])
    if git('rev-parse', '--verify', PIN + '^{commit}').decode().strip() != PIN:
        raise SystemExit('Wrong upstream commit')
    if git('show', PIN + ':Cargo.lock') != (ROOT/'Cargo.lock').read_bytes():
        raise SystemExit('Unexpected Cargo.lock')
    files = {}
    for name in git('ls-tree', '-r', '--name-only', PIN, 'src/').decode().splitlines():
        if name.startswith('src/bin/'):
            continue
        files[name] = git('show', PIN + ':' + name)
    files['src/switchfold_lib.rs'] = files['src/lib.rs'] + (
        b'\n#[path = "../../src/binary_qafold.rs"]\npub mod binary_qafold;\n')
    out = ROOT/'upstream'
    if out.exists():
        actual = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()}
        if actual != files:
            raise SystemExit('Unexpected local upstream files. Use a clean directory.')
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            for name, data in files.items():
                dest = Path(tmp)/name
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(data)
            Path(tmp).rename(out)
    print('Checked Castor', PIN, len(files), 'files')

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkout', nargs='?', type=Path)
    a = cli.parse_args()
    if a.checkout:
        materialize(a.checkout)
    else:
        with tempfile.TemporaryDirectory() as d:
            sp.run(['git', 'init', '-q', d], check=True)
            sp.run(['git', '-C', d, 'fetch', '--depth=1', URL, PIN], check=True)
            materialize(Path(d))
