"""Run from the freshly staged directory. Each project has a separate target."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from observe import sha, CPUS

ROOT = Path.cwd()
BENCHES = {'current':'experiment_qafold_short_nonacc', 'shared':'experiment_ligero_qa_rows'}
FLAGS = '-C target-cpu=native'


def check_sources():
    manifest = json.loads(Path('sources.json').read_text())
    for name, digest in manifest['drivers'].items():
        assert sha(name) == digest, name
    assert set(BENCHES) == set(manifest['projects'])
    for name, digest in manifest['projects'].items():
        path = ROOT/name
        data = {str(f.relative_to(path)):sha(f) for f in path.rglob('*') if f.is_file()}
        raw = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(raw).hexdigest() == digest, name
    return manifest


def command(*args, cwd=None):
    return subprocess.check_output(args, text=True, cwd=cwd).strip().splitlines()[0]


def main():
    if not __debug__:
        raise SystemExit('Enable assertions.')
    check_sources()
    for name in ('bin', 'src', 'logs'):
        Path(name).mkdir(exist_ok=True)
    subprocess.run(['cc', '-O2', 'interleave.c', '-o', 'src/interleave'], check=True)
    versions = set()
    for name, bench in BENCHES.items():
        print('Building', name, flush=True)
        env = dict(os.environ, LC_ALL='C', RUSTFLAGS=FLAGS, CARGO_TARGET_DIR=str(ROOT/('target-'+name)))
        assert not any(k.startswith(('CARGO_PROFILE_', 'CARGO_ENCODED_RUSTFLAGS')) for k in env)
        cmd = ['cargo', 'bench', '--locked', '--no-run', '-p', 'brakefold',
               '--bench', bench, '--message-format=json-render-diagnostics']
        log = Path('logs')/(name+'.build')
        with log.open('w') as f:
            proc = subprocess.run(cmd, env=env, cwd=name, stdout=subprocess.PIPE, stderr=f, text=True)
        if proc.returncode:
            print(log.read_text()[-3500:], file=sys.stderr)
            proc.check_returncode()
        binary, = [d['executable'] for d in map(json.loads, proc.stdout.splitlines())
                   if d.get('executable') and d['target']['name']==bench]
        shutil.copy2(binary, ROOT/'bin'/name)
        versions.add(command('rustc', '-V', cwd=name))
    rustc, = versions
    check_sources()
    meta = dict(sources=sha('sources.json'), rustc=rustc, cargo=command('cargo','-V',cwd='current'),
                flags=FLAGS, kernel=command('uname','-r'), cpus=CPUS, limit_gib=144,
                host=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                          if s.startswith('model name')),
                binaries={k:sha('bin/'+k) for k in BENCHES}, interleave=sha('src/interleave'))
    assert len(set(meta['binaries'].values())) == len(BENCHES)
    Path('build.json').write_text(json.dumps(meta, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    main()
