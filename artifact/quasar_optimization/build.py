"""Build Quasar and QAFold from the same source tree."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from observe import sha, CPUS

ROOT = Path.cwd()
TARGETS = {
    'quasar': ('native', 'experiment_quasar'),
    'qafold': ('native', 'experiment_qafold_short_nonacc'),
}
FLAGS = '-C target-cpu=native'


def check_sources():
    meta = json.loads(Path('sources.json').read_text())
    assert set(meta['projects']) == {'native'}
    for name, expected in meta['drivers'].items():
        assert sha(name) == expected, name
    for name, expected in meta['projects'].items():
        root = Path(name)
        files = {f.relative_to(root).as_posix():sha(f) for f in root.rglob('*') if f.is_file()}
        raw = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(raw).hexdigest() == expected, name


def command(*args, cwd=None):
    return subprocess.check_output(args, text=True, cwd=cwd).strip().splitlines()[0]


def main():
    if not __debug__:
        raise SystemExit('Enable assertions.')
    check_sources()
    for name in ('bin', 'src', 'logs', 'wire'):
        Path(name).mkdir(exist_ok=True)
    subprocess.run(['cc','-O2','interleave.c','-o','src/interleave'], check=True)
    versions = set()
    for name,(project,bench) in TARGETS.items():
        print('Building', name, flush=True)
        env = dict(os.environ, LC_ALL='C', RUSTFLAGS=FLAGS, CARGO_TARGET_DIR=str(ROOT/('target-'+project)))
        assert not any(k.startswith(('CARGO_PROFILE_', 'CARGO_ENCODED_RUSTFLAGS')) for k in env)
        cmd = ['cargo', 'bench', '--locked', '--no-run', '-p','brakefold',
               '--bench',bench,'--message-format=json-render-diagnostics']
        log = Path('logs')/(name+'.build')
        with log.open('w') as f:
            job = subprocess.run(cmd, env=env, cwd=project, stdout=subprocess.PIPE, stderr=f, text=True)
        if job.returncode:
            print(log.read_text()[-3000:], file=sys.stderr)
            job.check_returncode()
        binary, = [d['executable'] for d in map(json.loads, job.stdout.splitlines())
                   if d.get('executable') and d['target']['name']==bench]
        shutil.copy2(binary, ROOT/'bin'/name)
        versions.add(command('rustc', '-V', cwd=project))
    rustc, = versions
    check_sources()
    meta = dict(sources=sha('sources.json'), rustc=rustc, cargo=command('cargo','-V',cwd='native'),
                flags=FLAGS, kernel=command('uname','-r'), cpus=CPUS, limit_gib=144,
                host=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                          if s.startswith('model name')),
                binaries={k:sha('bin/'+k) for k in TARGETS}, interleave=sha('src/interleave'))
    assert len(set(meta['binaries'].values())) == len(TARGETS)
    Path('build.json').write_text(json.dumps(meta, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    main()
