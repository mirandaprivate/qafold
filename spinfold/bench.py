"""Cargo launcher for the C++ benchmark. Build time is outside every PCS timer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parent
PAPER = SRC.parent / 'paper_results_ccs'
REV = 'bac3385df939a3fc2842229c6993d1c80c24c6b9'
REFERENCE = 'd710bee8ab396e4f01863cf38e171c29199085438c9fcbbb806cd16423cc79ba'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_lib(path):
    path = Path(path).resolve()
    meta = json.loads((path / 'build.json').read_text())
    if (meta['revision'] != REV or
            digest(path.parent / 'spin-driver/spin_pcs.cpp') != REFERENCE or
            meta['driver_sha256'] != REFERENCE or
            meta['upstream_sha256'] != '2c562c7b8a275499a5405a59ea1bd6a9c5dd03b98c07541fefd2589fae01c518' or
            meta['blake3_crate_sha256'] != '0aa83c34e62843d924f905e0f5c866eb1dd6545fc4d719e803d9ba6030371fce'):
        raise ValueError('Unexpected encoder or BLAKE3 build')
    for name in ('lib/libspin.a', 'libblake3.a'):
        if meta['libraries'][name] != digest(path / name):
            raise ValueError('Changed dependency ' + name)
    return path


def dependencies():
    if os.environ.get('SPIN_BUILD'):
        return check_lib(os.environ['SPIN_BUILD'])
    cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    parent = cache / 'switchfold'
    work = parent / ('turbo-' + REV[:12])
    if not (work / 'spin-build/build.json').is_file():
        if not shutil.which('cmake'):
            raise SystemExit('Install CMake 3.20+ and CTest, or reuse SPIN_BUILD.')
        if work.exists():
            raise SystemExit('Incomplete build cache at ' + str(work) + '. Select a new XDG_CACHE_HOME.')
        sys.path.insert(0, str(PAPER))
        import spin
        parent.mkdir(parents=True, exist_ok=True)
        mirror = os.environ.get('SPIN_MIRROR')
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            build = Path(temp) / 'pinned'
            spin.stage(build, {'spin-src': mirror} if mirror else None)
            subprocess.run([sys.executable, '-B', 'spin-driver/build.py'], cwd=build, check=True)
            check_lib(build / 'spin-build')
            build.rename(work)
    return check_lib(work / 'spin-build')


def compile_native(path, output, name='spinfold'):
    env = dict(os.environ, SPIN_BUILD=str(check_lib(path)))
    subprocess.run(['bash', str(SRC / 'src/build.sh'), str(output), name], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='smoke',
                        choices=('smoke','generator','full'))
    mode = parser.parse_args().mode
    if sys.platform != 'linux' or not {'avx2', 'pclmulqdq'} <= set(
            Path('/proc/cpuinfo').read_text().split()):
        raise SystemExit('Use x86-64 Linux/WSL2 with AVX2 and PCLMULQDQ.')
    big = mode == 'full'
    env = dict(os.environ)
    env.setdefault('OMP_NUM_THREADS', str(min(32 if big else 6, len(os.sched_getaffinity(0)))))
    env['OMP_DYNAMIC'] = 'FALSE'
    if big:
        free = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                        if s.startswith('MemAvailable:')))
        required = 110
        if free < required * 2**20:
            raise SystemExit(f'This benchmark needs {required} GiB available RAM. '
                             'Run the default check on smaller machines.')
    build = dependencies()
    with tempfile.TemporaryDirectory(prefix='spinfold-') as tmp:
        binary = Path(tmp) / 'driver'
        if mode == 'generator':
            compile_native(build, binary, 'check_generator')
            subprocess.run([str(binary), '6', '14', '16', '18', '20'], env=env, check=True)
            return
        compile_native(build, binary)
        args = (['spinfold', '37', '1', 'time', '22', '18', '14'] if big else
                ['spinfold', '25', '1', 'check', '16', '14'])
        raw = subprocess.check_output([str(binary), *args], env=env, text=True)
        x = json.loads(raw)
        if not x['accepted'] or (not big and x['negative'] < 25):
            raise ValueError('Proof verification or rejection check failed')
        if x['log_k'] != list(map(int,args[4:])) or x['encode_workers'] != min(x['threads'],x['encode_stripes']):
            raise ValueError('Unexpected message lengths or too few encoding workers')
        if not x['listed_lengths']:
            raise ValueError('Length outside the finite Turbo SPIN distance table')
        width = 512
        columns = 1 << (int(args[1]) - int(args[4]))
        if x['encode_width_bits'] != width or x['encode_stripes'] * width != columns:
            raise ValueError('Wrong first-level record width or encoder call count')
        if (x['pack_input_s'] > 0) != (width == 256):
            raise ValueError('Inconsistent input packing time')
        if mode == 'smoke':
            expected = json.loads((PAPER / 'diagnostics/spinfold/small.json').read_text())
            for k in ['commitment', 'claim', 'proof_hash', 'proof_bytes']:
                if x[k] != expected[k]:
                    raise ValueError('Output differs from portable test vector: ' + k)
        else:
            ref=SRC.parent/'artifact/aligned_baselines/data/match-sf22-1.log'
            expected=json.loads(ref.read_text())
            for k in ['commitment','claim','proof_hash','proof_bytes']:
                if x[k]!=expected[k]:
                    raise ValueError('Output differs from published trial: '+k)
        print(raw, end='')


if __name__ == '__main__':
    main()
