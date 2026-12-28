"""Two verifier paths for the same 2^37-bit Turbo SPIN PCS. No other driver edits."""
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys

from observe import HERE, P, run, sha, start, utc

ENTRY = 'spinfold-build/pcs'
CHECK = 'spinfold-build/check-generator'
KS = [22, 18, 14]
PREVIOUS = [24, 18, 14]
Q = 2045
INPUT = 37
TABLES = [0, 1024, 1024]
MODES = ('spinfold', 'direct')


def cases():
    jobs = [('spinfold', 'spinfold', KS, 'time'), ('spinfold-linear', 'direct', KS, 'time'),
            ('sf-k24', 'spinfold', PREVIOUS, 'time'),
            ('sf-k24-512', 'spinfold', PREVIOUS, 'time512')]
    # Keep paired inputs adjacent and reverse the order within each pair.
    # Each profile takes each position once. Trial zero is a warmup.
    for i, order in enumerate(((0, 1, 2, 3), (3, 2, 1, 0), (2, 3, 0, 1), (1, 0, 3, 2))):
        for index in order:
            name, mode, ks, action = jobs[index]
            yield f'{name}-{i}', [ENTRY, mode, str(INPUT), str(i), action, *map(str, ks)]


def decode(d, argv):
    exe, mode, n, trial, action, *raw = argv
    ks = list(map(int, raw))
    assert exe == ENTRY and n == str(INPUT) and mode in MODES
    assert action == 'time' or (action == 'time512' and ks == PREVIOUS)
    assert ks == KS or (ks == PREVIOUS and mode == 'spinfold')
    assert d['variant'] == mode and d['accepted'] is True and d['trial'] == int(trial)
    assert d['log_bits'] == INPUT and d['log_k'] == ks and d['threads'] == 32 and d['q'] == Q
    width = 256 if ks == PREVIOUS and action == 'time' else 512
    stripes = (1 << (INPUT - ks[0])) // width
    assert d['encode_width_bits'] == width
    assert 0 <= d['pack_input_s'] < d['encode_s']
    assert (d['pack_input_s'] > 0) == (width == 256)
    assert d['encode_stripes'] == stripes and d['encode_workers'] == min(32, stripes)
    assert d['listed_lengths'] is True
    aux_bits = TABLES if ks == KS else [0, 3072, 1024]
    assert d['aux_width_bits'] == (aux_bits if mode == 'spinfold' else [0]*len(ks))
    assert all(len(bytes.fromhex(d[key])) == size for key, size in
               [('claim', 16), ('commitment', 32), ('proof_hash', 32)])
    for key in ('params_s', 'setup_s', 'claim_s', 'encode_s', 'leaves_s', 'parents_s',
                'commit_s', 'open_s', 'prover_s', 'verify_ms', 'proof_bytes'):
        assert 0 < d[key] < 1e9
    assert 0 <= d['tables_s'] <= d['params_s'] <= d['setup_s']
    assert (d['tables_s'] > 0) == (mode == 'spinfold')
    for name, keys in [('commit_s', ('encode_s', 'leaves_s', 'parents_s')),
                       ('prover_s', ('commit_s', 'open_s')),
                       ('with_claim_s', ('prover_s', 'claim_s'))]:
        assert math.isclose(d[name], sum(d[k] for k in keys), abs_tol=.0001)
    assert 0 < d['V']['gen'] <= d['verify_ms'] / 1000
    if mode == 'spinfold':
        for side in ['P', 'V']:
            # The outer wall timer includes setup messages and release of the
            # large temporary witness vectors after the three interval timers.
            parts = [d[side][k] for k in ('outer_ip', 'route', 'inner')]
            assert min(parts) > 0 and sum(parts) <= d[side]['gen'] + 1e-7
            assert d[side]['gen'] <= (d['open_s'] if side == 'P' else d['verify_ms']/1000)
    # Reconstruct the exact serialized length from the public dimensions.
    w = [1 << (INPUT - ks[0]), 1 << (ks[0] - ks[1]), 1 << (ks[1] - ks[2])]
    aux = sum(d['aux_width_bits'])
    fields = dict(rows_B=Q * (w[0] // 8 + 16 * sum(w[1:])), aux_rows_B=Q * aux // 8,
                  u_B=16 * (sum(w) + aux), tail_B=16 << ks[-1])
    # Per nonterminal level: root, two field elements per IP round, folded value.
    protocol = sum(32 + 32 * k + 16 for k in ks[:-1])
    generator = 0
    if mode == 'spinfold':
        protocol += sum(32 * k for k in ks[1:])  # merging incoming public claims
        for k, pairs in zip(ks, (10 if ks == KS else 8, 8)):
            dlog = k - 1
            blocks = dlog - pairs
            generator += 16 * (1 + 2*(k+1) + 2 + dlog*(blocks+2) + 1 + blocks
                               + 2*k + 2 + 2*k + 1 + 2*(k-5) + 1)
    fields['gen_B'] = generator
    for key, value in fields.items():
        assert d['P'][key] == d['V'][key] == value, (key, d['P'][key], value)
    paths = d['P']['paths_B']
    assert paths % 32 == 0 and paths > 0 and d['V']['paths_B'] == paths
    assert sum(fields.values()) + protocol + paths == d['proof_bytes']
    return d


def build():
    tool = HERE / 'spinfold'
    out = HERE / 'spinfold-build'
    out.mkdir(exist_ok=True)
    sys.path.insert(0, str(tool))
    import bench
    directory = Path(os.environ.get('SPIN_BUILD', HERE / 'spin-build')).resolve()
    bench.compile_native(directory, HERE / ENTRY)
    bench.compile_native(directory, HERE / CHECK, 'check_generator')
    meta = json.loads((directory / 'build.json').read_text())
    files = [*sorted((tool / 'src').glob('*.hpp')), *sorted((tool / 'src').glob('*.cpp')),
             tool / 'src/build.sh', tool / 'bench.py']
    metadata = dict(sources={p.relative_to(tool).as_posix(): sha(p) for p in files},
                    runner=sha(HERE / 'spinfold_runs.py'), libraries=meta['libraries'],
                    reference=meta['driver_sha256'], revision=meta['revision'],
                    compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                    pcs=sha(HERE / ENTRY), check=sha(HERE / CHECK))
    (P / 'spinfold-build.json').write_text(json.dumps(metadata, sort_keys=True, indent=2)+'\n')


def execute():
    if not __debug__:
        raise SystemExit('Keep Python checks enabled.')
    start()
    resource.setrlimit(resource.RLIMIT_AS, (132 << 30, 132 << 30))
    build()
    # Small checks and generator diagnostics are kept separate from all timings.
    run('sf-check', [ENTRY, 'spinfold', '32', '0', 'check', '20', '16', '14'],
        minimum=8, interval=.05)
    run('sf-check22', [ENTRY, 'spinfold', '32', '0', 'check', *map(str, KS)],
        minimum=16, interval=.05)
    run('sf-check24', [ENTRY, 'spinfold', '33', '1', 'check', *map(str, PREVIOUS)],
        minimum=32, interval=.05)
    run('sf-generator', [CHECK, '2', '22', '24'], minimum=32, interval=.1)
    claims, roots, proofs = {}, {}, {}
    for tag, argv in cases():
        d = decode(json.loads(run(tag, argv, minimum=156, interval=.2).read_text()), argv)
        assert claims.setdefault(d['trial'], d['claim']) == d['claim']
        key = d['trial'], d['log_k'][0]
        assert roots.setdefault(key, d['commitment']) == d['commitment']
        if d['log_k'] == PREVIOUS:
            proof = d['proof_hash'], d['proof_bytes']
            assert proofs.setdefault(key, proof) == proof
        print(utc(), tag, d['prover_s'], d['proof_bytes'], d['verify_ms'], flush=True)
    (P / 'spinfold.done').write_text(utc()+'\n')


if __name__ == '__main__':
    execute()
