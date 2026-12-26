"""Optional matched-layout control for the paper. Run after the other two drivers."""
import json
import math
import os
from pathlib import Path
import resource
import sys

from observe import HERE, P, run, sha, start, utc
import spin_runs
import spinfold_runs as sf

TEST = 'spinfold-build/compare-commit'
CONTROL = 'spin-build/spin-pcs'


def cases():
    yield 'sf-equal', [TEST, '37']
    yield 'sf-shaped-check', [sf.ENTRY, 'spinfold', '32', '0', 'check', '18', '14']
    for i in range(4):
        pair = [
            (f'sf-wide-{i}', [sf.ENTRY, 'spinfold', '37', str(i), 'time', '18', '14']),
            (f'sf-turbo-{i}', [CONTROL, 'turbo', '37', '18', str(i), 'check' if i == 0 else 'time']),
        ]
        yield from (pair if i % 2 == 0 else pair[::-1])


def decode(text, argv):
    if argv[0] == TEST:
        d = json.loads(text)
        assert d['equal'] is True and d['log_bits'] == 37 and d['log_k'] == 18 and d['trial'] == 1
        assert d['threads'] == 32 and d['encoded_bytes'] == 2**35 and d['nodes'] == 2**20-1
        assert len(bytes.fromhex(d['root'])) == 32
        return d
    if argv[0] == CONTROL:
        return spin_runs.decode(text, argv, 32)
    d = json.loads(text)
    assert argv[0] == sf.ENTRY and d['variant'] == 'spinfold' and d['accepted'] is True
    assert d['threads'] == 32 and d['trial'] == int(argv[3]) and d['q'] == sf.Q
    assert d['encode_stripes'] == 1 << (d['log_bits']-18-9)
    assert d['encode_workers'] == 32 and d['listed_lengths'] is True
    assert d['log_bits'] == int(argv[2]) and d['log_k'] == [18, 14] and d['aux_width_bits'] == [0, 1024]
    assert (d['negative'] >= 25 if argv[4] == 'check' else d['negative'] == 0)
    assert 0 < d['verify_ms'] < 1e6 and 0 < d['prover_s'] < 1e6
    assert 0 < d['tables_s'] <= d['params_s'] <= d['setup_s']
    assert 0 < d['V']['gen'] < d['verify_ms']/1000 and 0 < d['P']['gen'] < d['open_s']
    assert all(len(bytes.fromhex(d[k])) == n for k,n in
               [('claim',16),('commitment',32),('proof_hash',32)])
    for k, parts in [('commit_s', ['encode_s','leaves_s','parents_s']),
                     ('prover_s', ['commit_s','open_s']), ('with_claim_s', ['prover_s','claim_s'])]:
        assert min(d[x] for x in parts) > 0
        assert math.isclose(d[k], sum(d[x] for x in parts), abs_tol=.0001)
    width = 1 << (d['log_bits']-18)
    # Root, 18 switch rounds, one folded value, and 14 merge rounds.
    extra = 32 + 32*18 + 16 + 32*14
    # At k = 18, the 17 address bits are reduced to nine factors.
    gen = 16 * (1 + 2*19 + 2 + 17*11 + 1 + 9 + 2*18 + 2 + 2*18 + 1 + 2*13 + 1)
    fields = dict(rows_B=sf.Q*(width//8 + 16*16), aux_rows_B=sf.Q*128,
                  u_B=16*(width+16+1024), tail_B=16 << 14, gen_B=gen)
    for k,v in fields.items():
        assert d['P'][k] == d['V'][k] == v, (k, d['P'][k], v)
    paths = d['P']['paths_B']
    assert paths == d['V']['paths_B'] and paths > 0 and paths % 32 == 0
    assert d['proof_bytes'] == sum(fields.values()) + paths + extra
    return d


def execute():
    if not __debug__:
        raise SystemExit('Keep assertions enabled.')
    start()
    resource.setrlimit(resource.RLIMIT_AS, (132 << 30, 132 << 30))
    tool = HERE / 'spinfold'
    sys.path.insert(0, str(tool))
    import bench
    path = Path(os.environ.get('SPIN_BUILD', HERE/'spin-build')).resolve()
    bench.compile_native(path, HERE/TEST, '../tests/compare_commit')
    build = dict(reference=sha(HERE/CONTROL), recursive=sha(HERE/sf.ENTRY), test=sha(HERE/TEST),
                 checker=sha(tool/'tests/compare_commit.cpp'), runner=sha(Path(__file__)))
    (P/'sf-layout-build.json').write_text(json.dumps(build, sort_keys=True, indent=2)+'\n')
    roots, claims = {}, {}
    for tag, argv in cases():
        d = decode(run(tag, argv, minimum=12 if tag == 'sf-shaped-check' else 156, interval=.2).read_text(), argv)
        key = d['log_bits'], d['trial']
        root = d.get('root', d.get('cm_hash', d.get('commitment')))
        assert root and roots.setdefault(key, root) == root
        if 'claim' in d:
            assert claims.setdefault(key, d['claim']) == d['claim']
        print(utc(), tag, d.get('prover_s'), d.get('proof_bytes'), d.get('verify_ms',d.get('verifier_ms')),flush=True)
    (P/'sf-layout.done').write_text(utc()+'\n')


if __name__ == '__main__':
    execute()
