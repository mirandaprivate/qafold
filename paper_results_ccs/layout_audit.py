"""Replay the matched initial layout without pooling it with the main trials."""
import json
from statistics import median

import audit
import spin_runs
import spinfold_layout as layout
from integrity import HERE, sha
from spinfold_audit import OUTPUT, read, same


def reference(data, bits, trial):
    name = f'spin-turbo-{bits}-18-32-{trial}'
    argv, = [v for tag, v, _ in spin_runs.cases() if tag == name]
    return spin_runs.decode((data/(name+'.log')).read_text(), argv, 32)


def validate_equivalence(data, d):
    base = reference(data, d['log_bits'], d['trial'])
    assert d['equal'] is True and d['root'] == base['cm_hash']
    assert d['encoded_bytes'] == 2 * base['input_bytes'] and d['nodes'] == 2**20-1


def validate_statement(data, d, recursive):
    base = reference(data, d['log_bits'], d['trial'])
    assert d['claim'] == base['claim']
    if recursive:
        assert d['commitment'] == base['cm_hash']
    else:
        assert all(d[k] == base[k] for k in ['cm_hash','proof_bytes','proof_hash'])


def collect(data, main=(), sf_procs=()):
    assert (data/'sf-layout.done').is_file()
    meta = read(data/'sf-layout-build.json')
    assert meta['reference'] == read(data/'spin-build.json')['executable_sha256']
    assert meta['recursive'] == read(data/'spinfold-build.json')['pcs']
    assert meta['checker'] == sha(HERE.parent/'spinfold/tests/compare_commit.cpp')
    assert meta['runner'] == sha(HERE/'spinfold_layout.py')
    procs, trials = [], []
    vectors = (HERE/'diagnostics/spinfold/commit-check.jsonl').read_text().splitlines()
    equal, small = map(json.loads, vectors)
    assert (equal['log_bits'], equal['trial'], equal['threads']) == (32, 0, 6)
    assert small['isa'] == 'avx2' and small['accepted'] and small['negative'] == 26
    validate_equivalence(data, equal)
    for tag, argv in layout.cases():
        meta_key = {layout.TEST: 'test', layout.CONTROL: 'reference',
                    layout.sf.ENTRY: 'recursive'}[argv[0]]
        p = audit.receipt(data, tag)
        info = read(data/(tag+'.json'))
        assert info['argv'] == argv and info['env']['OMP_DYNAMIC'] == 'FALSE'
        assert p['exe_sha256'] == meta[meta_key] and p['limit_address_space_gib'] == 132
        assert p['os_tasks_peak'] == p['physical_cores'] == 32
        procs.append(p)
        d = layout.decode((data/(tag+'.log')).read_text(), argv)
        if meta_key == 'test':
            validate_equivalence(data, d)
            continue
        is_sf = meta_key == 'recursive'
        validate_statement(data, d, is_sf)
        if data == HERE/'data':
            assert d['isa' if is_sf else 'backend'] == 'avx512'
            assert d['x4' if is_sf else 'wide512'] == 1
        if tag == 'sf-shaped-check':
            same(small, d, OUTPUT)
            continue
        assert d['log_bits'] == 37
        row = {k: d[k] for k in ('trial','claim','encode_s','leaves_s','parents_s','commit_s',
                                 'open_s','prover_s','proof_bytes','claim_s','proof_hash')}
        row.update(tag=tag, scheme='spinfold-k18' if is_sf else 'spin-turbo-repeat',
                   warmup=d['trial']==0, commit_hash=d['commitment' if is_sf else 'cm_hash'],
                   verifier_ms=d['verify_ms' if is_sf else 'verifier_ms'],
                   proof_mib=d['proof_bytes']/2**20, hash_s=d['leaves_s']+d['parents_s'],
                   with_claim_s=d['claim_s']+d['prover_s'])
        assert row['prover_s']+row['verifier_ms']/1000 < p['wall_s']
        trials.append(row)

    audit.annotate_load(data, procs)
    seen = {p['tag']:p for p in [*main, *sf_procs]}
    for tag, _, _ in spin_runs.cases():
        if tag not in seen:
            seen[tag] = audit.receipt(data, tag)
    combined = sorted([*seen.values(), *procs], key=lambda d: d['started'])
    assert all(a['ended'] <= b['started'] for a,b in zip(combined, combined[1:]))
    assert sorted(procs,key=lambda p:p['started']) == procs
    assert len(procs)==10 and len(trials)==8
    for i in range(4):
        a,b = [x for x in trials if x['trial']==i]
        same(a,b,('trial','commit_hash','claim'))
    return trials, procs


def summary(trials):
    out = {}
    for name in ['spin-turbo-repeat','spinfold-k18']:
        group = [d for d in trials if d['scheme']==name and not d['warmup']]
        assert sorted(d['trial'] for d in group)==[1,2,3]
        out[name] = dict(scheme=name, reps=3, log_bits=37, log_k=18, width_bits=2**19,
                         **{k:median(d[k] for d in group) for k in (
                             'encode_s','leaves_s','parents_s','hash_s','commit_s','open_s',
                             'prover_s','proof_bytes','proof_mib','verifier_ms','with_claim_s')})
    return out


def export(data, out, main, sf_procs):
    trials, procs = collect(data, main, sf_procs)
    results = summary(trials)
    for name, rows in [('trials',trials), ('processes',procs), ('summary',list(results.values()))]:
        audit.write_csv(out/('spinfold-layout-'+name+'.csv'),rows)
    a, b = results.values()
    items = {}
    for d, prefix in [(a,'SfControl'),(b,'SfWide')]:
        for name,key in [('Commit','commit_s'),('Open','open_s'),('Prove','prover_s'),
                         ('Size','proof_mib'),('Verify','verifier_ms')]:
            items[prefix+name] = d[key]
    path = out/'spinfold-results.md'
    lines = ['','## Holding the first commitment fixed across opening protocols','',
             'In this separate block both implementations use K = 2¹⁸. The 2³⁷-bit input '
             'gives 2¹⁹ parallel messages, 1,024 groups of 512 messages and 64 KiB per leaf. '
             'The output of both encoders occupies 32 GiB. We compare every byte and '
             'all 1,048,575 Merkle nodes for trial 1, then check the initial root and '
             'evaluation in every paired run. All checks agree.', '',
             '| Opening | Encode (s) | Hash (s) | Commit (s) | Open (s) | Prover (s) | Proof (MiB) | Verify (ms) |',
             '|:--|--:|--:|--:|--:|--:|--:|--:|']
    for name,d in [('Turbo SPIN-Brakedown',a),('SPINFold, K = 2¹⁸',b)]:
        values = [d[k] for k in ('encode_s','hash_s','commit_s','open_s','prover_s','proof_mib','verifier_ms')]
        lines.append('| '+name+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines += ['', 'Each cell is the median of three timed trials after a warmup. Hash includes '
              'leaf packing and tree construction. Encoding uses the same compiled Turbo library '
              'and 512-bit records. The leaf packing loops differ. SPINFold transmits 2,045 '
              'distinct 64 KiB leaves at level zero and 2¹⁹ projection values of 16 bytes each. '
              'These two parts alone require 135.8125 MiB. The direct opening samples with '
              'replacement and uses a different transcript. This experiment tests the layouts '
              'at equal commitment. The main table retains the 2 KiB SPINFold configuration.', '',
              'The [trial records](spinfold-layout-trials.csv), [summary](spinfold-layout-summary.csv) '
              'and [process observations](spinfold-layout-processes.csv) stay separate from the '
              'main comparison. Reproduce one trial with the matched Cargo benchmark.']
    with path.open('a',encoding='utf8') as f:
        f.write('\n'.join(lines)+'\n')
    return ''.join(r'\newcommand{\sw'+k+'}{'+f'{v:.2f}'+'}\n' for k,v in items.items())
