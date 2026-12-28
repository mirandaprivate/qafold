"""Offline checks for the two SPINFold verifier paths and their matched inputs."""
import json
from statistics import median

from integrity import HERE, recorded, sha, spinfold_sources
import spinfold_runs as run

DIAG = {
    'sf-check': [run.ENTRY, 'spinfold', '32', '0', 'check', '20', '16', '14'],
    'sf-check22': [run.ENTRY, 'spinfold', '32', '0', 'check', *map(str, run.KS)],
    'sf-check24': [run.ENTRY, 'spinfold', '33', '1', 'check', *map(str, run.PREVIOUS)],
    'sf-generator': [run.CHECK, '2', '22', '24'],
}
MODES = {'spinfold': 'SPINFold', 'direct': 'Linear verifier'}
PUBLIC = ('trial', 'claim', 'commitment')
OUTPUT = (*PUBLIC, 'proof_hash', 'proof_bytes')


# Finite Turbo SPIN distance theorem, revision 720d18b1, Table turbo-margins.
# Keys are log2(message length), not log2(codeword length). The margins
# are rounded down and refer to the ideal setup distribution.
TURBO_BOUNDS = {
    14: (3277, 64.25), 16: (13108, 62.34), 18: (52429, 60.36),
    20: (209716, 58.36), 22: (838861, 56.36), 24: (3355444, 54.36),
    26: (13421773, 52.32),
}


def check_distance(log_k):
    """Require a published bound for each length and check the per-level sampling arithmetic."""
    for e in log_k:
        if e not in TURBO_BOUNDS:
            raise ValueError(f'No Turbo SPIN finite-distance certificate for K=2^{e}')
        d, _ = TURBO_BOUNDS[e]
        n = 2 << e
        assert d == n // 10 + 1 and 3 * 3333 * n < 100000 * d
    # The sampling event and code-generation failure are separate events.
    assert (96667 ** run.Q << 100) < 100000 ** run.Q


def read(path):
    return json.loads(path.read_text())


def check_build(data, tag):
    m = read(data/'spinfold-build.json')
    base = read(data/'spin-build.json')
    expected = {**dict(run.cases()), **DIAG}
    info = read(data/(tag+'.json'))
    assert info['argv'] == expected[tag]
    assert info['binary_sha256'] == m['check' if tag == 'sf-generator' else 'pcs']
    assert info['limit_address_space_gib'] == 132 and info['env']['OMP_DYNAMIC'] == 'FALSE'
    assert m['revision'] == base['revision'] == read(HERE/'revisions.json')['spin-src'][1]
    assert m['compiler'] == base['compiler'] and m['libraries'] == base['libraries']
    assert m['reference'] == base['driver_sha256'] == sha(HERE/'drivers/spin/spin_pcs.cpp')
    assert m['runner'] == sha(HERE/'spinfold_runs.py')
    compiled = {k.removeprefix('spinfold/'):h for k,h in spinfold_sources().items()}
    if recorded(data,'spinfold-build.json'):
        from integrity import receipt
        compiled['bench.py']=receipt('compiler_helper')
    assert m['sources'] == compiled


def same(a, b, keys=PUBLIC):
    assert all(a[k] == b[k] for k in keys), 'Different statement or deterministic output'


def diagnostics(data):
    folder = HERE/'diagnostics/spinfold'
    small, single, medium, linear = (read(folder/(n+'.json')) for n in
                                      ['small', 'smallone', 'check32', 'direct32'])
    server = read(data/'sf-check.log')
    assert (small['threads'], single['threads'], server['threads']) == (6, 1, 32)
    for d, n, negatives, mode in ((small, 25, 26, 'spinfold'), (single, 25, 26, 'spinfold'),
                                  (medium, 32, 27, 'spinfold'), (linear, 32, 13, 'direct'),
                                  (server, 32, 27, 'spinfold')):
        assert d['variant'] == mode and d['accepted'] is True and d['log_bits'] == n
        assert d['negative'] == negatives and d['q'] == run.Q and d['listed_lengths']
        check_distance(d['log_k'])
    local_main = read(folder/'check22.json')
    server_main = read(data/'sf-check22.log')
    for d in (local_main, server_main):
        assert d['log_k'] == run.KS and d['log_bits'] == 32 and d['trial'] == 0
        assert d['variant'] == 'spinfold' and d['q'] == run.Q
        assert d['accepted'] and d['negative'] == 27 and d['listed_lengths'] is True
        assert d['encode_workers'] == d['encode_stripes'] == 2
        assert d['aux_width_bits'] == run.TABLES
    assert local_main['isa'] == 'avx2' and server_main['threads'] == 32
    if data == HERE/'data':
        assert server_main['isa'] == 'avx512' and server_main['x4'] == 1
    same(local_main, server_main, OUTPUT)
    local_24, wide_24 = (read(folder / name) for name in ('check24.json', 'check24-512.json'))
    server_24 = read(data/'sf-check24.log')
    for d, width in ((local_24, 256), (server_24, 256), (wide_24, 512)):
        assert d['variant'] == 'spinfold' and d['log_bits'] == 33 and d['trial'] == 1
        assert d['log_k'] == run.PREVIOUS and d['listed_lengths'] and d['q'] == run.Q
        assert d['accepted'] and d['negative'] == (27 if width == 256 else 0)
        assert d['encode_width_bits'] == width and (d['pack_input_s'] > 0) == (width == 256)
        assert d['encode_workers'] == d['encode_stripes'] == 512 // width
        assert d['aux_width_bits'] == [0, 3072, 1024]
    assert local_24['isa'] == wide_24['isa'] == 'avx2' and server_24['threads'] == 32
    if data == HERE/'data':
        assert server_24['isa'] == 'avx512' and server_24['x4'] == 1
    same(local_24, server_24, OUTPUT)
    same(local_24, wide_24, OUTPUT)
    same(small, single, OUTPUT)
    same(medium, server, OUTPUT)
    same(medium, linear)
    assert medium['isa'] == 'avx2'
    if data == HERE/'data':
        assert server['isa'] == 'avx512' and server['x4'] == 1
    def tests(path, ks, count):
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        assert [(d['log_k'], d['case']) for d in rows] == [(k, i) for k in ks for i in range(count)]
        for d in rows:
            assert all(d[k] is True for k in ('prefix', 'transpose', 'sparse', 'equal'))
            assert d['all_outputs'] == 2 << d['log_k'] and len(bytes.fromhex(d['mle'])) == 16
            assert d['mle_reduction_bytes'] > 0
        return rows
    local = tests(folder/'generators.jsonl', [14, 16, 18, 20], 6)
    remote = tests(data/'sf-generator.log', [22, 24], 2)
    return local + remote


def collect(data, main=()):
    import audit
    assert (data/'spinfold.done').is_file()
    check_distance(run.KS)
    check_distance(run.PREVIOUS)
    checks = diagnostics(data)
    procs, trials, paired = [], [], {}
    for tag, argv in {**DIAG, **dict(run.cases())}.items():
        p = audit.receipt(data, tag)
        check_build(data, tag)
        procs.append(p)
        if tag in DIAG:
            continue
        d = run.decode(read(data/(tag+'.log')), argv)
        if data == HERE/'data':
            assert d['isa'] == 'avx512' and d['x4'] == 1
        assert d['negative'] == 0 and p['os_tasks_peak'] == p['configured'] == 32
        assert d['commit_s'] + d['open_s'] + d['verify_ms']/1000 <= p['wall_s']
        assert 0 < d['V']['auth'] and d['V']['auth'] + d['V']['gen'] <= d['verify_ms']/1000
        assert d['P']['gen'] < d['open_s']
        split24 = d['log_k'] == run.PREVIOUS
        assert split24 == tag.startswith('sf-k24-')
        paired.setdefault(d['trial'], []).append(d)
        row = dict(tag=tag, warmup=d['trial'] == 0,
                   **{k: v for k, v in d.items() if k not in ('P', 'V')})
        for k in ('log_k', 'aux_width_bits'):
            row[k] = '/'.join(map(str, row[k]))
        row['profile'] = ('wide24' if argv[4] == 'time512' else 'split24') if split24 else d['variant']
        row['kernel_s'] = d['encode_s'] - d['pack_input_s']
        row['peak_rss_gib'] = d['rss_KiB'] / 2**20
        row['hash_s'] = d['leaves_s'] + d['parents_s']
        row['proof_mib'] = d['proof_bytes']/2**20
        row['params_plus_prover_s'] = d['params_s'] + d['prover_s']
        for side, unit, factor in [('P', 's', 1), ('V', 'ms', 1000)]:
            for k, v in d[side].items():
                if k.endswith('_B'):
                    assert d['P'][k] == d['V'][k]
                    row[k] = v
                else:
                    row[f'{side}_{k}_{unit}'] = v*factor
        row['other_B'] = d['proof_bytes'] - sum(v for k, v in d['P'].items() if k.endswith('_B'))
        assert row['other_B'] > 0
        trials.append(row)
    assert len(trials) == 16 and len(paired) == 4
    for group in paired.values():
        regular, = (d for d in group if d['variant']=='spinfold' and d['log_k']==run.KS)
        linear, = (d for d in group if d['variant']=='direct')
        split, = (d for d in group if d['log_k']==run.PREVIOUS and d['encode_width_bits']==256)
        wide, = (d for d in group if d['log_k']==run.PREVIOUS and d['encode_width_bits']==512)
        same(regular, linear)
        same(regular, split, ('trial','claim'))
        same(split, wide, OUTPUT)
    assert sorted(procs,key=lambda p:p['started']) == procs
    audit.annotate_load(data, procs)
    process_by_tag = {p['tag']: p for p in procs}
    for d in trials:
        p = process_by_tag[d['tag']]
        d['peak_active_threads'] = p['tasks_with_cpu_peak']
        if p.get('cpu_context_s', 0) >= .8*p['wall_s']:
            d['sibling_busy_cpus'] = p['sibling_busy_cpus']
    import spin_runs, spinfold_layout
    others = [audit.receipt(data, tag) for tag, _, _ in spin_runs.cases()]
    others.append(spinfold_layout.check(data))
    together = sorted([*main, *others, *procs],key=lambda p:p['started'])
    assert all(x['ended'] <= y['started'] for x, y in zip(together, together[1:]))
    return trials, procs, checks


def summarize(rows):
    result = {}
    labels = {**MODES, 'split24': 'SPINFold, K = 2^24 (256-bit records)',
              'wide24': 'SPINFold, K = 2^24 (512-bit control)'}
    for code, name in labels.items():
        group = [d for d in rows if d['profile'] == code and not d['warmup']]
        assert sorted(d['trial'] for d in group) == [1, 2, 3]
        med = {k: median(d[k] for d in group) for k in group[0]
               if k.endswith(('_s', '_ms', '_B')) or k in ('proof_bytes', 'proof_mib', 'peak_rss_gib')}
        result[code] = dict(label=name, reps=len(group), log_k=group[0]['log_k'],
                            encode_workers=group[0]['encode_workers'],
                            encode_stripes=group[0]['encode_stripes'],
                            encode_width_bits=group[0]['encode_width_bits'],
                            leaf_bytes=group[0]['encode_width_bits'] * group[0]['encode_stripes'] // 8,
                            prover_min_s=min(d['prover_s'] for d in group),
                            prover_max_s=max(d['prover_s'] for d in group),
                            listed_lengths=group[0]['listed_lengths'],
                            verify_min_ms=min(d['verify_ms'] for d in group),
                            verify_max_ms=max(d['verify_ms'] for d in group), **med)
        if all('sibling_busy_cpus' in d for d in group):
            result[code]['sibling_min'] = min(d['sibling_busy_cpus'] for d in group)
            result[code]['sibling_max'] = max(d['sibling_busy_cpus'] for d in group)
    return result


def latex_table(summary):
    out = [r'\begin{table}[t]', r'\centering\small',
           r'\caption{Generator checks for the same commitments to \(2^{37}\) bits. '
           r'Setup \(S\), Commit \(C\), Open \(O\) and \(P=C+O\) are in seconds. '
           r'\(V\) includes authentication.}', r'\label{tab:spinfold}',
           r'\setlength{\tabcolsep}{2pt}',
           r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}',
           r'\toprule', r'Method & \(S\) & \(C\) & \(O\) & \(P\) & MiB & \(V\) (ms) \\', r'\midrule']
    for key, label in [('direct', 'Direct'), ('spinfold', 'SPINFold')]:
        d = summary[key]
        values = [f'{d[k]:.2f}' for k in ('params_s', 'commit_s', 'open_s', 'prover_s',
                                          'proof_mib', 'verify_ms')]
        out.append(' & '.join([label, *values])+r' \\')
    out += [r'\bottomrule', r'\end{tabular*}', r'\end{table}']
    return '\n'.join(out)+'\n'


def macros(summary):
    a, b = (summary[k] for k in run.MODES)
    values = {'Sf': a['prover_s'], 'SfCommit': a['commit_s'], 'SfOpen': a['open_s'],
              'SfSize': a['proof_mib'], 'SfVerify': a['verify_ms'],
              'SfVerifyLo': a['verify_min_ms'], 'SfVerifyHi': a['verify_max_ms'],
              'SfPTimeDelta': a['prover_s']-b['prover_s'],
              'SfSizeDelta': a['proof_mib']-b['proof_mib'],
              'SfVRatio': b['verify_ms']/a['verify_ms'],
              'SfWithClaim': a['with_claim_s'], 'SfSetup': a['params_s'],
              'SfFirst': a['params_plus_prover_s'], 'SfGenV': a['V_gen_ms'],
              'SfLinearV': b['verify_ms'], 'SfLinearGen': b['V_gen_ms']}
    for code, prefix in [('spinfold','Sf'),('split24','SfSplit'),('wide24','SfWideCtrl')]:
        for k,name in [('commit_s','Commit'),('encode_s','Encode'),('hash_s','Hash'),
                       ('prover_s','Prove'),('proof_mib','Size'),('verify_ms','Verify')]:
            values[prefix+name]=summary[code][k]
    split24 = summary['split24']
    values.update(SfSplitPack=split24['pack_input_s'], SfSplitKernel=split24['kernel_s'],
                  SfSplitVerifyLo=split24['verify_min_ms'], SfSplitVerifyHi=split24['verify_max_ms'],
                  SfProverDrop=100*(1-a['prover_s']/split24['prover_s']),
                  SfProofRise=100*(a['proof_bytes']/split24['proof_bytes']-1))
    if 'sibling_min' in a:
        values.update(SfSiblingLow=a['sibling_min'], SfSiblingHigh=a['sibling_max'])
    result = {key: f'{v:.2f}' for key, v in values.items()}
    result['SfGenBytes'] = f"{a['gen_B']:,}".replace(',', '{,}')
    return ''.join(r'\newcommand{\sw'+k+'}{'+v+'}\n' for k, v in result.items())


def export(data, out, main):
    import audit
    trials, procs, checks = collect(data, main)
    summary = summarize(trials)
    for name, rows in [('trials', trials), ('processes', procs), ('generators', checks),
                       ('summary', list(summary.values()))]:
        audit.write_csv(out/('spinfold-'+name+'.csv'), rows)
    (out/'table-spinfold.tex').write_text(latex_table(summary), encoding='utf8')
    return macros(summary)
