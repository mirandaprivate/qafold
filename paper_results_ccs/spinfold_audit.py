"""Offline checks for the two SPINFold verifier paths and their matched inputs."""
import json
from statistics import median

from integrity import HERE, sha, spinfold_sources
import spinfold_runs as run

DIAG = {
    'sf-check': [run.ENTRY, 'spinfold', '32', '0', 'check', '20', '16', '14'],
    'sf-check23': [run.ENTRY, 'spinfold', '32', '0', 'check', '23', '18', '14'],
    'sf-generator': [run.CHECK, '2', '22', '23', '24'],
}
MODES = {'spinfold': 'SPINFold', 'direct': 'Linear verifier'}
PUBLIC = ('trial', 'claim', 'commitment')
OUTPUT = (*PUBLIC, 'proof_hash', 'proof_bytes')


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
    assert m['sources'] == {k.removeprefix('spinfold/'): h for k, h in spinfold_sources().items()
                            if k == 'spinfold/bench.py' or k.startswith('spinfold/src/')}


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
        assert d['negative'] == negatives and d['q'] == run.Q
    odd = read(folder/'check23.json')
    server_odd = read(data/'sf-check23.log')
    for d in (odd,server_odd):
        assert d['log_k'] == run.KS and d['log_bits'] == 32 and d['trial'] == 0
        assert d['variant'] == 'spinfold' and d['q'] == run.Q
        assert d['accepted'] and d['negative'] == 27 and d['listed_lengths'] is False
        assert d['encode_workers'] == d['encode_stripes'] == 1
    assert odd['isa'] == 'avx2' and server_odd['threads'] == 32
    if data == HERE/'data':
        assert server_odd['isa'] == 'avx512' and server_odd['x4'] == 1
    same(odd,server_odd,OUTPUT)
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
    remote = tests(data/'sf-generator.log', [22, 23, 24], 2)
    return local + remote


def primary_row(d, turbo):
    assert d['variant'] == 'spinfold' and d['log_k'] == run.KS
    assert (d['trial'], d['claim'], d['log_bits'], d['threads']) == (
        turbo['trial'], turbo['claim'], turbo['log_bits'], turbo['workers'])
    assert turbo['profile'] == 'turbo' and turbo['log_k'] == 18
    row = {k: d[k] for k in ('commit_s', 'open_s', 'prover_s', 'claim', 'proof_hash',
                              'proof_bytes', 'with_claim_s')}
    row.update(rep=d['trial'], setup_s=d['params_s'], cm_hash=d['commitment'], cm_bytes=32,
               verifier_ms=d['verify_ms'], wire_open_bytes=d['proof_bytes'],
               native_bytes=d['proof_bytes']+32, claim_prepare_s=d['claim_s'],
               first_s=d['params_s']+d['prover_s'])
    return row


def collect(data, main=()):
    import audit
    assert (data/'spinfold.done').is_file()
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
        previous = d['log_k'] == run.PREVIOUS
        assert previous == tag.startswith('sf-k24-')
        paired.setdefault(d['trial'], []).append(d)
        row = dict(tag=tag, warmup=d['trial'] == 0,
                   **{k: v for k, v in d.items() if k not in ('P', 'V')})
        for k in ('log_k', 'aux_width_bits'):
            row[k] = '/'.join(map(str, row[k]))
        row['profile'] = 'previous' if previous else d['variant']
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
    assert len(trials) == 12 and len(paired) == 4
    for group in paired.values():
        regular, = (d for d in group if d['variant']=='spinfold' and d['log_k']==run.KS)
        linear, = (d for d in group if d['variant']=='direct')
        old, = (d for d in group if d['log_k']==run.PREVIOUS)
        same(regular, linear)
        same(regular, old, ('trial','claim'))
    assert sorted(procs,key=lambda p:p['started']) == procs
    audit.annotate_load(data, procs)
    process_by_tag = {p['tag']: p for p in procs}
    for d in trials:
        p = process_by_tag[d['tag']]
        d['peak_active_threads'] = p['tasks_with_cpu_peak']
        if p.get('cpu_context_s', 0) >= .8*p['wall_s']:
            d['sibling_busy_cpus'] = p['sibling_busy_cpus']
    known = {p['tag']: p for p in main}
    if main:
        shared = {x['tag'] for x in trials if x['profile'] == 'spinfold'}
        assert set(known) & {p['tag'] for p in procs} == shared
        assert all(p == known[p['tag']] for p in procs if p['tag'] in shared)
    # The additional SPIN-Brakedown calibrations are outside the main table.
    import spin_runs
    others = [audit.receipt(data, tag) for tag, _, _ in spin_runs.cases() if tag not in known]
    together = sorted([*main, *others, *(p for p in procs if p['tag'] not in known)],
                      key=lambda p: p['started'])
    assert all(x['ended'] <= y['started'] for x, y in zip(together, together[1:]))
    return trials, procs, checks


def summarize(rows):
    result = {}
    for code, name in {**MODES, 'previous':'SPINFold, K = 2^24'}.items():
        group = [d for d in rows if d['profile'] == code and not d['warmup']]
        assert sorted(d['trial'] for d in group) == [1, 2, 3]
        med = {k: median(d[k] for d in group) for k in group[0]
               if k.endswith(('_s', '_ms', '_B')) or k in ('proof_bytes', 'proof_mib')}
        result[code] = dict(label=name, reps=len(group), log_k=group[0]['log_k'],
                            encode_workers=group[0]['encode_workers'],
                            encode_stripes=group[0]['encode_stripes'],
                            leaf_bytes=64*group[0]['encode_stripes'],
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


def macros(summary, turbo):
    a, b = (summary[k] for k in run.MODES)
    values = {'Sf': a['prover_s'], 'SfCommit': a['commit_s'], 'SfOpen': a['open_s'],
              'SfSize': a['proof_mib'], 'SfVerify': a['verify_ms'],
              'SfVerifyLo': a['verify_min_ms'], 'SfVerifyHi': a['verify_max_ms'],
              'SfPTimeDelta': a['prover_s']-b['prover_s'],
              'SfSizeDelta': a['proof_mib']-b['proof_mib'],
              'SfVRatio': b['verify_ms']/a['verify_ms'],
              'SfSaving': 100*(1-a['proof_bytes']/turbo['proof_bytes']),
              'SfWithClaim': a['with_claim_s'], 'SfSetup': a['params_s'],
              'SfFirst': a['params_plus_prover_s'], 'SfGenV': a['V_gen_ms'],
              'SfLinearV': b['verify_ms'], 'SfLinearGen': b['V_gen_ms']}
    for code, prefix in [('spinfold','Sf'),('previous','SfOld')]:
        for k,name in [('commit_s','Commit'),('encode_s','Encode'),('hash_s','Hash'),
                       ('prover_s','Prove'),('proof_mib','Size'),('verify_ms','Verify')]:
            values[prefix+name]=summary[code][k]
    previous = summary['previous']
    values.update(SfOldVerifyLo=previous['verify_min_ms'], SfOldVerifyHi=previous['verify_max_ms'],
                  SfProverDrop=100*(1-a['prover_s']/previous['prover_s']),
                  SfProofRise=100*(a['proof_bytes']/previous['proof_bytes']-1))
    if 'sibling_min' in a:
        values.update(SfSiblingLow=a['sibling_min'], SfSiblingHigh=a['sibling_max'])
    result = {key: f'{v:.2f}' for key, v in values.items()}
    result['SfGenBytes'] = f"{a['gen_B']:,}".replace(',', '{,}')
    return ''.join(r'\newcommand{\sw'+k+'}{'+v+'}\n' for k, v in result.items())


def markdown(summary, trials, table):
    a, b = (summary[k] for k in run.MODES)
    base = table['spin-turbo']
    out = ['# SPINFold on 16 GiB of Boolean coefficients', '',
           'The two paths at K = 2²³ use the same Turbo SPIN codes, initial commitment, '
           'evaluation point and value for each seed. The independent SPIN-Brakedown '
           'control uses a different row length. Its claim agrees for each seed. '
           'The runs share the same host and 32-core affinity mask. They do not run simultaneously.', '',
           '| Implementation | Commit (s) | Open (s) | Prover (s) | Opening (MiB) | Verify (ms) | With claim (s) |',
           '|:--|--:|--:|--:|--:|--:|--:|']
    for label, d in [('SPINFold', a), ('Same layout, linear verifier', b),
                     ('SPIN-Brakedown, Turbo', base)]:
        fields = [d[k] for k in ('commit_s', 'open_s', 'prover_s', 'proof_mib')]
        fields += [d['verify_ms'] if 'verify_ms' in d else d['verifier_ms'], d['with_claim_s']]
        out.append('| '+label+' | '+' | '.join(f'{v:.2f}' for v in fields)+' |')
    out += ['', 'Each column gives the median of three verified trials after one warmup. '
            'Prover is Commit plus Open per trial. With claim adds independent evaluation. '
            'Opening excludes the initial commitment and reusable public roots. '
            'All subsequent roots, authentication, table openings and the 256 KiB terminal message are included.', '',
            f"SPINFold uses {a['params_s']:.2f} s for reusable code and table preparation, "
            f"including {a['tables_s']:.2f} s for the auxiliary data. "
            f"Adding the reusable preparation to each trial gives {a['params_plus_prover_s']:.2f} s. "
            'Input generation and workspace allocation are outside these timers. '
            'The raw setup_s field additionally includes allocation and initialization of the workspace. '
            'The comparison CSV uses params_s as its reusable setup column.', '',
            '## Matched generator check', '',
            f"Direct evaluation of the two generator claims takes {b['V_gen_ms']:.2f} ms, "
            f"compared with {a['V_gen_ms']:.2f} ms for the two reductions. "
            'This subroutine excludes verification of the joint openings and Merkle paths. '
            f"The reductions themselves use {a['gen_B']:,} bytes. "
            f"The sampled auxiliary data alone adds {a['aux_rows_B']:,} bytes. "
            f"The complete median opening grows by {(a['proof_bytes']-b['proof_bytes'])/2**20:.2f} MiB "
            'relative to the same layout with a linear verifier.', '',
            'The Turbo SPIN-Brakedown control opens 64 KiB rows. SPINFold opens 2 KiB rows '
            'at the first level, then recursively proves their consistency. '
            f"The median opening is {100*(1-a['proof_bytes']/base['proof_bytes']):.2f}% smaller "
            'than the control. This comparison changes the matrix shape as well as the opening protocol.', '',
            '| Verifier | Trial | Prover (s) | Opening (bytes) | Verify (ms) | Generator checks (ms) |',
            '|:--|--:|--:|--:|--:|--:|']
    for d in trials:
        if not d['warmup'] and d['profile'] != 'previous':
            out.append(f"| {MODES[d['variant']]} | {d['trial']} | {d['prover_s']:.3f} | "
                       f"{d['proof_bytes']} | {d['verify_ms']:.3f} | {d['V_gen_ms']:.3f} |")
    out += ['', 'The server is shared. The per-trial [measurements](spinfold-trials.csv) include all '
            'warmups, and [process records](spinfold-processes.csv) include all three correctness tests. '
            'See the [generator checks](spinfold-generators.csv), [summary](spinfold-summary.csv) '
            'and the protocol notes in the repository file `spinfold/README.md` for the schedule and distance assumptions.']
    out += ['', '## Varying the initial Turbo SPIN message length', '',
            'K is the number of input bits per codeword. The rate is 1/2, so there are 2K '
            'encoded positions and the Merkle tree has 2K leaves. At fixed input size N = 2³⁷, '
            'each position contains one bit from each of N/K messages. The encoder processes '
            '512 messages per call. We count each worker that finished at least one call.', '',
            '| K | Leaf | Workers encoding | Encode (s) | Leaf packing and hashing (s) | Commit (s) | Prover (s) | Proof (MiB) | Verify (ms) |',
            '|:--|:--|--:|--:|--:|--:|--:|--:|--:|']
    for code, label in [('spinfold','2²³'),('previous','2²⁴')]:
        d = summary[code]
        values = [d[k] for k in ('encode_s','hash_s','commit_s','prover_s','proof_mib','verify_ms')]
        out.append(f"| {label} | {2 if code=='spinfold' else 1} KiB | {d['encode_workers']} | "
                   + ' | '.join(f'{v:.2f}' for v in values) + ' |')
    previous = summary['previous']
    out += ['', 'Each row reports separate column medians. Per-trial Commit includes '
            'encoding, packing the leaves, hashing them and building the tree. '
            'All 32 workers completed an encoding call in each main trial. '
            'This count measures participation during encoding. The process-wide CPU '
            'statistics also cover allocation, input generation, setup, opening and verification.', '',
            f"Going from K = 2²⁴ to K = 2²³ reduces the median prover time by "
            f"{100*(1-a['prover_s']/previous['prover_s']):.1f}% and increases the median "
            f"opening size by {100*(a['proof_bytes']/previous['proof_bytes']-1):.1f}%. "
            f"Verification ranges from {previous['verify_min_ms']:.2f} to "
            f"{previous['verify_max_ms']:.2f} ms at K = 2²⁴ and from {a['verify_min_ms']:.2f} "
            f"to {a['verify_max_ms']:.2f} ms at K = 2²³. "
            'Halving K also changes the leaf count, witness length and public tables. '
            'These are whole-configuration comparisons on a shared machine.', '',
            '| Trial | K | Stripes | Workers | Encode (s) | Packing and hash (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) |',
            '|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    selected = [d for d in trials if not d['warmup'] and d['profile']!='direct']
    for d in sorted(selected, key=lambda row: (row['trial'],row['log_k'])):
        k = '2²³' if d['profile']=='spinfold' else '2²⁴'
        parts = [d[key] for key in ('encode_s','hash_s','commit_s','open_s','prover_s','verify_ms')]
        out.append(f"| {d['trial']} | {k} | {d['encode_stripes']} | {d['encode_workers']} | "
                   + ' | '.join(f'{v:.3f}' for v in parts) + ' |')
    items = [('Sampled witness rows','rows_B'),('Sampled public tables','aux_rows_B'),
             ('Authentication paths','paths_B'),('Column projections','u_B'),
             ('Generator reductions','gen_B'),('Terminal message','tail_B'),
             ('Roots and remaining protocol messages','other_B')]
    for d in (previous,a):
        assert sum(d[k] for _,k in items) == d['proof_bytes']
    out += ['', '### Opening bytes by component', '',
            '| Component | K = 2²⁴ | K = 2²³ | Change (bytes) |',
            '|:--|--:|--:|--:|']
    for name, key in [*items,('Total','proof_bytes')]:
        x, y = previous[key], a[key]
        out.append(f'| {name} | {x:,} | {y:,} | {y-x:+,} |')
    out += ['', 'A sampled initial row grows by 1,024 bytes, while the next witness row '
            'shrinks by 512 bytes. At 2,045 rows per level these changes add 1,047,040 '
            'bytes. Narrower public tables recover 392,640 bytes. Only the authentication '
            'path count varies across seeds in each profile. Each column sums to the median opening.']
    if 'sibling_min' in a:
        out += ['', f"During the three K = 2²³ processes, average activity on the 32 sibling "
                f"hardware threads ranged from {a['sibling_min']:.2f} to {a['sibling_max']:.2f} "
                'busy CPU equivalents. The observer covers whole processes. It cannot isolate '
                'the impact on any single protocol phase. We retain every measured trial.']
    out += ['', 'The published finite-length distance theorem for Turbo SPIN includes 2²⁴, '
            '2¹⁸ and 2¹⁴ but omits 2²³. The main benchmark at 2²³ assumes sufficient distance. '
            'All timings are measured. The 2²⁴ configuration is a separate control under the '
            'published ensemble bound. The tasks rotate order on 32 physical cores.']
    return '\n'.join(out)+'\n'


def export(data, out, main, table):
    import audit
    trials, procs, checks = collect(data, main)
    summary = summarize(trials)
    assert all(summary['spinfold'][a] == table['spinfold'][b] for a, b in (
        ('prover_s', 'prover_s'), ('proof_bytes', 'proof_bytes'), ('verify_ms', 'verifier_ms'),
        ('params_s', 'setup_s'), ('with_claim_s', 'with_claim_s')))
    for name, rows in [('trials', trials), ('processes', procs), ('generators', checks),
                       ('summary', list(summary.values()))]:
        audit.write_csv(out/('spinfold-'+name+'.csv'), rows)
    (out/'spinfold-results.md').write_text(markdown(summary, trials, table), encoding='utf8')
    (out/'table-spinfold.tex').write_text(latex_table(summary), encoding='utf8')
    from layout_audit import export as layout_export
    return macros(summary, table['spin-turbo']) + layout_export(data, out, main, procs)
