"""Create the paper tables from recorded PCS measurements."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CCS = 'paper_results_ccs/generated/comparison.csv'
BQA = 'binary-qafold/results/server/'
ALIGNED = 'artifact/aligned_baselines/'
COMMIT = 'artifact/commit_optimization/'
QUASAR = 'artifact/quasar_optimization/'
QUASAR_IDS = {'quasar':'quasar','qa64':'qafold'}
COMMIT_IDS = {'direct':'shared'}
PACKED = {'spinfold-passive':'sf22','spin-turbo':'turbo18','spin-imt':'imt18'}
HIGHLIGHT = set(PACKED) | set(QUASAR_IDS) | set(COMMIT_IDS) | {'binary-qafold','castor'}
GROUPS = {
    'M127': 'Mersenne-127, 2³⁰ field elements',
    'B128': 'Binary extension field, 2³⁰ elements of GF(2¹²⁸)',
    'bits': 'Packed input, 2³⁷ Boolean coefficients',
    'other': 'Other input sizes',
    'context': 'Different statements, accumulation or partial workflows',
    'projected': 'Extrapolations from smaller inputs',
}
REMARK = {
    'direct': 'Original optimum of 2,048 columns, 463 queries. Shared strided WHT kernels.',
    'qa64': 'BLAKE3, t = 64, direct interleaving.',
    'quasar': 'BLAKE3, 256 QA rows, 492 QA and 249 BaseFold queries.',
    'spinfold-passive': 'K = 2²². OMP_WAIT_POLICY=PASSIVE.',
    'castor': 'Paired with Binary-QAFold.',
    'binary-qafold': 'Same top commitment as Castor. Per-level security target only.',
    'spin-imt': 'K = 2¹⁸. Passive waiting.',
    'spin-turbo': 'K = 2¹⁸. Passive waiting.',
    'tensor-binius': 'Component count excludes the Merkle cap.',
    'p3-whir': '100-bit target with 16 bits of query grinding.',
    'p3-fri': '94-bit target without grinding.',
    'flock': 'Reuses the folded vector in Open. Independent MLE oracle disabled.',
    'binary-hyperfold': 'Primal-dual profile, 2,001 queries. Native proof bytes.',
    'reedweave-ub': 'Univariate. Includes commitment.',
    'reedweave-jb': 'Univariate. Includes commitment.',
    'ligerito': 'Encoding check only.',
    'binius64': 'Trace proof. Includes commitment.',
    'facs-qa': 'Includes Decide. 95-bit sampling. Terminal witness excluded.',
    'facs-brakedown': 'Includes Decide. 95-bit sampling. Terminal witness excluded.',
    'tensorswitch-qa': 'Paths and terminal computations. Modeled size.',
    'tensorswitch-brakedown': 'Paths and terminal computations. Modeled size.',
    'bolt-xor': 'Commitment only.',
    'bolt32': 'Commitment only.',
    'lightning': 'Two contractions on a resident codeword. Modeled size.',
    'blaze': 'Prototype. Verification acceptance unchecked.',
    'bitz': 'Integer coefficients. Supplied evaluation.',
    'la-clear': 'Lattice assumptions. Logical count 2³⁷/162.',
    'la-bd': 'Lattice assumptions. Logical count 2³⁷/162.',
}
NAMES = {
    'spinfold-passive': 'SPINFold (K = 2²²)',
    'direct': 'Ligero-QA (2,048 columns)',
    'quasar': 'Quasar',
    'spin-turbo': 'SPIN-Brakedown Turbo (K = 2¹⁸)',
    'spin-imt': 'SPIN-Brakedown IMT (K = 2¹⁸)',
    'qa64': 'QAFold (t = 64)', 'binary-qafold': 'Binary-QAFold',
    'facs-qa': 'FACS-QA (+Decide)', 'facs-brakedown': 'FACS-Brakedown (+Decide)',
}
MEASURES = ['commit_s', 'open_s', 'prover_s', 'proof_mib', 'verify_ms']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def check_sources(root):
    # Keep each replay separate. Never write into a source evidence directory.
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for script,dest,files in [
            ('paper_results_ccs/reproduce.py','ccs',None),
            (ALIGNED+'report.py','packed',['trials.csv','summary.csv','processes.csv','RESULTS.md']),
            (COMMIT+'verify.py','commit',['summary.csv','trials.csv','processes.csv','RESULTS.md']),
            (QUASAR+'verify.py','quasar',['summary.csv','trials.csv','profiles.csv','processes.csv','pairs.csv','RESULTS.md'])]:
            out=scratch/dest
            subprocess.run([sys.executable,'-B',script,'--out',str(out)],cwd=root,env=env,check=True)
            expected=root/Path(script).parent
            if files is None:
                expected=expected/'generated'
                files=[x.name for x in expected.iterdir() if x.is_file()]
            require(set(files)=={p.name for p in out.iterdir()},dest+' inventory')
            for name in files:
                require((out/name).read_bytes()==(expected/name).read_bytes(),dest+'/'+name)
        for key in ['b3', 'ligero', 'owned']:
            for i in (1,2,3):
                raw=(root/'paper_results_ccs/data'/f'{key}-{i}.log').read_text()
                require('matrix shape: 524288 x 2048' in raw and 'queries: 463' in raw,key)
        folder = root / 'binary-qafold'
        hashes = dict(line.split('  ./', 1)[::-1] for line in
                      (folder / 'SHA256SUMS').read_text().splitlines())
        for name in ['summarize.py', 'results/server/m30.csv', 'results/server/m30.log',
                     'results/server/affinity.csv', 'results/server/summary.csv']:
            require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == hashes[name], name)
        subprocess.run([sys.executable, '-B', 'summarize.py', 'results/server/m30.csv',
                        '--out', str(scratch / 'paired.csv')], cwd=folder, env=env, check=True)
        require((scratch / 'paired.csv').read_bytes() ==
                (root / BQA / 'summary.csv').read_bytes(), 'Binary-QAFold pair replay')
        cpu = read(root / BQA / 'affinity.csv')
        require(cpu and all(x['affinity_ok'] == x['interleaved'] == '1' for x in cpu),
                'Binary-QAFold affinity or NUMA policy')


def check_timers(root):
    for n in (1, 2, 3):
        f = root / 'paper_results_ccs/data' / f'flock-{n}.log'
        record, = [json.loads(line.split(',', 1)[1]) for line in f.read_text().splitlines()
                   if line.startswith('FLOCK_PCS_METRICS_JSON,')]
        require(record['precomputed_s_hat_reused'] and
                not record['independent_bit_mle_oracle_checked'] and
                abs(record['commit_s'] + record['open_s'] - record['prover_s']) < 1e-6,
                'Flock timer changed')


def collect(root):
    check_timers(root)
    entries = []
    original = read(root / CCS)
    require(len(original) == 39 and len({r['scheme'] for r in original}) == 39,
            'Review the updated CCS source inventory.')
    for r in original:
        key = r['scheme']
        require(key not in HIGHLIGHT | {'spinfold'}, 'Duplicate six-trial configuration '+key)
        projected = r['status'] == 'projected'
        group = ('projected' if projected else
                 'M127' if r['group'] == 'm127' else
                 ('bits' if r['representation'] == 'bit' else 'B128')
                 if r['group'] == 'binary' else r['group'])
        entries.append(dict(
            group=group, id=key, scheme=NAMES.get(key, r['label']), input=r['representation'],
            log2_n=r['k'], input_gib=float(r['input_gib']), workers=int(r['workers']),
            trials=int(r['reps']), commit_s=r['commit_s'], open_s=r['open_s'],
            prover_s=r['prover_s'], proof_mib=r['proof_mib'],
            verify_ms=r['verifier_ms'], reported_bytes=r['proof_bytes'],
            min_s=r['lo_s'], max_s=r['hi_s'], status=r['status'],
            source='CCS archive' if r['origin'] == 'archive' else 'CCS',
            fit_log2_n=r['fit_k'], size_basis=r['size_basis'], scope=r['scope'],
            note=REMARK.get(key, ''), source_file=CCS))

    def insert(key, group, path, r, timer, size, n, low, high):
        bits = group == 'bits'
        entries.append(dict(
            group=group, id=key, scheme=NAMES.get(key, r['scheme']),
            input='bit' if bits else group, log2_n='37' if bits else '30', input_gib=16,
            workers=32, trials=int(n), commit_s=r['commit_s'], open_s=r['open_s'],
            prover_s=r['prover_s'],
            proof_mib=int(float(size)) / 2**20, verify_ms=timer, reported_bytes=int(float(size)),
            min_s=low, max_s=high, status='measured', source='binary pair' if group == 'B128'
            else 'quasar' if key in QUASAR_IDS else 'commit' if key in COMMIT_IDS else 'aligned', fit_log2_n='', size_basis='opening excluding initial commitment',
            scope='pcs', note=REMARK[key], source_file=path))

    fresh={row['id']:row for row in read(root/ALIGNED/'summary.csv') if row['version']=='optimized'}
    require(fresh.keys()==set(PACKED.values()),'Check the aligned configurations.')
    updated={row['id']:row for row in read(root/COMMIT/'summary.csv') if row['policy']=='hint'}
    require(set(updated)=={'current','shared'},'Check the input allocation controls.')
    quasar={row['id']:row for row in read(root/QUASAR/'summary.csv')}
    require(set(quasar)=={'quasar','qafold'}, 'Review the Quasar measurements.')
    for key, ident in QUASAR_IDS.items():
        rec=quasar[ident]
        require(rec['workers']=='32' and rec['n']=='6' and rec['group']=='M127',key)
        insert(key,'M127',QUASAR+'summary.csv',rec,rec['verify_ms'],rec['proof_bytes'],
               rec['n'],rec['min_s'],rec['max_s'])
    for ident, log_k in [('sf22','22'),('turbo18','18'),('imt18','18')]:
        require(fresh[ident]['log_k']==log_k, ident)
    for key,raw_id in {**COMMIT_IDS,**PACKED}.items():
        rec=updated[COMMIT_IDS[key]] if key in COMMIT_IDS else fresh[raw_id]
        source=COMMIT if key in COMMIT_IDS else ALIGNED
        require(rec['workers']=='32' and rec['n']=='6' and rec['group'] in ('bits','M127'),key)
        insert(key,rec['group'],source+'summary.csv',rec,rec['verify_ms'],rec['proof_bytes'],
               rec['n'],rec['min_s'],rec['max_s'])
    for r in read(root / BQA / 'summary.csv'):
        key = {'Castor': 'castor', 'Binary-QAFold': 'binary-qafold'}[r['scheme']]
        require((r['m'], r['r'], r['threads'], r['seed']) == ('30', '5', '32', '20261119'), key)
        require(int(r['full_bytes']) - int(r['opening_bytes']) ==
                int(r['commitment_bytes']) == 17952, key)
        insert(key, 'B128', BQA + 'summary.csv', r, r['verify_ms'], r['opening_bytes'],
               r['pairs'], r['prover_min_s'], r['prover_max_s'])

    require(len(entries) == len({r['id'] for r in entries}) == 47, 'Unexpected inventory')
    for e in entries:
        for name in MEASURES + ['min_s', 'max_s']:
            if e[name] != '':
                e[name] = float(e[name])
                require(math.isfinite(e[name]) and e[name] > 0, e['id'] + ' ' + name)
        if e['reported_bytes'] != '':
            require(math.isclose(float(e['reported_bytes']) / 2**20, e['proof_mib']), e['id'])
        if e['group'] in ('M127', 'B128', 'bits'):
            require(e['workers'] == 32 and e['input_gib'] == 16 and e['status'] == 'measured'
                    and e['scope'] == 'pcs' and e['trials'] in (3, 6), e['id'])
        if e['id'] in HIGHLIGHT:
            require(e['trials'] == 6 and e['min_s'] <= e['prover_s'] <= e['max_s'], e['id'])
        if e['status'] == 'projected':
            require(e['fit_log2_n'] and e['trials'] == 0, e['id'])
    def order(e):
        return (list(GROUPS).index(e['group']), e['id'] not in HIGHLIGHT,
                e['input'] if e['group'] in ('other', 'projected') else '',
                e['prover_s'] or math.inf)
    return sorted(entries, key=order)



def measurements(root, rows):
    """Independently audit all cells of the 22 full-size, equal-volume rows."""
    reference = read(root / 'paper_results_ccs/generated/trials.csv')
    paired = read(root / BQA / 'm30.csv')
    trials = []
    for e in rows:
        if e['group'] not in ('M127', 'B128', 'bits'):
            continue
        key = e['id']
        if e['source'] == 'quasar':
            path = QUASAR + 'trials.csv'
            data = [x for x in read(root/path) if x['id']==QUASAR_IDS[key] and x['warmup']=='0']
        elif e['source'] == 'commit':
            path = COMMIT + 'trials.csv'
            data = [x for x in read(root/path) if x['id']==COMMIT_IDS[key]
                    and x['policy']=='hint' and x['warmup']=='0']
        elif e['source'] == 'aligned':
            path = ALIGNED+'trials.csv'
            data = [x for x in read(root/path) if x['id']==PACKED[key] and x['warmup']=='0']
        elif e['source'] == 'binary pair':
            path = BQA + 'm30.csv'
            data = [x for x in paired if x['scheme'] == e['scheme'] and x['warmup'] == '0']
        else:
            path = 'paper_results_ccs/generated/trials.csv'
            data = [x for x in reference if x['scheme'] == key and x['k'] == e['log2_n']]
        part = []
        for x in data:
            commit, opening = float(x['commit_s']), float(x['open_s'])
            require(abs(float(x['prover_s']) - commit - opening) < 1e-6, key)
            byte_count = int(x.get('opening_bytes') or x['proof_bytes'])
            part.append(dict(id=key, scheme=e['scheme'], input=e['input'],
                             trial=int(x.get('trial') or x.get('pair') or x['rep']),
                             commit_s=commit, open_s=opening, prover_s=commit + opening,
                             proof_mib=byte_count / 2**20,
                             verify_ms=float(x.get('verify_ms') or x['verifier_ms']),
                             opening_bytes=byte_count, source_file=path))
        require(sorted(x['trial'] for x in part) == list(range(1, e['trials']+1)), key)
        for name in MEASURES:
            require(abs(median(x[name] for x in part) - e[name]) < 1e-6, key + ' ' + name)
        trials.extend(part)
    require(len(trials) == 90, 'Unexpected number of timed trials')
    return trials

def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.13g') if isinstance(v, float) else v
                         for k, v in row.items()})
    return stream.getvalue()


def number(r, key, tex=False):
    x = r[key]
    if x == '':
        return '---' if tex else '—'
    if r['status'] == 'projected':
        s = f'{x:.{max(0, 2-math.floor(math.log10(x)))}f}'
        return (r'\(\approx\)' if tex else '≈') + s
    return f'{x:.3f}'


def advantage(x, y):
    return 100 * (1 - x / y)

def markdown(rows):
    by = {r['id']: r for r in rows}
    quasar = by['quasar']
    q, l, spin, turbo, b, c = [by[k] for k in (
        'qa64', 'direct', 'spinfold-passive', 'spin-turbo', 'binary-qafold', 'castor')]
    lines = [
        '# Single-instance PCS comparison',
        '',
        'The main tables compare 22 measured configurations at 16 GiB on 32 physical '
        'cores of a dual-socket Xeon Gold 6342. Each group uses a different input '
        'representation. The other 25 entries appear separately below.',
        '',
        '[All 47 rows](comparison.csv) · [90 timed trials](trials.csv) · [Paper export](paper.py)',
        '',
        '## Main comparisons',
        '',
        f"- [Quasar and QAFold](../quasar_optimization/RESULTS.md) take {quasar['prover_s']:.3f} s "
        f"and {q['prover_s']:.3f} s, respectively, on the same M127 input.",
        f"- QAFold and Ligero-QA commit in {q['commit_s']:.3f} s and {l['commit_s']:.3f} s, respectively. "
        f"With Open included, QAFold takes {q['prover_s']:.3f} s and Ligero-QA takes {l['prover_s']:.3f} s. "
        f"QAFold uses {advantage(q['proof_mib'],l['proof_mib']):.1f}% fewer proof bytes.",
        f"- Binary-QAFold uses {advantage(b['prover_s'], c['prover_s']):.1f}% less prover time than "
        f"Castor in their paired experiment. Its opening is {b['proof_mib']/c['proof_mib']:.2f} times as large. "
        "Both use the same top commitment and evaluation point.",
        f"- The paper uses K = 2²² for SPINFold and K = 2¹⁸ for SPIN-Brakedown Turbo. "
        f"Their respective prover times are {spin['prover_s']:.3f} s and {turbo['prover_s']:.3f} s. "
        f"SPINFold reduces the opening by {advantage(spin['proof_mib'],turbo['proof_mib']):.1f}%. "
        "Both use the same 32 physical cores.",
        '',
        'Bold marks six-trial configurations. Pairing is specific to each study. '
        'See the [QAFold commitment study](../commit_optimization/RESULTS.md) and the '
        '[packed-input measurements](../aligned_baselines/RESULTS.md) for controls.',
        '',
        'P is the median of per-trial Commit + Open, excluding independent evaluation. '
        'A dash indicates an unavailable or inapplicable value. '
        'Opening size excludes the initial commitment. Setup is outside P.',
    ]
    for i, (key, title) in enumerate(GROUPS.items()):
        if i == 3:
            lines.extend([
                '', '## Additional measurements and projections', '',
                'These rows have different input sizes, claims, measurement boundaries or '
                'assumptions, or rely on extrapolation. They are outside the main comparison. '
                'An approximation sign marks every extrapolated metric. The fitting points '
                'are base-two exponents of the input length. The CPU column gives the worker budget.',
            ])
        lines.extend(['', '### ' + title, ''])
        if i < 3:
            lines.extend(['| Scheme | Trials | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |',
                          '|:--|--:|--:|--:|--:|--:|--:|'])
        else:
            lines.extend(['| Scheme | Input | GiB | CPU | Commit (s) | Open (s) | P (s) | Size (MiB) | Verify (ms) | Evidence |',
                          '|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|'])
        for r in (x for x in rows if x['group'] == key):
            name = r['scheme']
            values = [number(r, k) for k in MEASURES]
            if i < 3:
                if r['id'] in HIGHLIGHT:
                    name, values[2] = '**' + name + '**', '**' + values[2] + '**'
                cells = [name, str(r['trials']), *values]
            else:
                source = (r['fit_log2_n'].replace(' ', ', ') + ' → ' + f"{float(r['log2_n']):.4g}"
                          if r['status'] == 'projected' else r['source'] + f" ({r['trials']})")
                cells = [name, r['input'], str(round(r['input_gib'])), str(r['workers']),
                         *values, source]
            lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend([
        '', '## Notes and data sources', '',
        '- [Quasar and QAFold](../quasar_optimization/README.md) use BLAKE3. '
        'Quasar uses the original BaseFold encoder, batched Merkle hashing and parallel folding and sumcheck.',
        '- QAFold and [Ligero-QA](../commit_optimization/RESULTS.md) use the same strided WHT kernels, '
        'raw input allocation with huge page advice and six trials each. '
        'Ligero-QA uses 2,048 columns and 463 queries. Its release time is recorded in '
        '[trials.csv](../commit_optimization/trials.csv). QAFold uses t = 64.',
        '- [SPINFold and SPIN-Brakedown](../aligned_baselines/README.md) use passive OpenMP waiting, '
        'with K = 2²² and K = 2¹⁸, respectively.',
        '- [Binary-QAFold and Castor](../../binary-qafold/RESULTS.md) use six alternating pairs. '
        'Each reported opening excludes the 17,952-byte initial '
        'commitment. Binary-QAFold targets 100 bits at each level. End-to-end soundness of the '
        'new recursion is not established.',
        '- [CCS baseline records](../../paper_results_ccs/generated/comparison.csv) supply all other '
        'entries. They come from separate runs. The table preserves native security configurations '
        'and verifier timing conventions. Boolean WHIR uses 16 bits of query grinding. FRI-Binius '
        'targets 94 bits. Binius TensorPCS excludes the Merkle cap. Binary HyperFold uses native '
        'component sizes. The [baseline audit](../../paper_results_ccs/BASELINES.md) gives the '
        'precise configurations.',
        '- Times exclude reusable setup and input generation. Commit and Open medians can sum '
        'to a different value from P. Independent claim evaluation is excluded throughout. '
        'Opening retains the row evaluations consumed by the proof. Flock reuses its folded vector '
        'and disables the independent evaluation oracle at this size. Reported sizes are '
        'in MiB, using 1 MiB = 1,048,576 bytes.',
        '- FACS includes Decide, uses 95-bit sampling and excludes the terminal witness. '
        'ReedWeave and Binius64 include the commitment. Ligerito checks encoding. Bolt times '
        'commitment alone. TensorSwitch and Lightning report modeled sizes. Blaze64 did not '
        'check verifier acceptance. LaBinius targets 2³⁷ / 162 symbols. Goldilocks and U64 use '
        '8 GiB at 2³⁰ entries. F192 uses 24 GiB.',
        '', '## Reproduction', '',
        'From the repository root, use Python 3.10+, Git and the '
        '[artifact dependencies](../../ARTIFACT.md). The check replays the CCS '
        'results and the paired benchmark datasets, then compares the generated files byte for byte.',
        '', '~~~sh', 'python3 -B artifact/pcs_comparison/build.py --check', '~~~', '',
        'Omit the check flag to regenerate these CSV files and this README.',
        '', '## Reproduce the paper tables and figure', '',
        'From the repository root, use a new output directory outside the checkout.',
        '', '~~~sh', 'python3 -B artifact/pcs_comparison/paper.py --out /tmp/switchfold-paper', '~~~', '',
        'This command first checks every source study. It then emits the LaTeX tables, '
        'numeric macros, Figure 2 and the CSV files used by the manuscript. '
        'The comparison uses the native message length of each protocol. '
        'The three-trial layout and generator controls remain separate from the '
        'current six-trial results. The figure requires Matplotlib and NumPy.',
    ])
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=HERE.parents[1])
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    check_sources(root)
    rows = collect(root)
    outputs = {'comparison.csv': csv_text(rows), 'trials.csv': csv_text(measurements(root, rows)),
               'README.md': markdown(rows)}
    for name, text in outputs.items():
        path = HERE / name
        if args.check:
            require(path.read_bytes() == text.encode(), 'Stale output ' + name)
        else:
            path.write_bytes(text.encode())
    print('Verified', len(rows), 'configurations and', len(outputs), 'output files.')


if __name__ == '__main__':
    main()
