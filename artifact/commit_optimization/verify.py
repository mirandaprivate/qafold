"""Audit the benchmark receipts and derive all tables from the raw logs."""
import argparse
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile

import drivers
from drivers import HERE, ROOT, ALIGNED, PROJECTS, read, sha
import audit
import metrics
import measure
from run import schedule

TITLES = {'current':'QAFold, retained columns', 'shared':'Ligero-QA, shared WHT'}
POLICIES = ('hint',)


def check_delivery():
    rows = (HERE/'SHA256SUMS').read_text().splitlines()
    names = {line.split('  ',1)[1] for line in rows}
    assert len(names)==len(rows)
    expected = {f.relative_to(HERE).as_posix() for f in HERE.rglob('*')
                if f.is_file() and f.name!='SHA256SUMS' and
                not set(f.relative_to(HERE).parts).intersection(('target','__pycache__'))}
    assert names == expected, sorted(names ^ expected)[:8]
    for line in rows:
        h, name = line.split('  ',1)
        assert sha(HERE/name)==h, name


def qa_result(log):
    audit.check_schedule(log)
    row = metrics.parse('qa64', 30, 32, log)
    assert 'witness_mode=random' in log
    root, = re.findall(r'commit_completed .* root=([0-9a-f]{64})', log)
    row.update(commitment=root, verifier_ms=1000 * row['verify_s'])
    return row


def one(pattern,text):
    values=re.findall(pattern,text,re.M)
    if len(values)!=1:
        raise ValueError('Expected one '+pattern)
    return values[0]


def parse(key,seed,text,cmd,signature):
    import metrics
    k=key
    claim,root,digest,n,total=signature
    row={}
    if k=='qa64':
        d=qa_result(text)
        size,extra,decode=one(r'^proof_wire bytes=(\d+) kib=\S+ serialize=([\d.]+)s parse=([\d.]+)s',text)
        assert int(size)==n==d['proof_bytes']
        row.update(serialize_s=float(extra), receive_ms=d['verifier_ms']+float(decode)*1000)
        assert signature[:4] == measure.measurement_signature(key,(ROOT/'artifact/quasar_optimization/data/qafold-1.log').read_text())[:4]
    elif k=='lg19':
        d=metrics.parse('ligero',30,32,text)
        d['verifier_ms']=1000*d['verify_s']
        q,delta=463,'0.417478261594'
        height=1<<19
        assert one(r'^matrix shape: (.*)$',text)==f'{height} x {2**30//height}'
        assert int(one(r'^QA codeword rows: (\d+)$',text))==2*height
        assert one(r'^QA relative distance: (.*)$',text)==delta
        assert int(one(r'^queries: (\d+)$',text))==q
        csv_fields=one(r'^LIGERO_QA_CSV,(.+)$',text).split(',')
        assert csv_fields[7:12]==[delta,str(q),str(height),'2048',str(2*height)]
        assert one(r'^actual_rayon_workers=(\d+)$',text)=='32'
        assert n==d['proof_bytes']==23941728
        # A path has 20 length-prefixed digests, an index and one
        # vector prefix. Each queried row has another length prefix.
        height_in_hashes=(2*height).bit_length()-1
        assert n==16*(height+q*2048)+24+q*(height_in_hashes*(32+8)+3*8)
        row['claim_s']=float(one(r'^claim_prepare_s=([\d.]+)',text))
        row['serialize_s']=float(one(r'^aligned_kernel=avx512ifma panel=64 serialize_s=([\d.]+) verified=true reference_verified=true$',text))
        assert ('negative_checks=5' in text)==(seed==0)
        assert signature[:4]==measure.measurement_signature(key,(ROOT/'paper_results_ccs/data/owned-1.log').read_text())[:4]
    else:
        raise ValueError('Unknown configuration '+k)
    assert d['accepted'] and n==d['proof_bytes']
    assert abs(d['commit_s']+d['open_s']-total)<1e-6
    for name in ('commit_s','open_s','verifier_ms'):
        assert 0 < d[name] < 1e6
    row.update(commit_s=d['commit_s'], open_s=d['open_s'], prover_s=d['commit_s']+d['open_s'],
               verify_ms=d['verifier_ms'], proof_bytes=n, proof_mib=n/(1<<20))
    for name in ('encode_s','leaves_s','parents_s','auth_s','fold_s','setup_s','claim_s'):
        if name in d:
            row[name]=d[name]
    if 'leaves_s' in row:
        row['hash_s']=row['leaves_s']+row['parents_s']
    if 'serialize_s' in row:
        assert row['serialize_s']>=0
        row['wire_ready_s']=row['prover_s']+row['serialize_s']
    assert all(math.isfinite(x) and x>=0 for x in row.values())
    return row


def audit_data(data, stored=True):
    info = read(data/'build.json')
    assert info['flags']=='-C target-cpu=native' and info['limit_gib']==144
    assert info['cpus']==[*range(16),*range(24,40)]
    assert set(info['binaries'])==set(PROJECTS) and len(set(info['binaries'].values()))==len(PROJECTS)
    assert info['sources']==sha(data/'sources.json')
    params = read(HERE/'params.json')
    if stored:
        assert info['host']==params['host']
        assert info['rustc']==read(ROOT/'artifact/quasar_optimization/data/build.json')['rustc']
    with tempfile.TemporaryDirectory(prefix='commit-check-') as t:
        stage=drivers.stage(Path(t))
        recorded=read(data/'sources.json')
        if stored:
            assert recorded['projects']=={k:drivers.integrity.receipt(k) for k in PROJECTS}
            assert all(recorded['drivers'][k]==stage['drivers'][k] for k in ('observe.py','interleave.c'))
        else:
            assert stage==recorded
    trials, processes, cache = [], [], {}
    expected = {'complete.txt','sources.json','build.json'}
    end = None
    for i, key, name, policy, label, argv, env in schedule(params):
        stem = data/label
        expected.update(label+s for s in ['.log','.cpu.csv','.json','.host'])
        proc = audit.receipt(data,label)
        meta = read(stem.with_suffix('.json'))
        assert meta['argv']==argv and meta['env']==env
        assert meta['limit_address_space_gib']==144 and meta['sample_interval_s']==.25
        assert meta['binary_sha256']==info['binaries'][name]
        assert meta['max_mib_before'] >= 154*1024
        assert end is None or datetime.fromisoformat(proc['started'])>=end
        end = datetime.fromisoformat(proc['ended'])
        load = read(stem.with_suffix('.host'))
        assert 0<=load['cpus']<=32 and 0<=load['siblings']<=32
        proc.update(cpu_busy=load['cpus'], sibling_busy=load['siblings'])
        processes.append(proc)
        s = stem.with_suffix('.log').read_text()
        sig = measure.measurement_signature(key,s)
        measure.bind(cache,key,0,sig)
        values = parse(key,i,s,argv,sig)
        assert all(math.isfinite(t) and t>0 for t in
                   (values['commit_s'],values['open_s'],values['prover_s'],values['verify_ms']))
        if key=='qa64':
            metrics = json.loads(one(r'^QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,(.+)$',s))
            assert metrics['field']=='Mersenne127' and metrics['query_security_bits']==100
            assert metrics['canonical_proofs_parsed_before_verification']
            assert not metrics['setup_witness_generation_serialization_parsing_in_prover_time']
            assert 'hash_suite=blake3' in s
            assert abs(float(one(r'^commit_completed time=([\d.]+)s root=\w+$',s))
                       - values['commit_s']) < 1e-6
        assert '[qa-encode-profile]' not in s and '[qa-open]' not in s
        qa = key=='qa64'
        if qa:
            assert sig[3] == 5007770
            point = one(r'^statement point=(\w+) value=\w+$', s)
            assert cache.setdefault('point', point)==point
            assert 'setup, witness generation, proof serialization, and proof parsing are reported separately' in s
        release = 0 if qa else float(one(r'^state_release_s=([\d.]+)$',s))
        assert math.isfinite(release) and release>=0
        # Keep preparation times separate. Ligero logs claim computation,
        # while the QAFold driver logs generation of the raw input and point.
        setup = values['setup_s']
        generation = float(one(r'^witness_and_point_generated time=([\d.]+)s$',s)) if qa else ''
        assert math.isfinite(setup) and setup>0
        assert math.isfinite(generation if qa else values['claim_s'])
        trials.append(dict(tag=label,trial=i,warmup=int(i==0),id=name,scheme=TITLES[name],policy=policy,
                           workers=32,rows=2**(24 if qa else 19),columns=64 if qa else 2048,
                           queries=488 if qa else 463, commit_s=values['commit_s'],
                           open_s=values['open_s'],prover_s=values['prover_s'],
                           additional_release_s=release,with_release_s=values['prover_s']+release,
                           proof_bytes=sig[3],proof_mib=sig[3]/2**20,verify_ms=values['verify_ms'],
                           serialize_s=values['serialize_s'], peak_gib=proc['peak_sampled_gib'],
                           setup_s=setup, witness_and_point_s=generation, standalone_claim_s=values.get('claim_s',''),
                           claim=sig[0],root=sig[1],proof_blake3=sig[2]))
    assert datetime.fromisoformat((data/'complete.txt').read_text().strip())>=end
    assert {f.name for f in data.iterdir()} == expected
    assert len(trials)==len(processes)==14
    return trials,processes


def summarize(trials):
    out=[]
    for policy in POLICIES:
        for name in PROJECTS:
            group=[t for t in trials if t['policy']==policy and t['id']==name and not t['warmup']]
            assert [t['trial'] for t in group]==[1,2,3,4,5,6]
            m={k:median(t[k] for t in group) for k in ('commit_s','open_s','prover_s','additional_release_s',
                'with_release_s','verify_ms','serialize_s','peak_gib','setup_s')}
            for field in ('witness_and_point_s', 'standalone_claim_s'):
                m[field] = median(t[field] for t in group) if group[0][field] != '' else ''
            reference = [t for t in trials if t['policy']==policy and t['id']=='shared' and not t['warmup']]
            m['commit_wins_vs_shared']=sum(t['commit_s']<ref['commit_s'] for t,ref in zip(group,reference))
            row={k:group[0][k] for k in ('id','scheme','policy','workers','rows','columns','queries','proof_bytes','proof_mib')}
            assert all(t[k]==v for k,v in row.items() for t in group)
            out.append(dict(row,n=len(group),group='M127',**m,
                       min_s=min(t['prover_s'] for t in group),max_s=max(t['prover_s'] for t in group),
                       min_commit_s=min(t['commit_s'] for t in group),max_commit_s=max(t['commit_s'] for t in group)))
    return out


def csv_text(rows):
    target=io.StringIO()
    writer=csv.DictWriter(target,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return target.getvalue()


def render(summary):
    lines=['# Shared WHT kernels','',
           'Both configurations use 32 workers and the same input allocation policy. '
           'The paper uses the QAFold Commit median here for the paired check. '
           'Its main row comes from the [Quasar comparison](../quasar_optimization/RESULTS.md).','',
           '| Scheme | Columns | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |',
           '|:--|--:|--:|--:|--:|--:|--:|']
    for r in summary:
        cells=[r['scheme'],str(r['columns'])]+[f'{r[k]:.3f}' for k in
              ('commit_s','open_s','prover_s','proof_mib','verify_ms')]
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'


def reports(data, stored=True):
    trials,processes=audit_data(data,stored)
    summary=summarize(trials)
    return {'summary.csv':csv_text(summary),'trials.csv':csv_text(trials),
            'processes.csv':csv_text(processes),'RESULTS.md':render(summary)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if not __debug__:
        p.error('Enable Python assertions.')
    if args.data is not None and args.out is None:
        p.error('Use --out for an independent campaign.')
    if args.data is None:
        check_delivery()
    data=args.data or HERE/'data'
    output=reports(data,args.data is None)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        for name,s in output.items():
            (args.out/name).write_text(s)
    else:
        for name,s in output.items():
            assert (HERE/name).read_bytes()==s.encode(),name
    print('Verified two warmups and 12 timed trials for the shared WHT comparison.')


if __name__=='__main__':
    main()
