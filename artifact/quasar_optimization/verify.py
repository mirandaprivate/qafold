"""Audit the paired BLAKE3 evidence and regenerate the Quasar comparison."""
import argparse
import csv
from datetime import datetime
import io
import math
from pathlib import Path
import re
from statistics import median
import tempfile

import stage_quasar
from stage_quasar import HERE, read, sha
import audit
import metrics
import run

NAMES = {'quasar':'Quasar', 'qafold':'QAFold, t = 64'}
REPORTS = ('summary.csv','trials.csv','profiles.csv','processes.csv','pairs.csv','RESULTS.md')
FIELDS = ('setup_s','setup_prover_s','commit_s','open_s','prover_s','proof_mib','verify_ms','peak_gib')


def check_delivery():
    inventory = {}
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ',1)
        assert name not in inventory and re.fullmatch(r'[0-9a-f]{64}', digest)
        inventory[name] = digest
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*')
              if p.is_file() and p.name!='SHA256SUMS'
              and not {'target','__pycache__'}.intersection(p.relative_to(HERE).parts)}
    assert set(inventory)==actual, sorted(set(inventory)^actual)
    for name, digest in inventory.items():
        assert not (HERE/name).is_symlink() and sha(HERE/name)==digest, name


def validate_wire(record):
    assert record['bytes'] == 10418280
    assert record['sha256'] == read(HERE/'data/wire.json')['sha256']
    assert re.fullmatch(r'[0-9a-f]{64}', record['sha256'])


def check_parallel(text):
    assert re.findall(r'^basefold_backend=(\w+)$', text, re.M) == ['standard_encoding']
    flags = re.findall(r'^basefold_merkle=.*$', text, re.M)
    assert flags == ['basefold_merkle=inline_batched basefold_rounds=parallel basefold_verify=standard']
    assert re.findall(r'^basefold_log_rate=.*$', text, re.M) == ['basefold_log_rate=1 precomputed=false']


def opening_profile(parts):
    """Exclude the fixed QA commitment in Setup. Charge four blocks and one virtual commitment."""
    stages = [(section, stage) for section, stage, _ in parts]
    assert [stage for section, stage in stages if section == 'bf_encode'] == [
        'reverse', 'interpolate', 'encode'] * 6
    assert [stage for section, stage in stages if section == 'bf_commit'] == ['encode', 'merkle'] * 6
    assert [stage for section, stage in stages if section == 'bf_open'] == [
        'init', 'sumcheck', 'initial_layer', 'fold_layers']
    start = stages.index(('opening', 'project'))
    blocks = stages.index(('opening', 'blocks'))
    virtual = stages.index(('batch', 'commit'))
    assert 0 < start < blocks < virtual < stages.index(('batch', 'basefold_open'))
    for phase in ('encode', 'merkle'):
        key = ('bf_commit', phase)
        assert [interval.count(key) for interval in
                (stages[:start], stages[start:blocks], stages[blocks:virtual])] == [1,4,1]
    return {stage: sum(float(sec) for sec_name, op, sec in parts[start:]
                       if (sec_name, op) == (section, stage))
            for section, stage in (('bf_commit','encode'), ('bf_commit','merkle'), ('bf_open','fold_layers'))}


def samples(data, stored):
    info=read(data/'build.json')
    manifest=read(data/'sources.json')
    params=read(data/'params.json')
    assert sha(data/'sources.json')==info['sources']
    assert sha(data/'params.json')==manifest['drivers']['params.json']
    with tempfile.TemporaryDirectory(prefix='quasar-replay-') as t:
        inputs = stage_quasar.materialize(Path(t))
        if stored:
            assert manifest['projects']=={'native':stage_quasar.integrity.receipt('benchmark')}
            assert all(inputs['drivers'][k]==manifest['drivers'][k]
                       for k in ('params.json','observe.py','interleave.c'))
        else:
            assert inputs == manifest
    assert info['flags']=='-C target-cpu=native' and info['limit_gib']==144
    assert info['cpus']==[*range(16),*range(24,40)]
    assert set(info['binaries'])==set(NAMES)
    assert len(set(info['binaries'].values()))==len(NAMES)
    if stored:
        assert 'Xeon(R) Gold 6342' in info['host']
    validate_wire(read(data/'wire.json'))
    assert params == read(HERE/'data/params.json')
    assert params['quasar']['QUASAR_FAST_PROVER']=='0'
    qa_log=(HERE/'data/qafold-1.log').read_text()
    qa_signature=run.signature('qafold',qa_log)
    quasar_signature=run.signature('quasar',(HERE/'data/quasar-1.log').read_text())
    qa_point,=re.findall(r'^statement point=(\w+) value=\w+$',qa_log,re.M)
    expected={'build.json','sources.json','params.json','complete.txt','wire.json'}
    procs, trials, details = [], [], []
    proofs={'qafold':qa_signature[:4], 'quasar':quasar_signature[:4]}
    ended=None
    for trial, key, tag, argv, env in run.schedule(params):
        expected.update(tag+ext for ext in ('.cpu.csv','.json','.log','.host'))
        proc=audit.receipt(data,tag)
        meta=read(data/(tag+'.json'))
        assert meta['env']==env and meta['argv']==argv
        assert meta['binary_sha256']==info['binaries'][Path(argv[0]).name]
        assert meta['limit_address_space_gib']==144 and meta['sample_interval_s']==.25
        assert meta['max_mib_before']>=154*1024 and env['OMP_WAIT_POLICY']=='PASSIVE'
        assert ended is None or datetime.fromisoformat(proc['started'])>=ended
        ended=datetime.fromisoformat(proc['ended'])
        host=read(data/(tag+'.host'))
        assert 0<=host['cpus']<=32 and 0<=host['siblings']<=32
        procs.append(dict(**proc,core_load=host['cpus'],sibling_load=host['siblings']))
        text=(data/(tag+'.log')).read_text()
        qa=key=='qafold'
        if not qa:
            check_parallel(text)
        signature=run.signature(key,text)
        claim,root,digest,n,total=signature
        assert claim==qa_signature[0]
        assert proofs[key] == signature[:4]
        raw=metrics.parse('qa64' if qa else 'quasar',30,32,text)
        assert raw['accepted'] and n==raw['proof_bytes']
        assert abs(raw['prover_s']-total)<1e-7
        assert abs(total-raw['commit_s']-raw['open_s'])<1e-7
        assert all(math.isfinite(raw[f]) and raw[f]>0 for f in ('prover_s','commit_s','open_s','setup_s','verify_s'))
        if qa:
            assert n==5007770
            pt,=re.findall(r'^statement point=(\w+) value=\w+$',text,re.M)
            assert pt==qa_point
            assert 'RAYON_NUM_THREADS=32 rayon_workers=32' in text
            assert 'verifier_warmups=0 verifier_samples=1 verifier_batch_size=1' in text
        else:
            assert env['QUASAR_FAST_PROVER']=='0' and 'precomputed=false' in text
            assert n==10418280 and 'commitment size: 40 bytes' in text
            rejected='reject_claim=true reject_column=true reject_batch=true reject_fold=true restored=true'
            assert (rejected in text)==(trial==0)
            parts=re.findall(r'^\[quasar\] section=(\w+) stage=(\w+) seconds=([\d.]+)$',text,re.M)
            assert bool(parts)==(trial==0)
            for position,(section,stage,seconds) in enumerate(parts):
                assert math.isfinite(float(seconds)) and float(seconds)>=0
                details.append(dict(id=key,order=position,section=section,stage=stage,seconds=seconds))
            if trial==0:
                opening_profile(parts)
                assert sum(section=='bf_commit' and stage=='merkle' for section,stage,_ in parts)==6
                assert any(section=='opening' and stage=='batch' for section,stage,_ in parts)
        trials.append(dict(id=key,scheme=NAMES[key],trial=trial,warmup=int(trial==0),
                           setup_s=raw['setup_s'],setup_prover_s=raw['setup_s']+total,
                           commit_s=raw['commit_s'],open_s=raw['open_s'],
                           prover_s=total,proof_bytes=n,proof_mib=n/2**20,verify_ms=1000*raw['verify_s'],
                           peak_gib=meta['sampled_peak_kib']/2**20,workers=32,claim=claim,
                           root=root,proof_blake3=digest,log='data/'+tag+'.log'))
    assert expected=={f.name for f in data.iterdir()}, 'Unexpected or incomplete record set'
    assert datetime.fromisoformat((data/'complete.txt').read_text().strip())>=ended
    return trials, details, procs, info['host']


def summarize(trials):
    rows=[]
    for key,name in NAMES.items():
        group=[r for r in trials if r['id']==key and not r['warmup']]
        assert sorted(r['trial'] for r in group)==list(range(1,7))
        proof_bytes,={r['proof_bytes'] for r in group}
        totals=[r['prover_s'] for r in group]
        rows.append(dict(id=key,scheme=name,group='M127',workers=32,n=len(group),
                         **{field:median(r[field] for r in group) for field in FIELDS},
                         proof_bytes=proof_bytes,min_s=min(totals),max_s=max(totals)))
    pairs=[]
    for trial in range(1,7):
        t={r['id']:r['prover_s'] for r in trials if r['trial']==trial}
        assert set(t)==set(NAMES)
        pairs.append(dict(trial=trial,quasar_s=t['quasar'],qafold_s=t['qafold'],
                          quasar_minus_qafold_s=t['quasar']-t['qafold']))
    return rows,pairs


def csv_text(rows):
    output=io.StringIO()
    writer=csv.DictWriter(output, fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.12g') if isinstance(v,float) else v for k,v in row.items()})
    return output.getvalue()


def reports(data, stored):
    trials, details, procs, host = samples(data,stored)
    rows,pairs = summarize(trials)
    text = [
        '# Quasar and QAFold at N = 2³⁰', '',
        f'Mersenne-127, 16 GiB, 32 physical cores on {host}. Both implementations use BLAKE3.', '',
        '| Implementation | Setup (s) | Commit (s) | Open (s) | Prover (s) | Opening (MiB) | Verify (ms) |',
        '|:--|--:|--:|--:|--:|--:|--:|',
    ]
    for row in rows:
        values = [f'{row[f]:.3f}' for f in ('setup_s','commit_s','open_s','prover_s','proof_mib','verify_ms')]
        text.append('| ' + ' | '.join([row['scheme'], *values]) + ' |')
    text.extend(['',
        'Each entry is the median of six trials after one warmup. Prover time sums Commit and Open within each trial. '
        'Setup and standalone evaluation are timed separately. Opening size excludes the commitment.', '',
        '[Method](README.md) · [Trials](trials.csv) · [Paired times](pairs.csv) · [Summary](summary.csv) · '
        '[Warmup profile](profiles.csv) · [Processes](processes.csv) · [Logs](data/)', ''])
    return {'summary.csv':csv_text(rows),'trials.csv':csv_text(trials),
            'profiles.csv':csv_text(details),'processes.csv':csv_text(procs),
            'pairs.csv':csv_text(pairs),'RESULTS.md':'\n'.join(text)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if not __debug__:
        parser.error('Enable Python assertions.')
    args.data=args.data or HERE/'data'
    stored=args.data.resolve()==(HERE/'data').resolve()
    if stored:
        check_delivery()
    elif not args.out:
        parser.error('Use --out for a new experiment.')
    files=reports(args.data,stored)
    assert set(files)==set(REPORTS)
    if args.out:
        output=args.out.resolve()
        if output.is_relative_to(stage_quasar.ROOT) or output.is_relative_to(args.data.resolve()):
            parser.error('Use a new output directory outside the repository and the evidence.')
        output.mkdir(parents=True,exist_ok=True)
        for name,text in files.items():
            (output/name).write_text(text,encoding='utf-8')
        print('Wrote', output)
    else:
        for name,text in files.items():
            assert (HERE/name).read_bytes()==text.encode(), name
        print(files['RESULTS.md'].strip())


if __name__=='__main__':
    main()
