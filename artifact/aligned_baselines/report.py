"""Rebuild the driver trees, validate full-size runs and render paired PCS costs."""
import argparse
import json
import csv
import datetime as dt
import io
import math
from pathlib import Path
import re
import statistics
import sys

import measure
import stage
from stage import read, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT/'paper_results_ccs'
NAMES = {'sf22':'SPINFold', 'turbo18':'SPIN-Brakedown Turbo', 'imt18':'SPIN-Brakedown IMT'}
MEDIANS = ['commit_s','open_s','prover_s','verify_ms','proof_bytes','proof_mib',
           'serialize_s','wire_ready_s','receive_ms','encode_s','leaves_s',
           'parents_s','hash_s','fold_s','auth_s','setup_s','claim_s','rss_gib']
CONFIG = ['id','scheme','group','version','log_k','input_log2','matrix_rows','matrix_columns',
          'first_code_symbols','first_leaf_payload_bytes','top_queries']


def configure(root):
    global ROOT,PAPER
    ROOT=root.resolve()
    PAPER=ROOT/'paper_results_ccs'
    sys.path.insert(0,str(PAPER))


def checked_sources(params,build,evidence,stored=True):
    import integrity
    integrity.sources()
    for key,h in params['drivers'].items():
        assert sha(HERE/key)==h,key
    for key,h in params['ccs'].items():
        assert sha(PAPER/key)==h,key
    assert sha(HERE/'spin_pcs.cpp')==integrity.receipt('aligned')
    assert build['spin']==params['spin'] and params['host']==build['host']
    assert build['seeds']==list(measure.SEEDS)
    assert build['cpus']==[*range(16),*range(24,40)] and build['limit_gib']==144
    assert set(build['binaries'])=={c[0] for *_,c,env in measure.schedule(params)}
    assert len(set(build['binaries'].values()))==2
    tools=read(evidence/'toolchains.json')
    assert tools['cpp']==build['compiler_cpp']
    assert set(tools['binaries'])==set(params['binaries'])=={'sp-fast','sf-opt'}
    for name,digest in build['binaries'].items():
        binary=tools['binaries'][Path(name).name]
        assert binary['sha256']==digest==params['binaries'][Path(name).name] and binary['comments']
    assert build['sources']['observe.py']==sha(PAPER/'observe.py')
    assert re.fullmatch('[0-9a-f]{64}',build['sources']['src/interleave'])
    if stored:
        assert build['spin']==read(PAPER/'data/spin-build.json')['libraries']
        assert build['compiler_cpp']==read(PAPER/'data/spinfold-build.json')['compiler']
        assert build['sources']['fast.json']==integrity.receipt('packed_build')
    else:
        assert build['flags']=='-O3 -march=native'
        for f in ('measure.py','build.sh','params.json','fast.json','src/interleave'):
            assert build['sources'][f]==sha(evidence.parent/f)
        assert read(evidence.parent/'fast.json')=={k:sha(p) for k,p in stage.inputs().items()}


def sf_result(log, seed):
    d = json.loads(log)
    assert d['trial'] == seed and d['accepted'] and d['variant'] == 'spinfold'
    assert d['listed_lengths'] and d['log_k'] == [22, 18, 14] and d['q'] == 2045
    assert d['log_bits'] == 37 and d['threads'] == d['encode_workers'] == 32
    assert d['encode_width_bits'] == 512 and d['encode_stripes'] == 64
    assert abs(d['with_claim_s'] - d['claim_s'] - d['prover_s']) < 1e-6
    assert abs(d['commit_s'] - d['encode_s'] - d['leaves_s'] - d['parents_s']) < 1e-6
    d.update(verifier_ms=d['verify_ms'], compress_s=d['P']['compress'],
             switch_sc_s=d['P']['switch_sc'], generator_s=d['P']['gen'], route_s=d['P']['route'])
    return d


def parse(key,seed,text,cmd,signature):
    import spin_runs, spinfold_audit
    claim,root,digest,n,total=signature
    row={}
    if key=='sf22':
        d=sf_result(text,seed)
        assert d['isa']=='avx512' and d['x4']==1 and d['pack_input_s']==0
        control=read(PAPER/f'data/spinfold-{seed}.log')
        assert all(control[x]==d[x] for x in spinfold_audit.OUTPUT)
        row.update(serialize_s=0.,receive_ms=d['verifier_ms'],auth_s=d['P']['auth'])
    else:
        assert key in ('imt18','turbo18')
        d=spin_runs.decode(text,cmd,32)
        assert d['wide512']==1 and d['backend']=='avx512'
        assert d['input_bytes']==16*(1<<30) and d['trial']==seed and d['log_k']==18
        assert d['gfni'] and 0<d['verifier_ms']<=d['receive_ms']
        row.update(serialize_s=d['serialize_s'],receive_ms=d['receive_ms'])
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


def collect(data,stored=True,partial=False):
    import audit
    params=read(HERE/'params.json' if stored else data.parent/'params.json')
    build=read(data/'build.json')
    checked_sources(params,build,data,stored)
    rows,processes,cache=[],[],{}
    expected={'build.json','toolchains.json','complete.txt'}
    end=None
    for i,seed,key,tag,cmd,env in measure.schedule(params):
        k=key
        path=data/(tag+'.log')
        if partial and not path.with_suffix('.host').is_file():
            break
        proc=audit.receipt(data,tag)
        meta=read(path.with_suffix('.json'))
        assert meta['argv']==cmd and meta['env']==env
        assert meta['limit_address_space_gib']==144 and meta['sample_interval_s']==.25
        assert meta['binary_sha256']==build['binaries'][cmd[0]]
        assert meta['max_mib_before']>=154*1024
        t=dt.datetime.fromisoformat(proc['started'])
        assert end is None or end <= t
        end=dt.datetime.fromisoformat(proc['ended'])
        load=read(path.with_suffix('.host'))
        assert 0<=load['siblings']<=32 and 0<=load['cpus']<=32
        proc.update(cpu_busy=load['cpus'],sibling_busy=load['siblings'])
        text=path.read_text()
        sig=measure.measurement_signature(key,text)
        measure.bind(cache,key,seed,sig)
        d=parse(key,seed,text,cmd,sig)
        d['rss_gib']=proc['peak_sampled_gib']
        record=dict(tag=tag,id=key,scheme=NAMES[k],group='bits',version='optimized',
                    log_k=int(k[-2:]),trial=i,seed=seed,warmup=int(i==0))
        length=1<<record['log_k']
        record.update(input_log2=37,matrix_rows=(1<<37)//length,matrix_columns=length,
                      first_code_symbols=2*length,first_leaf_payload_bytes=(1<<34)//length,
                      top_queries=2045)
        assert record['matrix_rows']*record['matrix_columns']==1<<37
        assert record['first_code_symbols']*record['first_leaf_payload_bytes']==32*(1<<30)
        record.update({m:d.get(m,'') for m in MEDIANS})
        record.update(claim=sig[0],root=sig[1],proof_hash=sig[2])
        rows.append(record)
        processes.append(proc)
        expected.update(tag+ext for ext in ['.log','.json','.cpu.csv','.host'])
    if not partial:
        assert len(rows)==21 and sum(r['warmup'] for r in rows)==3
        assert expected=={f.name for f in data.iterdir()}
        assert dt.datetime.fromisoformat((data/'complete.txt').read_text().strip())>=end
    return rows,processes


def summarize(rows):
    summary=[]
    for key in NAMES:
        take=[r for r in rows if r['id']==key and not r['warmup']]
        assert [r['trial'] for r in take]==list(range(1,7))
        record={s:take[0][s] for s in CONFIG}
        assert all(t[f]==record[f] for t in take for f in CONFIG)
        record.update(n=len(take),workers=32)
        for m in MEDIANS:
            values=[x[m] for x in take if x[m]!='']
            assert not values or len(values)==len(take)
            record[m]=statistics.median(values) if values else ''
        record['proof_bytes']=int(record['proof_bytes'])
        record.update(min_s=min(r['prover_s'] for r in take), max_s=max(r['prover_s'] for r in take))
        assert record['min_s']<=record['prover_s']<=record['max_s']
        assert record['proof_mib']==record['proof_bytes']/2**20
        summary.append(record)
    return summary


def csv_text(records):
    output=io.StringIO()
    writer=csv.DictWriter(output,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def reports(data,stored=True):
    rows,processes=collect(data,stored)
    summary=summarize(rows)
    return {'trials.csv':csv_text(rows),'summary.csv':csv_text(summary),
            'processes.csv':csv_text(processes),'RESULTS.md':render(summary)}


def render(summary):
    lines=['# SPINFold and SPIN-Brakedown','',
           'Each scheme commits to 2³⁷ bits on 32 workers. We use three seeds twice and '
           'report the median of six runs after one warmup. P is Commit + Open per trial.','',
           '| Scheme | log₂ K | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |',
           '|:--|--:|--:|--:|--:|--:|--:|']
    for r in summary:
        cells=[r['scheme'],str(r['log_k'])]+[f'{r[k]:.3f}' for k in
               ('commit_s','open_s','prover_s','proof_mib','verify_ms')]
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'


def manifest_files():
    return sorted([p for p in HERE.iterdir() if p.is_file() and p.name!='SHA256SUMS'] +
                  [p for p in (HERE/'data').rglob('*') if p.is_file()])


def verify_manifest():
    expected={str(f.relative_to(HERE)):sha(f) for f in manifest_files() if not f.is_symlink()}
    pairs=[line.split('  ',1) for line in (HERE/'SHA256SUMS').read_text().splitlines()]
    assert len(expected)==len(pairs) and {name:h for h,name in pairs}==expected
    assert all(not f.is_symlink() for f in manifest_files())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=HERE/'data')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not __debug__:
        ap.error('Use Python with assertions enabled.')
    configure(ROOT)
    stored=args.data.resolve()==(HERE/'data').resolve()
    if stored:
        verify_manifest()
    elif not args.out:
        ap.error('Use --out with separate measurements.')
    results=reports(args.data.resolve(),stored)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
    for name,s in results.items():
        if args.out:
            (args.out/name).write_bytes(s.encode())
        else:
            assert (HERE/name).read_bytes()==s.encode(),name
    print('Validated three warmups and 18 timed trials on 32 workers.')


if __name__=='__main__':
    main()
