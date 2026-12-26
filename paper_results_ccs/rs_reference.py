"""Extract the authors' selected rows from unmodified upstream records."""
import csv, hashlib, json, statistics, sys
from pathlib import Path
from audit import write_csv, ROOT
path=ROOT/'published'/'goldilocks.csv'
def select(source):
    result=[]
    for name,src in [('sift',source/'sift'),('reedweave',source/'ReedWeave')]:
        if name=='sift':
            f=src/'results/cap128/summary.json'
            r=json.loads(f.read_text())
            for d in r['records']:
                if d['d']!=30:continue
                assert d['prover_threads']==32 and d['reps']==3 and d['r0_den'] in [2,4]
                for i in range(3):
                    result.append(dict(scheme=name+'-'+str(d['r0_den']),rep=i+1,
                        commit_ms=d['raw_commit_ms'][i],open_ms=d['raw_open_ms'][i],
                        prover_ms=d['raw_prover_total_ms'][i],verifier_ms=d['raw_verify_1t_ms'][i],
                        total_kib=d['raw_total_bytes'][i]/1024,seed=d['raw_seeds'][i],
                        source=str(f.relative_to(src)),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        else:
            for variant in ('ub','jb'):
                f=src/f'results/ReedWeave_{variant.upper()}/goldilocks.csv'
                data=[d for d in csv.DictReader(f.read_text().splitlines(keepends=True)) if d['log_d']=='30' and d['blowup']=='4' and d['threads']=='32']
                assert data
                for i,d in enumerate(data,1):
                    c,o=map(float,[d['commit_time_ms'],d['open_time_ms']])
                    result.append(dict(scheme=name+'-'+variant,rep=i,commit_ms=c,open_ms=o,prover_ms=round(c+o,3),
                       verifier_ms=float(d['verify_time_ms']),total_kib=d['proof_size_KiB'],seed='',
                       source=str(f.relative_to(src)),source_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    write_csv(path,result)

def reference():
    rows=list(csv.DictReader(path.read_text().splitlines(keepends=True)))
    result={}
    for tag in dict.fromkeys(r['scheme'] for r in rows):
        trials=[r for r in rows if r['scheme']==tag]
        assert len(trials) in (3,5)
        assert all(abs(float(t['commit_ms'])+float(t['open_ms'])-float(t['prover_ms']))<.002 for t in trials)
        result[tag]={k:statistics.median(float(t[k]) for t in trials) for k in
            ['commit_ms','open_ms','prover_ms','total_kib','verifier_ms']}
    assert len(result)==4
    return result
if __name__=='__main__':
    if len(sys.argv)>1:select(Path(sys.argv[1]))
    for tag,row in reference().items():print(tag,round(row['prover_ms']/1000,3),round(row['total_kib'],3))
