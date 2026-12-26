"""Endpoint extrapolations are descriptive cost scenarios, never trial records."""
from math import log2,isfinite
import statistics as st
import audit
GUST=audit.GUST
# Largest supported exponent here means the largest retained measurement,
# not a software limit, except for the finite upstream parameter suites.
TARGET={'bitz':37,'brakingbase':30,'zeromorph_fri':30,'deepfold':30,'blaze':31,
        **{s:30 for s in GUST},
        'la-clear':37-log2(162),'la-bd':37-log2(162)}
def predict(series,dst,metric,lattice=False):
    # Use at most the last three medians. For an equally spaced triplet the
    # endpoint slope on a log-time vs k plot equals the least-squares slope.
    keys=sorted(series)[-3:]
    a,b=keys[0],keys[-1]
    assert 0<a<b<dst
    def x(k):
        if metric=='prover_s' or lattice:return k
        return log2(k)
    v,w=series[a][metric],series[b][metric]
    assert min(v,w)>0
    slope=log2(w/v)/(x(b)-x(a))
    estimate=w*2**(slope*(x(dst)-x(b)))
    assert isfinite(estimate) and estimate>0
    return estimate,slope

def project(records,strict=True):
    projected={}
    audit_rows=[]
    for scheme,dst in TARGET.items():
        group=[r for r in records if r['scheme']==scheme]
        grid=sorted(set(r['k'] for r in group))
        if len(grid)<3 and not strict:continue
        assert len(grid)>=3 and grid[-3:]==[grid[-1]-4,grid[-1]-2,grid[-1]],scheme
        lattice=scheme.startswith('la-')
        series={k:audit.stats([r for r in group if r['k']==k]) for k in grid}
        high=grid[-1]
        last=series[high]
        if not strict and any(x['reps']<3 for k,x in series.items() if not lattice and (scheme,k)!=('deepfold',28)):continue
        assert all(series[k]['reps']==(1 if (scheme=='deepfold' and k==28) or lattice else 3) for k in grid)
        target=dict(scheme=scheme,k=dst,status='projected',max_measured_k=high,
                    factor=2**(dst-high),reps=0,workers=group[0]['workers'])
        for metric in ['prover_s','proof_bytes','verifier_ms']:
            if scheme=='blaze' and metric=='verifier_ms':continue
            est,slope=predict(series,dst,metric,lattice)
            val,_=predict({k:series[k] for k in grid[-3:-1]},high,metric,lattice)
            frac=(val/last[metric]-1)*100
            target[metric]=est
            # Alternative trend is descriptive sensitivity, not an uncertainty interval.
            f=target['factor']
            alt=last[metric]*(f if metric=='prover_s' else (f**0.5 if lattice else (dst/high)**2))
            audit_rows.append(dict(scheme=scheme,metric=metric,workers=group[0]['workers'],
                measured_k=' '.join(map(str,grid)),fit_k=' '.join(map(str,grid[-3:])),
                fit_values=' '.join(str(series[k][metric]) for k in grid[-3:]),
                measured_last=last[metric],measured_last_k=high,measured_last_trials=last['reps'],
                holdout_prediction=val,holdout_relative_error_pct=frac,holdout_abs_pct=abs(frac),
                abscissa='k' if lattice or metric=='prover_s' else 'log2(k)',slope=slope,
                target_k=dst,input_multiplier=f,estimate=est,alternative_estimate=alt))
        # No stage medians are made up for target sizes that were never run.
        projected[scheme]=target
    return projected,audit_rows

if __name__=='__main__':
    est,details=project(audit.extract_archive.parse(),False)
    for row in details:
        print(row['scheme'],row['metric'],round(row['estimate'],3),round(row['holdout_relative_error_pct'],2))
