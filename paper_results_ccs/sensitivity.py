"""Summarize pre-existing controls without pooling them with primary trials."""
from pathlib import Path
import csv
import statistics as st
import audit,ledger
from audit import ROOT
from native import order

def formal_native(procs):
    tags={f'{name}-{i}' for name in order for i in range(1,4)}
    selected=[r for r in procs if r['tag'] in tags]
    assert len(selected)==len(tags)
    return selected

def low_activity(procs):
    return all(p.get('cpu_context_s',0)>=.8*p['wall_s'] and p['sibling_busy_cpus']<2
               for p in formal_native(procs))

def summarize(table,procs,out,primary=True):
    trial_log=[]
    processes=[]
    results=[]
    for folder in sorted((ROOT/'diagnostics').iterdir()):
        if not folder.is_dir() or folder.name in ('__pycache__','spinfold'):continue
        assert folder.name in ('analytic','native')
        profile=folder.name=='analytic'
        records,cpu,levels=audit.collect(folder,strict=False)
        names=['binary-hyperfold'] if profile else order
        assert {d['scheme'] for d in records}==set(names)
        assert len(cpu)==(1 if profile else 4*len(names))
        if primary and not profile:
            # This rule uses the clock and host counters only. Never select individual timings.
            a,b=formal_native(procs),formal_native(cpu)
            main_first=max(p['ended'] for p in a)<min(p['started'] for p in b)
            assert main_first or max(p['ended'] for p in b)<min(p['started'] for p in a)
            with (out/'trials.csv').open(newline='') as f:
                main_rows=[r for r in csv.DictReader(f) if r['scheme'] in order]
            assert len(main_rows)==len(records)==3*len(order)
            def key(r):
                return tuple(str(r.get(k,'')) for k in
                             ('tag','claim','cm_hash','proof_hash','proof_bytes'))
            assert sorted(map(key,records))==sorted(map(key,main_rows)), 'native output mismatch'
            if main_first:
                assert low_activity(a) or not low_activity(b)
            else:
                assert low_activity(a) and not low_activity(b)
        origin='analytic profile' if profile else 'separate native block'
        trial_log.extend(dict(block=origin,**d) for d in records)
        processes.extend(dict(block=origin,**p) for p in cpu)
        for n in names:
            group=[d for d in records if d['scheme']==n]
            assert sorted(r['rep'] for r in group)==[1,2,3]
            alt=audit.stats(group)
            selected=table[n]
            tags={r['tag'] for r in group}
            a=[p for p in cpu if p['tag'] in tags]
            b=[p for p in procs if p['tag'] in tags]
            assert len(a)==len(b)
            if primary:
                assert {p['exe_sha256'] for p in a}=={p['exe_sha256'] for p in b}
                assert not {p['started'] for p in a}&{p['started'] for p in b}
            if profile:
                assert {(t['distance_mode'],t['queries']) for t in group}=={('Analytic',1281)}
            else:
                assert alt['proof_bytes']==selected['proof_bytes']
            def other_core_use(processes):
                if any(p.get('cpu_context_s',0)<.8*p['wall_s'] for p in processes):return None
                return round(st.mean(p['sibling_busy_cpus'] for p in processes),3)
            results.append(dict(scheme=n,diagnostic=origin,diagnostic_trials=3,
                 diagnostic_s=alt['prover_s'],main_s=selected['prover_s'],
                 diagnostic_verify_ms=alt['verifier_ms'],main_verify_ms=selected['verifier_ms'],
                 diagnostic_proof_bytes=alt['proof_bytes'],main_proof_bytes=selected['proof_bytes'],
                 diagnostic_sibling_cpus=other_core_use(a),main_sibling_cpus=other_core_use(b),
                 main_block=('initial' if main_first else 'repeat') if primary and not profile else '',
                 delta_prover_pct=100*(alt['prover_s']/selected['prover_s']-1),
                 equal_output_records='yes' if primary and not profile else ''))
    audit.write_csv(out/'diagnostic-trials.csv',trial_log)
    audit.write_csv(out/'diagnostic-processes.csv',processes)
    audit.write_csv(out/'diagnostic-comparison.csv',results)
    return results
