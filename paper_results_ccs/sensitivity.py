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
    assert len(selected)==len(tags)==24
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
            assert len(main_rows)==len(records)==24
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

def paragraph(results):
    out=['## Configuration and workload checks','',
        'The main sample and the separate checks below are disjoint. The latter use the original machine. They remain fixed when replaying measurements from a different machine. Each time is a median of three trials.','',
        '| Scheme | Separate check | Check P (s) | Main P (s) | Check opening (MiB) | Main opening (MiB) | Check V (ms) | Main V (ms) |',
        '|:--|:--|--:|--:|--:|--:|--:|--:|']
    for r in results:
        f=lambda k:f"{r[k]:.2f}"
        out.append('| '+' | '.join([ledger.NAMES[r['scheme']],r['diagnostic'],f('diagnostic_s'),f('main_s'),
                          '%.3f'%(r['diagnostic_proof_bytes']/2**20),'%.3f'%(r['main_proof_bytes']/2**20),
                          f('diagnostic_verify_ms'),f('main_verify_ms')])+' |')
    out+=['','The Binary HyperFold command defaults to the analytic distance mode with 1,281 queries. The authors’ configuration uses primal-dual with 2,001 queries. We keep the analytic timing separate. Both have the same input length, field, arity and inverse rate.']
    if len(results)>1:
        out+=['','We repeat the eight local drivers as a block, with a full warmup and three passes in each block. The original comparison uses the first block unless only the repeat satisfies the low-activity rule. That rule requires host samples covering at least 80% of each of the 24 measured processes and fewer than two busy sibling CPUs on average in every process. The rule uses no prover times. We never mix blocks or select the faster trial. Shared caches, memory traffic and other host conditions can also affect timing.']
    primary_blocks={r['main_block'] for r in results if r.get('main_block')}
    if primary_blocks:
        assert len(primary_blocks)==1
        selected=primary_blocks.pop()
        qa,=[r for r in results if r['scheme']=='qa64']
        out+=['', f"The {selected} block supplies the paper results. All 24 paired records agree on the evaluation claim, proof digest and length, as well as the commitment digest where available. QAFold has a median of {qa['main_s']:.2f} s in the selected block and {qa['diagnostic_s']:.2f} s in the other block. The difference describes run-to-run variation on a shared machine."]
    out+=['','See [diagnostic-comparison.csv](diagnostic-comparison.csv), [diagnostic-trials.csv](diagnostic-trials.csv) and [diagnostic-processes.csv](diagnostic-processes.csv) for the separate records.','']
    return '\n'.join(out)
