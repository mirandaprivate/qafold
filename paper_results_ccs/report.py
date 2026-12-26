"""Render the same comparison and notes for readers without a LaTeX installation."""
from pathlib import Path
import statistics as st
import csv, math
import ledger, render
from render import number as fmt

def md(table,diag,refs,procs,folder):
    q=table['qa64']
    direct=table['direct']
    est=[r for r in table.values() if r['status']=='projected']
    dated=[r for r in table.values() if r['origin']=='archive' and r['status']=='measured']
    fresh=[r for r in table.values() if r['origin']=='fresh' and r['status']=='measured']
    out=['# Single-instance costs at the target input sizes','',
         f"{len(fresh)} fresh target-size rows, {len(dated)} archived target-size rows and {len(est)} projections. The table includes component timers. Only complete openings with comparable claims support a speed comparison.",'',
         '| Implementation | Input | Workers | Commit (s) | Open (s) | Prover (s) | Proof (MiB) | Verify (ms) | Evidence |',
         '|:--|:--|--:|--:|--:|--:|--:|--:|:--|']
    for group,rows in ledger.SECTIONS.items():
        out.append('| **'+render.GROUPS[group]+'** |'+' |'*8)
        for key in rows:
            v=render.display(table[key],False)
            if key in ('binius64','reedweave-ub','reedweave-jb'):v[0]+='¹'
            if key in ('lightning','tensorswitch-brakedown','tensorswitch-qa','blaze'):v[0]+='²'
            if key in ('qa64','spinfold'):v[0]='**'+v[0]+'**'
            out.append('| '+' | '.join(v)+' |')
    out+=['',
     '**Notes.** Each measured column is the median of three trials unless marked (1). Where the API separates phases, we add Commit and Open within each trial before taking the median. Reusable setup and any separately supplied evaluation are excluded. The medians of two columns need not sum to the median of their total. A dash means unavailable or outside the timer. A run is fresh. An archive entry comes from an earlier experiment on this host.',
     '',
     '- **Equal input volume.** 2³⁰ M127 elements of 16 bytes, 2³⁷ packed Boolean coefficients, 2³² binary 32-bit symbols and 2³⁰ binary 128-bit symbols each occupy 16,384 MiB before encoding. These representations give different evaluation problems. Goldilocks and U64 use 8 GiB at 2³⁰ entries. F192 uses 24 GiB. B denotes a binary extension field, FFT128 the native 128-bit FFT field and W64 a packed 64-bit word.',
     '- **Extrapolation.** ≈ marks estimates beyond the completed runs. For example, 24–28 → 30 indicates native input lengths 2²⁴, 2²⁶ and 2²⁸ and a target of 2³⁰. We fit the two endpoints and check the trend against the largest observation using the two smaller ones. BitZ rejects exponents above 35. We project from 2³¹, 2³³ and 2³⁵ one-bit coefficients to 2³⁷. Blaze64 targets 2³¹ words. LaBinius uses a logical target of 2³⁷/162 symbols. These values do not demonstrate feasibility and are excluded from measured rankings. We do not assign artificial phase times to these inputs.',
     '- **SPINFold.** The packed-bit rows use 16 GiB. At K = 2²³ all 32 encoding workers participate. The published distance table omits 2²³, so the sampling bound assumes sufficient distance. [The matched verifier control](spinfold-results.md) holds the initial commitment and evaluation fixed. The main SPIN-Brakedown row uses a different layout. A separate comparison holds its first commitment fixed at K = 2¹⁸. See [the encoder comparison](spin-results.md).',
     '- **Workers.** This is the configured budget. Fresh parallel jobs have the same 32-core CPU mask. The LaBinius benchmark pins one CPU and sums ten-run stage medians. The archived DeepFold program uses a single worker. The SPIN rows use the authors’ encoders and our 32-worker PCS driver at K = 2¹⁸. The [SPIN measurements](spin-results.md) include the other shape, independent evaluation and one-core comparisons with the published data. Flock and BitZ have more software threads than cores. The 32-core mask applies to all of their threads. The affinity records are less complete for archived jobs.',
     '- **Proof accounting.** ¹ includes the initial commitment. Other rows use opening bytes, native component counts or the exceptions below. FACS targets 95 sampling bits, times verification with Decide and excludes the terminal witness from proof size. Ligerito checks encoding and Binius64 checks a trace. Boolean WHIR targets 100 bits with 16 bits of query grinding. FRI-Binius uses a 94-bit opening target without grinding. Bolt times commitment alone.',
     '- **Limited checks.** ² marks TensorSwitch path and terminal workloads, Lightning contractions with a resident codeword, or Blaze64 with no acceptance assertion. TensorSwitch and Lightning report modeled bytes. We omit the unchecked Blaze64 verifier.',
     '',
     '## Matched local controls','',
     'All rows below use the same M127 input and normalized claim. S denotes reusable setup. E is the separate evaluation of the claim supplied to some APIs. QAFold computes it during Open. Each sum is formed per trial.','',
     '| Implementation | S (s) | P (s) | E + P (s) | S + P (s) | Range of P (s) |',
     '|:--|--:|--:|--:|--:|--:|']
    for name in ledger.SECTIONS['m127']:
        r=table[name]
        if r.get('with_claim_s') is None:continue
        out.append('| '+' | '.join([r['label']]+[fmt(r[k]) for k in ['setup_s','prover_s','with_claim_s','first_s']]+
             [fmt(r['lo_s'])+'–'+fmt(r['hi_s'])])+' |')
    out+=['',f"Relative to fused Ligero-QA, the QAFold differences are {q['prover_s']-direct['prover_s']:+.2f} s in proving time, {100*(q['proof_bytes']/direct['proof_bytes']-1):+.1f}% in opening bytes and {q['verifier_ms']-direct['verifier_ms']:+.2f} ms in verification time.",'',
          '## Extrapolation checks','',
          'The last measured exponent is h. We hold out h and predict it from h−4 and h−2. Positive errors indicate overestimation. Input factors compare target length with the largest measured length. Long projections carry substantial uncertainty.','',
          '| Scheme | h | Trials at h | Input factor | Measured P (s) | Estimated P (s) | P error | Size error | Verify error |',
          '|:--|--:|--:|--:|--:|--:|--:|--:|--:|']
    for r in est:
        d={x['metric']:x for x in diag if x['scheme']==r['scheme']}
        p=d['prover_s']
        def err(k):
            return f"{d[k]['holdout_relative_error_pct']:+.1f}%" if k in d and 'holdout_relative_error_pct' in d[k] else '—'
        out.append('| '+' | '.join([r['label'],str(p['measured_last_k']),str(p['measured_last_trials']),
            f"{r['factor']:.3g}×",fmt(p['measured_last']),fmt(r['prover_s'],True),
            err('prover_s'),err('proof_bytes'),err('verifier_ms')])+' |')
    out+=['','Each trend is anchored to the largest measured value Y(h) and uses a = h−4. At target exponent d we compute Y(h) × (Y(h)/Y(a))^((x(d)−x(h))/(x(h)−x(a))). For proving x(k) = k. For size and verification x(k) = log₂(k), except for LaBinius where x(k) = k throughout. The sensitivity columns in [projection-diagnostics.csv](projection-diagnostics.csv) use linear time and quadratic growth in log input size for communication and verification, or square-root growth in input size for the latter two lattice metrics. They describe sensitivity to the scaling rule. They give no confidence interval.',
       '', '## Comparison with the original publications and released data','',
       'Each row below compares the same statistic and byte convention. We add the manuscript’s separate commitment and opening sizes for the LaBinius checks and use the smaller total of its two nonrecursive variants at the measured length. The input length is 2ᵏ native elements. Percentages are relative to the source, so a negative time difference means a shorter time here. The [source comparison](reference-check.csv) also gives the size differences in percent. Hardware, scheduling and timer boundaries still differ.','',
       '| Scheme | k | Source | Statistic | Source P (s) | Here (s) | ΔP | Source V (ms) | Here (ms) | ΔV | Source KiB | Here KiB |',
       '|:--|--:|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|']
    for r in refs:
        out.append('| '+' | '.join([ledger.NAMES[r['scheme']],str(r['k']),r['source'],r['stat'],
             fmt(r['reference_prover_s']),fmt(r['local_prover_s']),f"{r['delta_pct']:+.1f}%",
             fmt(r['reference_verify_ms']),fmt(r['local_verify_ms']),f"{r['verifier_delta_pct']:+.1f}%",fmt(r['reference_including_commit_kib']),
             fmt(r['local_including_commit_kib'])])+' |')
    out+=['',
      'Binary HyperFold uses the authors’ primal-dual configuration with 2,001 queries. The separate analytic run uses 1,281. The sum of stage medians above need not equal the median of per-trial sums. See `paper_results_ccs/BASELINES.md` in the artifact for the configuration and source of each comparison.',
      '', '## CPU and memory audit','',
      'The observer samples job threads, accumulated CPU time and resident memory. The CPU average is total user and system CPU time divided by elapsed process time. This includes setup, warmup, input preparation and verification. Counts of OS threads can exceed the CPU budget. RSS is a sampled lower bound. When available, processes.csv records mean concurrent activity on the other hardware threads of the selected physical cores. The machine was shared. Missing coverage means unknown load.','',
      '| Job | Processes | Cores | Peak OS threads | Peak threads with CPU time in one sample | Mean CPUs | Peak RSS (GiB) |',
      '|:--|--:|--:|--:|--:|--:|--:|']
    index={}
    with (folder/'trials.csv').open() as fh:
        for row in csv.DictReader(fh):
            if row['origin']=='fresh':index[row['tag']]=row['scheme']
    for p in procs:
        tag=p['tag']
        if tag not in index and tag.endswith('-0'):index[tag]=index[tag[:-1]+'1']
    jobs={}
    for p in procs:jobs.setdefault(index[p['tag']],[]).append(p)
    for name in ledger.ORDER:
        if name not in jobs:continue
        group=jobs[name]
        mean=sum(r['mean_cpus']*r['wall_s'] for r in group)/sum(r['wall_s'] for r in group)
        label='LaBinius, both modes' if name.startswith('la-') else ledger.NAMES[name]
        out.append('| '+' | '.join([label,str(len(group)),str(group[0]['physical_cores']),
             str(max(x['os_tasks_peak'] for x in group)),str(max(x['tasks_with_cpu_peak'] for x in group)),
             f'{mean:.2f}',fmt(max(x['peak_sampled_gib'] for x in group))])+' |')
    out+=['', 'Detailed records are in [trials.csv](trials.csv), [processes.csv](processes.csv), [measured.csv](measured.csv) and [schedule.csv](schedule.csv).']
    block='\n'.join(out)+'\n'
    peak=table['flock']['peak_os_threads']
    bitz=table['bitz']['peak_os_threads']
    block=block.replace('Flock and BitZ have more software threads than cores.',
        f'Flock reached {peak} operating-system threads and BitZ reached {bitz}.')
    return block
