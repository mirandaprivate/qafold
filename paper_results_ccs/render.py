"""One table for every workload. Mark each extrapolated result and all partial timers."""
from math import log10,floor
from ledger import MIB,NAMES,ORDER,SECTIONS,specs

GROUPS={
 'm127':'Mersenne-127 multilinear commitments',
 'binary':'Binary multilinear commitments at equal payload',
 'other':'Other fields, representations and assumptions',
 'context':'Different claims, accumulation and partial workflows'
}
INPUT={'bit':'bits','B32':'B32','B128':'B128','B162':'B162','Gold':'Gold','M127':'M127',
       'FFT128':'FFT128','uint64':'U64','word64':'W64','F192':'F192'}
def number(x,estimated=False):
    if x is None:return '--'
    if estimated:
        # Show three significant digits at most. Preserve the meaning of a trailing zero.
        d=2-floor(log10(x))
        return f'{round(x,d):.{max(0,d)}f}'
    return f'{x:.{3 if x<1 else 2}f}'
def fmt_tex(x,est=False):
    return number(x,est)+(r'\(\vphantom{1}^{\dagger}\)' if est and x is not None else '')
def exponent(k):
    return str(k) if isinstance(k,int) else f'{k:.2f}'
def evidence(r,tex):
    if r['status']=='projected':
        a,_,b=r['fit_k'].split()
        end=exponent(r['k'])
        return (rf'\({a}\text{{--}}{b}\!\to\!{end}\)' if tex else f'{a}–{b} → {end}')
    if r['origin']=='archive':return 'archive' if r['reps']>1 else 'archive (1)'
    return 'run'
def display(r,tex=True):
    n=r['scheme']
    est=r['status']=='projected'
    name=r['label']
    label=INPUT[r['representation']]
    if tex:
        if n=='qa64':name=r'\textbf{QAFold}, \(t=64\)'
        if n=='spinfold':name=r'\textbf{SPINFold}'
        if n=='whir':name='WHIR'
        if n in ('binius64','reedweave-ub','reedweave-jb'):name+=r'\(^*\)'
        if n in ('lightning','tensorswitch-brakedown','tensorswitch-qa','blaze'):name+=r'\(^{\ddagger}\)'
        if n.startswith('facs-'):name+=' (with Decide)'
        if n=='p3-fri':name='FRI-Binius (94 bits)'
    elif n.startswith('facs-'):name+=' (with Decide)'
    fmt=fmt_tex if tex else number
    cols=[fmt(r.get(u),est) for u in ('commit_s','open_s','prover_s','proof_mib','verifier_ms')]
    if not tex:
        cols=['—' if a=='--' else ('≈'+a if est else a) for a in cols]
    return [name,label,str(r['workers']),*cols,evidence(r,tex)]
def latex_table(table):
    lines=[r"""\begin{table*}[!tp]
\centering
\caption{Costs at the target input sizes. Times \(C\), \(O\) and \(P\) are in seconds.}
\label{tab:m127}
\small
\setlength{\tabcolsep}{2.3pt}
\renewcommand{\arraystretch}{0.88}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}
\toprule
Implementation & Input & Workers & Commit \(C\) & Open \(O\) & Prover \(P\) & Proof (MiB) & Verify (ms) & Evidence \\
\midrule"""]
    for group,ns in SECTIONS.items():
        if group!='m127':lines.append(r'\midrule')
        lines.append(r'\multicolumn{9}{@{}l}{\textbf{'+GROUPS[group]+r'}}\\')
        for n in ns:
            if n in table:lines.append(' & '.join(display(table[n]))+r' \\')
    lines.append(r"""\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize\raggedright
\textbf{Notes.}
\textit{Run} and \textit{archive} denote new and earlier measurements on the same host.
We compute \(P=C+O\) per trial, excluding reusable setup and separately supplied evaluations.
Columns give separate medians of three trials. (1) marks one trial. For LaBinius we sum ten-run stage medians on one core.
A dash means unavailable or untimed. \textit{Workers} is the CPU budget. Flock shares 32 cores across its threads.
\par\vspace{1pt}
\textbf{Inputs.} The default is \(2^{30}\) elements.
For equal input volume (\(16{,}384\) MiB), \(2^{30}\) M127 elements correspond to \(2^{37}\) packed Boolean coefficients,
\(2^{32}\) B32 symbols or \(2^{30}\) B128 symbols. These yield different statements.
B denotes a binary field and W64 a packed word. Gold (Goldilocks) and U64 (integers) use 8 GiB each. F192 uses 24 GiB.
\par\vspace{1pt}
\textbf{Extrapolations.}
\(\dagger\) marks estimates from smaller runs. For \(24\text{--}28\to30\) we measure at \(2^{24},2^{26},2^{28}\)
and project to \(2^{30}\). We fit the endpoints and check the trend in Table~\ref{tab:projection}.
We fit \(P\) to a power of length, size and verification to powers of its logarithm. We omit phase estimates.
BitZ ends at \(2^{35}\) bits. Blaze64 targets \(2^{31}\) words. LaBinius uses length for all fits and targets \(2^{37}/162\) symbols by logical bit count.
We exclude estimates from rankings.
\par\vspace{1pt}
\textbf{Scope.} \(^*\) includes the commitment in proof size.
SPIN--Brakedown uses \(K=2^{18}\). SPINFold assumes distance \(>0.1\) at \(K=2^{23}\) (Appendix~\ref{appx:spinfold}).
Boolean WHIR targets 100 bits with 16 bits of grinding. FRI-Binius targets 94 bits without grinding. Ligerito checks encoding and Binius64 a trace.
FACS uses 95-bit sampling, includes Decide and omits the terminal witness from proof size.
\(\ddagger\) marks limited checks. TensorSwitch and Lightning time partial checks and model proof size.
Blaze64 lacks an acceptance check. Bolt times commitment only.
See Appendix~\ref{appx:experiment-methods} for timing details.
\end{minipage}
\end{table*}""")
    block='\n'.join(lines)+'\n'
    peak=table.get('flock',{}).get('peak_os_threads')
    second=table.get('bitz',{}).get('peak_os_threads')
    if peak and second:
        block=block.replace('Flock shares 32 cores across its threads.',f'On 32 cores, Flock peaked at {peak} OS threads and BitZ at {second}.')
    elif peak:
        block=block.replace('Flock shares 32 cores across its threads.',f'Flock used up to {peak} threads on 32 cores.')
    return block

def latex_macros(t,checks=(),spin_rows=()):
    q,d,h=t['qa64'],t['direct'],t['hyperfold-qa']
    def crossover(smaller,larger):
        diff=smaller['prover_s']-larger['prover_s']
        if diff<=0 or smaller['proof_bytes']>=larger['proof_bytes']:return None
        return 8*(larger['proof_bytes']-smaller['proof_bytes'])/diff/1e6
    items={
        'Fast':q['prover_s'],'FastSize':q['proof_mib'],'FastCommit':q['commit_s'],
        'FastOpen':q['open_s'],'Verify':q['verifier_ms'],'Setup':q['setup_s'],'First':q['first_s'],
        'RangeLow':q['lo_s'],'RangeHigh':q['hi_s'],
        'Direct':d['prover_s'],'DirectSize':d['proof_mib'],'DirectVerify':d['verifier_ms'],
        'DirectOpen':d['open_s'],'DirectClaim':d['with_claim_s'],'DirectFirst':d['first_s'],
        'Ratio':d['proof_mib']/q['proof_mib'],'VerifyRatio':d['verifier_ms']/q['verifier_ms'],
        'Shorter':100*(1-q['proof_mib']/d['proof_mib']),'Extra':q['prover_s']-d['prover_s'],
        'Hyper':h['prover_s'],'HyperSpeed':h['prover_s']/q['prover_s'],'HyperVerify':h['verifier_ms'],
        'HyperSize':h['proof_mib'],'BeepSize':t['beep-rs']['proof_mib'],'BeepVerify':t['beep-rs']['verifier_ms'],
        'Column':t['ligero']['prover_s'],'Buffered':t['b3']['prover_s'],'Owned':t['owned']['prover_s'],
        'Quasar':t['quasar']['prover_s'],'Cached':t['qcached']['prover_s'],
        'CacheSetup':t['qcached']['setup_s'],'CacheFirst':t['qcached']['first_s'],
        'Brakedown':t['brakedown']['prover_s'],'Mbit':crossover(q,d),
        'HyperMbit':crossover(h,q),'Castor':t['castor']['prover_s'],
        'CastorSize':t['castor']['proof_mib'],'CastorVerify':t['castor']['verifier_ms'],
        'BinHyper':t['binary-hyperfold']['prover_s'],
    }
    for r in checks:
        if r['scheme']=='qa64' and r.get('equal_output_records')=='yes':
            items['NativeCheck']=r['diagnostic_s']
    for r in spin_rows:
        stem='Spin'+r['profile'].capitalize()
        if r['main_profile']:
            items[stem]=r['prover_s']
            items[stem+'WithClaim']=r['with_claim_s']
            items[stem+'Encode']=r['encode_s']
            items[stem+'Size']=r['proof_mib']
        if r['log_bits']==37 and r['log_k']==16:
            items[stem+'Short']=r['prover_s']
            items[stem+'ShortSize']=r['proof_mib']
        if r['log_k']==16 and 'author_prover_s' in r:
            items[stem+'Calibration']=r['prover_s']
            items[stem+'Reference']=r['author_prover_s']
    out=['% Generated by paper_results_ccs/reproduce.py from accepted trials.']
    for key,v in items.items():out.append(r'\newcommand{\sw'+key+'}{'+number(v)+'}')
    return '\n'.join(out)+'\n'

def control_table(t):
    # First-use and statement checks are functions of each individual trial.
    rows=[]
    for n,name in [('qa64','QAFold'),('ligero','Ligero-QA'),('b3','BLAKE3'),('owned','Owned input'),
                   ('direct','Fused'),('quasar','Quasar'),('qcached','Cached')]:
        r=t[n]
        rows.append(' & '.join([name]+[number(r[k]) for k in
            ['setup_s','prover_s','with_claim_s','first_s']])+r' \\')
    return r"""\begin{table}[t]
\centering
\caption{Local controls at \(N=2^{30}\) in seconds. \(S\) is setup,
\(P\) is Commit plus Open and \(E\) is any separate computation of the
claimed value. Each sum is a median of trial totals.}
\label{tab:controls}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Implementation & \(S\) & \(P\) & \(E+P\) & \(S+P\)\\
\midrule
"""+'\n'.join(rows[:1]+[r'\midrule']+rows[1:5]+[r'\midrule']+rows[5:])+r"""
\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize\raggedright
\textbf{Notes.} QAFold produces the value during Open.
The four Ligero-QA rows successively change the hash, transfer ownership of the input and fuse encoding with hashing.
Cached moves public BaseFold tables to setup and parallelizes Quasar's sums.
\end{minipage}
\end{table}
"""

def projection_table(diag):
    by={n:{r['metric']:r for r in diag if r['scheme']==n} for n in ORDER}
    out=[r"""\begin{table}[t]
\centering
\caption{Checks at the largest measured input. \(P_h\) is measured in seconds.
The last three columns give signed prediction errors in percent.}
\label{tab:projection}
\footnotesize\setlength{\tabcolsep}{1.6pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Implementation & \(h\) & Scale & \(P_h\) & Prover & Size & Verify\\
\midrule"""]
    for n,group in by.items():
        if not group or group['prover_s'].get('model'):continue
        p=group['prover_s']
        errors=[]
        for k in ['prover_s','proof_bytes','verifier_ms']:
            e=group[k]['holdout_relative_error_pct'] if k in group else None
            errors.append('--' if e is None else f'{e:+.1f}')
        name=NAMES[n].replace('inflated','infl.').replace('bit dropping','BD')
        scale=rf"\({p['input_multiplier']:.3g}\times\)"
        out.append(' & '.join([name,str(p['measured_last_k']),scale,number(p['measured_last'])]+errors)+r' \\')
    out.append(r"""\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize\raggedright
\textbf{Notes.} Scale is the target length divided by \(2^h\), the largest
measured length. We predict the cost \(Y_h\) from \(h-4\) and \(h-2\)
and report \(100(\widehat Y_h/Y_h-1)\). Positive errors indicate
overestimation. This check spans a fourfold increase and gives no
guarantee at the target. BD denotes bit dropping.
\end{minipage}
\end{table}""")
    g=by['gust-m127-inflated'].get('prover_s')
    if g:
        out.append(r'\newcommand{\swGustPredicted}{'+number(g['holdout_prediction'])+'}')
        out.append(r'\newcommand{\swGustMeasured}{'+number(g['measured_last'])+'}')
    return '\n'.join(out)+'\n'
