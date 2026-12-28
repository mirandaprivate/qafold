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
