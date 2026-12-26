"""Replay the published records or a fresh run of the same 32-core experiment."""
import argparse,os,sys
from pathlib import Path
from integrity import HERE,ROOT,inventory,sources,spinfold_sources

def render_run(data,out):
    os.environ.setdefault('MPLBACKEND','Agg')
    import ledger,render,report,figure,sensitivity,spin,spinfold_audit
    table,diag,refs,procs=ledger.export(out,strict=True,data=data)
    spin_rows=spin.export(data,out,procs,table)
    sf_macros=spinfold_audit.export(data,out,procs,table)
    checks=sensitivity.summarize(table,procs,out,primary=data==HERE/'data')
    outputs={
        'comparison.md':report.md(table,diag,refs,procs,out)+'\n'+sensitivity.paragraph(checks),
        'table-m127.tex':render.latex_table(table),
        'experiment-values.tex':render.latex_macros(table,checks,spin_rows)+sf_macros,
        'table-controls.tex':render.control_table(table),
        'table-estimates.tex':render.projection_table(diag)
    }
    for name,contents in outputs.items():
        (out/name).write_text(contents,encoding='utf8',newline='\n')
    figure.figure(table,out)
    q,d,h=[table[k] for k in ('qa64','direct','hyperfold-qa')]
    if not (d['prover_s']<q['prover_s']<h['prover_s'] and
            d['proof_bytes']>q['proof_bytes']>h['proof_bytes'] and
            q['verifier_ms']<d['verifier_ms']):
        print('The observed ordering differs. Review the prose before reusing the TeX macros.',file=sys.stderr)
    if data!=HERE/'data':
        print('The SPINFold discussion describes the recorded trials. Check the sign of each '
              'difference and the worker and host observations before reusing the text.',file=sys.stderr)
    chosen=[dict(label=l,**{k:table[n][k] for k in ('scheme','input_gib','representation','workers','reps','prover_s','lo_s','hi_s','proof_mib','verifier_ms')})
            for n,l in figure.SHOW if table[n]['status']=='measured']
    ledger.write_csv(out/'pcs-m127.csv',chosen)
    count=sum(x['status']=='projected' for x in table.values())
    print(f'Checked {len(procs)} process records. {len(table)} comparison rows, including {count} projections.')
    print(f'Figure 2 contains {len(chosen)} measured rows. Wrote {out}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE/'data',help='Raw data directory from remeasure.sh')
    parser.add_argument('--out',type=Path,default=ROOT/'runs'/'ccs-replay',help='New directory for the regenerated files')
    a=parser.parse_args()
    data,out=a.data.resolve(),a.out.resolve()
    if not data.is_dir() or out.is_relative_to(data) or out.is_relative_to(HERE):
        raise SystemExit('Use an existing data directory and a fresh output outside the evidence bundle.')
    if out.exists():raise SystemExit('Output already exists. Choose a new --out directory.')
    records=inventory()
    src={**sources(),**spinfold_sources()}
    print(f'Verified {len(records)} files in the bundle and {len(src)} native source inputs.')
    if data!=HERE/'data':
        print('Replaying a new run. The bundled historical rows and reference records stay fixed.')
    out.mkdir(parents=True)
    render_run(data,out)
if __name__=='__main__':main()
