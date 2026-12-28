"""Replay the published records or a fresh run of the same 32-core experiment."""
import argparse,os,sys
from pathlib import Path
from integrity import HERE,ROOT,inventory,sources

def render_run(data,out):
    os.environ.setdefault('MPLBACKEND','Agg')
    import ledger,render,sensitivity,spin,spinfold_audit
    table,diag,refs,procs=ledger.export(out,strict=True,data=data)
    calibration=spin.export(data,out,procs)
    sf_macros=spinfold_audit.export(data,out,procs)
    sensitivity.summarize(table,procs,out,primary=data==HERE/'data')
    (out/'experiment-values.tex').write_text(calibration+sf_macros)
    (out/'table-estimates.tex').write_text(render.projection_table(diag))
    count=sum(x['status']=='projected' for x in table.values())
    print(f'Checked {len(procs)} baseline processes, {len(table)} rows including {count} projections.')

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
    src=sources()
    print(f'Verified {len(records)} files in the bundle and {len(src)} native source inputs.')
    out.mkdir(parents=True)
    render_run(data,out)
if __name__=='__main__':main()
