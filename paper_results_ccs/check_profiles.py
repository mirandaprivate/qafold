"""Recreate the configuration choices. No measurements from these files enter local medians."""
import csv, json, hashlib
from decimal import Decimal as D
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
REF=ROOT/'published'
# C,O,P in seconds, V in ms, communication in KiB. Table 4 counts the commitment.
TABLE4={'hyperfold-qa':[19.92,49.64,69.56,9.57,1254.8],
        'hyperfold-rs':[23.39,49.38,72.78,9.06,1183.9],
        'beep-qa':[20.55,61.47,82.02,7.57,888.2],
        'beep-rs':[23.92,61.33,85.25,7.15,835.7]}
UPSTREAM={
    'hyperfold-qa':('results/m127-qa.csv','d51a7af151e1a49a6efccd66ab56b18a572b301133266be53c5b7335d3f3fa14'),
    'hyperfold-rs':('results/m127-rs.csv','fa443b202c227ec61faab2ce7f8ed72bb467c7cccf348e72921f068b9e0b7a4b'),
    'beep-qa':('results/beep/m127-qa.csv','ba525a1daad1032c21dda8c676750eee5f008e15f8d75f464b8a802068d672ea'),
    'beep-rs':('results/beep/m127-rs.csv','de595fd18a391220166883aa3d6d0d9b7812800dd4125214c9118b4d527b4604'),
    'castor':('results/castor.csv','54e608791c18c908e719a0f0d22708534f4f4ee4d4e04f10a491c226075a2114'),
    'binary-hyperfold':('results/binary_hyperfold.csv','e81dd40a281ed99e62120214f1181315692dc29dd1de8341fe44737d301cd0e3')
}
def make(hf,castor,binary):
    REF.mkdir(exist_ok=True)
    for tag,(rel,h) in UPSTREAM.items():
        f={'castor':castor,'binary-hyperfold':binary}.get(tag,hf)/rel
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
        grid=[r for r in csv.DictReader(f.read_text().splitlines(keepends=True)) if r.get('mu',r.get('k'))=='30'
              and r.get('witness_bits',r.get('base_field_bits','128'))=='128' and r.get('threads','32')=='32']
        with (REF/(tag+'.csv')).open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=tuple(grid[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(grid)

def check():
    assert __debug__
    res={}
    for tag in UPSTREAM:
        grid=list(csv.DictReader((REF/(tag+'.csv')).read_text().splitlines(keepends=True)))
        if tag in TABLE4:
            assert len(grid)==6 and all(r['mu']=='30' for r in grid)
            assert {(int(d['r']),int(d['c'])) for d in grid}=={(r,c) for r in [2,4,8] for c in [2,4]}
        elif tag=='castor':
            assert len(grid)==2 and all(r['k']=='30' and r['witness_bits']=='128' and r['threads']=='32' for r in grid)
        else:
            assert len(grid)==2 and all(r['mu']=='30' and r['base_field_bits']=='128' for r in grid)
        suffix='_median' if tag=='binary-hyperfold' else ''
        def cost(r):return D(r['commit_ms'+suffix])+D(r['open_ms'+suffix])
        fastest=min(grid,key=cost)
        assert fastest['r']==('5' if tag=='castor' else '8')
        if tag in TABLE4: assert fastest['c']=='2'
        if tag=='castor':assert fastest['rate']=='1/2' and fastest['setup_bits']=='100.00'
        res[tag]=dict(commit_s=float(fastest['commit_ms'+suffix])/1000,open_s=float(fastest['open_ms'+suffix])/1000,
            prover_s=float(cost(fastest)/1000),verifier_ms=float(fastest['verify_ms'+suffix]),total_bytes=int(fastest['proof_bytes']))
    return res
if __name__=='__main__':
    if len(sys.argv)>1:make(*map(Path,sys.argv[1:]))
    for s,r in check().items(): print(s,'published',round(r['prover_s'],3))
