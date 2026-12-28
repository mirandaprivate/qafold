"""Check paired benchmark CSVs and compute medians of actual trials."""
import argparse
import csv
import math
from pathlib import Path
import re
import statistics as stats

NAMES = ("Castor", "Binary-QAFold")
TIMES = ("commit_s","open_s","prover_s","verify_ms","encode_merkle_s","outer_tags_s","row_eval_s",
         "combine_crt_s","switch_s","paths_s","selectors_s","cubic_s","rs_inner_s")
SIZES = ("opening_bytes","commitment_bytes","full_bytes")
HASHES = ("root","commitment_digest","value_digest","proof_digest")

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def paired(path):
    with path.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    check(len(rows)>0 and len(rows)%2==0, "empty or incomplete file")
    ids=("m","r","threads","seed")
    same=ids+HASHES[:3]
    for r in rows:
        check(r["accepted"]=="true" and r["kind"]=="trial" and r["scheme"] in NAMES, "unverified row")
        check(all(r[x]==rows[0][x] for x in same),"different benchmark inputs, commitments or MLEs")
        check(all(re.fullmatch("[a-f0-9]{64}",r[k]) for k in HASHES),"bad digest")
        check(r["warmup"] in ("0","1") and int(r["pair"])>0, "bad index")
        for k in TIMES:
            r[k]=float(r[k])
            check(math.isfinite(r[k]) and r[k]>=0,"invalid time")
        for k in SIZES:
            r[k]=int(r[k])
            check(r[k]>0,"invalid size")
        check(r["opening_bytes"]+r["commitment_bytes"]==r["full_bytes"],"bad byte count")
        check(abs(r["prover_s"]-r["open_s"]-r["commit_s"])<3e-9,"bad prover time")
    for scheme in NAMES:
        same=tuple(SIZES)+("proof_digest",)
        check(len({tuple(r[k] for k in same) for r in rows if r["scheme"]==scheme})==1,"proof changed")
    trials=[r for r in rows if r["warmup"]=="0"]
    check(len(trials)>0, "no timed pairs")
    for group in ([r for r in rows if r["warmup"]=="1"], trials):
        check(len(group)%2==0,"dangling half-pair")
        for j,r in enumerate(group):
            i=j//2+1
            check(int(r["pair"])==i and int(r["position"])==j%2+1 and
                r["scheme"]==NAMES[(i-1+j%2)%2], "bad pair order")
    result=[]
    for scheme in NAMES:
        s=[r for r in trials if r["scheme"]==scheme]
        row={k:s[0][k] for k in ("scheme",)+ids+SIZES}
        row["pairs"]=len(s)
        for k in TIMES:
            row[k]=round(stats.median(r[k] for r in s),9)
        row["prover_min_s"]=min(r["prover_s"] for r in s)
        row["prover_max_s"]=max(r["prover_s"] for r in s)
        result.append(row)
    c,b=result
    print(path.name, "threads",c["threads"], "pairs", c["pairs"])
    for x in result:
        print(x["scheme"],*(f"{k}={x[k]:.6f}" for k in TIMES[:4]),"bytes",x["full_bytes"])
    for k in ("open_s","prover_s","verify_ms","full_bytes"):
        print(f"{k}: {(b[k]/c[k]-1)*100:+.2f}%")
    for k in ("open_s","prover_s"):
        wins=sum(next(r[k] for r in trials[j:j+2] if r["scheme"]==NAMES[1]) <
                 next(r[k] for r in trials[j:j+2] if r["scheme"]==NAMES[0]) for j in range(0,len(trials),2))
        print(f"Binary QAFold faster for {k} in {wins}/{len(trials)//2} pairs")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    report=[r for f in args.csv for r in paired(f)]
    if args.out:
        with args.out.open("w",newline="") as out:
            w=csv.DictWriter(out,fieldnames=report[0],lineterminator="\n")
            w.writeheader()
            w.writerows(report)
