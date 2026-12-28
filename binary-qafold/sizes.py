"""Account for every byte of the recursive proof from logged level geometry."""
import csv
import re
import sys
from pathlib import Path
from summarize import paired

def counts(path):
    path=Path(path)
    s=paired(path)[1]
    text=path.with_suffix(".log").read_text()
    schedule=[tuple(map(int,r)) for r in re.findall(
        r"^QA (\d+) log_K=(\d+) joint_rows=(\d+) delta=[\d.]+ distance=\d+ queries=(\d+) tags=(\d+)",text,re.M)]
    if not schedule:raise ValueError("missing schedule")
    m,r=int(s["m"]),int(s["r"])
    num=0
    out=dict(roots=0,tags=0,rows=0,columns=0,cubic=0,terminal=0,paths=0)
    for i,k,t,q,u in schedule:
        if i!=num or k!=m-r or t!=1<<(r+int(i>0)) or not (1<=q<=2<<k):
            raise ValueError("inconsistent geometry")
        if i==0 and 32+t*u*16!=s["commitment_bytes"]:
            raise ValueError("commitment size")
        out["roots"]+=32
        out["tags"]+=t*u*16
        out["rows"]+=t*16
        out["columns"]+=t*q*16
        out["cubic"]+=(3*k+2)*16
        num+=1
        m=k
    if m>12:raise ValueError("missing terminal layer")
    out["terminal"]=16<<m
    out["paths"]=s["full_bytes"]-sum(out.values())
    if out["paths"]<0 or out["paths"]%32:raise ValueError("bad authentication length")
    return out

if __name__=="__main__":
    for file in sys.argv[1:]:
        b=counts(file)
        print("Binary QAFold full proof bytes (authentication by difference)")
        print(*(f"{k}={v}" for k,v in b.items()),"sum=",sum(b.values()))
