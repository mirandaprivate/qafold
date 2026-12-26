"""Optional host-load context. Read aggregate CPU counters only, outside worker set."""
from observe import CPUS,P,utc
from pathlib import Path
import os,sys,csv,time
os.sched_setaffinity(0,{17})
def read():
    stats={}
    for row in Path('/proc/stat').read_text().splitlines():
        cols=row.split()
        if cols[0]=='cpu' or not cols[0].startswith('cpu'):continue
        key=int(cols[0][3:])
        ticks=list(map(int,cols[1:9]))
        stats[key]=(sum(ticks)-ticks[3]-ticks[4],sum(ticks))
    return stats
if __name__=='__main__':
    pids=list(map(int,sys.argv[1:]))
    assert pids and 17 not in CPUS
    with (P/('load-'+str(pids[0])+'.csv')).open('x',newline='') as fh:
        out=csv.writer(fh,lineterminator='\n')
        out.writerow(['utc','interval_s','busy_affinity','busy_siblings','busy_elsewhere','available_gib'])
        old=read()
        then=time.monotonic()
        while any(Path('/proc',str(p)).is_dir() for p in pids):
            time.sleep(2)
            current=read()
            elapsed=time.monotonic()-then
            then=time.monotonic()
            groups=[0.,0.,0.]
            for key,(busy,total) in current.items():
                b,t=old[key]
                which=0 if key in CPUS else 1 if key-48 in CPUS else 2
                groups[which]+=(busy-b)/max(1,total-t)
            ram=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])
            out.writerow([utc(),round(elapsed,3),*[round(x,2) for x in groups],round(ram/2**20,1)])
            fh.flush()
            old=current
