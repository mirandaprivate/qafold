"""Linux benchmark process observer, no sampling in the measured binary."""
import datetime as dt
import csv,hashlib,json,os,resource,subprocess,time
from pathlib import Path

CPUS=[*range(16),*range(24,40)]
AFF=','.join(map(str,CPUS))
HERE=Path.cwd()
P=HERE/'data'

def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as fp:
        for buf in iter(lambda:fp.read(1024**2),b''): h.update(buf)
    return h.hexdigest()

def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()

def topology(c):
    return [int(Path(f'/sys/devices/system/cpu/cpu{c}/topology/{k}').read_text()) for k in ('physical_package_id','core_id')]

def start():
    if not __debug__: raise SystemExit('Please disable -O.')
    assert len(set(tuple(topology(c)) for c in CPUS))==len(CPUS)==32
    P.mkdir(exist_ok=True)
    # Measure from a third core outside the benchmark cpuset.
    os.sched_setaffinity(0,{16})
    assert topology(16) not in list(map(topology,CPUS))
    return P

def run_bounded(tag,argv,extra,ceiling,reserve):
    """Keep the same headroom if a shared host has less RAM than at startup."""
    mib=int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])//1024
    soft,hard=resource.getrlimit(resource.RLIMIT_AS)
    limit=min(ceiling,mib//1024-reserve-1)
    if soft!=resource.RLIM_INFINITY:limit=min(limit,soft>>30)
    if limit<260:raise RuntimeError('Insufficient free memory for a large run')
    print(utc(),tag,'address space limit (GiB)',limit,'reserved (GiB)',reserve,flush=True)
    try:
        resource.setrlimit(resource.RLIMIT_AS,(limit<<30,hard))
        return run(tag,argv,extra,minimum=limit+reserve)
    finally:
        resource.setrlimit(resource.RLIMIT_AS,(soft,hard))

def run(tag,argv,extra=None,cwd=None,minimum=260,interval=.5,one=False):
    start()
    available=int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])
    if available<minimum*1024**2: raise RuntimeError('Insufficient available RAM')
    cpus=[3] if one else CPUS
    n=str(len(cpus))
    env=dict(RAYON_NUM_THREADS=n,OMP_NUM_THREADS=n,OMP_DYNAMIC='FALSE',LC_ALL='C')
    env.update({k:str(v) for k,v in (extra or {}).items()})
    cwd=Path(cwd or HERE)
    exe=(cwd/argv[0]).resolve()
    meta=dict(tag=tag,argv=[os.path.relpath(exe,HERE),*argv[1:]],env=env,started=utc(),cpus=cpus,
              cores=list(map(topology,cpus)),cpu_observer=16,max_mib_before=available//1024,
              binary_sha256=sha(exe),hz=os.sysconf('SC_CLK_TCK'))
    cap=resource.getrlimit(resource.RLIMIT_AS)[0]
    if cap!=resource.RLIM_INFINITY:meta['limit_address_space_gib']=cap/2**30
    log=P/(tag+'.log')
    timeline=P/(tag+'.cpu.csv')
    receipt=P/(tag+'.json')
    assert not any(x.exists() for x in (receipt,log,timeline))
    if interval!=.5: meta['sample_interval_s']=interval
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    numamode=False
    elapsed=0.
    masks=set()
    prev={}
    print(utc(),tag,'start',flush=True)
    with log.open('xb') as out,timeline.open('x',newline='') as perf:
        writer=csv.writer(perf)
        writer.writerow(['seconds','os_tasks','tasks_with_cpu','jiffies','rss_kib','threads_on_cpuset'])
        now=time.monotonic()
        proc=subprocess.Popen(['taskset','-c',','.join(map(str,cpus)),str(HERE/'src/interleave'),*argv],env={**os.environ,**env},
                              stdout=out,stderr=subprocess.STDOUT,cwd=cwd)
        root=Path('/proc')/str(proc.pid)
        while proc.poll() is None:
            try:
                if not numamode:
                    numamode='interleave:0-1' in (root/'numa_maps').read_text()
                ids=list((root/'task').iterdir())
                counts={}
                correct=0
                for task in ids:
                    try:
                        mask=tuple(sorted(os.sched_getaffinity(int(task.name))))
                        if time.monotonic()-now>interval/2: masks.add(mask)
                        cells=(task/'stat').read_text().rsplit(')',1)[1].split()
                        counts[task.name]=int(cells[11])+int(cells[12])
                        # A task can exit between reading its affinity and /proc stat.
                        # Count affinity and CPU ticks for the same set of live tasks.
                        if list(mask)==cpus:correct+=1
                    except (OSError,IndexError): pass
                ticks=[t-prev.get(tid,0) for tid,t in counts.items()]
                elapsed=time.monotonic()-now
                rss=int((root/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
                writer.writerow([f'{elapsed:.4f}',len(counts),sum(v>0 for v in ticks),sum(ticks),rss,correct])
                perf.flush()
                prev=counts
            except (OSError,IndexError):pass
            try: proc.wait(timeout=interval)
            except subprocess.TimeoutExpired: pass
        elapsed=time.monotonic()-now
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    rows=list(csv.DictReader(timeline.read_text().splitlines(keepends=True)))
    meta.update(exit=proc.returncode,ended=utc(),wall_s=elapsed,user_s=after.ru_utime-before.ru_utime,
                system_s=after.ru_stime-before.ru_stime,interleaved=numamode,
                masks=[list(t) for t in sorted(masks)],peak_tasks=max(int(r['os_tasks']) for r in rows),
                peak_active=max(int(r['tasks_with_cpu']) for r in rows),
                sampled_peak_kib=max(int(r['rss_kib']) for r in rows),
                log_sha256=sha(log),cpu_sha256=sha(timeline))
    receipt.write_text(json.dumps(meta,indent=2)+'\n')
    print(utc(),tag,'rc',proc.returncode,'peak tasks',meta['peak_tasks'],'active',meta['peak_active'],
          'average CPUs',round((meta['user_s']+meta['system_s'])/elapsed,2),'NUMA',numamode,flush=True)
    if proc.returncode: raise RuntimeError(tag)
    assert numamode and masks=={tuple(cpus)},masks
    return log
