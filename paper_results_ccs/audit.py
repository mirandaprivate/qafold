"""Read native logs. Refuse bad receipts, mismatched inputs or overlapping jobs."""
import csv, hashlib, json, math, re, statistics as st
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import spinfold_runs, spinfold_audit
import spin_runs, rs_runs, native, binary_runs, boolean_runs, extra_runs, gust_runs, classic_runs, extract_archive
from check_profiles import check as profiles
from observe import CPUS,sha

ROOT=Path(__file__).resolve().parent
HYPER=('hyperfold-qa','beep-qa','hyperfold-rs','beep-rs')
FIXED=(*native.order,'basefold')
GUST=tuple('gust-'+f+'-'+r for f in ['m127','binary128'] for r in ['inflated','fixed'])
GOLD=rs_runs.SIFT+rs_runs.RW
COLUMNS=['claim_prepare_s','with_claim_s','wire_open_bytes','setup_s','commit_s','open_s','prover_s','first_s','cm_bytes','proof_bytes','verifier_ms','native_bytes']
BINARY=('castor','binary-hyperfold','ligerito','flock','bolt-xor','bolt32','binius64','p3-whir','p3-fri','tensor-binius','bitz')
def read(f):return json.loads(f.read_text())
def write_csv(f,rows,columns=None):
    assert rows
    columns=columns or list(dict.fromkeys(k for r in rows for k in r))
    with f.open('w',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=columns,lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
def stats(rows):
    assert rows
    def col(k):return [r[k] for r in rows if r.get(k) is not None]
    a={k:st.median(col(k)) if col(k) else None for k in COLUMNS}
    if col('prover_s'):
        a.update(lo_s=min(col('prover_s')),hi_s=max(col('prover_s')),mean_s=st.mean(col('prover_s')))
    a.update(reps=len(rows))
    return a

def receipt(data,tag):
    d=read(data/(tag+'.json'))
    cores=1 if tag.startswith('labinius-') or re.fullmatch(r'spin-(imt|turbo)-32-1[68]-1-[0123]',tag) else 32
    cpus=[3] if cores==1 else CPUS
    assert d['tag']==tag and d['exit']==0 and d['interleaved'] and d['cpu_observer']==16,tag
    assert d['cpus']==cpus and d['masks']==[cpus] and len(set(map(tuple,d['cores'])))==cores,tag
    assert int(d['env']['RAYON_NUM_THREADS'])==int(d['env']['OMP_NUM_THREADS'])==cores
    log=data/(tag+'.log')
    records=data/(tag+'.cpu.csv')
    assert sha(log)==d['log_sha256'] and sha(records)==d['cpu_sha256'],tag
    sample=list(csv.DictReader(records.read_text().splitlines(keepends=True)))
    assert len(sample)>1 and float(sample[-1]['seconds'])<=d['wall_s']
    assert max(int(x['os_tasks']) for x in sample)==d['peak_tasks']
    assert max(int(x['rss_kib']) for x in sample)==d['sampled_peak_kib']
    assert max(int(x['tasks_with_cpu']) for x in sample)==d['peak_active']
    for x in sample[1:-1]:
        assert int(x['threads_on_cpuset'])==int(x['os_tasks']),(tag,x)
    util=(d['user_s']+d['system_s'])/d['wall_s']
    assert 0<util<cores*1.05+.05,(tag,util)
    start,end=map(datetime.fromisoformat,(d['started'],d['ended']))
    assert 0<(end-start).total_seconds() and abs((end-start).total_seconds()-d['wall_s'])<10
    return dict(tag=tag,logical_cpus=cores,physical_cores=cores,configured=cores,os_tasks_peak=d['peak_tasks'],
        tasks_with_cpu_peak=d['peak_active'],mean_cpus=round(util,4),wall_s=round(d['wall_s'],4),
        peak_sampled_gib=round(d['sampled_peak_kib']/2**20,3),samples=len(sample),
        start_available_gib=round(d['max_mib_before']/1024,3),limit_address_space_gib=d.get('limit_address_space_gib'),
        started=d['started'],ended=d['ended'],exe_sha256=d['binary_sha256'])

def check_build(data,scheme,tag):
    info=read(data/(tag+'.json'))
    locks=read(ROOT/'locks.json')
    exe=info['binary_sha256']
    env=info['env']
    def locked(meta,path):
        assert meta['lock_sha256']==locks[path+'/Cargo.lock'],tag
    if scheme in HYPER:
        machine=(data/'machine.txt').read_text()
        values={p:h for h,p in re.findall(r'^([0-9a-f]{64})  (\S+)$',machine,re.M)}
        assert values['src/interleave.c']==sha(ROOT/'interleave.c')
        assert values['src/Cargo.lock']==read(ROOT/'sources.json')['Cargo.lock']
        assert values['hf/Cargo.lock']==locks['hf/Cargo.lock']
        assert exe==values['hf/target/release/bench']
    elif scheme in FIXED:
        m=read(data/('basefold.json' if scheme=='basefold' else 'native.json'))
        assert m['sources_sha256']==sha(ROOT/'sources.json')
        assert m['lock_sha256']==read(ROOT/'sources.json')['Cargo.lock']
        assert m['flags']=='-C target-cpu=native'
        if scheme=='basefold':
            assert exe==m['executable']
            assert env['BASEFOLD_NUM_QUERIES']=='740' and env['BASEFOLD_LOG_RATE']=='1'
            assert env['BASEFOLD_BASECODE_ROUNDS']=='6' and env['BASEFOLD_RS_BASECODE']=='true'
        else:assert exe==m['binaries']['quasar' if scheme=='qcached' else scheme]
    elif scheme=='spinfold':
        spinfold_audit.check_build(data,tag)
    elif scheme.startswith('spin-'):
        m=read(data/'spin-build.json')
        assert m['executable_sha256']==exe and m['driver_sha256']==sha(ROOT/'drivers/spin/spin_pcs.cpp')
        assert m['build_py_sha256']==sha(ROOT/'drivers/spin/build.py') and m['runner_sha256']==sha(ROOT/'spin_runs.py')
        assert m['revision']==read(ROOT/'revisions.json')['spin-src'][1]
        assert m['upstream_sha256']=='2c562c7b8a275499a5405a59ea1bd6a9c5dd03b98c07541fefd2589fae01c518'
        assert m['blake3_crate_sha256']=='0aa83c34e62843d924f905e0f5c866eb1dd6545fc4d719e803d9ba6030371fce'
        assert info['limit_address_space_gib']==100 and env['OMP_DYNAMIC']=='FALSE'
        expected,=[argv for key,argv,w in spin_runs.cases() if key==tag]
        assert info['argv']==expected and scheme=='spin-'+expected[1]
    elif scheme in GUST:
        m=read(data/'gust.json')
        locked(m,'Gust')
        assert m['rev']==gust_runs.rev and m['executable']==exe,tag
    elif scheme in GOLD:
        name='sift' if scheme in rs_runs.SIFT else 'ReedWeave'
        locked(read(data/'rs.json')[name],name)
    elif scheme=='tensor-binius':
        m=read(data/'classic.json')
        locked(m,'classic')
        assert m['driver']==sha(ROOT/'drivers/classic/tensor_boolean.rs') and m['executable']==exe
    elif scheme.startswith('p3-'):
        m=read(data/'boolean.json')
        locked(m,'binary/boolean')
        assert m['driver_sha256']==sha(ROOT/'drivers/boolean/src/main.rs')
        cfg=m['config_check']
        assert 'security_bits: 100' in cfg and 'query_grinding: 16' in cfg
        assert 'SecurityLevelExceedsFieldCapacity { security_level: 100, max: 94 }' in cfg
        assert 'log_inv_rate: 1, pow_bits: 0, security_level: 94' in cfg
        assert m['executable']==exe
    elif scheme.startswith('la-') or scheme=='bitz':
        name='lattice' if scheme.startswith('la-') else 'BitZ-PoC'
        m=read(data/'additional.json')[name]
        locked(m,name)
        assert m['executable']==exe
        if name=='lattice':assert env['BENCH_CPU']=='3'
        else:
            bits=int(tag.split('-')[1])
            assert env['BITZ_LIG_PROFILE']=='custom:1:4'
            assert env['BITZ_BENCH_SHAPES']==f'{(bits+7)//2}:{(bits-7)//2}:1'
            assert str(env['BITZ_BENCH_FILL'])==str(env['BITZ_BENCH_REPS'])=='1'
    else:
        m=read(data/'binary.json')
        if scheme=='ligerito':
            assert exe==m['julia_sha256']
            assert m['julia_driver']==sha(ROOT/'ligerito.jl')
            assert m['julia_manifest']==locks['binary/julia/source/Manifest.toml']
            return
        dirs={'castor':'Castor','binary-hyperfold':'binary-hyperfold','flock':'upstream-flock',
              'binius64':'binius2','bolt-xor':'bolt-rs','bolt32':'bolt-rs'}
        name=dirs[scheme]
        b=m['build'][name]
        locked(b,'binary/'+name)
        assert b['exe_sha256']==exe
        if scheme=='flock':
            assert env['FLOCK_PCS_M']=='37'
            assert m['flock_fast37']==sha(ROOT/'drivers/flock/m37_fast.toml')
            assert m['flock_driver']==sha(ROOT/'drivers/flock/pcs_full.rs')
        if scheme=='binius64':assert m['binius_driver']==sha(ROOT/'drivers/binius2/src/main.rs')
        if scheme=='binary-hyperfold':
            s,=read(data/'binary-schedule.json')
            p=s['params']
            assert [p[k] for k in ('mu','r','c','base_field_bits','ext_field_bits','security_bits')]==[30,8,2,128,128,100]
            args=info['argv']
            mode=args[args.index('--distance-mode')+1] if '--distance-mode' in args else 'analytic'
            expected={'primal-dual':('PrimalDual',2001), 'analytic':('Analytic',1281)}[mode]
            assert (p['distance_mode'],s['queries'])==expected and p['matrix_kind']=='Specialized'
            assert s['mu_0']==9 and s['k'][-1]==2**30 and s['n'][-1]==2**31

def check_schedule(log):
    d,=re.findall('^QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,(.*)',log,re.M)
    d=json.loads(d)
    assert d['witness_size']==1<<30 and d['extension_columns']==64
    assert not d['cross_instance_accumulator_update_measured']
    lengths=[2**k for k in (24,18,12,6,0)]
    assert d['qa_message_lengths_top_to_bottom']==lengths
    assert d['qa_codeword_lengths_top_to_bottom']==[2*m for m in lengths]
    assert d['qa_indices_top_to_bottom']==[2]*5 and 'direct_interleaved' in log
    series=lambda name:re.search(r'\b'+name+r'=([^ ]+?)(?: |\r?$)',log,re.M)[1].split('/')
    deltas=series('qa_selected_distances_top_to_bottom')
    assert deltas==series('effective_distances_top_to_bottom') and len(deltas)==5
    counts=list(map(int,series('queries_top_to_bottom')))
    assert counts==[488,458,432,128,2]
    rows=[]
    for m,q,d in zip(lengths,counts,deltas):
        radius=(Fraction(d)-Fraction(1,10**12))/3-Fraction(1,10**5)
        assert 0<radius<Fraction(d)/3
        assert q==min(2*m,math.ceil(-100/math.log2(1-float(d)/3)))
        if q<2*m:assert (1-radius)**q<=Fraction(1,2**100)
        rows.append(dict(message=m,rows=2*m,queries=q,delta=d,full=q==2*m,strict_radius=float(radius)))
    return rows

def hf_rows(data,tag):
    protocol,backend=tag.split('-')
    trials=list(csv.DictReader((data/(tag+'.csv')).read_text().splitlines(keepends=True)))
    assert len(trials)==3
    out=[]
    for i,r in enumerate(trials,1):
        assert r['field']=='M127' and r['backend'].lower()==backend and r.get('protocol','hyperfold')==protocol
        assert r['matrix']=='specialized' and r['setup_per_trial']=='true'
        assert [int(r[k]) for k in ['mu','threads','r','c','repetition','extension_degree']]==[30,32,8,2,i,2]
        if protocol=='beep':assert r['beep_profile']=='min'
        cm,b,n=map(int,(r['commitment_bytes'],r['eval_proof_bytes'],r['proof_size_bytes']))
        assert b+cm==n
        c,o,s,v,f=[float(r[k+'_ms'])/1000 for k in ['commit','open','setup','verify','forward_release']]
        assert abs((c+o+v+f)*1000-float(r['online_total_ms']))<0.01
        out.append(dict(rep=i,setup_s=s,first_s=s+c+o,commit_s=c,open_s=o,prover_s=c+o,
            verifier_ms=v*1000,cm_bytes=cm,proof_bytes=b,native_bytes=n,release_s=f,queries=int(r['queries'])))
    return out

def local(log,name,i):
    ev=0 if name=='qa64' else float(re.search(r'^claim_prepare_s=([0-9.]+)$',log,re.M)[1])
    assert name=='qa64' or ev>0
    if name=='basefold':
        assert 'actual_rayon_workers=32' in log
        claim=re.search(r'^monomial_claim=([0-9a-f]{32})$',log,re.M)[1]
        fields,=re.findall('^BASEFOLD_N30,(.*)$',log,re.M)
        s,c,o,v,b,h,ok=fields.split(',')
        assert ok=='true'
        s,c,o,v=map(float,(s,c,o,v))
        return dict(rep=i,claim=claim,claim_prepare_s=ev,with_claim_s=ev+c+o,setup_s=s,commit_s=c,open_s=o,prover_s=c+o,first_s=s+c+o,
                    proof_bytes=int(b),verifier_ms=v*1000,proof_hash=h)
    d=native.decode(name,log)
    return dict(rep=i,claim=d['claim'],claim_prepare_s=ev,with_claim_s=ev+d['prover_s'],setup_s=d['setup_s'],commit_s=d['commit_s'],open_s=d['open_s'],
        prover_s=d['prover_s'],first_s=d['setup_prover_s'],proof_bytes=d['proof_bytes'],verifier_ms=1000*d['verify_s'],
        proof_hash=d['proof_hash'],cm_hash=d.get('cm_hash'))

def annotate_load(data,procs):
    """Use the most complete passive trace. Leave missing intervals blank."""
    traces=[]
    for path in sorted(data.glob('load-*.csv')):
        # Load traces are optional. They sample busy logical CPUs from /proc/stat.
        with path.open() as f:
            rows=list(csv.DictReader(f))
        if not rows:continue
        assert all(0<=float(r['busy_siblings'])<=32 and float(r['interval_s'])>0 for r in rows)
        traces.append((path.name,[r for r in rows if None not in r.values()]))
    for p in procs:
        if p['physical_cores']!=32:continue
        picks=[]
        for f,series in traces:
            values=[r for r in series if p['started']<=r['utc']<=p['ended']]
            if values:picks.append((len(values),f,values))
        if picks:
            n,f,rows=max(picks)
            p.update(host_trace=f,host_samples=n,
                sibling_busy_cpus=round(st.mean(float(r['busy_siblings']) for r in rows),3),
                cpu_context_s=round(min(p['wall_s'],sum(float(r['interval_s']) for r in rows)),2))

def collect(data=ROOT/'data',strict=True):
    if not __debug__:raise SystemExit('Use Python without -O.')
    processes={}
    allrows=[]
    schedules=[]
    refs=profiles()
    def add(tag,scheme,k,rows,bits,scope='pcs'):
        if tag not in processes:
            processes[tag]=receipt(data,tag)
            check_build(data,scheme,tag)
        for r in rows:
            assert r['rep'] in (0,1,2,3)
            if r.get('prover_s') is not None:
                assert min(r['prover_s'],r['proof_bytes'],r['verifier_ms'])>0
                if r.get('commit_s') is not None:
                    assert min(r['commit_s'],r['open_s'])>0
                    assert abs(r['commit_s']+r['open_s']-r['prover_s'])<.00001
            else:assert scheme.startswith('bolt') and r['commit_s']>0
            allrows.append(dict(tag=tag,scheme=scheme,k=k,element_bits=bits,input_bytes=2**k*bits//8,
                       scope=scope,workers=processes[tag]['configured'],**r))
    def ready(tag):
        if strict:assert (data/(tag+'.json')).is_file(),tag
        return (data/(tag+'.json')).is_file()
    for tag in HYPER:
        if not ready(tag):continue
        rows=hf_rows(data,tag)
        add(tag,tag,30,rows,128)
        assert all(r['native_bytes']==refs[tag]['total_bytes'] for r in rows)
    for name in FIXED:
        for i in range(4):
            tag=f'{name}-{i}'
            if not ready(tag):continue
            log=(data/(tag+'.log')).read_text()
            meta=read(data/(tag+'.json'))
            if name!='basefold':
                assert all(meta['env'][k]==str(v) for k,v in native.config(name).items())
            if name=='qa64':schedules.append(check_schedule(log))
            add(tag,name,30,[local(log,name,i)],128)
    if schedules:assert all(u==schedules[0] for u in schedules)
    assert len({r['claim'] for r in allrows if 'claim' in r})<=1
    for group in [('b3','direct','owned'),('quasar','qcached'),('qa64',),('basefold',),('ligero',),('brakedown',)]:
        keys={(r['proof_hash'],r.get('cm_hash'),r['proof_bytes']) for r in allrows if r['scheme'] in group}
        assert len(keys)<=1,(group,keys)
    for name in BINARY:
        if name=='bitz':
            for k in (31,33,35):
                for i in range(4):
                    tag=f'bitz-{k}-{i}'
                    if ready(tag):add(tag,name,k,[extra_runs.bitz(tag,data)],1,'integer')
            continue
        one=name in ['castor','binary-hyperfold','ligerito']
        for i in ([None] if one else range(4)):
            k,bits=(37,1) if name in ('flock','p3-whir','p3-fri','tensor-binius','binius64') else (32,32) if name.startswith('bolt') else (30,128)
            tag=name if one else f'{name}-{i}'
            if not ready(tag):continue
            if name.startswith('p3-'):rows=[boolean_runs.decode(tag,data)]
            elif name=='tensor-binius':rows=[classic_runs.decode(tag,data)]
            else:rows=binary_runs.rows(tag,data)
            if name=='castor':assert all(t['native_bytes']==refs[name]['total_bytes'] for t in rows)
            if name=='binary-hyperfold':
                # The published run uses primal-dual. The analytic check is separate.
                if strict:
                    assert all(t['distance_mode']=='PrimalDual' for t in rows)
                    assert all(t['native_bytes']==refs[name]['total_bytes'] for t in rows)
                assert all(t['native_bytes']==t['cm_bytes']+t['proof_bytes'] and
                           t['wire_open_bytes']>=t['proof_bytes']>0 for t in rows)
            scope={'ligerito':'encoding','binius64':'trace'}.get(name,'commit_only' if name.startswith('bolt') else 'pcs')
            add(tag,name,k,rows,bits,scope)
    spin_primary=[]
    for tag,argv,cores in spin_runs.cases():
        if (int(argv[2]),int(argv[3]),cores)!=spin_runs.PRIMARY or not ready(tag):continue
        d=spin_runs.decode((data/(tag+'.log')).read_text(),argv,cores)
        spin_primary.append(d)
        row={k:d[k] for k in ('setup_s','commit_s','open_s','prover_s','verifier_ms','claim','cm_hash','proof_hash','proof_bytes')}
        row.update(rep=d['trial'],cm_bytes=32,wire_open_bytes=d['proof_bytes'],native_bytes=d['proof_bytes']+32,
                   claim_prepare_s=d['claim_s'],with_claim_s=d['claim_s']+d['prover_s'],first_s=d['setup_s']+d['prover_s'])
        add(tag,'spin-'+d['profile'],d['log_bits'],[row],1)
    spin_runs.compare(spin_primary)
    if strict:assert len(spin_primary)==8 and (data/'spin.done').is_file()
    turbo={d['trial']:d for d in spin_primary if d['profile']=='turbo'}
    for tag,argv in spinfold_runs.cases():
        if argv[1]!='spinfold' or argv[5]!=str(spinfold_runs.KS[0]) or not ready(tag):continue
        d=spinfold_runs.decode(read(data/(tag+'.log')),argv)
        row=spinfold_audit.primary_row(d,turbo[d['trial']])
        add(tag,'spinfold',d['log_bits'],[row],1)
    if strict:assert (data/'spinfold.done').is_file()
    for name in GUST:
        for k in [24,26,28]:
            for i in (range(4) if 'binary' in name else [None]):
                tag=f'{name}-{k}'+('' if i is None else f'-{i}')
                if ready(tag):add(tag,name,k,gust_runs.decode(tag,data),128)
    for k in [18,20,22,24]:
        tag=f'labinius-{k}'
        if ready(tag):
            for name,r in zip(['la-clear','la-bd'],extra_runs.la(tag,data)):add(tag,name,k,[r],162,'lattice')
    for name in GOLD:
        for i in (range(4) if name in rs_runs.SIFT else [None]):
            tag=name if i is None else f'{name}-{i}'
            if ready(tag):
                run=read(data/(tag+'.json'))
                s=name in rs_runs.SIFT
                expected=read(data/'rs.json')['sift' if s else 'ReedWeave']['executables']
                assert run['binary_sha256']==expected['main' if s else name+'-bench']
                add(tag,name,30,rs_runs.decode(tag,data),64,'pcs' if s else 'univariate')
    procs=sorted(processes.values(),key=lambda r:r['started'])
    assert all(a['ended']<=b['started'] for a,b in zip(procs,procs[1:]))
    assert all(r['input_bytes']==2**34 for r in allrows if r['scheme'] not in (*GUST,*GOLD,'la-clear','la-bd','bitz'))
    annotate_load(data,procs)
    primary=[r for r in allrows if r['rep']!=0]
    if strict:
        for name in (*HYPER,*FIXED,*BINARY,*GUST,*GOLD,'spin-imt','spin-turbo','spinfold'):
            for k in ([24,26,28] if name in GUST else [31,33,35] if name=='bitz' else [None]):
                assert sorted(r['rep'] for r in primary if r['scheme']==name and (not k or r['k']==k))==[1,2,3],name
        assert all((data/(f+'.done')).exists() for f in ['hf','native','bf','binary','gust','boolean','additional','rs','classic'])
    return primary,procs,(schedules[0] if schedules else [])

if __name__=='__main__':
    a,p,q=collect(strict=False)
    print(len(a),'measured samples,',len(p),'audited processes,',len(q),'levels')
    for n in (*HYPER,*native.order,'basefold',*BINARY,*GOLD,'spinfold'):
        rows=[r for r in a if r['scheme']==n]
        if rows:print(n,len(rows),stats(rows)['prover_s'])
