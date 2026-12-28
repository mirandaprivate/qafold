"""Join phase timings and projections without creating synthetic trial records."""
import math, statistics
from pathlib import Path
import audit, project, check_profiles, rs_reference
from audit import ROOT, write_csv

MIB=1<<20
NAMES={
 'qa64':'QAFold (t = 64)', 'direct':'Ligero-QA, shared WHT', 'owned':'Ligero-QA, owned input',
 'b3':'Ligero-QA, buffered', 'ligero':'Ligero-QA, BLAKE2s', 'brakedown':'Brakedown',
 'basefold':'BaseFold-RS',
 'hyperfold-qa':'HyperFold-QA','beep-qa':'HyperFold-QA, BEEP',
 'hyperfold-rs':'HyperFold-RS','beep-rs':'HyperFold-RS, BEEP',
 'gust-m127-inflated':'Gust-QA, inflated','gust-m127-fixed':'Gust-QA, fixed',
 'brakingbase':'BrakingBase',
 'flock':'Flock','tensor-binius':'Binius TensorPCS','p3-whir':'Boolean WHIR','p3-fri':'FRI-Binius (94 bits)',
 'castor':'Castor', 'binary-hyperfold':'Binary HyperFold',
 'spinfold':'SPINFold',
 'spin-imt':'SPIN-Brakedown, IMT','spin-turbo':'SPIN-Brakedown, Turbo',
 'gust-binary128-inflated':'Gust Add-RS, inflated','gust-binary128-fixed':'Gust Add-RS, fixed',
 'bitz':'BitZ','la-clear':'LaBinius, clear','la-bd':'LaBinius, bit dropping',
 'sift-2':'Sift, rate 1/2','sift-4':'Sift, rate 1/4',
 'deepfold':'DeepFold','whir':'WHIR', 'zeromorph_fri':'Zeromorph-FRI',
 'reedweave-ub':'ReedWeave-UB', 'reedweave-jb':'ReedWeave-JB',
 'ligerito':'Ligerito, encoding','binius64':'Binius64, trace',
 'facs-brakedown':'FACS-Brakedown','facs-qa':'FACS-QA',
 'tensorswitch-brakedown':'TensorSwitch-Brakedown','tensorswitch-qa':'TensorSwitch-QA',
 'bolt-xor':'Bolt-max','bolt32':'Bolt-min','lightning':'Lightning','blaze':'Blaze64'
}
SECTIONS={
 'm127':['qa64','direct','owned','b3','ligero','brakedown','basefold',
         'hyperfold-qa','beep-qa','hyperfold-rs','beep-rs','gust-m127-inflated','gust-m127-fixed','brakingbase'],
 'binary':['spinfold','flock','tensor-binius','p3-whir','p3-fri','spin-imt','spin-turbo','castor','binary-hyperfold','gust-binary128-inflated','gust-binary128-fixed'],
 'other':['bitz','la-clear','la-bd','sift-2','sift-4','deepfold','whir','zeromorph_fri'],
 'context':['reedweave-ub','reedweave-jb','ligerito','binius64','facs-brakedown','facs-qa',
            'tensorswitch-brakedown','tensorswitch-qa','bolt-xor','bolt32','lightning','blaze']
}
# The six-trial studies supply these rows directly to pcs_comparison.
PAIRED = {'qa64','direct','spinfold','spin-imt','spin-turbo','castor'}
BASELINES = {group:[k for k in keys if k not in PAIRED] for group,keys in SECTIONS.items()}
ORDER=sum(BASELINES.values(),[])
assert len(ORDER)==len(set(ORDER))==len(NAMES)-len(PAIRED) and set(ORDER)==set(NAMES)-PAIRED
# A packed symbol is a native input, even when the equivalent payload contains 2^37 bits.
def specs(n):
    if n.startswith('bolt'):return 'B32',32,32
    if n in ('spinfold','spin-imt','spin-turbo','flock','tensor-binius','p3-whir','p3-fri','bitz','binius64'):return 'bit',1,37
    if n.startswith('la-'):return 'B162',162,37-math.log2(162)
    if n in ('castor','binary-hyperfold','ligerito') or n.startswith('gust-binary'):return 'B128',128,30
    if n=='blaze':return 'word64',64,31
    if n in (*audit.GOLD,'deepfold'):return 'Gold',64,30
    if n=='lightning':return 'uint64',64,30
    if n=='whir':return 'F192',192,30
    if n=='zeromorph_fri':return 'FFT128',128,30
    return 'M127',128,30

def size_basis(n):
    if n in rs_reference_controls or n=='binius64':return 'native commitment-inclusive bytes'
    if n=='tensor-binius':return 'component bytes checked against native proof_size, excludes Merkle cap'
    if n=='ligerito':return 'native components less initial commitment'
    if n.startswith('facs-'):return 'reduction only, excludes terminal accumulator witness'
    if n.startswith('tensorswitch-'):return 'modeled query and terminal workload'
    if n=='lightning':return 'prototype formula, resident codeword'
    if n.startswith('bolt'):return 'unavailable'
    if n=='blaze':return 'prototype proof only, verifier acceptance unchecked'
    if n.startswith('la-'):return 'native opening components rounded to 0.1 KiB'
    if n in ('whir','deepfold','zeromorph_fri','brakingbase'):return 'archived transcript bytes'
    return 'opening excluding initial commitment'

rs_reference_controls=('reedweave-ub','reedweave-jb')
def merged(strict=True,data=ROOT/'data'):
    fresh,procs,schedule=audit.collect(data=data,strict=strict)
    archived=audit.extract_archive.parse()
    names={r['scheme'] for r in fresh}
    assert not names.intersection(t['scheme'] for t in archived)
    for r in fresh+archived:
        n=r['scheme']
        label,bits,target=specs(n)
        assert r.get('element_bits',bits)==bits
        raw=2**r['k']*bits//8
        assert r.get('input_bytes',raw)==raw
        r.update(origin='fresh' if n in names else 'archive',representation=label,
                 input_bytes=raw,element_bits=bits,target_k=target)
    allrows=fresh+archived
    assert {r['scheme'] for r in allrows} <= set(ORDER)
    estimates,diag=project.project(allrows,strict)
    target_rows={}
    anchors=[]
    for group,keys in BASELINES.items():
        for n in keys:
            d=[r for r in allrows if r['scheme']==n]
            if not d and not strict:continue
            assert d,n
            assert len({t['workers'] for t in d})==1
            assert len({(t['k'],t['rep']) for t in d})==len(d)
            label,bits,k=specs(n)
            for x in sorted({t['k'] for t in d}):
                rs=[t for t in d if t['k']==x]
                assert x<=k
                anchors.append(dict(scheme=n,k=x,workers=rs[0]['workers'],origin=rs[0]['origin'],**audit.stats(rs)))
            if n in project.TARGET:
                if n not in estimates and not strict:continue
                r=dict(estimates[n])
                r['fit_k']=' '.join(map(str,sorted({t['k'] for t in d})[-3:]))
                assert r['k']==k and all(t['k']<k for t in d)
            else:
                assert all(t['k']==k for t in d),n
                r=dict(scheme=n,k=k,status='measured',workers=d[0]['workers'],**audit.stats(d))
                if strict:assert r['reps']==(1 if n=='facs-brakedown' else 3),n
            if n=='blaze':
                # The Blaze driver did not check acceptance.
                r['verifier_ms']=None
            r.update(label=NAMES[n],group=group,origin=d[0]['origin'],scope=d[0]['scope'],
                representation=label,element_bits=bits,input_gib=2**k*bits/2**33,size_basis=size_basis(n))
            r['proof_mib']=r['proof_bytes']/MIB if r.get('proof_bytes') is not None else None
            target_rows[n]=r
    for n in ('flock','bitz'):
        if n in target_rows:
            target_rows[n]['peak_os_threads']=max(p['os_tasks_peak'] for p in procs if p['tag'].startswith(n+'-'))
    if strict:assert set(target_rows)==set(ORDER)
    return target_rows, allrows, procs, schedule, anchors, diag

def compare(refs,records):
    """Match means to means. Keep published and measured communication conventions separate."""
    result=[]
    upstream=check_profiles.check()
    def add(n,src,stat,refp,refv,refkib,localp,localv,localkib,exponent=30):
        result.append(dict(scheme=n,k=exponent,source=src,stat=stat,reference_prover_s=refp,local_prover_s=localp,
              delta_pct=100*(localp/refp-1),reference_verify_ms=refv,local_verify_ms=localv,
              reference_including_commit_kib=refkib,local_including_commit_kib=localkib,
              verifier_delta_pct=100*(localv/refv-1),communication_delta_pct=100*(localkib/refkib-1)))
    for n,r in upstream.items():
        if n not in refs:continue
        samples=[t for t in records if t['scheme']==n]
        if n in check_profiles.TABLE4:
            _,_,p,v,k=check_profiles.TABLE4[n]
            add(n,'HyperFold paper, Table 4','mean',p,v,k,refs[n]['mean_s'],
                statistics.mean(t['verifier_ms'] for t in samples),refs[n]['native_bytes']/1024)
        if n=='binary-hyperfold':
            label='sum of stage medians'
            localp=refs[n]['commit_s']+refs[n]['open_s']
            localv=refs[n]['verifier_ms']
        else:
            label='sum of stage means'
            localp=refs[n]['mean_s']
            localv=statistics.mean(t['verifier_ms'] for t in samples)
        add(n,'author CSV',label,r['prover_s'],r['verifier_ms'],r['total_bytes']/1024,
            localp,localv,refs[n]['native_bytes']/1024)
    for n,r in rs_reference.reference().items():
        if n not in refs:continue
        add(n,'author results','median',r['prover_ms']/1000,r['verifier_ms'],r['total_kib'],
            refs[n]['prover_s'],refs[n]['verifier_ms'],refs[n]['native_bytes']/1024)
    # LaBinius Table 1 (ePrint 2026/2103), right panel. Times in ms, sizes in KiB.
    # The paper prints C and pi separately. Match its nonrecursive variant-selection
    # rule at the measured sizes, never compare these rows to the 16 GiB projections.
    for exponent,(c,o,v,cm,opening) in {
            22:(164.7,44.8,2.7,1174.5,1394.9),
            24:(636.0,167.3,6.7,2430.0,2927.3)}.items():
        group=[r for r in records if r['scheme'] in ('la-bd','la-clear') and r['k']==exponent]
        if not group:continue
        assert {r['scheme'] for r in group}=={'la-bd','la-clear'} and len(group)==2
        chosen=min(group,key=lambda r:(r['native_bytes'],r['scheme']!='la-clear'))
        assert chosen['workers']==1
        add(chosen['scheme'],'LaBinius paper, Table 1','sum of stage medians',(c+o)/1000,v,cm+opening,
            chosen['prover_s'],chosen['verifier_ms'],chosen['native_bytes']/1024,exponent)
    return result

def export(out,strict=True,data=ROOT/'data'):
    table,records,procs,levels,anchors,diag=merged(strict=strict,data=data)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'trials.csv',records)
    write_csv(out/'processes.csv',procs)
    write_csv(out/'measured.csv',anchors)
    write_csv(out/'projection-diagnostics.csv',diag)
    write_csv(out/'comparison.csv',list(table.values()))
    ref=compare(table,records)
    write_csv(out/'reference-check.csv',ref)
    return table,diag,ref,procs
