"""Read the comparison logs and the input sizes used in the extrapolation table."""
import hashlib, json, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'archive'
SIZES={'brakingbase':[22,24,26],'zeromorph_fri':[22,24,26],
       'deepfold':[24,26,28],'blaze':[24,26,28],'whir':[30]}
SUPP=['facs-qa','facs-brakedown','tensorswitch-brakedown','tensorswitch-qa']

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def parse(root=ARCHIVE):
    sys.path.insert(0,str(root))
    import collect_external as ext,collect_legacy_native as native
    records=[]
    def add(name,k,i,d):
        records.append(dict(scheme=name,k=k,rep=i,
             commit_s=float(d['commit_s']),open_s=float(d['open_s']),
             prover_s=float(d['prover_s']) if d.get('prover_s') else None,
             proof_bytes=int(d['proof_bytes']),verifier_ms=1000*float(d['verify_s']),
             size_basis=d['proof_bytes_basis'],scope=d.get('scope',ext.SCOPES.get(name)),
             workers=1 if name=='deepfold' else 32,source=f))
    for f,meta in json.loads((root/'sources.json').read_text()).items():
        assert digest(root/f)==meta['clean_sha256'],f
        if not f.endswith('.log'): continue
        log=(root/f).read_text()
        i=int(Path(f).stem.split('-')[-1])
        m=re.fullmatch(r'(.+)-(sweep|n\d+)-\d+.log',f)
        name=m[1]
        k=0 if m[2]=='sweep' else int(m[2][1:])
        if name in SIZES:
            assert re.search(r'Cpus_allowed_list:\s+0-15,24-39',log) and 'interleave:0-1' in log
            for n,d in ext.parse_trial(log,name,k,32):
                assert n in SIZES[name]
                add(name,n,i,d)
        elif name in SUPP:
            assert '/on-cores env ' in log and k==30
            if name.startswith('facs-'):
                assert 'SECURITY_BITS=95' in log and 'primary_threads=32' in log
            else:
                assert 'threads=32' in log and 'sizes=2^30..2^30' in log
            for d in native.parse_run(log,name,k):
                if 'excluding-decider' not in d['scheme']:add(name,k,i,d)
        else:
            assert name=='lightning' and 'OpenMP workers = 32' in log and re.search(r'Exit status:\s*0\b',log)
            assert 'poly_var=30' in log and 'COLUMN_NUMBER=4194304  ROW_NUMBER=256' in log
            def read(key):return int(re.search('^'+key+r' = (\d+)',log,re.M)[1])
            add(name,k,i,dict(commit_s=read('Total Commit time')/1000,
                 open_s=read('Open time')/1000,verify_s=read('Verifier time')/1000,
                 prover_s=(read('Total Commit time')+read('Open time'))/1000,
                 proof_bytes=read('Proof size bytes'),proof_bytes_basis='formula',scope='two_contractions_resident_codeword'))
    assert len(records)==sum(len(g)*3 for g in SIZES.values())-2+10+3
    return sorted(records,key=lambda r:(r['scheme'],r['k'],r['rep']))
