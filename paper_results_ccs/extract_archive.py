"""Extract selected receipts from the immutable earlier 32-core campaign."""
import csv, hashlib, json, re, sys, shutil
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'archive'
SIZES={'brakingbase':[20,22,24,26],'zeromorph_fri':[20,22,24,26],
       'deepfold':[20,22,24,26,28],'blaze':[20,22,24,26,28],'whir':[30]}
SUPP=['facs-qa','facs-brakedown','tensorswitch-brakedown','tensorswitch-qa']

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def extract(src):
    assert __debug__ and not ARCHIVE.exists()
    ARCHIVE.mkdir()
    inventory={}
    def export(f,short):
        out=ARCHIVE/short
        s=f.read_text()
        # Remove workstation and build-path identifiers. Preserve the measurement lines.
        s=re.sub(r'/home/[^/\s]+(?:/git/[^/\s]+)?','/work',s)
        s=re.sub(r'(/work)/baselines/pcs-[\w-]+/',r'\1/baselines/',s)
        s=re.sub(r'(/work/baselines/)[^ /]+/(?:release|debug)/',r'\1release/',s)
        # Optional host aliases are supplied by the original operator.
        for alias in sys.argv[2:]:
            assert re.fullmatch(r'[\w.-]+',alias)
            s=re.sub(r'(?i)\b'+re.escape(alias)+r'\b','host',s)
        out.write_text(s)
        inventory[short]=dict(source=str(f.relative_to(src)),input_sha256=digest(f),clean_sha256=digest(out))
    for name,grid in SIZES.items():
        for k in (grid[:1] if name=='brakingbase' else grid):
            root='external-memory-recovery' if name=='zeromorph_fri' and k==26 else 'external-recovery'
            for rep in range(1,2 if name=='deepfold' and k==28 else 4):
                f=('sweep' if name=='brakingbase' else f'n{k}')+f'-{rep}.log'
                export(src/'raw'/root/'legacy-external'/name/f,name+'-'+f)
    for name in SUPP:
        for rep in range(1,2 if name=='facs-brakedown' else 4):
            f=f'{name}-n30-{rep}.log'
            export(src/'raw/legacy-native'/name/f,f)
    for rep in range(1,4):
        f=f'lightning-n30-{rep}.log'
        export(src/'raw/lightning'/f,f)
    # Keep the parsing functions actually needed to replay the redacted logs.
    for f,parts in [
        ('collect_external.py',[(None,'def binius_metrics('),('def parse_trial(','def reused_builds(')]),
        ('collect_legacy_native.py',[(None,'OUTPUT_FIELDS ='),('NUMBER = r','def parse_brakedown('),
                                     ('def parse_facs(','def parse_qa_baseline('),('def parse_tensor(','def collect(')])]:
        orig=src/'scripts'/f
        text=orig.read_text()
        selected='\n'.join(text[text.index(a) if a else 0:text.index(b)] for a,b in parts)
        selected=re.sub(r'    elif scheme == "binius128":\n        values = .*?\n','',selected)
        selected=re.sub('    if scheme.startswith\\("qafold-"\\):.*?(?=    if scheme in \\("tensorswitch-qa")','',selected,flags=re.S)
        (ARCHIVE/f).write_text(selected)
        inventory[f]=dict(source=str(orig.relative_to(src)),input_sha256=digest(orig),clean_sha256=digest(ARCHIVE/f))
    (ARCHIVE/'sources.json').write_text(json.dumps(inventory,indent=2,sort_keys=True)+'\n')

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
            for n,d in ext.parse_trial(log,name,k,32):add(name,n,i,d)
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

def compare(recorded,src):
    # Cross-reference every unrounded number against the retained per-trial export.
    bykey={}
    for s in ['legacy-external-retry-trials','legacy-external-memory-trials','legacy-native-trials']:
        for d in csv.DictReader((src/'csv'/(s+'.csv')).read_text().splitlines(keepends=True)):
            name=d['scheme'].removesuffix('-including-decider')
            bykey[name,int(d['log_n']),int(d['trial'])]=d
    for r in recorded:
        if r['scheme']=='lightning': continue
        d=bykey[r['scheme'],r['k'],r['rep']]
        for k in ('commit_s','open_s','prover_s','proof_bytes'):
            assert abs(float(d[k])-r[k])<1e-8,(r,k)
        assert abs(float(d['verify_s'])*1000-r['verifier_ms'])<1e-7

if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else None
    if src and not ARCHIVE.exists():extract(src)
    records=parse()
    if src:compare(records,src)
    print('Validated',len(records),'historic trial rows from',len(set(r['source'] for r in records)),'redacted logs.')
