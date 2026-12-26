"""Parse single-run receipts from local M127 drivers."""
import csv,hashlib,json,re

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def parse(s,n,t,log):
    def val(pattern):
        m=re.findall('^'+pattern,log,re.M)
        if len(m)!=1: raise ValueError((pattern,len(m)))
        return m[0]
    digest=''
    if s.startswith('qa'):
        d=json.loads(val('QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,(.*)'))
        assert d['accepted'] and d['canonical_proofs_parsed_before_verification'] and d['threads']==t
        assert d['log_witness']==n and d['field']=='Mersenne127' and d['query_security_bits']==100
        assert d['extension_columns']==int(s[2:]) and set(d['qa_indices_top_to_bottom'])=={2}
        c,o,p,v,b=(d[k] for k in ['commit_s','opening_decide_s','prover_s','verifier_s','proof_bytes'])
        setup=float(val(r'setup_completed time=([0-9.]+)s'))
        digest=d['proof_blake3']
        assert abs(p-c-o)<4e-9
    else:
        b=int(val(r'proof size: (\d+) bytes'))
        setup=float(val(r'setup time: ([0-9.]+) s'))
        if s=='brakedown':
            assert val('verify result: (.*)')=='true' and int(val('polynomial length: (.*)'))==2**n
            c,o,v=[float(val(phase+r' time: ([0-9.]+) s')) for phase in ['commit','open','verify']]
            p=c+o
        else:
            # Each driver asserts proof acceptance before emitting its final row.
            row=val(('LIGERO_QA' if s=='ligero' else 'QUASAR')+'_CSV,(.*)').split(',')
            assert int(row[1])==2**n and row[6]=='measured_end_to_end'
            assert abs(float(row[4])*1024-b)<0.01
            if s=='quasar': assert row[12]=='249' and row[15:19]==['mersenne127',str(t),'100','2']
            c,o=float(row[2]),float(row[3])
            v=float(row[5])/1000
            p=c+o
    assert min(c,o,v,b,p)>0
    return dict(scheme=s,log_n=n,workers=t,setup_s=setup,commit_s=c,open_s=o,prover_s=p,
                setup_prover_s=setup+p,proof_bytes=b,verify_s=v,accepted=True,proof_hash=digest)

def write_csv(f,rows):
    with f.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

