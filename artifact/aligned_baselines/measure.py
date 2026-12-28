"""One fixed CPU set, one fresh process per sample, balanced by reversal."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess

SEEDS = (0, 1, 2, 3, 1, 2, 3)
CPP = ('sf22','turbo18','imt18')
BINARY = (CPP, ('imt18','turbo18','sf22'), ('turbo18','sf22','imt18'))


def schedule(params):
    for i, seed in enumerate(SEEDS):
        order = BINARY[max(seed-1,0)]
        assert sorted(order)==sorted(CPP)
        for key in order[::-1] if i>3 else order:
            env = dict(RAYON_NUM_THREADS='32',OMP_NUM_THREADS='32',OMP_DYNAMIC='FALSE',
                       OMP_WAIT_POLICY='PASSIVE',LC_ALL='C')
            if key=='sf22':
                cmd = ['bin/sf-opt','spinfold','37',str(seed),'time','22','18','14']
            else:
                cmd = ['bin/sp-fast',key[:-2],'37','18',str(seed),'check' if i==0 else 'time']
            yield i,seed,key,'match-'+key+'-'+str(i),cmd,env


def measurement_signature(key, text):
    if key == 'qa64':
        m, = [json.loads(line.split(',', 1)[1]) for line in text.splitlines()
              if line.startswith('QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,')]
        assert m['accepted'] and m['threads']==32 and m['extension_columns']==64
        claim, = re.findall(r'statement point=\w+ value=(\w+)', text)
        root, = re.findall(r'commit_completed .*? root=(\w+)', text)
        return claim, root, m['proof_blake3'], m['proof_bytes'], m['prover_s']
    if key.startswith('lg'):
        root, digest, size = re.search(r'wire_root=(\w+) wire_blake3=(\w+) bytes=(\d+)', text).groups()
        claim, = re.findall(r'monomial_claim=(\w+)', text)
        row, = [line.split(',') for line in text.splitlines() if line.startswith('LIGERO_QA_CSV,')]
        assert 'matrix shape: 524288 x 2048' in text and 'queries: 463' in text
        assert 'actual_rayon_workers=32' in text and round(float(row[5])*1024)==int(size)
        return claim, root, digest, int(size), float(row[3])+float(row[4])
    m=json.loads(text)
    assert m['accepted'] and m.get('threads', m.get('workers')) == 32
    assert abs(m['prover_s']-m['open_s']-m['commit_s']) < 1e-6
    return m['claim'], m.get('commitment', m.get('cm_hash')), m['proof_hash'], m['proof_bytes'], m['prover_s']


def bind(cache, key, seed, signature):
    claim, root, digest, n, t = signature
    assert math.isfinite(t) and t>0 and n>0
    assert all(re.fullmatch('[a-f0-9]{'+str(m)+'}', value) for value,m in
               ((claim,32), (root,64), (digest,64)))
    instance = ('bit',seed) if key in CPP else ('M127',0)
    assert cache.setdefault(instance,claim)==claim
    assert cache.setdefault((key,instance),signature[:4])==signature[:4],(key,seed)


def activity():
    return {int(c[0][3:]): (sum(map(int,c[1:9])), sum(map(int,c[4:6])))
            for c in (line.split() for line in Path('/proc/stat').read_text().splitlines())
            if re.fullmatch(r'cpu\d+', c[0])}


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


def metadata(root, params):
    import observe
    sha = observe.sha
    bins = {c[0]:sha(c[0]) for *_, c, env in schedule(params)}
    for name in ('fast',):
        for f, h in json.loads(Path(name+'.json').read_text()).items():
            assert sha(root/name/f)==h, (name, f)
    assert params['ccs']['observe.py']==sha('observe.py')
    for f,h in params['binaries'].items():
        assert bins['bin/'+f]==h
    b = Path(os.environ['SPIN_BUILD'])
    for f,h in params['spin'].items():
        assert sha(b/f)==h
    assert params['host'] in Path('/proc/cpuinfo').read_text()
    return dict(binaries=bins, sources={k:sha(k) for k in
                ['fast.json','params.json','observe.py','measure.py','src/interleave','build.sh']},
                compiler_cpp=version('g++','--version'),
                kernel=version('uname','-r'), host=params['host'], flags='-O3 -march=native',
                cpus=observe.CPUS, limit_gib=144, spin=params['spin'], seeds=SEEDS)


def main():
    import observe
    assert __debug__
    root=Path.cwd()
    for key in os.environ:
        if key.startswith(('OMP_', 'QA_', 'QAFOLD_', 'SPINFOLD_', 'LIGERO_', 'GOMP_', 'RAYON_', 'SHORT_')):
            raise RuntimeError('Unset '+key)
    params = json.loads(Path('params.json').read_text())
    meta = metadata(root,params)
    data = observe.start()
    build = data/'build.json'
    info = json.dumps(meta,indent=2,sort_keys=True)+'\n'
    if build.exists():
        assert build.read_text() == info
    else:
        build.write_text(info)
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    resource.setrlimit(resource.RLIMIT_AS,(144<<30,hard))
    siblings = []
    for core in observe.CPUS:
        group=Path(f'/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list')
        c,=set(map(int,group.read_text().strip().split(',')))-{core}
        siblings.append(c)
    cache={}
    for i,seed,key,tag,cmd,env in schedule(params):
        log=data/(tag+'.log')
        receipt=log.with_suffix('.json')
        if not receipt.exists():
            start=activity()
            observe.run(tag,cmd,env,minimum=154,interval=.25)
            end=activity()
            def busy(group):
                return round(sum(1-(end[c][1]-start[c][1])/(end[c][0]-start[c][0]) for c in group),3)
            load=dict(cpus=busy(observe.CPUS),siblings=busy(siblings))
            log.with_suffix('.host').write_text(json.dumps(load,sort_keys=True)+'\n')
        m=json.loads(receipt.read_text())
        assert m['exit']==0 and m['binary_sha256']==meta['binaries'][cmd[0]]
        assert m['argv']==cmd and m['env']==env and m['log_sha256']==observe.sha(log)
        sig=measurement_signature(key,log.read_text())
        bind(cache,key,seed,sig)
        print(tag, round(sig[-1],6), sig[-2], flush=True)
    (data/'complete.txt').write_text(dt.datetime.now(dt.timezone.utc).isoformat()+'\n')


if __name__=='__main__':
    main()
