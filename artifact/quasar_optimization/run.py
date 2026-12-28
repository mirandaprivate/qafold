"""32 physical cores, one fresh process per run, no overlapping benchmarks."""
import datetime as dt
import json
import os
from pathlib import Path
import re
import resource
import shutil

import measure
import observe

def schedule(params):
    for trial in range(7):
        order = ('quasar', 'qafold')
        if trial in (3, 4, 5):
            order = order[::-1]
        for scheme in order:
            if scheme == 'qafold':
                env = dict(params['qa'])
            else:
                env = dict(params['quasar'], OMP_WAIT_POLICY='PASSIVE')
                if trial == 0:
                    env.update(QUASAR_CHECK='1', QUASAR_TIMING='1', QUASAR_WRITE_WIRE='wire/quasar')
            yield trial, scheme, f'{scheme}-{trial}', ['bin/'+scheme], env


def signature(name, text):
    if name == 'qafold':
        assert 'hash_suite=blake3' in text
        return measure.measurement_signature('qa64', text)
    assert ('hash_suite=blake3 outer=blake3 selector=blake3 transcript=blake3 '
            'basefold=blake3 table=blake3-xof64') in text
    assert 'actual_rayon_workers=32' in text
    assert 'basefold_log_rate=1 precomputed=false' in text
    assert name == 'quasar' and 'quasar_backend=panels_avx512ifma' in text
    assert 'basefold_backend=standard_encoding' in text
    assert 'basefold_merkle=inline_batched basefold_rounds=parallel basefold_verify=standard' in text
    claim, = re.findall(r'^monomial_claim=([0-9a-f]{32})$', text, re.M)
    root, = re.findall(r'^verified=true commitment_root=([0-9a-f]{64})$',text,re.M)
    digest, = re.findall(r'^wire_root=[0-9a-f]{64} wire_blake3=([0-9a-f]{64}) bytes=10418280$',text,re.M)
    row, = [line.split(',') for line in text.splitlines() if line.startswith('QUASAR_CSV,')]
    assert row[1:3] == ['$2^{30}$','1073741824'] and row[7:14] == [
        'measured_end_to_end','0.405714994634','492','256','4194304','8388608','249']
    assert row[16:]==['mersenne127','32','100','2','0','1','1']
    assert round(float(row[5])*1024)==10418280
    return claim, root, digest, 10418280, float(row[3])+float(row[4])


def check_wire():
    proof = Path('wire/quasar')
    assert proof.stat().st_size == 10418280
    record = dict(bytes=proof.stat().st_size, sha256=observe.sha(proof))
    Path('data/wire.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')


def main():
    import build
    if not __debug__:
        raise SystemExit('Enable assertions.')
    for key in os.environ:
        if key.startswith(('OMP_','QA_','QAFOLD_','QUASAR_','BASEFOLD_', 'RAYON_', 'SHORT_',
                           'GOMP_', 'LOG_WITNESS', 'LOG_MIN_SIZE', 'LOG_MAX_SIZE', 'LOG_STEP')):
            raise RuntimeError('Unset '+key)
    build.check_sources()
    meta = json.loads(Path('build.json').read_text())
    assert meta['sources'] == observe.sha('sources.json')
    assert meta['interleave'] == observe.sha('src/interleave')
    assert meta['cpus'] == observe.CPUS
    for name, digest in meta['binaries'].items():
        assert observe.sha('bin/'+name)==digest
    data = observe.start()
    params = json.loads(Path('params.json').read_text())
    for f in ('build.json','sources.json','params.json'):
        path = data/f
        if not path.exists():
            shutil.copyfile(f,path)
        assert path.read_bytes()==Path(f).read_bytes()
    resource.setrlimit(resource.RLIMIT_AS,(144 << 30,resource.getrlimit(resource.RLIMIT_AS)[1]))
    siblings = []
    for c in observe.CPUS:
        group = Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list')
        sibling, = set(map(int,group.read_text().strip().split(',')))-{c}
        siblings.append(sibling)
    assert params['quasar']['QUASAR_FAST_PROVER']=='0'
    seen = {}
    for trial,scheme,label,argv,env in schedule(params):
        log=data/(label+'.log')
        path=log.with_suffix('.json')
        if not path.exists():
            start = measure.activity()
            observe.run(label,argv,env,minimum=154,interval=.25)
            end = measure.activity()

            def busy(group):
                return round(sum(1-(end[c][1]-start[c][1])/(end[c][0]-start[c][0]) for c in group),3)

            log.with_suffix('.host').write_text(json.dumps(
                dict(cpus=busy(observe.CPUS),siblings=busy(siblings)),sort_keys=True)+'\n')
        receipt=json.loads(path.read_text())
        assert receipt['exit']==0 and receipt['binary_sha256']==meta['binaries'][Path(argv[0]).name]
        assert receipt['argv']==argv and receipt['env']==env and receipt['log_sha256']==observe.sha(log)
        sig=signature(scheme,log.read_text())
        assert seen.setdefault('claim',sig[0])==sig[0]
        assert seen.setdefault(scheme,sig[:4])==sig[:4]
        if trial==0 and scheme!='qafold':
            assert 'reject_claim=true reject_column=true reject_batch=true reject_fold=true restored=true' in log.read_text()
            check_wire()
        print(label,'P',round(sig[-1],6),'proof',sig[-2],flush=True)
    (data/'complete.txt').write_text(dt.datetime.now(dt.timezone.utc).isoformat()+'\n')


if __name__=='__main__':
    main()
