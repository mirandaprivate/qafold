"""Use a fresh process per sample and reverse each block to balance order."""
import datetime as dt
import json
import os
from pathlib import Path
import resource
import shutil

import measure
import observe

ORDERS = (('current','shared'),('shared','current'),('shared','current'))


def schedule(params):
    for trial in range(7):
        order = ORDERS[max(trial-1,0)%3]
        for name in order[::-1] if trial>3 else order:
            key = 'qa64' if name=='current' else 'lg19'
            env = dict(params['qa' if key=='qa64' else 'lg'],
                       OMP_WAIT_POLICY='PASSIVE',QA_INPUT_HUGEPAGES='1')
            if key=='lg19':
                env['LIGERO_NEGATIVE']=str(int(trial==0))
            yield trial,key,name,'hint',f'{name}-hint-{trial}',['bin/'+name],env


def main():
    import build
    assert __debug__
    for key in os.environ:
        if key.startswith(('OMP_', 'QA_', 'QAFOLD_', 'SPINFOLD_', 'LIGERO_', 'GOMP_', 'RAYON_', 'SHORT_')):
            raise RuntimeError('Unset '+key)
    build.check_sources()
    meta = json.loads(Path('build.json').read_text())
    assert meta['sources'] == observe.sha('sources.json')
    assert meta['interleave'] == observe.sha('src/interleave')
    assert meta['cpus'] == observe.CPUS
    for k, v in meta['binaries'].items():
        assert observe.sha('bin/'+k) == v
    params = json.loads(Path('params.json').read_text())
    data = observe.start()
    for filename in ('build.json', 'sources.json'):
        path = data / filename
        if path.exists():
            assert path.read_bytes() == Path(filename).read_bytes()
        else:
            shutil.copyfile(filename, path)
    resource.setrlimit(resource.RLIMIT_AS, (144 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
    siblings = []
    for c in observe.CPUS:
        group = Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list')
        sibling, = set(map(int,group.read_text().strip().split(',')))-{c}
        siblings.append(sibling)
    matches = {}
    for i, key, name, policy, label, argv, env in schedule(params):
        log = data/(label+'.log')
        path = log.with_suffix('.json')
        if not path.exists():
            start = measure.activity()
            observe.run(label, argv, env, minimum=154, interval=.25)
            end = measure.activity()

            def busy(group):
                return round(sum(1-(end[c][1]-start[c][1])/(end[c][0]-start[c][0]) for c in group), 3)

            log.with_suffix('.host').write_text(json.dumps(
                dict(cpus=busy(observe.CPUS), siblings=busy(siblings)), sort_keys=True)+'\n')
        receipt = json.loads(path.read_text())
        assert receipt['exit'] == 0 and receipt['binary_sha256'] == meta['binaries'][name]
        assert receipt['argv'] == argv and receipt['env'] == env
        assert receipt['log_sha256'] == observe.sha(log)
        s = measure.measurement_signature(key, log.read_text())
        measure.bind(matches, key, 0, s)
        print(label, 'prover', round(s[-1], 6), 'proof', s[-2], flush=True)
    (data/'complete.txt').write_text(dt.datetime.now(dt.timezone.utc).isoformat()+'\n')


if __name__ == '__main__':
    main()
