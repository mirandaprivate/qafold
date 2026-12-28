"""Check all encoded bytes and tree nodes for the two K=2^24 layouts."""
import json
import os
from pathlib import Path
import resource
import sys
from observe import HERE, P, run, sha, start, utc
import spinfold_runs as sf

TEST = 'spinfold-build/compare-commit'
CONTROL = 'spin-build/spin-pcs'


def cases():
    yield 'sf-k24-equal', [TEST, '37', 'split']


def decode(text, argv):
    assert argv == [TEST, '37', 'split']
    d = json.loads(text)
    assert d['equal'] is True and d['log_bits']==37 and d['log_k']==24 and d['trial']==1
    assert d['threads']==32 and d['encoded_bytes']==2**35 and d['nodes']==2**26-1
    assert d['encode_workers']==32 and d['wide_workers']==16 and d['projections_equal'] is True
    assert len(bytes.fromhex(d['root']))==32
    return d


def check(data):
    import audit, integrity
    meta = audit.read(data/'sf-layout-build.json')
    assert (data/'sf-layout.done').is_file()
    assert meta['reference']==audit.read(data/'spin-build.json')['executable_sha256']
    assert meta['recursive']==audit.read(data/'spinfold-build.json')['pcs']
    assert meta['checker']==sha(integrity.ROOT/'spinfold/tests/compare_commit.cpp')
    runner=integrity.receipt('layout') if integrity.recorded(data,'sf-layout-build.json') else sha(Path(__file__))
    assert meta['runner']==runner
    for tag,argv in cases():
        info=audit.read(data/(tag+'.json'))
        p=audit.receipt(data,tag)
        assert info['argv']==argv and info['env']['OMP_DYNAMIC']=='FALSE'
        assert p['exe_sha256']==meta['test'] and p['limit_address_space_gib']==132
        assert p['os_tasks_peak']==p['physical_cores']==32
        result=decode((data/(tag+'.log')).read_text(),argv)
        for name in ('sf-k24-1','sf-k24-512-1'):
            assert result['root']==audit.read(data/(name+'.log'))['commitment']
        return p


def execute():
    if not __debug__:
        raise SystemExit('Keep assertions enabled.')
    start()
    resource.setrlimit(resource.RLIMIT_AS, (132 << 30, 132 << 30))
    tool = HERE / 'spinfold'
    sys.path.insert(0, str(tool))
    import bench
    path = Path(os.environ.get('SPIN_BUILD', HERE/'spin-build')).resolve()
    bench.compile_native(path, HERE/TEST, '../tests/compare_commit')
    build = dict(reference=sha(HERE/CONTROL), recursive=sha(HERE/sf.ENTRY), test=sha(HERE/TEST),
                 checker=sha(tool/'tests/compare_commit.cpp'), runner=sha(Path(__file__)))
    (P/'sf-layout-build.json').write_text(json.dumps(build, sort_keys=True, indent=2)+'\n')
    for tag, argv in cases():
        d = decode(run(tag, argv, minimum=156,interval=.2).read_text(),argv)
        for name in ('sf-k24-1','sf-k24-512-1'):
            assert d['root']==json.loads((P/(name+'.log')).read_text())['commitment']
    (P/'sf-layout.done').write_text(utc()+'\n')


if __name__=='__main__':
    execute()
