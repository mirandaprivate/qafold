"""Build the untouched public encoder (one GCC 11 syntax fix) and local PCS driver."""
from pathlib import Path
import subprocess, shutil, json, hashlib, tarfile, sys
REV='bac3385df939a3fc2842229c6993d1c80c24c6b9'
SPIN='2c562c7b8a275499a5405a59ea1bd6a9c5dd03b98c07541fefd2589fae01c518'
B3='0aa83c34e62843d924f905e0f5c866eb1dd6545fc4d719e803d9ba6030371fce'
CXX=['g++','-std=c++20','-O3','-march=native','-fopenmp','-fno-strict-aliasing','-Wall','-Wextra']
HERE=Path(__file__).resolve().parent
WORK=Path('spin-build')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sh(*cmd):subprocess.run(cmd,check=True)
def inventory(root):
    files=sorted(p for p in root.rglob('*') if p.is_file())
    if any(p.is_symlink() for p in files): raise RuntimeError('Unexpected symlink')
    return hashlib.sha256(''.join(f"{sha(p)}  {p.relative_to(root).as_posix()}\n" for p in files).encode()).hexdigest()

def vendor():
    src=Path('spin-src/spin')
    if inventory(src)!=SPIN:raise ValueError('Wrong SPIN source tree')
    crates=[Path('blake3-1.8.5.crate'),*sorted(Path.home().glob('.cargo/registry/cache/*/blake3-1.8.5.crate'))]
    crate=next((f for f in crates if f.is_file() and sha(f)==B3),None)
    if not crate:raise ValueError('Fetch the locked Flock dependencies first (blake3 1.8.5).')
    WORK.mkdir(exist_ok=False)
    shutil.copytree(src,WORK/'spin')
    path=WORK/'spin/src/kernels/Block.h'
    s=path.read_text()
    old='#define SPIN_MAY_ALIAS __attribute__((may_alias))'
    if s.count(old)!=1:raise ValueError('Unexpected compiler attribute')
    path.write_text(s.replace(old,'#define SPIN_MAY_ALIAS [[gnu::may_alias]]'))
    b=WORK/'blake3'
    b.mkdir()
    with tarfile.open(crate,'r:gz') as z:
        for name in ['blake3.h','blake3_impl.h','blake3.c','blake3_dispatch.c','blake3_portable.c',
                     'blake3_sse2_x86-64_unix.S','blake3_sse41_x86-64_unix.S',
                     'blake3_avx2_x86-64_unix.S','blake3_avx512_x86-64_unix.S']:
            (b/name).write_bytes(z.extractfile('blake3-1.8.5/c/'+name).read())
    sh('cmake','-S',WORK/'spin','-B',WORK/'lib','-DCMAKE_BUILD_TYPE=Release','-DSPIN_TUNE=native','-DSPIN_BUILD_TESTS=ON')
    sh('cmake','--build',WORK/'lib','-j','6')
    sh('ctest','--test-dir',WORK/'lib','--output-on-failure','-j1')
    for f in sorted(b.iterdir()):
        if f.suffix in ('.S','.c'):sh('gcc','-march=native','-O3','-c',f,'-o',f.with_suffix('.o'))
    sh('ar','rcs',WORK/'libblake3.a',*sorted(b.glob('*.o')))
    (WORK/'libraries.json').write_text(json.dumps({p:sha(WORK/p) for p in ['lib/libspin.a','libblake3.a']},sort_keys=True))

def build():
    libraries=json.loads((WORK/'libraries.json').read_text())
    for p,h in libraries.items():
        if sha(WORK/p)!=h:raise ValueError(p)
    exe=WORK/'spin-pcs'
    source=HERE/'spin_pcs.cpp'
    sh(*CXX,'-I',WORK/'spin/include','-I',WORK/'blake3',source,WORK/'lib/libspin.a',WORK/'libblake3.a','-o',exe)
    meta=dict(revision=REV,upstream_sha256=SPIN,blake3_crate_sha256=B3,libraries=libraries,
              compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
              compiler_flags=CXX,driver_sha256=sha(source),build_py_sha256=sha(__file__),executable_sha256=sha(exe))
    (WORK/'build.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    if len(sys.argv)==1:vendor();build()
    elif sys.argv[1:]==['--vendor']:vendor()
    elif sys.argv[1:]==['--driver']:build()
    else:raise SystemExit('expected no arguments, --driver or --vendor')
