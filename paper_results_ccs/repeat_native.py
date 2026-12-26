"""Optional full-block replication. Preserve the first pass and keep process order identical."""
import shutil,sys,os,subprocess
import observe

def main():
    if not __debug__:raise SystemExit('Run without -O.')
    root=observe.HERE
    first=root/'data'
    assert (first/'native.done').is_file()
    dest=root/'replication'
    dest.mkdir(exist_ok=False)
    for f in ('hf.done','native.json'):
        shutil.copyfile(first/f,dest/f)
    # The binary digests must match the first run before conducting another block.
    observe.P=dest
    import native
    pid=os.getpid()
    sampler=subprocess.Popen([sys.executable,'-B','-c',
        "import observe,runpy; observe.P=observe.HERE/'replication'; runpy.run_path('host_load.py',run_name='__main__')",str(pid)],
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    print('Sampler',sampler.pid,flush=True)
    native.main()
    if sampler.poll() is not None:raise RuntimeError('host load sampler stopped')
if __name__=='__main__':main()
