"""Capture actual compiler versions even if the login shell has a different default."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess


def capture(base):
    base = Path(base)
    def line(cwd, *cmd):
        return subprocess.check_output(cmd, cwd=cwd, text=True).splitlines()[0]
    bin_info = {}
    for name in ['sf-opt','sp-fast']:
        exe = base/'bin'/name
        raw = subprocess.check_output(['readelf','-p','.comment',exe], text=True)
        comments = [x.split(']',1)[1].strip() for x in raw.splitlines()
                    if ']' in x and ('rustc version' in x or 'GCC:' in x)]
        assert comments
        bin_info[name] = dict(sha256=sha256(exe.read_bytes()).hexdigest(), comments=comments)
    return dict(binaries=bin_info,
                cpp=line(base,'g++','--version'))


if __name__ == '__main__':
    Path('data/toolchains.json').write_text(json.dumps(capture(Path.cwd()), indent=2, sort_keys=True)+'\n')
