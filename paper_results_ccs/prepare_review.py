"""Stage a manifest-only, history-free local copy in a new directory."""
import argparse, shutil
from pathlib import Path
from integrity import HERE,ROOT,inventory,sources,safe,sha,spinfold_sources
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('new_directory',type=Path)
    out=p.parse_args().new_directory.resolve()
    if out.is_relative_to(ROOT):raise SystemExit('Use a fresh destination outside the repository.')
    files=inventory()
    src={**sources(),**spinfold_sources()}
    out.mkdir(parents=True,exist_ok=False)
    def copy(name,h):
        f=safe(ROOT,name)
        dest=out/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
        if sha(dest)!=h:raise ValueError('Copy mismatch in '+name)
    for name,h in src.items():copy(name,h)
    for name,h in files.items():copy('paper_results_ccs/'+name,h)
    for group in ('whir','poly-commit','plonkish','plonkish/plonky2_util'):
        for f in (ROOT/group).glob('LICENSE*'):
            if f.is_file():copy(f.relative_to(ROOT).as_posix(),sha(f))
    for name in ['whir/UPSTREAM.md','paper_results_ccs/SHA256SUMS','LICENSE_MIT','artifact/requirements.txt','.gitattributes']:
        copy(name,sha(ROOT/name))
    (out/'README.md').write_text("""# SwitchFold research artifact

Use Python 3.10 or later on Linux with the packages in
`artifact/requirements.txt`. From this directory, replay the table,
cross-checks, parameter schedule and Figure 2 with the following command.

```sh
python3 -B paper_results_ccs/reproduce.py
```

The default destination is `runs/ccs-replay`. Choose a fresh
`--out` directory for subsequent runs. The optional native command

```sh
RAYON_NUM_THREADS=32 RUSTFLAGS='-C target-cpu=native' cargo bench --locked -p brakefold --bench experiment_qafold_short_nonacc
```

performs a large M127 benchmark at 2^30 elements with width 64.
For the independent binary implementation, run the small verified case
or the full 16 GiB benchmark from this directory.

```sh
cargo bench --locked --manifest-path spinfold/Cargo.toml
cargo bench --locked --manifest-path spinfold/Cargo.toml -- full
```

The full SPINFold trial uses K = 2²³ with 32 independent encoding tasks.
Its distance assumption is conditional. See [SPINFold](spinfold/README.md)
for dependencies, the K = 2²⁴ control and the two matched comparisons. Please read [the experiment guide](paper_results_ccs/README.md)
before measuring. It describes hardware and software requirements,
limitations, comparisons and the separate command for remeasurement.

See [the implementation audit](paper_results_ccs/BASELINES.md) for external
sources and [the results](paper_results_ccs/generated/comparison.md) for
measurements and explicitly marked estimates. The adapted Plonkish sources
descend from [han0110/plonkish](https://github.com/han0110/plonkish).
The [Plonkish license](plonkish/LICENSE), [WHIR provenance](whir/UPSTREAM.md),
root [license](LICENSE_MIT) and component license files accompany the sources.
""",encoding='utf8')
    print(f'Staged {len(src)} sources and {len(files)} experiment files in {out}')
if __name__=='__main__':main()
