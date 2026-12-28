"""Copy the verified paper sources and evidence into a new local directory."""
import argparse
from pathlib import Path
import shutil

from integrity import ROOT, inventory, safe, sha, sources

INDEX = 'artifact/REVIEW.sha256'
SUITES = ('artifact/aligned_baselines','artifact/commit_optimization',
          'artifact/quasar_optimization','binary-qafold')


def listing(name, base=ROOT):
    records = {}
    for line in safe(base, name).read_text(encoding='utf8').splitlines():
        digest, key = line.split('  ', 1)
        path = safe(base, key)
        relative = path.relative_to(ROOT).as_posix()
        if relative in records or not path.is_file() or sha(path) != digest:
            raise ValueError('Invalid review file ' + relative)
        records[relative] = digest
    return records


def files():
    entries = listing(INDEX)
    entries[INDEX] = sha(ROOT/INDEX)
    groups = [sources(), {'paper_results_ccs/'+k:v for k,v in inventory().items()}]
    groups.extend(listing('SHA256SUMS',ROOT/folder) for folder in SUITES)
    for group in groups:
        if group.keys() & entries.keys():
            raise ValueError('Duplicate review path')
        entries.update(group)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory', type=Path)
    out = parser.parse_args().new_directory.resolve()
    if out.is_relative_to(ROOT):
        parser.error('Choose a fresh directory outside the repository.')
    records = files()
    out.mkdir(parents=True,exist_ok=False)
    for name,digest in sorted(records.items()):
        dst = safe(out,name)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy(safe(ROOT,name),dst)
        if sha(dst) != digest:
            raise ValueError('Copy mismatch in ' + name)
    print(f'Copied {len(records)} verified files into {out}')


if __name__ == '__main__':
    main()
