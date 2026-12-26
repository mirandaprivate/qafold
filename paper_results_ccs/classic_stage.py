"""Attach a benchmark to the last pre-removal Binius TensorPCS tree."""
from pathlib import Path
import re
def attach(root):
    f=root/'Cargo.toml'
    t=f.read_text().replace('    "examples"\n','')
    for part in ('matrix','challenger','symmetric','util'):
        t,n=re.subn('(?m)^p3-'+part+' = .*72936761.*$',f'p3-{part} = {{ path = "../plonky3/{part}" }}',t)
        assert n==1
    f.write_text(t)
    for c in ['utils','core']:
        f=root/'crates'/c/'Cargo.toml'
        t=re.sub(r'(?m)^tracing-profile.*\n','',f.read_text())
        t=re.sub(r'(?m)^(ittapi|perf_counters|perfetto|tracing) = \["(?:dep:)?tracing-profile.*$',r'\1 = []',t)
        t=re.sub(r'(?m)^tracing-tracy = .*\n','',t).replace('tracy = ["tracing-tracy"]','tracy = []')
        if c=='core':
            t+='\n[[bench]]\nname = "tensor_boolean"\nharness = false\n'
        f.write_text(t)
    # Nightly Step now returns lower and upper bounds. This follows
    # the upstream compatibility change in 7bd4b536 (December 2024).
    f=root/'crates/field/src/binary_field.rs'
    t=f.read_text()
    start=t.index('fn steps_between(start: &Self, end: &Self) -> Option<usize>')
    end=t.index('fn forward_checked',start)
    f.write_text(t[:start]+"""fn steps_between(start: &Self, end: &Self) -> (usize, Option<usize>) {
                match end.val().checked_sub(start.val()) {
                    Some(v) => usize::try_from(v).map_or((usize::MAX, None), |n| (n, Some(n))),
                    None => (0, None),
                }
            }

            """+t[end:])
if __name__=='__main__':attach(Path('classic'))
