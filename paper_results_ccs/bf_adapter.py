"""Generate one standalone bench using the existing public poly-commit API."""
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent
assert Path.cwd().name=='src' and not Path('.git').exists() and __debug__
sys.path.insert(0,str(Path('artifact').resolve()))
import qafold_run
source=json.loads((D/'sources.json').read_text())
assert source=={k:v for k,v in qafold_run.source_hashes().items() if not k.startswith('.cargo/')}
orig=Path('brakefold/bench/experiment_ligero_qa.rs').read_text()
name='experiment_basefold_n30'
s=orig[:orig.index('struct LeafIdentityHasher;')]
s=s.replace('    crh::{CRHScheme, TwoToOneCRHScheme},','    crh::CRHScheme,').replace('    merkle_tree::{Config, IdentityDigestConverter},\n','')
s=s.replace('    env, fs,\n    marker::PhantomData,\n    time::{Duration, Instant},','    time::Instant,')
s=s.replace('use brakefold::pc_brakedown::{BrakedownCommitment, BrakedownProof, QaLigeroPC, QaLigeroPP};\n','')
s=s.replace('use ark_serialize::{CanonicalSerialize, Compress};','use ark_serialize::CanonicalSerialize;')
s+=orig[orig.index('fn evaluate_row_major_mle'):orig.index('fn proof_size<')]
s+=(D/'common_input.rs').read_text()+(D/'basefold.rs').read_text()
Path('brakefold/bench/'+name+'.rs').write_text(s)
with Path('brakefold/Cargo.toml').open('a') as f:
    f.write(f'\n[[bench]]\nname = "{name}"\npath = "bench/{name}.rs"\nharness = false\n')
delta={k:v for k,v in qafold_run.source_hashes().items() if not k.startswith('.cargo/') and source.get(k)!=v}
assert len(delta)==2
Path('../adapters.json').write_text(json.dumps(delta,indent=2)+'\n')
