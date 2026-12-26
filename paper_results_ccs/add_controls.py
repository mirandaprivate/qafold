"""Create an additional benchmark in a scratch build tree only."""
from pathlib import Path
p=Path('brakefold/bench/experiment_ligero_qa.rs')
name='experiment_ligero_qa_b3'
out=p.with_name(name+'.rs')
s=p.read_text()
assert 'hasher.finalize().to_vec()' in s and not out.exists()
s=s.replace('use digest::Digest;\n','').replace('use blake2::Blake2s256;\n','')
s=s.replace('struct FieldToBytesHasher<F, D>(PhantomData<(F, D)>);','struct FieldToBytesHasher<F>(PhantomData<F>);')
s=s.replace('impl<F, D> CRHScheme for FieldToBytesHasher<F, D>','impl<F> CRHScheme for FieldToBytesHasher<F>').replace('    D: Digest,\n','')
start=s.index('        let mut hasher = D::new();')
end=s.index('\n    }',start)
s=s[:start]+'''        // One call on the concatenated canonical row. No length prefix.
        let mut row = Vec::with_capacity(16 * input.borrow().len());
        for value in input.borrow() {
            value.serialize_compressed(&mut row).expect("field serialization");
        }
        Ok(blake3::hash(&row).as_bytes().to_vec())'''+s[end:]
s=s.replace('FieldToBytesHasher<Fr, Blake2s256>', 'FieldToBytesHasher<Fr>')
s=s.replace('Blake2sHasher', 'Blake3Hasher').replace('Blake2s256::new()', 'blake3::Hasher::new()')
s=s.replace('hasher.finalize().to_vec()', 'hasher.finalize().as_bytes().to_vec()')
s=s.replace('hasher.update((self.state.len()', 'hasher.update(&(self.state.len()').replace('hasher.update(self.counter.', 'hasher.update(&self.counter.')
assert 'Blake2' not in s and s.count('blake3::Hasher::new()')==4
out.write_text(s)
with Path('brakefold/Cargo.toml').open('a') as f:
    f.write(f'\n[[bench]]\nname = "{name}"\npath = "bench/{name}.rs"\nharness = false\n')
