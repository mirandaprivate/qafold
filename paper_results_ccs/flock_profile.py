"""Register the stock Fast profile at m=37 in the disposable Flock checkout."""
import os, subprocess, hashlib, sys
from pathlib import Path

def profile(root,provided=None):
    src=root/'crates/flock-core/src/pcs/ligerito.rs'
    configs=root/'crates/flock-core/configs/ligerito'
    generator=root/'crates/flock-prover/examples/gen_ligerito_configs.rs'
    dest=configs/'m37_fast.toml'
    marker='            )+\n        ]\n    };\n}\nconst EMBEDDED_CONFIGS'
    registration='            )+\n            ((37, LigeritoProfile::Fast), include_str!("../../configs/ligerito/m37_fast.toml")),\n        ]\n    };\n}\nconst EMBEDDED_CONFIGS'
    text=src.read_text()
    assert text.count(marker)==1 and not dest.exists()
    def install():
        assert hashlib.sha256(dest.read_bytes()).hexdigest()=='e2234d4d8f00daca7d1dbe8d5fb727b7539375d97989d3a4b839bb8a6f9cd987'
        assert hashlib.sha256(src.read_bytes()).hexdigest()=='2980e0d730c7990251cad49dfa02350359ed3aedaca1475d91404ca50f7c3d8e'
        src.write_text(text.replace(marker,registration))
    if provided is not None:
        dest.write_bytes(provided.read_bytes())
        install()
        return
    source=generator.read_text()
    start=source.index('    let profiles = [')
    end=source.index('    // Configs live',start)
    updated=source[:start]+'    let profiles = [LigeritoProfile::Fast];\n'+source[end:]
    assert updated.count('for m in 22..=35usize')==1
    updated=updated.replace('for m in 22..=35usize','for m in [35usize,37usize]')
    original=(configs/'m35_fast.toml').read_bytes()
    try:
        generator.write_text(updated)
        subprocess.run(['cargo','+nightly-2026-03-21','run','--release','--offline','--locked',
            '-p','flock-prover','--example','gen_ligerito_configs'],cwd=root,
            env=dict(os.environ,RUSTFLAGS='-C target-cpu=native',CARGO_BUILD_JOBS='10'),check=True)
        assert (configs/'m35_fast.toml').read_bytes()==original
    finally:
        generator.write_text(source)
        (configs/'m35_fast.toml').write_bytes(original)
    assert dest.read_text().startswith('m = 37\nlog_n = 30\ninitial_k = 6\ntarget_security_bits = 100\n')
    install()
    print('Flock m37 Fast:',hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':profile(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
