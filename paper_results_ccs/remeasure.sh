#!/usr/bin/env bash
# Run from the artifact root. All driver changes go into a fresh scratch tree.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
if [ "$#" -ne 1 ]; then echo "usage: bash paper_results_ccs/remeasure.sh NEW_DIRECTORY" >&2; exit 2; fi
export PATH="$HOME/.cargo/bin:$PATH" LC_ALL=C CARGO_BUILD_JOBS=12
export RUSTFLAGS="-C target-cpu=native"
unset SPIN_BUILD SPINFOLD_SCALAR SANITIZE
unset CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_DIR RAYON_NUM_THREADS
nightly=+nightly-2026-03-21
for ver in "$nightly" +1.95.0 +1.98.1;do rustc "$ver" -V;done
julia=$(command -v julia)
"$julia" --startup-file=no -e 'VERSION == v"1.11.2" || error("use Julia 1.11.2")'
python3 -B "$here/prepare.py" "$1"
cd "$1"
work=$(pwd)
for d in native/src bf/src hf binary/{Castor,binary-hyperfold,upstream-flock,binius2,bolt-rs,boolean} lattice Gust classic; do
    (cd "$d"; cargo "$nightly" fetch --locked)
done
for d in ReedWeave sift; do (cd "$d"; cargo +1.95.0 fetch --locked); done
(cd BitZ-PoC; cargo +1.98.1 fetch --locked)
python3 -B spin-driver/build.py
(cd hf; cargo "$nightly" build --locked --release --offline --bin bench)
mkdir -p binary/julia/julia-1.11.2/bin
ln -s "$julia" binary/julia/julia-1.11.2/bin/julia
JULIA_DEPOT_PATH="$work/binary/julia/depot" "$julia" --startup-file=no --project=binary/julia/source -e 'using Pkg; Pkg.instantiate()'
cmp "$here/drivers/ligerito/Manifest.toml" binary/julia/source/Manifest.toml
# The sampler and all drivers enforce the recorded CPU layout. Each driver verifies
# its outputs before returning. A failed or unavailable trial cannot enter the table.
mkdir -p data
(
    set -e
    python3 -B hyperfold.py
    python3 -B native.py
    python3 -B basefold.py
    python3 -B binary_runs.py
    python3 -B gust_runs.py
    python3 -B boolean_runs.py
    python3 -B extra_runs.py
    python3 -B rs_runs.py
    python3 -B classic_runs.py
    python3 -B spin_runs.py
    python3 -B spinfold_runs.py
    python3 -B spinfold_layout.py
) &
suite=$!
python3 -B host_load.py "$suite" &
sampler=$!
rc=0
wait "$suite" || rc=$?
wait "$sampler"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
python3 -B "$here/reproduce.py" --data "$work/data" --out "$work/generated"
