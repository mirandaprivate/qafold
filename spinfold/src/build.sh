#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
b="${SPIN_BUILD:?Set SPIN_BUILD to the spin-build directory from paper_results_ccs/drivers/spin/build.py}"
flags=(-std=c++20 -fopenmp -march=native -fno-strict-aliasing -Wall -Wextra -O3 -I"$b"/../spin-driver -I"$b"/spin/include -I"$b"/spin/src -I"$b"/blake3)
if [[ ${SPINFOLD_SCALAR:-no} == yes ]]; then flags+=(-DSPINFOLD_SCALAR); fi
if [[ ${SANITIZE:-no} == yes ]]; then
    flags+=(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie)
fi
g++ "${flags[@]}" "$here"/"${2:-spinfold}".cpp "$b"/lib/libspin.a "$b"/libblake3.a -o "${1:-spinfold}"
