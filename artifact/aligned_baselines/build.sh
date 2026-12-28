#!/usr/bin/env bash
set -eo pipefail
d="$PWD"
b="${SPIN_BUILD:?Use the pinned SPIN build}"
mkdir -p "$d/bin" "$d/logs"
cd fast
g++ -std=c++20 -fopenmp -march=native -fno-strict-aliasing -Wall -Wextra -O3 \
    -I"$b"/spin/include -I"$b"/spin/src -I"$b"/blake3 \
    spinfold/src/aligned.cpp "$b"/lib/libspin.a "$b"/libblake3.a -o "$d/bin/sp-fast" \
    >"$d/logs/sp-fast.build" 2>&1 || { tail -40 "$d/logs/sp-fast.build";exit 1; }
sha256sum "$d/bin/sp-fast"
