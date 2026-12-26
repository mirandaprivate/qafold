#!/usr/bin/env python3
"""Normalize verified trial receipts from the legacy PCS sweep."""

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path, PurePosixPath
import re
import sys


NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
SHORT_GRID = (20, 22, 24, 26)
MID_GRID = (*SHORT_GRID, 28)
FULL_GRID = (*MID_GRID, 30)
GRIDS = {
    "basefold": SHORT_GRID,
    "zeromorph_fri": SHORT_GRID,
    "blaze": MID_GRID,
    "binius128": FULL_GRID,
    "whir": FULL_GRID,
    "deepfold": MID_GRID,
    "brakingbase": SHORT_GRID,
}
SCOPES = {
    "basefold": "native_pcs_checked_proof_object",
    "zeromorph_fri": "native_pcs_verified_transcript",
    "blaze": "blaze64_prototype_unchecked_verifier",
    "binius128": "binius64_verified_trace_pcs_128_bit_planes",
    "whir": "native_pcs_verified_transcript",
    "deepfold": "native_pcs_verified_transcript_one_native_worker",
    "brakingbase": "native_pcs_verified_transcript",
}
RECEIPT_FIELDS = ("scheme", "log_size", "trial", "status", "exit_code", "log")
BUILD_STATUSES = {"built", "build_failed", "build_skipped", "executable_missing"}
TRIAL_STATUSES = {"measured", "trial_failed", "metric_missing"}
OUTPUT_FIELDS = (
    "scheme", "log_n", "trial", "commit_s", "open_s", "prover_s", "proof_bytes",
    "verify_s", "scope", "proof_bytes_basis", "log_file",
)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def find(pattern, text, *, optional=False):
    matches = list(re.finditer(pattern, text, re.MULTILINE))
    if optional and not matches:
        return None
    require(len(matches) == 1, f"expected one match for {pattern}, found {len(matches)}")
    return matches[0]


def number(text):
    require(re.fullmatch(NUMBER, text) is not None, f"invalid nonnegative measurement {text!r}")
    return Decimal(text)


def emitted_bytes(decimal_kib):
    return int((number(decimal_kib) * 1024).to_integral_value(rounding=ROUND_HALF_UP))


def result(commit, opening, verification, proof_bytes, basis="exact_bytes", prover=None):
    require(proof_bytes > 0, "proof size must be positive")
    commit_s, open_s, verify_s = map(number, (commit, opening, verification))
    prover_s = commit_s + open_s
    if prover is not None:
        stated = number(prover)
        require(abs(prover_s - stated) <= Decimal("0.000000002"), "prover time differs from Commit plus Open")
        prover_s = stated
    return {
        "commit_s": format(commit_s, "f"),
        "open_s": format(open_s, "f"),
        "prover_s": format(prover_s, "f"),
        "proof_bytes": proof_bytes,
        "verify_s": format(verify_s, "f"),
        "proof_bytes_basis": basis,
    }


def proof_size(text, label):
    exact = find(rf"^{label}: ([0-9]+) B(?:$| )", text, optional=True)
    if exact:
        return int(exact[1]), "exact_bytes"
    rounded = find(rf"^{label}: ({NUMBER}) (?:KiB|KB)$", text)
    return emitted_bytes(rounded[1]), "rounded_kib"


def human_metrics(text, *, total=False):
    if total:
        commit = find(rf"^Total commit time: ({NUMBER}) s$", text)[1]
        opening = find(rf"^Total open time: ({NUMBER}) s$", text)[1]
        verification = find(rf"^Total verifier time: ({NUMBER}) s$", text)[1]
        proof, basis = proof_size(text, "Total proof size")
    else:
        commit = find(rf"^Commit time: ({NUMBER}) s$", text)[1]
        opening = find(rf"^Open time: ({NUMBER}) s$", text)[1]
        verifier_ms = find(rf"^Verify time: ({NUMBER}) ms$", text)[1]
        verification = format(number(verifier_ms) / 1000, "f")
        proof, basis = proof_size(text, "Proof size")
    return result(commit, opening, verification, proof, basis)


def native_metrics(text, scheme, n, threads):
    if scheme == "whir":
        title = "WHIR"
        worker_fields = f"prover_rayon_threads={threads}, verifier_threads={threads},"
    else:
        title = "DeepFold"
        worker_fields = f"configured_rayon_threads={threads}, deepfold_worker_threads=1,"
    find(rf"^{title} diagnostics 2\^{n}: {worker_fields}", text)
    summary = find(rf"^{title.upper()}_CSV,\$2\^\{{{n}\}}\$,([0-9]+),([^,]+),([^,]+),([^,]+),([^,]+),measured_end_to_end$", text)
    coefficients, commit, opening, kib, verifier_ms = summary.groups()
    require(int(coefficients) == 2**n, "unexpected coefficient count")
    proof = emitted_bytes(kib)
    basis = "rounded_kib"
    native = find(
        rf"^{title} native 2\^{n}: commit=({NUMBER}) s, open=({NUMBER}) s, "
        rf"proof=([0-9]+) B / ({NUMBER}) KiB, verifier=({NUMBER}) ms$",
        text,
        optional=True,
    )
    if native is not None:
        native_commit, native_open, native_proof, native_kib, native_verify = native.groups()
        require(proof == int(native_proof), "inconsistent proof size in native and CSV summary")
        require(
            tuple(map(number, (commit, opening, kib, verifier_ms)))
            == tuple(map(number, (native_commit, native_open, native_kib, native_verify))),
            "inconsistent timings or proof size in native and CSV summary",
        )
        basis = "exact_bytes"
    return result(commit, opening, format(number(verifier_ms) / 1000, "f"), proof, basis)



def parse_trial(text, scheme, n, threads):
    find(rf"^RAYON_NUM_THREADS={threads}$", text)
    find(r"^[ \t]*Exit status: 0[ \t]*$", text)
    if scheme == "brakingbase":
        find(r"^test result: ok\. 1 passed;", text)
        find(rf"^(?:test [^\n]+ \.\.\. )?RAYON_NUM_THREADS: {threads}$", text)
        starts = list(re.finditer(r"^=+Running BrakingBase Experiment for witness size 2\^([0-9]+)=+$", text, re.MULTILINE))
        sizes = tuple(int(start[1]) for start in starts)
        require(sizes == GRIDS[scheme], f"unexpected BrakingBase sizes {sizes}")
        limits = [start.start() for start in starts[1:]] + [len(text)]
        return [
            (size, human_metrics(text[start.end():limit]))
            for size, start, limit in zip(sizes, starts, limits)
        ]
    if scheme in {"whir", "deepfold"}:
        values = native_metrics(text, scheme, n, threads)
    elif scheme == "basefold":
        find(rf"^RAYON_NUM_THREADS: {threads}$", text)
        find(rf"^=+Running Basefold Experiment for witness size 2\^{n}=+$", text)
        values = human_metrics(text)
    else:
        find(rf"^RAYON_NUM_THREADS: {threads}$", text)
        find(rf"^Witness size: 2\^{n}$", text)
        values = human_metrics(text, total=True)
    return [(n, values)]


