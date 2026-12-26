#!/usr/bin/env python3
"""Collect successful 32-thread legacy PCS trials with their measurement boundaries."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shlex
from statistics import median
import sys



NUMBER = r"[0-9]+(?:\.[0-9]+)?"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def find(text, pattern):
    matches = list(re.finditer(pattern, text, re.MULTILINE))
    require(len(matches) == 1, f"expected one {pattern!r}, found {len(matches)}")
    return matches[0]


def line(text, prefix):
    return find(text, rf"^{re.escape(prefix)}([^\r\n]*)$")[1]


def csv_record(text, prefix, width):
    row = next(csv.reader([line(text, prefix + ",")]))
    require(len(row) == width, f"invalid {prefix} width {len(row)}")
    return row


def ordered_values(text, prefix, code):
    pairs = [item.split("=", 1) for item in line(text, f"{prefix},{code},").split(",")]
    values = dict(pairs)
    require(len(values) == len(pairs), f"duplicate {prefix} field")
    return values


def require_values(values, **expected):
    for key, wanted in expected.items():
        require(values[key] == wanted, f"{key}: expected {wanted!r}, got {values[key]!r}")


def number(value):
    result = Decimal(value)
    require(result.is_finite() and result >= 0, f"invalid measurement {value!r}")
    return result


def near(actual, expected, tolerance="0.000001"):
    require(abs(number(actual) - number(expected)) <= Decimal(tolerance), f"metric mismatch: {actual} vs {expected}")


def kib_to_bytes(value):
    exact = number(value) * 1024
    rounded = exact.to_integral_value()
    require(abs(exact - rounded) <= Decimal("0.001"), f"KiB measurement does not identify whole bytes: {value}")
    return int(rounded)


def view(scheme, commit, opening, proof, verify, scope, basis, stated_prover=None):
    commit, opening, verify = map(number, (commit, opening, verify))
    prover = commit + opening
    if stated_prover is not None:
        near(stated_prover, prover, "0.000000004")
        prover = number(stated_prover)
    require(type(proof) is int and proof > 0 and prover > 0 and verify > 0, "empty trial metric")
    return {
        "scheme": scheme, "commit_s": format(commit, "f"), "open_s": format(opening, "f"),
        "prover_s": format(prover, "f"), "proof_bytes": proof, "verify_s": format(verify, "f"),
        "scope": scope, "proof_bytes_basis": basis,
    }


def check_size(label, count, n):
    require(label == f"$2^{{{n}}}$" and int(count) == 1 << n, "mismatched workload size")



def parse_facs(text, scheme, n, command_config):
    code = scheme.removeprefix("facs-")
    profile, divisor = ("midpoint", "32") if code == "qa" else ("joint20", "20")
    require_values(command_config, FACS_CODE=code, FACS_LOG_SIZE=str(n), SECURITY_BITS="95",
                   FACS_SAMPLING_PROFILE=profile, FACS_BATCH_SLACK_DIVISOR=divisor, FACS_DRY_RUN="0")
    row = csv_record(text, "FACS_CSV", 11)
    require(row[:3] == [code, str(n), "95"] and row[-1] == "true", "wrong FACS identity or acceptance")
    cfg = ordered_values(text, "FACS_VERIFY_CONFIG", code)
    require_values(cfg, runs="7", warmups="1", thread_counts="32", primary_threads="32",
                   decider_threads="32", decider_runs="1", profile_enabled="false")
    params = ordered_values(text, "FACS_PARAMETERS", code)
    require_values(params, sampling_profile=profile, batch_slack_divisor=divisor, sampling_internal_bits="103",
                   base_message=str(1 << (n // 2)), base_codeword=str(1 << (n // 2 + 1)))
    protocol = ordered_values(text, "FACS_PROTOCOL_VERSION", code)
    matrix = ordered_values(text, "FACS_MATRIX_ACCUMULATION", code)
    require_values(protocol, protocol_version="FACS-PC-v3-matrix-decide")
    require_values(matrix, online_matrix_batch_paths="0", matrix_check_location="decide")
    timing = ordered_values(text, "FACS_PROVER_TIMING", code)
    size = ordered_values(text, "FACS_PROOF_SIZE_BREAKDOWN", code)
    stats = ordered_values(text, "FACS_VERIFY_STATS", code)
    decision = ordered_values(text, "FACS_DECIDER_TIMING", code)
    verification = ordered_values(text, "FACS_VERIFICATION", code)
    require_values(size, primary_excludes_terminal_witness="true", primary_proof_bytes=row[8],
                   reduction_bytes=row[8], terminal_witness_bytes=row[9],
                   full_bytes=str(int(row[8]) + int(row[9])))
    require(int(row[9]) == 16 * (1 << n) + 8, "wrong terminal witness length")
    require_values(timing, terminal_handoff_kind="owned_message_transfer", terminal_serialization_timed="false")
    require_values(stats, threads="32", runs="7", warmups="1", median_s=row[6], primary="true")
    require_values(decision, terminal_matrix_witness_bytes="0", matrix_check_kind="exact_component_matrix_mle")
    require_values(verification, accepted="true", accumulation_verify_s=row[6], final_decide_s=row[7])
    samples = re.findall(rf"^FACS_VERIFY_SAMPLE,{code},threads=32,run=(\d+),seconds=({NUMBER})$", text, re.MULTILINE)
    require([int(run) for run, _ in samples] == list(range(7)), "missing 32-thread FACS verifier samples")
    near(stats["median_s"], median(number(seconds) for _, seconds in samples), "0")
    near(timing["commit_s"], row[4])
    near(timing["total_prove_s"], row[5])
    near(decision["total_decide_s"], row[7])
    near(verification["complete_check_s"], number(row[6]) + number(decision["total_decide_s"]))
    common = timing["commit_s"], timing["accumulation_prove_s"], int(row[8])
    basis = "canonical_reduction_bytes_excluding_terminal_witness"
    total = timing["accumulation_commit_prove_s"]
    return [
        view(scheme + "-excluding-decider", *common, row[6], "accumulation_V_only", basis, total),
        view(scheme + "-including-decider", *common, verification["complete_check_s"],
             "accumulation_V_plus_exact_D", basis, total),
    ]



def parse_tensor(text, scheme, n):
    code, name = ("qa", "Qa") if scheme.endswith("-qa") else ("brakefold", "Brakefold")
    row = csv_record(text, "TENSORSWITCH_CSV", 24)
    require(row[0] == code and row[8] == "measured_tensor_leading_prover_real_merkle_paths", "wrong TensorSwitch backend or scope")
    check_size(row[2], row[3], n)
    require(line(text, "TensorSwitch efficiency benchmark: ") ==
            f"threads=32, sizes=2^{n}..2^{n}, step=1, security_bits=100, codes=[{name}]", "wrong tensor workload configuration")
    require(line(text, "verifier measurement: ") == "warmups=64, samples=21, batch_size=16",
            "wrong TensorSwitch verification settings")
    workload = line(text, "query workload: ")
    require("merkle_acceptance=checked, tail_acceptance=checked, full_iop_acceptance=disabled" in workload,
            "missing TensorSwitch path and tail checks")
    require(f"proof={row[6]} KiB" in workload, "TensorSwitch proof accounting disagreement")
    return [view(scheme, row[4], row[5], kib_to_bytes(row[6]), number(row[7]) / 1000,
                 "efficiency_workload_merkle_and_tail_only", "modeled_query_and_tail_bytes")]


def parse_run(text, scheme, n):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    require(find(text, r"^\s*Exit status: (\d+)\s*$")[1] == "0", "time wrapper did not report successful exit")
    argv = shlex.split(line(text, "command="))
    require(len(argv) > 2 and argv[1] == "env", "missing pinned benchmark command")
    config = dict(arg.split("=", 1) for arg in argv[2:] if re.fullmatch(r"[A-Z0-9_]+=.*", arg))
    if scheme.startswith("facs-"):
        require(scheme in ("facs-qa", "facs-brakedown"), "unrecognized FACS backend")
        return parse_facs(text, scheme, n, config)
    require_values(config, LOG_MIN_SIZE=str(n), LOG_MAX_SIZE=str(n), LOG_STEP="1")
    if scheme in ("tensorswitch-qa", "tensorswitch-brakedown"):
        return parse_tensor(text, scheme, n)
    raise ValueError(f"unrecognized native scheme {scheme}")


