#!/usr/bin/env python3
"""Build and measure the current QAFold Mersenne-127 merged PCS (Python 3.10+)."""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
BENCH = "experiment_qafold_short_nonacc"
METRICS = "QAFOLD_SHORT_NONACC_PHASE_METRICS_JSON,"
SOURCE_DIRS = (
    "atomic_proof", "brakefold", "composite", "fsproof", "mat",
    "poly-commit", "plonkish", "whir", ".cargo",
)
SOURCE_EXTENSIONS = {".rs", ".toml", ".lock", ".c", ".cpp", ".h", ".S"}
EXCLUDE_DIRS = {"target", ".git", ".cargo-home", ".venv", "__pycache__"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def source_hashes():
    """Record the local Cargo source closure, including optional path dependencies."""
    paths = {
        ROOT / name
        for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml",
                     "artifact/qafold_run.py")
    }
    for directory in SOURCE_DIRS:
        for current, dirs, names in os.walk(ROOT / directory):
            dirs[:] = [name for name in dirs if name not in EXCLUDE_DIRS]
            paths.update(
                Path(current) / name for name in names
                if Path(name).suffix in SOURCE_EXTENSIONS
                or name == "config" and Path(current).name == ".cargo"
            )
    return {path.relative_to(ROOT).as_posix(): sha256(path)
            for path in sorted(paths)}


def cpu_list(value):
    """Parse the Linux CPU-list syntax used by taskset and numactl."""
    if not re.fullmatch(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*", value):
        raise ValueError(f"Invalid CPU or NUMA list: {value}")
    result = []
    for part in value.split(","):
        start, separator, end = part.partition("-")
        lo, hi = int(start), int(end) if separator else int(start)
        if hi < lo:
            raise ValueError(f"Descending CPU or NUMA range: {part}")
        result.extend(range(lo, hi + 1))
    if len(result) != len(set(result)):
        raise ValueError(f"Repeated CPU or NUMA identifier: {value}")
    return result


def physical_core(cpu):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return ((topology / "physical_package_id").read_text().strip(),
            (topology / "core_id").read_text().strip())


def benchmark_prefix(args, threads):
    allowed = sorted(os.sched_getaffinity(0))
    if args.mode == "smoke":
        return [], allowed
    if args.cpus:
        cpus = cpu_list(args.cpus)
    else:
        unique = {}
        for cpu in allowed:
            unique.setdefault(physical_core(cpu), cpu)
        packages = {}
        for (socket, _), cpu in unique.items():
            packages.setdefault(socket, []).append(cpu)
        balanced = [cpu for group in zip_longest(*packages.values())
                    for cpu in group if cpu is not None]
        cpus = sorted(balanced[:threads])
    if len(cpus) != threads or not set(cpus).issubset(allowed):
        raise ValueError(f"Paper runs require {threads} available CPUs; see --cpus")
    if len({physical_core(cpu) for cpu in cpus}) != threads:
        raise ValueError("Paper runs require one CPU per distinct physical core")
    prefix = ["taskset", "-c", ",".join(str(cpu) for cpu in cpus)]
    if args.numa_nodes:
        cpu_list(args.numa_nodes)
        prefix.extend(["numactl", f"--interleave={args.numa_nodes}"])
    for program in (["taskset", "numactl"] if args.numa_nodes else ["taskset"]):
        if shutil.which(program) is None:
            raise ValueError(f"Missing executable: {program}")
    return prefix, cpus


def record_environment(prefix, output):
    # Run the probe under the same affinity and NUMA policy as the benchmark.
    probe = '''import json, os
from pathlib import Path

def lines(path, prefix=None):
    path = Path(path)
    if not path.exists():
        return []
    return [line for line in path.read_text().splitlines()
            if prefix is None or line.startswith(prefix)]

print(json.dumps({
    "effective_cpu_affinity": sorted(os.sched_getaffinity(0)),
    "allowed_lists": lines("/proc/self/status", ("Cpus_allowed_list:", "Mems_allowed_list:")),
    "numa_maps_sample": lines("/proc/self/numa_maps")[:2],
    "cpu_models": sorted(set(lines("/proc/cpuinfo", "model name"))),
    "memory": lines("/proc/meminfo", ("MemTotal:", "MemAvailable:", "SwapTotal:")),
}, indent=2))
'''
    with (output / "environment.log").open("w") as handle:
        result = subprocess.run([*prefix, sys.executable, "-c", probe],
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"CPU/NUMA policy failed; see {output / 'environment.log'}")


def settings(n, threads):
    return {
        "SHORT_FIELD": "mersenne127",
        "SHORT_WITNESS": "random",
        "SHORT_SECURITY_BITS": "100",
        "QAFOLD_COLUMNS": "64",
        "QAFOLD_INDEX": "2",
        "QAFOLD_RECURSIVE_INDEX": "2",
        "QAFOLD_SHORT_VERIFY_WARMUPS": "0",
        "QAFOLD_SHORT_VERIFY_SAMPLES": "1",
        "QAFOLD_SHORT_VERIFY_BATCH_SIZE": "1",
        "LOG_WITNESS": str(n),
        "LOG_MIN_SIZE": str(n),
        "LOG_MAX_SIZE": str(n),
        "LOG_STEP": "1",
        "RAYON_NUM_THREADS": str(threads),
    }


def build_command(args):
    command = ["cargo", "test" if args.mode == "smoke" else "bench",
               "--locked", "-p", "brakefold", "--bench", BENCH, "--no-run",
               "--message-format=json-render-diagnostics", "--jobs", str(args.jobs)]
    if args.offline:
        command.append("--offline")
    return command


def build(args, output, report):
    env = dict(os.environ)
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env.update(
        RUSTFLAGS="" if args.mode == "smoke" else "-C target-cpu=native",
        LC_ALL="C",
        CARGO_TERM_COLOR="never",
        CARGO_TARGET_DIR=str(args.target_dir.resolve() if args.target_dir
                             else ROOT / "target"),
    )
    command = build_command(args)
    report["build"] = {
        "command": command,
        "environment": {key: env[key] for key in
                        ("RUSTFLAGS", "CARGO_TARGET_DIR", "LC_ALL", "CARGO_TERM_COLOR")},
        "rustc": subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, env=env,
                                         text=True).strip(),
        "cargo": subprocess.check_output(["cargo", "-V"], cwd=ROOT, env=env,
                                         text=True).strip(),
        "lock_sha256": sha256(ROOT / "Cargo.lock"),
    }
    write_json(output / "run.json", report)
    print(f"Building {BENCH}; see {output / 'build.log'}", flush=True)
    with (output / "build.jsonl").open("w") as stdout, (output / "build.log").open("w") as stderr:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
    report["build"]["exit_code"] = result.returncode
    if result.returncode != 0:
        raise ValueError(f"Cargo build failed; see {output / 'build.log'}")
    candidates = set()
    for line in (output / "build.jsonl").read_text().splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            if (record.get("reason") == "compiler-artifact" and record.get("executable")
                    and record.get("target", {}).get("name") == BENCH):
                candidates.add(record["executable"])
    if len(candidates) != 1:
        raise ValueError(f"Expected one executable for {BENCH}, found {len(candidates)}")
    executable = Path(candidates.pop())
    report["build"].update(executable=executable.name, executable_sha256=sha256(executable))
    write_json(output / "run.json", report)
    return executable


def parse_metrics(log, n, threads):
    text = log.read_text()
    records = [json.loads(line[len(METRICS):]) for line in text.splitlines()
               if line.startswith(METRICS)]
    if len(records) != 1:
        raise ValueError("Expected exactly one merged metrics record")
    record = records[0]
    expected = {
        "schema": 1, "field": "Mersenne127", "log_witness": n,
        "witness_size": 1 << n, "witness_mode": "random",
        "extension_columns": 64, "qa_top_index": 2, "qa_recursive_index": 2,
        "query_security_bits": 100, "threads": threads, "accepted": True,
        "verifier_warmups": 0, "verifier_samples": 1, "verifier_batch_size": 1,
        "canonical_proofs_parsed_before_verification": True,
        "setup_witness_generation_serialization_parsing_in_prover_time": False,
        "cross_instance_accumulator_update_measured": False,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Unexpected {key}: {record.get(key)!r} (expected {value!r})")
    if not record.get("qa_indices_top_to_bottom") or any(
            index != 2 for index in record["qa_indices_top_to_bottom"]):
        raise ValueError("Wrong recursive code rate")
    if "hash_suite=blake3" not in text.splitlines():
        raise ValueError("Expected the current BLAKE3 benchmark hash suite")
    if not any(line.startswith("verification_completed ") and line.endswith("result=true")
               for line in text.splitlines()):
        raise ValueError("Missing full verifier acceptance")
    for key in ("commit_s", "opening_decide_s", "prover_s", "verifier_s"):
        value = record.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid metric {key}: {value!r}")
    if not math.isclose(record["commit_s"] + record["opening_decide_s"], record["prover_s"],
                        rel_tol=0, abs_tol=2e-9):
        raise ValueError("Prover time is not the same-trial phase sum")
    if type(record.get("proof_bytes")) is not int or record["proof_bytes"] <= 0:
        raise ValueError("Invalid canonical proof size")
    if not re.fullmatch("[0-9a-f]{64}", record.get("proof_blake3", "")):
        raise ValueError("Missing canonical proof fingerprint")
    return record


def run_trial(executable, output, prefix, n, trial, threads, report):
    stem = f"qafold-n{n}-{trial}"
    log = output / f"{stem}.log"
    values = settings(n, threads)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("QA_", "QAFOLD_", "SHORT_"))
                   and key not in {"LOG_WITNESS", "LOG_MIN_SIZE", "LOG_MAX_SIZE",
                                   "LOG_STEP", "RAYON_NUM_THREADS"}}
    environment.update(values, LC_ALL="C")
    command = ["/usr/bin/time", "-v", *prefix, str(executable)]
    case = {"log_witness": n, "trial": trial, "status": "RUNNING", "log": log.name,
            "command": command, "environment": values}
    report["cases"].append(case)
    write_json(output / "run.json", report)
    print(f"QAFold N=2^{n}, trial {trial}; see {log}", flush=True)
    try:
        with log.open("w") as handle:
            result = subprocess.run(command, cwd=ROOT, env=environment,
                                    stdout=handle, stderr=subprocess.STDOUT)
        case.update(exit_code=result.returncode, log_sha256=sha256(log))
        if result.returncode:
            raise ValueError(f"Benchmark exited {result.returncode}; see {log}")
        metrics = parse_metrics(log, n, threads)
        if sha256(executable) != report["build"]["executable_sha256"]:
            raise ValueError("Benchmark executable changed during measurement")
        write_json(output / f"{stem}.json", metrics)
        case.update(status="PASS", metrics=metrics)
    except BaseException as error:
        case.update(status="FAILED", error=str(error))
        raise
    finally:
        write_json(output / "run.json", report)


def write_summary(output, report, sizes):
    keys = ("commit_s", "opening_decide_s", "prover_s", "proof_bytes", "verifier_s")
    fields = ["log_witness", "trials", *keys, "hash_suite"]
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for n in sizes:
            group = [case["metrics"] for case in report["cases"]
                     if case["log_witness"] == n and case["status"] == "PASS"]
            writer.writerow({
                "log_witness": n, "trials": len(group), "hash_suite": "blake3",
                **{key: statistics.median(row[key] for row in group) for key in keys},
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "paper"))
    parser.add_argument("--output", required=True, type=Path,
                        help="New run directory outside checkout or under runs/")
    parser.add_argument("--log-min", type=int, default=30, choices=[30], help="Fixed paper exponent")
    parser.add_argument("--log-max", type=int, default=30, choices=[30], help="Fixed paper exponent")
    parser.add_argument("--trials", type=int, default=3, help="Paper trials per point")
    parser.add_argument("--cpus", help="Paper-mode list of 32 distinct physical CPUs (default: automatic)")
    parser.add_argument("--numa-nodes", help="Paper-mode NUMA interleave nodes, e.g. 0,1")
    parser.add_argument("--jobs", type=int, default=4, help="Cargo build jobs")
    parser.add_argument("--offline", action="store_true", help="Require cached Cargo dependencies")
    parser.add_argument("--target-dir", type=Path, help="Cargo build/cache directory")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without compiling or measuring")
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    if args.jobs < 1 or args.trials < 1:
        parser.error("Build job and trial counts must be positive")
    if smoke and (args.cpus or args.numa_nodes):
        parser.error("CPU and NUMA pinning options are for paper mode")
    output = args.output.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "runs"):
        parser.error("Use a new external run directory or a new path inside runs/")
    if output == ROOT / "runs" or output.exists():
        parser.error("Choose a new run directory")
    sizes = [14] if smoke else [30]
    trials, threads = (1, 2) if smoke else (args.trials, 32)
    if args.cpus:
        if len(cpu_list(args.cpus)) != threads:
            parser.error(f"Expected exactly {threads} distinct CPU identifiers")
    if args.numa_nodes:
        cpu_list(args.numa_nodes)
    report = {
        "status": "PLANNED", "mode": args.mode, "hash_suite": "blake3",
        "log_witness": sizes, "trials_per_point": trials, "threads": threads,
        "benchmark": BENCH, "build_command": build_command(args),
        "parameters": settings(sizes[0], threads), "cases": [],
        "cpu_policy": "unbound" if smoke else (args.cpus or "automatic distinct physical cores"),
        "numa_interleave_nodes": args.numa_nodes,
        "measurement_scope": "Current source; commit plus merged Open/Decide, "
                             "canonical serialized proof bytes, full verification",
    }
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return
    if not sys.platform.startswith("linux"):
        parser.error("Run benchmarks using Linux or WSL")
    if not Path("/usr/bin/time").is_file():
        parser.error("GNU time is required at /usr/bin/time")
    prefix, cpus = benchmark_prefix(args, threads)
    report.update(cpu_affinity=cpus, platform=platform.platform(), status="RUNNING")
    if not smoke:
        report["physical_cores"] = [
            {"cpu": cpu, "socket": socket, "core": core}
            for cpu in cpus for socket, core in [physical_core(cpu)]
        ]
    output.mkdir(parents=True)
    write_json(output / "run.json", report)
    try:
        record_environment(prefix, output)
        before = source_hashes()
        write_json(output / "source-hashes.json", before)
        report["source_manifest_sha256"] = sha256(output / "source-hashes.json")
        executable = build(args, output, report)
        if source_hashes() != before:
            raise ValueError("Source changed during build")
        for n in sizes:
            for trial in range(1, trials + 1):
                run_trial(executable, output, prefix, n, trial, threads, report)
        if source_hashes() != before:
            raise ValueError("Source changed during measurement")
        write_summary(output, report, sizes)
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAILED", error=str(error))
        raise
    finally:
        write_json(output / "run.json", report)
    print(f"PASS: {len(report['cases'])} accepted trials; see {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
