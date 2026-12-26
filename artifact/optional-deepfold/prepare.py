#!/usr/bin/env python3
"""Prepare and run an optional pinned DeepFold comparison outside the artifact tree."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

import integration

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "upstream.json").read_text(encoding="utf-8"))
TOOLCHAIN = "nightly-2026-03-21"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "switchfold" / ("deepfold-" + SPEC["revision"] + "-integration-v1")


def require_external(cache: Path) -> None:
    repository = HERE.parent.parent
    if cache == repository or repository in cache.parents:
        raise ValueError("The prepared source/cache must be outside the artifact repository")
    if cache == Path(cache.anchor) or cache == Path.home().resolve():
        raise ValueError("Choose a dedicated cache directory")


def input_identities() -> dict[str, str]:
    names = ["upstream.json", "integration.py", "prepare.py", "Cargo.toml.in", "Cargo.lock", "upstream-prepared.lock", "benchmark.rs"]
    return {name: sha((HERE / name).read_bytes()) for name in names}


def archive_files(data: bytes) -> dict[str, bytes]:
    if sha(data) != SPEC["archive_sha256"]:
        raise ValueError("Upstream archive SHA256 mismatch; no files were extracted")
    result = {}
    prefix = "DeepFold-Hyperplonk-" + SPEC["revision"]
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if not path.parts or path.parts[0] != prefix or path.is_absolute() or ".." in path.parts:
                raise ValueError("Unexpected archive path")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("Links and special files are not accepted")
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            if relative in result:
                raise ValueError("Duplicate archive path")
            contents = archive.extractfile(member).read()
            expected = SPEC["files"].get(relative)
            if not expected or sha(contents) != expected["sha256"] or len(contents) != expected["size"]:
                raise ValueError("Unexpected upstream file: " + relative)
            result[relative] = contents
    if set(result) != set(SPEC["files"]):
        raise ValueError("Upstream archive file set mismatch")
    return result


def check_cache(cache: Path) -> dict:
    require_external(cache)
    receipt = json.loads((cache / "receipt.json").read_text(encoding="utf-8"))
    if receipt["upstream_revision"] != SPEC["revision"] or receipt["scaffold_sha256"] != input_identities():
        raise ValueError("Prepared cache belongs to different upstream/scaffold inputs")
    actual_source = {path.relative_to(cache).as_posix() for path in (cache / "source").rglob("*") if path.is_file()}
    expected_source = {name for name in receipt["prepared_sha256"] if name.startswith("source/")}
    if actual_source != expected_source:
        raise ValueError("Prepared source file set was modified")
    for relative, digest in receipt["prepared_sha256"].items():
        if sha((cache / relative).read_bytes()) != digest:
            raise ValueError("Prepared cache was modified: " + relative)
    return receipt


def prepare(cache: Path, archive_path: Path | None) -> dict:
    require_external(cache)
    if cache.exists():
        return check_cache(cache)
    if archive_path:
        data = archive_path.read_bytes()
        acquisition = "supplied exact upstream archive"
    else:
        request = urllib.request.Request(SPEC["archive_url"], headers={"User-Agent": "SwitchFold-optional-comparison/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024:
            raise ValueError("Unexpected archive size")
        acquisition = "downloaded directly from pinned upstream URL"
    contents = archive_files(data)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".deepfold-prepare-", dir=cache.parent) as temporary:
        stage = Path(temporary) / "prepared"
        source = stage / "source"
        for name, blob in contents.items():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        integration.apply(source, HERE / "upstream-prepared.lock")
        patch = []
        for name, change in SPEC["integration_changes"].items():
            prepared = (source / name).read_bytes()
            if sha(prepared) != change["after_sha256"]:
                raise ValueError("Integration output mismatch: " + name)
            patch.extend(difflib.unified_diff(contents[name].decode().splitlines(keepends=True), prepared.decode().splitlines(keepends=True), fromfile="upstream/" + name, tofile="prepared/" + name))
        (stage / "integration.diff").write_text("".join(patch), encoding="utf-8", newline="\n")
        harness = stage / "harness"
        (harness / "src").mkdir(parents=True)
        shutil.copyfile(HERE / "benchmark.rs", harness / "src/main.rs")
        shutil.copyfile(HERE / "Cargo.toml.in", harness / "Cargo.toml")
        shutil.copyfile(HERE / "Cargo.lock", harness / "Cargo.lock")
        (stage / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "' + TOOLCHAIN + '"\n', encoding="utf-8")
        identities = {path.relative_to(stage).as_posix(): sha(path.read_bytes()) for path in stage.rglob("*") if path.is_file()}
        receipt = {
            "schema": "switchfold-optional-deepfold/v1", "upstream_revision": SPEC["revision"],
            "upstream_url": SPEC["upstream"], "archive_sha256": SPEC["archive_sha256"],
            "acquisition": acquisition, "upstream_file_count": len(contents),
            "scaffold_sha256": input_identities(), "prepared_sha256": identities,
            "integration_diff": "integration.diff", "license_status": "unresolved upstream permission; no license grant asserted",
            "historical_result_replacement": False,
        }
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        stage.rename(cache)
    return receipt


def run(cache: Path, command: str, forwarded: list[str], offline: bool) -> int:
    if not sys.platform.startswith("linux"):
        raise ValueError("Benchmark compilation and execution require Linux/WSL")
    check_cache(cache)
    cargo = ["cargo", "+" + TOOLCHAIN, "run" if command == "run" else "build", "--release", "--locked", "--manifest-path", str(cache / "harness/Cargo.toml"), "--bin", "deepfold_experiment"]
    if offline:
        cargo.append("--offline")
    if command == "run":
        cargo += ["--"] + forwarded
    elif forwarded:
        raise ValueError("Benchmark arguments are only valid with run")
    environment = os.environ.copy()
    environment.setdefault("CARGO_BUILD_JOBS", "2")
    environment.setdefault("RAYON_NUM_THREADS", "64")
    print(json.dumps({"command": cargo, "platform": platform.platform(), "toolchain": TOOLCHAIN,
                      "configured_rayon_threads": environment["RAYON_NUM_THREADS"], "native_deepfold_workers": 1,
                      "note": "Fresh optional-harness validation; historical logs and CSVs are not updated"}), flush=True)
    return subprocess.run(cargo, cwd=cache, env=environment).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "check", "build", "run"])
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--archive", type=Path, help="Previously downloaded exact upstream .tar.gz; avoids network")
    parser.add_argument("--offline", action="store_true", help="Disable Cargo network access for build/run")
    arguments, forwarded = parser.parse_known_args()
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    cache = arguments.cache.expanduser().resolve()
    if arguments.command in ("prepare", "check"):
        if forwarded:
            parser.error("Unexpected arguments: " + " ".join(forwarded))
        receipt = prepare(cache, arguments.archive) if arguments.command == "prepare" else check_cache(cache)
        print(json.dumps({"status": "PREPARED" if arguments.command == "prepare" else "VERIFIED", "cache": str(cache), "upstream_revision": receipt["upstream_revision"], "license_status": receipt["license_status"]}, indent=2))
        return 0
    return run(cache, arguments.command, forwarded, arguments.offline)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        print("error: " + str(error), file=sys.stderr)
        raise SystemExit(2)
