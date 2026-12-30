"""Evaluator-private reuse of successful, deterministic development build steps.

Never execute a cached script or load Python objects. Callers identify all inputs
and restore their own outputs. Every downstream check still runs.
"""

import json
import os
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from merlin.common import digest
from merlin.infra.phase_usage import LOG_ENV

ENV = "MERLIN_EXECUTION_RECEIPTS"
FRESH_ENV = "MERLIN_OOT_FRESH"
MAX_BYTES = 8 << 20


def enabled():
    return bool(os.getenv(ENV)) and not any(os.getenv(key) == "1" for key in (
        "MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION", FRESH_ENV,
    ))


def tool(path: Path):
    """Hash pinned tools once per stable filesystem identity, never by mtime alone."""
    path = path.resolve(strict=True)
    return [str(path), digest.cached("build-tool", str(path), lambda: digest.file_signature(path),
                                     lambda: digest.sha256_file(path))]


def log(step, hit):
    if path := os.getenv(LOG_ENV):
        try:
            with Path(path).open("a") as stream:
                stream.write(json.dumps({"phase": "reuse", "step": step, "hit": hit}) + "\n")
        except OSError:
            pass


def _read(path, key):
    try:
        if path.stat().st_size <= MAX_BYTES + 64:
            data = path.read_bytes()
            if data[:64] == digest.sha256_bytes(key.encode() + data[64:]).encode():
                return data[64:]
    except OSError:
        pass
    return None


def reuse(step, inputs, build):
    """Return (bytes, hit). Concurrent identical requests share a single successful build."""
    if inputs is None or not enabled():
        return build(), False
    key = digest.canonical_sha256(["build.v1", step, inputs])
    root = Path(os.environ[ENV]) / "build" / step
    path = root / key[:2] / key
    path.parent.mkdir(parents=True, exist_ok=True)
    # Striped locks bound the number of lock files in long campaigns.
    with (root / (key[:3] + ".lock")).open("a") as lock:
        flock(lock, LOCK_EX)
        data = _read(path, key)
        log(step, data is not None)
        if data is not None:
            return data, True
        data = build()
        if data is not None and len(data) <= MAX_BYTES:
            with TemporaryDirectory(dir=path.parent) as directory:
                staging = Path(directory) / "payload"
                staging.write_bytes(digest.sha256_bytes(key.encode() + data).encode() + data)
                staging.replace(path)
        return data, False
