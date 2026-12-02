"""Invoke an explicitly selected target's out-of-tree bringup adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def compile_with_adapter(
    *,
    target: str,
    workload: str,
    virtual_ir: Path | None,
    source_receipt: Path | None,
    output: Path,
    compiler_bin: Path | None,
    compiler_source: Path | None,
    profile_kernel_cycles: bool = False,
) -> dict[str, object]:
    root = Path(__file__).resolve().parents[3]
    adapter = root / "examples" / target / "whole-model" / "compile_resident_virtual.py"
    if not adapter.is_file() or adapter.is_symlink():
        raise FileNotFoundError(f"no ordinary bringup adapter for selected target {target!r}")
    request = {
        "workload": workload,
        "virtual_ir": str(virtual_ir) if virtual_ir is not None else None,
        "source_receipt": str(source_receipt) if source_receipt is not None else None,
        "output": str(output),
        "compiler_bin": str(compiler_bin) if compiler_bin is not None else None,
        "compiler_source": str(compiler_source) if compiler_source is not None else None,
        "profile_kernel_cycles": profile_kernel_cycles,
    }
    process = subprocess.run([sys.executable, str(adapter), json.dumps(request)], text=True, capture_output=True)
    if process.returncode:
        raise RuntimeError(f"bringup adapter refused request: {process.stderr.strip()}")
    result = json.loads(process.stdout)
    if not isinstance(result, dict) or result.get("target") != target or result.get("workload") != workload:
        raise ValueError("bringup adapter result does not bind selected target and workload")
    return result
