#!/usr/bin/env python3
"""Compile a generated Atlas C application to an RV64GC object without linking.

The local headers only declare standard functions in a bare-metal environment.
They do not supply a math library, platform runtime, or device implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

DECLARATIONS = {
    "string.h": (
        "#ifndef ATLAS_PROBE_STRING_H\n#define ATLAS_PROBE_STRING_H\n"
        "#include <stddef.h>\nvoid *memcpy(void *, const void *, size_t);\n"
        "void *memset(void *, int, size_t);\n#endif\n"
    ),
    "math.h": (
        "#ifndef ATLAS_PROBE_MATH_H\n#define ATLAS_PROBE_MATH_H\nfloat cosf(float);\nfloat sinf(float);\n#endif\n"
    ),
}
UNRESOLVED = {"cosf", "memcpy", "memset", "sinf"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(args: argparse.Namespace) -> dict:
    args.out_dir.mkdir(parents=True, exist_ok=False)
    headers = args.out_dir / "headers"
    headers.mkdir()
    for name, content in DECLARATIONS.items():
        (headers / name).write_text(content)
    obj = args.out_dir / "application-rv64.o"
    command = [
        "clang",
        "--target=riscv64-unknown-elf",
        "-march=rv64gc",
        "-mabi=lp64d",
        "-O1",
        "-ffreestanding",
        "-std=c11",
        "-I",
        str(headers),
        "-c",
        str(args.combined_c),
        "-o",
        str(obj),
    ]
    compile_result = subprocess.run(command, capture_output=True, text=True, check=False)
    if compile_result.returncode or compile_result.stderr.strip():
        raise ValueError(f"RV64 object compilation failed: {compile_result.stderr}")
    symbols = subprocess.run(["nm", "-u", str(obj)], capture_output=True, text=True, check=True)
    unresolved = sorted(line.split()[-1] for line in symbols.stdout.splitlines() if line.strip())
    if set(unresolved) != UNRESOLVED:
        raise ValueError(f"RV64 unresolved symbol contract changed: {unresolved}")
    elf = subprocess.run(["readelf", "-h", str(obj)], capture_output=True, text=True, check=True).stdout
    if "Machine:                           RISC-V" not in elf or "double-float ABI" not in elf:
        raise ValueError("RV64 object machine or ABI differs")
    version = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return {
        "schema": "merlin.atlas_rv64_generated_application_object_probe.v1",
        "combined_c_sha256": _sha(args.combined_c),
        "header_sha256": {name: _sha(headers / name) for name in DECLARATIONS},
        "object_sha256": _sha(obj),
        "object_bytes": obj.stat().st_size,
        "compiler": version,
        "target": "riscv64-unknown-elf",
        "march": "rv64gc",
        "mabi": "lp64d",
        "unresolved_symbols": unresolved,
        "compiled": True,
        "linked": False,
        "host_isa_executed": False,
        "atlas_device_executed": False,
        "source_equivalence_qualified": False,
        "next_gate": "bind_and_hash_RV64_math_archive_and_libc_symbols_then_link_platform_contexts",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-c", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out_dir.exists():
        parser.error("fresh output paths required")
    report = probe(args)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"compiled": report["compiled"], "unresolved_symbols": report["unresolved_symbols"]}))


if __name__ == "__main__":
    main()
