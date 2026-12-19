"""Run a named upstream MLIR Transform sequence on a separate payload."""

from pathlib import Path
from subprocess import run

from merlin.common.text import identifier
from merlin.runtime.artifact import llvm_tool


def is_sequence_file(name: str) -> bool:
    """The authored sequence has a simple filename in the OOT pass directory."""
    return name.endswith(".mlir") and identifier(name.removesuffix(".mlir"))


def apply_sequence(payload: str, sequence: Path, *, timeout: float = 120, tool: Path | None = None) -> str:
    """Load the sequence with upstream MLIR and return only the rewritten payload.

    A native tool can transform registered upstream operations in the payload.
    Target operations in generic form pass through as unregistered operations.
    """
    if not is_sequence_file(sequence.name) or not sequence.is_file():
        raise ValueError(f"expected a local MLIR Transform sequence, got {sequence.name!r}")
    # Use a simple relative filename in MLIR's pass-option grammar. The
    # repository and its parents can contain spaces or other delimiters.
    pipeline = (
        "builtin.module("
        f"transform-preload-library{{transform-library-paths={sequence.name}}},"
        "transform-interpreter)"
    )
    result = run([(tool or llvm_tool("mlir-opt")).resolve(), "--allow-unregistered-dialect",
                  "--mlir-print-op-generic", f"--pass-pipeline={pipeline}"],
                 cwd=sequence.parent, input=payload, text=True, capture_output=True,
                 timeout=timeout)
    if result.returncode:
        raise ValueError(f"Transform sequence {sequence.name}: {result.stderr.strip()[-2000:]}")
    return result.stdout
