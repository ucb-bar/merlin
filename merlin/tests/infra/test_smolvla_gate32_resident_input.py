"""The resident gate runner must stage BF16 in the Atlas input tile layout."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

from merlin.common.paths import repo_root


def test_gate32_activation_payload_uses_physical_pair_halves() -> None:
    pytest.importorskip("atlas_mlir_native")
    example = repo_root() / "examples/atlas/whole-model"
    sys.path.insert(0, str(example))
    try:
        spec = importlib.util.spec_from_file_location(
            "resident_gate32_example", example / "compile_smolvla_gate32_resident.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(example))

    # Each logical lane is distinct; a row-major staging regression cannot
    # pass by symmetry or repeated values.
    words = np.arange(1024, dtype=np.uint16).reshape(32, 32)
    logical, physical = module.physical_activation_input(words)
    expected = b"".join(
        words[row, start : start + 16].astype("<u2").tobytes() for start in (0, 16) for row in range(32)
    )
    assert logical == words.astype("<u2").tobytes()
    assert physical == expected
    assert physical != logical
