"""Anchoring at every recorded int8 conversion: quantizes and static per-head attention planes."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from merlin.api import load_bundle, prepare
from merlin.infra.artifacts import file_sha256
from merlin.verification import reference
from merlin.verification.numerical import (
    anchored_check, conversion_index, is_quantize, load_program, same_outputs, verify_program,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "frontend"
ATTENTION = FIXTURES / "attention-int8"


def test_attention_program_anchors_quantizes_and_planes():
    (program,) = prepare(load_bundle(ATTENTION))
    module = reference.parse(program.prepared_text)
    marked = [op for op in module.walk() if conversion_index(op) is not None]
    quantizes = [op for op in marked if is_quantize(op)]
    assert len(marked) == program.census["received"]["int8_conversions"] > len(quantizes) > 0
    report = verify_program(ATTENTION, program.name, program.received_text, program.prepared_text)
    assert report["ok"] and report["rewrite"]["observed"]["int8_conversion"] == len(marked)
    assert report["anchored"]["conversions"] == report["anchored"]["recorded"] == len(marked)


def test_a_wrong_plane_value_is_not_a_rounding_tie(tmp_path):
    root = tmp_path / "bundle"
    shutil.copytree(ATTENTION, root)
    manifest = json.loads((root / "bundle.json").read_text())
    path = root / manifest["programs"][0]["dir"] / "int8_conversions.npz"
    with np.load(path) as data:
        values = {k: data[k] for k in data.files}
    last = f"c{len(values) - 1}"
    values[last] = np.clip(values[last].astype(np.int16) + 5, -128, 127).astype(np.int8)
    np.savez(path, **values)
    manifest["programs"][0]["files"]["int8_conversions.npz"]["sha256"] = file_sha256(path)
    (root / "bundle.json").write_text(json.dumps(manifest))
    (program,) = prepare(load_bundle(root))
    report = anchored_check(program.prepared_text, load_program(root, program.name), _policy())
    flipped = [row for row in report["flipped"] if row["index"] == len(values) - 1]
    assert not report["ok"] and flipped and flipped[0]["max_code_difference"] > 1


def _policy():
    from merlin.verification.numerical import FloatPolicy

    return FloatPolicy()


@pytest.mark.parametrize("element", ["f8E4M3FN", "bf16"])
def test_floating_outputs_may_differ_a_little(element):
    """NumPy does not count the short floats as floating."""
    numbers = np.append(np.linspace(1, 100, 63), np.nan).astype(reference.storage_dtype(element))
    near, far = (numbers * np.asarray(factor, numbers.dtype) for factor in (1.125 if element == "f8E4M3FN" else 1.01, 2))
    near = np.where(np.arange(64) % 16, numbers, near)
    lost = np.where(np.arange(64) == 3, np.asarray(np.nan, numbers.dtype), numbers)
    assert [same_outputs([numbers], [other])["ok"] for other in (numbers, near, far, lost)] == [True, True, False, False]


def test_one_different_integer_is_refused():
    integers = np.arange(1000, dtype=np.int32)
    assert not same_outputs([integers, integers], [np.where(integers == 999, 998, integers), integers])["ok"]
