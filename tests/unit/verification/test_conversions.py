"""Read captured tensors and anchor quantizes and static per-head attention planes."""

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from merlin.api import load_bundle, prepare
from merlin.infra.artifacts import file_sha256
from merlin.verification import reference
from merlin.verification.numerical import (
    anchored_check,
    conversion_index,
    is_quantize,
    load_program,
    read_safetensors,
    verify_program,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "frontend"
ATTENTION = FIXTURES / "attention-int8"


def test_tiled_arguments_share_one_read_only_mapping(tmp_path):
    path = tmp_path / "inputs.safetensors"
    records = {"x": {"dtype": "I8", "shape": [2], "data_offsets": [0, 2]},
               "y": {"dtype": "I16", "shape": [], "data_offsets": [2, 4]},
               "empty": {"dtype": "F32", "shape": [0, 3], "data_offsets": [4, 4]}}

    def read():
        header = json.dumps(records).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<bbh", 7, -3, 257))
        return read_safetensors(path)

    values = read()
    assert values["x"].base is values["y"].base
    assert all(not value.flags.writeable for value in values.values())
    assert values["x"].tolist() == [7, -3]
    assert values["y"].shape == () and values["y"].item() == 257
    assert values["empty"].shape == (0, 3)
    records["x"]["data_offsets"][1] = 3
    with pytest.raises(ValueError, match="tensor byte range"):
        read()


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
