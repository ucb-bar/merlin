import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from merlin.infra.artifacts import file_sha256

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "frontend"


@pytest.fixture
def bundle_copy(tmp_path):
    """A writable copy of a fixture bundle, and a helper that edits a program file in place
    and records its new hash (so the edit is admitted by hashing and must fail a rule)."""

    def make(fmt: str):
        root = tmp_path / fmt
        shutil.copytree(FIXTURES / fmt, root)

        def rewrite(file: str, change, *, rehash: bool = True) -> None:
            path = root / "programs" / "forward" / file
            path.write_text(change(path.read_text()))
            if rehash:
                manifest = json.loads((root / "bundle.json").read_text())
                manifest["programs"][0]["files"][file]["sha256"] = file_sha256(path)
                (root / "bundle.json").write_text(json.dumps(manifest))

        return root, rewrite

    return make


@pytest.fixture
def authored_bundle(tmp_path):
    """Write an as-authored bundle of one program. A tensor is a name and an array, or raw words and their type."""

    def make(text: str, arguments: dict, results: list, *, integer_contractions: int = 0):
        directory = tmp_path / "forward"
        directory.mkdir()
        (directory / "model.mlir").write_text(text)
        rows = {}
        for file, tensors in (("inputs.safetensors", arguments),
                              ("outputs.safetensors", {f"out{i}": value for i, value in enumerate(results)})):
            header, data, rows[file] = {}, b"", []
            for index, (key, value) in enumerate(tensors.items()):
                value, dtype = value if isinstance(value, tuple) else (value, None)
                dtype = dtype or {"f": "f", "i": "i", "u": "ui"}[value.dtype.kind] + str(8 * value.itemsize)
                stored = np.ascontiguousarray(value).tobytes()
                header[key] = {"dtype": dtype.upper().replace("UI", "U"), "shape": list(value.shape),
                               "data_offsets": [len(data), len(data) + len(stored)]}
                data += stored
                rows[file].append({"index": index, "key": key, "dtype": dtype, "shape": list(value.shape)})
            header = json.dumps(header).encode()
            (directory / file).write_bytes(struct.pack("<Q", len(header)) + header + data)
        files = ("model.mlir", *rows)
        (tmp_path / "bundle.json").write_text(json.dumps({
            "schema": "m2m.bundle", "format": "as_authored", "workload": {"name": "authored"}, "programs": [{
                "name": "forward", "dir": "forward", "entry": "forward",
                "census": {"integer_contractions": integer_contractions},
                "arguments": [{**row, "name": row["key"], "kind": "input", "source": "inputs.safetensors"}
                              for row in rows["inputs.safetensors"]],
                "results": [{**row, "golden": "outputs.safetensors"} for row in rows["outputs.safetensors"]],
                "files": {name: {"sha256": file_sha256(directory / name)} for name in files},
            }]}))
        return tmp_path

    return make
