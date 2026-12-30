"""Stored tensors share one open file."""

import os

import numpy as np
import pytest

from merlin.verification.numerical import read_safetensors

save_file = pytest.importorskip("safetensors.numpy").save_file


def test_a_file_of_many_tensors_holds_one_descriptor(tmp_path):
    saved = {f"t{i}": np.arange(i, i + 6, dtype=(np.uint8, np.float32, np.int64)[i % 3]).reshape(2, 3)
             for i in range(100)}
    saved["scalar"] = np.array(3.5, np.float32)
    saved["empty"] = np.zeros((0, 4), np.float32)
    save_file(saved, tmp_path / "weights.safetensors")
    before = len(os.listdir("/proc/self/fd"))
    tensors = read_safetensors(tmp_path / "weights.safetensors")
    assert len(os.listdir("/proc/self/fd")) - before == 1
    assert tensors.keys() == saved.keys()
    for key, value in saved.items():
        assert tensors[key].dtype == value.dtype and tensors[key].shape == value.shape
        assert tensors[key].tobytes() == value.tobytes()
