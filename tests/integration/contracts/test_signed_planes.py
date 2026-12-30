"""Exercise exact host recombination, tails, grouping and corruption of packed tiles."""

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.testgen.support import signed_planes
from merlin.testgen.support.windows import WindowProduct


@pytest.mark.parametrize("name", ["atlas", "mx_gemmini"])
def test_signed_bytes_and_window_groups(name, monkeypatch):
    pytest.importorskip("torch")
    design = load_design(f"examples/designs/{name}/spec")
    real = signed_planes.evaluate_virtual_tile
    for mapping in signed_planes.virtual_tile_signatures(design):
        sample = signed_planes.SignedPlanes(design, mapping)
        a = np.array([[-128, -1, 0, 1, 127], [1, 2, -3, 4, 5]], dtype=np.int8)
        b = np.array([[1, 0, -1, 1, -1]], dtype=np.int8).T
        np.testing.assert_array_equal(sample.dot(a, b), a.astype(np.int32) @ b)
        with pytest.raises(ValueError, match="signed byte matrices"):
            sample.dot(a.view(np.uint8), b)
        geometry = WindowProduct((2, 4, 5, 6), (6, 2, 2, 3), (2, 1), (1, 0), (2, 1), groups=2)
        args, outputs, receipt = signed_planes.sample_window(design, mapping, geometry, True)
        assert receipt["tiles"] >= 2 and not receipt["device_executed"]
        assert {(r["lhs_weight"], r["rhs_weight"]) for r in receipt["plane_pairs"]} == {
            (1, 1), (1, 128), (128, 1), (128, 128)
        }
        assert sum(r["count"] for r in receipt["plane_pairs"]) == receipt["tiles"]
        image, kernel, bias = args
        repeated = sample.window(geometry, *args)[1]
        assert repeated["plane_pairs"] == receipt["plane_pairs"]
        assert repeated["tiles_sha256"] == receipt["tiles_sha256"]
        padded = np.pad(image.astype(np.int32), [(0, 0), (0, 0), (1, 1), (0, 0)])
        for batch, f, i, j in np.ndindex(outputs[0].shape):
            channel = f // 3 * 2
            patch = padded[batch, channel:channel+2, 2*i:2*i+3:2, j:j+3]
            assert outputs[0][batch, f, i, j] == (patch * kernel[f]).sum() + bias[f]

        def corrupt(*args):
            data = real(*args)
            return bytes([data[0] ^ 1]) + data[1:]

        with monkeypatch.context() as patch:
            patch.setattr(signed_planes, "evaluate_virtual_tile", corrupt)
            with pytest.raises(ValueError, match="digit product"):
                sample.dot(a, b)
