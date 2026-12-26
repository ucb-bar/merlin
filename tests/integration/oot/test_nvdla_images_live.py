"""One device image on NVIDIA's C model of NVDLA, from its words to the verdict of the checker.

Skipped unless ``MERLIN_EXT_NVDLA_SIMS`` names the directory that ``examples/designs/nvdla/sims/build.sh`` built. About a second.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects.builtin import FunctionType, TensorType, i8

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from nvdla_fixture import CHECKER, DESIGN, FLUSH, code, layer  # noqa: E402

from merlin.common.digest import sha256_file  # noqa: E402
from merlin.contracts.numerics.data_format import DataFormat  # noqa: E402
from merlin.oot.grading.image_panel import difference  # noqa: E402

RUNNER = Path(os.environ.get("MERLIN_EXT_NVDLA_SIMS", "")) / "bin/nvdla-cmod"
pytestmark = pytest.mark.skipif(not RUNNER.is_file(), reason="no build of NVDLA's C model")

X, W, Y = 0x8000_0000, 0x8000_0100, 0x8000_0200
ATOMS = [{"axis": 0, "stride": 8}, {"axis": 1, "divide": 8, "stride": 40}, {"axis": 1, "modulo": 8, "stride": 1}]


@pytest.mark.parametrize("scale,passed", ((2.0**-7, True), (2.0**-6, False)))
def test_only_the_numbers_decide(tmp_path, scale, passed):
    """The image lacks its last wait. That is a note, and it is in the summary of a wrong image only."""
    rng = np.random.default_rng(1)
    a, b = (rng.integers(-128, 128, shape, np.int8) for shape in ((5, 10), (10, 9)))
    exact = (a.astype(int) @ b) * 2.0**-7
    expected = np.clip(np.trunc(exact + np.copysign(0.5, exact)), -128, 127).astype(np.int8).tobytes()
    request = layer("matmul", {"a": "int8", "b": "int8", "y": "int8", "scale": "scale"}, conv_group=0, sdp_group=0, m=5, k=10, n=9,
                    a=X, b=W, y=Y, data_banks=1, weight_banks=1, scale=DataFormat.from_record(
                        "scale", DESIGN.numerics["formats"]["scale"]).element.encode(scale), **{"a.pitch": 40, "y.pitch": 40})
    abi = {"schema": CHECKER.SCHEMA,
           "inputs": [{"index": 0, "layout": "strided", "address": X, "bytes": 80, "terms": ATOMS},
                      {"index": 1, "layout": "kernels", "address": W, "bytes": 96, "axes": [None, None, 0, 1]}],
           "outputs": [{"index": 0, "layout": "strided", "address": Y, "bytes": 80, "terms": ATOMS}]}
    signature = FunctionType.from_lists([TensorType(i8, [5, 10]), TensorType(i8, [10, 9])], [TensorType(i8, [5, 9])])

    def judge(index, found):
        problem = difference(found, expected, signature.outputs.data[index])
        return problem and f"output {index}: {problem}"

    image = SimpleNamespace(record={"device_image": {"format": "raw-le64"}}, abi=abi, code=code([*FLUSH, *request]))
    result = CHECKER.check(image, [a.tobytes(), b.tobytes()], [expected], tmp_path / "run", judge=judge, runner=RUNNER,
                           runner_sha256=sha256_file(RUNNER), design=DESIGN, signature=signature)
    note, = result["notes"]
    assert result["passed"] is passed and note.startswith("the image ends while")
    assert result["summary"] == ("right" if passed else f"{result['problems'][0]}. Note: {note}")
