"""What the tests of NVDLA's image checker share: the checker itself, and images made of rows of ``isa_operations.py``."""

from pathlib import Path

import numpy as np

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operations import Use, lower
from merlin.oot.grading import image_panel

NVDLA = Path(__file__).resolve().parents[3] / "examples/designs/nvdla"
DESIGN = load_design(NVDLA / "spec")
CHECKER = image_panel._checker(NVDLA / "experiments/compiler-from-spec/evaluator/image_checker.py")
FLUSH = [("CDMA_READ_S_CBUF_FLUSH_STATUS", {"flush_done": 1})]


def wait(group, *, clear=True):
    """Wait for the SDP layer of this register group, and clear its bit."""
    bit = {f"sdp_done_status{group}": 1}
    return [("GLB_READ_S_INTR_STATUS", bit), *([("GLB_S_INTR_STATUS", bit)] if clear else [])]


def layer(operation, formats, **arguments):
    """The accesses that configure and launch a layer, whatever the registers held before."""
    return [(command.instruction, command.fields) for command in lower(DESIGN, [Use(operation, formats, arguments)])[0]]


def code(requests):
    """The words of an image, as bytes."""
    names = {mode["id"]: [operand["name"] for operand in mode["operands"]] for mode in DESIGN.isa["instructions"]}
    return np.array([encode(DESIGN.isa["instructions"], name, dict.fromkeys(names[name], 0) | fields) for name, fields in requests],
                    "<u8").tobytes()
