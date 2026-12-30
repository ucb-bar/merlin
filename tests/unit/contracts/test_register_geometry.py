"""State banks, numerical formats and indexed ports must describe one physical capacity."""

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import _load_bundled
from merlin.contracts.isa.operands import Registers, record
from tests.fixtures.compute_spec import example


@pytest.mark.parametrize("spec", ["atlas", "gemmini", "mx_gemmini"])
@pytest.mark.parametrize("change,reason", [
    ({"count": 0}, "count"), ({"lanes": -2}, "lanes"), ({"rows": True}, "rows"),
    ({"wraps": 1}, "boolean"), ({"extra": 1}, "expected register"), ({"format": "missing"}, "unknown register"),
])
def test_invalid_state_is_rejected_before_use(spec, change, reason):
    design = load_design(f"examples/designs/{spec}/spec")
    bank = next(iter(design.isa["state"].values()))
    bank.update(change)
    with pytest.raises(ValueError, match=reason):
        design.validate()


def test_register_rows_require_integral_bytes():
    design = load_design("examples/designs/mx_gemmini/spec")
    design.isa["state"]["mesh"].update(format="fp6", lanes=1)
    with pytest.raises(ValueError, match="whole number"):
        design.validate()
    design.isa["state"]["mesh"]["lanes"] = 4
    design.validate()
    assert design.memory("mesh")["row_bytes"] == 3


def test_indexed_register_storage_has_the_same_checks_as_memory(tmp_path):
    design = _load_bundled(example(tmp_path))
    bank = Registers(1, 5, 13, "byte")
    design.isa["state"] = {"buffer": record(bank)}
    design.software["indexed"]["row_peak"]["inputs"][0] = "buffer"
    design.validate()
    assert design.memory("buffer")["bytes"] == 65
    for alias in ("samples", "host"):
        design.isa["state"][alias] = record(bank)
        with pytest.raises(ValueError, match="distinct"):
            design.validate()
        del design.isa["state"][alias]
    design.isa["state"]["buffer"]["rows"] = 4
    with pytest.raises(ValueError, match="exceeds buffer"):
        design.validate()
    design.numerics["formats"]["byte"]["kind"] = "unsigned_integer"
    with pytest.raises(ValueError, match="incompatible unsigned"):
        design.validate()
