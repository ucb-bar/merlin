"""Exercise the independent six-file compute example as an authored design."""

from importlib.util import find_spec

import numpy as np
import pytest

from merlin.contracts.authored import _call_bundled, _load_bundled
from merlin.contracts.isa import decode, decode_payload, encode
from merlin.contracts.kernels import kernels
from merlin.contracts.lint import check_python
from merlin.contracts.numerics.arithmetic import floating, unsigned
from merlin.testgen.qualification.indexed import evaluate
from tests.fixtures.compute_spec import example


def test_documented_reduction_checks_encoding_shape_and_storage(tmp_path):
    root = example(tmp_path)
    design = _load_bundled(root)
    _call_bundled(root, "check_equations")
    if find_spec("mypy") and find_spec("ruff"):
        check_python(root)
    modes = design.isa["instructions"]
    assert encode(modes, "PEAK", {}) == 0x8B
    with pytest.raises(ValueError, match="no instruction matches"):
        decode(modes, 0x0B)
    kernel, = kernels(design)
    data = np.arange(-38, 27, dtype=np.int8).reshape(5, 13)
    np.testing.assert_array_equal(evaluate(kernel.equation, (data,)), [-26, -13, 0, 13, 26])

    config = root / "config.py"
    config.write_text(config.read_text().replace("columns: int = 13", "columns: int = 17"))
    wider = _load_bundled(root)
    new, = kernels(wider)
    assert new.equation.inputs[0].shape == (5, 17)
    assert wider.software["memories"]["samples"]["bytes"] == 85
    wider.software["memories"]["samples"]["bytes"] = 68
    with pytest.raises(ValueError, match="port exceeds"):
        wider.validate()


@pytest.mark.parametrize("memory", ["samples", "maxima"])
@pytest.mark.parametrize("fmt", [unsigned(8), floating("fp8", 8), floating("int8", 8)])
def test_storage_width_does_not_establish_numerical_compatibility(tmp_path, memory, fmt):
    design = _load_bundled(example(tmp_path))
    design.numerics["formats"]["other"] = fmt
    design.software["memories"][memory]["format"] = "other"
    with pytest.raises(ValueError, match=f"incompatible .* format for {memory}"):
        design.validate()


def test_receipt_only_joins_the_declared_payload(tmp_path):
    from merlin.contracts.numerics.identity import contracts
    from merlin.testgen.qualification.operations import catalog

    design = _load_bundled(example(tmp_path))
    # A shared mnemonic can carry two independently decoded payloads.
    mode, = design.isa["instructions"]
    mode["payloads"] = [
        {"name": name, "selector": {"register": "ctl", "field": "mode", "value": value},
         "registers": [{"register": "ctl", "width": 1,
                        "fields": [{"name": "mode", "width": 1, "offset": 0}]}]}
        for value, name in enumerate(("reduce", "clear"))
    ]
    design.software["indexed"]["row_peak"]["instruction"] = "PEAK.reduce"
    design.validate()
    assert decode_payload(mode, {"ctl": 1})[0] == "clear"
    report = catalog(design)
    receipt = contracts(design)["row_peak"]
    assert receipt["input_types"] == ["int8"] and receipt["output_type"] == "int8"
    assert receipt["instruction_form"] == "PEAK.reduce"
    assert report["mappings"]["row_peak"]["semantics_sha256"] == receipt["semantics_sha256"]
    reduce, clear = (report["forms"]["PEAK." + name] for name in ("reduce", "clear"))
    assert reduce["mappings"] == ["row_peak"] and not clear["mappings"]
    assert not clear["numerical_candidates"]
    candidate, = reduce["numerical_candidates"]
    assert candidate["equation_sha256"] == receipt["semantics_sha256"]
