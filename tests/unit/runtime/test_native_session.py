from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import open_bundle, prepare
from merlin.runtime.abi import signature
from merlin.runtime.native_session import read_outputs, write_harness

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "session-int8"


def _phases(bundle):
    return [(signature(phase.prepared_text), {}) for phase in prepare(bundle)]


def test_binding_ordinal_and_feedback(tmp_path):
    bundle = open_bundle(FIXTURE)
    state = np.full((2, 8), 3, dtype=np.float32)
    harness, assembly = write_harness(tmp_path, bundle, {"step": 2}, {("step", 1): state}, _phases(bundle))
    text = harness.read_text()
    assert "merlin_phase_1(in_1_0, in_1_1, in_1_2, out_0_0, (t ? state_1_4 : in_1_4), out_1_0)" in text
    assert "memcpy(state_1_4, out_1_0, 64)" in text
    assert "merlin_phase_2(out_1_0, out_2_0)" in text
    assert "in_1_3:" not in assembly.read_text()
    assert (tmp_path / "arguments.bin").read_bytes().endswith(state.tobytes())


def test_only_external_inputs_can_be_overridden(tmp_path):
    bundle = open_bundle(FIXTURE)
    with pytest.raises(ValueError, match="producer-bound"):
        write_harness(tmp_path, bundle, {}, {("step", 0): np.zeros((2, 8), np.float32)}, _phases(bundle))
    with pytest.raises(ValueError, match="expected f32"):
        write_harness(tmp_path, bundle, {}, {("step", 1): np.array([1.5])}, _phases(bundle))
    with pytest.raises(ValueError, match="positive int32"):
        write_harness(tmp_path, bundle, {"step": False}, {}, _phases(bundle))


def test_readback_validates_complete_live_bytes(tmp_path):
    result = open_bundle(FIXTURE).program("head")
    value = np.arange(8, dtype=np.float32).reshape(2, 4)
    log = tmp_path / "engine.log"
    log.write_text(f"merlin-output 0 0 {value.tobytes().hex()}\n")
    np.testing.assert_array_equal(read_outputs(log, result)[0], value)
    log.write_text("merlin-output 0 0 1234\n")
    with pytest.raises(ValueError, match="incomplete"):
        read_outputs(log, result)
    log.write_text("merlin-output 0 3 1234\n")
    with pytest.raises(ValueError, match="offset"):
        read_outputs(log, result)
