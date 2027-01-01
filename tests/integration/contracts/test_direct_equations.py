"""Replay saved equation witnesses independently of FX operator coverage."""

import runpy

import pytest

from merlin.contracts import load_design


@pytest.mark.parametrize("name,key,statuses", [
    ("vta", "stateful_equations", ["checked_cpu"] * 5),
    ("muon", "fused_equations", ["checked_mlir", "requires_live_rounding"]),
])
def test_generated_replay_and_tamper(tmp_path, name, key, statuses):
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    design = load_design(f"examples/designs/{name}/spec")
    out = tmp_path / "bank"
    report = generate_support(design, out)
    assert [row["status"] for row in report[key]] == statuses
    replay = runpy.run_path(str(out / "tests/test_support.py"))
    if name == "muon":
        import json

        replay["test_register_evidence"](design)
        replay["test_register_chains"](design)
        path = out / report["register_chains"]
        pairs = json.loads(path.read_text())
        assert len(pairs) == 6
        next(iter(pairs.values()))["handoffs"][0]["offset"] += 1
        path.write_text(json.dumps(pairs))
        with pytest.raises(AssertionError):
            replay["test_register_chains"](design)
        replay["test_mask_evidence"](design)
        replay["test_memory_evidence"](design)
        memory = out / report["warp_memory"]
        accesses = json.loads(memory.read_text())
        accesses["LW_SHARED"]["example"]["lanes"][0]["value"] ^= 1
        memory.write_text(json.dumps(accesses))
        with pytest.raises(AssertionError):
            replay["test_memory_evidence"](design)
        path = out / report["lane_registers"]
        probes = json.loads(path.read_text())
        assert len(probes) == 25
        assert probes["FMADD_S_DYN"]["rounding"] == list(range(5))
        probes["SRAI"]["example"]["after"][0] ^= 1
        path.write_text(json.dumps(probes))
        with pytest.raises(AssertionError):
            replay["test_register_evidence"](design)
    for row in replay["DIRECT"]:
        assert not row["fx_match"] and not row["device_executed"]
        replay["test_direct_equation"](row, design)
        archive = out / row["directory"] / "tensors.npz"
        archive.write_bytes(archive.read_bytes() + b"changed")
        with pytest.raises(AssertionError):
            replay["test_direct_equation"](row, design)


def test_vector_register_probes_and_tampering(tmp_path):
    import json

    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    design = load_design("examples/designs/rvv/spec")
    out = tmp_path / "testbank"
    report = generate_support(design, out)
    replay = runpy.run_path(str(out / "tests/test_support.py"))
    replay["test_vector_evidence"](design)
    path = out / report["vector_registers"]
    probes = json.loads(path.read_text())
    strided = {f"{op}{bits}" for op in ("VLSE", "VSSE") for bits in (8, 16, 32, 64)}
    assert all(probes[name]["cases"] == 16 for name in strided)
    assert len(probes.keys() - strided) == 53
    assert sum(probes[name]["cases"] for name in probes.keys() - strided) == 1789
    assert all(row["synthetic_width"] for row in probes.values())
    probes["VSRA_VV"]["example"]["values"][0] ^= 1
    path.write_text(json.dumps(probes))
    with pytest.raises(AssertionError):
        replay["test_vector_evidence"](design)


def test_stream_requires_the_same_operands_even_for_a_dead_field(tmp_path):
    import numpy as np

    from merlin.contracts.isa.pipeline import Pipeline
    from merlin.contracts.kernels import kernels
    from merlin.testgen.support.packet_probes import verify_stream
    from merlin.testgen.support.writeback import generate_updates
    from tests.integration.contracts.test_packet_execution import change

    design = load_design("examples/designs/vta/spec")
    pipe = Pipeline.read(design)
    rows = generate_updates(tmp_path, design)
    assert len(rows) == 5 and all(row["packet_execution"]["cases"] == 2 for row in rows)
    for row, kernel in zip(rows, (k for k in kernels(design) if k.writeback), strict=True):
        with np.load(tmp_path / row["directory"] / "tensors.npz", allow_pickle=False) as archive:
            bank = dict(archive)
        stream = bank["stream0"]
        operation = stream[-3].tobytes()
        # One outer iteration means the stride never affects the result.
        stream[-3] = np.frombuffer(change(operation, dst_outer=1), np.uint8)
        with pytest.raises(ValueError, match="operands disagree"):
            verify_stream(design, pipe, kernel, bank, 0)
        stream[-3] = np.frombuffer(change(operation, push_next=0), np.uint8)
        with pytest.raises(ValueError, match="unbalanced"):
            verify_stream(design, pipe, kernel, bank, 0)
