"""FX and MLIR must independently agree with the signed or floating word equation."""

import pytest

from merlin.contracts.io import load_design


def test_word_operators_and_flagged_negatives(tmp_path):
    pytest.importorskip("m2m.api")
    from merlin.compiler.discovery import discover
    from merlin.testgen.support.indexed import generate_indexed

    design = load_design("examples/designs/muon/spec")
    rows = []
    (tmp_path / "tests").mkdir()
    generate_indexed(tmp_path, design, rows)
    assert len(rows) == 6
    for case in rows:
        assert case["status"] == "checked" and case["export_match"] and case["mlir_match"], case
        assert case["register_sample"]["status"] == "checked_cpu"
        assert not case["register_sample"]["device_executed"]
        text = (tmp_path / case["directory"] / "program.mlir").read_text()
        if case["mapping"].endswith("float32"):
            flagged = text.replace("#arith.fastmath<none>", "#arith.fastmath<fast>")
        else:
            flagged = text.replace("#arith.overflow<none>", "#arith.overflow<nsw>")
        assert text != flagged
        assert not discover(design, flagged)["indexed_candidates"]["matches"]


def test_connected_register_producer_keeps_the_decoded_sample(tmp_path):
    pytest.importorskip("m2m.api")
    import numpy as np

    from merlin.contracts.indexed import Axis, Equation, Tensor
    from merlin.contracts.kernels import Kernel, kernels
    from merlin.testgen.qualification.active_lanes import check_sample
    from merlin.testgen.support.indexed import generate_indexed

    design = load_design("examples/designs/vortex/spec")
    producer = next(k for k in kernels(design) if k.equation.op == "sub")
    flow = design.software["dataflow"]
    flow.update(engines={"threads": [producer.name], "unit": ["twice"]}, edges=[["threads", "unit"]])
    modes = design.isa["instructions"]
    modes.append({"id": "TWICE", "priority": len(modes), "encoding": "word", "width": 32, "mask": 0xFFFFFFFF, "match": 1,
                      "operands": [], "operand_domains": []})
    lane = Axis("i", 4)
    x, z = (Tensor(k, (4,), "int32")[lane] for k in ("x", "z"))
    consumer = Kernel("twice", Equation(z, x + x, "wrap"), "TWICE", (producer.output,) * 2, producer.inputs[0])
    design.software["indexed"] = {k.name: k.record() for k in (producer, consumer)}
    design.validate()
    (tmp_path / "tests").mkdir()
    rows = []
    generate_indexed(tmp_path, design, rows)
    pair, = (row for row in rows if row["form"] == "connected")
    assert pair["status"] == "checked"
    with np.load(tmp_path / pair["directory"] / "tensors.npz", allow_pickle=False) as sample:
        args = tuple(sample[f"arg{i}"] for i in range(pair["arguments"]))
        assert check_sample(design, producer, args) == pair["register_sample"]
