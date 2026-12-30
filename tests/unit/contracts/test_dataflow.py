"""An engine path is permission to investigate a handoff. It carries no schedule."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.contracts import load_design
from merlin.contracts.dataflow import Engine, check_issue, dataflow, handoffs, validate
from merlin.contracts.numerics.rows import ClampedExp
from merlin.contracts.programming import RowPrograms
from merlin.testgen.qualification.operations import catalog
from merlin.tools.cca.schedule import storage_history


def test_standalone_engine_needs_no_fictitious_edge():
    reduce = Engine("tree", ("peak",))
    single = dataflow(reduce)
    assert single.record() == {"engines": {"tree": ["peak"]}, "edges": [], "parallel": []}
    check_issue(single.record(), {"tree"}, set())
    route = Engine("stream", ("read",)).feeds(Engine("lanes", ("square",)))
    flow = dataflow(single, route).record()
    assert flow["edges"] == [["stream", "lanes"]]
    assert not handoffs(flow, {"peak"}, {"peak", "square"})
    with pytest.raises(ValueError, match="no declared parallel issue"):
        check_issue(flow, {"tree", "lanes"}, set())
    with pytest.raises(ValueError, match="unknown mappings"):
        validate(flow, {"square", "read"})
    with pytest.raises(ValueError, match="unknown engines"):
        validate(dict(flow, edges=[["tree", "missing"]]), {"peak", "square", "read"})
    with pytest.raises(ValueError, match="conflicting"):
        dataflow(Engine("lanes", ("other",)), route).record()


def test_independent_work_and_alternative_producers():
    x = Engine("a", ("narrow",))
    y = Engine("b", ("wide",))
    z = Engine("c", ("multiply", "square"))
    flow = dataflow((x | y).feeds(z), parallel=((x, y),)).record()
    assert flow["parallel"] == [["a", "b"]]
    assert handoffs(flow, {"wide"}, {"square"}) == [["b", "c"]]
    assert not handoffs(flow, {"square"}, {"wide"})
    assert not handoffs(flow, {"narrow"}, {"wide"})
    with pytest.raises(ValueError, match="unknown mappings"):
        validate(flow, {"narrow", "square", "multiply"})
    with pytest.raises(ValueError, match="distinct"):
        dataflow(parallel=((x, x),)).record()
    with pytest.raises(ValueError, match="conflicting"):
        x.feeds(Engine("a", ("wide",))).record()


def test_handoff_needs_a_reaching_write_and_a_declared_path():
    design = load_design(Path("examples/designs/atlas/spec"))
    table = catalog(design)
    assert table["dataflow"]["edges"] == [
        ["systolic", "vpu"], ["tree", "vpu"], ["vpu", "systolic"], ["vpu", "tree"],
    ]
    spec = {"semantics": {"instructions": table["forms"], "dataflow": table["dataflow"]}}
    region = {"memory": "matrix", "rows": [0, 1], "columns": 16}
    events = [{"name": "VMATPOP_BF16_MXU0", "seq": 0, "effects": {"local_writes": [region]}},
              {"name": "VRELU", "seq": 1, "effects": {"local_reads": [region]}}]

    def evidence():
        return storage_history(events, spec=spec)["dataflow"]["candidate_handoffs"]

    assert evidence() == [{"producer": 0, "consumer": 1, "engines": ["systolic", "vpu"], "memory": "matrix"}]
    events[0]["name"] = "VMATPOP_BF16_MXU1"
    assert evidence()[0]["engines"] == ["tree", "vpu"]
    events[0]["effects"]["issues"] = 1
    assert not evidence()
    events[0]["effects"] = {"unknown": True}
    assert not evidence()
    events[0] = {"name": "VRELU", "seq": 0, "effects": {"local_writes": [region]}}
    for index, engine in enumerate(("systolic", "tree")):
        events[1]["name"] = f"VMATPUSH_ABF16_MXU{index}"
        assert evidence()[0]["engines"] == ["vpu", engine]
    events[1]["effects"]["local_reads"] = [dict(region, rows=[2, 3])]
    assert not evidence()


def test_row_arithmetic_binds_to_local_names_and_exact_constants():
    ops = ("sub", "maximum", "exponential", "add", "recip")
    isa = {op: SimpleNamespace(name=op.upper()) for op in ops}
    exp = ClampedExp(floor=13, one=7, zero=0, max_identity=15)
    rows = RowPrograms(isa, **{op: op for op in ops})
    rows(exp.sigmoid)
    stages = rows.records["sigmoid"]["stages"]
    assert [step[1] for step in stages] == [op.upper() for op in ops]
    assert stages[1][-1] == 13 and stages[3][2] == 7
    with pytest.raises(AttributeError, match="mul"):
        rows(exp.silu)


def test_chained_routes_connect_only_adjacent_engines():
    read, low, high, write = (Engine(name, (name,)) for name in ("read", "low", "high", "write"))
    path = read.feeds(low | high).feeds(write).record()
    assert path["edges"] == [["read", "low"], ["read", "high"], ["low", "write"], ["high", "write"]]
    assert not handoffs(path, {"read"}, {"write"})
    with pytest.raises(ValueError, match="duplicate"):
        read.feeds(low).feeds(read).feeds(low).record()


def test_initialization_requires_state_to_survive_the_repeated_phase():
    from dataclasses import replace

    from merlin.contracts.applications import (
        Phase,
        Tensor,
        model_quality_gaps,
        unqualified_model,
    )

    state = Tensor("state", "f32", (8,))
    start = Phase("start", (), (state,))
    step = Phase("step", (state,), (state,), invocations=3)
    assert start.initializes(step, state, label="state") == (("start", "step", "state"), ("step", "step", "state"))
    with pytest.raises(ValueError, match="output"):
        start.initializes(replace(step, outputs=()), state, label="state")
    with pytest.raises(ValueError, match="repeated"):
        start.initializes(replace(step, invocations=1), state, label="state")
    assert model_quality_gaps(unqualified_model("probe", ("start", "step")))
    with pytest.raises(ValueError, match="known phases"):
        unqualified_model("probe", ("start",), aliases={"step": "other"})
