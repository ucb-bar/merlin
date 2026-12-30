"""Executable documentation, cross-view lint and resource feasibility."""

import ast
import re
from importlib.util import find_spec
from pathlib import Path

import pytest

from merlin.contracts.authored import _call_bundled, _load_bundled
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.schedule import Buffer, Issue, Resource, place
from merlin.contracts.isa.command_binding import _spec_layout
from merlin.contracts.isa.effect_memory import footprints
from merlin.contracts.isa.equations import Address, Axes, Bytes, Controller, Rows, Transfer
from merlin.contracts.lint import check_python
from merlin.contracts.structure import ENTRY_POINTS, check_structure

ROOT = Path(__file__).parents[3]


@pytest.fixture
def independent(tmp_path):
    folder = tmp_path / "examples/designs/span/spec"
    folder.mkdir(parents=True)
    guide = (ROOT / "docs/design-walkthrough.md").read_text()
    for name, code in re.findall(r"### (\w+\.py)\n\n```python\n(.*?)```", guide, re.S):
        (folder / name).write_text(code)
    assert check_structure(folder) == "Span"
    return folder


def test_documented_design_executes_independent_footprint(independent):
    design = _load_bundled(independent)
    assert design.software["resources"][0]["name"] == "port"
    _call_bundled(independent, "check_equations")
    doc, hashes = _call_bundled(independent, "command_binding")
    assert len(hashes) == 6 and hashes.keys() == ENTRY_POINTS.keys()
    op, = design.isa["instructions"]
    layouts = {op["id"]: _spec_layout(op, "host")}
    writes = footprints(doc["memory_writes"], layouts, set(layouts), design)
    assert writes["PUBLISH"].evaluate({"base": 9, "size": 7}, 0xffffffff)["ranges"] == [[9, 17]]
    target, _ = _call_bundled(independent, "target")
    issue = Issue("out", "port", 0, 1, 3, uses=("a",))
    assert target.place((issue,), (Buffer("a", "local", 8),)).bases == {"a": 0}
    if find_spec("mypy") and find_spec("ruff"):
        check_python(independent)


def test_field_typo_precedes_rtl_binding(independent):
    file = independent / "sw.py"
    file.write_text(file.read_text().replace("port.size", "port.szie"))
    with pytest.raises(ValueError, match="szie"):
        _call_bundled(independent, "check_equations")


@pytest.mark.parametrize("folder", sorted((ROOT / "examples/designs").glob("*/spec")), ids=lambda p: p.parent.name)
def test_design_equations_and_signatures(folder):
    _call_bundled(folder, "check_equations")
    for path in folder.glob("*.py"):
        for fn in ast.walk(ast.parse(path.read_text())):
            if isinstance(fn, ast.FunctionDef):
                assert fn.returns, (path, fn.name)
                args = fn.args
                assert all(a.annotation for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                           args.vararg, args.kwarg) if a and a.arg not in ("self", "cls")), (path, fn.name)


def test_physical_units_and_loop_shape():
    v = Symbols()
    start = Address(80).offset(Rows(3).pitch(Bytes(8)))
    assert Transfer("image", start, Bytes(4), Rows(2), Bytes(8)).record()["address"] == 104
    with pytest.raises(TypeError):
        Transfer("bad", start, Rows(4))
    with pytest.raises(TypeError):
        Address(1).offset(Rows(1))
    with pytest.raises(TypeError):
        Bytes(4) + Rows(4)
    with pytest.raises(ValueError, match="dimension"):
        Transfer("bad", start, Bytes(4), Rows(0), Bytes(8))
    with pytest.raises(ValueError, match="distinct"):
        Axes((v.n, v.n))
    controller = Controller("example", 1, ("step",))
    with pytest.raises(ValueError, match="shape"):
        controller.expand(axes=Axes((v.m,)), values={"n": v.bound}, when=v.n > 0,
                          counts={"step": v.n}, overwrites={})


def test_joint_placement_and_issue_order():
    memories = {"local": RowLayout(8)}
    units = (Resource("send", initiation_interval=2), Resource("math"))
    reads = Issue("read", "send", 0, 1, 5, uses=("a",))
    work = Issue("work", "math", 2, 1, 7, uses=("b",))
    done = Issue("finish", "send", 5, 1, 6, after=("read",), uses=("c",))
    buffers = tuple(Buffer(n, "local", 4) for n in "abc")
    result = place(memories, units, [reads, work, done], buffers)
    assert result.bases == {"a": 0, "b": 4, "c": 0}
    assert result.lifetimes["a"] == range(0, 5)
    with pytest.raises(ValueError, match="busy"):
        place(memories, units, [reads, Issue("again", "send", 1, 1, 3)], buffers[:1])
    with pytest.raises(ValueError, match="completion"):
        place(memories, units, [reads, Issue("early", "math", 3, 1, 4, after=("read",))], buffers[:1])
    with pytest.raises(ValueError, match="simultaneous"):
        place(memories, units, [reads, work], [Buffer("a", "local", 4, base=2), buffers[1]])
    with pytest.raises(TimeoutError, match="incomplete"):
        place(memories, units, [reads, work], buffers[:2], budget=1)


def test_search_backtracks_and_respects_replicated_resources():
    issues = [Issue(n, "p", 0, 1, 1, uses=(n,)) for n in "ab"]
    result = place({"m": RowLayout(6)}, [Resource("p", capacity=2)], issues,
                   [Buffer("a", "m", 4), Buffer("b", "m", 2, alignment=8)])
    assert result.bases == {"a": 2, "b": 0}


def test_assembly_rejects_catalog_drift(independent):
    path = independent / "isa.py"
    path.write_text(path.read_text().replace("ISA = CATALOG.build()", "other = SpanISA()\nISA = other.build()"))
    with pytest.raises(ValueError, match="CATALOG"):
        check_structure(independent)


def test_nested_function_requires_types(independent):
    with (independent / "app.py").open("a") as f:
        f.write("\ndef outer() -> None:\n    def incomplete(x):\n        pass\n")
    with pytest.raises(ValueError, match="incomplete"):
        check_structure(independent)


def test_editor_exports_fields_and_source_locations(tmp_path):
    import json

    from merlin.contracts.editor import write_workspace

    root = ROOT / "examples/designs/gemmini/spec"
    project = write_workspace(root, tmp_path)
    fields = (tmp_path / "design_fields.pyi").read_text()
    ast.parse(fields)
    assert "class CONFIG:" in fields and "host_stride_bytes: Formula" in fields
    assert "isa.py#L" in (tmp_path / "declarations.md").read_text()
    assert "--effects" in json.loads(project.read_text())["tasks"]["tasks"][0]["args"]
    with pytest.raises(ValueError, match="outside"):
        write_workspace(root, root)
