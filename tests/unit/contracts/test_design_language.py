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
from merlin.contracts.isa.effects import hardware_loop
from merlin.contracts.isa.equations import (
    Address,
    Bytes,
    Rows,
    Transfer,
)
from merlin.contracts.lint import check_python
from merlin.contracts.structure import ENTRY_POINTS, check_structure

ROOT = Path(__file__).parents[3]


@pytest.fixture
def independent(tmp_path):
    folder = tmp_path / "examples/designs/span/spec"
    folder.mkdir(parents=True)
    guide = (ROOT / "docs/01-describe-a-design/example-design-with-one-transfer.md").read_text()
    for name, code in re.findall(r"### (\w+\.py)\n\n```python\n(.*?)```", guide, re.DOTALL):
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
    from merlin.contracts.structure import system_only

    if not system_only(folder):
        _call_bundled(folder, "check_equations")
    if (folder / "sys.py").exists():
        systems, _ = _call_bundled(folder, "systems")
        assert all(system.record()["compilers"]["roots"] for system in systems)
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
    args = {
        "source": "example", "slots": 1, "values": {"n": v.bound}, "unrolls_when": v.n > 0,
        "product_order": ["step"], "unrolls_to": {"step": v.n}, "overwrites": {},
    }
    with pytest.raises(ValueError, match="distinct"):
        hardware_loop(shape=[v.n, v.n], **args)
    with pytest.raises(ValueError, match="shape"):
        hardware_loop(shape=[v.m], **args)
    with pytest.raises(ValueError, match="command count"):
        hardware_loop(shape=[v.n], **(args | {"unrolls_to": {"step": -1}}))


def test_joint_placement_and_issue_order():
    memories = {"local": RowLayout(8)}
    units = (Resource("send", initiation_interval=2), Resource("math"))
    reads = Issue("read", "send", 0, 1, 5, uses=("a",))
    work = Issue("work", "math", 2, 1, 7, uses=("b",))
    done = Issue("finish", "send", 5, 1, 6, after=("read",), uses=("c",))
    buffers = tuple(Buffer(n, "local", 4) for n in "abc")
    result = place(memories, units, [reads, work, done], buffers)
    assert result.bases == {"a": 0, "b": 4, "c": 0}
    assert result.lifetimes["a"] == range(5)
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
    path.write_text(path.read_text().replace("UNRESOLVED = (", "other = SpanISA()\nISA = other.build()\nUNRESOLVED = ("))
    with pytest.raises(ValueError, match="derives ISA"):
        check_structure(independent)


def test_nested_function_requires_types(independent):
    with (independent / "app.py").open("a") as f:
        f.write("\ndef outer() -> None:\n    def incomplete(x):\n        pass\n")
    with pytest.raises(ValueError, match="incomplete"):
        check_structure(independent)


def test_lift_hardware_inputs_keeps_word_slices_and_banks_distinct(tmp_path):
    from merlin.contracts.lift import lift
    from merlin.tools.circt.facts import Evidence, Fact, FactSet

    source = tmp_path / "build.json"
    geometry = {"width": 64, "depth": 16, "banks": 2, "slices": 2, "instances": 3, "bytes_per_bank": 128, "total_bytes": 768}
    fact = Fact("store.a", "storage", "rows", geometry, (Evidence("Core", "ram", ()),))
    facts = FactSet("independent", "Core", {}, [fact])
    facts.write(source)
    assert "size=768, banks=6, row_bytes=8" in lift(source, ["lines=store.a"])
    geometry["slices"] = 3
    facts.write(source)
    with pytest.raises(ValueError, match="slices"):
        lift(source, ["lines=store.a"])
    geometry["slices"] = 2
    geometry["width"] = 32
    facts.write(source)
    with pytest.raises(ValueError, match="bank capacity"):
        lift(source, ["lines=store.a"])
    profile = tmp_path / "chip.toml"
    profile.write_text('[core]\nwidth = 16\nheight = "width * 2"\n')
    assert "lanes: int = 16" in lift(profile, ["lanes=core.width"])
    with pytest.raises(ValueError, match="literal"):
        lift(profile, ["lanes=core.height"])
    with pytest.raises(ValueError, match="pinned source"):
        lift(profile, ["threads=core.width"], check=ROOT / "examples/designs/muon/spec")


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


def test_fixed_placements_match_search_and_do_not_spend_its_budget():
    layout = RowLayout(24, bank_rows=8)
    for live in ([], [range(1, 3), range(11, 17)], [range(8, 14), range(9, 11)]):
        for count, alignment, guard in ((1, 4, 2), (4, 1, 0), (7, 2, 1), (9, 1, 0)):
            options = {"live": live, "alignment": alignment, "guard": guard}
            free = list(layout.starts(count, **options))
            assert [r for base in range(-1, 26) for r in layout.starts(count, base=base, **options)] == free

    # Repeated generations at a high address should require neither search nor recursion.
    high = 1 << 32
    fixed = [Buffer(str(i), "m", 16, base=high) for i in range(1500)]
    phases = [Issue(str(i), "p", i, 1, i + 1, uses=(str(i),)) for i in range(len(fixed))]
    result = place({"m": RowLayout(high + 16)}, [Resource("p")], phases, fixed, budget=1)
    assert set(result.bases.values()) == {high} and len(result.bases) == len(fixed)


def test_fixed_alias_reports_rows_and_completion_boundary():
    memory = {"m": RowLayout(12)}
    buffers = [Buffer("x", "m", 4, base=2, guard=1), Buffer("y", "m", 2, base=6)]
    producer = Issue("load", "p", 2, 1, 5, uses=("x",))
    overlap = Issue("next", "p", 4, 1, 6, uses=("y",))
    with pytest.raises(ValueError, match=r"x and y overlap m rows \[6, 7\) at 4"):
        place(memory, [Resource("p")], [overlap, producer], buffers)
    after = Issue("next", "p", 5, 1, 6, uses=("y",))
    assert place(memory, [Resource("p")], [producer, after], buffers).bases == {"x": 2, "y": 6}
