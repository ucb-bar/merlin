"""Fusion uses physical register identities independently of operand spelling."""

from fractions import Fraction

import pytest

from merlin.compiler.semantic.indexed import discover_indexed
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts import load_design
from merlin.contracts.indexed import Axis, Equation, Tensor
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.vector_ops import vector_engine
from merlin.testgen.qualification.vectors import _set, _setters
from merlin.tools.cca.equations import plan_declarations
from merlin.tools.cca.register_trace import reconcile_registers
from merlin.verification.lane_registers import LaneRegisters
from merlin.verification.vector_registers import VectorRegisters


def graph(n, dtype):
    i = Axis("i", n)
    x, y, t, p, q = (Tensor(k, (n,), dtype)[i] for k in "xytpq")
    return Equation(p, x - y, "wrap"), Equation(q, p * t, "wrap")


def variant(change):
    design = load_design("examples/designs/vortex/spec")
    modes = {m["id"]: m for m in design.isa["instructions"]}
    left, right = modes["SUB"], modes["MUL"]
    if change == "no_edge":
        design.software["dataflow"]["edges"] = []
    if change not in ("original", "no_edge"):
        # The consuming port is now also spelled rd, even on a different register file.
        names = {"rd": "rc", "rs1": "rd", "rs2": "rb"}
        bank = "other" if change == "bank" else "scalar_register"
        for field in right["operands"]:
            field.update(name=names[field["name"]], unit=bank)
        for port in right["register_operands"]:
            port.update(field=names[port["field"]], register_file=bank)
        right["lane_operation"].update(destination="rc", left="rd", right="rb")
        memories = design.software["memories"]
        for view in ("int32_rc", "int32_rb"):
            memories[view] = memories["int32_rd"].copy()
        design.software["indexed"]["mul"].update(
            inputs=["int32_rd", "int32_rb"], output="int32_rc", registers=["rd", "rb", "rc"],
        )
    if change in ("disjoint", "zero", "sparse"):
        left["operands"][0].update(maximum=7, step=2)
        for f in right["operands"][1:]:
            if change == "disjoint":
                f["minimum"] = 8
            else:
                f.update(maximum=10, step=5 if change == "zero" else 3)
    if change == "collision":
        for op, indices in ((left, (3, 1, 2)), (right, (4, 3, 1))):
            for f, value in zip(op["operands"], indices, strict=True):
                f.update(minimum=value, maximum=value)
    if change == "small":
        for f in (*left["operands"], *right["operands"]):
            f.update(minimum=1, maximum=3)
    design.validate()
    return design


def position(allocation):
    return {v["site"]: v["offset"] for v in allocation["placements"]}


@pytest.mark.parametrize("change", ["original", "renamed", "sparse"])
def test_register_replay_and_cost(change):
    design = variant(change)
    report = discover_indexed(design, graph(4, "int32"), {"q"}, Budget())
    assert len(report["fusion_candidates"]) == 2
    for candidate in report["fusion_candidates"]:
        placement = candidate["allocation"]
        assert placement["scope"] == "serial_registers" and placement["status"] == "checked"
        cpu = LaneRegisters(design)
        reg = position(placement)
        assert len(reg) == len(placement["placements"]) == 5
        if change == "sparse":
            assert reg["p"] == 6
        cpu.registers = {("scalar_register", reg[k]): tuple(range(n, n + 4))
                         for k, n in (("x", 10), ("y", 2), ("t", 3))}
        a, b = [cpu.step(encode(cpu.modes, op["instruction"], op["fields"]), 15) for op in placement["bindings"]]
        assert reconcile_registers(placement, [a, b])["handoffs"] == candidate["handoffs"]
        assert a.destination in b.reads and b.values == (24, 32, 40, 48)
    plans = report["extraction"]["frontier"]
    plan = next(p for p in plans if p["cost"]["dispatches"] == 1)
    assert plan["cost"]["boundary_bytes"] == 64
    assert len(plan_declarations(design, report, plan["id"])) == 2
    plan["groups"][0]["allocation"]["bindings"][-1]["fields"]["rs2"] = 0
    with pytest.raises(ValueError, match="cover changed"):
        plan_declarations(design, report, plan["id"])


@pytest.mark.parametrize("change", ["bank", "disjoint", "zero", "no_edge", "collision", "small"])
def test_bad_register_routes_leave_split_cover(change):
    report = discover_indexed(variant(change), graph(4, "int32"), {"q"}, Budget())
    assert not report["fusion_candidates"]
    plans = report["extraction"]["frontier"]
    assert plans and all(p["cost"]["boundary_bytes"] == 96 for p in plans)
    if change != "no_edge":
        assert report["register_diagnostics"] and report["extraction"]["refusals"]["unverified_registers"]


@pytest.mark.parametrize("group", [Fraction(1, 2), 1, 2, 4, 8, None])
def test_register_groups_require_a_selected_mode(group):
    design = load_design("examples/designs/rvv/spec")
    engine = vector_engine(design.software)
    mode = engine.mode(register_bits=128, element_bits=8, group=group, active=8) if group else None
    report = discover_indexed(design, graph(8, "int8"), {"q"}, Budget(), vector_mode=mode)
    if not group or group == 8:
        assert not report["fusion_candidates"]
        reason = "no first fit" if group else "unselected"
        assert all(reason in msg for msg in report["register_diagnostics"].values())
        return
    assert len(report["fusion_candidates"]) == 2
    for candidate in report["fusion_candidates"]:
        allocation = candidate["allocation"]
        reg = position(allocation)
        assert all(p["extent"] == mode.group.numerator and p["active_bytes"] == 8 for p in allocation["placements"])
        assert set(allocation["unit_bytes"].values()) == {16}
        cpu = VectorRegisters(design, register_bits=128)
        _set(cpu, _setters(cpu)[0], cpu.control.encode(8, group), 8)
        size = max(16, mode.capacity)
        for name, base in (("x", 10), ("y", 2), ("t", 3)):
            cpu.vectors.write(reg[name], mode, list(range(base, base + 8)) + [41] * (size - 8))
        for name in ("p", "q"):
            cpu.vectors.write(reg[name], mode, [41] * size)
        results = [cpu.step(encode(cpu.modes, op["instruction"], op["fields"])) for op in allocation["bindings"]]
        assert reconcile_registers(allocation, results)["handoffs"] == candidate["handoffs"]
        assert results[-1].values == tuple([8 * n for n in range(3, 11)] + [41] * (size - 8))
    assert any(plan["cost"]["boundary_bytes"] == 32 for plan in report["extraction"]["frontier"])


@pytest.mark.parametrize("preserve,peak", [("q", 2), ("pq", 3), ("pabq", 4)])
def test_register_diamond_retirement(preserve, peak):
    i = Axis("i", 4)
    x, y, z, t, p, a, b, q = (Tensor(k, (4,), "int32")[i] for k in "xyztpabq")
    equations = tuple(Equation(lhs, rhs, "wrap") for lhs, rhs in ((p, x - y), (a, p - z), (b, p - t), (q, a - b)))
    report = discover_indexed(variant("original"), equations, set(preserve), Budget())
    full, = (c for c in report["fusion_candidates"] if len(c["sites"]) == 4)
    reg = position(full["allocation"])
    assert (reg["p"] == reg["q"]) == ("p" not in preserve)
    bank, = full["resident_result_bounds"].values()
    assert bank["peak_bits"] == peak * 128 and bank["status"] == "lower_bound_fits"


def test_same_instruction_names_wrong_read():
    design = variant("renamed")
    report = discover_indexed(design, graph(4, "int32"), {"q"}, Budget())
    placement = report["fusion_candidates"][0]["allocation"]
    reg = position(placement)
    cpu = LaneRegisters(design)
    cpu.registers = {("scalar_register", reg[k]): tuple(range(n, n + 4))
                     for k, n in (("x", 10), ("y", 2), ("t", 3))}
    cpu.registers["scalar_register", 7] = (5, 6, 7, 8)
    producer, consumer = placement["bindings"]
    a = cpu.step(encode(cpu.modes, producer["instruction"], producer["fields"]), 15)
    port = consumer["sources"].index("p")
    wrong = consumer["fields"] | {("rd", "rb")[port]: 7}
    b = cpu.step(encode(cpu.modes, consumer["instruction"], wrong), 15)
    assert b.values == (15, 24, 35, 48)
    with pytest.raises(ValueError, match="must read p"):
        reconcile_registers(placement, [a, b])
    with pytest.raises(ValueError, match="complete contiguous"):
        reconcile_registers(placement, [a, a, b])
    with pytest.raises(ValueError, match="incomplete"):
        reconcile_registers(placement, [a, cpu.step(encode(cpu.modes, consumer["instruction"], wrong), 7)])
