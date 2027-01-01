"""Independent inputs and observable outputs on register views."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.indexed import Axis, lane_arithmetic
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import (
    Commands,
    InstructionCatalog,
    InstructionForm,
    RegisterBankEncoding,
)
from merlin.contracts.kernels import Kernel, kernels
from merlin.contracts.numerics.words import WordOp
from merlin.testgen.qualification.active_lanes import check_sample
from merlin.testgen.qualification.registers import qualify_registers
from merlin.testgen.qualification.vectors import selected_slice
from merlin.verification.vector_registers import VectorRegisters


def form(design, name):
    return next(m for m in design.isa["instructions"] if m["id"] == name)


def test_register_equation_binds_source_order_and_rounding():
    bank = RegisterBankEncoding("pixels", count=8)
    z, x, y = bank.write(9, 7, name="z"), bank.read(12, 10, name="x"), bank.read(15, 13, name="y")
    layout = InstructionForm(0x55, (z, x, y), width=16)
    _, difference, _ = lane_arithmetic(Axis("pixel", 4), "float32", policy="fp32_rne")

    class Pixels:
        DELTA = difference

    isa = InstructionCatalog()
    with pytest.raises(ValueError, match="source order"):
        isa.equations(Pixels, Commands.by(replace(layout, operands=(z, y, x)), "opcode", DELTA=0x55))
    isa.equations(Pixels, Commands.by(layout, "opcode", DELTA=0x55))
    mapped, = Kernel.pointwise(isa)
    assert mapped.equation == difference and mapped.registers == ("x", "y", "z")

    design = load_design("examples/designs/muon/spec")
    indexed = design.software["indexed"]
    indexed["fmadd_s"]["equation"] = indexed["fmadd_s_dyn"]["equation"]
    with pytest.raises(ValueError, match="disagrees with the register equation"):
        design.validate()


def test_variant_retains_vector_equation_without_a_mnemonic_convention():
    from examples.designs.rvv.spec.isa import vd, vs1, vs2
    from examples.designs.rvv.spec.isa_encoding import f6, vm

    engine = bits("engine", 14, 12)
    layout = InstructionForm(0x0B, (vd.port, vs2.port, vs1.port, vm), (engine, f6))

    class Difference:
        DELTA = vd.write(vs2 - vs1)

    isa = InstructionCatalog()
    isa.mask = vm
    isa.equations(Difference, layout.select(engine={"A": 0}, DELTA=3))
    _, sub, _ = lane_arithmetic(Axis("x", 8), "int8", policy="wrap")
    binding, = Kernel.words(isa, (sub,))
    assert binding.instruction == "DELTAA" and binding.registers == ("vs2", "vs1", "vd")
    with pytest.raises(ValueError, match="distinct"):
        layout.select(engine={"A": 0, "B": 0}, DELTA=3)
    with pytest.raises(ValueError, match="one set of variants"):
        layout.select(engine={"A": 0}, funct6={"B": 1}, DELTA=3)
    isa.equations(Difference, layout.select(engine={"B": 1}, DELTA=3))
    with pytest.raises(ValueError, match="Select with Kernel.lanes"):
        Kernel.words(isa, (sub,))


@pytest.mark.parametrize("mutation", ["zero", "same", "missing"])
def test_unobservable_register_updates_cannot_claim_an_indexed_equation(mutation):
    design = load_design("examples/designs/vortex/spec")
    mode = form(design, "SUB")
    if mutation == "zero":
        mode["operands"][0]["maximum"] = 0
    elif mutation == "same":
        for source in mode["operands"][1:]:
            source.update(minimum=1, maximum=1)
    else:
        del mode["lane_operation"]
    with pytest.raises(ValueError, match="independent register|missing register"):
        design.validate()


@pytest.mark.parametrize("design_name", ["vortex", "muon"])
@pytest.mark.parametrize(("lo", "hi"), [(10, 15), (0, 2)])
def test_same_input_sample_and_aliases(design_name, lo, hi):
    design = load_design(f"examples/designs/{design_name}/spec")
    mode = form(design, "SUB")
    for field in mode["operands"]:
        field.update(minimum=lo, maximum=hi)
    design.validate()
    kernel = next(k for k in kernels(design) if k.instruction == "SUB")
    n, = kernel.equation.output.tensor.shape
    inputs = np.full(n, -(1 << 31), np.int32), np.arange(n, dtype=np.int32)
    saved = check_sample(design, kernel, inputs)
    fields = saved["fields"]
    assert fields == qualify_registers(design)["SUB"]["example"]["fields"]
    assert len(set(fields.values())) == min(hi, 3)
    assert fields["rs1"] != fields["rs2"] and all(fields.values())
    assert saved != check_sample(design, kernel, inputs[::-1])
    # Deliberately corrupt the operation after loading and replay the original tensor inputs.
    mode["lane_operation"]["equation"] = WordOp.ADD.equation(32)
    with pytest.raises(ValueError, match="differs from the indexed sample"):
        check_sample(design, kernel, inputs)


@pytest.mark.parametrize("group", [1, 2, 4, 8])
def test_constrained_vector_inputs_need_a_non_greedy_destination(group):
    design = load_design("examples/designs/rvv/spec")
    for field in form(design, "VSUB_VV")["operands"]:
        if field["name"] in ("vs2", "vs1"):
            index = group if field["name"] == "vs2" else 2 * group
            field.update(minimum=index, maximum=index)
    design.validate()
    cpu = VectorRegisters(design, register_bits=128)
    mode = replace(cpu.mode(8, group), active=8)
    args = np.full(8, -128, dtype=np.int8), np.arange(8, dtype=np.int8)
    assert selected_slice(design, mode, "vector_sub", operands=args)["status"] == "checked_cpu"


@pytest.mark.parametrize("mutation", ["unbound", "mask", "duplicate"])
def test_no_engine_or_mask_bypass(mutation):
    design = load_design("examples/designs/rvv/spec")
    mode = form(design, "VSUB_VV")
    if mutation == "unbound":
        design.software["dataflow"]["engines"]["vector"].remove("vector_sub")
        mode["vector_operation"]["function"]["word"] = "add"
    for field in mode["operands"]:
        if mutation == "mask" and field["name"] == "vm":
            field.update(maximum=0)
        if mutation == "duplicate" and field["name"] in ("vs2", "vs1"):
            field.update(minimum=1, maximum=1)
    with pytest.raises(ValueError, match="independent register|unmasked|execution engine"):
        design.validate()


def test_register_sample_cannot_substitute_a_different_catalog_equation():
    design = load_design("examples/designs/rvv/spec")
    add, sub, *_ = kernels(design)
    args = (np.arange(8, dtype=np.int8), np.ones(8, dtype=np.int8))
    for wrong in (replace(sub, equation=add.equation), replace(sub, instruction=add.instruction), replace(sub, name=add.name)):
        with pytest.raises(ValueError, match="declared instruction"):
            check_sample(design, wrong, args)


@pytest.mark.parametrize(("vd", "vs2"), [(1, 1), (0, 1), (3, 0)])
def test_unmasked_registers_may_use_the_predicate_bank_or_alias_a_source(vd, vs2):
    design = load_design("examples/designs/rvv/spec")
    fixed = {"vd": vd, "vs2": vs2, "vs1": 2}
    for field in form(design, "VSUB_VV")["operands"]:
        if field["name"] in fixed:
            value = fixed[field["name"]]
            field.update(minimum=value, maximum=value)
    design.validate()
    _, sub, *_ = kernels(design)
    args = (np.arange(8, dtype=np.int8), np.ones(8, dtype=np.int8))
    assert check_sample(design, sub, args)["status"] == "checked_cpu"


def test_selected_mode_chooses_an_encodable_inline_configuration():
    design = load_design("examples/designs/rvv/spec")
    words = design.isa["instructions"]
    words.remove(form(design, "VSETVL"))
    for i, word in enumerate(words):
        word["priority"] = i
    for field in form(design, "VSETVLI")["operands"]:
        if field["name"] == "vtype":
            field["minimum"] = 1
    design.validate()
    args = (np.arange(8, dtype=np.int8), np.ones(8, dtype=np.int8))
    assert check_sample(design, kernels(design)[0], args)["setup"]["instruction"] == "VSETIVLI"


def test_partial_coverage_identifies_the_unavailable_register_group():
    from merlin.testgen.qualification.vectors import qualify_vectors

    design = load_design("examples/designs/rvv/spec")
    design.software["dataflow"]["families"]["vector"]["registers"] = 16
    for word in design.isa["instructions"]:
        for field in word["operands"]:
            if field.get("unit") == "vector_register":
                field["maximum"] = 15
    design.validate()
    evidence = qualify_vectors(design)["VADD_VV"]
    assert evidence["status"] == "partial" and evidence["cases"] == 40
    assert len(evidence["omitted"]) == 4
    assert all(row["masked"] and row["group"] == "8" for row in evidence["omitted"])
    form(design, "VLE8")["availability"] = None
    with pytest.raises(ValueError, match="unknown availability"):
        design.validate()
