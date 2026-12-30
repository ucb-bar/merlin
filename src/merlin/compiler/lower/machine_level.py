"""Write a ``commands`` level program in a target's generated operations, then as LLVM.

``to_machine`` writes the instructions that ``select`` chose (:mod:`merlin.compiler.lower.device_commands`) as
the target's generated machine operations, and ``to_llvm`` emits those as LLVM dialect. Together with a planner
they are the generated ``commands`` compiler, which serves reference builds: a run whose author writes the
lowering cannot read this module.
"""

from __future__ import annotations

from merlin.compiler.lower.device_commands import OFFSET, WAIT, select
from merlin.compiler.lower.host_issue import HostIssue


def to_machine(text: str, design, machine) -> str:
    """Write every routine of a ``commands`` level text with ``machine``'s generated operations."""
    from xdsl.dialects import arith, builtin, func, llvm
    from xdsl.rewriter import Rewriter

    from merlin.compiler.frontend import ir
    from merlin.compiler.target.systolic.dense.products import resolve
    from merlin.compiler.target.common.loops.scf_commands import (
        LOOP, SCHEMA, fold_known_indices, materialize_scf_commands, read_schedules,
    )

    routines = []
    for symbol, schedule in read_schedules(text).items():
        program = materialize_scf_commands(fold_known_indices(select(schedule, design)))
        entry = next(op for op in program.body.block.ops if op.body.blocks)
        for op in list(entry.walk()):
            op.attributes.pop(LOOP, None)
            if not isinstance(op, func.CallOp):
                continue
            command = op.attributes[SCHEMA].data
            name = command["instruction"].data
            if name == WAIT:
                Rewriter.replace_op(op, llvm.InlineAsmOp("fence", "~{memory}", [], [], has_side_effects=True))
                continue
            values, pointers, position, before = [], command["pointers"].data, 0, []
            for register in command["operands"].data:
                value = op.arguments[position]
                position += 1
                if register.data in pointers:
                    base = llvm.PtrToIntOp(value, builtin.i64)
                    total = arith.AddiOp(base.output, op.arguments[position])
                    position += 1
                    before += [base, total]
                    value = total.result
                values.append(value)
            Rewriter.replace_op(op, [*before, machine_operation(machine, *name.split(".", 1), values)], [])
        entry.detach()
        if schedule.offset:
            routines.append(_constant_row(entry, f"{symbol}_{OFFSET}", schedule.offset, resolve(design).tile[2]))
        entry.sym_name = builtin.StringAttr(symbol)
        entry.attributes.clear()
        routines.append(entry)
    module = builtin.ModuleOp(routines)
    module.verify()
    return ir.print_generic(module) + "\n"


def _constant_row(entry, symbol, value, columns):
    """A constant row of ``value``, which ``entry`` reads instead of its last argument."""
    from xdsl.dialects import builtin, llvm

    row, block = llvm.LLVMArrayType(columns, builtin.i32), entry.body.block
    address = llvm.AddressOfOp(symbol, llvm.LLVMPointerType())
    block.insert_op_before(address, block.first_op)
    block.args[-1].replace_all_uses_with(address.result)
    block.erase_arg(block.args[-1])
    entry.update_function_type()
    return llvm.GlobalOp(row, symbol, "internal", constant=True, alignment=4 * columns, value=builtin.DenseIntElementsAttr.from_list(
        builtin.TensorType(builtin.i32, [columns]), [value] * columns))


def machine_operation(machine, instruction: str, form: str, values):
    """The generated operation that takes its registers from ``values``, with every constant field shown."""
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import IntegerAttr

    catalog = machine.catalog
    name, described = next((n, op) for n, op in catalog["operations"].items()
                           if op["mode"] == instruction and op["payload"] in (form, None))
    row = next(row for row in catalog["instructions"] if row["id"] == instruction)
    fields = {key: low for key, (low, *_) in described["attributes"].items()}
    for operand in row["register_operands"]:  # the word says which registers it uses
        if "enable" in operand and operand["access"] == "read":
            fields[f"word_{operand['enable']['field']}"] = 1
    layout = next(f for f in row["payloads"] if f["name"] == form)["registers"]
    for register, value in zip(layout, values, strict=True):
        if isinstance(value.owner, arith.ConstantOp):
            bits = value.owner.value.value.data & ((1 << register["width"]) - 1)
            for field in register["fields"]:
                fields[f"{register['register']}_{field['name']}"] = bits >> field["offset"] & (1 << field["width"]) - 1
    operation = getattr(machine, f"Inst_{name}")
    return operation.build(operands=[list(values)],
                           attributes={key: IntegerAttr(value, machine.U64) for key, value in fields.items()})


# ---- LLVM ------------------------------------------------------------------------------------------


PIPELINE = ("builtin.module(canonicalize,cse,loop-invariant-code-motion,convert-scf-to-cf,canonicalize,cse,"
            "convert-arith-to-llvm,convert-cf-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)")


def encode_issues(text: str, machine):
    """Select scalar issue sites from the generated encoding and register declarations."""
    from xdsl.dialects import llvm

    from merlin.compiler.frontend import ir

    module = ir.parse(text, dialects=(llvm.LLVM, machine.Machine))
    module.verify()
    modes = {mode["id"]: mode for mode in machine.catalog["instructions"]}
    issues = []
    for op in module.walk():
        if op.name.startswith(machine.Machine.name + "."):
            operation = machine.catalog["operations"][op.name.split(".", 1)[1]]
            mode = modes[operation["mode"]]
            form = next(row for row in mode["payloads"] if row["name"] == operation["payload"])
            fields = [r["register"] for r in form["registers"]]
            issues.append((op, HostIssue.bind(mode, op.encoded()["word"], fields, op.registers)))
    return module, issues


def to_llvm(text: str, machine) -> str:
    """The LLVM dialect text of a machine-level program. Compilers outside this tree call this entry."""
    return lower_scalar(*encode_issues(text, machine))


def lower_scalar(module, issues) -> str:
    from subprocess import run

    from xdsl.rewriter import Rewriter

    from merlin.compiler.frontend import ir
    from merlin.runtime.artifact import llvm_tool

    for op, issue in issues:
        Rewriter.replace_op(op, issue.as_scalar_asm())
    result = run([llvm_tool("mlir-opt"), f"--pass-pipeline={PIPELINE}", "--mlir-print-op-generic"],
                 input=ir.print_generic(module), capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise ValueError(f"mlir-opt could not lower the device program: {result.stderr.strip()[-1500:]}")
    return result.stdout
