"""Translation validation for the straight-line Gemmini DIM16 raw tile compiler."""

import json
from collections import Counter
from dataclasses import asdict
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import NamedTuple

from xdsl.dialects import builtin, func, llvm

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery.certificate import (
    check_certificate,
    projected_certificate,
)
from merlin.compiler.frontend import ir
from merlin.compiler.interface import verify
from merlin.compiler.interface.tiles import _types
from merlin.compiler.schedule.derive import from_design
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_operation, operations
from merlin.contracts.numerics.arithmetic import signed_dot_derivation
from merlin.infra.riscv_assembly import r_operands
from merlin.oot.repository.tile_import import _raw_dispatch
from merlin.runtime.artifact import link_input
from merlin.runtime.rv64_trace import Command, Pointer, trace_object


class Product(NamedTuple):
    output: int
    lhs: int
    rhs: int


def _block(module, function_type, return_type):
    module.verify()
    functions = list(module.ops)
    if (len(functions) != 1 or not isinstance(functions[0], function_type)
            or functions[0].sym_name.data != "forward" or len(functions[0].body.blocks) != 1):
        raise ValueError("validation requires one straight-line forward function")
    block = functions[0].body.block
    if not isinstance(block.last_op, return_type):
        raise ValueError("forward must end in an ordinary return")
    return block


def _products(block, design, *, placed, calls=None):
    ops = list(block.ops)[:-1]
    arguments = {value: index for index, value in enumerate(block.args)}
    returned = list(block.last_op.operands)
    if (not ops or len(ops) != len(returned) or len(set(returned)) != len(returned)
            or any(len(op.results) != 1 or len(op.operands) != 2 for op in ops)
            or {op.results[0] for op in ops} != set(returned)
            or {value for op in ops for value in op.operands} != set(arguments)):
        raise ValueError("expected raw tiles taking ABI arguments and returning all results once")
    inputs, output = _types(design, "matmul", False)
    rows = []
    for op in ops:
        name = ir.op_name(op)
        if calls is not None:
            dispatch = calls.get(op)
            if dispatch is None or dispatch.attributes["mapping"].data != "matmul" or "schedule" in dispatch.attributes:
                raise ValueError("expected a placed raw matmul tile")
            if getattr(dispatch.attributes.get("kind"), "data", None) != "tile":
                product, = dispatch.projections()
                if product.operands != (0, 1) or product.scale is not None or product.bias is not None:
                    raise ValueError("expected an unscaled signed dot in ABI order")
        elif placed and name == "merlin_iface.dispatch":
            _raw_dispatch(op, design.name, {"matmul"})
        elif placed and name == "merlin_iface.tile":
            if op.attributes["mapping"].data != "matmul":
                raise ValueError("expected a raw matmul tile")
        elif placed or name != "gemmini_tile.matmul" or op.regions or op.successors:
            raise ValueError(f"unsupported operation {name} in raw tile validation")
        if [arg.type for arg in op.operands] != inputs or op.results[0].type != output:
            raise ValueError("raw product types do not match the declared tile ABI")
        lhs, rhs = (arguments[value] for value in op.operands)
        rows.append(Product(len(arguments) + returned.index(op.results[0]), lhs, rhs))
    return len(arguments), rows


def _schedule_commands(text, design, tile, parameter_count):
    """Check the actual control fields before projecting commands into Lean's state model."""
    _check_straight_line(text, "func.func", "ISA")
    module = ir.parse(text, dialects=(llvm.LLVM,))
    block = _block(module, func.FuncOp, func.ReturnOp)
    if list(block.arg_types) != [llvm.LLVMPointerType()] * parameter_count or block.last_op.operands:
        raise ValueError("ISA pointer ABI differs from the interface")
    catalog = operations(design)
    modes = design.isa["instructions"]
    mapping = design.software["mappings"]["matmul"]
    controls = {row["role"]: {f"{c['register']}_{c['field']}": c.get("constant", 0)
                              for c in row["controls"]} for row in mapping["stages"]}
    unit_scale = 0x3F800000
    setup = {
        "flush": {},
        "config_execute": {"rs1_dataflow": 1, "rs1_a_stride": 1, "rs2_c_stride": 1,
                           "rs1_accumulator_scale_bits": unit_scale},
        "config_load": {"rs1_pixel_repeats": 1, "rs1_block_stride": tile,
                        "rs1_scale_bits": unit_scale, "rs2_host_stride_bytes": tile},
        "config_store": {"rs2_host_stride_bytes": 4 * tile, "rs2_accumulator_scale_bits": unit_scale},
    }
    rectangles = {"mvin": (("rs2_destination",), ("rs2_destination_row",), "load"),
                  "preload": (("rs1_preload", "rs2_destination"), ("rs1_preload_row", "rs2_destination_row"), "preload"),
                  "compute_preloaded": (("rs1_a", "rs2_b"), ("rs1_a_row",), "product"),
                  "mvout": (("rs2_source",), ("rs2_source_row",), "store")}
    commands, steps, operations_seen = [], [], []
    for op in list(block.ops)[:-1]:
        name = ir.op_name(op)
        if op.operands or op.results or op.regions or op.successors or op.properties:
            raise ValueError("Gemmini command has unexpected SSA effects")
        if name == "gemmini_host.fence" and set(op.attributes) <= {"op_name__"}:
            commands.append(None)
            steps.append(("fence",))
            operations_seen.append("fence")
            continue
        prefix, _, name = name.partition(".")
        if prefix != "gemmini_isa" or name not in setup.keys() | rectangles.keys():
            raise ValueError(f"unsupported machine command {name}")
        descriptor = catalog[name]
        if descriptor.get("compiler_use", {}).get("policy") == "forbidden":
            raise ValueError(f"{name} is forbidden in the selected ISA")
        dynamic = {"host_buffer"} if name in {"mvin", "mvout"} else set()
        if set(op.attributes) - {"op_name__"} != descriptor["attributes"].keys() | dynamic:
            raise ValueError(f"{name} does not supply the exact machine fields")
        attrs = {key: op.attributes[key].value.data for key in descriptor["attributes"]}
        expected = {key: record[0] for key, record in descriptor["attributes"].items()}
        expected.update(word_xs1=1, word_xs2=1)
        if name in setup:
            expected.update(setup[name])
        else:
            dimensions, addresses, step = rectangles[name]
            for rectangle in dimensions:
                expected[f"{rectangle}_rows"] = expected[f"{rectangle}_columns"] = tile
            role = {"preload": "load_weights", "compute_preloaded": "first_product", "mvout": "readout"}.get(name)
            expected.update(controls.get(role, {}))
            expected.update((key, attrs[key]) for key in addresses)
            args = [attrs[key] for key in addresses]
            if dynamic:
                pointer = op.attributes["host_buffer"].value.data
                if not 0 <= pointer < parameter_count:
                    raise ValueError("DMA references an argument outside the ABI")
                args = [pointer, *args] if name == "mvin" else [*args, pointer]
                if name == "mvin":
                    if args[1] not in (0, tile):
                        raise ValueError("raw DMA must use the declared activation or weight scratchpad range")
                    args = [str(args[1] == tile).lower(), *args]
            if (name == "preload" and args != [tile, 0]) or (name == "compute_preloaded" and args != [0]):
                raise ValueError("preload or compute is outside the raw scratchpad and accumulator layout")
            steps.append((step, *args))
        if attrs != expected:
            raise ValueError(f"{name} uses controls outside the certified raw tile semantics")
        encoded = encode_operation(modes, descriptor, attrs)
        lhs = Pointer(pointer) if dynamic else encoded.get("rs1", 0)
        commands.append(Command(encoded["word"], lhs, encoded.get("rs2", 0)))
        operations_seen.append(name)
    if operations_seen[:len(setup)] != list(setup) or any(name in setup for name in operations_seen[len(setup):]):
        raise ValueError("missing or misplaced Gemmini setup")
    return commands, [("start",), *steps], {catalog[name]["mode"] for name in operations_seen if name != "fence"}


def _check_straight_line(text, function, level):
    # Check the structural scope before interpreting dialect properties. In
    # particular, globals and control flow are outside this proof regardless
    # of the LLVM dialect version that printed them.
    # Upstream generic IR can carry properties unknown to the local xDSL
    # definitions. Custom syntax still needs the registered LLVM dialect.
    structure = ir.parse(text, dialects=() if '"llvm.func"' in text else (llvm.LLVM,))
    functions = list(structure.ops)
    if (len(functions) != 1 or ir.op_name(functions[0]) != function
            or len(functions[0].regions) != 1 or len(functions[0].regions[0].blocks) != 1):
        raise ValueError(f"raw DIM16 proof requires one straight-line {level} forward function")


def _llvm_commands(text, parameters):
    _check_straight_line(text, "llvm.func", "LLVM")
    block = _block(ir.parse(text, dialects=(llvm.LLVM,)), llvm.FuncOp, llvm.ReturnOp)
    if list(block.arg_types) != [llvm.LLVMPointerType()] * parameters or block.last_op.operands:
        raise ValueError("LLVM pointer ABI differs from the interface")
    values = {arg: Pointer(idx) for idx, arg in enumerate(block.args)}
    result = []
    for op in list(block.ops)[:-1]:
        if isinstance(op, llvm.ConstantOp) and isinstance(op.value, builtin.IntegerAttr) and op.result.type == builtin.i64:
            values[op.result] = op.value.value.data & ((1 << 64) - 1)
        elif isinstance(op, llvm.PtrToIntOp) and op.results[0].type == builtin.i64 and op.operands[0] in block.args:
            values[op.results[0]] = values[op.operands[0]]
        elif isinstance(op, llvm.InlineAsmOp) and "has_side_effects" in op.properties and not op.results:
            asm, constraints = op.asm_string.data, op.constraints.data
            if asm == "fence" and constraints == "~{memory}" and not op.operands:
                result.append(None)
                continue
            fields = r_operands(asm)
            if (len(fields) != 6 or fields[1] != "3" or fields[3:] != ["x0", "$0", "$1"]
                    or not all(fields[i].isascii() and fields[i].isdecimal() for i in (0, 2))
                    or constraints != "r,r,~{memory}" or len(op.operands) != 2):
                raise ValueError("LLVM assembly differs from the declared command ABI")
            opcode, function = int(fields[0]), int(fields[2])
            if opcode >= 128 or function >= 128:
                raise ValueError("LLVM assembly command selector is out of range")
            first, second = (values[arg] for arg in op.operands)
            result.append(Command(opcode | (3 << 12) | (function << 25), first, second))
        else:
            raise ValueError(f"unsupported LLVM operation {op.name} in the raw tile compiler")
    return result


def _certificate(tile, scratch, acc, inputs, expected, load_count, steps, commands, observed, design):
    bounds = signed_dot_derivation(design, "matmul", tile)
    operand = design.numerics["reductions"][design.software["mappings"]["matmul"]["reduction"]]["operand"]
    magnitude = 1 << (design.numerics["formats"][operand]["bits"] - 1)
    rendered = ["." + " ".join(map(str, step)) for step in steps]
    def number(value):
        return -(value.argument + 1) if isinstance(value, Pointer) else value

    def trace(rows):
        return repr([(x.word, number(x.lhs), number(x.rhs)) if x else (0, 0, 0) for x in rows])

    return projected_certificate(["Dispatch.lean", "TileSchedule.lean"], [
        f"def geometry : Geometry := ⟨{tile}, {scratch}, {acc}, {inputs}, {len(expected)}⟩",
        f"def schedule : List Step := [{', '.join(rendered)}]",
        f"def outputs : List (Nat × Nat × Nat) := {[tuple(row) for row in expected]}",
        f"theorem validSchedule : observe geometry schedule = some (outputs, {load_count}) := by decide",
        "#print axioms validSchedule",
        "theorem preservesOutputs (dot : A → A → B) (args : Nat → A) :",
        "    (observe geometry schedule).map (fun result => values dot args result.1) = some (values dot args outputs) :=",
        f"  outputRefinement geometry schedule outputs {load_count} validSchedule dot args",
        "#print axioms preservesOutputs",
        f"theorem exactPartial : Merlin.Dispatch.ExactPrefix {tile} {magnitude} {bounds['partial_signed_bits']} :=",
        f"  Merlin.Dispatch.exactPrefix {tile} {magnitude} {bounds['partial_signed_bits']} (by decide) (by decide)",
        "#print axioms exactPartial",
        f"theorem exactReadout : Merlin.Dispatch.ExactPrefix {tile} {magnitude} {bounds['accumulator_signed_bits']} :=",
        f"  Merlin.Dispatch.exactPrefix {tile} {magnitude} {bounds['accumulator_signed_bits']} (by decide) (by decide)",
        "#print axioms exactReadout",
        f"def machineTrace : List (Nat × Int × Int) := {trace(commands)}",
        f"def objectTrace : List (Nat × Int × Int) := {trace(observed)}",
        "theorem emittedCommands : objectTrace = machineTrace := by decide",
        "#print axioms emittedCommands",
    ], open_namespace="Merlin.TileSchedule")


def validate(design_path, facts, binding, source, build, destination, *, lean_project, lake="lake"):
    """Validate independently from the compiler driver and publish the admitted object."""
    design = load_design(design_path)
    if design.name != "gemmini" or design.software["mappings"].get("matmul", {}).get("tile") != [16, 16, 16]:
        raise ValueError("expected the raw Gemmini DIM16 machine")
    machine = from_design(design, facts, binding)
    mapping = design.software["mappings"]["matmul"]
    tile = machine.array_edge
    if tile != 16 or not signed_dot_derivation(design, "matmul", tile) or mapping["transpose_weights"]:
        raise ValueError("expected the declared non-transposed, bounded signed tile arithmetic")
    source, build, destination = map(Path, (source, build, destination))
    facts, binding = Path(facts), Path(binding)
    if facts.is_dir():
        facts /= "facts.json"
    input_module = ir.parse(source.read_text())
    from merlin.compiler.placement import outlined

    calls = None
    if outlined.UNITS in input_module.attributes:
        outlined.verify(input_module, [design])
        units, reuse = outlined.UNITS, outlined.REUSE
        calls = {row.call: row for row in outlined.dispatches(input_module)}
        input_block = ir.entry_function(input_module).body.block
    else:
        verify(input_module, [design])
        units, reuse = "merlin_iface.units", "merlin_iface.tile_reuse"
        input_block = _block(input_module, func.FuncOp, func.ReturnOp)
    unit = builtin.DictionaryAttr({design.name: builtin.StringAttr(design.sha256)})
    if input_module.attributes[units] != unit:
        raise ValueError("interface must pin exactly the selected design")
    inputs, expected = _products(input_block, design, placed=True, calls=calls)
    parameters = inputs + len(expected)
    if parameters > 8:
        raise ValueError("Gemmini certified object requires a register-only pointer ABI")
    record = json.loads((build / "compile.json").read_text())
    if record.get("abi") != "merlin.c" or record.get("through"):
        raise ValueError("expected a complete native merlin.c compile")
    if [row["level"] for row in record["stages"]] != ["tile", "isa", "llvm"]:
        raise ValueError("expected the tile, ISA and LLVM stage chain")
    paths = {row["level"]: (build / row["ir"]).resolve(strict=True) for row in record["stages"]}
    if any(not path.is_relative_to(build.resolve()) for path in paths.values()):
        raise ValueError("a compiler stage escapes the build directory")
    tile_module = ir.parse(paths["tile"].read_text())
    tile_block = _block(tile_module, func.FuncOp, func.ReturnOp)
    if (tile_module.attributes.get(units) != unit
            or tile_module.attributes.get(reuse) != input_module.attributes.get(reuse)
            or _products(tile_block, design, placed=False) != (inputs, expected)):
        raise ValueError("tile lowering changed a source operand, result or residency selection")
    commands, steps, used = _schedule_commands(paths["isa"].read_text(), design, tile, parameters)
    consumers = {request.data["consumer"].value.data for request in input_module.attributes.get(reuse, builtin.ArrayAttr([]))}
    required_weight_loads = Counter(product.rhs for i, product in enumerate(expected) if i not in consumers)
    actual_weight_loads = Counter(step[2] for step in steps if step[:2] == ("load", "true"))
    if required_weight_loads != actual_weight_loads:
        raise ValueError("the device weight DMAs do not implement the interface residency selection")
    weight_loads = sum(required_weight_loads.values())
    if used - {key for key, decoder in machine.decoded.items() if decoder is not None}:
        raise ValueError("the RTL command decoder does not cover every emitted operation")
    if _llvm_commands(paths["llvm"].read_text(), parameters) != commands:
        raise ValueError("LLVM lowering changed the Gemmini command trace or its operands")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".validate-", dir=destination.parent) as work:
        staging = Path(work) / "validated"
        staging.mkdir()
        obj = link_input(build, record, parameter_count=parameters, target_triple="riscv64-unknown-elf",
                         object_flags=("-mattr=+m,+a,+f,+d,-c", "-target-abi=lp64d", "-code-model=medium",
                                       "--riscv-constant-pool-for-large-ints=false"),
                         destination=staging / "forward.o")
        if obj.suffix != ".o":
            raise ValueError("expected a local relocatable object")
        validated = staging / "forward.o"
        if obj != validated:
            copyfile(obj, validated)
        opcode = operations(design)["mvin"]["match"] & 127
        observed = trace_object(validated, parameters, is_command=lambda word: word & 127 == opcode)
        if observed != commands:
            raise ValueError("assembled RV64 object changed the Gemmini command trace or its operands")
        scratch, acc = (machine.memory(mapping[key]).rows for key in ("operand_storage", "result_storage"))
        certificate = _certificate(tile, scratch, acc, inputs, expected, weight_loads, steps, commands, observed, design)
        proof_file = staging / "Schedule.lean"
        proof_file.write_text(certificate)
        proof = check_certificate(proof_file, Path(lean_project), lake)
        artifacts = {"interface": source, "rtl_facts": facts, "rtl_commands": binding, **paths}
        write_pretty_json(staging / "validation.json", {
            "schema": "gemmini.tile_translation_validation.v1", "design_sha256": design.sha256,
            "machine_sha256": machine.digest(), "scope": "straight_line_raw_dim16",
            "artifacts": {"object": {"path": validated.name, "sha256": sha256_file(validated)},
                          **{key: {"path": relpath(path, destination), "sha256": sha256_file(path)}
                             for key, path in artifacts.items()}},
            "expected_outputs": expected, "scheduled_steps": steps, "weight_dma_count": weight_loads,
            "object_trace": [asdict(row) if row else {"fence": True} for row in observed],
            "proof": {"file": proof_file.name, **proof},
            "assumptions": ["Caller provides dense nonaliasing output buffers and stable input buffers.",
                            "Declared command semantics match the implementation and fence completion contract.",
                            "ELF linking preserves the verified forward section's instructions."],
        })
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staging.rename(destination)
    return destination / "validation.json"
