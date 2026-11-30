# Migrated from merlin-refactored@2451b8134: src/merlin/target/isa/dialect_generation.py
"""Typed instruction dialects and bit codecs from resolved, declarative ISA data.

Generation supplies neither tensor lowering nor a preferred device schedule.
Instruction meanings are preserved as declarations, not executable reference code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import yaml
from xdsl.dialects.builtin import IntAttr, IntegerAttr, IntegerType, StringAttr
from xdsl.ir import Dialect, Operation, SSAValue
from xdsl.traits import EffectInstance, MemoryEffect, MemoryEffectKind, Resource
from xdsl.utils.exceptions import VerifyException

from merlin.contracts.hardware import facts as hardware_facts
import merlin.compiler.hardware.isa.spec as isa_spec
from merlin.compiler.hardware.isa.spec import (
    Argument,
    Instruction,
    IsaSpecError,
    ResolvedISA,
    fixed_encoding,
    resolve_isa,
    resolved_isa_from_record,
)

# ---- isa_dialect_gen ---------------------------------------------------------------------------


def _check_value(argument: Argument, value: int, width: int | None = None) -> None:
    if type(value) is not int:
        raise IsaSpecError(f"{argument.name}: expected an integer encoding value")
    bits = min(argument.type.bits, width) if width is not None else argument.type.bits
    lower = -(1 << (bits - 1)) if argument.type.signed else 0
    upper = (1 << (bits - int(argument.type.signed))) - 1
    if not lower <= value <= upper or value % argument.alignment:
        raise IsaSpecError(f"{argument.name}: encoding value is outside range or misaligned")


def encode_instruction(model: ResolvedISA, name: str, values: dict[str, int]) -> int:
    """Encode explicitly bound operand/result/immediate fields, after allocation.

    SSA values are not register indices or addresses automatically. The caller
    supplies the encoded bindings after its own target lowering/allocation.
    """
    instruction = model.instruction(name)
    expected = {field.argument for field in instruction.fields if field.argument is not None}
    if set(values) != expected:
        raise IsaSpecError("encoding bindings must exactly cover declared variable fields")
    arguments = {arg.name: arg for arg in instruction.arguments()}
    _, word = fixed_encoding(instruction)
    for field in instruction.fields:
        if field.argument is not None:
            value = values[field.argument]
            _check_value(arguments[field.argument], value, field.width)
            word |= (value & ((1 << field.width) - 1)) << field.offset
    return word


def decode_instruction(model: ResolvedISA, word: int) -> tuple[str, dict[str, int]]:
    """Decode only legal fixed fields and exactly representable aligned bindings."""
    if type(word) is not int or not 0 <= word < 1 << model.word_bits:
        raise IsaSpecError("instruction word is outside the declared width")
    matches = []
    for instruction in model.instructions:
        mask, value = fixed_encoding(instruction)
        if word & mask == value:
            matches.append(instruction)
    if len(matches) != 1:
        raise IsaSpecError("instruction word has no unique declared decoding")
    instruction = matches[0]
    arguments = {arg.name: arg for arg in instruction.arguments()}
    values = {}
    for field in instruction.fields:
        if field.argument is None:
            continue
        argument = arguments[field.argument]
        value = (word >> field.offset) & ((1 << field.width) - 1)
        if argument.type.signed and value & (1 << (field.width - 1)):
            value -= 1 << field.width
        _check_value(argument, value, field.width)
        values[field.argument] = value
    return instruction.name, values


@dataclass(frozen=True)
class InstructionResource(Resource):
    """A declared resource identity, including state beyond tensor memory."""

    identity: str

    def name(self) -> str:
        return self.identity


def instruction_effect_trait(model: ResolvedISA, name: str) -> MemoryEffect:
    effects = json.loads(model.instruction(name).effects_json)

    class DeclaredInstructionEffects(MemoryEffect):
        @classmethod
        def get_effects(cls, op: Operation) -> frozenset[EffectInstance] | None:
            if effects.get("status") == "unknown":
                return None
            # All instances share the same namespace-qualified resource identity;
            # per-invocation alias claims would need additional independent evidence.
            return frozenset(
                EffectInstance(kind, resource=InstructionResource(f"{model.namespace}:{resource}"))
                for key, kind in (("reads", MemoryEffectKind.READ), ("writes", MemoryEffectKind.WRITE))
                for resource in effects[key]
            )

    return DeclaredInstructionEffects()


def verify_instruction(op: Operation, instruction: Instruction) -> None:
    """Check immediate types, values and encoding constraints; SSA allocation is separate."""
    fields = {field.argument: field for field in instruction.fields if field.argument is not None}
    for immediate in instruction.immediates:
        value = op.attributes.get(immediate.name)
        if not isinstance(value, IntegerAttr) or value.type != IntegerType(immediate.type.bits):
            raise VerifyException(f"{immediate.name}: expected the declared integer attribute width")
        field = fields.get(immediate.name)
        # xDSL canonicalizes signless integer attributes to signed representatives.
        # The admitted ISA signature determines the interpretation of those bits.
        integer = value.value.data
        if not immediate.type.signed:
            integer &= (1 << immediate.type.bits) - 1
        try:
            _check_value(immediate, integer, field.width if field is not None else None)
        except IsaSpecError as exc:
            raise VerifyException(str(exc)) from exc


def create_instruction(model, operations, result_types, name, *, operands, immediates):
    """Build a generated operation by declared argument names, before allocation.

    Values and encoded register indices are deliberately separate. Result types
    come from the generated definition; no target layout or payload is inferred.
    """
    instruction = model.instruction(name)
    if set(operands) != {arg.name for arg in instruction.operands} or set(immediates) != {
        arg.name for arg in instruction.immediates
    }:
        raise IsaSpecError("builder bindings must exactly cover declared operands and immediates")
    operation = operations[name]
    if operation.name != f"{model.namespace}.{name}":
        raise IsaSpecError("operation belongs to a different instruction namespace")
    attributes = {}
    for arg in instruction.immediates:
        _check_value(arg, immediates[arg.name])
        attributes[arg.name] = IntegerAttr(immediates[arg.name], IntegerType(arg.type.bits), truncate_bits=True)
    op = operation.build(
        operands=[SSAValue.get(operands[arg.name]) for arg in instruction.operands],
        result_types=result_types[name],
        attributes=attributes,
    )
    op.verify()
    return op


def encode_operation(model, op, *, allocate):
    """Encode a typed instruction using explicit allocation of its SSA bindings.

    ``allocate(value, argument)`` returns the target's encoded register/address
    binding. It never receives an immediate as an SSA value. The existing codec
    checks field widths/alignment, including result-register bindings.
    """
    names = {f"{model.namespace}.{item.name}": item for item in model.instructions}
    instruction = names.get(op.name)
    if instruction is None or not callable(allocate):
        raise IsaSpecError("encoding requires a declared operation and allocation callback")
    op.verify()
    verify_instruction(op, instruction)
    if len(op.operands) != len(instruction.operands) or len(op.results) != len(instruction.results):
        raise IsaSpecError("operation does not have the declared SSA signature")
    if op.regions or op.successors:
        raise IsaSpecError("instruction operation cannot carry regions or successors")
    for arg, value in zip(instruction.operands + instruction.results, (*op.operands, *op.results), strict=True):
        actual = value.type
        matches = (
            actual == IntegerType(arg.type.bits)
            if arg.type.kind == "integer"
            else actual.name == f"{model.namespace}.address"
            and getattr(actual, "space", None) == StringAttr(arg.type.space)
            and getattr(actual, "bits", None) == IntAttr(arg.type.bits)
        )
        if not matches:
            raise IsaSpecError(f"{arg.name}: SSA type differs from the selected instruction declaration")

    def snapshot():
        return (
            op.name,
            tuple(op.operands),
            tuple(op.results),
            tuple(str(value.type) for value in (*op.operands, *op.results)),
            tuple(sorted((key, str(value)) for key, value in op.attributes.items())),
            tuple(sorted((key, str(value)) for key, value in op.properties.items())),
            tuple(op.regions),
            tuple(op.successors),
        )

    before = snapshot()
    values = {}
    fields = {field.argument for field in instruction.fields if field.argument is not None}
    for arg, value in zip(instruction.operands + instruction.results, (*op.operands, *op.results), strict=True):
        if arg.name in fields:
            values[arg.name] = allocate(value, arg)
            if snapshot() != before:
                raise IsaSpecError("allocation callback changed the selected instruction operation")
    for arg in instruction.immediates:
        if arg.name in fields:
            value = op.attributes[arg.name].value.data
            values[arg.name] = value if arg.type.signed else value & ((1 << arg.type.bits) - 1)
    return encode_instruction(model, instruction.name, values)


def render_dialect_module(model: ResolvedISA) -> str:
    """Generate concrete xDSL definitions; identifiers come from validated declarations."""
    model = resolved_isa_from_record(model.record())
    lines = [
        '"""Generated instruction definitions; no tensor lowering or schedule."""',
        "from xdsl.dialects.builtin import IntAttr, IntegerAttr, IntegerType, StringAttr",
        "from xdsl.ir import Dialect, ParametrizedAttribute, TypeAttribute",
        "from xdsl.irdl import (IRDLOperation, attr_def, operand_def, result_def, traits_def,",
        "                       irdl_attr_definition, irdl_op_definition)",
        "from merlin.compiler.hardware.isa.spec import resolved_isa_from_record",
        "from merlin.compiler.hardware.isa.dialect_generation import (instruction_effect_trait, verify_instruction,",
        "                                             encode_instruction, decode_instruction,",
        "                                             create_instruction, encode_operation)",
        "",
        f"MODEL = resolved_isa_from_record({model.record()!r})",
        f"MODEL_SHA256 = {model.identity()!r}",
        "",
        "@irdl_attr_definition",
        "class AddressType(ParametrizedAttribute, TypeAttribute):",
        f"    name = {f'{model.namespace}.address'!r}",
        "    space: StringAttr",
        "    bits: IntAttr",
        "",
    ]

    def type_expression(arg: Argument) -> str:
        if arg.type.kind == "integer":
            return f"IntegerType({arg.type.bits})"
        return f"AddressType(StringAttr({arg.type.space!r}), IntAttr({arg.type.bits}))"

    classes = []
    for index, instruction in enumerate(model.instructions):
        class_name = f"Instruction{index}"
        classes.append(class_name)
        lines.extend(
            [
                "@irdl_op_definition",
                f"class {class_name}(IRDLOperation):",
                f"    name = {f'{model.namespace}.{instruction.name}'!r}",
            ]
        )
        for ordinal, argument in enumerate(instruction.operands):
            lines.append(f"    operand_{ordinal} = operand_def({type_expression(argument)})")
        for ordinal, argument in enumerate(instruction.results):
            lines.append(f"    result_{ordinal} = result_def({type_expression(argument)})")
        # Attribute names stay the declared semantic names. Prefix Python member
        # names so an instruction may legally use an immediate named 'name'.
        for ordinal, argument in enumerate(instruction.immediates):
            lines.append(f"    immediate_{ordinal} = attr_def(IntegerAttr, attr_name={argument.name!r})")
        lines.extend(
            [
                f"    traits = traits_def(instruction_effect_trait(MODEL, {instruction.name!r}))",
                "",
                "    def verify_(self):",
                f"        verify_instruction(self, MODEL.instruction({instruction.name!r}))",
                "",
            ]
        )
    lines.extend(
        [
            "INSTRUCTIONS = {"
            + ", ".join(f"{ins.name!r}: {cls}" for ins, cls in zip(model.instructions, classes, strict=True))
            + "}",
            "RESULT_TYPES = {"
            + ", ".join(
                f"{ins.name!r}: [{', '.join(type_expression(arg) for arg in ins.results)}]"
                for ins in model.instructions
            )
            + "}",
            f"DIALECT = Dialect({model.namespace!r}, [{', '.join(classes)}], [AddressType])",
            "",
            "def encode(name, values):",
            "    return encode_instruction(MODEL, name, values)",
            "",
            "def decode(word):",
            "    return decode_instruction(MODEL, word)",
            "",
            "def create(name, *, operands, immediates):",
            "    return create_instruction(MODEL, INSTRUCTIONS, RESULT_TYPES, name, operands=operands, immediates=immediates)",
            "",
            "def encode_op(op, *, allocate):",
            "    return encode_operation(MODEL, op, allocate=allocate)",
            "",
        ]
    )
    return "\n".join(lines)


def build_dialect(model: ResolvedISA) -> Dialect:
    """Build generated definitions in memory through exactly the same source emitter."""
    namespace: dict = {"__name__": f"generated_{model.namespace}_instructions"}
    # Generated classes need actual type annotations for xDSL introspection.
    # Inheriting this caller's future-annotations flag would turn them into
    # strings in an anonymous, unregistered module namespace.
    exec(compile(render_dialect_module(model), "<generated-isa-dialect>", "exec", dont_inherit=True), namespace)
    return namespace["DIALECT"]


def generate_package(model: ResolvedISA, out: Path) -> dict:
    """Publish source + resolved semantics/effects with exact product identities.

    Existing products must have identical bytes; an output directory never silently
    acquires a different instruction model. This is not a grading/proof receipt.
    """
    registry = model.record()
    registry["identity"] = model.identity()
    contents = {
        "instruction_dialect.py": render_dialect_module(model).encode(),
        "isa-resolved.json": (json.dumps(registry, sort_keys=True, indent=2) + "\n").encode(),
    }
    manifest = {
        "schema": "merlin.isa_generation",
        "target": model.target,
        "model_sha256": model.identity(),
        "facts_sha256": model.facts_sha256,
        "declaration_sha256": model.declaration_sha256,
        "generator": {
            "modules": {
                name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for name, path in ((isa_spec.__name__, isa_spec.__file__), (__name__, __file__))
            },
            "xdsl_version": version("xdsl"),
        },
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()},
        "assurance": "declarations_and_encodings_only",
    }
    contents["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    out = Path(out)
    if out.is_symlink():
        raise IsaSpecError("output directory must not be a symbolic link")
    for name, raw in contents.items():
        path = out / name
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.read_bytes() != raw)):
            raise IsaSpecError("output already contains a different generated instruction model")
    out.mkdir(parents=True, exist_ok=True)
    for name, raw in contents.items():
        path = out / name
        if not path.exists():
            try:
                with path.open("xb") as stream:
                    stream.write(raw)
            except FileExistsError:
                if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
                    raise IsaSpecError("output changed during ISA generation") from None
    return manifest


# ---- isa_codegen_cli ---------------------------------------------------------------------------
# Explicit input/output entry point for declarative instruction dialect generation.


def inspect_inputs(*, software_spec: Path, facts: Path, target: str) -> dict:
    """Inspect explicit declaration readiness without generating or executing code.

    A resolvable declaration establishes mechanical generation readiness only.
    It cannot establish that the declared encoding/semantics match selected RTL,
    or that a generated operation reaches an executable compiler path.
    """
    spec_bytes = Path(software_spec).read_bytes()
    facts_bytes = Path(facts).read_bytes()
    result = {
        "schema": "merlin.isa_scaffold_readiness",
        "target": target,
        "software_spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "facts_sha256": hashlib.sha256(facts_bytes).hexdigest(),
        "status": "invalid",
        "generation_ready": False,
        "independent_rtl_correspondence": "UNKNOWN",
        "compiler_execution": "UNKNOWN",
    }
    try:
        spec = yaml.safe_load(spec_bytes)
        facts_record = hardware_facts.check(json.loads(facts_bytes))
        if (
            not isinstance(spec, dict)
            or spec.get("schema") != "merlin.software_spec"
            or spec.get("target") != target
        ):
            raise IsaSpecError("software spec must explicitly select the requested target and schema")
        if "isa" not in spec:
            result.update(status="missing_declaration", reason="selected software specification has no isa declaration")
            return result
        model = resolve_isa(spec["isa"], facts_record, target=target, facts_sha256=result["facts_sha256"])
        result.update(
            status="ready_for_generation",
            generation_ready=True,
            model_sha256=model.identity(),
            instruction_count=len(model.instructions),
            unknown_semantics=[
                i.name for i in model.instructions if json.loads(i.semantics_json).get("status") == "unknown"
            ],
            unknown_effects=[
                i.name for i in model.instructions if json.loads(i.effects_json).get("status") == "unknown"
            ],
            reason="resolved typed declarations; independent encoding/RTL and execution checks remain required",
        )
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        result["reason"] = f"{type(exc).__name__}: {str(exc)[:512]}"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--software-spec", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--target", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument(
        "--inspect", action="store_true", help="report readiness and source identities without writing files"
    )
    args = parser.parse_args(argv)
    try:
        if args.inspect:
            report = inspect_inputs(software_spec=args.software_spec, facts=args.facts, target=args.target)
            print(json.dumps(report, sort_keys=True))
            return 0 if report["generation_ready"] else 2
        spec = yaml.safe_load(args.software_spec.read_bytes())
        if (
            not isinstance(spec, dict)
            or spec.get("schema") != "merlin.software_spec"
            or spec.get("target") != args.target
        ):
            raise IsaSpecError("software spec must explicitly select the requested target and schema")
        raw = args.facts.read_bytes()
        model = resolve_isa(
            spec.get("isa"), hardware_facts.check(json.loads(raw)), target=args.target, facts_sha256=hashlib.sha256(raw).hexdigest()
        )
        manifest = generate_package(model, args.out)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"ISA generation refused: {exc}\n")
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
