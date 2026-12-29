"""Prepare a captured program for Merlin: received -> validated -> prepared.

``prepare_program`` parses the received MLIR exactly as stored, checks it against the
rules below, lowers ``quant_ext`` quantization to ``linalg``, and checks the result
again. Any error-severity finding raises ``FrontendRefusal``; nothing is repaired.

Rules (E: refuse, W: report):

    C01 E  exactly one function with a body, named as the bundle's entry
    C02 E  no func.call: every operation was lowered by the frontend
    C03 E  no unregistered op, except admitted quant_ext ops before preparation
    C04 E  only builtin, func, linalg, tensor, arith, math, scf and cf.assert
    C05 E  every tensor type is static, unless the caller admits sizes known only at run time
    C06 E  element types f32, f64, i1, i8, i32, i64 or index, reduced floats in format policies,
           explicit authored extensions, and the element types declared by bound tiles
    C07 E  the module verifies; printing is deterministic and round-trips
    C08 E  arguments and results match the bundle's bound tensors
    C09 W  integer multiply-accumulates that are not canonical i8 x i8 -> i32 contractions; the host runs them
    C10 E  integer contractions match the capture (int8: integerized count; fp32: none;
           as authored: the census count, which includes other i8 x i8 -> i32 products)
    C11 W  integer contraction operands come from a quantize or an i8 weight argument
    C12 E  quantization is admitted, each lowered quantize has the canonical body, and the
           int8 conversions marked prov.int8_conversion are 0..n-1 for the n recorded
    C13 E  the parsed text is byte-identical to the bundle's recorded model.mlir
    C14 E  no torch or aten dialect ops; W: named linalg contractions
    C15 E  no i1 sitofp or fptosi
    C16 W  reduction forms other than contractions, listed for review
    C17 W  every top-level op carries prov.* provenance
    C18 E  static slice offsets/sizes/strides have the source tensor's rank
    C19 W  every function argument is read
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from xdsl.dialects.builtin import ModuleOp, TensorType
from xdsl.ir import Block, Dialect, SSAValue

from merlin.compiler.frontend import ir, quant
from merlin.compiler.frontend.bundle import Bundle, Program, _argument_identity_problem, stored_element
from merlin.infra.artifacts import text_sha256

ALLOWED_DIALECTS = {"builtin", "func", "linalg", "tensor", "arith", "math", "scf", "cf"}
ALLOWED_ELEMENTS = {"f32", "f64", "i1", "i8", "i32", "i64", "index"}
_LAYOUT_OPS = {"linalg.transpose", "tensor.expand_shape", "tensor.collapse_shape", "tensor.extract_slice",
               "tensor.insert_slice"}


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # "E" or "W"
    stage: str  # "received" or "prepared"
    count: int
    message: str
    example: str | None = None  # the first offending op, printed


class FrontendRefusal(ValueError):
    def __init__(self, program: str, findings: list[Finding]):
        self.program, self.findings = program, findings
        errors = "; ".join(f"{f.rule} ({f.stage}): {f.message}" for f in findings if f.severity == "E")
        super().__init__(f"{program}: {errors}")


@dataclass
class FrontendProgram:
    """A captured program Merlin has admitted and prepared."""

    name: str
    entry: str
    numerics: str  # capture format from the bundle
    received_text: str
    received_sha256: str
    prepared_text: str
    prepared_sha256: str
    module: ModuleOp
    program: Program | None
    rewrites: dict[str, int]
    findings: list[Finding]
    census: dict[str, dict[str, Any]] = field(default_factory=dict)  # received, prepared
    timing: dict[str, float] = field(default_factory=dict)  # wall seconds per preparation stage
    dialects: tuple[Dialect, ...] = ()

    @classmethod
    def from_prepared_ir(cls, name: str, text: str, *, captured: FrontendProgram | None = None) -> FrontendProgram:
        """Admit trusted, already prepared compiler IR with optional capture argument metadata."""
        dialects = captured.dialects if captured is not None else ()
        module = ir.parse(text, dialects=dialects)
        module.verify()
        entry = ir.entry_function(module).sym_name.data
        sha = text_sha256(text)
        if captured is not None:
            from dataclasses import replace

            return replace(captured, entry=entry, prepared_text=text, prepared_sha256=sha, module=module)
        return cls(name, entry, "prepared", text, sha, text, sha, module, None, {}, [], dialects=dialects)

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "W"]


class _Checker:
    def __init__(self, stage: str) -> None:
        self.stage, self.findings = stage, []

    def check(self, rule: str, severity: str, offenders: list[Any], message: str) -> None:
        if offenders:
            example = offenders[0]
            text = example if isinstance(example, str) else ir.print_custom(example)[:1200]
            self.findings.append(Finding(rule, severity, self.stage, len(offenders), message, text))


def tensor_values(module: ModuleOp):
    for op in module.walk():
        for value in (*op.results, *(arg for region in op.regions for block in region.blocks
                                     for arg in block.args)):
            if isinstance(value.type, TensorType):
                yield op, value


def _structure_rules(module: ModuleOp, program: Program, checker: _Checker, *, received: bool,
                     elements: frozenset[str], tile_values: frozenset[SSAValue],
                     dialects: tuple[Dialect, ...], dynamic_sizes: bool) -> None:
    functions = [op for op in module.walk() if op.name == "func.func"]
    entry = [f for f in functions if f.sym_name.data == program.entry and f.body.blocks]
    checker.check("C01", "E", [f for f in functions if f not in entry] if len(entry) == 1 else functions or ["<none>"],
                  f"expected exactly one function @{program.entry} with a body")
    checker.check("C02", "E", [op for op in module.walk() if op.name == "func.call"], "opaque func.call ops")
    from merlin.compiler.interface.tiles import SOURCE

    allowed_elements = ALLOWED_ELEMENTS | elements
    unregistered = [op for op in module.walk() if op.name == "builtin.unregistered" and ir.op_name(op) != SOURCE]
    if received:
        unregistered = [op for op in unregistered if ir.op_name(op) not in quant.RECEIVED_OPS]
    allowed = ALLOWED_DIALECTS | {dialect.name for dialect in dialects}
    if received:
        allowed.add("quant_ext")
    names = ", ".join(sorted({ir.op_name(op) for op in unregistered}))
    checker.check("C03", "E", unregistered, f"unregistered ops: {names}")
    checker.check("C04", "E", [op for op in module.walk()
                               if ir.op_name(op) != SOURCE and ir.op_name(op).split(".")[0] not in allowed
                               or (op.name.startswith("cf.") and op.name != "cf.assert")],
                  f"ops outside {sorted(allowed)}")
    dynamic, unsupported = [], []
    for op, value in tensor_values(module):
        value_type = value.type
        if not dynamic_sizes and any(d < 0 for d in value_type.get_shape()):
            dynamic.append(op)
        if str(value_type.element_type) not in allowed_elements and value not in tile_values:
            unsupported.append(op)
    checker.check("C05", "E", dynamic, "dynamic tensor shapes")
    checker.check("C06", "E", unsupported, f"element types outside {sorted(allowed_elements)}")
    checker.check("C14", "E", [op for op in module.walk() if ir.op_name(op).split(".")[0] in ("torch", "aten")],
                  "framework dialect ops")
    checker.check("C14", "W", [op for op in module.walk() if op.name in ("linalg.matmul", "linalg.batch_matmul")],
                  "named linalg contractions")
    checker.check("C15", "E", [op for op in module.walk()
                               if (op.name == "arith.sitofp" and str(op.operands[0].type) == "i1")
                               or (op.name == "arith.fptosi" and str(op.results[0].type) == "i1")],
                  "sitofp from i1 or fptosi to i1")
    bad_slices = []
    for op in module.walk():
        if op.name in ("tensor.extract_slice", "tensor.insert_slice"):
            source = op.operands[0] if op.name == "tensor.extract_slice" else op.operands[1]
            rank = len(source.type.get_shape())
            if any(len(list(op.properties[key].get_values())) != rank
                   for key in ("static_offsets", "static_sizes", "static_strides")):
                bad_slices.append(op)
    checker.check("C18", "E", bad_slices, "static slice arrays shorter than the source rank")
    checker.check("C09", "W", [op for op in module.walk() if ir.integer_reduction(op) and not ir.integer_contraction(op)],
                  "integer multiply-accumulates the host runs: not canonical i8 x i8 -> i32 contractions")
    reductions = Counter()
    for op in module.walk():
        if (op.name == "linalg.generic" and "reduction" in str(op.iterator_types)
                and not ir.integer_contraction(op) and not ir.float_contraction(op)):
            reductions[" ".join(inner.name for inner in op.body.block.ops)] += 1
    checker.check("C16", "W", [f"{count} x {body}" for body, count in reductions.most_common()],
                  "non-contraction reductions")
    function = entry[0] if len(entry) == 1 else None
    if function is not None:
        missing = [op for op in function.body.block.ops
                   if op.name != "func.return" and not any(k.startswith("prov.") for k in op.attributes)]
        checker.check("C17", "W", missing, "top-level ops without prov.* provenance")
        unread = [f"argument {i} ({arg.type})" for i, arg in enumerate(function.body.block.args) if not list(arg.uses)]
        checker.check("C19", "W", unread, "function arguments nothing reads")


def _signature_rule(module: ModuleOp, program: Program, checker: _Checker, storage_type) -> None:
    function = ir.entry_function(module)
    inputs, outputs = function.function_type.inputs.data, function.function_type.outputs.data
    mismatches = []
    element = storage_type if storage_type is not None else lambda binding: stored_element(binding.tensor.dtype)
    if len(inputs) != len(program.arguments):
        mismatches.append(f"{len(inputs)} function arguments, {len(program.arguments)} bound")
    for argument, value_type in zip(program.arguments, inputs):
        actual = (str(value_type.element_type), tuple(value_type.get_shape()))
        if actual != (element(argument), argument.tensor.shape):
            mismatches.append(f"argument {argument.index} ({argument.name}) is {actual}, bound to "
                              f"{(argument.tensor.dtype, argument.tensor.shape)}")
    if len(outputs) != len(program.results):
        mismatches.append(f"{len(outputs)} results, {len(program.results)} goldens")
    for result, value_type in zip(program.results, outputs):
        actual = (str(value_type.element_type), tuple(value_type.get_shape()))
        fits = len(actual[1]) == len(result.tensor.shape) and all(
            size < 0 or size == stored for size, stored in zip(actual[1], result.tensor.shape))
        if actual[0] != element(result) or not fits:
            mismatches.append(f"result {result.index} is {actual}, golden {(result.tensor.dtype, result.tensor.shape)}")
    checker.check("C08", "E", mismatches, "signature differs from the bundle's bound tensors")
    if problem := _argument_identity_problem(function, program):
        checker.check("C08", "E", [problem], problem)


def _trace_to_source(value: Any) -> str:
    """What an integer contraction operand comes from, through layout ops only."""
    owner = value.owner
    if isinstance(owner, Block):
        return "argument" if ir.element_type(value.type) == "i8" else "other"
    if quant.is_lowered_quantize(owner) or ir.op_name(owner) == quant.QUANTIZE:
        return "quantize"
    if owner.name == "tensor.concat":  # im2col patches: every piece must trace to one source kind
        kinds = {_trace_to_source(operand) for operand in owner.operands}
        return kinds.pop() if len(kinds) == 1 else "other"
    if owner.name in _LAYOUT_OPS:  # insert_slice: the inserted source, not the padded destination
        return _trace_to_source(owner.operands[0])
    return "other"


def _contraction_rules(module: ModuleOp, program: Program, numerics: str, checker: _Checker) -> None:
    contractions = [op for op in module.walk() if ir.integer_contraction(op)]
    record = program.record.get("quantization") or {}
    # integer_contractions counts emitted contractions (a batched matmul is one per batch);
    # bundles without it record one per rewritten node.
    expected = record.get("integer_contractions", record.get("integerized", 0)) if numerics == "int8" else 0
    count = len(contractions)
    if numerics in ("as_authored", "policy"):
        expected = program.record.get("census", {}).get("integer_contractions")
        count = sum(map(ir.byte_product, module.walk()))
    checker.check("C10", "E", [f"{count} integer contractions, capture records {expected}"]
                  if count != expected else [], "integer contraction count differs from the capture")
    untraced = [op for op in contractions if {_trace_to_source(v) for v in op.inputs} - {"quantize", "argument"}]
    checker.check("C11", "W", untraced, "integer contraction operands not traced to a quantize or i8 weight")


def _round_trip(module: ModuleOp, checker: _Checker, dialects: tuple[Dialect, ...]) -> str:
    try:
        module.verify()
    except Exception as error:  # noqa: BLE001 - reported as a finding
        checker.check("C07", "E", [str(error)[:600]], "module does not verify")
        return ""
    text = ir.print_generic(module)
    if ir.print_generic(ir.parse(text, dialects=dialects)) != text:
        checker.check("C07", "E", ["generic print -> parse -> print differs"], "printing is not a fixed point")
    return text


def prepare_program(program: Program, numerics: str, *, elements: frozenset[str] = frozenset(),
                    verify_tiles: Callable[[ModuleOp], frozenset[SSAValue]] | None = None,
                    dialects: tuple[Dialect, ...] = (), storage_type=None, dynamic_sizes: bool = False) -> FrontendProgram:
    if (elements or dialects or storage_type is not None) and numerics != "as_authored":
        raise ValueError("frontend extensions require an as-authored program")
    if numerics == "policy":
        elements = frozenset({"f16", "bf16", "f4E2M1FN", "f6E2M3FN", "f6E3M2FN", "f8E4M3FN", "f8E5M2", "f8E8M0FNU"})
    clock = time.perf_counter()
    received_bytes = program.mlir_path.read_bytes()
    received_text = received_bytes.decode()
    received = _Checker("received")
    received.check("C13", "E", ["parsed text differs from bundle.json"]
                   if text_sha256(received_text) != program.file_sha256("model.mlir") else [],
                   "model.mlir changed after capture")
    module = ir.parse(received_text, dialects=dialects)
    parsed = time.perf_counter()
    census = {"received": ir.census(module)}
    tile_values = verify_tiles(module) if verify_tiles is not None and not received.findings else frozenset()
    _structure_rules(module, program, received, received=True, elements=elements, tile_values=tile_values, dialects=dialects,
                     dynamic_sizes=dynamic_sizes)
    _signature_rule(module, program, received, storage_type)
    quant_ops = [op for op in module.walk() if ir.op_name(op) in quant.RECEIVED_OPS]
    quantizes = [op for op in quant_ops if ir.op_name(op) == quant.QUANTIZE]
    unsigned = frozenset(argument.index for argument in program.arguments if argument.tensor.dtype == "ui8")
    problems = [f"{ir.op_name(op)}: {p}" for op in quant_ops for p in quant.admission_problems(op, unsigned)]
    received.check("C12", "E", problems, f"quantization outside the admitted form: {'; '.join(dict.fromkeys(problems))}")
    if numerics == "fp32":
        received.check("C12", "E", quant_ops, "quantization ops in an fp32 program")
    marks = sorted(int(op.attributes["prov.int8_conversion"].value.data) for op in module.walk()
                   if "prov.int8_conversion" in op.attributes)
    recorded = (program.record.get("quantization") or {}).get("int8_conversions") or 0
    received.check("C12", "E", [f"marks {marks[:5]}... ({len(marks)}) for {recorded} recorded conversions"]
                   if marks != list(range(recorded)) else [], "int8 conversion marks")
    _contraction_rules(module, program, numerics, received)
    if any(f.severity == "E" for f in received.findings):
        raise FrontendRefusal(program.name, received.findings)

    checked = time.perf_counter()
    dequantized = quant.lower_dequantize(module, unsigned)
    lowered = quant.lower_quantize(module)
    lowered_at = time.perf_counter()
    prepared = _Checker("prepared")
    prepared_text = _round_trip(module, prepared, dialects)
    _structure_rules(module, program, prepared, received=False, elements=elements, tile_values=tile_values, dialects=dialects,
                     dynamic_sizes=dynamic_sizes)
    _signature_rule(module, program, prepared, storage_type)
    bodies = [op for op in module.walk() if quant.is_lowered_quantize(op)]
    prepared.check("C12", "E", [f"{len(bodies)} lowered quantizes for {len(quantizes)} received"]
                   if len(bodies) != len(quantizes) else [], "quantize lowering count")
    prepared.check("C12", "E", [p for op in bodies for p in quant.lowered_quantize_problems(op)],
                   "lowered quantize body")
    expected_dequantized = len(quant_ops) - len(quantizes)
    prepared.check("C12", "E", [] if dequantized == expected_dequantized else
                   [f"{dequantized} lowered dequantizes for {expected_dequantized} received"],
                   "dequantization lowering count")
    _contraction_rules(module, program, numerics, prepared)
    findings = received.findings + prepared.findings
    if any(f.severity == "E" for f in prepared.findings):
        raise FrontendRefusal(program.name, findings)
    census["prepared"] = ir.census(module)
    timing = {"read_and_parse_s": parsed - clock, "received_checks_s": checked - parsed,
              "quantize_lowering_s": lowered_at - checked, "prepared_checks_s": time.perf_counter() - lowered_at}
    rewrites = {"quantize_per_tensor": lowered}
    if dequantized:
        rewrites["dequantize"] = dequantized
    return FrontendProgram(
        name=program.name, entry=program.entry, numerics=numerics,
        received_text=received_text, received_sha256=text_sha256(received_text),
        prepared_text=prepared_text, prepared_sha256=text_sha256(prepared_text),
        module=module, program=program, dialects=dialects, rewrites=rewrites,
        findings=findings, census=census, timing={k: round(v, 3) for k, v in timing.items()})


def prepare(bundle: Bundle, *, elements: frozenset[str] = frozenset(),
            verify_tiles: Callable[[ModuleOp], frozenset[SSAValue]] | None = None,
            dialects: tuple[Dialect, ...] = (), storage_type=None, dynamic_sizes: bool = False) -> list[FrontendProgram]:
    """Prepare every program of an admitted bundle, in bundle order.

    ``dynamic_sizes`` admits tensors whose size is known only at run time. Merlin's host path compiles them.
    """
    if bundle.format not in ("fp32", "int8", "as_authored", "policy"):
        raise ValueError(f"bundle format {bundle.format!r} is not fp32, int8, as_authored or policy")
    return [prepare_program(program, bundle.format, elements=elements, verify_tiles=verify_tiles,
                            dialects=dialects or bundle.dialects, storage_type=storage_type, dynamic_sizes=dynamic_sizes)
            for program in bundle.programs]


__all__ = ["ALLOWED_DIALECTS", "ALLOWED_ELEMENTS", "Finding", "FrontendProgram", "FrontendRefusal",
           "prepare", "prepare_program"]
