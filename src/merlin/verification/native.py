"""Execute a prepared program natively on the host CPU and time it.

The program is compiled with upstream MLIR and LLVM only (``mlir-opt``, ``mlir-translate``,
``clang``) and called through its C interface on the bundle's own arguments. This is a
second execution engine, independent of the numpy reference and of Merlin's compiler:
it checks the prepared program against the capture's goldens with a different
implementation of every operation, and it measures the program's execution time on
this machine's CPU.

Tools come from ``merlin.infra.toolchains`` (``MERLIN_MLIR_OPT``, ``MERLIN_MLIR_TRANSLATE``,
``MERLIN_CLANG`` or ``PATH``).
"""

from __future__ import annotations

import ctypes
import io
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from merlin.infra.mlir import separate_results, tensor_to_llvm
from merlin.infra.processes import run
from merlin.infra.toolchains import resolve
from merlin.verification import reference

PIPELINE = tensor_to_llvm()


def _anchor(module: Any) -> list[str]:
    """Feed every int8 conversion's consumers (ops marked ``prov.int8_conversion = k``, in
    ``k`` order) from a new trailing argument, the captured value. Per conversion the
    program also returns its computed value and what its rounding received: a quantize's
    f32 input and inverse scale (kind ``quantize``), or the pre-rounding grid (``grid``).
    Returns the kinds in ``k`` order."""
    from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, FunctionType

    from merlin.verification.numerical import conversion_index, is_quantize, rounded_operand

    function = next(op for op in module.walk() if op.name == "func.func" and op.body.blocks)
    block = function.body.block
    terminator = block.last_op
    marked = sorted((conversion_index(op), op) for op in block.ops if conversion_index(op) is not None)
    if [k for k, _ in marked] != list(range(len(marked))):
        raise ValueError("int8 conversion marks are not 0..n-1")
    extra, kinds = [], []
    for _k, op in marked:
        # A quantize is anchored at its int8 result; a cast of a rounded float grid at that grid
        # (the captured code as f32, exact), which also feeds the next residual plane.
        quantize = is_quantize(op)
        computed = op.results[0] if quantize else op.operands[0]
        source = None if quantize else rounded_operand(op)
        anchored = block.insert_arg(computed.type, len(block.args))
        for use in list(computed.uses):
            use.operation.operands[use.index] = anchored
        if quantize:
            extra += [computed, op.inputs[0], op.inputs[1]]
            kinds.append("quantize")
        elif source is not None:
            extra += [computed, source]
            kinds.append("grid")
        else:
            extra.append(computed)
            kinds.append("unrounded")
    terminator.set_operands([*terminator.operands, *extra])
    # Captures attach attributes to every argument (and may to every result); the appended
    # arguments and results carry none, and the verifier needs one dictionary per position.
    if function.arg_attrs is not None:
        function.arg_attrs = ArrayAttr([*function.arg_attrs, *(DictionaryAttr({}) for _ in marked)])
    if function.res_attrs is not None:
        function.res_attrs = ArrayAttr([*function.res_attrs, *(DictionaryAttr({}) for _ in extra)])
    function.function_type = FunctionType.from_lists([a.type for a in block.args],
                                                     [v.type for v in terminator.operands])
    return kinds


def _with_c_interface(prepared_text: str, *, anchor: bool = False
                      ) -> tuple[str, list[str], list[tuple[str, tuple[int, ...]]], list[str], bool]:
    """The program with ``llvm.emit_c_interface`` on its function (anchored when asked),
    its argument element types, its result types and shapes, the anchored kinds and whether it needs APFloat."""
    from xdsl.dialects.builtin import ReducedPrecisionFloatType, UnitAttr
    from xdsl.printer import Printer

    module = reference.parse(prepared_text)
    kinds = _anchor(module) if anchor else []
    separate_results(module)
    function = next(op for op in module.walk() if op.name == "func.func" and op.body.blocks)
    function.attributes["llvm.emit_c_interface"] = UnitAttr()
    arguments = [str(t.element_type) for t in function.function_type.inputs.data]
    results = [(str(t.element_type), tuple(t.get_shape())) for t in function.function_type.outputs.data]
    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    small = any(isinstance(getattr(value.type, "element_type", value.type), ReducedPrecisionFloatType)
                for op in module.walk() for value in (*op.operands, *op.results))
    return stream.getvalue(), arguments, results, kinds, small


def compile_program(prepared_text: str, workdir: str | Path, *, name: str = "program",
                    anchor: bool = False) -> dict[str, Any]:
    """Compile to ``<workdir>/<name>.so``; returns the library path, signature and tool identities."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    text, arguments, results, kinds, small = _with_c_interface(prepared_text, anchor=anchor)
    source, lowered, llvm_ir, library, shim = (workdir / f"{name}{suffix}" for suffix in
                                               (".mlir", ".llvm.mlir", ".ll", ".so", ".entry.c"))
    source.write_text(text)
    # One C entry taking an array of descriptor pointers: a program's arity (arguments,
    # out-parameters and anchors) can exceed what a foreign-function call passes directly.
    count = len(arguments) + len(results)
    shim.write_text(f"extern void _mlir_ciface_forward({', '.join(['void *'] * count)});\n"
                    "void merlin_entry(void **a) {\n  _mlir_ciface_forward("
                    + ", ".join(f"a[{i}]" for i in range(count)) + ");\n}\n")
    tools = {tool: resolve(tool) for tool in ("mlir-opt", "mlir-translate", "clang")}
    started = time.perf_counter()
    # Direct truncation to small floats needs one rounding, including at subnormal boundaries.
    pipeline = tensor_to_llvm(apfloat=True) if small else PIPELINE
    run([tools["mlir-opt"].path, source, f"--pass-pipeline={pipeline}", "-o", lowered],
        log=workdir / f"{name}.mlir-opt.log")
    run([tools["mlir-translate"].path, "--mlir-to-llvmir", lowered, "-o", llvm_ir],
        log=workdir / f"{name}.mlir-translate.log")
    # Strided memref copies call MLIR's C runner utilities, from the same toolchain as mlir-opt.
    runtime = tools["mlir-opt"].path.resolve().parent.parent / "lib"
    libraries = ["mlir_c_runner_utils"]
    if small:
        libraries.append("mlir_apfloat_wrappers")
    for lib in libraries:
        if not (runtime / f"lib{lib}.so").is_file():
            raise FileNotFoundError(f"lib{lib}.so is not in {runtime}")
    run([tools["clang"].path, "-O2", "-shared", "-fPIC", "-Wno-override-module", llvm_ir, shim, "-o", library,
         f"-L{runtime}", *(f"-l{lib}" for lib in libraries), f"-Wl,-rpath,{runtime}", "-lm"],
        log=workdir / f"{name}.clang.log")
    return {"library": library, "arguments": arguments, "results": results, "anchored": kinds,
            "compile_s": round(time.perf_counter() - started, 3),
            "tools": {tool: str(t.path) for tool, t in tools.items()}}


def _descriptor(array: np.ndarray) -> ctypes.Structure:
    """An MLIR ``StridedMemRef`` descriptor viewing ``array`` (C-contiguous)."""
    rank = array.ndim
    fields = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64)]
    if rank:
        fields += [("sizes", ctypes.c_int64 * rank), ("strides", ctypes.c_int64 * rank)]
    descriptor = type(f"MemRef{rank}", (ctypes.Structure,), {"_fields_": fields})()
    pointer = array.ctypes.data
    descriptor.allocated = descriptor.aligned = pointer
    descriptor.offset = 0
    if rank:
        descriptor.sizes[:] = list(array.shape)
        descriptor.strides[:] = [s // array.itemsize for s in array.strides]
    return descriptor


def execute(compiled: dict[str, Any], arguments: list[np.ndarray], *,
            repeats: int = 3) -> tuple[list[np.ndarray], list[float]]:
    """Call the compiled program ``repeats`` times; returns its outputs and each call's seconds."""
    library = ctypes.CDLL(str(compiled["library"]))
    entry = library.merlin_entry
    entry.restype = None
    entry.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    inputs = []
    for value, element in zip(arguments, compiled["arguments"], strict=True):
        array = np.ascontiguousarray(value, dtype=reference.storage_dtype(element))
        inputs.append(array)
    outputs = [np.zeros(shape, dtype=reference.storage_dtype(element)) for element, shape in compiled["results"]]
    descriptors = [_descriptor(a) for a in (*inputs, *outputs)]
    pointers = (ctypes.c_void_p * len(descriptors))(*(ctypes.addressof(d) for d in descriptors))
    seconds = []
    for _ in range(repeats):
        started = time.perf_counter()
        entry(pointers)
        seconds.append(time.perf_counter() - started)
    return [o.copy() for o in outputs], seconds


def _anchored_check(bundle_dir: Path, program: str, prepared_text: str, workdir: Path, data: Any,
                    policy: Any) -> dict[str, Any]:
    """Native run with every int8 conversion anchored to its captured value (see ``numerical``)."""
    from merlin.verification.numerical import TIE_DISTANCE, compare

    compiled = compile_program(prepared_text, workdir, name=f"{program}.anchored", anchor=True)
    goldens = list(data.int8_conversions)
    if len(compiled["anchored"]) != len(goldens):
        return {"ok": False, "error": f"{len(compiled['anchored'])} marked conversions, {len(goldens)} recorded"}
    anchors = [g if kind == "quantize" else g.astype(np.float32) for g, kind in zip(goldens, compiled["anchored"])]
    outputs, _ = execute(compiled, [*data.arguments, *anchors], repeats=1)
    count = len(data.goldens)
    results, extras = outputs[:count], iter(outputs[count:])
    flipped = []
    for k, (golden, kind) in enumerate(zip(goldens, compiled["anchored"])):
        computed = next(extras)
        if kind == "quantize":
            value, inverse = next(extras), next(extras)
            codes = value.astype(np.float32) * inverse.astype(np.float32)
        elif kind == "grid":
            codes = next(extras).astype(np.float32)
        else:
            codes = None
        differs = computed != (golden if kind == "quantize" else golden.astype(computed.dtype))
        if differs.any():
            scaled = codes[differs].astype(np.float64) if codes is not None else None
            flipped.append({"index": k, "kind": kind, "mismatches": int(differs.sum()),
                            "max_code_difference": int(np.abs(computed[differs].astype(np.int64)
                                                              - golden[differs].astype(np.int64)).max()),
                            "max_tie_distance": float(np.abs(np.abs(scaled - np.floor(scaled)) - 0.5).max()
                                                      / data.refinement[k]) if scaled is not None else None})
    rows = [compare(a, e, policy) for a, e in zip(results, data.goldens, strict=True)]
    ties_only = all(f["max_code_difference"] == 1 and f["max_tie_distance"] is not None
                    and f["max_tie_distance"] <= TIE_DISTANCE for f in flipped)
    return {"ok": ties_only and all(r["ok"] for r in rows), "conversions": len(goldens),
            "mismatched_elements": sum(f["mismatches"] for f in flipped),
            "max_tie_distance": max((f["max_tie_distance"] or 0.0 for f in flipped), default=0.0),
            "flipped": flipped[:20], "outputs": rows}


def native_check(bundle_dir: str | Path, program: str, prepared_text: str, workdir: str | Path, *,
                 policy: Any = None, repeats: int = 3) -> dict[str, Any]:
    """Compile, execute and time ``program``; compare its outputs with the capture's goldens.

    For an int8 program the outputs are also checked with every int8 conversion anchored to
    its captured value, which then decides, as in ``numerical.verify_program``.
    """
    from merlin.verification.numerical import FloatPolicy, compare, load_program

    policy = policy or FloatPolicy()
    workdir = Path(workdir)
    data = load_program(bundle_dir, program)
    compiled = compile_program(prepared_text, workdir, name=program)
    outputs, seconds = execute(compiled, data.arguments, repeats=repeats)
    rows = [compare(a, e, policy) for a, e in zip(outputs, data.goldens, strict=True)]
    report = {"ok": all(row["ok"] for row in rows), "outputs": rows, "compile_s": compiled["compile_s"],
              "execution_s": {"median": round(statistics.median(seconds), 6), "min": round(min(seconds), 6),
                              "runs": len(seconds)},
              "tools": compiled["tools"]}
    if data.int8_conversions:
        report["anchored"] = _anchored_check(Path(bundle_dir), program, prepared_text, workdir, data, policy)
        report["ok"] = report["anchored"]["ok"]
    return report


__all__ = ["PIPELINE", "compile_program", "execute", "native_check"]
