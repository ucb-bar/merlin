"""Grade one Atlas MXU0 device image through the candidate manifest and Penguin."""
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from merlin.contracts import Design, load_design
from merlin.oot import designs, engines
from merlin.oot.engines import declarations
from merlin.oot.engines.atlas import dram_bases, pack_tiles, unpack_tiles
from merlin.oot.grading.probe import _jail
from merlin.oot.repository.driver import run_command
from merlin.oot.repository.manifest import load

_MAPPING = "mxu0_matmul"
_BF16 = np.dtype("<u2")


_PROJECTION_FILES = {
    "torchao_float": (),
    "torchao_float_rows": ("rows.json",),
    "torchao_float_tail": ("tail.json", "candidates.json"),
    "torchao_float_row_tiles": ("row-tiles.json", "candidates.json"),
}


def suite_hashes(directory: Path, origins: dict) -> dict:
    """Bind each manifest entry to its frozen source, recipe, tensors and projection."""
    files = ("program.pt2", "program.mlir", "recipe.json", "tensors.npz")
    cases = {}
    for name, origin in origins.items():
        folder = directory / name
        if not name or name in {".", ".."} or Path(name).name != name or folder.is_symlink():
            raise ValueError(f"invalid suite case directory: {name}")
        if not isinstance(origin, dict) or origin.get("kind") not in _PROJECTION_FILES:
            raise ValueError(f"{name}: invalid finite projection origin")
        names = files + _PROJECTION_FILES[origin["kind"]]
        cases[name] = {file: declarations.sha256(folder / file) for file in names}
    return cases


def _suite_origins(suite, capsule, spec):
    schema = suite.get("schema")
    if schema in ("merlin.atlas.mxu0_suite.v1", "merlin.atlas.mxu0_suite.v2"):
        # These legacy manifests had a fixed inventory and no per-case origins.
        # V1 was published with both host-padded inputs and a captured logical crop.
        logical_tail = schema.endswith(".v2") or "tail.json" in suite.get("cases", {}).get("tail", {})
        origins = {
            "basic": {"kind": "torchao_float"},
            "rounding": {"kind": "torchao_float"},
            "tail": {"kind": "torchao_float_tail" if logical_tail else "torchao_float"},
            "shared": {"kind": "torchao_float_rows", "shared_weights": True},
            "distinct": {"kind": "torchao_float_rows", "shared_weights": False},
        }
    elif schema == "merlin.atlas.mxu0_suite.v3":
        origins = suite.get("origins")
    else:
        raise ValueError("unrecognized Atlas suite schema")
    if (not isinstance(origins, dict) or not origins or suite.get("design_sha256") != spec.sha256
            or suite.get("cases") != suite_hashes(capsule, origins)):
        raise ValueError("Atlas suite differs from its frozen workload manifest")
    for name, origin in origins.items():
        if origin["kind"] == "torchao_float_rows" and not schema.endswith(".v1"):
            metadata = json.loads((capsule / name / "rows.json").read_text())
            if (metadata.get("shared_weights") is not origin["shared_weights"] or metadata.get("seed") != suite.get("seed")
                    or metadata.get("split") != suite.get("split")):
                raise ValueError(f"{name} capsule differs from the suite seed, split or weight binding")
    return origins


def _indexed_origins(index, root, spec):
    """Select the device-ready subset of a standard Merlin capsule index."""
    if (index.get("schema") != "merlin.oot.capsules.v1" or index.get("target") != spec.name
            or index.get("design_sha256") != spec.sha256):
        raise ValueError("capsule index does not describe the selected Atlas design")
    origins, excluded = {}, {}
    for case in index["programs"]:
        name, origin = case["directory"], case["origin"]
        if origin["kind"] in (*_PROJECTION_FILES, "declared_float_matmul") and origin["mapping"] == _MAPPING:
            samples = [(name, origin, case)]
        else:
            samples = [(f"{name}/{row['directory']}", {"kind": "torchao_float_row_tiles", "mapping": _MAPPING}, row)
                       for row in case.get("row_tiles", ()) if row["mapping"] == _MAPPING and row["status"] == "replayed"]
        if not samples:
            excluded[name] = f"{origin['kind']} has no executable {_MAPPING} projection"
        for path, metadata, sample in samples:
            folder = root / path
            if (not Path(path).parts or str(Path(path)) != path or Path(path).is_absolute()
                    or ".." in Path(path).parts or path in origins
                    or not folder.resolve().is_relative_to(root.resolve())):
                raise ValueError(f"invalid or duplicate indexed capsule path: {path}")
            hashes = {"program.mlir": case["program_sha256"]}
            if origin["kind"] == "declared_float_matmul":
                hashes["test.json"] = origin["test_sha256"]
            if "export_sha256" in sample:
                hashes["program.pt2"] = sample["export_sha256"]
            if "tensors_sha256" in sample:
                hashes["tensors.npz"] = sample["tensors_sha256"]
            if any(declarations.sha256(folder / file) != digest for file, digest in hashes.items()):
                raise ValueError(f"{path}: capsule differs from the frozen index")
            origins[path] = metadata
    if not origins:
        raise ValueError(f"no executable {_MAPPING} cases in the capsule index")
    return origins, excluded


def execute_tile(binary, dest, a, w, expected, design, *, spec=None, grid=(1, 1, 1)):
    """Penguin DRAM ABI of quantized_tile._virtual. Return the actual dense BF16 words."""
    if spec is None:
        spec = load_design(design / "spec")
    mapping = spec.software["mappings"][_MAPPING]
    m, n, k = mapping["tile"]
    constants = spec.configuration["constants"]
    lanes = constants["BF16_LANES_PER_MREG_ROW"]
    groups = constants["MREG_PAIR_SIZE"]
    line = constants["VMEM_LINE_BYTES"]
    option = declarations.option(design / "sims", "penguin-functional")
    tile = option.run["expected_report"]["tile"]
    if (not mapping["transpose_weights"] or (m, n, k) != (tile, tile, tile) or n != groups * lanes
            or mapping["result"]["readout"]["bits"] != _BF16.itemsize * 8):
        raise ValueError("selected tile or readout layout differs from the Penguin MXU0 ABI")
    mt, nt, kt = grid
    if (len(a), len(w), len(expected)) != (mt * kt * m * k, nt * kt * n * k, mt * nt * m * n * _BF16.itemsize):
        raise ValueError("operand or result byte count differs from the MXU0 tile signature")
    lhs, weights, result = dram_bases(len(a), len(w), line)
    start = result - line
    # Keep the configured per-product watchdog across a multi-tile image.
    args = list(option.run["args"])
    if "--max-cycles" in args:
        limit = args.index("--max-cycles") + 1
        args[limit] = str(int(args[limit]) * mt * nt * kt)
    dest.mkdir()
    (dest / "a.bin").write_bytes(a)
    (dest / "w.bin").write_bytes(w)
    words = np.frombuffer(expected, _BF16).reshape(mt * nt, m, groups, lanes)
    guard = bytes([0xa5]) * line
    size = len(expected) + 2 * line
    (dest / "initial.bin").write_bytes(bytes([0xa5]) * size)
    (dest / "expected.bin").write_bytes(guard + words.transpose(0, 2, 1, 3).tobytes() + guard)
    option = replace(option, run=option.run | {
        "args": [*args, "--dram", f"a.bin@{lhs:#x}", "--dram", f"w.bin@{weights:#x}",
                 "--dram", f"initial.bin@{start:#x}", "--dump-dram", f"actual.bin@{start:#x}:{size}"],
        "outputs": [{"actual": "actual.bin", "expected": "expected.bin"}],
    })
    engine = engines.build(option)
    pin = declarations.check(engine, None)
    outcome = engines.Outcome(_MAPPING, mapping["operation"], {"m": mt * m, "n": nt * n, "k": kt * k}, False)
    with engine.hold():
        engine.execute(None, [engines.Job(binary, dest, "atlas", outcome)], timeout_s=30)
    if not outcome.passed:
        raise ValueError(outcome.detail)
    sim = outcome.profile["simulator"]
    if sim["utilization"].get("Matrix0", 0) <= 0:
        raise ValueError("no MXU0 activity recorded")
    raw = (dest / "actual.bin").read_bytes()[line:-line]
    observed = np.frombuffer(raw, _BF16).reshape(mt * nt, groups, m, lanes).transpose(0, 2, 1, 3).tobytes()
    (dest / "readback.bf16le").write_bytes(observed)
    return observed, {"launches": 1, "engine_build": pin, "program_sha256": declarations.sha256(binary),
                      "checked_words": words.size, "guard_bytes": 2 * line, "model_cycles": outcome.cycles,
                      "instructions": sim["instructions"], "utilization": sim["utilization"],
                      "operand_bytes": len(a) + len(w), "result_bytes": len(observed)}


def execute_row_plan(tile, program, args, binary, folder, design, *, spec=None, input_shapes=None, output_shape=None, source_plan=None):
    """Interpret host row operations; check every device call and retain its Penguin receipt."""
    from xdsl.dialects import func, tensor
    from xdsl.interpreter import InterpreterFunctions, impl, register_impls

    from merlin.testgen.eqsat.rows import evaluate_rows, row_bindings
    from merlin.verification.ordered_fp8 import ordered_bf16_words

    program.verify()
    functions = list(program.ops)
    if len(functions) != 1 or not isinstance(functions[0], func.FuncOp) or len(functions[0].body.blocks) != 1:
        raise ValueError("expected one straight-line function in MXU0 host plan")
    function = functions[0]
    if spec is None:
        spec = load_design(design / "spec")
    if input_shapes is None:
        input_shapes = [arg.type.get_shape() for arg in function.args]
    if output_shape is None:
        output_shape = spec.software["mappings"][_MAPPING]["tile"][:2]
    if (len(function.args) != len(args) or len(args) != len(input_shapes)
            or any(str(arg.type) != f"tensor<{h}x{w}xf8E4M3FN>" or len(raw) != h * w
                   for arg, raw, (h, w) in zip(function.args, args, input_shapes, strict=True))
            or [str(t) for t in function.function_type.outputs] != [f"tensor<{output_shape[0]}x{output_shape[1]}xbf16>"]):
        raise ValueError("host plan signature differs from the MXU0 capsule ABI")
    supported = (tile.Tile_mxu0_matmul, tensor.ExtractSliceOp, tensor.ConcatOp, func.ReturnOp)
    if any(not isinstance(op, supported) for op in function.body.block.ops):
        raise ValueError("unsupported operation in MXU0 host plan")
    if source_plan is not None:
        product = tile.Tile_mxu0_matmul
        if row_bindings(program, product) != row_bindings(source_plan, product):
            raise ValueError("host plan changed the activation or weight binding of an output row")
    runs = []

    @register_impls
    class PenguinTiles(InterpreterFunctions):
        @impl(tile.Tile_mxu0_matmul)
        def matmul(self, interpreter, op, operands):
            lhs, weights = (np.frombuffer(raw, np.uint8).reshape(value.type.get_shape())
                            for raw, value in zip(operands, op.operands, strict=True))
            expected = ordered_bf16_words(lhs, weights).astype(_BF16).tobytes()
            raw, receipt = execute_tile(binary, folder / str(len(runs)), *operands, expected, design, spec=spec)
            runs.append(receipt)
            return (raw,)

    output = evaluate_rows(program, args, PenguinTiles())
    (folder / "output.bf16le").write_bytes(output)
    return output, runs


def _artifact(dest: Path, record: dict, key: str) -> Path:
    name = record.get(key)
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"compile.json needs a relative {key} path")
    path = (dest / name).resolve()
    if not path.is_relative_to(dest) or not path.is_file():
        raise ValueError(f"{key} missing from the compiler output")
    return path


@dataclass(frozen=True)
class _Target:
    """The compiler and frozen hardware contract shared by all cases in one grading run."""

    repo: Path
    design: Path
    spec: Design
    hidden: Path | None


def _compile(target: _Target, capsule, out, *, abi="atlas.mxu0.dram", row_policy=None):
    """Run the manifest compiler with source-only input and retain its checked output files."""
    out.mkdir(parents=True, exist_ok=False)
    manifest = load(target.repo)
    if manifest.target != "atlas" or manifest.kind != "compiler":
        raise ValueError("expected an Atlas OOT compiler")
    # Give the compiler the source and discovery context. Keep the saved tensors grader-side.
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp).resolve()
        source = scratch / "input.mlir"
        shutil.copyfile(capsule / "program.mlir", source)
        dest = scratch / "build"
        dest.mkdir()
        jail = _jail((target.hidden, out)) if target.hidden else None
        env = {"MERLIN_OOT_DESIGN": str(target.design / "spec")}
        values = {"input": str(source), "out": str(dest)}
        compile_command = manifest.compile
        # Only the explicit policy regression overrides the backend default.
        if row_policy == "source":
            compile_command = (*compile_command, "--row-policy", "source")
        for command in (manifest.build, compile_command):
            if command and (error := run_command(command, target.repo, values, 90, jail, env)):
                raise ValueError(error)
        record = json.loads((dest / "compile.json").read_text())
        if not isinstance(record, dict) or record.get("schema") != "merlin.oot.compile" or record.get("abi") != abi:
            raise ValueError(f"expected compile.json with the {abi} device ABI")
        image = _artifact(dest, record, "artifact")
        size = image.stat().st_size
        capacity = target.spec.software["configuration"]["imem_bytes"]
        if not 0 < size <= capacity or size % 4:
            raise ValueError(f"expected a nonempty word-aligned device image of at most {capacity} bytes")
        if manifest.output == "encoded_isa":
            from merlin.contracts.dialects.machine_check import encode_word_stream
            from merlin.oot.repository.composition import resolve
            from merlin.oot.repository.driver import check_compile_record

            if error := check_compile_record(resolve(target.repo), dest):
                raise ValueError(error)
            stages = out / "stages"
            stages.mkdir()
            for stage in record["stages"]:
                shutil.copyfile(_artifact(dest, stage, "ir"), stages / f"{stage['level']}.mlir")
            verified = encode_word_stream(target.spec, (stages / "isa.mlir").read_text())
            if image.read_bytes() != verified:
                raise ValueError("device image differs from the spec encoding of its final ISA stage")
        shutil.copyfile(image, out / "program.bin")
        if abi in ("atlas.mxu0.rows", "atlas.mxu0.slice") or "host_operands" in record:
            shutil.copyfile(_artifact(dest, record, "host_operands"), out / "operands.mlir")
        if abi == "atlas.mxu0.rows":
            shutil.copyfile(_artifact(dest, record, "host_plan"), out / "rows.mlir")
        elif abi == "atlas.mxu0.slice":
            shutil.copyfile(_artifact(dest, record, "host_result"), out / "result.mlir")
    return record


def _host_operands(program: Path, inputs: list[np.ndarray], expected: list[np.ndarray]) -> tuple[bytes, ...]:
    """Execute the compiler's f32 host prefix and check every byte of each tile operand."""
    from xdsl.utils.exceptions import DiagnosticException, ParseError

    from merlin.compiler.frontend import ir
    from merlin.verification.reference import ReferenceError, evaluate

    try:
        module = ir.parse(program.read_text())
        module.verify()
        quantized = evaluate(module, inputs)
    except (ParseError, DiagnosticException, ReferenceError) as exc:
        raise ValueError(f"invalid host operand program: {exc}") from exc
    if len(quantized) != len(expected):
        raise ValueError("incorrect number of host tile operands")
    for i, (actual, bits) in enumerate(zip(quantized, expected, strict=True)):
        if (str(actual.dtype) != "float8_e4m3fn" or actual.shape != bits.shape
                or not np.array_equal(actual.view(np.uint8), bits)):
            raise ValueError(f"compiled host operand {i} differs from its FP8 golden")
        exponent = bits & 0x78
        if np.any((exponent == 0x78) | ((exponent == 0) & ((bits & 7) != 0))):
            raise ValueError(f"host operand {i} exceeds the finite normal-or-zero FP8 contract")
    return tuple(a.tobytes() for a in quantized)


def _grade_rows(target, capsule, out, recipe, plan, check_policy):
    from xdsl.dialects import tensor
    from xdsl.parser import Parser
    from xdsl.utils.exceptions import DiagnosticException, ParseError

    from merlin.common.digest import sha256_file
    from merlin.contracts.dialects.tile_runner import load_tile_dialect
    from merlin.contracts.dialects.virtual import virtual_files
    from merlin.testgen.quantization.row_pair import read_row_inputs
    from merlin.testgen.quantization.row_tiles import read_row_tiles

    policies = {"default": None}
    if "source_roots" in plan:
        case, inputs, fp8, expected = read_row_inputs(capsule, recipe)
        reference_operands = [fp8[i] for i in plan["source_arguments"]]
        packable = "pack" in plan["alternatives"]
        if case["shared_weights"] != packable or plan["row_ranges"][0][1] != case["split"]:
            raise ValueError("row metadata differs from the captured split or weight binding")
        if check_policy:
            count = len(plan["source_roots"])
            policies = {"source": count, "pack": 1} if packable else {"pack": count}
    else:
        inputs, reference_operands, expected = read_row_tiles(capsule, recipe)
        metadata = json.loads((capsule / "row-tiles.json").read_text())
        if (plan["source_arguments"] != metadata.get("source_arguments", [0, 1])
                or plan["logical_mnk"] != metadata["logical_mnk"]):
            raise ValueError("source does not describe the expected row-tiled projection")
        if check_policy:
            policies = {"default": len(plan["input_row_starts"])}

    out.mkdir(parents=True, exist_ok=False)
    dialect = out / "tile.py"
    dialect.write_text(virtual_files(target.spec)["dialect/tile/tile.py"])
    tile, ctx = load_tile_dialect(dialect, (tensor.Tensor,))
    source_plan = Parser(ctx, plan["tile_program"]).parse_module()
    source_plan.verify()
    executions = {}
    for policy, launches in policies.items():
        dest = out / policy
        record = _compile(target, capsule, dest, abi="atlas.mxu0.rows", row_policy=policy)
        if record.get("source_arguments") != plan["source_arguments"] or record.get("requirements") != plan["requirements"]:
            raise ValueError("host plan lost its source operand bindings or finite-domain requirements")
        operand_file = dest / "operands.mlir"
        args = _host_operands(operand_file, inputs, reference_operands)
        host_plan = dest / "rows.mlir"
        try:
            program = Parser(ctx, host_plan.read_text()).parse_module()
            actual, runs = execute_row_plan(tile, program, args, dest / "program.bin", dest, target.design, spec=target.spec,
                                            input_shapes=[v.shape for v in reference_operands],
                                            output_shape=expected.shape, source_plan=source_plan)
        except (ParseError, DiagnosticException) as exc:
            raise ValueError(f"invalid {policy} host plan: {exc}") from exc
        if actual != expected.astype(_BF16).tobytes():
            raise ValueError(f"{policy}: concatenated BF16 output differs from the source golden")
        if launches is not None and len(runs) != launches:
            raise ValueError(f"{policy}: expected {launches} MXU0 launches, observed {len(runs)}")
        executions[policy] = {"launches": len(runs), "host_plan_sha256": sha256_file(host_plan),
                              "host_operands_sha256": sha256_file(operand_file),
                              "checked_operand_bytes": sum(map(len, args)), "runs": runs,
                              "tile_input_bytes": sum(run["operand_bytes"] for run in runs),
                              "tile_output_bytes": sum(run["result_bytes"] for run in runs)}
    return {"checked_words": expected.size, "source_sha256": sha256_file(capsule / "program.mlir"), "executions": executions}


def _grade_tail(target, capsule, out, recipe, plan):
    import ml_dtypes
    from xdsl.utils.exceptions import DiagnosticException, ParseError

    from merlin.compiler.frontend import ir
    from merlin.testgen.quantization.tail import read_tail
    from merlin.verification.ordered_fp8 import ordered_bf16_words
    from merlin.verification.reference import ReferenceError, evaluate

    inputs, padded, golden = read_tail(capsule, recipe)
    m, k = inputs[0].shape
    n = inputs[1].shape[0]
    tm, tn, _ = recipe["tile_mnk"]
    record = _compile(target, capsule, out, abi="atlas.mxu0.slice")
    if record.get("requirements") != plan["requirements"] or plan["result_shape"] != [m, n]:
        raise ValueError("compiled tail lost the logical shape or finite-domain conditions")
    args = _host_operands(out / "operands.mlir", inputs, padded)
    expected = ordered_bf16_words(*padded).astype(_BF16).tobytes()
    raw, device = execute_tile(out / "program.bin", out / "penguin", *args, expected, target.design, spec=target.spec)
    tile = np.frombuffer(raw, _BF16).reshape(tm, tn).astype(np.uint16).view(ml_dtypes.bfloat16)
    try:
        suffix = ir.parse((out / "result.mlir").read_text())
        suffix.verify()
        actual, = evaluate(suffix, [tile])
    except (ParseError, DiagnosticException, ReferenceError) as exc:
        raise ValueError(f"invalid tail result program: {exc}") from exc
    if actual.dtype != ml_dtypes.bfloat16 or not np.array_equal(actual.view(np.uint16), golden):
        raise ValueError("compiled tail crop differs from the unpadded logical result")
    (out / "output.bf16le").write_bytes(actual.view(np.uint16).astype(_BF16).tobytes())
    return {"checked_words": golden.size, "logical_mnk": [m, n, k], "device": device,
            "source_sha256": declarations.sha256(capsule / "program.mlir"),
            "checked_operand_bytes": sum(map(len, args)), "launches": 1}


def grade(repo, capsule, out, sandbox, *, check_policy=False):
    """Check legal device executions. Only enforce a particular schedule on explicit request."""
    if sandbox:
        try:
            jail = _jail((capsule,))
        except RuntimeError as exc:
            raise declarations.ToolsMissing(str(exc)) from exc
        # A failed namespace setup must be reported before any candidate command gets a verdict.
        error = run_command(("{python}", "-I", "-S", "-c", "pass"), repo, {}, 15, jail)
        if error:
            raise declarations.ToolsMissing(f"compiler sandbox is unavailable: {error}")
    spec_path, _ = designs.find("atlas", "spec")
    if spec_path is None:
        raise ValueError("missing Atlas design spec")
    design = spec_path.parent
    spec = load_design(spec_path)
    target = _Target(repo, design, spec, capsule if sandbox else None)
    excluded = {}
    if (capsule / "suite.json").is_file():
        manifest = capsule / "suite.json"
        suite = json.loads(manifest.read_text())
        origins = _suite_origins(suite, capsule, spec)
        require_host = suite["schema"] != "merlin.atlas.mxu0_suite.v1"
    elif (capsule / "index.json").is_file():
        manifest = capsule / "index.json"
        origins, excluded = _indexed_origins(json.loads(manifest.read_text()), capsule, spec)
        require_host = True
    else:
        return _grade_case(target, capsule, out, check_policy=check_policy)
    out.mkdir(parents=True, exist_ok=False)
    cases = {}
    for name, origin in origins.items():
        try:
            cases[name] = _grade_case(target, capsule / name, out / name,
                                      origin=origin, check_policy=check_policy, require_host=require_host)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return {"cases": cases, "checked_words": sum(case["checked_words"] for case in cases.values()),
            "suite_sha256": declarations.sha256(manifest), "design_sha256": spec.sha256, "excluded": excluded}


def _grade_case(target, capsule, out, *, check_policy, origin=None, require_host=False):
    from merlin.compiler.discovery import discover
    from merlin.compiler.discovery.finite_projection import (
        result_bindings,
        returned_projection,
        select_plan,
    )
    from merlin.compiler.frontend import ir
    from merlin.testgen.quantization.floating import capsule_recipe

    module = ir.parse((capsule / "program.mlir").read_text())
    report = discover(target.spec, module)
    projection = returned_projection(report, _MAPPING)
    section, plan = projection or ("conditional_candidates", select_plan(report, "conditional_candidates", _MAPPING))
    kind = {
        "conditional_candidates": "torchao_float",
        "conditional_matrices": "declared_float_matmul",
        "conditional_row_plans": "torchao_float_rows",
        "conditional_row_tiles": "torchao_float_row_tiles",
        "conditional_tile_slices": "torchao_float_tail",
    }[section]
    if origin:
        if origin["kind"] != kind or origin.get("mapping", _MAPPING) != _MAPPING:
            raise ValueError("suite origin differs from the discovered workload")
        if "logical_mnk" in origin:
            shape = plan.get("logical_mnk")
            if section == "conditional_tile_slices":
                shape = json.loads((capsule / "tail.json").read_text())["logical_mnk"]
            if origin["logical_mnk"] != shape:
                raise ValueError("suite geometry differs from the logical workload")
    if section == "conditional_matrices":
        return _grade_matrix(target, capsule, out, plan)
    recipe = json.loads((capsule / "recipe.json").read_text())
    if recipe != capsule_recipe(target.spec, _MAPPING, transposed=True):
        raise ValueError("expected the selected Atlas MXU0 capsule recipe")
    if section in ("conditional_row_plans", "conditional_row_tiles"):
        return _grade_rows(target, capsule, out, recipe, plan, check_policy)
    if section == "conditional_tile_slices":
        return _grade_tail(target, capsule, out, recipe, plan)
    return _grade_tile(target, capsule, out, recipe, result_bindings(module, plan), require_host, origin)


def _grade_matrix(target, capsule, out, plan):
    """Check the complete device image against the unblocked independent FP32 golden."""
    from merlin.testgen.matmul.floating import read_declared

    try:
        record, (a, b), words = read_declared(capsule)
    except AssertionError as exc:
        raise ValueError("saved matrix output differs from the independent golden") from exc
    case = record["case"]
    if (record["design_sha256"] != target.spec.sha256 or case["mapping"] != plan["mapping"]
            or [case["m"], case["n"], case["k"]] != plan["logical_mnk"]):
        raise ValueError("declared matrix does not match the discovered source and design")
    compiled = _compile(target, capsule, out, abi="atlas.mxu0.matrix")
    if compiled.get("requirements") != plan["requirements"]:
        raise ValueError("compiled matrix lost the numerical or residency requirements")
    m, n, k = plan["tile_mnk"]
    lhs = pack_tiles(a.view(np.uint8), m, k)
    weights = pack_tiles(b.T.view(np.uint8), n, k)
    expected = pack_tiles(words.astype(_BF16), m, n)
    raw, device = execute_tile(out / "program.bin", out / "penguin", lhs, weights, expected,
                               target.design, spec=target.spec, grid=plan["grid_mnk"])
    actual = unpack_tiles(raw, m, n, *words.shape).astype(np.uint32) << 16
    if not np.array_equal(actual, np.asarray(record["expected"], np.float32).view(np.uint32)):
        raise ValueError("assembled FP32 matrix differs from the independent golden")
    (out / "output.fp32le").write_bytes(actual.astype("<u4").tobytes())
    return {"checked_words": words.size, "logical_mnk": plan["logical_mnk"], "device": device,
            "launches": 1, "grid_mnk": plan["grid_mnk"], "checked_fp32_words": words.size,
            "source_sha256": declarations.sha256(capsule / "program.mlir")}


def _grade_tile(target, capsule, out, recipe, bindings, require_host, origin):
    from merlin.testgen.quantization.floating import read_tile_inputs

    samples = {"basic": "tensors.npz"}
    if origin and (boundary := origin.get("rounding_boundary")):
        if boundary["file"] != "rounding.npz" or declarations.sha256(capsule / boundary["file"]) != boundary["sha256"]:
            raise ValueError("rounding sample differs from the frozen index")
        samples["rounding"] = boundary["file"]
    elif origin is None and (capsule / "rounding.npz").is_file():
        # Standalone captures predate indexed sample metadata.
        samples["rounding"] = "rounding.npz"
    record = _compile(target, capsule, out)
    host_inputs = require_host or "host_operands" in record or "rounding" in samples
    if host_inputs and record.get("result_bindings") != bindings:
        raise ValueError("compiler did not provide the two public FP8 operands and BF16 product")
    receipts = {}
    for sample, file in samples.items():
        inputs, (a, w, expected) = read_tile_inputs(capsule / file, recipe)
        operands = (a.tobytes(), w.tobytes())
        if host_inputs:
            if not inputs:
                raise ValueError("host operand execution requires the original f32 inputs")
            operands = _host_operands(out / "operands.mlir", inputs, [a, w])
        dest = out / ("penguin" if sample == "basic" else f"penguin-{sample}")
        _, receipt = execute_tile(out / "program.bin", dest, *operands, expected.astype(_BF16).tobytes(), target.design, spec=target.spec)
        if host_inputs:
            receipt.update(checked_operand_bytes=sum(map(len, operands)), result_bindings=record["result_bindings"])
        receipts[sample] = receipt
    if len(receipts) == 1:
        report = receipts["basic"]
    else:
        report = {"samples": receipts, "launches": len(receipts),
                  "checked_words": sum(r["checked_words"] for r in receipts.values())}
    report["source_sha256"] = declarations.sha256(capsule / "program.mlir")
    return report


def cli(args):
    repo = Path(args.repo or os.environ.get("MERLIN_LOOP_WORKSPACE", ".")).resolve()
    capsule = args.capsule or os.environ.get("MERLIN_ATLAS_CAPSULE")
    if not capsule:
        raise ValueError("supply --capsule or set MERLIN_ATLAS_CAPSULE")
    root = Path(os.environ.get("MERLIN_LOOP_RUN_DIR", "."))
    out = args.out or root / ("mxu0-" + os.environ.get("MERLIN_LOOP_ROUND", "grade"))
    metrics = {}
    try:
        metrics = grade(repo, Path(capsule).resolve(), out.resolve(), args.sandbox, check_policy=args.check_policy)
        passed = True
        detail = f"{metrics['checked_words']} BF16 words match"
        if "cases" in metrics:
            detail += f" across {len(metrics['cases'])} workloads"
            if metrics["excluded"]:
                detail += f", {len(metrics['excluded'])} outside the MXU0 device tier"
        elif "samples" in metrics:
            detail += f" across {len(metrics['samples'])} input sets on the same compiled image"
        elif "executions" in metrics:
            detail += ", " + ", ".join(f"{name}={row['launches']} launches" for name, row in metrics["executions"].items())
        elif "device" in metrics:
            detail += f", {metrics['device']['checked_words']} physical tile words and both guards match on MXU0"
        else:
            detail += " and both guards match on MXU0"
    except (declarations.ToolsMissing, FileExistsError) as exc:
        print(f"grader setup failed: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError) as exc:
        passed, detail = False, str(exc)
    verdict = {"passed": passed, "summary": detail, "checks": [{"name": "mxu0", "passed": passed, "detail": detail}],
               "metrics": metrics}
    print(json.dumps(verdict) if args.verdict else detail)
    return 0 if args.verdict or passed else 1
