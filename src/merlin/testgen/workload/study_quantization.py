"""Run selected numerical policies through PyTorch, model2MLIR and placed MLIR."""

from pathlib import Path

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.oot.repository.quantization import capture_section, tile_recipe
from merlin.testgen.workload.study_geometry import shape_probes
from merlin.testgen.workload.study_precision import integer_recipe_pairs


def _matmul():
    import torch

    class Matmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    return Matmul()


def _export_authored(model, arguments, quantizer, source):
    import torch
    from m2m.quantize.authored import rewrite

    prepared = torch.export.export(model, arguments)
    source.mkdir(parents=True)
    torch.export.save(prepared, source / "source.pt2")
    (source / "pytorch.fx.py").write_text(prepared.graph_module.code)
    (source / "graph.txt").write_text(str(prepared.graph))
    graph, annotations = rewrite(prepared, quantizer)
    exported = torch.export.export(graph, arguments)
    torch.export.save(exported, source / "program.pt2")
    write_pretty_json(source / "annotations.json", annotations)
    (source / "torchao.fx.py").write_text(graph.code)
    (source / "deployed.fx.py").write_text(exported.graph_module.code)


def _chain_source(m, k, n, out):
    return f'''import torch
from torch import nn
from m2m.workload import Program


def build(params, *, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    first = nn.Linear({k}, {n}, bias=True)
    second = nn.Linear({n}, {out}, bias=True)
    with torch.no_grad():
        # Different output channels see different scales, even on a one-row input.
        first.weight.mul_(torch.linspace(1., 8., {n}).unsqueeze(1))
    model = nn.Sequential(first, nn.ReLU(), second).eval()

    def sample():
        return (torch.randn({m}, {k}, generator=rng),)

    return [Program("forward", model, sample(),
                    calibration=lambda: (sample() for _ in range(params["calibration_count"])))]
'''


def capture_chain(source, recipe, output, *, emit_fx=False):
    """Run capture in a fresh process with the workload's declared ATen kernels."""
    import subprocess
    import sys

    command = [sys.executable, "-m", "m2m.cli", "capture", str(source), "--format", "int8",
               "--out", str(output), "--recipe", str(recipe), "--keep-exports"]
    if emit_fx:
        command.append("--emit-fx")
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode:
        explanation = process.stderr.strip() or process.stdout.strip()
        raise ValueError(f"TorchAO capture failed: {explanation[-1000:]}")
    return output


def _integer_chain(design, mapping, row, destination, *, calibration_count):

    from merlin.testgen.workload.pytorch_corpus import lower_cases
    from merlin.verification.numerical import FloatPolicy, compare, load_program

    m, k, n = row["logical_tile_mkn"]
    cases = integer_recipe_pairs(design, mapping, calibration_count)
    if not cases:
        return []
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "model.py").write_text(_chain_source(1, k, n + 1, min(m, n)))
    # One synthetic chain, shared by all arms. Real application calibration is a separate admission gate.
    (destination / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "quantized_linear_chain"\nentry = "model:build"\nseed = 0\n'
        f"[params]\ncalibration_count = {calibration_count}\n"
    )
    outcomes = []
    profiles = []
    for digest, arm in cases.items():
        folder = destination / digest
        folder.mkdir()
        result = {"recipe_sha256": digest, "parameters": arm["parameters"], "path": digest}
        try:
            recipe = folder / "recipe.json"
            write_pretty_json(recipe, arm["recipe"])
            bundle = capture_chain(destination, recipe, folder / "bundle", emit_fx=True)
            package = lower_cases(design, folder, bundle)
            for receipt in package["programs"]:
                program = receipt["name"]
                captured = load_program(bundle, program)
                if captured.reference_fp32 is None:
                    raise ValueError(f"{program} is missing the captured FP32 comparison")
                profiles.append({"recipe_sha256": digest, "program": program,
                                 "comparisons": [compare(actual, expected, FloatPolicy()) for actual, expected in
                                                 zip(captured.goldens, captured.reference_fp32, strict=True)]})
            result.update(status="cpu_iface_checked", programs=package["programs"], bundle=f"{digest}/bundle")
        except (OSError, RuntimeError, ValueError) as error:
            result.update(status="refused", reason=str(error))
        outcomes.append(result)
    write_pretty_json(destination / "float-quality.json", {"scope": "synthetic Pt2E probe", "programs": profiles})
    return outcomes


def _logical_inputs(tile, key):
    import numpy as np

    m, k, n = tile
    rng = np.random.default_rng(int(canonical_sha256(key)[:16], 16))
    return rng.standard_normal((m, k), dtype=np.float32), rng.standard_normal((k, n), dtype=np.float32)


def _logical_shapes(signature):
    m, n, k = signature.mnk
    tile = m, k, n
    return sorted({tile} | {shape for shape, _ in shape_probes(tile, tile)
                            if all(extent <= bound for extent, bound in zip(shape, tile, strict=True))})


def _padded_operands(signature, shape, key, *, pad_reduction=True):
    import torch

    m, n, k = signature.mnk
    rows, depth, columns = shape
    left, right = map(torch.from_numpy, _logical_inputs(shape, key))
    padding = k - depth if pad_reduction else 0
    return (torch.nn.functional.pad(left, (0, padding, 0, m - rows)),
            torch.nn.functional.pad(right, (0, n - columns, 0, padding)))


def _floating_tile(design, mapping, destination):
    import numpy as np
    import torch

    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.compiler.quantization.torchao import pack_finite_fp8
    from merlin.testgen.quantization.floating import _quantized_bytes, capture
    from merlin.testgen.workload.contraction_tiles import export_tile_case
    from merlin.testgen.workload.pytorch_corpus import package_cases
    from merlin.testgen.workload.tile_references import reference_module, reference_source, register_tile

    codec = destination / "quantizer"
    capture(design, mapping, codec)
    with np.load(codec / "tensors.npz", allow_pickle=False) as arrays:
        a, b = (torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8"))
        words = arrays["result_bf16"]
    body = reference_recipe(design, mapping)
    reference = {"kind": "ordered_fp8_bf16", "unit": design.name, "output_shape": list(words.shape)}
    identity = register_tile(body, reference)
    # Permuting activation rows leaves every reduction order intact and reuses the same weight.
    order = torch.arange(a.shape[0] - 1, -1, -1)
    next_a = a.view(torch.int8)[order].view(torch.float8_e4m3fn)
    cases = [export_tile_case("shared_rhs", destination / "pytorch/shared_rhs", identity, (a, next_a, b),
                              [words, words[::-1].copy()], calls=((0, 2), (1, 2)))]
    signature = virtual_tile_signatures(design)[mapping]
    profile = floating_recipe(design, mapping)
    evaluate = reference_module(reference["kind"]).ordered_fp8_tile
    shapes = _logical_shapes(signature)
    for shape in shapes:
        left, right = _padded_operands(signature, shape, [mapping, shape])
        weight = right.T if signature.transposed else right
        packed = tuple(pack_finite_fp8(value, profile) for value in (left, weight))
        for source, encoded in zip((left, weight), packed, strict=True):
            np.testing.assert_array_equal(encoded.view(torch.uint8).numpy(), _quantized_bytes(source.numpy(), profile))
        golden = evaluate(*packed).view(torch.uint16).numpy()
        name = "mkn_" + "x".join(map(str, shape))
        cases.append(export_tile_case(name, destination / "pytorch" / name, identity, packed, [golden], calls=((0, 1),)))
    result = package_cases(design, destination, cases, tile_recipe=body, cpu_reference=reference,
                           reference_source=reference_source(reference["kind"]))
    return {"status": "cpu_iface_checked", "path": mapping, "bundle": f"{mapping}/bundle",
            "logical_shapes_mkn": shapes, "programs": result["programs"]}


def _seeded_tile_probes(design, mapping, signature, destination, repository):
    """Publish one-, two- and tail-instruction chains from the declared scale and reduction policy."""
    import numpy as np
    import torch

    from merlin.compiler.quantization import anchored as calibrated
    CalibratedMatmul, instruction_inputs = calibrated.CalibratedMatmul, calibrated.instruction_inputs

    from merlin.testgen.workload.pytorch_corpus import package_cases
    from merlin.testgen.workload.tile_references import reference_source

    recipe = tile_recipe(repository, design, mapping)
    m, n, k = signature.mnk
    reference = {"kind": "anchored_fp8_bf16", "unit": design.name, "output_shape": [m, n]}
    cases = []
    authored = []

    # The final two cases share the same number of hardware instructions,
    # but only one must pad its logical reduction.
    for depth in sorted({1, k, k + 1, 2 * k}):
        name = f"depth_{depth}"
        path = destination / "pytorch" / name
        logical = _logical_inputs((m, depth, n), [mapping, depth])
        capture_section(repository, design, mapping, *logical, path, full_reduction=True)
        with np.load(path / "tensors.npz", allow_pickle=False) as arrays:
            operands = [torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn)
                        for key in ("lhs_fp8", "rhs_fp8")]
            cases.append((name, path, instruction_inputs(*operands, k), [arrays["result_bf16"]]))
            arguments = tuple(torch.from_numpy(value) for value in logical)
            quantizer = CalibratedMatmul(design, mapping, *logical).quantizer()
            source = destination / "authored" / name
            _export_authored(_matmul(), arguments, quantizer, source)
            authored.append((name, source, arguments, [arrays["restored_bf16"]]))
    result = package_cases(design, destination, cases, tile_recipe=recipe, cpu_reference=reference,
                           reference_source=reference_source(reference["kind"]))
    frontend = package_cases(design, destination / "authored", authored, tile_recipe=recipe, cpu_reference=reference,
                             elements=frozenset({"bf16", "f8E4M3FN"}),
                             reference_source=reference_source(reference["kind"]))
    return {"status": "cpu_iface_checked", "path": mapping, "bundle": f"{mapping}/bundle",
            "programs": result["programs"], "torchao": {"bundle": f"{mapping}/authored/bundle",
                                                        "elements": ["bf16", "f8E4M3FN"],
                                                        **frontend}}


def capture_mx_formats(design, destination, mxq):
    """Cover declared logical element formats, including asymmetric source operands."""
    from itertools import product

    import torch
    from merlin.testgen.quantization.mxquant import MXQuantSource
    from merlin.compiler.quantization import block as module
    BlockScaledMatmul, ScaleBytes, element_types = module.BlockScaledMatmul, module.ScaleBytes, module.element_types

    from merlin.testgen.workload.pytorch_corpus import package_cases

    policy = design.numerics["policy"]
    scale = policy["operand_scale"]
    study = design.evaluation
    names = element_types(design)
    cases = []
    with MXQuantSource.read(mxq).activate(destination / "upstream"):
        from mxq import scale_factor
        from merlin.testgen.quantization import block_reference as quantizer
        from mxq.element_quant import float_em
        from mxq.element_quant.formats import get

        def operand(value, form, axis, shift=0):
            name = form.removeprefix("fp8.").removesuffix(".raw")
            block = scale["elements"]
            if shift:
                fmt = get(name)
                rows = value.T if axis == 0 else value
                groups = torch.nn.functional.pad(rows, (0, -rows.shape[-1] % block)).unflatten(-1, (-1, block))
                factors = scale_factor.mxquant(groups.abs().amax(-1, keepdim=True), scale["minimum_absmax"]) / (2.0 ** shift)
                codes = float_em.quantize(groups / factors, fmt.e, fmt.m, rounding_mode="rne", grid="ocp")
                restored = (codes * factors).flatten(-2)[..., :rows.shape[-1]]
                return restored.T if axis == 0 else restored
            codes, factors = quantizer.quantize(value, name, axis=axis, block_size=block, rounding_mode="rne",
                                                scale_floor=scale["minimum_absmax"])
            return quantizer.dequantize(codes, factors, axis=axis, block_size=block)

        def make(activation, weight, logical, *, weight_scale="operand_scale"):
            key = f"{names[activation]}_{names[weight]}_{'x'.join(map(str, logical))}"
            weight_policy = scale if weight_scale == "operand_scale" else study[weight_scale]
            shift = weight_policy["exponent_shift"]
            if shift:
                key += f"_shift{shift}"
            name = key.lower()
            folder = destination / "pytorch" / name
            args = tuple(torch.from_numpy(x) for x in _logical_inputs(logical, [design.name, name]))
            adapter = BlockScaledMatmul(design, activation, weight, weight_scale=weight_scale)
            expected = operand(args[0], activation, 1) @ operand(args[1], weight, 0, shift)
            _export_authored(_matmul(), args, adapter.quantizer(), folder)
            cases.append((name, folder, args, [expected.numpy()]))

        shape = (3, scale["elements"] + 1, 5)
        for activation, weight in product(names, repeat=2):
            make(activation, weight, shape)
        if study:
            projections = {row["name"]: row["operand"]["name"] for row in policy["projection_formats"]}
            activation = projections[study["moe_router_format"]]
            for name in study["moe_expert_formats"]:
                key = f"moe_{name}_weight_scale"
                if key in study:
                    make(activation, projections[name], shape, weight_scale=key)
    scale_cases = []
    encodings = scale["codec"], *policy.get("optional_scale_codecs", ())
    for codec in dict.fromkeys(encodings):
        width = int(codec[3]) if codec.endswith("_unsigned_relative_base") else 0
        for base in (-12, -128, 127) if width else (0,):
            raw = torch.arange(256, dtype=torch.int16).to(torch.int8).reshape(16, 16)
            if width:
                values = [min(127, max(-127, base + (code >> width))) for code in range(256)]
                golden = [2.0**exp * (1 + (code % (1 << width)) / (1 << width))
                          for code, exp in enumerate(values)]
                golden = [value if value <= torch.finfo(torch.float32).max else float("inf") for value in golden]
            else:
                golden = [2.0 ** (code - 127) for code in range(255)] + [float("nan")]
            result = torch.tensor(golden, dtype=torch.float32).reshape_as(raw).numpy()
            name = f"scale_{codec.lower()}_base_{base}".replace("-", "neg")
            folder = destination / "pytorch" / name
            folder.mkdir(parents=True)
            torch.export.save(torch.export.export(ScaleBytes(codec, base=base), (raw,)), folder / "program.pt2")
            scale_cases.append((name, folder, (raw,), [result]))
    result = package_cases(design, destination, [*cases, *scale_cases])
    return {"scope": "logical_host_arithmetic", "bundle": "bundle", "formats": names,
            "scale": scale, "checked_scale_decoders": list(dict.fromkeys(encodings)),
            "element_pair_programs": len(cases), "scale_decode_programs": len(scale_cases), **result}


def _packed_probes(design, mapping, signature, destination, *, mxq):
    import numpy as np
    import torch
    from merlin.testgen.quantization import block_reference as operands
    encode_fp8, encode_packed = operands.encode_fp8, operands.encode_packed
    from merlin.testgen.quantization import mxquant as source
    MXQuantSource, REVISION = source.MXQuantSource, source.REVISION
    copy_package, package_digest = source.copy_package, source.package_digest

    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.compiler.quantization.torchao import FloatingTileQuantization
    from merlin.testgen.workload.contraction_tiles import check_exported_product, export_tile_case, shared_rhs_inputs
    from merlin.testgen.workload.pytorch_corpus import package_cases
    from merlin.testgen.workload.tile_references import reference_module, reference_source, register_tile

    m, n, k = signature.mnk
    scale = design.numerics["policy"]["operand_scale"]
    kind = "mxq_mx" + (signature.packed_format or "fp8")
    cpu = reference_module(kind)
    body = reference_recipe(design, mapping)
    authored = []
    with MXQuantSource.read(mxq).activate(destination / "upstream") as package:
        reference = {"kind": kind, "unit": design.name, "lanes": signature.lane_precision,
                     "output_shape": [m, n], "depth": k,
                     "upstream": {"revision": REVISION, "mxq_tree_sha256": package_digest(package)}}
        identity = register_tile(body, reference)
        evaluate = cpu.mx_packed_tile(signature.lane_precision, kind, depth=k, shape=(m, n)) if signature.packed_format else cpu.mx_fp8_tile(signature.lane_precision)
        adapter = FloatingTileQuantization(design, mapping)
        operand_bytes = 0
        exports = {}
        cases = []
        shapes = _logical_shapes(signature)
        for shape in shapes:
            left, right = _padded_operands(signature, shape, [mapping, shape],
                                           pad_reduction=not signature.packed_format)
            if signature.packed_format:
                tensors, _ = encode_packed(signature, scale, left, right)
            else:
                tensors = encode_fp8(signature, scale, left, right)
            words = evaluate(*tensors).view(torch.uint16).numpy()
            name = "mkn_" + "x".join(map(str, shape))
            cases.append(export_tile_case(name, destination / "pytorch" / name, identity, tensors, [words], calls=((0, 1),)))
            rows, depth, columns = shape
            np.savez(destination / "pytorch" / name / "logical-inputs.npz",
                     lhs=left[:rows, :depth].numpy(), rhs=right[:depth, :columns].numpy())
            # Table fitting uses logical K. Only the direct encoder requires already padded inputs.
            args = (_padded_operands(signature, shape, [mapping, shape])
                    if signature.packed_format and adapter.encoding is None else (left, right))
            for actual, expected in zip(adapter.encode(*args), tensors, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                operand_bytes += expected.nbytes
            folder = destination / "authored" / name
            _export_authored(_matmul(), args, adapter.quantizer(), folder)
            exports[name] = check_exported_product(folder / "program.pt2", identity, args, tensors, words)
            # A host codebook fit remains explicit in FX. Its MLIR bundle starts
            # at the checked physical operands. Direct encoders also lower in full.
            if adapter.encoding is None:
                authored.append((name, folder, args, [words]))
        binding = design.software["mappings"][mapping]
        stages = {stage["role"] for stage in binding["stages"]}
        if "rhs" in binding.get("retained_inputs", ()) or (binding["weight_slots"] and "load_weights" in stages):
            left, right = (torch.from_numpy(value) for value in _logical_inputs((m, k, n), [mapping, "shared_rhs"]))
            if signature.packed_format:
                pairs = [encode_packed(signature, scale, activation, right)[0] for activation in (left, left.flip(0))]
            else:
                pairs = [encode_fp8(signature, scale, activation, right) for activation in (left, left.flip(0))]
            a, b, weight = shared_rhs_inputs(pairs)
            goldens = [evaluate(x, weight).view(torch.uint16).numpy() for x in (a, b)]
            cases.append(export_tile_case("shared_rhs", destination / "pytorch/shared_rhs", identity, (a, b, weight),
                                          goldens, calls=((0, 2), (1, 2))))
        result = package_cases(design, destination, cases, tile_recipe=body, cpu_reference=reference,
                               reference_source=reference_source(kind))
        row = {"status": "cpu_iface_checked", "path": mapping, "bundle": f"{mapping}/bundle",
               "logical_shapes_mkn": shapes, "programs": result["programs"],
               "torchao_exports": {"cases": exports, "mlir_input": "logical" if authored else "packed"},
               "operand_check": {"bytes": operand_bytes, "reference": REVISION,
                                 "shapes": len(shapes), "stage": "eager"}}
        if authored:
            copy_package(package, destination / "authored/upstream")
            frontend = package_cases(design, destination / "authored", authored, tile_recipe=body, cpu_reference=reference,
                                     reference_source=reference_source(kind))
            row["torchao"] = {"bundle": f"{mapping}/authored/bundle", **frontend}
    return row


def emit_quantization(design, report, destination, *, calibration_count, repository=None, mxq=None):
    """Run the framework adapters whose arithmetic is declared by the selected design."""
    if calibration_count < 1:
        raise ValueError("calibration count must be positive")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    rows = {}
    signatures = virtual_tile_signatures(design)
    for row in report["functional_mapping_contracts"]:
        name = row["mapping"]
        profile = floating_recipe(design, name)
        if not row.get("logical_tile_mkn"):
            continue
        if profile is not None:
            try:
                rows[name] = _floating_tile(design, name, destination / name)
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                rows[name] = {"status": "refused", "reason": str(error)}
            continue
        signature = signatures.get(name)
        if signature is not None and signature.lane_precision:
            if mxq is None:
                rows[name] = {"status": "requires_pinned_mxquant"}
            else:
                try:
                    rows[name] = _packed_probes(design, name, signature, destination / name, mxq=mxq)
                except (ImportError, OSError, ValueError, RuntimeError) as error:
                    rows[name] = {"status": "refused", "reason": str(error)}
            continue
        if signature is not None and signature.seeded and repository is not None:
            try:
                rows[name] = _seeded_tile_probes(design, name, signature, destination / name, repository)
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                rows[name] = {"status": "refused", "reason": str(error)}
            continue
        arms = _integer_chain(design, name, row, destination / name, calibration_count=calibration_count)
        rows[name] = {"status": "probed" if arms else "requires_executable_numerics",
                      "arms": arms, "path": name if arms else None}
    receipt = {"schema": "merlin.study.quantization.v1", "study_panel_sha256": canonical_sha256(report), "mappings": rows}
    if design.numerics["policy"].get("projection_formats") and mxq is not None:
        formats = capture_mx_formats(design, destination / "torchao", mxq)
        receipt["torchao"] = formats | {"bundle": f"torchao/{formats['bundle']}"}
    write_pretty_json(destination / "quantization.json", receipt)
    return receipt


def configure(parser):
    parser.add_argument("spec", type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--oot", type=Path, help="target compiler supplying an authored quantization provider")
    parser.add_argument("--mxq", type=Path, help="pinned MXQuant reference source")
    parser.add_argument("--calibration-count", type=int, default=4)
    parser.add_argument("--out", required=True, type=Path)


def run(args):
    import json

    from merlin.contracts import load_design

    design = load_design(args.spec)
    panel = json.loads(args.panel.read_text())
    if panel["design_sha256"] != design.sha256:
        raise ValueError("quantization panel describes a different design")
    report = emit_quantization(design, panel, args.out, calibration_count=args.calibration_count,
                               repository=args.oot, mxq=args.mxq)
    return int(any(row["status"] not in {"cpu_iface_checked", "probed"}
                   or any(arm["status"] != "cpu_iface_checked" for arm in row.get("arms", ()))
                   for row in report["mappings"].values()))
