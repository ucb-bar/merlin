"""Capture and replay finite FP8 operands, ordered BF16 contractions and BF16 readouts."""

import json
from pathlib import Path

from merlin.contracts.dialects.tile_runner import run
from merlin.contracts.dialects.virtual import tile_product, virtual_files
from merlin.contracts.numerics.recipes import (
    column_stage,
    floating_recipe,
    ordered_matrix_recipe,
)
from merlin.testgen.workload.products import PRODUCT_FORMS, product_inputs, products
from merlin.verification.design_reference import (
    bf16_column,
    bf16_relu,
    ordered_fp8,
    reference_product_operands,
)


def ordered_inputs(shape, recipe, seed):
    """Draw reproducible logical A[M,K], B[K,N] FP8 operands from the declared normal range."""
    import ml_dtypes
    import numpy as np

    m, k, n = shape
    if m * k + n * k + m * n > 1_000_000 or m * k * n > 1 << 27 or k > 1024:
        raise ValueError(f"matrix {shape} exceeds the storage, arithmetic or unrolled export budget")
    lo, hi = recipe["exponent_range"]
    positive = np.arange(lo << 3, (hi + 1) << 3, dtype=np.uint8)
    domain = np.concatenate((positive, positive | 0x80))
    rng = np.random.default_rng(seed)

    def draw(rows, cols):
        codes = np.resize(rng.permutation(domain), rows * cols)
        rng.shuffle(codes)
        return codes.reshape(rows, cols).view(ml_dtypes.float8_e4m3fn)

    return draw(m, k), draw(k, n)


def capture_shared_rhs(design, mapping, directory, seed, *, quantizer=None):
    """Keep the shared weight in SSA after checking both logical PyTorch products."""
    import numpy as np
    import torch
    from m2m.api import convert
    from m2m.contract_tile import tile

    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.testgen.quantization.authored import capture_tiles

    contract = ordered_matrix_recipe(design, mapping)
    if not contract or not design.software["mappings"][mapping]["transpose_weights"]:
        raise ValueError("shared RHS capture requires ordered FP8 with physical W[N,K]")
    m, n, k = contract["tile_mnk"]
    lhs, rhs = ordered_inputs((2 * m, k, n), contract, seed)
    x, w = lhs.astype(np.float32), rhs.astype(np.float32)
    # Exercise the actual cast, including saturation, ties and flush-to-zero.
    x[0], w[:, 0] = (v[0] for v in _inputs(contract))

    class SharedRHS(torch.nn.Module):
        def forward(self, left, right, weight):
            return left @ weight, right @ weight

    if quantizer is None:
        from merlin.compiler.quantization.torchao import FloatingTileQuantization

        quantizer = FloatingTileQuantization(design, mapping).quantizer()
    args = tuple(torch.from_numpy(v) for v in (x[:m], x[m:], w))
    tiles, results = capture_tiles(design, mapping, directory / "pytorch", SharedRHS(), args, quantizer, count=2)
    expected = []
    for arg, (a, b, raw), output in zip(args[:2], tiles, results, strict=True):
        lhs_bytes, rhs_bytes, words = _golden((arg.numpy(), w.T), contract)
        for observed, wanted in ((a, lhs_bytes), (b, rhs_bytes), (raw, words), (output.view(np.uint16), words)):
            np.testing.assert_array_equal(observed, wanted, strict=True)
        expected.append(torch.from_numpy(words).view(torch.bfloat16))

    recipe = reference_recipe(design, mapping)
    identity = design.name, mapping, design.sha256, recipe["contract_sha256"]

    class Bound(torch.nn.Module):
        def forward(self, left, right, weight):
            return tile(left, weight, *identity), tile(right, weight, *identity)

    inputs = tuple(torch.from_numpy(x.copy()).view(torch.float8_e4m3fn)
                   for x in (tiles[0][0], tiles[1][0], tiles[0][1]))
    export = torch.export.export(Bound(), inputs)
    converted = convert(export, inputs)
    converted.module.verify()
    write_capture(directory, "shared_rhs", converted, expected, recipe=recipe, export=export)


def write_capture(directory, name, converted, outputs, *, recipe=None, export=None):
    """Keep typed arguments and independent CPU results in the standard frontend bundle."""
    from m2m.bundle import validate_bundle, write_manifest, write_program
    from m2m.inspect import census

    from merlin.common.digest import sha256_file, write_pretty_json

    entry = write_program(directory / "programs" / name, mlir_text=converted.mlir_text,
                          arguments=converted.arguments, outputs=outputs)
    if export is not None:
        import torch

        path = directory / "programs" / name / "program.pt2"
        torch.export.save(export, path)
        entry["files"][path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {
        "format": "as_authored", "workload": {"name": name},
        "programs": [{"name": name, "dir": f"programs/{name}", **entry,
                      "census": census(converted.module), "aten_ops": converted.aten_ops,
                      "original_aten_sites": converted.original_aten_sites,
                      "deployed_aten_sites": converted.original_aten_sites}],
    }
    if recipe:
        write_pretty_json(directory / "recipe.json", recipe)
        manifest["quantization"] = {"recipe": {"path": "recipe.json", "schema": recipe["schema"],
                                               "sha256": sha256_file(directory / "recipe.json")}}
    write_manifest(directory, manifest)
    validate_bundle(directory)


def floating_witness(design, mapping, form, shape, seed):
    """Recreate typed inputs, their lossless NPZ storage and the independent application outputs."""
    import ml_dtypes
    import numpy as np

    bf16 = ml_dtypes.bfloat16
    recipe = ordered_matrix_recipe(design, mapping) if len(shape) == 3 else None
    native = recipe is not None and recipe["application_dtype"] == "bf16"
    workload = form.removeprefix("ordered_")
    if workload in (*PRODUCT_FORMS, "batched"):
        def product(a, b):
            result = ordered_fp8(a, b)
            return result.astype(bf16) if native else result

        first = ordered_inputs(shape, recipe, seed)
        second = ordered_inputs(shape, recipe, seed + 1)
        if workload == "batched":
            arrays = tuple(np.stack(pair) for pair in zip(first, second, strict=True))
            stored = tuple(v.view(np.uint8) for v in arrays)
            return arrays, stored, np.stack([product(a, b) for a, b in zip(*stored, strict=True)])
        # Three consumers distinguish a fanout from a rule specialized to pairs.
        pairs = [first, second]
        if workload == "shared_lhs":
            pairs.append(ordered_inputs(shape, recipe, seed + 2))
        arrays = product_inputs(workload, len(pairs), first, lambda i, side: pairs[i][side])
        stored = tuple(v.view(np.uint8) for v in arrays)
        goldens = tuple(product(a, b) for a, b in reference_product_operands(workload, stored))
        return arrays, stored, goldens
    stages = form.split("_")[1:]
    column = column_stage(stages)
    if column:
        # Include cancellation, signed zero, subnormals and a binary32 tie below one.
        values = [.5, .25, 3/512, -3/512, -1., -0., -2**-133, -2**-26, 1/256, -2., 1/128]
        if column == "scale":
            # AT4_bf16_scale (e7df771e8), extended with both ties, underflow and signed zero.
            values = [129/256, 131/256, 0., -1., .5, .5, -0., 1.]
        bias = np.resize(np.array(values, dtype=bf16), shape[-1])
    if len(shape) == 2:
        if min(shape) < 1 or shape[0] * shape[1] > 1_000_000:
            raise ValueError(f"invalid or oversized BF16 tile {shape}")
        # Both zeros and both signs of the smallest subnormal, normal, one and largest finite value.
        positive = np.array([0, 1, 0x0080, 0x3f80, 0x7f7f], np.uint16)
        words = np.resize(np.column_stack((positive, positive | 0x8000)), shape)
        np.random.default_rng(seed).shuffle(words.reshape(-1))
        result = words.view(bf16)
        if column:
            boundary = [1., -1., 1., -1., 1., -0., 2**-126, 1.]
            if column == "scale":
                boundary = [1.5, 1.5, -1., -0., 2**-133, 3 * 2**-133, 1., -1.]
            result[0, :len(boundary)] = boundary[:shape[1]]
        arrays, stored = (result,), (words,)
    else:
        a, b = ordered_inputs(shape, recipe, seed)
        lhs, rhs = a.view(np.uint8), b.view(np.uint8)
        multi = shape[1] > recipe["tile_mnk"][2]
        if column:
            # Column 0 cancels across panels, column 1 detects ReLU before bias,
            # and column 2 distinguishes truncation from nearest-even rounding.
            a[0] = 0
            a[0, 0] = 1
            b[0, :3] = [-1, -1, 1][:shape[2]]
            if multi:
                a[0, -1] = 1
                b[-1, :3] = [1, 0, 0][:shape[2]]
            tn = recipe["tile_mnk"][1]
            if column == "bias" and shape[2] > tn:
                # A zero dot exposes the second tile's bias even after BF16 narrowing and ReLU.
                b[:, tn] = 0
                bias[tn] = 1
        elif "relu" in stages and multi:
            smallest_normal = recipe["exponent_range"][0] << 3
            lhs[0] = 0
            lhs[0, 0], lhs[0, -1] = smallest_normal | 0x80, smallest_normal
            rhs[[0, -1], 0] = smallest_normal
        arrays, stored = (a, b), (lhs, rhs)
        result = ordered_fp8(lhs, rhs)

    if column:
        result = bf16_column(result, bias, column)
        arrays += (bias,)
        stored += (bias.view(np.uint16),)
    if workload == "fanout":
        if native:
            return arrays, stored, (result.astype(bf16), bf16_relu(result).astype(bf16))
        return arrays, stored, (result, bf16_relu(result), result.astype(bf16))
    result = bf16_relu(result) if "relu" in stages else result
    return arrays, stored, result.astype(bf16) if native else result


def bias_planes(bias, rows, columns_per_register):
    """Expand the logical column operand into row-major register planes."""
    import numpy as np

    if bias.ndim != 1 or bias.dtype != np.uint16 or columns_per_register < 1 or len(bias) % columns_per_register:
        raise ValueError("bias must be a BF16 word vector spanning complete register rows")
    return np.repeat(bias.reshape(-1, 1, columns_per_register), rows, axis=1)


def add_planes(tile, bias, columns):
    """Replay the high-half sum used by existing column-bias capsules."""
    return column_planes(tile, bias, columns, "bias")


def column_planes(tile, operand, columns, stage):
    """Execute a BF16 column operation on the physical register planes."""
    import ml_dtypes
    import numpy as np

    if tile.ndim != 2 or tile.dtype != np.uint16 or operand.shape != (tile.shape[1],):
        raise ValueError("column operand register group does not match the product")
    rhs = bias_planes(operand, len(tile), columns)
    lhs = tile.reshape(len(tile), -1, columns).transpose(1, 0, 2)
    a, b = [(words.astype(np.uint32) << 16).view(np.float32) for words in (lhs, rhs)]
    if stage == "scale":
        high = (a * b).astype(ml_dtypes.bfloat16).view(np.uint16)
    elif stage in ("bias", "subtract"):
        total = a + b if stage == "bias" else a - b
        high = (total.view(np.uint32) >> 16).astype(np.uint16)
    else:
        raise ValueError(f"unsupported BF16 column operation {stage}")
    return high.transpose(1, 0, 2).reshape(tile.shape)


def tiled_product(plan, block, lhs, rhs, bias=None, *, dispatch=None):
    """Replay a discovered output block on the virtual tiles and return logical FP32 words."""
    import numpy as np

    m, n, k = plan["logical_mnk"]
    tm, tn, tk = plan["tile_mnk"]
    if dispatch not in plan.get("dispatches", [None]):
        raise ValueError(f"dispatch {dispatch!r} is unavailable for the discovered product")
    if list(block) not in plan["blocks"]:
        raise ValueError(f"output block {block} is outside the discovered storage and accumulator limits")
    if lhs.shape != (m, k) or rhs.shape != (k, n) or lhs.dtype != np.uint8 or rhs.dtype != np.uint8:
        raise ValueError("expected logical FP8 bytes matching the discovered matrix")
    column = column_stage(plan.get("epilogue", "").split("_"))
    if (bias is not None) != (f"{column}_argument" in plan) or (bias is not None and bias.shape != (n,)):
        raise ValueError("expected the discovered column bias")
    bm, bn = block
    a = np.pad(lhs, ((0, -m % tm), (0, -k % tk)))
    w = np.pad(rhs.T, ((0, -n % tn), (0, -k % tk)))
    if bias is not None:
        bias = np.pad(bias, (0, -n % tn))
    out = np.empty((len(a), len(w)), dtype="<u2")
    for row in range(0, len(a), bm * tm):
        for col in range(0, len(w), bn * tn):
            live = {}
            for depth in range(0, a.shape[1], tk):
                for i in range(row, min(row + bm * tm, len(a)), tm):
                    for j in range(col, min(col + bn * tn, len(w)), tn):
                        live[i, j] = tile_product(a[i:i+tm, depth:depth+tk].tobytes(),
                                                  w[j:j+tn, depth:depth+tk].tobytes(),
                                                  tm, tn, tk, True, previous=live.get((i, j)))
            for (i, j), data in live.items():
                tile = np.frombuffer(data, "<u2").reshape(tm, tn)
                if tile[m-i:, :].any() or tile[:, n-j:].any():
                    raise ValueError("padded output lanes must be positive zero")
                destination = out[i:i+tm, j:j+tn]
                if dispatch in ("separate", "materialize_product"):
                    destination[:] = tile
                    tile = destination
                if bias is not None:
                    tile = column_planes(tile, bias[j:j+tn], plan["columns_per_register"], column)
                    if "activation_op" in plan and dispatch in ("separate", "materialize_bias"):
                        destination[:] = tile
                        tile = destination
                if "activation_op" in plan:
                    tile = np.where(tile >= 0x8000, 0, tile)
                destination[:] = tile
    return (out[:m, :n].astype(np.uint32) << 16).view(np.float32)


def _model(recipe, *, raw=False, stages=(), logical=False):
    """Capture the ordered product with raw application inputs or the TorchAO tile adapter."""
    import torch

    from merlin.compiler.quantization.torchao import ordered_product, pack_finite_fp8

    column = column_stage(stages)
    workload = "_".join(stages)
    native = recipe is not None and recipe.get("application_dtype") == "bf16"

    class OrderedProduct(torch.nn.Module):
        def logical_product(self, lhs, rhs):
            acc = ordered_product(lhs, rhs.transpose(0, 1))
            return acc if native else acc.float()

        def forward(self, lhs, rhs=None, bias=None, *extra):
            if raw:
                if workload in PRODUCT_FORMS:
                    return products(self.logical_product, workload, (lhs, rhs, bias, *extra))
                if workload == "batched":
                    return torch.stack([self.logical_product(lhs[i], rhs[i]) for i in range(lhs.shape[0])])
                # MLSys capsule_source.py (e7df771e8), specialized to ordered
                # accumulation and the declared binary32 to BF16 readout.
                if recipe is None:
                    value, bias = lhs, rhs
                else:
                    value = lhs @ rhs if logical else ordered_product(lhs, rhs.T)
                if workload == "fanout":
                    if native:
                        return value, value.relu()
                    return value.float(), value.relu().float(), value
                if column:
                    # The logical matmul is FP32 before the authored rewrite and
                    # BF16 afterward. The FP32 column promotes either result.
                    value = value if logical else value.float()
                if column == "scale":
                    value = (value * bias.float()).to(torch.bfloat16)
                elif column:
                    total = value + bias.float() if column == "bias" else value - bias.float()
                    value = (total.view(torch.int32) & -65536).view(torch.float32).to(torch.bfloat16)
                if "relu" in stages:
                    value = value.relu()
                    if recipe is None:
                        value = value + 0.  # Torch preserves -0 on arbitrary BF16 inputs.
                return value if native or (logical and not stages) else value.float()
            a, b = pack_finite_fp8(lhs, recipe), pack_finite_fp8(rhs, recipe)
            return a, b, ordered_product(a, b if recipe["transpose_weights"] else b.T)

    return OrderedProduct()


def view_dtype(operands, meta, node_name):
    """model2MLIR decomposition for the equal-width views used by the BF16 readout."""
    from m2m.ir.decompositions import _pointwise
    from xdsl.dialects import arith

    def bitcast(args, dtype):
        if {str(args[0].type), str(dtype)} != {"f32", "i32"}:
            raise ValueError(f"{node_name}: expected a binary32 word view")
        op = arith.BitcastOp(args[0], dtype)
        return [op], op.result

    return _pointwise(operands, meta, bitcast, family="bitcast")


def _inputs(recipe):
    import numpy as np

    m, n, k = recipe["tile_mnk"]
    threshold = np.float32(recipe["flush_below"])
    lo, hi = np.nextafter(threshold, np.float32(0)), np.nextafter(threshold, np.float32(1))
    values = np.array([0., -0., lo, threshold, hi, -lo, -threshold, -hi,
                       1.0625, -1.1875, 16., -16., 300., -320., .125, .5, -.25], np.float32)
    rng = np.random.default_rng(11)
    def operand(shape):
        data = rng.choice(values, size=shape)
        data.flat[:min(data.size, len(values))] = values[:data.size]
        return data

    lhs = operand((m, k))
    rhs = operand((n, k) if recipe["transpose_weights"] else (k, n))
    # Reserve two outputs for an order-sensitive BF16 tie while retaining the
    # conversion probes at the start of each operand. 256 + 1 rounds to 256.
    if m > 1 and n > 2 and k >= 3:
        weights = rhs if recipe["transpose_weights"] else rhs.T
        lhs[-1] = 0
        lhs[-1, :3] = 16
        weights[-2:, :3] = [[16, 1 / 16, -16], [16, -16, 1 / 16]]
    return lhs, rhs


def _quantized_bytes(array, recipe):
    """Independent E4M3 conversion then device subnormal flush, including signed zeros."""
    import ml_dtypes
    import numpy as np

    value = np.clip(array, -recipe["max_magnitude"], recipe["max_magnitude"]).astype(ml_dtypes.float8_e4m3fn)
    bits = value.view(np.uint8)
    return np.where(bits & 0x78 == 0, bits & 0x80, bits).astype(np.uint8)


def _golden(inputs, recipe):
    a, b = (_quantized_bytes(value, recipe) for value in inputs)
    result = ordered_fp8(a, b.T if recipe["transpose_weights"] else b)
    return a, b, (result.view("uint32") >> 16).astype("uint16")


def replay(directory):
    """Compare framework, executed frontend IR and generated virtual tile against stored bytes."""
    import numpy as np
    import torch

    from merlin.verification.reference import evaluate, parse

    directory = Path(directory)
    recipe = json.loads((directory / "recipe.json").read_text())
    with np.load(directory / "tensors.npz", allow_pickle=False) as data:
        inputs = [data["lhs"], data["rhs"]]
        if not all(np.isfinite(x).all() for x in inputs):
            raise ValueError("raw finite operand profile requires finite f32 input")
        expected = [data["lhs_fp8"], data["rhs_fp8"], data["result_bf16"]]
    eager = torch.export.load(directory / "program.pt2").module()(*(torch.from_numpy(x) for x in inputs))
    actual = evaluate(parse((directory / "program.mlir").read_text()), inputs)
    for i, dtype in enumerate((np.uint8, np.uint8, np.uint16)):
        framework_bits = eager[i].contiguous().view(torch.uint8 if i < 2 else torch.uint16).numpy()
        np.testing.assert_array_equal(framework_bits, expected[i], strict=True)
        np.testing.assert_array_equal(actual[i].view(dtype), expected[i], strict=True)
    for reference, bits in zip(_golden(inputs, recipe), expected, strict=True):
        np.testing.assert_array_equal(reference, bits, strict=True)
    mapping = recipe["mapping"]
    output = run(directory, directory / "tests/tile" / f"{mapping}.mlir", mapping,
                 expected[0].tobytes(), expected[1].tobytes())
    if output != expected[2].astype("<u2").tobytes():
        raise AssertionError("virtual tile bytes differ from the ordered framework result")
    return {"checked_operand_bytes": expected[0].size + expected[1].size, "checked_result_words": expected[2].size,
            "torchao": "executed", "model2mlir": "interpreted", "virtual_tile": "executed",
            "machine_execution": "unmeasured", "full_model_quality": "unmeasured"}


def verify_frontend_roundtrip(directory):
    """Regenerate the recorded source SSA from the serialized export and captured inputs."""
    import numpy as np
    import torch
    from m2m import convert

    directory = Path(directory)
    with np.load(directory / "tensors.npz", allow_pickle=False) as data:
        args = tuple(torch.from_numpy(data[name]) for name in ("lhs", "rhs"))
    compiled = convert(torch.export.load(directory / "program.pt2"), args)
    compiled.module.verify()
    if compiled.mlir_text != (directory / "program.mlir").read_text():
        raise AssertionError("model2MLIR output differs from the capsule's recorded source SSA")


def capture(design, mapping, directory, *, logical_inputs=None):
    """Produce a real TorchAO export and a closed model2MLIR program for one design tile."""
    import numpy as np
    import torch
    from m2m import convert

    directory = Path(directory)
    recipe = floating_recipe(design, mapping)
    if recipe is None:
        raise ValueError("mapping has no supported finite FP8 to ordered BF16 profile")
    if logical_inputs is None:
        inputs = _inputs(recipe)
    else:
        m, n, k = recipe["tile_mnk"]
        lhs, rhs = (np.asarray(value) for value in logical_inputs)
        for value, shape in ((lhs, (m, k)), (rhs, (k, n))):
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"expected finite logical float32 operand of shape {shape}")
        inputs = (np.ascontiguousarray(lhs), np.ascontiguousarray(rhs.T if recipe["transpose_weights"] else rhs))
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.mkdir(parents=True, exist_ok=True)
    recipe.update(mapping=mapping, design_sha256=design.sha256)
    model = _model(recipe)
    args = tuple(torch.from_numpy(v) for v in inputs)
    module = torch.export.export(model, args)
    converted = convert(module, args)
    converted.module.verify()
    if any(op.name == "func.call" for op in converted.module.walk()):
        raise ValueError("model2MLIR emitted an opaque call in the FP8 program")
    torch.export.save(module, directory / "program.pt2")
    (directory / "program.mlir").write_text(converted.mlir_text)
    (directory / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    a, w, out = _golden(inputs, recipe)
    np.savez(directory / "tensors.npz", lhs=inputs[0], rhs=inputs[1], lhs_fp8=a, rhs_fp8=w, result_bf16=out)
    generated = virtual_files(design)
    for name in ("dialect/tile/tile.py", f"tests/tile/{mapping}.mlir"):
        dest = directory / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(generated[name])
    report = replay(directory)
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (directory / "test_replay.py").write_text(
        "from pathlib import Path\nfrom merlin.testgen.float_quant import replay, verify_frontend_roundtrip\n\n\n"
        "def test_quantized_tile():\n    replay(Path(__file__).parent)\n\n\n"
        "def test_frontend_roundtrip():\n    verify_frontend_roundtrip(Path(__file__).parent)\n")
    return report
