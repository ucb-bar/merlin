"""Capture and replay finite FP8 operands, ordered BF16 contractions and BF16 readouts."""

import json
from pathlib import Path

from merlin.contracts.numerics.recipes import floating_recipe, ordered_matrix_recipe
from merlin.contracts.dialects.tile_runner import run
from merlin.contracts.dialects.virtual import tile_product, virtual_files
from merlin.verification.design_reference import bf16_relu, ordered_fp8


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


def floating_witness(design, mapping, form, shape, seed):
    """Recreate typed inputs, their lossless NPZ storage and the independent FP32 readout."""
    import ml_dtypes
    import numpy as np

    if form == "bf16_relu":
        if len(shape) != 2 or min(shape) < 1 or shape[0] * shape[1] > 1_000_000:
            raise ValueError(f"invalid or oversized BF16 tile {shape}")
        # Both zeros and both signs of the smallest subnormal, normal, one and largest finite value.
        positive = np.array([0, 1, 0x0080, 0x3f80, 0x7f7f], np.uint16)
        words = np.resize(np.column_stack((positive, positive | 0x8000)), shape)
        np.random.default_rng(seed).shuffle(words.reshape(-1))
        source = words.view(ml_dtypes.bfloat16)
        return (source,), (words,), bf16_relu(source)

    recipe = ordered_matrix_recipe(design, mapping)
    a, b = ordered_inputs(shape, recipe, seed)
    lhs, rhs = a.view(np.uint8), b.view(np.uint8)
    if form == "ordered_relu" and shape[1] > recipe["tile_mnk"][2]:
        # Output [0,0] cancels exactly. Rectifying the first panel loses the negative term.
        smallest_normal = recipe["exponent_range"][0] << 3
        lhs[0] = 0
        lhs[0, 0], lhs[0, -1] = smallest_normal | 0x80, smallest_normal
        rhs[[0, -1], 0] = smallest_normal
    result = ordered_fp8(lhs, rhs)
    return (a, b), (lhs, rhs), bf16_relu(result) if form == "ordered_relu" else result


def tiled_product(plan, block, lhs, rhs, *, dispatch=None):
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
    bm, bn = block
    a = np.pad(lhs, ((0, -m % tm), (0, -k % tk)))
    w = np.pad(rhs.T, ((0, -n % tn), (0, -k % tk)))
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
                out[i:i+tm, j:j+tn] = np.where(tile >= 0x8000, 0, tile) if dispatch == "fused" else tile
    if dispatch == "separate":
        out[out >= 0x8000] = 0
    if out[m:, :].any() or out[:, n:].any():
        raise ValueError("padded output lanes must be positive zero")
    return (out[:m, :n].astype(np.uint32) << 16).view(np.float32)


def _model(recipe, *, raw=False, relu=False):
    """Capture the ordered product with raw application inputs or the TorchAO tile adapter."""
    import torch

    class OrderedProduct(torch.nn.Module):
        def quantize(self, value):
            from torchao.float8.float8_utils import to_fp8_saturated

            finite = value.clamp(-recipe["max_magnitude"], recipe["max_magnitude"])
            # The halfway value rounds to the even, smallest normal E4M3 significand.
            normal_or_zero = torch.where(finite.abs() < recipe["flush_below"], finite * 0., finite)
            return to_fp8_saturated(normal_or_zero, torch.float8_e4m3fn)

        def product(self, a, b):
            x, w = a.float(), b.float()
            acc = torch.zeros((x.shape[0], w.shape[0]), dtype=torch.bfloat16)
            for i in range(x.shape[1]):
                # A pair of four-significand-bit E4M3 operands has an exact BF16 product.
                product = x[:, i:i+1] * w[:, i:i+1].transpose(0, 1)
                acc = (acc.float() + product).to(torch.bfloat16)
            return acc

        def forward(self, lhs, rhs):
            if raw:
                product = self.product(lhs, rhs.T)
                return (product.relu() if relu else product).float()
            a, b = self.quantize(lhs), self.quantize(rhs)
            return a, b, self.product(a, b if recipe["transpose_weights"] else b.T)

    return OrderedProduct()


def relu_model():
    """Capture a sign-clearing BF16 lane. Torch ReLU alone retains negative zero."""
    import torch

    class Relu(torch.nn.Module):
        def forward(self, value):
            return (value.relu() + 0.).float()

    return Relu()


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
