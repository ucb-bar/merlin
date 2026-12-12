"""Capture and replay the finite FP8 operand quantizer and ordered BF16 contraction."""

import json
from pathlib import Path

from merlin.contracts.numerics.recipes import floating_recipe
from merlin.contracts.dialects.tile_runner import run
from merlin.contracts.dialects.virtual import virtual_files


def _model(recipe):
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
            if not recipe["transpose_weights"]:
                w = w.transpose(0, 1)
            m, k = x.shape
            n = w.shape[0]
            acc = torch.zeros((m, n), dtype=torch.bfloat16)
            for i in range(k):
                # A pair of four-significand-bit E4M3 operands has an exact BF16 product.
                product = x[:, i:i+1] * w[:, i:i+1].transpose(0, 1)
                acc = (acc.float() + product).to(torch.bfloat16)
            return acc

        def forward(self, lhs, rhs):
            a, b = self.quantize(lhs), self.quantize(rhs)
            return a, b, self.product(a, b)

    return OrderedProduct()


def _inputs(recipe, seed=11, *, mnk=None):
    import numpy as np

    m, n, k = recipe["tile_mnk"] if mnk is None else mnk
    threshold = np.float32(recipe["flush_below"])
    lo, hi = np.nextafter(threshold, np.float32(0)), np.nextafter(threshold, np.float32(1))
    values = np.array([0., -0., lo, threshold, hi, -lo, -threshold, -hi,
                       1.0625, -1.1875, 16., -16., 300., -320., .125, .5, -.25], np.float32)
    rng = np.random.default_rng(seed)
    def operand(shape):
        data = rng.choice(values, size=shape)
        data.flat[:min(data.size, len(values))] = values[:data.size]
        return data

    return operand((m, k)), operand((n, k) if recipe["transpose_weights"] else (k, n))


def _quantized_bytes(array, recipe):
    """Independent E4M3 conversion then device subnormal flush, including signed zeros."""
    import ml_dtypes
    import numpy as np

    value = np.clip(array, -recipe["max_magnitude"], recipe["max_magnitude"]).astype(ml_dtypes.float8_e4m3fn)
    bits = value.view(np.uint8)
    return np.where(bits & 0x78 == 0, bits & 0x80, bits).astype(np.uint8)


def check_bf16_result(exported, module, inputs, expected):
    """Verify one BF16 output from both the PyTorch export and its imported MLIR."""
    import numpy as np
    import torch

    from merlin.verification.reference import evaluate

    args = tuple(torch.from_numpy(array) for array in inputs)
    framework = exported.module()(*args).view(torch.uint16).numpy()
    (interpreted,) = evaluate(module, inputs)
    np.testing.assert_array_equal(framework, expected, strict=True)
    np.testing.assert_array_equal(interpreted.view(np.uint16), expected, strict=True)


def read_tile_inputs(path: Path, recipe: dict):
    """Verify saved FP8 carriers and BF16 output against independent references before execution."""
    import numpy as np

    from merlin.verification.ordered_fp8 import ordered_bf16_words

    m, n, k = recipe["tile_mnk"]
    rhs_shape = (n, k) if recipe["transpose_weights"] else (k, n)
    with np.load(path, allow_pickle=False) as data:
        a, w, result = (data[name] for name in ("lhs_fp8", "rhs_fp8", "result_bf16"))
        inputs = [data[name] for name in ("lhs", "rhs") if name in data]
    for value, shape, dtype in ((a, (m, k), np.uint8), (w, rhs_shape, np.uint8), (result, (m, n), np.uint16)):
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f"{path.name}: saved tensor differs from the declared tile signature")
    if inputs:
        if len(inputs) != 2:
            raise ValueError(f"{path.name}: expected both original f32 operands")
        for value, encoded in zip(inputs, (a, w), strict=True):
            if value.shape != encoded.shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"{path.name}: expected a matching finite f32 operand")
            if not np.array_equal(_quantized_bytes(value, recipe), encoded):
                raise ValueError(f"{path.name}: saved FP8 bytes differ from the original input")
    if not np.array_equal(ordered_bf16_words(a, w if recipe["transpose_weights"] else w.T), result):
        raise ValueError(f"{path.name}: saved BF16 output differs from the independent ordered product")
    return inputs, (a, w, result)


def replay(directory, *, tensor_file="tensors.npz"):
    """Compare framework, executed frontend IR and generated virtual tile against stored bytes."""
    import numpy as np
    import torch

    from merlin.verification.reference import evaluate, parse

    directory = Path(directory)
    recipe = json.loads((directory / "recipe.json").read_text())
    inputs, expected = read_tile_inputs(directory / tensor_file, recipe)
    if not inputs:
        raise ValueError("framework replay requires original f32 operands")
    eager = torch.export.load(directory / "program.pt2").module()(*(torch.from_numpy(x) for x in inputs))
    actual = evaluate(parse((directory / "program.mlir").read_text()), inputs)
    for i, dtype in enumerate((np.uint8, np.uint8, np.uint16)):
        framework_bits = eager[i].contiguous().view(torch.uint8 if i < 2 else torch.uint16).numpy()
        np.testing.assert_array_equal(framework_bits, expected[i], strict=True)
        np.testing.assert_array_equal(actual[i].view(dtype), expected[i], strict=True)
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


def capture(design, mapping, directory, *, logical_inputs=None, seed=11):
    """Produce a real TorchAO export and a closed model2MLIR program for one design tile."""
    import numpy as np
    import torch
    from m2m import convert

    from merlin.verification.ordered_fp8 import ordered_bf16_words

    directory = Path(directory)
    recipe = floating_recipe(design, mapping)
    if recipe is None:
        raise ValueError("mapping has no supported finite FP8 to ordered BF16 profile")
    if logical_inputs is None:
        inputs = _inputs(recipe, seed)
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
    lhs, rhs = (_quantized_bytes(value, recipe) for value in inputs)
    words = ordered_bf16_words(lhs, rhs if recipe["transpose_weights"] else rhs.T)
    np.savez(directory / "tensors.npz", lhs=inputs[0], rhs=inputs[1], lhs_fp8=lhs,
             rhs_fp8=rhs, result_bf16=words)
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
