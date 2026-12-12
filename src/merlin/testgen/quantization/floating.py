"""Capture and replay the finite FP8 operand quantizer and ordered BF16 contraction."""

import json
from pathlib import Path

from merlin.common.digest import write_pretty_json
from merlin.contracts.dialects.tile_runner import run
from merlin.contracts.dialects.virtual import virtual_files
from merlin.contracts.numerics.recipes import floating_recipe
from merlin.testgen.capture import capture_program, reimport_program


def capsule_recipe(design, mapping, *, transposed=False):
    """Bind the supported numerical recipe to its originating design and mapping."""
    recipe = floating_recipe(design, mapping)
    if not recipe or (transposed and not recipe["transpose_weights"]):
        raise ValueError(f"{mapping}: incompatible finite FP8/BF16 tile or weight layout")
    return dict(recipe, mapping=mapping, design_sha256=design.sha256)


def record_projection(design, module, folder, mapping, section):
    """Freeze discovery for a captured projection and return its unique matching plan."""
    from merlin.compiler.discovery import discover
    from merlin.compiler.discovery.finite_projection import returned_projection

    report = discover(design, module)
    projection = returned_projection(report, mapping)
    if projection is None or projection[0] != section:
        raise ValueError(f"{mapping}: expected a complete projection in {section}")
    write_pretty_json(folder / "candidates.json", report)
    return projection[1]


def require_operand(array, shape, name):
    """Validate the original tensor before quantization can mask invalid values."""
    import numpy as np

    if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected a finite logical float32 operand of shape {shape}")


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
        # Do not overwrite every seeded sample on small tiles with a fixed prefix.
        if data.size > len(values):
            data.flat[:len(values)] = values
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


def replay_bf16(directory, inputs, expected):
    """Reimport a frozen projection and check its complete BF16 output."""
    import torch

    args = tuple(torch.from_numpy(v) for v in inputs)
    exported, module = reimport_program(directory, args)
    check_bf16_result(exported, module, inputs, expected)


def write_tile_inputs(path, inputs, recipe):
    """Write physical operands and the ordered product from the independent references."""
    import numpy as np

    from merlin.verification.ordered_fp8 import ordered_bf16_words

    lhs, rhs = (_quantized_bytes(value, recipe) for value in inputs)
    words = ordered_bf16_words(lhs, rhs if recipe["transpose_weights"] else rhs.T)
    np.savez(path, lhs=inputs[0], rhs=inputs[1], lhs_fp8=lhs, rhs_fp8=rhs, result_bf16=words)
    return words


def read_tile_inputs(path: Path, recipe: dict):
    """Verify saved FP8 carriers and BF16 output against independent references before execution."""
    import numpy as np

    from merlin.verification.numerical import require_exact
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
            require_operand(value, encoded.shape, path.name)
            require_exact(encoded, _quantized_bytes(value, recipe),
                          f"{path.name}: saved FP8 bytes differ from the original input")
    expected = ordered_bf16_words(a, w if recipe["transpose_weights"] else w.T)
    require_exact(result, expected, f"{path.name}: saved BF16 output differs from the independent ordered product")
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

    directory = Path(directory)
    with np.load(directory / "tensors.npz", allow_pickle=False) as data:
        args = tuple(torch.from_numpy(data[name]) for name in ("lhs", "rhs"))
    reimport_program(directory, args)


def capture(design, mapping, directory, *, logical_inputs=None, seed=11):
    """Produce a real TorchAO export and a closed model2MLIR program for one design tile."""
    import numpy as np
    import torch

    directory = Path(directory)
    recipe = capsule_recipe(design, mapping)
    if logical_inputs is None:
        inputs = _inputs(recipe, seed)
    else:
        m, n, k = recipe["tile_mnk"]
        lhs, rhs = (np.asarray(value) for value in logical_inputs)
        for value, shape in ((lhs, (m, k)), (rhs, (k, n))):
            require_operand(value, shape, mapping)
        inputs = (np.ascontiguousarray(lhs), np.ascontiguousarray(rhs.T if recipe["transpose_weights"] else rhs))
    args = tuple(torch.from_numpy(v) for v in inputs)
    with capture_program(directory, _model(recipe), args, allow_empty=True) as (folder, _, _):
        write_pretty_json(folder / "recipe.json", recipe)
        write_tile_inputs(folder / "tensors.npz", inputs, recipe)
        generated = virtual_files(design)
        for name in ("dialect/tile/tile.py", f"tests/tile/{mapping}.mlir"):
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(generated[name])
        report = replay(folder)
        write_pretty_json(folder / "report.json", report)
        (folder / "test_replay.py").write_text(
            "from pathlib import Path\nfrom merlin.testgen.float_quant import replay, verify_frontend_roundtrip\n\n\n"
            "def test_quantized_tile():\n    replay(Path(__file__).parent)\n\n\n"
            "def test_frontend_roundtrip():\n    verify_frontend_roundtrip(Path(__file__).parent)\n")
        return report
