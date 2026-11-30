"""The model families of the probe: their shapes, their programs, and an independent oracle for each.

Each family's program is evaluated by Merlin's reference and compared with a numpy
implementation of what the family means (a quantized convolution, a residual add, a pool,
a classifier, a bottleneck block), written here from the layer definitions rather than
from the program text, so a generator that wrote the wrong program fails.
"""

import math
import random

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.oot.grading import families, run
from merlin.oot.grading.probe import PROGRAMS, draw
from merlin.oot.repository.manifest import _accepts
from merlin.verification import reference

F32 = np.float32


def test_the_recorded_distribution_is_resnet50s():
    table = families.RESNET50
    assert sum(table["conv"].values()) == 53  # 53 convolutions; the classifier is the 54th contraction
    assert sum(table["shortcut"].values()) == 16  # 16 bottleneck blocks, 4 of them with a projection
    assert table["shortcut"][("identity", 1)] == 12


@pytest.mark.parametrize("kind", sorted(families.FAMILIES))
def test_draws_are_seeded_bounded_and_generic(kind):
    first, again = draw(8, 5, kinds=(kind,), max_dim=16), draw(8, 5, kinds=(kind,), max_dim=16)
    assert [p.describe() for p in first] == [p.describe() for p in again]
    assert len({p.name for p in first}) == len(first) and all(p.family == kind for p in first)
    for program in first:
        assert program.text.startswith('"builtin.module"')  # generic form, as prepare hands a model over
        module = ir.parse(program.text)
        for op in module.walk():
            if op.name == "linalg.generic" and ir.integer_contraction(op):
                (m, k), n = op.operands[0].type.get_shape(), op.operands[1].type.get_shape()[1]
                assert m <= 16 and n <= 16 and k <= 49  # one input channel per tap at most when k * k > 16


@pytest.mark.parametrize(("kind", "key", "support"), [
    ("conv", lambda s: (s["kernel"], s["stride"]), set(families.RESNET50["conv"])),
    ("residual", lambda s: (s["shortcut"], s.get("stride", 1)), set(families.RESNET50["shortcut"])),
    ("block", lambda s: (s["shortcut"], s["stride"]), set(families.RESNET50["shortcut"])),
    ("pool", lambda s: s["pool"], set(families.RESNET50["pool"])),
])  # fmt: skip
def test_every_pattern_of_the_model_is_drawn(kind, key, support):
    rng = random.Random(0)
    seen = {key(families.FAMILIES[kind].draw(rng, 16)) for _ in range(200)}
    assert seen == support


def test_the_families_are_program_classes_a_manifest_accepts():
    assert set(families.FAMILIES) <= set(PROGRAMS)
    assert _accepts(["matmul", "residual", "block"], "test") == ("matmul", "residual", "block")
    mixed = draw(6, 1, kinds=("matmul", "residual", "pool"), max_dim=8)
    assert [p.family for p in mixed] == ["matmul", "residual", "pool"] * 2


# ---- the independent oracle ------------------------------------------------------------------------


def _quantize(x):
    """quantize_per_tensor at 1/QUANT: times the reciprocal, round half to even, clamp, int8."""
    recip = F32(1) / F32(1 / families.QUANT)
    return np.clip(np.rint(x.astype(F32) * recip), -128, 127).astype(np.int8)


def _conv(x, w, scale, bias, stride, act_scale):
    """int8 NCHW convolution with padding k // 2, dequantized (activation scale, per-channel scale), plus bias."""
    f, _, k, _ = w.shape
    pad = k // 2
    xp = np.pad(x.astype(np.int64), ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho, wo = (xp.shape[2] - k) // stride + 1, (xp.shape[3] - k) // stride + 1
    acc = np.zeros((f, ho, wo), np.int64)
    for i in range(k):
        for j in range(k):
            tap = xp[0, :, i : i + stride * ho : stride, j : j + stride * wo : stride]
            acc += np.einsum("chw,fc->fhw", tap, w[:, :, i, j].astype(np.int64))
    real = acc.astype(np.int32).astype(F32) * F32(act_scale) * scale[:, None, None].astype(F32)
    return (real + bias[:, None, None])[None].astype(F32)


def _relu(x):
    return np.where(x < 0, F32(0), x).astype(F32)


def _evaluate(program):
    params = run.signature(program.text)
    inputs = run.inputs_for(params, 3, 0)
    return inputs, reference.evaluate(reference.parse(program.text), inputs)


def _act(rms, k):
    return F32(families._act_scale(rms, k))


@pytest.mark.parametrize("seed", range(6))
def test_conv_is_a_quantized_convolution(seed):
    (program,) = draw(1, seed, kinds=("conv",), max_dim=24)
    s = program.shape
    (x, w, scale, bias), (out,) = _evaluate(program)
    act = _act(families.UNIFORM_RMS, s["kernel"] ** 2 * s["c"])
    want = _quantize(_relu(_conv(x, w, scale, bias, s["stride"], act)))
    assert out.dtype == np.int8 and np.array_equal(out, want)


@pytest.mark.parametrize("seed", range(6))
def test_residual_adds_the_shortcut_before_relu(seed):
    (program,) = draw(1, seed, kinds=("residual",), max_dim=24)
    s = program.shape
    inputs, (total, q) = _evaluate(program)
    x, w, scale, bias = inputs[:4]
    main = _conv(x, w, scale, bias, 1, _act(families.UNIFORM_RMS, s["cm"]))
    if s["shortcut"] == "identity":
        skip = inputs[4]
    else:
        bx, pw, ps, pb = inputs[4:]
        skip = _conv(bx, pw, ps, pb, s["stride"], _act(families.UNIFORM_RMS, s["cin"]))
    want = _relu(main + skip)
    assert total.dtype == np.float32 and np.array_equal(total, want)
    assert np.array_equal(q, _quantize(want))


@pytest.mark.parametrize("seed", range(6))
def test_pool_is_a_max_or_global_average_pool(seed):
    (program,) = draw(1, seed, kinds=("pool",), max_dim=24)
    (x,), (out,) = _evaluate(program)
    if program.shape["pool"] == "max":
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
        ho, wo = (xp.shape[2] - 3) // 2 + 1, (xp.shape[3] - 3) // 2 + 1
        pooled = np.full((1, x.shape[1], ho, wo), -np.inf, F32)
        for i in range(3):
            for j in range(3):
                pooled = np.maximum(pooled, xp[:, :, i : i + 2 * ho : 2, j : j + 2 * wo : 2])
        assert np.array_equal(out, _quantize(pooled))
    else:
        total = np.zeros(x.shape[:2], F32)
        for i in range(x.shape[2]):  # the reference's order: sequential, row-major over H then W
            for j in range(x.shape[3]):
                total = total + x[:, :, i, j]
        assert np.array_equal(out, _quantize(total / F32(x.shape[2] * x.shape[3])))


@pytest.mark.parametrize("seed", range(4))
def test_fc_is_the_quantized_classifier(seed):
    (program,) = draw(1, seed, kinds=("fc",), max_dim=24)
    (features, w, scale, bias), (out,) = _evaluate(program)
    acc = _quantize(features).astype(np.int64) @ w.T.astype(np.int64)
    real = acc.astype(np.int32).astype(F32) * _act(families.QUANTIZED_RMS, features.shape[1]) * scale
    assert out.dtype == np.float32 and np.array_equal(out, (real + bias).astype(F32))


@pytest.mark.parametrize("seed", range(4))
def test_block_is_a_bottleneck(seed):
    (program,) = draw(1, seed, kinds=("block",), max_dim=24)
    s = program.shape
    inputs, (out,) = _evaluate(program)
    x, layers = inputs[0], [inputs[i : i + 3] for i in range(1, len(inputs), 3)]
    q = _quantize(x)
    rms = families.QUANTIZED_RMS
    a = _quantize(_relu(_conv(q, *layers[0], 1, _act(rms, s["cin"]))))
    b = _quantize(_relu(_conv(a, *layers[1], s["stride"], _act(rms, 9 * s["cm"]))))
    main = _conv(b, *layers[2], 1, _act(rms, s["cm"]))
    skip = _conv(q, *layers[3], s["stride"], _act(rms, s["cin"])) if s["shortcut"] == "projection" else x
    assert np.array_equal(out, _relu(main + skip))


def test_outputs_are_not_mostly_saturated():
    for kind in ("conv", "residual", "pool"):
        for program in draw(6, 2, kinds=(kind,), max_dim=24):
            _, outputs = _evaluate(program)
            q = next(o for o in outputs if o.dtype == np.int8)
            assert np.mean(np.abs(q.astype(int)) >= 127) < 0.5, program.name


# ---- the harness for floating values ---------------------------------------------------------------


def test_float_inputs_and_outputs_in_the_harness():
    (program,) = draw(1, 4, kinds=("residual",), max_dim=8)
    params = run.signature(program.text)
    inputs = run.inputs_for(params, 4, 0)
    floats = [x for p, x in zip([p for p in params if not p.output], inputs, strict=True) if p.element == "f32"]
    assert floats and all(x.dtype == np.float32 for x in floats)
    expected = reference.evaluate(reference.parse(program.text), inputs)
    source = run.harness(program.name, params, inputs, expected)
    assert "float out0_expected" in source and "int8_t out1_expected" in source
    assert "differs beyond the float policy" in source  # f32 outputs: whole-phase grading's float comparison
    # Every float is written as an exact hexadecimal literal.
    literal = run._array("float", "x", np.array([0.1, -3.5e-8], F32))
    values = [float.fromhex(v.strip().rstrip("f")) for v in literal.split("{")[1].split("}")[0].split(",")]
    assert np.array_equal(np.array(values, F32), np.array([0.1, -3.5e-8], F32))
    special = run._array("float", "y", np.array([np.nan, -np.inf], F32))
    assert '__builtin_nanf("")' in special and "-__builtin_inff()" in special


def test_costs_ignore_the_shape_labels():
    programs = draw(2, 0, kinds=("residual",), max_dim=8)
    assert all(c >= 1 and math.isfinite(c) for c in run.expected_costs(programs))
