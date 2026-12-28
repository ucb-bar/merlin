"""The model families of the probe: their shapes, their programs, and an independent oracle for each.

Each family's program is evaluated by Merlin's reference and compared with a numpy
implementation of what the family means (a quantized convolution, a residual add, a pool,
a classifier, a bottleneck block), written here from the layer definitions rather than
from the program text, so a generator that wrote the wrong program fails.
"""

import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.agent.config import read_settings
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading import families, run
from merlin.oot.grading.probe import PROGRAMS, draw
from merlin.oot.repository import forms, scaffold
from merlin.oot.repository.manifest import _accepts, parse
from merlin.verification import reference

F32 = np.float32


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
                m, k, n = ir.matrix_shape(op)
                assert m <= 16 and n <= 16 and k <= 49  # one input channel per tap at most when k * k > 16


@pytest.mark.parametrize(("kind", "key", "support"), [
    ("conv", lambda s: (s["kernel"], s["stride"]), {(k, stride) for k in (1, 3, 5) for stride in (1, 2)}),
    ("residual", lambda s: (s["shortcut"], s.get("stride", 1)), {("identity", 1), ("projection", 1), ("projection", 2)}),
    ("block", lambda s: (s["shortcut"], s["stride"]), {("identity", 1), ("projection", 1), ("projection", 2)}),
    ("pool", lambda s: s["pool"], {"max", "avg"}),
])  # fmt: skip
def test_generic_sampler_covers_its_template_geometries(kind, key, support):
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


GEMMINI = Path(__file__).parents[3] / "examples/designs/gemmini/spec"


def _layer(shape, image, weights, bias=None):
    """The layer from its definition: narrow operands for a clamp, sum, add the bias, ReLU, then the exit."""
    exit, scaled = shape["exit"], shape["exit"].startswith("scale")
    x, y = image.astype(np.int64), weights.astype(np.int64)
    if exit == "clamp":
        x, y = x >> 4, y >> 5
    if shape["window"]:
        kernel, stride, pad = shape["kernel"], shape["stride"], shape["kernel"] // 2
        if shape["packed"]:
            x, y = x.transpose(0, 3, 1, 2), y.reshape(kernel, kernel, shape["k"], shape["n"]).transpose(3, 2, 0, 1)
        x = np.pad(x[0], ((0, 0), (pad, pad), (pad, pad)))
        rows, columns = ((size - kernel) // stride + 1 for size in x.shape[1:])
        sums = np.array([[(x[:, r * stride:r * stride + kernel, c * stride:c * stride + kernel] * f).sum() for f in y]
                         for r in range(rows) for c in range(columns)])
    else:
        sums = x @ y
    if bias is not None:
        sums = sums + (bias.astype(np.int64) >> (6 if scaled else 14))
    if shape["relu"]:
        sums = np.maximum(sums, 0)
    if exit == "raw":
        return sums.astype(np.int32)
    if scaled:
        reduction = shape["k"] * shape.get("kernel", 1) ** 2
        base = families._act_scale(families.UNIFORM_RMS, reduction) * families.QUANT
        group = np.arange(shape["n"]) // shape["columns"] if exit == "scales" else np.zeros(shape["n"])
        sums = np.round(sums.astype(F32) * (base * (1 + group / 4)).astype(F32))
    return np.clip(sums, -128, 127).astype(np.int8)


def test_layer_tier_counts_only_declared_readouts(monkeypatch):
    design = load_design(GEMMINI)
    sw = design.software
    sw["mappings"]["product"] = sw["mappings"].pop("matmul")
    for case in design.application["matmuls"]:
        case["mapping"] = "product"
    bindings = sw["readout_bindings"].pop("matmul")
    sw["readout_bindings"]["product"] = {"raw": {"control": bindings["raw"]["control"]}}
    assert families.layer_forms(design) == families.layer_forms() == [
        (False, False, "raw", False, 0), (True, False, "raw", False, 0)]
    monkeypatch.setattr("merlin.contracts.load_design", lambda path: design)
    study = read_settings(GEMMINI.parents[2] / "experiments/full/el2-framework.yaml")["run"]
    tier, = (row["argv"] for row in study["grader"]["tiers"] if row["name"] == "layer-forms")
    assert tier[tier.index("--count") + 1] == "2"


@pytest.mark.parametrize("name", ["atlas", "mx_gemmini"])
@pytest.mark.parametrize("form", ["dispatch", "dispatch_batched", "dispatch_elementwise"])
def test_probes_of_a_float_design_look_like_the_dispatches_of_a_model(name, form):
    from types import SimpleNamespace

    from merlin.oot.placement import PlacedProgram

    path = GEMMINI.parents[1] / name / "spec"
    arms = draw(24, 1, kinds=(form,), max_dim=12, unit=name, design=path, plain=True,
                manifest=SimpleNamespace(outlined_dispatches=True))
    design, ranks = load_design(path), set()
    for arm in arms:
        dispatch, = PlacedProgram(arm.text, design).dispatches
        assert forms.forms_of(arm.text)[0]["form"] == form
        ranks.add(len(dispatch.call.result_types[0].get_shape()))
    assert ranks == {"dispatch": {2}, "dispatch_batched": {3}, "dispatch_elementwise": {1, 2, 3}}[form]


def test_unsatisfiable_pool_probes_stop_with_the_store_error(monkeypatch):
    from types import SimpleNamespace

    from merlin.compiler.interface import InterfaceError

    def reject(*args):
        raise InterfaceError("unavailable store")

    monkeypatch.setattr("merlin.compiler.interface.elementwise.pool_witness", reject)
    with pytest.raises(InterfaceError, match="no sampled pool") as failure:
        draw(16, 1, kinds=("dispatch_elementwise",), unit="gemmini", design=GEMMINI,
             manifest=SimpleNamespace(outlined_dispatches=True))
    assert str(failure.value.__cause__) == "unavailable store"


def test_layers_cover_every_form_the_spec_allows_and_compute_it():
    design = load_design(GEMMINI)
    forms_ = families.layer_forms(design)
    assert len(set(forms_)) == len(forms_) == 28
    assert (True, True, "clamp", False, 16) in forms_  # the paper's convolutions
    study = read_settings(GEMMINI.parents[2] / "experiments/full/el2-framework.yaml")["run"]
    tier, = (row["argv"] for row in study["grader"]["tiers"] if row["name"] == "layer-forms")
    assert int(tier[tier.index("--count") + 1]) == len(forms_)
    assert all("layer-forms" in stage["tiers"] for stage in study["stages"])
    drawn = draw(len(forms_), 3, kinds=("layer",), max_dim=24, unit="gemmini", design=GEMMINI)
    assert {p.shape.get("packed") for p in drawn} == {None, 0, 1}
    programs = [replace(p, shape=shape, text=families.layer_program(shape)) for p in drawn
                for shape in ([p.shape | {"packed": 0}, p.shape | {"packed": 1}] if p.shape["window"] else [p.shape])]
    everything = scaffold.manifest_for("gemmini", "xdsl", ["isa"], input="merlin.placed") | {
        "accepts": list(scaffold.COMMAND_FORMS), "dispatch_schedules": ["direct_convolution"],
        "outlined_dispatches": True}
    manifest, placed = parse(everything), set()
    for index, program in enumerate(programs):
        arguments = run.inputs_for(run.signature(program.text), 7, index)
        output, = reference.evaluate(reference.parse(program.text), arguments)
        np.testing.assert_array_equal(output, _layer(program.shape, *arguments), err_msg=program.name)
        assert program.shape["exit"] == "raw" or (np.abs(output) < 127).mean() > 0.3, program.name
        lowered = lower_prepared(FrontendProgram.from_prepared_ir("forward", program.text), [design],
                                 scaffold.PLAN, outlined=True,
                                 supports_region=lambda region: forms.supports_region(manifest, region))
        row, = forms.forms_of(lowered.text)
        placed.add((program.shape["window"], program.shape["bias"], program.shape["exit"], program.shape["relu"],
                    row["form"], row.get("schedule")))
        host = [op.name for op in ir.entry_function(ir.parse(lowered.text)).body.block.ops]
        shifted = program.shape["bias"] + 2 * (program.shape["exit"] == "clamp")  # these loops shape the test data
        assert host.count("linalg.generic") == shifted, program.name
        features = forms.parse_form(row["form"])
        assert (row.get("schedule") == "direct_convolution") == bool(program.shape["window"]), program.name
        assert ("bias" in features) == bool(program.shape["bias"]), program.name
        assert bool({"scale", "scales"} & features) == (program.shape["exit"] != "raw"), program.name
    assert len(placed) == len(forms_)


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
