"""Produce one narrowed PyTorch test from the tensors and SSA of an admitted PT2E phase."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from merlin.api import prepare
from merlin.common.digest import (
    canonical_sha256,
    sha256_bytes,
    sha256_file,
    write_pretty_json,
)
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.interface.materialize import outline, stamp
from merlin.verification import reference
from merlin.verification.numerical import load_program, require_exact


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _scalar(value):
    splat = value.owner
    _require(splat.name == "tensor.splat" and splat.operands[0].owner.name == "arith.constant",
             "expected a constant scalar broadcast")
    return splat.operands[0].owner.value.value.data


def _facts(module, record):
    """Bind input, transposed weight, bias and accumulator scale through actual SSA edges."""
    block = ir.entry_function(module).body.block
    roots = [op for op in block.ops if ir.integer_contraction_derivation(op)]
    _require(len(roots) == 1, "expected one supported integer contraction")
    dot, = roots
    quant, transpose = (v.owner for v in dot.inputs)
    _require(ir.op_name(quant) == "quant_ext.quantize_per_tensor" and transpose.name == "linalg.transpose"
             and tuple(transpose.permutation.get_values()) == (1, 0), "unexpected contraction operand producers")

    def arg(value, kind):
        _require(value in block.args, "expected a captured function argument")
        index = block.args.index(value)
        _require(record["arguments"][index]["kind"] == kind, f"expected a captured {kind}")
        return index

    roles = {"input": arg(quant.operands[0], "input"), "weight": arg(transpose.operands[0], "buffer")}
    current = block.last_op.operands[0].owner
    _require(current.name == "linalg.generic" and current.attributes.get("prov.aten") is not None
             and current.attributes["prov.aten"].data == "aten.relu.default", "expected a returned ReLU")
    current = current.inputs[0].owner
    for role, operation in (("scale", "arith.mulf"), ("bias", "arith.addf")):
        _require(current.name == "linalg.generic" and len(current.inputs) == 2
                 and [op.name for op in current.body.block.ops] == [operation, "linalg.yield"],
                 f"cannot bind captured {role}")
        roles[role] = arg(current.inputs[1], "buffer")
        current = current.inputs[0].owner
    # PT2E can retain identity dequantization scales between the dot and the bias.
    while current.name == "linalg.generic" and len(current.inputs) == 2:
        _require([op.name for op in current.body.block.ops] == ["arith.mulf", "linalg.yield"]
                 and _scalar(current.inputs[1]) == 1, "unsupported intermediate rescaling")
        current = current.inputs[0].owner
    _require(current.name == "linalg.generic" and [op.name for op in current.body.block.ops]
             == ["arith.sitofp", "linalg.yield"] and current.inputs[0].owner is dot,
             "epilogue is not derived from the captured contraction")
    _require(len(set(roles.values())) == len(block.args) == 4, "expected four distinct captured roles")
    return dot, roles, float(_scalar(quant.operands[1])), int(_scalar(quant.operands[2]))


def _grid(scale, bias):
    _require(scale.dtype == bias.dtype == np.float32 and scale.ndim == 1 and scale.shape == bias.shape
             and scale.size and np.isfinite(scale).all() and np.all(scale == scale[0]) and scale[0] > 0,
             "a scalar readout requires one finite positive accumulator scale across these columns")
    _require(np.isfinite(bias).all() and np.all(bias == np.rint(bias))
             and np.all(np.abs(bias.astype(np.float64)) <= 2**24), "bias must contain exact accumulator codes")
    return float(scale[0]), bias.astype(np.int32)


def _evaluate(module, args, dot):
    operands = []

    def at_dot(op, index, values, env):
        if op is dot:
            operands.extend(np.asarray(env[id(v)]) for v in op.inputs)

    output, = reference.evaluate(module, args, substitute=at_dot)
    a, b = operands
    _require(a.dtype == b.dtype == np.int8 and a.ndim == b.ndim == 2, "expected signed byte matrices")
    return output, a, b


def _export_kernel(inputs, multiplier, bounds, expected, design, mapping, directory):
    import torch
    from m2m.api import convert

    lower, upper = bounds

    class CalibratedExit(torch.nn.Module):
        def forward(self, activation, weight, bias):
            product = torch.ops.aten._int_mm(activation, weight)
            scaled = (product + bias).relu().float() * multiplier
            return scaled.round().clamp(lower, upper).to(torch.int8)

    model = CalibratedExit().eval()
    args = tuple(torch.from_numpy(a.copy()) for a in inputs)
    require_exact(model(*args).numpy(), expected, "narrowed PyTorch result differs from the capture")
    exported = torch.export.export(model, args)
    converted = convert(exported, args)
    converted.module.verify()
    _require(not converted.opaque_calls, "model2MLIR produced an opaque call")
    lowered, = reference.evaluate(converted.module, inputs)
    require_exact(lowered, expected, "model2MLIR result differs from the capture")
    module = ir.parse(converted.mlir_text)
    report = discover(design, module)
    function = ir.entry_function(module)
    ops = list(function.body.block.ops)
    matched = [r for r in report["regions"] if r["mapping"] == mapping
               and ops[r["ops"][-1]] is ops[-1].operands[0].owner and r["parameters"].get("relu")
               and r["parameters"].get("bias_argument") == 2 and r["parameters"].get("scale") == multiplier]
    _require(len(matched) == 1, "no unique returned dispatch with the captured bias, multiplier and ReLU")
    region, = matched
    outline(function, [(design.name, region, region["original_sites"])], {0: "input", 1: "buffer", 2: "buffer"})
    stamp(module, function.sym_name.data, {design.name: design.sha256})
    module.verify()
    device, = reference.evaluate(module, inputs)
    require_exact(device, expected, "outlined interface result differs from the capture")

    directory.mkdir(parents=True, exist_ok=False)
    torch.export.save(exported, directory / "program.pt2")
    (directory / "program.mlir").write_text(converted.mlir_text)
    (directory / "interface.mlir").write_text(ir.print_generic(module))
    np.savez(directory / "tensors.npz", **{f"arg{i}": a for i, a in enumerate(inputs)}, out0=expected)
    return {"mapping": mapping, "exit": region["exit"], "parameters": region["parameters"],
            "fields": region["fields"], "sites": region["original_sites"]}


def supports_calibrated_exit(recipe):
    epilogue = recipe.get("epilogue") or {}
    return (epilogue.get("exits", {}).get("requant")
            and epilogue.get("bias", {}).get("mode") == "accumulator_preload"
            and epilogue.get("activation") == {"domain": "accumulator", "function": "relu"}
            and epilogue.get("requant") == {"clamp": [-128, 127], "rounding": "half_even", "to": "int8"}
            and epilogue.get("scale", {}).get("dtype") == "fp32")


def generate_calibrated_exit(design, mapping, profile_dir, workload_dir, destination):
    """Calibrate a new signed byte output on original calibration samples, then test the held-out phase.

    The original PT2E model returns float. Its captured output, quantized with the new
    output observer, is the independent oracle. All emitted checks compare actual tensors.
    """
    import torch
    from m2m.workload import load_workload
    from torchao.quantization.pt2e import HistogramObserver, MinMaxObserver

    directory = Path(destination)
    workload = load_workload(workload_dir)
    bundle = Path(profile_dir) / "bundle"
    prepared, = prepare(bundle)
    manifest = json.loads((bundle / "bundle.json").read_bytes())
    record, = manifest["programs"]
    workload_record = manifest["workload"]
    recipe = json.loads((bundle / "recipe.json").read_bytes())
    pinned = manifest["quantization"]["recipe"]
    body = {k: v for k, v in recipe.items() if k not in {"why", "recipe_sha256"}}
    _require(pinned["path"] == "recipe.json" and canonical_sha256(body) == pinned["sha256"] == recipe["recipe_sha256"],
             "capture does not pin this quantization recipe")
    spec = recipe["epilogue"]
    _require(recipe["why"]["design_sha256"] == design.sha256 and recipe["unit"] == mapping
             and supports_calibrated_exit(recipe), "no compatible signed-byte biased ReLU contract")
    _require(record["quantization"]["epilogue"]["by_exit"] == {"accumulator": 1, "requant": 0},
             "expected a captured floating epilogue from a single accumulator exit")
    config_hash = sha256_file(workload.root / "workload.toml")
    _require(config_hash == workload_record["config_sha256"] and workload.seed == workload_record["seed"]
             and workload.params == workload_record["params"], "calibration workload differs from capture")
    program, = workload.build()
    _require(program.name == prepared.name and program.calibration, "expected the captured calibration producer")
    data = load_program(bundle, program.name)
    module = ir.parse(prepared.received_text)
    dot, roles, input_scale, input_zero = _facts(module, record)
    source_args = data.arguments
    s_acc, bias = _grid(source_args[roles["scale"]], source_args[roles["bias"]])
    _require(input_zero == 0 and np.isfinite(input_scale) and input_scale > 0, "expected symmetric input")
    held_input, = program.inputs
    require_exact(held_input.detach().numpy(), source_args[roles["input"]], "held-out workload input differs from the capture")
    source, lhs, rhs = _evaluate(module, source_args, dot)
    conversion, = data.int8_conversions or ()
    require_exact(lhs, conversion, "activation conversion differs from the capture")
    require_exact(rhs, source_args[roles["weight"]].T, "transposed frozen weight differs from the capture")
    require_exact(source, data.goldens[0], "frozen phase floating output differs from the capture")

    observer_name = recipe["activation"]["observer"]
    observer_cls = {"minmax": MinMaxObserver, "histogram": HistogramObserver}[observer_name]
    lower, upper = spec["requant"]["clamp"]
    observer = observer_cls(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric, quant_min=lower, quant_max=upper)
    samples = []
    for (sample,) in program.calibration():
        args = list(source_args)
        args[roles["input"]] = sample.detach().numpy()
        result, activation, _ = _evaluate(module, args, dot)
        _require(not np.array_equal(args[roles["input"]], held_input.numpy()), "held-out input appeared in calibration")
        _require(np.isfinite(result).all(), "output calibration requires finite values")
        observer(torch.from_numpy(result.copy()))
        samples.append((sample, result, activation))
    _require(len(samples) == record["quantization"]["calibration_samples"] and len(samples) > 0,
             "output calibration sample count differs from the original input calibration")
    scale, zero = observer.calculate_qparams()
    output_scale = float(scale.item())
    _require(zero.item() == 0 and np.isfinite(output_scale) and output_scale > 0, "invalid output scale")
    multiplier = float(np.float32(s_acc / output_scale))
    _require(np.isfinite(multiplier) and multiplier > 0, "invalid combined multiplier")
    sample_rows = []
    for sample, result, activation in [*samples, (held_input, source, lhs)]:
        wide = activation.astype(np.int64) @ rhs.astype(np.int64) + bias
        _require(np.all(np.abs(wide) <= 2**24), "accumulator and bias cannot be exactly cast to float")
        floating = np.maximum(wide, 0).astype(np.float32) * np.float32(s_acc)
        require_exact(floating, result, "float reconstruction differs from the capture")
        expected = torch.quantize_per_tensor(torch.from_numpy(result.copy()), output_scale, 0, torch.qint8).int_repr().numpy()
        narrowed = np.rint(np.maximum(wide, 0).astype(np.float32) * np.float32(multiplier)).clip(lower, upper).astype(np.int8)
        require_exact(narrowed, expected, "calibrated output grid differs from the capture")
        sample_rows.append({"input_sha256": sha256_bytes(sample.numpy().tobytes()),
                            "float_output_sha256": sha256_bytes(result.tobytes()),
                            "int8_output_sha256": sha256_bytes(expected.tobytes()), "elements": result.size})
    region = _export_kernel((lhs, rhs, bias), multiplier, (lower, upper), expected, design, mapping, directory)
    receipt = {
        "schema": "merlin.capsule.calibrated_exit.v1", "design_sha256": design.sha256, "mapping": mapping,
        "source": {"bundle_sha256": sha256_file(bundle / "bundle.json"), "recipe_sha256": sha256_file(bundle / "recipe.json"),
                   "program": prepared.name, "mlir_sha256": prepared.received_sha256, "workload_config_sha256": config_hash,
                   "workload_code_sha256": sha256_file(workload.root / (workload.entry.split(":")[0] + ".py")),
                   "workload_seed": workload.seed, "roles": {k: record["arguments"][i] for k, i in roles.items()},
                   "activation_codes": {"file": "int8_conversions.npz", "key": "c0", "sha256": sha256_bytes(conversion.tobytes())}},
        "scales": {"input": input_scale, "accumulator": s_acc, "output": output_scale, "output_zero_point": 0,
                   "multiplier": multiplier, "multiplier_binary32_hex": f"0x{int(np.float32(multiplier).view(np.uint32)):08x}",
                   "formula": "binary32(captured_accumulator_step / calibrated_output_step)"},
        "output_calibration": {"observer": observer_cls.__name__, "scheme": "per_tensor_symmetric", "bounds": [lower, upper],
                               "samples": sample_rows[:-1], "held_out": sample_rows[-1]},
        "oracle": "torch.quantize_per_tensor(captured_float_output, output_scale, 0, torch.qint8).int_repr()",
        "checked": ["frozen_capture", "eager", "model2mlir", "outlined_interface"], "region": region,
        "files": {name: sha256_file(directory / name) for name in ("program.pt2", "program.mlir", "interface.mlir", "tensors.npz")},
    }
    write_pretty_json(directory / "calibration.json", receipt)
    from merlin.testgen.quantization.thresholds import threshold_receipt

    write_pretty_json(directory / "thresholds.json", threshold_receipt(directory))
    return receipt
