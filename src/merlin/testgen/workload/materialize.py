"""Materialize a portable Python workload for the model2MLIR capture entry point."""

import json


def write_workload(
    design, case_name, destination, *, scaled=False, batched=False, linear=False
):
    from merlin.testgen.matmul.generate import generate_matmul

    test = generate_matmul(design, case_name)
    case = test["case"]
    mapping = design.software["mappings"][case["mapping"]]
    reduction = design.numerics["reductions"][mapping["reduction"]]
    formats = design.numerics["formats"]
    if [formats[reduction[key]]["bits"] for key in ("operand", "accumulator")] != [
        8,
        32,
    ]:
        raise ValueError(
            "the PyTorch integer matmul witness requires i8 operands and i32 accumulation"
        )
    if sum(map(bool, (batched, scaled, linear))) > 1:
        raise ValueError("choose one matrix workload form")
    if scaled:
        from merlin.contracts.numerics.readout import SCALED

        exits = design.software.get("readout_bindings", {}).get(case["mapping"], {})
        if not any("bias_preload" in b for b in exits.values()) or not any(
            design.numerics["readouts"][key]["steps"] == SCALED
            and "relu_after_narrow" in b
            for key, b in exits.items()
        ):
            raise ValueError("a scaled, bias-preload and rectified readout is required")
    destination.mkdir(parents=True, exist_ok=False)
    config = (
        'schema = "m2m.workload"\nname = "design_matmul"\nentry = "model:build"\n'
        f"seed = {case['seed']}\n[params]\n"
    )
    for key in ("m", "k", "n", "input_bound"):
        config += f"{key} = {case[key]}\n"
    if linear:
        config += "calibration_samples = 8\n"
    else:
        config += f"scaled = {str(scaled).lower()}\n"
        config += f"batched = {str(batched).lower()}\n"
        if generator := test.get("generator"):
            config += f"generator = {json.dumps(generator['algorithm'])}\n"
    (destination / "workload.toml").write_text(config)
    (destination / "model.py").write_text(LINEAR if linear else MODEL)
    if not linear and test.get("generator"):
        (destination / "inputs.json").write_text(json.dumps(test["inputs"]) + "\n")
    (destination / "requirements.json").write_text(
        json.dumps(
            {
                "design_sha256": design.sha256,
                "case": case,
                "minimum_storage": test["minimum_tile_storage"],
                "mapping": mapping,
                "comparison": "exact_deployed_outputs" if linear else "exact_integer",
            },
            indent=2,
        )
    )


MODEL = """import json
import random
from pathlib import Path

import torch
from m2m.workload import Program


class Product(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.ops.aten._int_mm.default(lhs, rhs)


class BatchedProduct(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.bmm(lhs.to(torch.int32), rhs.to(torch.int32))


class ScaledProduct(torch.nn.Module):
    def forward(self, lhs, rhs, bias):
        acc = torch.ops.aten._int_mm.default(lhs, rhs) + bias
        activated = torch.relu(acc).to(torch.float32)
        return (activated * 0.5).round().clamp(-128, 127).to(torch.int8)


def build(params, *, seed):
    rng = random.Random(seed)
    bound = params["input_bound"]

    def matrix(rows, cols):
        return torch.tensor([[rng.randint(-bound, bound) for _ in range(cols)]
                             for _ in range(rows)], dtype=torch.int8)

    if params.get("generator"):
        case = json.loads(Path(__file__).with_name("inputs.json").read_text())
        inputs = tuple(torch.tensor(case[name], dtype=torch.int8) for name in ("lhs", "rhs"))
    else:
        inputs = (matrix(params["m"], params["k"]), matrix(params["k"], params["n"]))
    if params["batched"]:
        more = (matrix(params["m"], params["k"]), matrix(params["k"], params["n"]))
        return [Program("forward", BatchedProduct(), tuple(torch.stack(pair) for pair in zip(inputs, more)))]
    if params["scaled"]:
        bias = torch.tensor([rng.randint(-300,300) for _ in range(params["n"])], dtype=torch.int32)
        return [Program("forward", ScaledProduct(), (*inputs, bias))]
    return [Program("forward", Product(), inputs)]
"""


LINEAR = """import torch
from m2m.workload import Program


def build(params, *, seed):
    m, k, n = (params[key] for key in ("m", "k", "n"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layer = torch.nn.Sequential(torch.nn.Linear(k, n), torch.nn.ReLU()).eval()
    def calibration():
        generator = torch.Generator().manual_seed(seed + 1)
        for _ in range(params["calibration_samples"]):
            yield (torch.randn(m, k, generator=generator),)
    sample = (torch.randn(m, k, generator=torch.Generator().manual_seed(seed + 2)),)
    return [Program("forward", layer, sample, calibration=calibration)]
"""
