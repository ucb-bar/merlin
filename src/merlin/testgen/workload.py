"""Materialize a portable Python workload for the model2MLIR capture entry point."""

import json


def write_workload(design, case_name, destination, *, scaled=False, batched=False):
    from .design import generate_matmul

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
    if batched and scaled:
        raise ValueError("choose a raw batched or scaled matrix witness")
    if scaled:
        from merlin.contracts.readout import SCALED

        exits = design.software.get("readout_bindings", {}).get(case["mapping"], {})
        if not any("bias_preload" in b for b in exits.values()) or not any(
            design.numerics["readouts"][key]["steps"] == SCALED
            and "relu_after_narrow" in b
            for key, b in exits.items()
        ):
            raise ValueError("a scaled, bias-preload and rectified readout is required")
    destination.mkdir(parents=True, exist_ok=False)
    config = (
        'schema = "m2m.workload.v1"\nname = "design_matmul"\nentry = "model:build"\n'
        f"seed = {case['seed']}\n[params]\n"
    )
    for key in ("m", "k", "n", "input_bound"):
        config += f"{key} = {case[key]}\n"
    config += f"scaled = {str(scaled).lower()}\n"
    config += f"batched = {str(batched).lower()}\n"
    (destination / "workload.toml").write_text(config)
    (destination / "model.py").write_text(MODEL)
    (destination / "requirements.json").write_text(
        json.dumps(
            {
                "design_sha256": design.sha256,
                "case": case,
                "minimum_storage": test["minimum_tile_storage"],
                "mapping": mapping,
                "comparison": "exact_integer",
            },
            indent=2,
        )
    )


MODEL = """import random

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

    inputs = (matrix(params["m"], params["k"]), matrix(params["k"], params["n"]))
    if params["batched"]:
        more = (matrix(params["m"], params["k"]), matrix(params["k"], params["n"]))
        return [Program("forward", BatchedProduct(), tuple(torch.stack(pair) for pair in zip(inputs, more)))]
    if params["scaled"]:
        bias = torch.tensor([rng.randint(-300,300) for _ in range(params["n"])], dtype=torch.int32)
        return [Program("forward", ScaledProduct(), (*inputs, bias))]
    return [Program("forward", Product(), inputs)]
"""
