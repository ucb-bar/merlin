"""Replay a logical PyTorch source through its OOT quantizer before extracting device operands.

Adapted from the authored export and CPU replay in incremental-migration at 1f0e21cce.
"""

import json
import os
from copy import deepcopy

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import (
    SOURCE,
    reference_recipe,
    verified_tile_values,
)
from merlin.compiler.quantization.capture import convert_tiles
from merlin.verification.reference import evaluate, storage_dtype
from merlin.verification.tile import evaluator, exact_words


def configure_replay(captures):
    """Match model2MLIR capture and the corpus CLI before importing Torch."""
    profiles = {json.loads((path / "bundle.json").read_text())["environment"]["cpu_capability"] for path in captures}
    if len(profiles) != 1:
        raise ValueError("all workload captures must use the same ATen CPU capability")
    profile, = profiles
    os.environ.setdefault("ATEN_CPU_CAPABILITY", profile)
    import torch

    if torch.backends.cpu.get_cpu_capability().lower() != profile:
        raise ValueError(f"replay these captures with ATEN_CPU_CAPABILITY={profile}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _replay(program, arguments, observe):
    """Observe operands during the same PyTorch execution used for verification."""
    import torch

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node):
            if node.op == "call_function":
                observe(node, *self.fetch_args_kwargs_from_env(node))
            return super().run_node(node)

    with torch.no_grad():
        module = program.module()
        run = Recorder(module).run if observe else module
        return torch.utils._pytree.tree_leaves(run(*arguments))


def check_source(program, data, *, observe=None):
    """Check a pinned m2m phase and return its export and original user inputs."""
    import torch

    if "source.pt2" not in program.record["files"]:
        raise ValueError(f"{program.name}: missing PyTorch source, capture with --keep-exports")
    source = torch.export.load(program.directory / "source.pt2")
    arguments = []
    for arg, value in zip(program.arguments, data.arguments, strict=True):
        if arg.kind == "input":
            arguments.append(torch.from_numpy(value.copy()))
            continue
        # torch.export stores non-persistent buffers alongside tensor constants.
        tensor = source.state_dict.get(arg.target, source.constants.get(arg.target))
        if tensor is None or not exact_words(tensor.detach().numpy(), value):
            raise ValueError(f"{program.name}: PyTorch {arg.kind} {arg.target} differs from its capture")

    outputs = _replay(source, [x.clone() for x in arguments], observe)
    for actual, expected in zip(outputs, data.goldens, strict=True):
        if not exact_words(actual.numpy(), expected):
            raise ValueError(f"{program.name}: saved PyTorch phase differs from its capture")
    return source, tuple(arguments)


def replay_outlined(model, inputs, devices, execute):
    """Feed live device readbacks through the surrounding PyTorch graph.

    The untouched device module supplies each call's reference. Give the
    evaluator a hook-free copy to export, including on repeated invocations.
    """
    import torch

    def bind(device):
        program = deepcopy(device)

        def replace(_, args, expected):
            actual = execute(program, args, expected)
            for value, golden in zip(actual, expected, strict=True):
                if (value.dtype != golden.dtype or value.shape != golden.shape
                        or not torch.equal(value.contiguous().view(torch.uint8), golden.contiguous().view(torch.uint8))):
                    raise ValueError("device readback differs from the quantized computation")
            return actual

        return device.register_forward_hook(replace)

    handles = []
    try:
        for device in devices:
            handles.append(bind(device))
        with torch.no_grad():
            return torch.utils._pytree.tree_leaves(model(*inputs))
    finally:
        for handle in handles:
            handle.remove()


def capture_tiles(design, mapping, directory, model, arguments, quantizer, *, count, observe=None, **options):
    """Return the actual tile operands and results observed in the converted program."""
    import torch
    from m2m.quantize.authored import rewrite

    def array(value):
        if value.dtype == torch.bfloat16:
            return value.view(torch.uint16).numpy().view(storage_dtype("bf16"))
        return value.numpy()

    directory.mkdir(parents=True)
    source_path = directory / "source.pt2"
    torch.export.save(torch.export.export(model.eval(), arguments), source_path)
    source = torch.export.load(source_path)
    with torch.no_grad():
        original = torch.utils._pytree.tree_leaves(model(*arguments))
        replay = torch.utils._pytree.tree_leaves(source.module()(*arguments))
    if any(not exact_words(array(a), array(b)) for a, b in zip(original, replay, strict=True)):
        raise ValueError("saved PyTorch source differs from eager execution")
    graph, sites = rewrite(source, quantizer)
    if [site["status"] for site in sites] != ["replaced"] * count:
        raise ValueError(f"expected {count} quantized operations, got {sites}")
    write_pretty_json(directory / "annotations.json", sites)
    torch.export.save(torch.export.export(graph, arguments), directory / "program.pt2")
    program = torch.export.load(directory / "program.pt2")
    outputs = _replay(program, arguments, observe)
    converted = convert_tiles(program, arguments, **options)
    verified_tile_values(converted.module, [design], reference_recipe(design, mapping))
    (directory / "program.mlir").write_text(converted.mlir_text)

    tiles = []

    def collect(op, index, results, env):
        if ir.op_name(op) == SOURCE:
            a, w = (env[id(v)] for v in op.operands[:2])
            tiles.append((a.view(np.uint8), w.view(np.uint8), results[0].view(np.uint16)))

    actual = evaluate(converted.module, [array(arg.value.detach()) for arg in converted.arguments],
                      evaluate_bound=evaluator([design]), substitute=collect)
    for result, expected in zip(actual, outputs, strict=True):
        if not exact_words(result, array(expected)):
            raise ValueError("converted quantized program differs from PyTorch")
    if not tiles:
        raise ValueError("authored rewrite did not produce any device tiles")
    return tiles, actual


def capture_rows(design, mapping, signature, directory, repository):
    """Feed the row-packing proof with the two products observed in an authored source."""
    import torch

    from merlin.oot.repository.torchao_adapter import build_quantizer

    m, n, k = signature.mnk
    split = m - m // 2
    generator = torch.Generator().manual_seed(0)
    lhs = torch.randn((m, k), generator=generator)
    weight = torch.randn((k, n), generator=generator)
    # Keep the calibration range, but make the selected rows distinct.
    args = lhs, -lhs, weight
    options = {"calibration_inputs": (lhs, weight)} if signature.seeded else {}
    rule = build_quantizer(repository, mapping, design_sha256=design.sha256, **options)

    class Rows(torch.nn.Module):
        def forward(self, left, right, w):
            return torch.cat(((left @ w)[split:], (right @ w)[:split]))

    tiles, _ = capture_tiles(design, mapping, directory, Rows(), args, rule, count=2)
    (a, w, first), (b, other, second) = tiles
    if not exact_words(w, other):
        raise ValueError("shared logical weight produced distinct physical operands")
    return (a, b, w), np.concatenate((first[split:], second[:split])).astype("<u2").tobytes()


def _compare_provider(repository, provider, mapping, operands):
    """A second implementation of the same m2m tile needs its own registry."""
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=operands.parent) as tmp:
        section = Path(tmp) / "reference"
        subprocess.run([sys.executable, "-m", "merlin.cli", "design", "quant-section", repository / "frontend/spec",
                        "--oot", provider, "--mapping", mapping, "--inputs", operands, "--full-reduction",
                        "--out", section], check=True, stdout=subprocess.DEVNULL)
        with np.load(operands, allow_pickle=False) as actual, np.load(section / "tensors.npz", allow_pickle=False) as ref:
            for key in actual.files:
                np.testing.assert_array_equal(actual[key], ref[key], strict=True, err_msg=key)


def capture_reduction(design, mapping, directory, repository, lhs, rhs, *, provider=None):
    """Capture one output tile and check every rounded continuation against a separate oracle."""
    import torch

    from merlin.oot.repository.torchao_adapter import (
        build_quantizer,
        quantization_profile,
    )
    from merlin.verification.design_reference import check_scaled_tile, scaled_fp8

    class Matmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    profile = quantization_profile(repository, mapping, design_sha256=design.sha256)
    source = profile["recipe"]["quantization"]
    m, n, k = source["tile_mnk"]
    if lhs.shape[0] != m or rhs.shape[1] != n:
        raise ValueError("expected one logical output tile")
    args = tuple(torch.from_numpy(x) for x in (lhs, rhs))
    rule = build_quantizer(repository, mapping, design_sha256=design.sha256, calibration_inputs=args)
    tiles, (result,) = capture_tiles(design, mapping, directory / "pytorch", Matmul(), args, rule, count=1)
    limit = profile["policy"]["encoding"]["finite_max"]
    a, (sa,) = scaled_fp8(lhs, limit, rule=source["activation_rule"])
    w, (sw,) = scaled_fp8(rhs.T, limit, rule=source["weight_rule"])
    a, w = (np.pad(x, ((0, 0), (0, -x.shape[1] % k))) for x in (a, w))
    (a, w), raw, restored = check_scaled_tile(tiles, a, w, k, sa + sw)
    np.testing.assert_array_equal(result.view(np.uint16), restored.view(np.uint16), strict=True)
    np.savez(directory / "tensors.npz", lhs=lhs, rhs=rhs, lhs_fp8=a, rhs_fp8=w,
             lhs_exponent=np.int32(sa), rhs_exponent=np.int32(sw), result_bf16=raw, restored_bf16=restored.view(np.uint16))
    write_pretty_json(directory / "recipe.json", profile["recipe"])
    (directory / "program.mlir").write_text((directory / "pytorch/program.mlir").read_text())
    if provider is not None:
        _compare_provider(repository, provider, mapping, directory / "tensors.npz")
