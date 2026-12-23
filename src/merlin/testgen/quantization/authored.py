"""Replay a logical PyTorch source through its OOT quantizer before extracting device operands.

Adapted from the authored export and CPU replay in incremental-migration at 1f0e21cce.
"""

import numpy as np

from merlin.common.digest import write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import (
    SOURCE,
    reference_recipe,
    verified_tile_values,
)
from merlin.verification.reference import evaluate, storage_dtype
from merlin.verification.tile import evaluator, exact_words


def check_source(program, data, *, observe=None):
    """Replay a pinned m2m phase and optionally observe inputs at its original ATen sites."""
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

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node):
            if node.op == "call_function":
                observe(node, *self.fetch_args_kwargs_from_env(node))
            return super().run_node(node)

    with torch.no_grad():
        module = source.module()
        run = Recorder(module).run if observe else module
        outputs = torch.utils._pytree.tree_leaves(run(*arguments))
    for actual, expected in zip(outputs, data.goldens, strict=True):
        if not exact_words(actual.numpy(), expected):
            raise ValueError(f"{program.name}: saved PyTorch phase differs from its capture")


def capture_tiles(design, mapping, directory, model, arguments, quantizer, *, count, **options):
    """Return the actual tile operands and results observed in the converted program."""
    import torch
    from m2m.api import convert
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
        raise ValueError(f"expected {count} quantized matmuls, got {sites}")
    write_pretty_json(directory / "annotations.json", sites)
    torch.export.save(torch.export.export(graph, arguments), directory / "program.pt2")
    program = torch.export.load(directory / "program.pt2")
    with torch.no_grad():
        outputs = torch.utils._pytree.tree_leaves(program.module()(*arguments))
    converted = convert(program, arguments, **options)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError(f"opaque calls in authored capture: {converted.opaque_calls}")
    verified_tile_values(converted.module, [design], reference_recipe(design, mapping))
    (directory / "program.mlir").write_text(converted.mlir_text)

    tiles = []

    def observe(op, index, results, env):
        if ir.op_name(op) == SOURCE:
            a, w = (env[id(v)] for v in op.operands[:2])
            tiles.append((a.view(np.uint8), w.view(np.uint8), results[0].view(np.uint16)))

    actual = evaluate(converted.module, [array(x) for x in arguments],
                      evaluate_bound=evaluator([design]), substitute=observe)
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


def check_reduction(design, mapping, directory, repository):
    """Compare the generated TorchAO rewrite with an independent provider capture."""
    import torch

    from merlin.oot.repository.torchao_adapter import build_quantizer

    class Matmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    with np.load(directory / "tensors.npz", allow_pickle=False) as data:
        args = tuple(torch.from_numpy(data[key]) for key in ("lhs", "rhs"))
        rule = build_quantizer(repository, mapping, design_sha256=design.sha256, calibration_inputs=args)
        tiles, (result,) = capture_tiles(design, mapping, directory / "pytorch", Matmul(), args, rule, count=1)
        for i, key in enumerate(("lhs_fp8", "rhs_fp8")):
            np.testing.assert_array_equal(np.concatenate([tile[i] for tile in tiles], 1), data[key], strict=True)
        np.testing.assert_array_equal(tiles[-1][2], data["result_bf16"], strict=True)
        np.testing.assert_array_equal(result.view(np.uint16), data["restored_bf16"], strict=True)
