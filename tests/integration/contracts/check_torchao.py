"""Exercise an OOT TorchAO hook in a fresh model2MLIR frontend process."""

import sys
from pathlib import Path
from runpy import run_path

import torch
from m2m.api import convert
from m2m.quantize.authored import rewrite

from merlin.common.digest import write_pretty_json
from merlin.compiler.pipeline import lower, write
from merlin.contracts import load_design
from merlin.oot.repository.hooks import admit_recipe
from merlin.oot.repository.quantization import schemes_for
from merlin.testgen.quantization.floating import _golden, _inputs, write_capture
from merlin.verification.reference import evaluate, parse
from merlin.verification.tile import evaluator, exact_words


class Product(torch.nn.Module):
    def forward(self, lhs, rhs):
        return lhs @ rhs


def check(oot, mapping, directory):
    hook = run_path(str(oot / "frontend/torchao_quantizer.py"))
    design = load_design(oot / "frontend/spec")
    profile = hook["profile"](mapping)
    if mapping == "mxu0_matmul":
        a, w = _inputs(profile["cast"])
        args = torch.from_numpy(a), torch.from_numpy(w.T.copy())
        words = _golden((a, w), profile["cast"])[2]
        expected = torch.from_numpy(words).view(torch.bfloat16)
        quantizer = hook["quantizer"](mapping)
    else:
        # The first K panel rounds 256 + 1 to 256 before the final +/-256.
        # Scale the operands inversely so an identity-scale cast would saturate.
        m, n, k = design.software["mappings"][mapping]["tile"]
        a, b = torch.zeros(m, k + 1), torch.zeros(k + 1, n)
        a[:, 0], a[:, 1], a[:, -1] = 16, 1, 16
        b[0], b[1], b[-1], b[-1, 1::2] = 16, 1, -16, 16
        args = a * 64, b / 64
        expected = torch.zeros(m, n, dtype=torch.bfloat16)
        expected[:, 1::2] = 512
        schemes = schemes_for(oot, design)
        assert not admit_recipe(schemes, profile["tile_recipe"])
        assert admit_recipe(schemes, profile["recipe"])
        quantizer = hook["quantizer"](mapping, calibration_inputs=args)

    graph, sites = rewrite(torch.export.export(Product(), args), quantizer)
    assert [site["status"] for site in sites] == ["replaced"]
    directory.mkdir(parents=True)
    write_pretty_json(directory / "annotations.json", sites)
    exported = torch.export.export(graph, args)
    torch.export.save(exported, directory / "deployed.pt2")
    saved = torch.export.load(directory / "deployed.pt2")
    assert torch.equal(saved.module()(*args).view(torch.uint16), expected.view(torch.uint16))
    converted = convert(exported, args)
    converted.module.verify()
    assert not converted.opaque_calls
    bundle = directory / "bundle"
    write_capture(bundle, "product", converted, (expected,), recipe=profile["recipe"])
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    options = {"tile_recipe": profile["recipe"], "elements": frozenset({"bf16", "f8E4M3FN"})}
    result, = lower(bundle, [design], plan, **options)
    interface = directory / "interface"
    write([result], interface, plan)
    replay, = lower(bundle, [design], interface / "selected-plan.json", **options)
    assert replay.text == result.text
    search = result.dispatch_search
    assert search["bound_tile_count"] == (1 if mapping == "mxu0_matmul" else 2)
    if mapping == "mxu1_matmul":
        assert [edge["kind"] for edge in search["tile_reuse_candidates"]] == ["retain_rounded_partial"]
    for text in (converted.mlir_text, result.text):
        actual, = evaluate(parse(text), [x.numpy() for x in args], evaluate_bound=evaluator([design]))
        assert exact_words(actual.view("uint16"), expected.view(torch.uint16).numpy())


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
