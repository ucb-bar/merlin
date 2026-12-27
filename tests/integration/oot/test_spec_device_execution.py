"""Provisioned device CI. Exercise two distinct row tiles sharing a weight panel."""

import json
import os
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.oot.designs import backend_source, shipped
from merlin.oot.engines.declarations import level


pytestmark = pytest.mark.skipif(
    os.getenv("MERLIN_DEVICE_CI") != "1",
    reason="set MERLIN_DEVICE_CI=1 with the external compilers and simulators provisioned",
)


def _capture(design, cases, work):
    """Capture a real projection, then verify the bound panels against their CPU goldens."""
    import torch

    from merlin.testgen.workload.contraction_case import build
    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Projection(torch.nn.Module):
        def forward(self, activation, weight):
            return activation @ weight

    matrix = cases.matrix
    mxq = Path(os.environ["MERLIN_PREP_MXQ"]) if cases.requires_mxq else None
    rng = torch.Generator().manual_seed(matrix["seed"])
    inputs = (
        torch.randn(matrix["m"], matrix["k"], generator=rng) / 4,
        torch.randn(matrix["k"], matrix["n"], generator=rng) / 4,
    )
    model = Projection().eval()
    saved = work / "torch"
    saved.mkdir()
    torch.export.save(torch.export.export(model, inputs), saved / "program.pt2")
    package_cases(design, work / "source", [("forward", saved, inputs, [model(*inputs).numpy()])])

    witness = build(
        design, work / "source/bundle", work / "witness",
        program="forward", mapping=matrix["mapping"], region="matmul_0", mxq=mxq,
    )
    assert witness["verification"]["programs"][0]["interface"]["dispatches"] == {design.name: 2}
    assert len({row["activation_source_sha256"] for row in witness["panels"]}) == 2
    bound = work / "witness/bound"
    reference = json.loads((bound / "verification.json").read_text())["shared_rhs"]
    assert reference["ok"] and reference["outputs_bit_exact"] == [True, True]
    assert reference["cpu_golden_bit_exact"] == [True, True]
    case = ("matrix", bound / "lowered/shared_rhs/interface.mlir", bound / "bundle", "shared_rhs")
    return case, witness


def _panels():
    """Provisioned compilers stay outside the evaluator. Select by simulator interface."""
    for directory in shipped():
        sims = directory / "sims/cycle-approx.json"
        if sims.is_file():
            suite = json.loads(sims.read_bytes()).get("evaluation", {}).get("suite")
            if suite in {"profiled-panels", "image-panels"}:
                yield pytest.param(directory, suite, id=directory.name)


@pytest.mark.parametrize(("directory", "suite"), tuple(_panels()))
def test_projection_executes_on_device(directory, suite, tmp_path):
    from merlin.oot.grading import image_panel, rv64_panel
    from merlin.testgen.workload.corpus_cases import derive

    spec = directory / "spec"
    design = load_design(spec)
    cases = derive(design)
    assert cases.matrix, "declare a matrix workload to exercise the device"
    case, witness = _capture(design, cases, tmp_path)
    compiler = backend_source(design.name)
    panel = tmp_path / "panel.json"
    sims = directory / "sims"
    option = level(sims, "cycle-approx").options[0]
    if suite == "profiled-panels":
        rv64_panel.create_panel(spec, [(*case, option.name)], panel)
        verdict = rv64_panel.grade(compiler, panel, sims, tmp_path / "exec", design=spec)
    else:
        runner = Path(os.environ["MERLIN_IMAGE_RUNNER"])
        checker = Path(os.environ["MERLIN_IMAGE_CHECKER"])
        assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
        image_panel.create_panel(spec, runner, [case], panel)
        verdict = image_panel.grade(compiler, panel, spec, checker, runner, tmp_path / "exec")
    assert verdict["passed"], verdict["checks"]
    row = verdict["cases"]["matrix"]
    assert row["cycles"] > 0
    if suite == "profiled-panels":
        assert row["engine_build"]["pinned"]
        activity = row["profile"]["busy_cycles"]
    else:
        assert row["completed"] and row["memory_exact"] and not row["interlocked"]
        assert row["model"]["numerics"] == "rtl"
        assert row["model"]["stop"] == "halt" and row["model"]["instructions"] > 0
        m, _, n = witness["tile_mkn"]
        mapping = design.software["mappings"][cases.matrix["mapping"]]
        result = design.numerics["reductions"][mapping["reduction"]]["result"]
        bits = design.numerics["formats"][result]["bits"]
        stored = sum(event["bytes"] for event in row["model"]["dma"] if event["op"] == "store")
        assert stored * 8 == len(witness["panels"]) * m * n * bits
        activity = row["model"]["utilization"]
    compute = tuple(option.run["units"]["compute"])
    assert any(value > 0 for name, value in activity.items() if name.startswith(compute))
