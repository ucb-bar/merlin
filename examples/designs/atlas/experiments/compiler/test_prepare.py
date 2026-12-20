import json
from pathlib import Path

from prepare import staged_config

from merlin.agent import stages
from merlin.agent.architect import hidden_paths
from merlin.agent.config import load_config


def test_performance_inherits_functional_gates_and_confirms_on_held_out_rtl(tmp_path):
    here = Path(__file__).parent
    for name in ("instructions.md", "task.md", "grader"):
        (tmp_path / name).symlink_to((here / name).resolve())
    functional = json.loads((here / "run.json").read_text())
    path = tmp_path / "staged.json"
    path.write_text(json.dumps(staged_config(functional)))
    base = load_config(path, run_dir=tmp_path / "run")
    assert tmp_path / ".env" in hidden_paths(base)
    plan = stages.load(path, base)
    first, perf = plan.stages
    assert functional["budget"]["max_rounds"] == 1 and "stages" not in functional
    assert plan.gates(first) == plan.gates(perf) == ["format", "penguin"]
    assert first.confirm == ("rtl-admit",) and plan.tier(first.confirm[0]).final
    assert perf.arms == perf.generations == len(perf.focus) == 3
    assert perf.objective.metric == "speedup" and perf.objective.min_gain == .02
    assert plan.tier(perf.objective.tier).measure
    confirm, = perf.confirm
    assert plan.tier(confirm).final and confirm not in perf.tiers


def test_placed_performance_requires_qualification_and_separate_confirmation(tmp_path):
    from prepare import placed_stages

    here = Path(__file__).parent
    for name in ("instructions.md", "task.md", "grader"):
        (tmp_path / name).symlink_to((here / name).resolve())
    functional = json.loads((here / "run.json").read_text())
    gate = functional["grader"]["tiers"][-1]
    gate["argv"] = ["{python}", "placed.py"]
    functional["grader"]["tiers"].append(dict(gate, name="qualification", final=True,
                                              argv=[*gate["argv"], "--qualification"]))
    path = tmp_path / "staged.json"
    path.write_text(json.dumps(placed_stages(functional, evaluation=("heldout", "workload"))))
    plan = stages.load(path, load_config(path, run_dir=tmp_path / "run"))
    first, perf = plan.stages
    assert plan.gates(first) == plan.gates(perf) == ["format", "penguin"]
    assert first.confirm == ("qualification",) and perf.confirm == ("confirm",)
    assert plan.tier("confirm").final and "--qualification" in plan.tier("confirm").argv
    assert perf.objective.metric == "speedup" and perf.objective.min_gain == .02
    assert plan.tier(perf.objective.tier).measure and perf.experiment["feedback_level"] == "profile"
    for name in ("heldout", "workload"):
        assert plan.tier(name).final and plan.tier(name).argv[-1] == f"--{name}"
        assert all(name not in stage.tiers and name not in stage.confirm for stage in plan.stages)


def test_shared_schedule_reaches_atlas_isa_in_isolated_starter(tmp_path):
    """Test the pinned LSU gap and DELAY immediate without compiling a workload."""
    import subprocess
    import sys

    from prepare import ATLAS, HERE, add_shared_schedule, placed_stages

    from merlin.common.digest import sha256_file
    from merlin.contracts import load_design
    from merlin.contracts.dialects.machine import encode_word_stream
    from merlin.contracts.isa import decode
    from merlin.oot.repository import layout, scaffold
    from merlin.oot.repository.manifest import ENCODED_ISA, IFACE

    starter = tmp_path / "starter"
    spec = ATLAS / "spec"
    scaffold.create(starter, target="atlas", flavor="xdsl", levels=["tile", "isa"],
                    design=spec, input=IFACE, output=ENCODED_ISA)
    assert not (starter / "conversion/timing.py").exists()
    functional = json.loads((HERE / "run.json").read_text())
    (tmp_path / "instructions.md").write_text((HERE / "instructions.md").read_text())
    add_shared_schedule(tmp_path, functional)
    assert staged_config(functional)["workspace_template"] == placed_stages(functional)["workspace_template"] == "starter"
    assert "materialize_timing_plan" in (tmp_path / "instructions.md").read_text()
    files = json.loads((tmp_path / "scheduling.json").read_text())["files_sha256"]
    assert all(sha256_file(starter / name) == digest for name, digest in files.items())
    assert layout.check(starter).ok
    script = """
import sys
sys.modules["merlin"] = None
sys.path.insert(0, "tools")
import _repo
_repo.install()
from atlas_mlir.conversion import timing as t
from atlas_mlir.conversion.ir import EncodedAccess, Kernel, call
from atlas_mlir.dialect.isa import machine as isa
from atlas_mlir.dialect.timing import get_dialect
from xdsl.context import Context
from xdsl.dialects.builtin import Builtin, IntegerAttr, ModuleOp
from xdsl.parser import Parser

# The one loaded register stays busy until cycle 35. Fill one free slot with ADDI.
load = call("vload", destination=2, rs1=0, immediate=0)
store = call("vstore", source=2, rs1=0, immediate=256)
add = call("addi", rd=1, rs1=0, immediate=1)
block = Kernel("lsu", (), (load, store, add))
def project(op):
    if op.instr == "delay":
        return t.TimedEffects("delay", op.arg("cycles").value + 1)
    if op == add:
        return t.TimedEffects("addi", 1)
    reg = EncodedAccess("mreg", 2048, 1024, writes=op == load)
    return t.TimedEffects(op.instr, 35, (t.TimedAccess(reg, 0, 35),))

model = dict(model_identity="LSU fixture", clock="scalar")
plan = t.make_timing_plan(block, (0, 35, 1), drain=70, overlaps=[(0, 2, "require")], **model)
ctx = Context()
ctx.load_dialect(Builtin)
ctx.load_dialect(get_dialect())
plan = Parser(ctx, str(ModuleOp([plan]))).parse_module().body.block.first_op
emission = t.materialize_timing_plan(block, plan, project=project, capacities={}, **model,
    issue_gap=lambda op: op.arg("cycles").value + 1 if op.instr == "delay" else 1,
    delay=lambda slots: (call("delay", cycles=slots - 1),))
ops = [isa.Start.create(result_types=[isa.State()])]
for op in emission.kernel.body:
    attrs = {"word_" + k: IntegerAttr(v.value, isa.U64) for k, v in op.args}
    kind = getattr(isa, "Inst_" + op.instr)
    ops.append(kind.create(operands=[ops[-1].results[0]], result_types=[isa.State()], attributes=attrs))
module = ModuleOp(ops)
isa.verify_stream(module, isa.catalog)
print(module)
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=starter, check=True,
                            stdout=subprocess.PIPE, text=True)
    design = load_design(spec)
    image = encode_word_stream(design, result.stdout)
    decoded = [decode(design.isa["instructions"], int.from_bytes(image[i:i + 4], "little"))
               for i in range(0, len(image), 4)]
    assert [op for op, _ in decoded] == ["VLOAD", "ADDI", "DELAY", "VSTORE", "DELAY"]
    assert [args["cycles"] for op, args in decoded if op == "DELAY"] == [32, 33]


def test_core_must_match_extracted_firrtl(tmp_path):
    import pytest
    from prepare import build_core

    fir = tmp_path / "AtlasCore.fir"
    fir.write_text("unrelated circuit")
    (tmp_path / "facts").mkdir()
    facts = {"top": "AtlasCore", "inputs": {"firrtl": {"sha256": "0" * 64}}}
    (tmp_path / "facts/facts.json").write_text(json.dumps(facts))
    with pytest.raises(ValueError, match="differs from the extracted RTL facts"):
        build_core(tmp_path, fir)


def test_timing_windows_keep_depth_and_shared_sources():
    from merlin.testgen.workload.study_panel import _cover, _window_cost, window_indices

    assert list(window_indices(50, 32)) == [1]
    assert list(window_indices(96, 32, reuse=True)) == [0, 1]
    assert list(window_indices(65, 32, complete=True)) == [0, 1, 2]
    # Two K tiles, a shared activation, two weights and two BF16 outputs.
    assert _window_cost([(7, 33, 61)] * 2, (32, 32, 32), complete=False, reuse=False) == (4, 10 * 1024)
    # The two sides of a host boundary can reuse the same storage.
    assert _window_cost([(7, 32, 33), (7, 33, 32)], (32, 32, 32),
                        complete=True, reuse=False) == (4, 7 * 1024)
    rows = {"single": {"covers": ["depth"], "cost": 4}, "pair": {"covers": ["depth", "shared"], "cost": 5}}
    assert _cover(rows, ["shared", "depth", "absent"]) == {"selected": ["pair"], "uncovered": ["absent"]}


def test_synthetic_grids_cross_real_boundaries_without_repeating_programs():
    import pytest
    from performance import ATLAS, _shapes

    from merlin.contracts import load_design
    from merlin.testgen.workload.study_panel import synthetic_cases

    design = load_design(ATLAS / "spec")
    constants = design.configuration["constants"]
    m, n, k = design.software["mappings"]["mxu1_matmul"]["tile"]
    geometry = {"tile_mkn": (m, k, n), "storage_bytes": constants["VMEM_BYTES"]}
    public, held = _shapes(design, geometry)
    assert len(public) == 5 and len(held) == 2
    assert len({row["grid_mkn"] for row in (*public.values(), *held.values())}) == 7
    assert public["reduction"]["cost"] * 2 == constants["MREGS"] + 2
    assert public["shared_lhs"]["grid_mkn"] == (1, 8, 2)
    assert public["shared_rhs_tail"]["grid_mkn"] == (2, 8, 1)
    assert all(d % t for d, t in zip(public["shared_rhs_tail"]["shape_mkn"], (m, k, n), strict=True))
    assert public["dma_wrap"]["grid_mkn"][2] == constants["DMA_CHANNELS"] + 1
    assert public["bank_capacity"]["cost"] * m * k == constants["VMEM_BANK_BYTES"] + m * k
    with pytest.raises(ValueError, match="repeats"):
        synthetic_cases(geometry, {"full": (m, k, n), "padding": (m - 1, k, n)})
    with pytest.raises(ValueError, match="storage capacity"):
        _shapes(design, {**geometry, "storage_bytes": public["bank_capacity"]["padded_storage_bytes"] - 1})


def test_synthetic_probe_checks_bf16_rounding_between_k_panels():
    import numpy as np
    import pytest
    from performance import _operands

    from merlin.contracts.numerics.anchored import anchored_tile

    fp8 = pytest.importorskip("ml_dtypes").float8_e4m3fn
    a, w = _operands((2, 65, 2), 32, np.random.default_rng(7))
    assert a[0] @ w[:, 0] == 1
    # Preserve the tail and let the tile oracle round away +1 before cancellation.
    lhs = np.pad(a[0], (0, 31)).astype(fp8).reshape(3, 32)
    rhs = np.pad(w[:, 0], (0, 31)).astype(fp8).reshape(3, 32)
    partial = ()
    for x, y in zip(lhs, rhs, strict=True):
        partial = (anchored_tile(x.tobytes(), y.tobytes(), *partial, m=1, k=32, n=1),)
    assert partial == (bytes(2),)


def test_capture_drives_shared_activations_and_host_boundary():
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from merlin.testgen.workload.study_panel import _bridge, _candidates, _select
    from merlin.verification import reference

    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert

    class Products(torch.nn.Module):
        def forward(self, x, w, u, q, k, v, mask):
            scores = q.bmm(k)
            return x @ w, x @ u, ((scores + mask) * .25).softmax(-1).bmm(v)

    shapes = [(7, 33), (33, 61), (33, 61), (2, 5, 4), (2, 4, 33), (2, 33, 4), (2, 5, 33)]
    rng = torch.Generator().manual_seed(0)
    args = tuple(torch.randn(*shape, generator=rng) for shape in shapes)
    source = convert(torch.export.export(Products(), args), args)
    program = SimpleNamespace(module=source.module, name="probe")
    candidates = _candidates([("phase", program, 2)], (32, 32, 32), 65536)
    _, cover = _select(candidates)
    selected = [candidates[key] for key in cover["selected"]]
    assert len(selected) == 2
    dense, = [row for row in selected if row["shared_lhs"]]
    assert dense["tails"] == ["m", "k", "n"] and dense["cost"] == 4
    pair, = [row for row in selected if row["host_boundary"]]
    record, replay = _bridge(program, *pair["source_operations"])
    reference.evaluate(source.module, [arg.numpy() for arg in args], substitute=lambda op, i, r, env: record(i, r, env))
    np.testing.assert_allclose(replay(np.zeros((5, 33))), (args[-1][0] * .25).softmax(-1).numpy(), atol=1e-7)
    pair["window_fits"] = False
    with pytest.raises(ValueError, match="batched-chain"):
        _select(candidates)


def test_two_padded_products_retain_k_and_reuse_the_lhs(tmp_path):
    import numpy as np
    import pytest
    from performance import ATLAS, _capture

    from merlin.contracts import load_design
    from merlin.verification.numerical import load_program

    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.contract_tile")

    def quantize(x):
        return x.to(torch.float8_e4m3fn).view(torch.uint8), 0

    def product(a, w, **kwargs):
        # Small integer products are exact in both FP32 and BF16 across this K boundary.
        x, y = (v.view(torch.float8_e4m3fn).float() for v in (a, w))
        return (x @ y.T).bfloat16().view(torch.uint16)

    a = np.ones((7, 33), np.float32)
    w = np.ones((33, 61), np.float32)
    record, _ = _capture(load_design(ATLAS / "spec"), tmp_path, "probe", [(a, w), (a, 2*w)], quantize, product)
    assert record["tiles"] == 4 and record["retained"] == 2
    data = load_program(tmp_path / "bundle", "probe", io_only=True)
    assert len(data.arguments) == 6
    for expected, result in zip((33, 66), data.goldens, strict=True):
        np.testing.assert_array_equal(result, np.pad(np.full((7, 29), expected), ((0, 25), (0, 3))))
