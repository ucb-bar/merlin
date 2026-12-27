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
    path.write_text(json.dumps(placed_stages(functional, evaluation=("heldout", "sweep", "workload"))))
    plan = stages.load(path, load_config(path, run_dir=tmp_path / "run"))
    first, perf = plan.stages
    assert plan.gates(first) == plan.gates(perf) == ["format", "penguin"]
    assert first.confirm == ("qualification",) and perf.confirm == ("confirm",)
    assert plan.tier("confirm").final and "--qualification" in plan.tier("confirm").argv
    assert perf.objective.metric == "speedup" and perf.objective.min_gain == .02
    assert plan.tier(perf.objective.tier).measure and perf.experiment["feedback_level"] == "profile"
    for name in ("heldout", "sweep", "workload"):
        assert plan.tier(name).final and plan.tier(name).argv[-1] == f"--{name}"
        assert all(name not in stage.tiers and name not in stage.confirm for stage in plan.stages)
    path.write_text(json.dumps(placed_stages(functional, soc=True)))
    plan = stages.load(path, load_config(path, run_dir=tmp_path / "run"))
    first, perf = plan.stages
    assert first.confirm == ("qualification",)
    assert perf.objective.tier == "soc-speed" and perf.confirm == ("confirm", "soc-confirm")
    assert plan.tier("soc-speed").measure and plan.tier("soc-confirm").final
    for tier in ("speed", "confirm"):
        assert list(plan.tier("soc-" + tier).argv) == [*plan.tier(tier).argv, "--soc"]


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

# m2 stays busy until cycle 35. m34 can write the same bank once the load drains.
load = call("vload", destination=2, rs1=0, immediate=0)
scale = call("vmul_bf16", destination=34, lhs=8, rhs=10)
store = call("vstore", source=2, rs1=0, immediate=256)
add = call("addi", rd=1, rs1=0, immediate=1)
def project(op):
    if op.instr == "delay":
        return t.TimedEffects("delay", op.arg("cycles").value + 1)
    if op == add:
        return t.TimedEffects("addi", 1)
    if op == scale:
        return t.TimedEffects("scale", 66, resources=(t.ResourceUse("write2", 2, 34), t.ResourceUse("write3", 34, 66)))
    reg = EncodedAccess("mreg", 2048, 1024, writes=op == load)
    ports = (t.ResourceUse("write2", 3, 35),) if op == load else ()
    return t.TimedEffects(op.instr, 35, (t.TimedAccess(reg, 0, 35),), ports)

model = dict(model_identity="LSU fixture", clock="scalar")
resources = {"write2": 1, "write3": 1}
conflict = Kernel("ports", (), (load, scale))
auto = t.schedule_fixed_block(conflict, project=project, capacities=resources, issue_gap=lambda op: 1, **model)
assert t.verify_timing_plan(conflict, auto, project=project, capacities=resources, **model)[0] == (0, 33)

# Fill one free slot in the load-to-store gap with ADDI.
block = Kernel("lsu", (), (load, store, add))
plan = t.make_timing_plan(block, (0, 35, 1), drain=70, overlaps=[(0, 2, "require")], **model)
ctx = Context()
ctx.load_dialect(Builtin)
ctx.load_dialect(get_dialect())
plan = Parser(ctx, str(ModuleOp([plan]))).parse_module().body.block.first_op
emission = t.materialize_timing_plan(block, plan, project=project, capacities=resources, **model,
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


def test_vector_boundaries_use_one_selected_commit_per_lane(tmp_path):
    import numpy as np
    import pytest
    from prepare import ATLAS, MAPPING, vector_boundaries

    from merlin.compiler.discovery.virtual import ordered_regions
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import COMMIT, DISPATCH, verify
    from merlin.contracts import load_design

    pytest.importorskip("m2m.api")
    design = load_design(ATLAS / "spec")
    cases = list(vector_boundaries(design, tmp_path, 13))
    assert {name for name, *_ in cases} == {"bf16_bias", "bf16_subtract", "bf16_scale", "bf16_relu"}
    for name, interface, bundle, program, options in cases:
        assert (bundle / "programs" / program / "program.pt2").is_file()
        assert options["plan"].is_file() and "score_group" not in options
        module = ir.parse(interface.read_text())
        verify(module, [design])
        dispatch, = (op for op in module.walk() if ir.op_name(op) == DISPATCH)
        commit, _ = dispatch.regions[0].block.ops
        assert ir.op_name(commit) == COMMIT
        assert [v.data for v in commit.attributes["epilogue"]] == [name.removeprefix("bf16_")]
        if name != "bf16_relu":
            source = ir.parse((bundle / "programs" / program / "model.mlir").read_text())
            values = np.full((32, 32), 0x7f7f, np.uint16)
            column = np.full(32, 0xff7f if name == "bf16_subtract" else 0x7f7f, np.uint16)
            found = ordered_regions(design, source, [values, column], [MAPPING])
            assert not found["regions"] and "overflow" in found["refusals"][-1]["reason"]
            column.fill(0x3f80)
            assert ordered_regions(design, source, [values, column], [MAPPING])["regions"]
            if name == "bf16_scale":
                # The FP32 product is finite but rounds to BF16 infinity.
                values.fill(0x3f81)
                column.fill(0x7f7e)
                assert not ordered_regions(design, source, [values, column], [MAPPING])["regions"]


def test_timing_windows_keep_depth_and_shared_sources():
    from merlin.testgen.workload.study_panel import _cover, _window_cost, window_indices

    assert list(window_indices(50, 32)) == [1]
    assert list(window_indices(65, 32, reuse=True)) == [1, 2]
    assert list(window_indices(96, 32, reuse=True)) == [0, 1]
    assert list(window_indices(65, 32, complete=True)) == [0, 1, 2]
    # Two K tiles, a shared activation, two weights and two BF16 outputs.
    assert _window_cost([(7, 33, 61)] * 2, (32, 32, 32), complete=False) == (4, 10 * 1024)
    assert _window_cost([(7, 33, 61)], (32, 32, 32), complete=False, reuse_columns=True) == (4, 10 * 1024)
    # The two sides of a host boundary can reuse the same storage.
    assert _window_cost([(7, 32, 33), (7, 33, 32)], (32, 32, 32),
                        complete=True) == (4, 7 * 1024)
    rows = {"single": {"covers": ["depth"], "cost": 4}, "pair": {"covers": ["depth", "shared"], "cost": 5}}
    assert _cover(rows, ["shared", "depth", "absent"]) == {"selected": ["pair"], "uncovered": ["absent"]}


def test_synthetic_grids_cross_real_boundaries_without_repeating_programs():
    import pytest
    from performance import ATLAS, _attention_shapes, _shapes

    from merlin.contracts import load_design
    from merlin.testgen.workload.study_panel import synthetic_cases

    design = load_design(ATLAS / "spec")
    constants = design.configuration["constants"]
    m, n, k = design.software["mappings"]["mxu1_matmul"]["tile"]
    geometry = {"tile_mkn": (m, k, n), "storage_bytes": constants["VMEM_BYTES"]}
    public, held = _shapes(design, geometry)
    assert len(public) == 8 and len(held) == 2
    assert len({row["grid_mkn"] for row in (*public.values(), *held.values())}) == 10
    assert public["scaled"]["grid_mkn"] == (2, 2, constants["VMEM_BANKS"])
    assert public["pair_pressure"]["grid_mkn"][2] * 2 == constants["MREG_BANKS"]
    assert held["grid_tail"]["grid_mkn"] == (2, 2, constants["DMA_CHANNELS"] + 1)
    assert all(d % t for d, t in zip(held["grid_tail"]["shape_mkn"], (m, k, n), strict=True))
    for row in (public["scaled"], public["dma_wrap"], public["pair_pressure"], held["grid_tail"]):
        rows, depth, columns = row["grid_mkn"]
        assert row["role"] == "qk"
        inputs = (rows * m + columns * n) * depth * k
        assert row["padded_storage_bytes"] == inputs + (rows * columns + 1) * 2 * m * n
    assert public["partial"]["shape_mkn"] == (m, k + 1, n)
    assert public["reduction"]["cost"] * 2 == constants["MREGS"] + 2
    panel = {**geometry, "kind": "development", "quantization": {"softmax": "bf16_tree32_q12"}}
    short, pressure = _attention_shapes(design, panel, True)
    assert pressure == ("attention_pressure", 1, m, 2 * k, constants["MREGS"] // 2 * n)
    assert list(_attention_shapes(design, panel, False)) == [short]
    assert not list(_attention_shapes(design, {**panel, "kind": "sweep"}, True))
    assert not list(_attention_shapes(design, {**panel, "quantization": {}}, False))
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

    from merlin.testgen.workload.study_panel import (
        _bridge,
        _candidates,
        _select,
    )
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
    inputs = [arg.numpy() for arg in args]
    pair, = [row for row in selected if row["host_boundary"]]
    record, replay, external = _bridge(program, *pair["source_operations"])
    reference.evaluate(source.module, inputs, substitute=lambda op, i, r, env: record(i, r, env))
    mask, = external
    np.testing.assert_array_equal(mask, inputs[-1])
    np.testing.assert_allclose(replay(np.zeros((5, 33))), (args[-1][0] * .25).softmax(-1).numpy(), atol=1e-7)
    pair["window_fits"] = False
    with pytest.raises(ValueError, match="batched-chain"):
        _select(candidates)


def test_logical_sweep_keeps_tail_obligations_on_shared_grids():
    from performance import _sweep

    cases = _sweep({"tile_mkn": (32, 32, 32), "storage_bytes": 2**20})
    assert len(cases) == 40
    assert len({row["grid_mkn"] for row in cases.values()}) == 8
    assert cases["sweep_33x34x35"]["cost"] == 8
    assert cases["sweep_31x31x31"]["cost"] == cases["sweep_32x32x32"]["cost"] == 1
    assert {1, 2, 4, 8, 16, 31, 32, 33, 63, 64, 65} <= {c["shape_mkn"][0] for c in cases.values()}


def test_prebound_cache_does_not_require_torchao(tmp_path, monkeypatch):
    from importlib import metadata

    import pytest
    from prepare import ATLAS, _inputs

    from merlin.contracts.io import load_design, write_design

    pytest.importorskip("m2m.api")
    write_design(load_design(ATLAS / "spec"), tmp_path / "spec")
    (tmp_path / "starter/frontend").mkdir(parents=True)
    for name in ("starter/global-opt/quantization/schemes.json", "facts/facts.json", "cca.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    version = metadata.version
    static = _inputs(tmp_path, performance=True, quantize=False)
    live = _inputs(tmp_path, performance=True, quantize=False, recipe="tile_dynamic")
    head = _inputs(tmp_path, performance=True, quantize=False, recipe="tile_vpu")
    assert static["quantization"]["recipe"] == "tensor"
    assert live["quantization"]["activation_rows"] == live["quantization"]["weight_rows"] == 32
    assert "softmax" not in live["quantization"] and head["quantization"]["softmax"] == "bf16_tree32_q12"
    assert static != live

    def installed(name):
        if name == "torchao":
            raise metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(metadata, "version", installed)
    assert "torchao" not in _inputs(tmp_path, quantize=False)["packages"]
    with pytest.raises(metadata.PackageNotFoundError, match="torchao"):
        _inputs(tmp_path)


def test_cached_inputs_are_checked_and_per_split(tmp_path, monkeypatch):
    import os

    import pytest
    from prepare import _cached

    monkeypatch.setenv("MERLIN_CACHE", str(tmp_path / "cache"))
    built = []

    def build(root):
        built.append(root)
        (root / "grader").mkdir()
        (root / "grader/interface.mlir").write_text("module {}")
        record = {"schema": "merlin.lowering", "bundle": str(root / "bundle")}
        (root / "grader/lowering.json").write_text(json.dumps(record))

    def materialize(tier="development", seed=1, parent="a"):
        kit = tmp_path / f"kit-{len(built)}-{tier}-{parent}-{seed}"
        _cached(kit, tier, {"seed": seed, "parent": parent}, build)
        assert (kit / "grader/interface.mlir").read_text() == "module {}"
        record = json.loads((kit / "grader/lowering.json").read_text())
        assert (kit / "grader" / record["bundle"]).resolve() == kit / "bundle"
        return json.loads((kit / "grader" / f"{tier}-cache.json").read_text())["key"]

    key = materialize()
    assert key == materialize() and len(built) == 1
    assert len({key, materialize("qualification"), materialize(seed=2), materialize(parent="b")}) == 4
    path = tmp_path / "cache/tests" / key / "data/grader/interface.mlir"
    stamp = path.stat()
    path.unlink()
    path.write_text("corrupted")
    assert path.stat().st_size == stamp.st_size
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match="inputs changed"):
        materialize()


def _timing_quantizer(tmp_path):
    from runpy import run_path

    import pytest
    from performance import ATLAS

    from merlin.oot.repository import scaffold
    from merlin.oot.repository.manifest import ENCODED_ISA, IFACE

    pytest.importorskip("m2m.quantize.authored")
    pytest.importorskip("torchao")
    spec = ATLAS / "spec"
    starter = tmp_path / "starter"
    scaffold.create(starter, target="atlas", flavor="xdsl", levels=["tile", "isa"],
                    design=spec, input=IFACE, output=ENCODED_ISA)
    return run_path(str(starter / "frontend/torchao_quantizer.py"))["quantizer"]


def test_two_padded_products_retain_k_and_reuse_the_lhs(tmp_path):
    import numpy as np
    import pytest
    from performance import ATLAS, _capture

    from merlin.contracts import load_design
    from merlin.verification.numerical import load_program

    torch = pytest.importorskip("torch")
    quantizer = _timing_quantizer(tmp_path)
    spec = ATLAS / "spec"
    a = np.ones((7, 33), np.float32)
    w = np.ones((33, 61), np.float32)
    # A maximum outside the selected tail must still determine the weight scale.
    w[0, 0] = 4.
    record, _ = _capture(load_design(spec), tmp_path, "probe", [(a, w), (a, 2*w)], quantizer,
                         stored_weights=(True, True), scale_budget=2048)
    assert record["tiles"] == 4 and record["retained"] == 2
    assert record["useful_macs"] == 2 * 7 * 33 * 29
    assert record["resident_inputs"] == [2, 3, 4, 5] and not record["restored"]
    source = torch.export.load(tmp_path / "pytorch/0/source.pt2")
    assert any(node.target == torch.ops.aten.matmul.default for node in source.graph.nodes)
    assert [r["exponents"] for r in record["windows"]] == [[-8, -6], [-8, -5]]
    data = load_program(tmp_path / "bundle", "probe", io_only=True)
    assert len(data.arguments) == 6
    for result in data.goldens:
        np.testing.assert_array_equal(result, np.pad(np.full((7, 29), 33 * 2**14), ((0, 25), (0, 3))))
    # Both factors must fit. The two outputs share an activation and have different weight grids.
    scaled, _ = _capture(load_design(spec), tmp_path / "pair", "probe", [(a, w), (a, 2*w)], quantizer,
                         stored_weights=(True, True), scale_budget=4096)
    assert scaled["restored"] and scaled["scale_bytes"] == 4096
    assert scaled["resident_inputs"] == [*record["resident_inputs"], 6, 7]
    data = load_program(tmp_path / "pair/bundle", "probe", io_only=True)
    for factor, result, power in zip(data.arguments[-2:], data.goldens, (0, 1), strict=True):
        np.testing.assert_array_equal(factor, np.full(32, 2. ** (power - 14)))
        np.testing.assert_array_equal(result, np.pad(np.full((7, 29), 33 * 2**power), ((0, 25), (0, 3))))
    grouped, _ = _capture(load_design(spec), tmp_path / "group", "probe", [(a, w)], quantizer, recipe="tile_static")
    assert grouped["windows"][0]["exponents"] == [-8, -8]
    # Adjacent columns share one live activation, including across the partial tile.
    pair, _ = _capture(load_design(spec), tmp_path / "columns", "probe", [(a, w)], quantizer, recipe="tile_static",
                       reuse_columns=True, stored_weights=(True,), scale_budget=4096)
    assert pair["useful_macs"] == 7 * 33 * 61
    assert [r["columns"] for r in pair["windows"]] == [[0, 32], [32, 61]]
    assert [r["exponents"] for r in pair["windows"]] == [[-8, -6], [-8, -8]]
    assert pair["resident_inputs"] == [2, 3, 4, 5, 6, 7]
    assert "prov.softmax" not in (tmp_path / "columns/placed/probe/interface.mlir").read_text()
    # Convolution reverses the operand roles. A skipped pixel still sets the
    # static input range, while the live scale observes just the used columns.
    for recipe, value in (("tile_static", 6), ("tile_dynamic", -8)):
        conv, _ = _capture(load_design(spec), tmp_path / recipe, "probe", [(w.T, a.T)], quantizer,
                           role="conv", recipe=recipe, input_peaks=[16384.], stored_weights=(True,), scale_budget=2048)
        assert conv["windows"][0]["exponents"] == [-8, value]
        assert conv["restored"] and conv["scale_bytes"] == 2048
        assert conv["resident_inputs"] == ([0, 1, 4] if recipe == "tile_static" else [0, 1])


def test_scale_exit_rejects_unbounded_and_misreported_factors(tmp_path, monkeypatch):
    import numpy as np
    import performance
    import pytest

    from merlin.contracts import load_design

    quantizer = _timing_quantizer(tmp_path)
    design = load_design(performance.ATLAS / "spec")
    a = np.array([[1024., 1024.]], np.float32)
    w = np.array([[1024.], [-1024.]], np.float32)
    record, _ = performance._capture(design, tmp_path / "large", "probe", [(a, w)], quantizer, scale_budget=2048)
    assert sum(record["windows"][0]["exponents"]) > 0
    assert not record["restored"] and record["scale_bytes"] == 0

    # Cancellation hides an incorrect multiplier from the output comparison.
    windows = performance._windows

    def wrong_scale(*args):
        tiles, output, (factor,) = windows(*args)
        assert not np.any(output)
        return tiles, output, [factor / 2]

    monkeypatch.setattr(performance, "_windows", wrong_scale)
    with pytest.raises(ValueError, match="authored multiplier"):
        performance._capture(design, tmp_path / "bad", "probe", [(a, w)], quantizer, scale_budget=2048)


def test_shared_scale_consumes_only_final_bound_readouts(tmp_path):
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from grader.placed import check_chains, compare_launches
    from performance import ATLAS, MAPPING, _capture

    from merlin.compiler.discovery.virtual import ordered_regions
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import DISPATCH, InterfaceError, verify
    from merlin.compiler.schedule.program import tile_plans
    from merlin.contracts import load_design
    from merlin.verification.numerical import load_program

    quantizer = _timing_quantizer(tmp_path)
    design = load_design(ATLAS / "spec")
    a = np.ones((7, 33), np.float32)
    w = np.ones((33, 61), np.float32)
    record, result = _capture(design, tmp_path, "head", [(a, w)], quantizer,
                              role="qk", recipe="tile_static", complete=True, scale_budget=2048)
    assert record["tiles"] == 4 and record["retained"] == 2
    assert record["restored"] and record["resident_inputs"] == []
    np.testing.assert_array_equal(result, a @ w)
    source = tmp_path / "placed/head/interface.mlir"
    placed = ir.parse(source.read_text())
    assert verify(placed, [design]) == {"dispatches": {"atlas": 6}, "contractions": {"atlas": 4}, "host_ops": 0}
    chain = [
        {"name": "VMATPUSH_W_MXU1", "fields": {"weight_slot": 0}},
        {"name": "VMATMUL_MXU1", "fields": {"weight_slot": 0, "accumulator": 0}},
        {"name": "VMATMUL_ACC_MXU1", "fields": {"weight_slot": 0, "accumulator": 0}},
        {"name": "VMATPOP_BF16_MXU1", "fields": {"accumulator": 0}},
    ]
    scale = {"name": "VMUL_BF16"}
    assert check_chains(placed, design, chain * 2 + [scale, scale])["scaled_readouts"] == 2
    joined, split = tile_plans(placed, design)
    assert joined[0].outputs == (0, 1)
    assert [group.inputs for group in split] == [(0, 1, 2, 3, 6), (0, 1, 4, 5, 6)]
    for group in split:
        assert check_chains(group.module, design, [*chain, scale])["scaled_readouts"] == 1

    def refuse(*args, **kwargs):
        raise RuntimeError("unsupported split image")

    # If the baseline cannot compile, the only known-good placement is the original.
    whole = SimpleNamespace(compile_sha256="f" * 64), None
    assert compare_launches(design, source, None, tmp_path, None, "a" * 64, 1, whole, refuse) == 1
    search = json.loads((tmp_path / "launch-search.json").read_text())
    assert search["status"] == "no_comparable_measurement" and search["selected"] == "2"
    assert "unsupported split image" in search["comparisons"][0]["refusal"]
    assert search["groups"][0]["outputs"] == [0, 1]
    with pytest.raises(ValueError, match="completed readout"):
        check_chains(placed, design, [scale] + chain * 2 + [scale])
    with pytest.raises(ValueError, match="missing a selected scale"):
        check_chains(placed, design, chain * 2 + [scale])
    block = ir.entry_function(placed).body.block
    first, second = [op for op in block.ops if ir.op_name(op) == DISPATCH]
    assert first.operands[1] is second.operands[1] is block.args[-1]
    first.operands = [block.insert_arg(first.operands[0].type, 0), first.operands[1]]
    with pytest.raises(InterfaceError, match="bound tile readout"):
        verify(placed, [design])

    model = ir.parse((tmp_path / "bundle/programs/head/model.mlir").read_text())
    data = load_program(tmp_path / "bundle", "head", io_only=True)
    args = [x.view(np.uint8) for x in data.arguments[:-1]] + [data.arguments[-1].view(np.uint16)]
    assert len(ordered_regions(design, model, args, [MAPPING])["regions"]) == 2
    for value in (0x4000, 0x7fc0):  # Scaling up or a NaN needs a different numerical proof.
        args[-1] = np.full(32, value, np.uint16)
        assert not ordered_regions(design, model, args, [MAPPING])["regions"]


def test_connected_attention_requires_device_normalization_and_live_inputs(tmp_path):
    import numpy as np
    import pytest
    from grader.placed import check_chains
    from performance import ATLAS, MAPPING, capture_head, source_mask

    from merlin.compiler.frontend import ir
    from merlin.contracts import load_design
    from merlin.contracts.numerics.recipes import scaled_recipe
    from merlin.oot.repository import hooks
    from merlin.verification.numerical import load_program

    quantizer = _timing_quantizer(tmp_path)
    design = load_design(ATLAS / "spec")
    recipe = scaled_recipe(design, MAPPING, recipe="tile_vpu")
    rng = np.random.default_rng(42)
    q, kt, v = (rng.standard_normal(shape, dtype=np.float32) for shape in ((7, 64), (64, 33), (33, 32)))
    mask = rng.random((7, 33)) < .75
    mask[:, -1] = True
    with pytest.raises(ValueError, match="mask"):
        source_mask([np.ones_like(mask, np.float32)], None, mask.shape, 64)
    with pytest.raises(ValueError, match="key per row"):
        capture_head(design, tmp_path, "head", quantizer, recipe, q, kt, v, np.zeros_like(mask))
    record = capture_head(design, tmp_path, "head", quantizer, recipe, q, kt, v, mask)
    assert record["tiles"] == 6 and record["retained"] == 3
    assert record["useful_macs"] == 7 * 33 * (64 + 32)
    assert record["payload_bytes"] == 18 * 1024
    assert 0 < record["fp32_comparison"]["rel_l2"] < .1
    data = load_program(tmp_path / "bundle", "head", io_only=True)
    # Q (2), K (4), V (2), two mask panels and two scale columns. No probabilities.
    assert len(data.arguments) == 12 and len(data.goldens) == 1
    module = ir.parse((tmp_path / "placed/head/interface.mlir").read_text())
    authored = ir.parse((tmp_path / "pytorch/program.mlir").read_text())
    # A module-wide tag belongs only to the isolated packed device region.
    assert "prov.softmax" not in authored.attributes
    assert module.attributes["prov.softmax"].data == recipe["softmax"]
    # The repository must opt in before Merlin can place the BF16 exits.
    repo = tmp_path / "starter"
    with pytest.raises(ValueError, match="C06"):
        hooks.lower(repo, tmp_path / "bundle", [design], tmp_path / "undeclared")
    manifest = repo / "merlin-oot.json"
    raw = json.loads(manifest.read_text())
    raw["accepts"].append("dispatch_ordered")
    manifest.write_text(json.dumps(raw))
    automatic = tmp_path / "automatic"
    report = hooks.lower(repo, tmp_path / "bundle", [design], automatic)
    assert report["ok"] and report["programs"]["head"]["forms"] == {"dispatch_tile": 6, "dispatch_ordered": 3}
    assert (automatic / "head/interface.mlir").read_bytes() == (tmp_path / "placed/head/interface.mlir").read_bytes()
    replay = tmp_path / "replay"
    report = hooks.lower(repo, tmp_path / "bundle", [design], replay,
                         selected_plan=automatic / "selected-plan.json")
    assert report["ok"]
    assert (replay / "head/interface.mlir").read_bytes() == (tmp_path / "placed/head/interface.mlir").read_bytes()
    # A pinned reload must still override automatic retention on exactly the same graph.
    selection = json.loads((automatic / "selected-plan.json").read_text())
    reuse = selection["placement"]["automatic"]["tile_reuse"]
    key, = reuse
    assert len(reuse[key]) == 3
    reuse[key] = []
    reload = tmp_path / "reload"
    hooks.lower(repo, tmp_path / "bundle", [design], reload, selected_plan=selection)
    assert "merlin_iface.tile_reuse" not in (reload / "head/interface.mlir").read_text()
    chain = [
        {"name": "VMATPUSH_W_MXU1", "fields": {"weight_slot": 0}},
        {"name": "VMATMUL_MXU1", "fields": {"weight_slot": 0, "accumulator": 0}},
        {"name": "VMATMUL_ACC_MXU1", "fields": {"weight_slot": 0, "accumulator": 0}},
        {"name": "VMATPOP_BF16_MXU1", "fields": {"accumulator": 0}},
        {"name": "VMUL_BF16"},
    ]
    with pytest.raises(ValueError, match="device softmax"):
        check_chains(module, design, chain * 3)
    # Combining panels before the row reduction is legal. Each panel still
    # needs its own exponential, row sum, normalization and conversion.
    vpu = (["VMIN_BF16"] * 2 + ["VMAX_BF16", "VREDMAX_ROW_BF16"]
           + ["VSUB_BF16", "VEXP", "VREDSUM_ROW_BF16"] * 2 + ["VADD_BF16", "VRECIP_BF16"]
           + ["VMUL_BF16", "VFP8PACK"] * 2)
    events = chain * 2 + [{"name": name} for name in vpu] + chain
    assert check_chains(module, design, events)["softmax_panels"] == 2
    with pytest.raises(ValueError, match="row maximum"):
        check_chains(module, design, [e for e in events if e["name"] != "VREDMAX_ROW_BF16"])
    with pytest.raises(ValueError, match="device softmax"):
        check_chains(module, design, [e for e in events if e["name"] != "VEXP"])
    with pytest.raises(ValueError, match="FP8 conversion"):
        check_chains(module, design, [e for e in events if e["name"] != "VFP8PACK"])

    shared = tmp_path / "shared"
    queries = np.stack([q, q * -.125])
    paired = capture_head(design, shared, "head", quantizer, recipe, queries, kt, v, mask)
    assert paired["heads"] == 2 and paired["useful_macs"] == 2 * record["useful_macs"]
    assert paired["tiles"] == 12 and paired["retained"] == 6
    data = load_program(shared / "bundle", "head", io_only=True)
    # Add only Q's two tiles and its own scale. K, V, the mask and the PV scale are shared.
    assert len(data.arguments) == 15 and len(data.goldens) == 2
    assert not np.array_equal(data.arguments[-3], data.arguments[-2])
    assert not np.array_equal(data.goldens[0], data.goldens[1])
    assert paired["payload_bytes"] == 24 * 1024

    mask[-1] = False
    sdpa = tmp_path / "sdpa"
    capture_head(design, sdpa, "head", quantizer, recipe, q, kt, v, mask, sdpa=True)
    out, = load_program(sdpa / "bundle", "head", io_only=True).goldens
    assert not out[len(mask) - 1].any()


def _sample_products(tmp_path, model, args, tile, *, capacity=65536):
    from types import SimpleNamespace

    import pytest
    from performance import _live_window

    from merlin.testgen.workload.study_panel import (
        _candidates,
        _select,
        _source_samples,
    )

    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert
    source = torch.export.export(model, args)
    torch.export.save(source, tmp_path / "source.pt2")
    program = SimpleNamespace(module=convert(source, args).module, name="probe", directory=tmp_path,
                              record={"files": {"source.pt2": {}}}, arguments=[SimpleNamespace(kind="input")] * len(args))
    data = SimpleNamespace(arguments=[a.numpy() for a in args],
                           goldens=[x.numpy() for x in torch.utils._pytree.tree_leaves(model(*args))])
    cases = _candidates([("phase", program, 2)], tile, capacity)
    _, cover = _select(cases)
    rows = [cases[key] for key in cover["selected"]]

    def live(lhs, rhs, *, role, input_peak, **window):
        a, w = (torch.from_numpy(x).to(torch.float8_e4m3fn).view(torch.uint8) for x in (lhs, rhs.T))
        return _live_window(a, w, tile[0], tile[2], **window)

    return rows, _source_samples(program, rows, program, data, live)


def test_workload_uses_a_live_occurrence_for_both_products(tmp_path):
    import pytest

    torch = pytest.importorskip("torch")

    class Products(torch.nn.Module):
        def forward(self, x, w, u, v):
            return x @ w, x @ u, x @ v

    lhs = torch.zeros(2, 4)
    lhs[0, 0] = 1
    rhs = torch.ones(4, 5)
    padded = rhs.clone()
    padded[0, -1] = -0.  # No overlap on the only live reduction lane in the sampled column.
    args = (lhs, padded, rhs, 2*rhs)
    (row,), samples = _sample_products(tmp_path, Products(), args, (2, 4, 4))
    assert list(samples) == row["source_operations"] == row["application_sites"][1:]
    assert row["stored_weights"] == [False, False]
    with pytest.raises(ValueError, match="no live PyTorch input window"):
        _sample_products(tmp_path, Products(), (*args[:3], padded.clone()), (2, 4, 4))


def test_workload_samples_torch_before_rounding_and_rejects_an_encoded_zero_tail(tmp_path):
    import numpy as np
    import pytest

    torch = pytest.importorskip("torch")

    class Product(torch.nn.Module):
        def forward(self, x, w):
            return x.tanh() @ w

    x = torch.full((33, 32), 0.03700418397784233)
    x[0, 0] = 20  # The other lanes are near a BF16 rounding boundary.
    args = x, torch.eye(32)
    (row,), samples = _sample_products(tmp_path, Product(), args, (32, 32, 32))
    assert row["pytorch_sites"] == ["matmul"]
    np.testing.assert_array_equal(next(iter(samples.values()))[0], x.tanh().numpy(), strict=True)
    # A second column tile is useful only if it is live and fits the same image.
    w = torch.ones((32, 34))
    (wide,), _ = _sample_products(tmp_path, Product(), (x, w), (32, 32, 32))
    # With only 8 KiB the pair fits alone, but would push the scales onto the host.
    (narrow,), _ = _sample_products(tmp_path, Product(), (x, w), (32, 32, 32), capacity=8192)
    assert wide["reuse_columns"] and wide["window_bytes"] == 7168
    assert not narrow["reuse_columns"] and narrow["window_bytes"] == 4096
    w[:, 32:] = -0.
    with pytest.raises(ValueError, match="no live PyTorch input window"):
        _sample_products(tmp_path, Product(), (x, w), (32, 32, 32))
    x[-1] = 1e-12
    with pytest.raises(ValueError, match="no live PyTorch input window"):
        _sample_products(tmp_path, Product(), args, (32, 32, 32))


def test_workload_skips_padded_first_head(tmp_path):
    import pytest

    torch = pytest.importorskip("torch")

    class Heads(torch.nn.Module):
        def forward(self, x, w, y):
            return x.bmm(w), y.bmm(w)

    x = torch.ones(2, 4, 4)
    x[0] = 0
    args = x, torch.ones_like(x), torch.ones_like(x)
    (row,), samples = _sample_products(tmp_path, Heads(), args, (4, 4, 4))
    assert list(samples) == [row["application_sites"][1]]
    args[-1][0] = 0
    with pytest.raises(ValueError, match="no live PyTorch input window"):
        _sample_products(tmp_path, Heads(), args, (4, 4, 4))


def test_workload_samples_masked_probabilities_from_pytorch(tmp_path):
    import numpy as np
    import pytest

    torch = pytest.importorskip("torch")

    class Attention(torch.nn.Module):
        def forward(self, x, mask):
            return torch.nn.functional.scaled_dot_product_attention(x, x, x, mask)

    args = torch.ones(1, 2, 3, 4), torch.ones(3, 3, dtype=torch.bool).tril()
    (row,), samples = _sample_products(tmp_path, Attention(), args, (4, 4, 4))
    assert row["product_roles"] == ["qk", "pv"]
    probabilities, _ = samples[row["source_operations"][1]]
    np.testing.assert_allclose(probabilities, [[1, 0, 0], [.5, .5, 0], [1/3, 1/3, 1/3]])


def test_workload_replays_flattened_and_broadcast_matmuls_once(tmp_path, monkeypatch):
    import numpy as np
    import pytest

    from merlin.testgen.workload import study_panel

    torch = pytest.importorskip("torch")

    class Products(torch.nn.Module):
        def forward(self, a, w, b, x):
            return torch.linalg.matmul(a, w), a @ b, torch.baddbmm(x, a, b.expand(2, -1, -1))

    observed = []
    products = study_panel._source_products

    def sample(target, args, kwargs):
        observed.append(target)
        return products(target, args, kwargs)

    monkeypatch.setattr(study_panel, "_source_products", sample)
    a = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    w = torch.ones(4, 5)
    args = a, w, w.unsqueeze(0), torch.ones(2, 3, 5)
    rows, samples = _sample_products(tmp_path, Products(), args, (4, 4, 4))
    assert len(rows) == 2 and torch.ops.aten.baddbmm.default not in observed
    for row in rows:
        lhs, rhs = samples[row["source_operations"][0]]
        np.testing.assert_array_equal(lhs, a[0] if row["batched"] else a.reshape(6, 4))
        np.testing.assert_array_equal(rhs, w)


def test_workload_replays_im2col_across_the_batch(tmp_path):
    import numpy as np
    import pytest

    torch = pytest.importorskip("torch")

    class Conv(torch.nn.Module):
        def forward(self, x, w):
            return torch.ops.aten.convolution.default(x, w, None, [1], [0], [1], False, [0], 1)

    args = torch.arange(150, dtype=torch.float32).reshape(2, 3, 5, 5), torch.ones(4, 3, 2, 2)
    (row,), samples = _sample_products(tmp_path, Conv(), args, (4, 4, 4))
    assert row["product_roles"] == ["conv"]
    assert row["input_peaks"] == [float(args[0].abs().max())]
    weights, columns = samples[row["source_operations"][0]]
    assert weights.shape == (4, 12) and columns.shape == (12, 32)
    np.testing.assert_array_equal(columns[:, ::16].T, args[0][:, :, :2, :2].reshape(2, 12))


def test_workload_uses_imported_batch_geometry_for_noncontiguous_matmul(tmp_path):
    import numpy as np
    import pytest

    torch = pytest.importorskip("torch")

    class Product(torch.nn.Module):
        def forward(self, x, w):
            return torch.linalg.matmul(x.transpose(0, 1), w)

    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    for weight in (torch.ones(4, 5), torch.ones(4)):
        (row,), samples = _sample_products(tmp_path, Product(), (x, weight), (4, 4, 4))
        assert row["batched"] and row["batch"] == 3
        a, b = samples[row["source_operations"][0]]
        np.testing.assert_array_equal(a, x[:, 0])
        np.testing.assert_array_equal(b, weight.reshape(4, -1))


def test_column_tail_cannot_replace_the_longest_recurring_reduction():
    from merlin.testgen.workload.study_panel import _select

    row = {"batched": False, "phase": "decode", "shared_lhs": False, "application_occurrences": 2,
           "window_fits": True, "cost": 1, "host_boundary": False}
    candidates = {
        "tail": dict(row, shape_mkn=(1, 32, 33), tails=["m", "n"], macs=32*33),
        "long": dict(row, shape_mkn=(1, 256, 32), tails=["m"], macs=256*32),
    }
    _, cover = _select(candidates)
    assert set(cover["selected"]) == {"long", "tail"}
    assert "long-reduction" in candidates["long"]["covers"]
    assert "column-tail" in candidates["tail"]["covers"]


def test_phase_coverage_counts_source_sites_once_across_images():
    from types import SimpleNamespace

    import pytest
    from grader.phase import coverage

    program = SimpleNamespace(name="phase", record={"census": {"float_contractions": 3}})
    row = {"program": "phase", "shape_mkn": [2, 4, 4], "batch": 3, "application_sites": [2, 7, 9]}
    study = {"performance_candidates": {"a": row, "b": dict(row, program="other")}}
    shape = {"shape": ["1", "3", "2", "4"]}
    sites = [{"site": k, "role": k, "args": [shape], "result": shape} for k in ("qk", "softmax", "pv", "host")]
    calls = [{"sites": ("qk", "softmax", "pv")}] * 3
    assert coverage(program, study, sites, calls) == {
        "source_products": 3, "device_products": 2, "source_macs": 288, "device_macs": 192, "device_softmax": 1,
    }
    row["application_sites"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        coverage(program, study, sites, calls)


def test_calibration_requires_matching_weights_and_distinct_live_inputs(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from grader import phase

    torch = pytest.importorskip("torch")
    files = {"model.mlir": "graph", "weights.safetensors": "weights"}
    weight = SimpleNamespace(kind="parameter", tensor=SimpleNamespace(file="weights.safetensors"))
    program = SimpleNamespace(name="phase", arguments=(weight,), file_sha256=files.__getitem__)
    stored = dict(files)
    other = SimpleNamespace(arguments=(weight,), file_sha256=stored.__getitem__)
    monkeypatch.setattr(phase, "load_bundle", lambda path: SimpleNamespace(program=lambda name: other))
    monkeypatch.setattr(phase, "study_for", lambda *args: ({"bundle_sha256": "calibration"}, None))
    monkeypatch.setattr(phase, "load_program", lambda *args, **kwargs: None)
    samples = (torch.tensor([1.]),)
    monkeypatch.setattr(phase, "check_source", lambda *args: (None, samples))
    live = (torch.tensor([2.]),)
    assert phase.calibration_inputs(program, live, "capture") == (samples, "calibration")
    with pytest.raises(ValueError, match="same inputs"):
        phase.calibration_inputs(program, samples, "capture")
    for key, value in files.items():
        stored[key] = "changed"
        with pytest.raises(ValueError, match="same graph and weights"):
            phase.calibration_inputs(program, live, "capture")
        stored[key] = value


def test_workload_source_must_replay_the_captured_phase(tmp_path):
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from merlin.testgen.quantization.authored import check_source

    torch = pytest.importorskip("torch")
    program = SimpleNamespace(name="phase", directory=tmp_path, record={"files": {}},
                              arguments=[SimpleNamespace(kind="input")])
    x = np.array([-1., 1.], np.float32)
    data = SimpleNamespace(arguments=[x], goldens=[np.maximum(x, 0)])
    with pytest.raises(ValueError, match="keep-exports"):
        check_source(program, data)
    source = torch.export.export(torch.nn.ReLU(), (torch.from_numpy(x),))
    torch.export.save(source, tmp_path / "source.pt2")
    program.record["files"]["source.pt2"] = {}
    replay, arguments = check_source(program, data)
    assert torch.equal(replay.module()(*arguments), torch.from_numpy(data.goldens[0]))
    data.goldens = [x]
    with pytest.raises(ValueError, match="differs from its capture"):
        check_source(program, data)

    # A wrong weight can be invisible in the output when the input is zero.
    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, 1))
            self.register_buffer("scale", torch.ones(1), persistent=False)

        def forward(self, x):
            return (x @ self.weight) * self.scale

    source = torch.export.export(Projection(), (torch.zeros(1, 1),))
    torch.export.save(source, tmp_path / "source.pt2")
    program.arguments[:0] = [SimpleNamespace(kind="parameter", target="weight"),
                             SimpleNamespace(kind="buffer", target="scale")]
    zero = np.zeros((1, 1), np.float32)
    data = SimpleNamespace(arguments=[np.ones_like(zero), np.ones(1, np.float32), zero], goldens=[zero])
    check_source(program, data)
    data.arguments[0] += 1
    with pytest.raises(ValueError, match="parameter weight"):
        check_source(program, data)
