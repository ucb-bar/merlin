"""Exercise the generated typed importer through the public OOT compiler driver."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.assertions import raises
from tests.tile_programs import placed_tile
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import contract_digest, reuse_options, select_reuse, tile_program
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
from merlin.oot.grading.probe import compile
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.driver import check_compile_record
from merlin.oot.repository.layout import check
from merlin.oot.repository.scaffold import create


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("target,mapping,seeded", [
    ("atlas", "mxu0_matmul", False),
    ("atlas", "mxu0_matmul", True),
    ("atlas", "mxu1_matmul", True),
    ("mx_gemmini", "projection", False),
    ("mx_gemmini", "matmul_fp4", False),
    ("mx_gemmini", "matmul_fp6_lut", False),
])
def test_placed_tiles_match_reference_and_import(target, mapping, seeded, tmp_path):
    from merlin.verification import reference

    spec = ROOT / "examples/designs" / target / "spec"
    design = load_design(spec)
    signature = virtual_tile_signatures(design)[mapping]
    m, n, k = signature.mnk
    rng = np.random.default_rng(43)
    if signature.packed_format:
        data = [rng.integers(0, 256, shape, dtype=np.uint8) for shape in signature.shapes[:2]]
        for operand, extent in zip(data, (m, n), strict=True):
            scales = extent // 2 * k
            operand[:, scales:scales + extent] = rng.integers(125, 130, extent, dtype=np.uint8)
            if signature.packed_format == "fp6_lut":
                operand[:, scales + extent:] = 0x41
    else:
        codes = np.array([0, *range(16, 60), *range(144, 188)], dtype=np.uint8)
        data = [rng.choice(codes, size=shape) for shape in signature.shapes[:2]]
        if signature.lane_precision:
            data[0][:, -1] = rng.integers(125, 130, m, dtype=np.uint8)
            data[1][-1, :] = rng.integers(125, 130, n, dtype=np.uint8)
    if seeded:
        data.append(rng.integers(0x3e00, 0x4200, (m, n), dtype=np.uint16))
        if mapping == "mxu0_matmul":
            data[0][0] = 0
            data[2][0, 0] = 0x8000
    text = tile_program(design, mapping, seeded=seeded, outlined=True)
    module = ir.parse(text)
    args = ir.entry_function(module).args
    values = [value.view(reference.storage_dtype(str(arg.type.element_type)))
              for value, arg in zip(data, args, strict=True)]
    actual, = reference.evaluate(module, values)
    assert actual.tobytes() == evaluate_virtual_tile(design, mapping, *(value.tobytes() for value in data))
    repo = tmp_path / "oot"
    create(repo, target=target, flavor="xdsl", levels=None, design=spec, input="merlin.placed")
    source = tmp_path / "placed.mlir"
    module.attributes["test.mask"] = ir.parse(
        "builtin.module attributes {mask = dense<[0xFF80, 1.0]> : tensor<2xbf16>} {}").attributes["mask"]
    source.write_text(ir.print_generic(module))
    out = tmp_path / "compiled"
    receipt = compile(repo, source, out, through="tile")
    lowered = (out / receipt["stages"][0]["ir"]).read_text()
    assert f'"{target}_tile.{mapping}"' in lowered and "func.call" not in lowered
    assert "dense<[0xff80, 1.000000e+00]>" in lowered


def test_raw_tile_proof_copies_outputs_after_sandboxed_compile(tmp_path, monkeypatch):
    import tempfile
    from types import SimpleNamespace

    from merlin.compiler.interface.tiles import tile_program
    from merlin.oot import cli
    from merlin.oot.grading import probe
    from merlin.oot.repository import translation_validation

    spec = ROOT / "examples/designs/gemmini/spec"
    repo, out = tmp_path / "candidate", tmp_path / "proof"
    create(repo, target="gemmini", flavor="xdsl", levels=None, design=spec, input="merlin.placed")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def compile_in_scratch(candidate, source, build, *, sandbox, deny, scratch, **kwargs):
        assert candidate == repo and sandbox and deny == (out,)
        assert source.parent == build.parent == scratch and scratch != out
        build.mkdir()
        (build / "compile.json").write_text("{}")

    def validate(design, facts, commands, source, build, destination, **kwargs):
        assert source.parent == build.parent == out
        assert (build / "compile.json").read_text() == "{}"
        assert not list(tmp_path.glob("merlin-raw-tile-*"))
        destination.mkdir()
        receipt = destination / "validation.json"
        receipt.write_text("{}")
        return receipt

    monkeypatch.setattr(probe, "compile", compile_in_scratch)
    def evaluator(design, *, candidate):
        assert candidate == repo and design.name == "gemmini"
        return SimpleNamespace(
            validate=validate,
            proof_input=lambda design: tile_program(design, "matmul", outlined=True),
        )

    monkeypatch.setattr(translation_validation, "evaluator", evaluator)
    assert cli.main(["prove-raw-tile", str(repo), "--design", str(spec), "--facts", str(tmp_path / "facts.json"),
                     "--lean-project", str(tmp_path), "--sandbox", "--out", str(out)]) == 0


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini"])
def test_author_lowering_keeps_generated_dialects_and_empty_conversions(tmp_path, monkeypatch, target):
    spec = ROOT / "examples/designs" / target / "spec"
    design = load_design(spec)
    repo = tmp_path / "candidate"
    create(repo, target=target, flavor="xdsl", levels=None, design=spec, input="merlin.placed",
           author_lowering=True)
    manifest = resolve(repo).manifest
    assert (repo / "dialect/isa/machine.py").is_file()
    assert (repo / "dialect/tile/tile.py").is_file()
    for stage in manifest.conversions:
        assert "raise NotImplementedError" in (repo / stage.path / "__init__.py").read_text()

    source = tmp_path / "input.mlir"
    source.write_text(tile_program(design, manifest.tile_mappings[0], outlined=True))
    with raises(RuntimeError, contains="not implemented yet"):
        compile(repo, source, tmp_path / "empty")

    monkeypatch.setenv("MERLIN_AGENT_AUTHORS_LOWERING", "1")
    (repo / "compiler-provider.json").write_text("{}")
    assert any(f.code == "compiler-provider" for f in check(repo, design=spec).errors)
    with raises(RuntimeError, contains="target lowering in its own repository"):
        compile(repo, source, tmp_path / "external")


@pytest.mark.parametrize("target, mapping", [("atlas", "mxu0_matmul"), ("mx_gemmini", "projection")])
def test_generated_driver_imports_and_runs_paired_tiles(tmp_path, target, mapping):
    repo, output = tmp_path / "oot", tmp_path / "output"
    view = ROOT / "examples/designs" / target / "spec"
    design = load_design(view)
    create(repo, target=target, flavor="xdsl", levels=None, design=view, input="merlin.placed")
    transforms = repo / "dialect/transforms"
    (transforms / "passes/check_tile.py").write_text(
        f"def run(text):\n    assert '{target}_tile.{mapping}' in text\n    return text\n"
    )
    (transforms / "pipeline.json").write_text(json.dumps({
        "schema": "merlin.oot.pipeline", "passes": [
            {"name": "check-tile", "module": "check_tile", "after": "tile"},
        ],
    }))
    signature = ir.entry_function(ir.parse(tile_program(design, mapping, outlined=True))).function_type
    lhs, rhs = signature.inputs
    block = Block(arg_types=[lhs, lhs, rhs])
    function = func.FuncOp("forward", ([lhs, lhs, rhs], [*signature.outputs, *signature.outputs]), Region(block))
    module = builtin.ModuleOp([function])
    tiles = [placed_tile(module, design, mapping, (arg, block.args[2])) for arg in block.args[:2]]
    block.add_ops([*tiles, func.ReturnOp(*(tile.results[0] for tile in tiles))])
    outlined.stamp(module, {target: design.sha256})
    options = reuse_options(function, [design], "shared_rhs", placed=outlined.tile_calls(outlined.dispatches(module)))
    assert len(options) == 1
    select_reuse(module, options, [options[0]["id"]], attribute=outlined.REUSE)
    source = tmp_path / "interface.mlir"
    selected = ir.print_generic(module)
    source.write_text(selected)
    receipt = compile(repo, source, output, through="tile")
    assert receipt["passes"][-1] == "check-tile"
    stage = output / receipt["stages"][0]["ir"]
    assert stage.read_text().count(f'"{target}_tile.{mapping}"') == 2
    assert options[0]["id"] in stage.read_text()
    assert receipt["physical_residency_claimed"] is False
    assert "stopping level" in check_compile_record(resolve(repo), output)

    signature = virtual_tile_signatures(design)[mapping]
    m, n, k = signature.mnk
    lhs0 = bytes([0x38]) + bytes(k * m - 1)
    lhs1 = bytes([0xc0]) + bytes(k * m - 1)
    weight = bytes([0x38]) + bytes(k * n - 1)
    if signature.lane_precision:
        lhs0 = b"".join(lhs0[i:i + k] + bytes([127]) for i in range(0, len(lhs0), k))
        lhs1 = b"".join(lhs1[i:i + k] + bytes([127]) for i in range(0, len(lhs1), k))
        weight += bytes([127]) * n
    arguments = [tmp_path / name for name in ("a0.bin", "a1.bin", "rhs.bin")]
    for path, data in zip(arguments, (lhs0, lhs1, weight), strict=True):
        path.write_bytes(data)
    results = [tmp_path / name for name in ("out0.bin", "out1.bin")]
    command = [sys.executable, repo / "tools/run_tile.py", stage, "forward"]
    for option, paths in (("--argument", arguments), ("--result", results)):
        for path in paths:
            command.extend((option, path))
    subprocess.run(command, check=True)
    assert [path.read_bytes() for path in results] == [
        code.to_bytes(2, "little") + bytes(2 * (m * n - 1)) for code in (0x3f80, 0xc000)
    ]

    # A given context skips the check that Merlin makes when it writes one, so the importer itself refuses.
    context = tmp_path / "context.json"
    context.write_text("{}")
    source.write_text(selected.replace(contract_digest(design, mapping), "0" * 64))
    with raises(RuntimeError, contains="differs from the selected design"):
        compile(repo, source, tmp_path / "stale-contract", through="tile")
    with raises(RuntimeError, contains="differs from the generated design"):
        compile(repo, source, tmp_path / "stale-contract", through="tile", context=context)
    for old, new, message in (("producer = 0 : i64", "producer = 1 : i64", "invalid tile reuse kind or tile indices"),
                              ("retain_weight", "retain_rounded_partial", "single-use rounded partial")):
        source.write_text(selected.replace(old, new))
        with raises(RuntimeError, contains=message):
            compile(repo, source, tmp_path / "invalid-residency", through="tile", context=context)


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_generated_driver_preserves_a_seeded_partial(tmp_path, mapping):
    from merlin.contracts.dialects.tile_runner import run_program

    view = ROOT / "examples/designs/atlas/spec"
    design = load_design(view)
    repo = tmp_path / "oot"
    create(repo, target=design.name, flavor="xdsl", levels=None, design=view, input="merlin.placed")
    signature = ir.entry_function(ir.parse(tile_program(design, mapping, outlined=True))).function_type
    lhs, rhs = signature.inputs
    block = Block(arg_types=[lhs, rhs, lhs, rhs])
    entry = func.FuncOp("forward", ([lhs, rhs, lhs, rhs], signature.outputs), Region(block))
    module = builtin.ModuleOp([entry])
    first = placed_tile(module, design, mapping, block.args[:2])
    following = placed_tile(module, design, mapping, [*block.args[2:], first.results[0]])
    block.add_ops([first, following, func.ReturnOp(*following.results)])
    outlined.stamp(module, {design.name: design.sha256})
    edge, = reuse_options(entry, [design], "continuation", placed=outlined.tile_calls(outlined.dispatches(module)))
    assert edge["kind"] == "retain_rounded_partial"
    select_reuse(module, [edge], [edge["id"]], attribute=outlined.REUSE)
    source = tmp_path / "interface.mlir"
    source.write_text(ir.print_generic(module))
    output = tmp_path / "converted"
    receipt = compile(repo, source, output, through="tile")
    stage = output / receipt["stages"][0]["ir"]
    one = bytes([0x38]) + bytes(1023)
    (golden,) = run_program(repo, stage, "forward", [one] * 4)
    assert golden == bytes.fromhex("0040") + bytes(2046)


def test_generated_import_accepts_raw_aligned_dispatch_and_refuses_epilogue(tmp_path):
    from merlin.oot.repository.forms import placed_program

    spec = ROOT / "examples/designs/gemmini/spec"
    design = load_design(spec)
    repo = tmp_path / "repo"
    create(repo, target=design.name, flavor="xdsl", levels=None, design=spec, input="merlin.placed")
    m, n, k = virtual_tile_signatures(design)["matmul"].mnk

    def write_dispatch(form, rows):
        source = tmp_path / "input.mlir"
        source.write_text(placed_program(form, rows, k, n, design=design))
        return source

    raw = write_dispatch("dispatch", m)
    receipt = compile(repo, raw, tmp_path / "raw", through="tile")
    text = (tmp_path / "raw" / receipt["stages"][0]["ir"]).read_text()
    assert '"gemmini_tile.matmul"' in text
    with raises(RuntimeError, contains="raw product"):
        compile(repo, write_dispatch("dispatch_scale", m), tmp_path / "scaled", through="tile")
    with pytest.raises(RuntimeError):
        compile(repo, write_dispatch("dispatch", 1), tmp_path / "tail", through="tile")


def test_translation_dispatches_only_to_the_evaluator_backend(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.oot.repository import translation_validation as validation

    candidate = tmp_path / "candidate"
    trusted = tmp_path / "maintained"
    for root in (candidate, trusted):
        (root / "verification").mkdir(parents=True)
    (candidate / "verification/translation.py").write_text("raise AssertionError('candidate verifier ran')\n")
    (trusted / "verification/translation.py").write_text("def validate(*_args): return 'trusted'\n")
    monkeypatch.setattr(validation.designs, "backend_source", lambda _: trusted)
    design = SimpleNamespace(name="selected")
    assert validation.evaluator(design, candidate=candidate).validate() == "trusted"

    monkeypatch.setattr(validation.designs, "backend_source", lambda _: candidate)
    with pytest.raises(ValueError, match="separate evaluator backend"):
        validation.evaluator(design, candidate=candidate)

    monkeypatch.setattr(validation.designs, "backend_source", lambda _: tmp_path / "absent")
    with pytest.raises(ValueError, match="no maintained translation verifier"):
        validation.evaluator(design, candidate=candidate)
