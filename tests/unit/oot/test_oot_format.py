"""merlin.oot: manifest, layout checks, probe, scaffold."""

import copy
import json
import os
from pathlib import Path

import pytest

from tests.assertions import raises
from oot_fixtures import make_compiler

from merlin.contracts import load_design
from merlin.contracts.dialects.machine import isa_digest
from merlin.contracts.dialects.machine_check import check as check_machine
from merlin.oot.cli import main
from merlin.oot.grading import probe
from merlin.oot.repository import layout, scaffold
from merlin.oot.repository.manifest import ManifestError, parse

GOOD = scaffold.manifest_for("gemmini", "xdsl", ["tile", "isa"])
DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"


def test_partial_elementwise_support_agrees_at_discovery_and_dispatch():
    from merlin.oot.repository import forms, hooks

    design = DESIGNS / "gemmini/spec"
    implemented, other = load_design(design).software["elementwise_mappings"]
    raw = scaffold.manifest_for("gemmini", "xdsl", ["isa"], input="merlin.placed")
    raw.update(outlined_dispatches=True, accepts=["dispatch_elementwise"], elementwise_mappings=[implemented])
    manifest = parse(raw)
    assert hooks.check_families(manifest, design) == ([], [])
    for name in (implemented, other):
        region = dict(mapping=name, parameters={"elementwise": {}})
        assert forms.supports_region(manifest, region) == (name == implemented)
        row = dict(form="dispatch_elementwise", mapping=name, body="outlined")
        assert hooks.refused_forms(manifest, [row]) == ([] if name == implemented else [row])

    options = dict(kinds=manifest.accepts, manifest=manifest, design=design, unit=manifest.target)
    own = probe.draw(2, 11, declared_only=True, **options)
    fixed = probe.draw(2, 11, **options)
    assert all(implemented in p.name for p in own)
    assert any(other in p.name for p in fixed)
    for bad in ([], [implemented, implemented], "invalid"):
        with pytest.raises(ManifestError, match="elementwise_mappings"):
            parse(dict(raw, elementwise_mappings=bad))
    unknown = parse(dict(raw, elementwise_mappings=["absent"]))
    assert hooks.check_families(unknown, design)[0]


def test_the_scaffold_manifest_is_valid_and_chains_every_level():
    m = parse(GOOD)
    assert m.chain == ["input", "tile", "isa", "llvm"]
    assert [c.path for c in m.conversions] == [
        "conversion/input_to_tile",
        "conversion/tile_to_isa",
        "conversion/isa_to_llvm",
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.update(schema="other"), "schema must be"),
        (lambda m: m.update(flavor="rust"), "flavor"),
        (lambda m: m.update(input="linalg"), "input"),
        (lambda m: m["conversions"].pop(1), "missing tile -> isa"),
        (
            lambda m: m["conversions"].append({"from": "input", "to": "isa", "path": "x", "pass": "p"}),
            "not on the chain",
        ),
        (lambda m: m["compiler"].update(compile=["tools/compile.py"]), "placeholders"),
        (lambda m: m["dialects"].append(dict(m["dialects"][0])), "unique"),
        (lambda m: m.update(dialects=[]), "at least one"),
    ],
)
def test_bad_manifests_are_refused(change, message):
    raw = copy.deepcopy(GOOD)
    change(raw)
    with raises(ManifestError, contains=message):
        parse(raw)


@pytest.mark.parametrize("command", ["offload", "rtl-checks", "run", "grade-panel"])
def test_bad_candidate_manifest_is_a_grading_failure(tmp_path, capsys, monkeypatch, command):
    monkeypatch.delenv("MERLIN_COMPILER_PROFILE", raising=False)
    raw = scaffold.manifest_for("gemmini", "xdsl", ["tile", "isa"], input="merlin.placed")
    raw["accepts"] = ["dispatch_scaled"]
    (tmp_path / "merlin-oot.json").write_text(json.dumps(raw))
    panel = tmp_path / "panel.json"
    panel.write_text('{}')
    options = ["--kind", "functional", "--panel", str(panel)] if command == "grade-panel" else []
    assert main([command, str(tmp_path), "--out", str(tmp_path / "out"), "--verdict", *options]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["passed"] is False
    assert verdict["checks"][0]["name"] == "manifest"
    assert "dispatch_scaled" in verdict["checks"][0]["detail"]


def test_compiler_kernels_directory_requires_a_published_inventory(tmp_path):
    repo = tmp_path / "compiler"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"])
    fixtures = repo / "kernels"
    fixtures.mkdir(exist_ok=True)
    (fixtures / "capture.mlir").write_text("module {}")
    report = layout.check(repo)
    assert any(f.code == "kernels" and f.severity == "error" for f in report.findings)


def test_a_fresh_scaffold_fails_until_ops_exist(tmp_path):
    scaffold.create(tmp_path / "r", target="gemmini", flavor="xdsl", levels=["tile", "isa"])
    report = layout.check(tmp_path / "r")
    assert {f.code for f in report.errors} == {"dialect"} and len(report.errors) == 2
    result = probe.probe(tmp_path / "r", count=1, seed=1)
    assert not result.passed and "not implemented" in result.results[0].detail


@pytest.mark.parametrize(
    ("target", "mapping"),
    [("gemmini", "matmul"), ("mx_gemmini", "projection"), ("atlas", "mxu0_matmul")],
)
def test_automatic_levels_follow_the_selected_design(tmp_path, target, mapping):
    repo = tmp_path / target
    design = DESIGNS / target / "spec"
    assert main(["new", str(repo), "--target", target, "--flavor", "xdsl", "--levels", "auto",
                 "--design", str(design), "--input", "merlin_iface"]) == 0

    report = layout.check(repo, design=design)
    assert report.ok, report.findings
    assert report.manifest.chain == ["input", "tile", "isa", "llvm"]
    expected = {mapping}
    if target == "mx_gemmini":
        expected.update(("matmul_fp4", "matmul_fp6_lut"))
    if target == "atlas":
        expected.add("mxu1_matmul")
    assert set(report.manifest.tile_mappings) == expected
    assert "dispatch_tile" in report.manifest.accepts
    assert (repo / "dialect/tile/Tile.td").is_file()
    catalog = json.loads((repo / "dialect/isa/machine.json").read_text())
    assert catalog["isa_sha256"] == isa_digest(load_design(design))
    assert check_machine(repo)["operations"] == len(catalog["operations"])


def test_automatic_levels_require_a_design(tmp_path):
    repo = tmp_path / "missing"
    with raises(ValueError, contains="automatic dialect levels require a design"):
        scaffold.create(repo, target="gemmini", flavor="xdsl", levels=None)
    assert not repo.exists()


def test_scaffold_admits_only_selected_legal_tile_mappings(tmp_path):
    design = DESIGNS / "mx_gemmini" / "spec"
    options = dict(target="mx_gemmini", flavor="xdsl", levels=None, design=design, input="merlin.placed")
    repo = tmp_path / "profile"
    scaffold.create(repo, **options, tile_mappings=("projection",))
    report = layout.check(repo, design=design)
    assert report.ok, report.findings
    assert report.manifest.tile_mappings == ("projection",)
    assert report.manifest.accepts == ("dispatch_tile",)
    importer = (repo / "conversion/input_to_tile/__init__.py").read_text()
    assert "projection" in importer and "matmul_fp6_lut" not in importer
    assert "matmul_fp6_lut" in (repo / "dialect/tile/tile.py").read_text()
    for invalid in ((), ("projection", "projection"), ("absent",)):
        with raises(ValueError, contains="select distinct legal design mappings"):
            scaffold.create(tmp_path / "reject", **options, tile_mappings=invalid)


def test_a_compiler_passes_check_and_probe(tmp_path):
    repo = make_compiler(tmp_path / "r")
    report = layout.check(repo)
    assert report.ok, report.findings
    assert not [f for f in report.findings if f.code == "library"]
    result = probe.probe(repo, count=3, seed=7)
    assert result.passed, [r.detail for r in result.results]
    assert result.seed == 7 and len({tuple(r.shape.values()) for r in result.results}) == 3


@pytest.mark.parametrize(
    ("cheat", "message"),
    [
        ("skip", "holds no gemmini_isa.* operations"),
        ("comment", "holds no gemmini_isa.* operations"),  # naming the dialect in a comment is not lowering
        ("unlowered", "not fully lowered: it still holds linalg.*"),
        ("fixed", "identical for every program"),
    ],
)
def test_the_probe_catches_shortcuts(tmp_path, cheat, message):
    result = probe.probe(make_compiler(tmp_path / "r", cheat=cheat), count=3, seed=2)
    assert not result.passed
    assert all(message in r.detail for r in result.results), [r.detail for r in result.results]


def test_probe_ignores_cosmetic_differences_in_fixed_output(tmp_path):
    (tmp_path / "compile.json").write_text('{"stages": [{"ir": "final.mlir"}]}')

    def digest(name, value):
        (tmp_path / "final.mlir").write_text(
            f'// {name}\nmodule {{ %{name} = arith.constant {value} : i32 loc("{name}":1:1) }}'
        )
        return probe._final_digest(tmp_path, 10)

    assert digest("first", 1) == digest("other", 1) != digest("other", 2)


def test_the_probe_needs_a_compile_record(tmp_path):
    repo = make_compiler(tmp_path / "r")
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["compiler"]["compile"] = ["{python}", "-c", "import sys", "{input}", "{out}"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    assert probe.probe(repo, count=1, seed=3).results[0].detail == "no compile.json written"


def test_kernel_library_signs_and_forbidden_names(tmp_path):
    repo = make_compiler(tmp_path / "r")
    (repo / "global-opt" / "heuristics" / "pick.py").write_text(
        "class GoldenGemm:\n    pass\n\ndef pick(m, k):\n    if k in (32, 48, 64):\n        return 'wide'\n"
        "    return 'resnet50_stem'\n"
    )
    report = layout.check(repo, forbid=["resnet50"])
    codes = [(f.severity, f.code) for f in report.findings]
    assert ("warning", "library") in codes and ("error", "forbidden") in codes
    assert sum(f.code == "library" for f in report.findings) == 2


def test_toolchain_path_warning_only_for_compiler_literals(tmp_path):
    repo = make_compiler(tmp_path / "r")
    tool = repo / "tools" / "paths.py"
    tool.write_text("from pathlib import Path\nbin_dir = Path('/opt/local/toolchain/bin')\n")
    (repo / "tests" / "paths.py").write_text("example = '/opt/tools/clang'\n")
    report = layout.check(repo)
    warning, = [f for f in report.findings if f.code == "portability"]
    assert report.ok and "tools/paths.py:2" in warning.message and "LLVM_BIN" in warning.message
    tool.write_text("import os\n# formerly /opt/local/toolchain/bin\nbin_dir = os.environ['LLVM_BIN']\n")
    assert not any(f.code == "portability" for f in layout.check(repo).findings)


def test_missing_global_opt_parts_are_errors(tmp_path):
    repo = make_compiler(tmp_path / "r")
    (repo / "global-opt" / "quantization" / "README.md").unlink()
    os.rmdir(repo / "global-opt" / "fusion") if not any((repo / "global-opt" / "fusion").iterdir()) else None
    messages = [f.message for f in layout.check(repo).errors]
    assert any("quantization/README.md" in m for m in messages)


def test_a_repository_without_a_manifest_still_gets_a_full_report(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "k.py").write_text("class GoldenConv:\n    pass\n")
    report = layout.check(tmp_path)
    assert any(f.code == "manifest" for f in report.errors) and any(
        f.message == "dialect is missing" for f in report.errors
    )
    assert any(f.code == "library" for f in report.findings)


def test_the_cpp_scaffold_has_the_same_layout(tmp_path):
    files = {
        p.relative_to(tmp_path / "r").as_posix()
        for p in scaffold.create(tmp_path / "r", target="gemmini", flavor="cpp", levels=["tile", "isa"])
    }
    assert {"CMakeLists.txt", "dialect/tile/GemminiTileOps.td", "conversion/tile_to_isa/TileToIsa.cpp",
            "tools/gemmini-opt/gemmini-opt.cpp", "global-opt/quantization/README.md"} <= files  # fmt: skip
    errors = layout.check(tmp_path / "r").errors
    assert {f.code for f in errors} == {"dialect"}  # only the missing ops
    with pytest.raises(FileExistsError):
        scaffold.create(tmp_path / "r", target="gemmini", flavor="cpp", levels=["tile"])


def test_compile_runs_the_driver_and_checks_its_record(tmp_path):
    repo = make_compiler(tmp_path / "r")
    source = tmp_path / "p.mlir"
    source.write_text(probe.matmul_program(5, 40, 3))
    record = probe.compile(repo, source, tmp_path / "out")
    assert [s["level"] for s in record["stages"]] == ["tile", "isa", "llvm"]
    assert "5x40xi8" in (tmp_path / "out" / record["stages"][0]["ir"]).read_text()
    broken = make_compiler(tmp_path / "b", cheat="skip")
    with raises(RuntimeError, contains="gemmini_isa"):
        probe.compile(broken, source, tmp_path / "out2")
