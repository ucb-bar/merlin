"""Composition: an SoC repository inherits a pinned base and claims operations on its own units."""

import json
from pathlib import Path

import pytest

from tests.assertions import raises
from oot_fixtures import make_base, make_extension

from merlin.oot.grading import probe
from merlin.oot.repository import layout
from merlin.oot.repository.composition import resolve


@pytest.fixture
def pair(tmp_path):
    base = make_base(tmp_path / "rvv-mlir")
    return base, make_extension(tmp_path / "saturn-gemmini-mlir", base)


def _edit(repo: Path, change) -> None:
    raw = json.loads((repo / "merlin-oot.json").read_text())
    change(raw)
    (repo / "merlin-oot.json").write_text(json.dumps(raw, indent=2))


def test_an_extension_composes_with_its_base(pair):
    _, ext = pair
    report = layout.check(ext)
    assert report.ok, [f.message for f in report.errors]
    comp = resolve(ext)
    assert comp.chain_text == "input -> matrix -> tile -> isa -> llvm"
    assert [s.conversion.pass_name for s in comp.steps] == [
        "convert-input-to-saturn-gemmini-matrix",  # the extension claims its operations first
        "convert-input-to-gemmini-tile", "lower-gemmini-tile-to-gemmini-isa", "convert-gemmini-isa-to-llvm",  # base
        "convert-saturn-gemmini-matrix-to-llvm",  # then finishes its own ops
    ]  # fmt: skip
    assert comp.owners == {
        "base.matmul_i8": ["gemmini"],
        "base.elementwise": ["gemmini"],
        "saturn_gemmini.matmul_i8": ["saturn_gemmini"],
    }
    assert (ext / "base" / "gemmini-mlir" / "SOURCE.json").is_file()


def test_the_composed_compiler_passes_the_probe(pair):
    _, ext = pair
    result = probe.probe(ext, count=4, seed=9)
    assert result.passed, [r.detail for r in result.results]
    assert {r.program.split("_")[0] for r in result.results} == {"matmul"}  # matmul and matmul_bias both drawn
    assert any(r.program.startswith("matmul_bias") for r in result.results)


def test_ownership_actions(pair):
    _, ext = pair
    _edit(ext, lambda m: m.update(operations=[
        {"name": "saturn_gemmini.matmul_i8", "action": "replace", "replaces": "base.matmul_i8", "unit": "gemmini"},
        {"name": "saturn_gemmini.eltwise", "action": "alternative", "alongside": "base.elementwise", "unit": "gemmini"},
    ]))  # fmt: skip
    owners = resolve(ext).owners
    assert owners["base.matmul_i8"] == ["saturn_gemmini"]
    assert owners["base.elementwise"] == ["gemmini", "saturn_gemmini"] and owners["saturn_gemmini.eltwise"] == [
        "saturn_gemmini"
    ]
    _edit(
        ext,
        lambda m: m.update(
            operations=[{"action": "disable", "disables": "base.elementwise", "reason": "unit too small"}]
        ),
    )
    assert "base.elementwise" not in resolve(ext).owners


def _rename_level(raw):
    """Name the extension's level like one of the base's, keeping its own chain consistent."""
    raw["dialects"][0]["level"] = "tile"
    for c in raw["conversions"]:
        c["from"], c["to"] = (
            ("tile" if c["from"] == "matrix" else c["from"]),
            ("tile" if c["to"] == "matrix" else c["to"]),
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["operations"].append({"name": "base.matmul_i8", "unit": "gemmini"}), "already exists in the base"),
        (
            lambda m: m.update(
                operations=[{"name": "x", "action": "replace", "replaces": "base.nope", "unit": "gemmini"}]
            ),
            "the base does not have",
        ),  # fmt: skip
        (lambda m: m["operations"].append({"name": "y", "unit": "tensor_core"}), "does not declare"),
        (lambda m: m["extends"].update(commit="0" * 40), "but extends.commit pins"),
        (lambda m: m["extends"].update(target="kodiak"), "extends.target is 'kodiak'"),
        (_rename_level, "already used by the base"),
    ],
)
def test_composition_errors(pair, change, message):
    _, ext = pair
    _edit(ext, change)
    assert any(message in f.message for f in layout.check(ext).errors), [f.message for f in layout.check(ext).errors]


def test_a_modified_base_is_caught(pair):
    _, ext = pair
    (ext / "base" / "gemmini-mlir" / "conversion" / "tile_to_isa" / "__init__.py").write_text(
        "def convert(t): return t\n"
    )
    messages = [f.message for f in layout.check(ext).errors]
    assert any("was modified since it was pinned" in m for m in messages)


def test_a_kernels_repository_is_declared_not_probed(tmp_path):
    repo = tmp_path / "vme-kernels"
    (repo / "kernels").mkdir(parents=True)
    (repo / "kernels" / "gemm.c").write_text("void gemm(void) {}\n")
    (repo / "README.md").write_text("kernels\n")
    (repo / "merlin-oot.json").write_text(json.dumps({
        "schema": "merlin.oot", "target": "vme", "kind": "kernels", "units": [{"name": "saturn_vme"}],
        "kernels": [{"name": "gemm_i8", "unit": "saturn_vme", "abi": "void(int32_t*, const int8_t*, const int8_t*)",
                     "path": "kernels/gemm.c"}]}))  # fmt: skip
    report = layout.check(repo)
    assert report.ok and report.manifest.kind == "kernels"
    with raises(RuntimeError, contains="only compiler repositories are probed"):
        probe.probe(repo, count=1, seed=1)
