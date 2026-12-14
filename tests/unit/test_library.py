"""Prompt frontmatter, trait-based selection and staging."""

from pathlib import Path

import pytest

from tests.assertions import raises

from merlin import library
from merlin.contracts import load_design
from merlin.contracts.traits import derive

DESIGNS = Path(__file__).resolve().parents[2] / "examples" / "designs"


def write(root, rel, requires=(), any_=(), body="Guidance.\n"):
    path = root / f"{rel}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    front = [f"id: {rel}", f"title: {rel}", f"requires: {list(requires)!r}".replace("'", '"'),
             f"any: {list(any_)!r}".replace("'", '"'), "facts: []", "sources: []"]
    path.write_text("---\n" + "\n".join(front) + "\n---\n" + body)
    return path


def test_selection_follows_requires_and_any(tmp_path):
    write(tmp_path, "compute/systolic", ["systolic"])
    write(tmp_path, "communication/mmio", ["mmio_csr"])
    write(tmp_path, "numerics/float", any_=["bf16", "fp8"])
    write(tmp_path, "method/evidence")
    prompts = library.load(tmp_path)
    gemmini = derive(load_design(DESIGNS / "gemmini" / "spec"))
    atlas = derive(load_design(DESIGNS / "atlas" / "spec"))
    assert [p.id for p in library.select(gemmini, prompts)] == ["compute/systolic", "method/evidence"]
    assert [p.id for p in library.select(atlas, prompts)] == [
        "communication/mmio", "compute/systolic", "method/evidence", "numerics/float"]
    mmio = next(p for p in prompts if p.id == "communication/mmio")
    assert mmio.reason(gemmini) == "missing ['mmio_csr']"


@pytest.mark.parametrize("front, message", [
    ('id: other\ntitle: t\nrequires: []\nany: []\nfacts: []\nsources: []', "is not its path"),
    ('id: x\ntitle: t\nrequires: ["gemmini"]\nany: []\nfacts: []\nsources: []', "not traits"),
    ('id: x\ntitle: t\nrequires: []\nany: []\nfacts: []', "needs"),
])
def test_malformed_frontmatter_is_refused(tmp_path, front, message):
    path = tmp_path / "x.md"
    path.write_text(f"---\n{front}\n---\nbody\n")
    with raises(ValueError, contains=message):
        library.parse(path, tmp_path)


def test_staging_copies_the_selection_with_digests(tmp_path):
    write(tmp_path / "src", "compute/systolic", ["systolic"])
    prompts = library.load(tmp_path / "src")
    record = library.stage(prompts, tmp_path / "out")
    assert (tmp_path / "out" / "compute" / "systolic.md").read_text() == (tmp_path / "src/compute/systolic.md").read_text()
    assert set(record["prompts"]) == {"compute/systolic"}
    with pytest.raises(FileExistsError):
        library.stage(prompts, tmp_path / "out")


def test_agent_templates_are_separate_from_the_optimization_library():
    from merlin.agent import prompts

    package = DESIGNS.parents[1] / "src" / "merlin"
    assert not (package / "prompts").exists()
    assert prompts.ROOT == package / "agent" / "prompts"
    assert "You are working inside a harness" in prompts.text("developer/harness")
    assert library.prompt_root() == DESIGNS.parents[1] / "lib" / "prompts"
    assert (library.prompt_root() / "mechanisms/catalog.json").is_file()
    assert not any(p.id.startswith(("developer/", "turns/", "roles/")) for p in library.load())


def test_every_library_prompt_parses():
    for prompt in library.load():
        assert prompt.body.strip(), prompt.id


@pytest.mark.parametrize("name, present, absent", [
    ("gemmini", {"compute/systolic", "communication/rocc", "memory/scratchpad-accumulator", "numerics/int8-int32-accumulation"},
     {"communication/mmio-csr", "numerics/block-scaled", "compute/simt"}),
    ("atlas", {"compute/systolic", "communication/mmio-csr", "communication/dma", "numerics/mixed-precision-float"},
     {"communication/rocc", "memory/scratchpad-accumulator", "numerics/int8-int32-accumulation"}),
    ("mx_gemmini", {"compute/systolic", "communication/rocc", "numerics/block-scaled", "numerics/mixed-precision-float"},
     {"compute/vector", "communication/mmio-csr"}),
])
def test_library_selection_follows_each_designs_traits(name, present, absent):
    chosen = {p.id for p in library.select(derive(load_design(DESIGNS / name / "spec")))}
    assert present <= chosen and not absent & chosen
    assert {"method/evidence", "method/generalization"} <= chosen
