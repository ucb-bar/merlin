"""Compare every generated mode against the independent handwritten Atlas assembler."""

import importlib.util
import json
import os
import random
import subprocess
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa import decode
from merlin.contracts.machine import generate_machine


def test_handwritten_atlas(tmp_path):
    if not all(
        os.environ.get(key) for key in ("ATLAS_HAND_REPO", "ATLAS_EMIT", "MACHINE_OPT")
    ):
        pytest.skip("requires pinned Atlas test sources and both built native tools")
    repo = Path(os.environ["ATLAS_HAND_REPO"])
    spec = importlib.util.spec_from_file_location(
        "atlas_cases", repo / "test/test_dialect.py"
    )
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    fixtures = cases.variants() + cases.scalar_variants()
    rng = random.Random(17)
    fixtures += [cases.randomized_case(f, rng) for f in fixtures]
    emitted = cases.run(Path(os.environ["ATLAS_EMIT"]), cases.program(fixtures))
    assert emitted.returncode == 0, emitted.stderr
    words = [int(line, 16) for line in emitted.stdout.splitlines()]
    design = load_design(
        Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
    )
    inventory = json.loads((repo / "docs/selected-variant-inventory.json").read_text())
    modes = {m["id"]: m for m in design.isa["instructions"]}
    assert (
        set(modes)
        == {row["id"] for row in inventory["variants"]}
        == {f[2] for f in fixtures}
    )
    for variant in inventory["variants"]:
        row, pattern = modes[variant["id"]], variant["rtl_bitpat"]
        assert row["match"] == int(pattern.replace("?", "0"), 2)
        assert row["mask"] == int("".join("0" if c == "?" else "1" for c in pattern), 2)
    dest = tmp_path / "generated"
    generate_machine(design, dest)
    generated = []
    for fixture, word in zip(fixtures, words, strict=True):
        name, operands = decode(design.isa["instructions"], word)
        assert name == fixture[2]
        attrs = ", ".join(f"word_{k} = {v} : ui64" for k, v in operands.items())
        generated.append(f'"atlas_isa.{name.lower()}"() {{{attrs}}} : () -> ()')
    path = tmp_path / "hand-words.mlir"
    path.write_text("module {\n" + "\n".join(generated) + "\n}")
    encoded = subprocess.check_output(
        [os.environ["MACHINE_OPT"], "--encode", path], text=True
    )
    assert [int(line.split()[1]) for line in encoded.splitlines()] == words
