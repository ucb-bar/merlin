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
from merlin.contracts.dialects.machine import generate_machine


def test_handwritten_atlas(tmp_path):
    if not all(
        os.environ.get(key) for key in ("ATLAS_HAND_REPO", "ATLAS_EMIT", "MACHINE_OPT")
    ):
        pytest.skip("set ATLAS_HAND_REPO to an atlas-mlir checkout, ATLAS_EMIT to its atlas-emit and MACHINE_OPT to machine-opt built from the generated Atlas dialect")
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
    state = "!atlas_isa.state"
    stream = [f'%s0 = "atlas_isa.start"() : () -> {state}']
    for i, (fixture, word) in enumerate(zip(fixtures, words, strict=True)):
        name, operands = decode(design.isa["instructions"], word)
        assert name == fixture[2]
        attrs = ", ".join(f"word_{k} = {v} : ui64" for k, v in operands.items())
        generated.append(f'"atlas_isa.{name.lower()}"() {{{attrs}}} : () -> ()')
        stream.append(f'%s{i+1} = "atlas_isa.{name.lower()}"(%s{i}) {{{attrs}}} : ({state}) -> {state}')
    path = tmp_path / "hand-words.mlir"
    path.write_text("module {\n" + "\n".join(generated) + "\n}")
    encoded = subprocess.check_output(
        [os.environ["MACHINE_OPT"], "--encode-words", path], text=True
    )
    assert [int(line.split()[1]) for line in encoded.splitlines()] == words
    path.write_text("module {\n" + "\n".join(stream) + "\n}")
    encoded = subprocess.check_output([os.environ["MACHINE_OPT"], "--encode", path], text=True)
    assert [int(line.split()[1]) for line in encoded.splitlines()] == words
    # Both streams use the same SSA labels. Reusing an older state must reject
    # the whole program before either emitter writes a partial word sequence.
    for tool, flags, source in [
        (os.environ["ATLAS_EMIT"], [], cases.program(fixtures)),
        (os.environ["MACHINE_OPT"], ["--encode"], path.read_text()),
    ]:
        invalid = source.replace("(%s1)", "(%s0)", 1)
        refused = subprocess.run([tool, *flags, "-"], input=invalid, text=True, capture_output=True)
        assert refused.returncode != 0 and not refused.stdout


def test_virtual_signature_against_handwritten():
    if not all(os.environ.get(key) for key in ("ATLAS_OPT", "TILE_OPT")):
        pytest.skip("set ATLAS_OPT to the atlas-opt of atlas-mlir and TILE_OPT to tile-opt built from the generated Atlas dialect")
    # atlas-mlir represents a complete tile with an opaque type. The derived op
    # specializes its unit and expresses the same value using a ranked tensor.
    signatures = [
        (os.environ["ATLAS_OPT"], '"atlas.virtual_mxu_matmul"', '{unit = 0 : i32}',
         "!atlas.virtual_fp8", "!atlas.virtual_bf16"),
        (os.environ["TILE_OPT"], '"atlas_tile.mxu0_matmul"', '',
         "tensor<32x32xf8E4M3FN>", "tensor<32x32xbf16>"),
    ]
    for tool, op, attrs, fp8, bf16 in signatures:
        for lhs, rhs, result, legal in [
            (fp8, fp8, bf16, True), (bf16, fp8, bf16, False),
            (fp8, bf16, bf16, False), (fp8, fp8, fp8, False),
        ]:
            source = (f'module {{ func.func @probe(%a: {lhs}, %w: {rhs}) -> {result} {{\n'
                      f' %v = {op}(%a, %w) {attrs} : ({lhs}, {rhs}) -> {result}\n'
                      f' func.return %v : {result}\n}} }}')
            checked = subprocess.run([tool, "-"], input=source, text=True, capture_output=True)
            assert (checked.returncode == 0) == legal, checked.stderr


def test_virtual_execution_against_handwritten_oracle(tmp_path, monkeypatch):
    if not os.environ.get("ATLAS_HAND_REPO"):
        pytest.skip("set ATLAS_HAND_REPO to an atlas-mlir checkout: its test/test_mxu_numerics.py is the exact-rational reference")
    from merlin.contracts.dialects.tile_runner import run

    tests = Path(os.environ["ATLAS_HAND_REPO"]) / "test"
    monkeypatch.syspath_prepend(str(tests))
    spec = importlib.util.spec_from_file_location("atlas_rational", tests / "test_mxu_numerics.py")
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    root = tmp_path / "generated"
    generate_machine(load_design(Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"), root)
    rng = random.Random(761)
    domain = [x for x in range(256) if ((x >> 3) & 15) != 15]
    a, w = (bytes(rng.choices(domain, k=1024)) for _ in range(2))
    actual = run(root, root / "tests/tile/mxu0_matmul.mlir", "mxu0_matmul", a, w)
    expected = b"".join(oracle.dot(w[j:j+32], a[i:i+32]).to_bytes(2, "little")
                        for i in range(0, 1024, 32) for j in range(0, 1024, 32))
    assert actual == expected
