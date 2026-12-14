"""Residual blocks as model sites: finding them in a prepared program, cutting them out, their operands."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from oot_fixtures import fake_sims, make_compiler

from merlin.oot.grading import blocks, families
from merlin.oot.grading import run as execution
from merlin.verification import reference

BUNDLE = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "int8"


def _network() -> str:
    """A small prepared CNN: a stem convolution and ReLU, an identity block, a projection block at stride 2."""
    body = families.Writer()
    args = [families.Arg("image", (1, 3, 8, 8), "i8"), families.Arg("stem_weights", (16, 3, 3, 3), "i8"),
            families.Arg("stem_scale", (16,), "f32"), families.Arg("stem_bias", (16,), "f32")]  # fmt: skip
    stem, shape = body.conv("%image", [1, 3, 8, 8], "%stem_weights", "%stem_scale", "%stem_bias", 16, 3, 1, 1e-4)
    x = body.relu(stem, shape)
    x, shape, first = families.bottleneck(body, x, shape, 4, 16, 1, False, prefix="a_")
    x, shape, second = families.bottleneck(body, x, shape, 8, 32, 2, True, prefix="b_")
    return families.module([*args, *first, *second], body, [(x, shape, "f32")])


def _parsed():
    text = _network()
    module = reference.parse(text)
    params = execution.signature(text)
    return module, execution.inputs_for(params, 1, 0)


def test_blocks_are_found_with_their_shortcuts():
    module, _ = _parsed()
    found = blocks.blocks(module, "forward")
    assert [(b.name, b.shortcut, b.shape) for b in found] == [
        ("forward.block0", "identity", (1, 16, 8, 8)),
        ("forward.block1", "projection", (1, 32, 4, 4)),
    ]
    first, second = found
    assert first.end < second.start  # the second starts after the first block's output
    assert first.macs == 64 * (16 * 4 + 9 * 4 * 4 + 4 * 16)
    assert second.macs == 64 * 16 * 8 + 16 * (9 * 8 * 8 + 8 * 32 + 16 * 32)


def test_the_block_family_is_one_block():
    from merlin.oot.grading.probe import draw

    for program in draw(4, 9, kinds=("block",), max_dim=16):
        module = reference.parse(program.text)
        (found,) = blocks.blocks(module, "forward")
        assert found.shortcut == program.shape["shortcut"] and found.start == 0
        params = execution.signature(program.text)
        inputs = execution.inputs_for(params, 9, 0)
        blocks.capture(module, inputs, [found])
        # The cut is the whole program: the same arguments, the same output.
        assert len(found.inputs) == len(inputs)
        assert np.array_equal(found.golden, reference.evaluate(module, inputs)[0])


def test_a_cut_block_reproduces_the_model():
    module, arguments = _parsed()
    found = blocks.blocks(module, "forward")
    blocks.capture(module, arguments, found)
    for b in found:
        assert b.data == "model" and b.golden is not None
        params = execution.signature(b.text)
        # The block input, then every weight, scale and bias the block reads, as arguments; constants copied in.
        assert params[0].shape == ((1, 16, 8, 8)) and params[0].element == "f32"
        weights = [p for p in params[1:] if not p.output]
        assert len(weights) == (9 if b.shortcut == "identity" else 12)
        (out,) = reference.evaluate(reference.parse(b.text), b.inputs)
        assert np.array_equal(out, b.golden)
    # The last block's output is the network's.
    (whole,) = reference.evaluate(module, arguments)
    assert np.array_equal(found[-1].golden, whole)


def test_a_cut_that_does_not_reproduce_the_model_is_an_error(monkeypatch):
    module, arguments = _parsed()
    found = blocks.blocks(module, "forward")
    real = reference.evaluate

    def off_by_one(module, inputs, **kwargs):
        values = real(module, inputs, **kwargs)
        return [v + 1 for v in values] if not kwargs else values

    monkeypatch.setattr(reference, "evaluate", off_by_one)
    try:
        blocks.capture(module, arguments, found[:1])
    except RuntimeError as error:
        assert "does not reproduce" in str(error)
    else:
        raise AssertionError("a wrong cut was accepted")


def test_choice_is_seeded_and_bounded():
    module, _ = _parsed()
    found = blocks.blocks(module, "forward")
    chosen, skipped = blocks.choose(found, 1, seed=4, max_macs=None)
    assert chosen == blocks.choose(found, 1, seed=4, max_macs=None)[0] and len(chosen) == 1
    assert skipped[0]["reason"] == "not drawn"
    small, skipped = blocks.choose(found, 2, seed=4, max_macs=found[0].macs)
    assert [b.name for b in small] == ["forward.block0"] and "MACs" in skipped[0]["reason"]


def test_a_model_without_residual_blocks_fails_qualification(tmp_path, monkeypatch):
    class Tools:
        bin = tmp_path

        def compile_env(self):
            return {}

    sims = fake_sims(tmp_path / "sims", monkeypatch, "cycle-approx")
    result = blocks.qualify_blocks(make_compiler(tmp_path / "r"), BUNDLE, out=tmp_path / "out", tools=Tools(),
                                   sims=sims)  # fmt: skip
    assert not result["passed"] and result["checks"][-1] == {
        "name": "blocks", "passed": False, "detail": "no residual block found"}
    assert result["metrics"]["fidelity"] == "cycle-approx" and result["metrics"]["blocks_total"] == 0


def test_paired_blocks_check_the_same_capture_on_both_sides(tmp_path, monkeypatch):
    text = _network()
    _, arguments = _parsed()
    monkeypatch.setattr(blocks, "prepare", lambda _: [SimpleNamespace(name="forward", prepared_text=text)])
    monkeypatch.setattr(blocks, "load_program", lambda *_, **__: SimpleNamespace(arguments=arguments))
    observed = {}

    def measure(repo, *_, inputs, goldens, **__):
        observed[repo.name] = (inputs, goldens[0])
        cycles = 50 if repo.name == "candidate" else 75
        return execution.Outcome("forward.block0", "block", {}, True, cycles=cycles)

    monkeypatch.setattr(execution, "_one", measure)
    tools = SimpleNamespace(bin=tmp_path, compile_env=lambda: {})
    sims = fake_sims(tmp_path / "sims", monkeypatch, "cycle-approx")
    result = blocks.qualify_blocks(make_compiler(tmp_path / "candidate"), BUNDLE,
                                   baseline=make_compiler(tmp_path / "baseline"), out=tmp_path / "out",
                                   count=1, tools=tools, sims=sims)
    assert result["passed"] and result["metrics"]["speedup"] == 1.5
    assert observed["baseline"][0] is observed["candidate"][0]
    assert observed["baseline"][1] is observed["candidate"][1]
