"""The core operator suite: its roster, the program made from one call, and the choice of the call."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("m2m.api")

from tests.assertions import raises  # noqa: E402

from merlin.testgen.support import core  # noqa: E402
from merlin.testgen.support.core import CoreCall, comparison, find_calls, generate_core, rank, results, roster  # noqa: E402


def made(overload, *args, **kwargs):
    model = CoreCall(overload, args, kwargs)
    return model, model.inputs()


def test_the_roster_is_the_tagged_overloads_and_the_extra_ones():
    names = roster()
    assert names == sorted(set(names)) and all(torch.Tag.core in core.resolve(name).tags for name in names)
    extra = "aten._fft_c2r.default"
    assert extra not in names and set(roster([extra])) == {*names, extra}
    with raises(ValueError, contains="not an installed ATen overload: aten.no_such.default"):
        roster(["aten.no_such.default"])


def test_a_written_operand_is_returned_and_the_input_is_kept():
    model, inputs = made("aten.atan2.out", torch.ones(2), torch.ones(2), out=torch.zeros(2))
    found, = results(model, inputs)
    torch.testing.assert_close(found, torch.full((2,), torch.pi / 4))
    assert inputs[2].tolist() == [0, 0]
    model, inputs = made("aten.resize_.default", torch.arange(6.0), [2, 3])
    assert results(model, inputs)[0].tolist() == [[0, 1, 2], [3, 4, 5]] and inputs[0].shape == (6,)


def test_a_complex_tensor_is_a_real_one_at_the_boundary():
    signal = torch.tensor([1 + 2j, 3 - 1j, 2 + 0j])
    model, inputs = made("aten._fft_c2r.default", signal, [0], 0, 4)
    assert inputs[0].shape == (3, 2) and not inputs[0].is_complex()
    torch.testing.assert_close(results(model, inputs)[0], torch._fft_c2r(signal, [0], 0, 4))
    model, inputs = made("aten._fft_r2c.default", torch.arange(4.0), [0], 0, True)
    assert results(model, inputs)[0].shape == (3, 2)


def test_a_number_is_a_tensor_without_axes():
    found, = results(*made("aten.sym_size.int", torch.zeros(3, 5), 1))
    assert found.shape == () and found.dtype == torch.int64 and found.item() == 5
    found, = results(*made("aten._local_scalar_dense.default", torch.tensor([True])))
    assert found.dtype == torch.bool and found.item()


def test_a_random_operator_starts_from_one_state():
    model, inputs = made("aten.rand.default", [8])
    assert torch.equal(results(model, inputs)[0], results(model, inputs)[0])
    assert comparison(model, inputs) == "values"


def test_uninitialized_memory_is_compared_by_type_and_shape():
    assert comparison(*made("aten.empty.memory_format", [64])) == "metadata"
    assert comparison(*made("aten.neg.default", torch.tensor([1.0, float("nan")]))) == "values"


def test_a_telling_call_goes_first():
    given = torch.arange(24.0)
    best = rank([given], [given + 1])
    assert not any(best[:4])
    zero = torch.zeros(())
    for inputs, outputs in (([given], [zero]), ([given], [given / 0]), ([given.double()[:0]], [given[:0]]), ([given], [given * 0]),
                            ([given], [given]), ([given], [given.to(torch.int16) + 1])):
        assert any(rank(inputs, outputs)[:4]) and best < rank(inputs, outputs)
    assert best < rank([given[:4]], [given[:4] + 1])  # A small call shows less.


@pytest.fixture(scope="module")
def searched():
    return find_calls(["aten.erf.default", "aten.bitwise_or.Scalar", "aten.prod.default"], 4)


def test_calls_come_from_the_samples_and_else_from_the_schema(searched):
    sources = {name: core._unpack(next(iter(calls.values()))[1])[0] for name, calls in searched.items()}
    assert sources["aten.erf.default"].endswith(" sample") and sources["aten.bitwise_or.Scalar"] == "schema"
    assert all(len(calls) <= core.TRIED for calls in searched.values())


def test_a_lone_result_shows_more_than_zero_or_its_only_input(searched):
    _, args, kwargs = core._unpack(next(iter(searched["aten.prod.default"].values()))[1])
    model, inputs = made("aten.prod.default", *args, **kwargs)
    result, = results(model, inputs)
    assert result.item() != 0 and inputs[0].unique().numel() >= core.DISTINCT


def test_the_best_call_of_each_type_goes_before_a_second_one_of_another():
    calls = {(kind, text): ((False,) * 4 + (size,), b"") for kind, text, size in (
        ("float", "a", 1), ("float", "b", 2), ("int", "c", 3), ("int", "d", 4))}
    calls["bool", "e"] = ((True,) + (False,) * 3 + (0,), b"")
    found = {}
    core._merge(found, {"op": calls})
    assert [text for _, text in found["op"]] == ["a", "c", "b", "d", "e"]


@pytest.fixture
def calls(monkeypatch):
    """Give the generator these calls instead of a search, best first."""
    def use(**given):
        monkeypatch.setattr(core, "find_calls", lambda names, jobs: {
            name: {((), str(i)): ((), core._pack("test", args, {})) for i, args in enumerate(given[name.split(".")[1]])}
            for name in names if name.split(".")[1] in given})
    return use


def test_the_suite_holds_a_program_with_the_result_of_pytorch_for_each_overload(tmp_path, calls):
    left, right = torch.randn(3, 4), torch.randn(4, 2)
    calls(mm=[(left, right)], neg=[(left,)])
    names = ["aten.mm.default", "aten.neg.default"]
    report = generate_core(tmp_path / "suite", only=names, jobs=2)
    assert [row["overload"] for row in report["operators"]] == names
    assert json.loads((tmp_path / "suite/core.json").read_text()) == report
    manifest = json.loads((tmp_path / "suite/programs/bundle.json").read_text())
    assert [row["name"] for row in manifest["programs"]] == [row["program"] for row in report["operators"]]
    program = manifest["programs"][0]
    golden = program["results"][0]
    with np.load(tmp_path / "suite/programs" / program["dir"] / golden["golden"]) as stored:
        np.testing.assert_array_equal(stored[golden["key"]], (left @ right).numpy())
    with raises(FileExistsError, contains="fresh output directory"):
        generate_core(tmp_path / "suite", only=names)


def test_a_refused_call_is_followed_by_the_next_and_an_overload_without_one_is_kept(tmp_path, calls):
    calls(mm=[(torch.ones(3, 4), torch.ones(3, 4)), (torch.randn(3, 4), torch.randn(4, 2))],
          neg=[(torch.ones(2, dtype=torch.bool),)] * 2)
    report = generate_core(tmp_path / "suite", only=["aten.mm.default", "aten.neg.default", "aten.relu.default"], jobs=2)
    mm, neg, relu = report["operators"]
    assert mm["program"] and len(mm["refused"]) == 1
    assert "program" not in neg and neg["refusal"].startswith("export: ") and len(neg["refused"]) == 2
    assert relu["refusal"] == "no legal call found"


def test_an_overload_outside_the_roster_is_refused(tmp_path):
    with raises(ValueError, contains="not in the roster: aten._fft_c2r.default"):
        generate_core(tmp_path / "suite", only=["aten._fft_c2r.default"])


def test_a_program_that_lost_a_result_is_refused(tmp_path, monkeypatch):
    import m2m.api

    convert = m2m.api.convert
    monkeypatch.setattr(m2m.api, "convert", lambda exported, inputs: convert(
        torch.export.export(CoreCall("aten.neg.default", (inputs[0],), {}), inputs), inputs))
    model = (torch.randn(4, 4), 1)
    row = core._capture(tmp_path, ("aten.max.dim", core._pack("test", model, {})))
    assert row["refusal"] == "the importer returns 1 of 2 results"


@pytest.mark.parametrize("refused", [False, True])
def test_the_command_names_what_has_no_program(tmp_path, monkeypatch, capsys, refused):
    from merlin.cli import main

    row = {"overload": "aten.x.default", "refused": []} | ({"refusal": "why"} if refused else {"program": "x"})
    monkeypatch.setattr(core, "generate_core", lambda out, **options: {"operators": [row]})
    assert main(["design", "core", "--out", str(tmp_path / "s")]) == int(refused)
    printed = capsys.readouterr().out
    assert ("aten.x.default: why" in printed) == refused and f"{int(not refused)}/1 operations" in printed
