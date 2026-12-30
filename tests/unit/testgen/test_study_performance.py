from copy import deepcopy

from tests.assertions import raises

from merlin.common.digest import canonical_sha256
from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.testgen.workload.study_performance import performance_gate


def _panel(cases):
    return {
        "target": "example",
        "design_sha256": "target-artifact",
        "facts_sha256": "rtl-facts",
        "performance_candidates": {key: {"mapping": "dot", "shape_mkn": shape} for key, shape in cases.items()},
        "performance_cover": {"selected_cases": list(cases)},
        "performance_obligations": ["dot:tile:k", "dot:operand:2:n"],
        "performance_panels": {"bounds": {"cases": ["below", "at", "above"], "covers": ["dot:tile:k"]}},
        "functional_mapping_contracts": [{"mapping": "dot", "tile_mkn": [4, 4, 4]}],
        "captures": [{"application": "decoder", "phases": [{"program": "f", "phase": "step"}]}],
    }


def _case(key, shape, baseline, alternative, *, confirmation=None):
    def run(engine, cycles):
        return {"engine": engine, "passed": True, "timed_cycles": cycles}

    arms = {
        "stream": {"runs": [run("approx", baseline)]},
        "retain": {"runs": [run("approx", alternative)]} if alternative else {"refusal": "capacity"},
    }
    if confirmation:
        for config, cycles in zip(arms.values(), confirmation, strict=True):
            config["runs"].append(run("rtl", cycles))
    return {"case": key, "name": key, "shape_mkn": shape, "arms": arms}


def _receipt(panel, *rows):
    return {"study_panel_sha256": canonical_sha256(panel), "results": rows}


def test_measured_gate_pins_boundary_sides_and_compares_engine_winners():
    panel = _panel({"below": [4, 3, 4], "at": [4, 4, 4], "above": [4, 5, 4], "spills": [4, 5, 9]})
    panel["performance_candidates"]["above"]["application_sites"] = [
        {"application": "decoder", "program": "f", "site": "product"}
    ]
    receipt = _receipt(panel, _case("below", [4, 3, 4], 40, 45), _case("at", [4, 4, 4], 50, 48),
                       _case("above", [4, 5, 4], 60, 46, confirmation=(84, 100)),
                       _case("spills", [4, 5, 9], 78, None))
    gate = performance_gate(panel, receipt, engine="approx", baseline="stream", confirmations=("rtl",))
    assert gate["selected_cases"] == ["above", "at", "below", "spills"]
    assert gate["witnesses"]["dot:tile:k"] == ["below", "at", "above"]
    assert gate["witnesses"]["dot:refusal:retain:capacity"] == ["above", "spills"]
    assert gate["witnesses"]["application:decoder:step:dense"] == ["above"]
    assert gate["crossovers"] == [{"mapping": "dot", "axis": "k", "cases": ["below", "at"],
                                   "winners": [["stream"], ["retain"]]}]
    assert gate["engine_comparisons"][0]["status"] == "reversal"
    assert gate["confirmation_needed"]["rtl"] == ["at", "below"]
    assert "dot:operand:2:n" in gate["uncovered"]
    assert gate == performance_gate(panel, receipt, engine="approx", baseline="stream", confirmations=("rtl",))


def test_holdout_cannot_enter_development_selection():
    panel = _panel({"at": [4, 4, 4]})
    holdout_panel = _panel({"hidden": [4, 9, 4]})
    holdout_panel["source_panel_sha256"] = canonical_sha256(panel)
    archived = _receipt(holdout_panel, _case("hidden", [4, 9, 4], 90, 75, confirmation=(100, 80)))
    receipt = _receipt(panel, _case("at", [4, 4, 4], 50, 48))
    gate = performance_gate(panel, receipt, engine="approx", baseline="stream", confirmations=("rtl",),
                            holdout={"panel": holdout_panel, "receipt": archived})
    assert gate["selected_cases"] == ["at"]
    assert gate["holdout"]["case_count"] == 1
    assert gate["holdout"]["timings"]["rtl"]["hidden"]["best_checked"] == ["retain"]
    overlap = deepcopy(holdout_panel)
    overlap["performance_candidates"]["hidden"]["shape_mkn"] = [4, 4, 4]
    with raises(ValueError, contains="overlaps"):
        performance_gate(panel, receipt, engine="approx", baseline="stream",
                         holdout={"panel": overlap, "receipt": archived})


def test_schedule_receipt_requires_exact_panel_and_unique_timing():
    panel = _panel({"at": [4, 4, 4]})
    row = _case("at", [4, 4, 4], 50, 48)
    receipt = _receipt(panel, row)
    with raises(ValueError, contains="exact study panel"):
        performance_gate({**panel, "facts_sha256": "changed"}, receipt, engine="approx", baseline="stream")
    row["arms"]["stream"]["runs"].append({"engine": "approx", "passed": True, "timed_cycles": 40})
    with raises(ValueError, contains="duplicate"):
        performance_gate(panel, receipt, engine="approx", baseline="stream")
    row["arms"]["stream"]["runs"].pop()
    row["arms"]["stream"]["runs"][0]["engine_build"] = {"sha256": {"simulator": "old"}}
    row["arms"]["retain"]["runs"][0]["engine_build"] = {"sha256": {"simulator": "new"}}
    with raises(ValueError, contains="mix builds"):
        performance_gate(panel, receipt, engine="approx", baseline="stream")


def test_small_module_windows_are_derived_and_accumulate_in_i32():
    import pytest
    from merlin.testgen.workload.study_timing import module_convolution, module_windows

    torch = pytest.importorskip("torch")
    options = {"dilation": [1, 1], "stride": [2, 2], "groups": 1, "padding": [1, 1]}
    application = dict(options, input=[4, 3, 224, 224], weight=[64, 3, 3, 3])
    windows = list(module_windows(application, (8, 16, 8)))
    assert [w["input"][-1] for w in windows] == [16, 24]
    assert windows[0]["weight"] == [32, 3, 3, 3]
    assert not list(module_windows(application, (8, 3, 8)))
    weight = torch.full((2, 3, 3, 3), 127, dtype=torch.int8)
    bias = torch.tensor([42, -13], dtype=torch.int32)
    image = torch.full((1, 3, 16, 16), -128, dtype=torch.int8)
    model = module_convolution(options, weight, bias)
    output = model(image)
    assert output.dtype == torch.int32
    assert output[0, :, 1, 1].tolist() == [27 * 127 * -128 + b for b in [42, -13]]


def test_readout_pair_uses_declared_column_groups_and_preserves_tail():
    from types import SimpleNamespace

    import pytest

    from merlin.testgen.workload.study_timing import _readout_pair, deployed

    torch = pytest.importorskip("torch")
    design = load_design(repo_root() / "examples/designs/gemmini/spec")
    mapping = next(key for key, exits in design.software["readout_bindings"].items()
                   if exits.get("raw", {}).get("bias_preload") and exits.get("scaled", {}).get("scale_columns"))
    m, n, k = design.software["mappings"][mapping]["tile"]
    width = design.software["readout_bindings"][mapping]["scaled"]["scale_columns"]
    window = {"input": [1, k, m, m], "weight": [3 * width, k, 3, 3],
              "stride": [1, 1], "dilation": [1, 1], "padding": [1, 1]}
    compact, runs = _readout_pair(design, mapping, [window], (m, k, n), development=True)
    assert runs == (width, 1) and compact["weight"][0] == width + 1
    assert _readout_pair(design, mapping, [window], (m, k, n), development=False) == (window, (width,) * 3)
    unsupported = SimpleNamespace(software={"readout_bindings": {mapping: {"raw": {}}}})
    assert _readout_pair(unsupported, mapping, [window], (m, k, n), development=True) is None

    acc = torch.tensor([[-1, 3, 5, 1024], [256, 257, 258, 259]], dtype=torch.int32)
    model = deployed(lambda x: x, ((3, 0.5), (1, 0.25)))
    assert model(acc).tolist() == [[0, 2, 2, 127], [127, 127, 127, 65]]


def test_saturating_readouts_prefer_matched_padding_and_distinct_witnesses():
    from merlin.testgen.workload.study_timing import _saturating_windows, _writeback_shape

    design = load_design(repo_root() / "examples/designs/gemmini/spec")
    mapping = next(k for k, r in design.software["readout_bindings"].items() if r["raw"].get("bias_preload"))
    tile = (8, 16, 8)
    first = dict(input=[1, 32, 20, 20], weight=[64, 32, 3, 3], padding=[1, 1], dilation=[1, 1], stride=[1, 1])
    valid = first | {"padding": [0, 0]}
    windows = [first, valid | {"stride": [2, 2]}, valid]
    assert list(_saturating_windows(design, mapping, windows, tile, development=False)) == [first, valid]
    a, b = _saturating_windows(design, mapping, windows, tile, development=True)
    assert a != first and a | {"padding": b["padding"]} == b
    assert a["weight"] == [16, 32, 3, 3]
    report = {"performance_candidates": {
        key: dict(mapping=mapping, shape_mkn=shape, application_occurrences=sites)
        for key, shape, sites in (("long", (48, 256, 64), 1), ("short", (32, 16, 48), 3),
                                  ("synthetic", (64, 1, 64), 0))}}
    assert _writeback_shape(report, mapping, tile, development=False) == (32, 16, 48)


def test_public_modules_reproduce_packed_goldens_from_the_same_parameters(tmp_path):
    import runpy

    import pytest

    from merlin.testgen.workload.study_timing import _biased_capture, _linear_twin, _module_twin

    torch = pytest.importorskip("torch")
    options = dict(stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=1)
    kernel = (3, 2, 3, 5)
    packed = _biased_capture(tmp_path, "window", 41, (2, 7, 9, 3), kernel, options)
    conv = _module_twin(packed, kernel, options)
    weight = torch.arange(-24, 24, dtype=torch.int8).reshape(8, 6)
    x = torch.arange(-8, 8, dtype=torch.int8).reshape(2, 8)
    expected = ((x.int() @ weight.int()).float() * 0.5).round().clamp(-128, 127).to(torch.int8)
    linear = _linear_twin(("projection", tmp_path / "projection", (weight, x), [expected.numpy()]), 0.5)
    for (_, path, inputs, outputs), layer in [(conv, torch.nn.Conv2d), (linear, torch.nn.Linear)]:
        graph = torch.export.load(path / "program.pt2")
        golden = torch.from_numpy(outputs[0])
        assert torch.equal(graph.module()(*inputs), golden)
        case = runpy.run_path(str(path / "program.py"))["Case"]()
        assert isinstance(case.layer, layer)
        assert torch.equal(case(*graph.state_dict.values(), *inputs), golden)
    with pytest.raises(ValueError, match="int32 PyTorch CPU"):
        _module_twin(packed, kernel, options | {"dilation": (1, 2)})


def test_border_representation_preserves_bias_weights_and_integer_outputs():
    import pytest
    from merlin.testgen.workload.study_timing import _window_pair

    torch = pytest.importorskip("torch")
    source = dict(input=[2, 3, 8, 11], weight=[7, 3, 2, 3], dilation=[1, 1], groups=1)
    for padding, stride in (([0, 2], [2, 1]), ("same", [1, 1])):
        window = dict(source, padding=padding, stride=stride)
        (_, first, original), (_, second, extended) = _window_pair(window, "test")
        assert original[0].shape != extended[0].shape
        assert original[1] is extended[1] and original[2] is extended[2]
        assert torch.equal(first(*original), second(*extended))
        assert torch.equal(original[0], next(_window_pair(window, "test"))[2][0])


def test_window_holdout_changes_one_spatial_axis_and_respects_bias_contract(monkeypatch):
    from types import SimpleNamespace
    from merlin.testgen.workload import study_timing as timing

    window = dict(input=[1, 4, 13, 17], weight=[5, 4, 3, 5], padding=[1, 2], stride=[1, 1])
    binding = {"bias_preload": True}
    target = SimpleNamespace(software={"readout_bindings": {"dot": {"raw": binding}},
                                      "mappings": {"dot": {"operand_storage": "data"}}},
                             memory=lambda _: {"bytes": 2048})
    proof = {"sum_abs_bound": 4096, "accumulator_signed_bits": 32}
    monkeypatch.setattr(timing, "_captured_windows", lambda *_: [window])
    monkeypatch.setattr(timing, "signed_dot_derivation", lambda *_: proof)

    def inputs(holdout):
        return [w["input"] for w in timing._streaming_pairs(target, {}, "dot", holdout=holdout)]

    assert inputs(False) == [[2, 4, 13, 17]]
    assert inputs(True) == [[2, 4, 14, 17], [2, 4, 13, 18]]
    proof["accumulator_signed_bits"] = 12
    assert inputs(True) == []
    proof["accumulator_signed_bits"] = 32
    binding.clear()
    assert inputs(False) == []


def test_holdout_rejects_renamed_and_reordered_operands(tmp_path):
    import json
    from merlin.testgen.workload.study_panel import verify_input_split

    def panel(name, widths):
        root = tmp_path / name
        (root / "bundle").mkdir(parents=True)
        args = [{"shape": [width, 3], "dtype": "i8"} for width in widths]
        data = {"programs": [{"name": name, "arguments": args}]}
        (root / "bundle/bundle.json").write_text(json.dumps(data))
        return root

    public = panel("layer", [2, 5, 2])
    copy = panel("other_name", [5, 2, 2])
    distinct = panel("two_inputs", [2, 5])
    verify_input_split([public, None], [distinct])
    with raises(ValueError, contains="repeats the input signature"):
        verify_input_split([public], [copy])
    with raises(ValueError, contains="repeats the input signature"):
        verify_input_split([], [public, copy])
