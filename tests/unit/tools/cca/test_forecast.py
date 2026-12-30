"""Precommit a sequence of transformations on a synthetic renamed machine."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from merlin.common.digest import sha256_file, sha256_text
from merlin.tools.cca import forecast, panel


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    manifest = tmp_path / "panel.json"
    manifest.write_text(json.dumps({"selected_cases": ["one", "two"], "design_sha256": "design"}))
    files = tmp_path / "commands.json"
    files.write_text(json.dumps({"one": "a.mlir", "two": "b.mlir"}))
    for entry in ("a", "b"):
        (tmp_path / f"{entry}.mlir").write_text(entry)
    monkeypatch.setattr(forecast, "load_design", lambda _: SimpleNamespace(sha256="design"))
    binding = SimpleNamespace(spec={"sha256": "design"}, effect_identity={"facts_sha256": "rtl"})
    monkeypatch.setattr(forecast, "load_command_binding", lambda *a, **kw: binding)
    menu = {name: {"interface": "mlir", "level": "commands", "call": name, "cca": {"probe": "order"}}
            for name in ("tile", "slide")}
    monkeypatch.setattr(forecast.library, "catalog", lambda: menu)
    monkeypatch.setattr(forecast.library, "transformations", lambda _: {
        "catalog": {"applicable": [{"id": name} for name in menu]}})
    monkeypatch.setattr(forecast.library, "resolve", lambda name: lambda text, design: text + "+" + name)
    monkeypatch.setattr(forecast.calibration, "revision", lambda name: "source-" + name)
    monkeypatch.setattr(forecast.calibration, "sample", lambda *a, **kw: {
        key: {"decision": "trial", "timing": "unmeasured"} for key in forecast.advice.SCREENS})
    checks = []
    monkeypatch.setattr(forecast.library, "judge", lambda name, old, new, _: checks.append((name, old, new)))
    return SimpleNamespace(panel=manifest, commands_index=files, target="independent", facts="rtl",
                           transformation=["tile", "slide"], out=tmp_path / "out.json", checks=checks)


def test_unmeasured_chain_and_later_reconciliation(inputs):
    assert forecast.run(inputs) == 0
    assert inputs.checks == [("tile", "a", "a+tile"), ("tile", "b", "b+tile"),
                             ("slide", "a+tile", "a+tile+slide"), ("slide", "b+tile", "b+tile+slide")]
    with pytest.raises(FileExistsError):
        forecast.run(inputs)
    pin = sha256_file(inputs.out)
    plan = json.loads(inputs.out.read_bytes())
    first, second = plan["steps"]
    assert second["cases"]["one"]["before"] == first["cases"]["one"]["after"] == sha256_text("a+tile")
    expected = {name: {"before": {"commands_sha256": row["before"]}, "after": {"commands_sha256": row["after"]},
                       "static": row["static"]} for name, row in second["cases"].items()}
    measured = {"panel_sha256": sha256_file(inputs.panel), "target": plan["target"],
                "transformation": "slide", "revision": "source-slide", "cases": expected}
    forecast.reconcile(inputs.out, pin, measured)
    for field, value in (("target", {}), ("panel_sha256", "changed"), ("revision", "other"),
                         ("cases", {"one": expected["one"]})):
        with pytest.raises(ValueError):
            forecast.reconcile(inputs.out, pin, measured | {field: value})
    for mutate in (lambda c: c["after"].update(commands_sha256="other"),
                   lambda c: c["static"]["startup_screen"].update(decision="abstain")):
        changed = deepcopy(measured)
        mutate(changed["cases"]["two"])
        with pytest.raises(ValueError, match="two differs"):
            forecast.reconcile(inputs.out, pin, changed)
    inputs.out.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        forecast.reconcile(inputs.out, pin, measured)


def test_missing_duplicated_and_ineligible_inputs(inputs):
    with pytest.raises(ValueError, match="independent digest"):
        panel.compare(None, None, None, None, forecast=inputs.out, facts=inputs.facts)
    original = inputs.commands_index.read_bytes()
    for index in ('{"one":"a.mlir"}', '{"one":"a.mlir", "one":"a.mlir", "two":"b.mlir"}'):
        inputs.commands_index.write_text(index)
        with pytest.raises(ValueError):
            forecast.run(inputs)
    inputs.commands_index.write_bytes(original)
    inputs.transformation = ["tile", "tile"]
    with pytest.raises(ValueError, match="distinct"):
        forecast.run(inputs)
    inputs.transformation = ["other"]
    with pytest.raises(ValueError, match="applicable"):
        forecast.run(inputs)
    assert not inputs.out.exists()
