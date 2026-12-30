"""Separate calibration from measurement, and refuse leakage across panels."""

import json
from types import SimpleNamespace

import pytest

from merlin.common.digest import canonical_sha256
from merlin.tools.cca import calibration

CHANGE = "dense.stage_weights"
TARGET = {"spec_sha256": "independent"}


def _stats(loads=20):
    return dict(costs=dict(dynamic_issues=80, static_issue_sites=12, configuration_issues=3,
                           waits=1, operand_rows=100, accumulator_rows=16),
                loads=loads, bytes=4096, fresh=12, resident=4)


def _panel(start):
    domain = dict(invocation_protocol="single", scope_sha256="kernel", device_sha256="device", engine="model")
    cases = {}
    for i in range(start, start + 6):
        cases[str(i)] = dict(
            before=dict(commands_sha256="old", modeled_cycles=110, domain=domain),
            after=dict(commands_sha256="new", modeled_cycles=100, domain=domain),
            static=dict(shape=str(i), features=calibration.features(_stats(), _stats(10))))
    panel = dict(schema="merlin.cca_panel.v1", revision=calibration.revision(CHANGE),
                 cases=cases, target=TARGET, transformation=CHANGE)
    return panel | {"citation": canonical_sha256(panel)}


def test_qualified_forecasts_only_on_new_in_range_schedules(tmp_path):
    train, validate, out = (tmp_path / name for name in ("train", "validate", "model"))
    train.write_text(json.dumps(_panel(0)))
    validate.write_text(json.dumps(_panel(6)))
    assert calibration.run(SimpleNamespace(train=[train], validate=[validate], out=out, rtl=False)) == 0
    model = json.loads(out.read_bytes())
    assert model["qualified"] and model["trials"] == 6

    def predict(shape="12", target=TARGET, loads=10):
        return calibration.forecast(model, target, CHANGE, _stats(), _stats(loads), shape=shape)

    prediction = predict()
    assert prediction["decision"] == "trial" and prediction["timing"] == "unmeasured"
    assert prediction["estimated_speedup"] == pytest.approx(1.1)
    assert predict(shape="0")["decision"] == predict(shape="8")["decision"] == "abstain"
    assert predict(target={})["decision"] == "abstain"
    assert predict(loads=9)["outside"] and predict(loads=9)["decision"] == "abstain"
    model["margin"] = 0.5
    with pytest.raises(ValueError, match="changed calibration"):
        predict()


def test_withhold_for_a_single_bad_recommendation_even_when_mean_error_improves():
    a, b = (list(calibration.observations(_panel(i))) for i in (0, 6))
    b[0]["gain"] = -0.01
    model = calibration.qualify(a, b)
    assert model["error"] < model["neutral_error"]
    assert not model["qualified"] and model["non_wins"] == 1
    assert calibration.forecast(model, TARGET, CHANGE, {}, {}, shape="new")["decision"] == "abstain"
    with pytest.raises(ValueError, match="repeated workload"):
        calibration.qualify(a, a)
    with pytest.raises(ValueError, match="five"):
        calibration.qualify(a, b[:2])
    b[0]["domain"]["revision"] = "changed"
    with pytest.raises(ValueError, match="cannot pool"):
        calibration.qualify(a, b)
    b[0]["gain"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        calibration.qualify(a, b)


def test_changed_panel_and_missing_timing_are_refused():
    panel = _panel(0)
    with pytest.raises(ValueError, match="missing paired RTL"):
        list(calibration.observations(panel, rtl=True))
    panel["cases"].pop("0")
    with pytest.raises(ValueError, match="changed screening"):
        list(calibration.observations(panel))


def _recite(record):
    record.pop("citation", None)
    record["citation"] = canonical_sha256(record)
    return record


@pytest.mark.parametrize("cycles,expected", [(100, False), (101, False), (102, True)])
def test_parity_is_inclusive_in_both_splits(cycles, expected):
    from math import log

    train, validate = (list(calibration.observations(_panel(i))) for i in (0, 6))
    for row in train + validate:
        row["gain"] = log(cycles / 100)
    model = calibration.qualify(train, validate)
    assert model["qualified"] is expected
    assert model["outside"] == 0 and model["median_error"] == 0
    assert model["trials"] == (6 if expected else 0)
    if cycles == 101:
        assert calibration.qualify(train, validate, band_bps=0)["qualified"]
    with pytest.raises(ValueError, match="parity band"):
        calibration.qualify(train, validate, band_bps=True)


def test_fifth_neighbor_ties_do_not_select_a_favorable_label():
    train, validate = (list(calibration.observations(_panel(i))) for i in (0, 6))
    for i, row in enumerate(train):
        row["gain"] = 0.1 if i < 3 else -0.1
    a = calibration.qualify(train, validate)
    b = calibration.qualify(train[::-1], validate)
    assert a["validation"] == b["validation"]
    assert a["validation"][0]["estimate"] == 0
    assert not a["qualified"]
    a["qualified"] = True
    with pytest.raises(ValueError, match="verdict"):
        calibration.forecast(_recite(a), TARGET, CHANGE, {}, {}, shape="unseen")


def test_single_parity_result_blocks_recommendations():
    from math import log

    train, validate = (list(calibration.observations(_panel(i))) for i in (0, 6))
    validate[0]["gain"] = log(1.01)
    model = calibration.qualify(train, validate)
    assert model["trials"] == 6 and model["non_wins"] == 1
    assert not model["qualified"]


def test_rehashing_a_mismatched_pair_cannot_qualify_it():
    panel = _panel(0)
    pair = panel["cases"]["0"]
    pair["after"]["domain"] = dict(pair["before"]["domain"], host="different")
    with pytest.raises(ValueError, match="domains"):
        list(calibration.observations(_recite(panel)))
    pair["after"]["domain"] = pair["before"]["domain"]
    for arm in ("before", "after"):
        pair[arm]["rtl"] = {"call_cycles": 101, "emulator": arm}
    with pytest.raises(ValueError, match="RTL builds"):
        list(calibration.observations(_recite(panel), rtl=True))
    pair["after"]["modeled_cycles"] = False
    with pytest.raises(ValueError, match="integer cycle counts"):
        list(calibration.observations(_recite(panel)))


def test_balanced_splits_count_every_partition_without_picking_a_model():
    from merlin.tools.cca.split_audit import balanced_splits

    rows = list(calibration.observations(_panel(0))) + list(calibration.observations(_panel(6)))
    audit = balanced_splits(rows[:10])
    assert audit["splits"] == audit["qualified"] == audit["tied_median"] == 252
    assert audit["queries"] == 1260 and audit["trials"] == {5: 252}
    for invalid in (rows[:9], rows + rows):
        with pytest.raises(ValueError, match="small panel"):
            balanced_splits(invalid)
