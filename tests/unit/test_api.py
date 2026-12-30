"""The public Python API and the `merlin verify` command."""

from pathlib import Path

from merlin import api
from merlin.cli import main

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "frontend"


def test_api_round_trip(tmp_path):
    bundle = api.load_bundle(FIXTURES / "session-int8")
    assert [p.name for p in api.prepare(bundle)] == ["encode", "step", "head"]
    report = api.verify(FIXTURES / "session-int8")
    assert report["ok"] and set(report["programs"]) == {"encode", "step", "head"} and len(report["session"]) == 3
    assert (api.inspect(bundle, out=tmp_path / "i") / "REPORT.md").is_file()


def test_merlin_verify_command(tmp_path, capsys):
    assert main(["verify", str(FIXTURES / "int8"), "--require-unanchored", "--json", str(tmp_path / "r.json")]) == 0
    assert '"unanchored": true' in capsys.readouterr().out and (tmp_path / "r.json").is_file()


def test_unanchored_gate_refuses_a_capture_that_only_passes_with_anchors(monkeypatch):
    from merlin.verification import numerical

    def checked(*args, **kwargs):
        return {"ok": True, "capture": [{"ok": False}], "anchored": {"ok": True}}

    monkeypatch.setattr(numerical, "verify_program", checked)
    assert api.verify(FIXTURES / "int8")["ok"]
    report = api.verify(FIXTURES / "int8", require_unanchored=True)
    assert not report["ok"]
    result, = report["programs"].values()
    assert result["anchored"]["ok"] and not result["unanchored_ok"]
