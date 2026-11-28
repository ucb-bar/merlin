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
    assert main(["verify", str(FIXTURES / "int8"), "--json", str(tmp_path / "r.json")]) == 0
    assert '"ok": true' in capsys.readouterr().out and (tmp_path / "r.json").is_file()
