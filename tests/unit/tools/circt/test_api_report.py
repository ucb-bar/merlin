from merlin.cli import main
from merlin.tools.circt import api
from merlin.tools.circt.configuration import extraction_options
from merlin.tools.circt.facts import FactSet


def test_extract_writes_facts_and_report_and_show_cites_lines(tmp_path, capsys, fixtures):
    facts = api.extract(top="Top", out=tmp_path, source_root=fixtures, hw=fixtures / "accel.generic.mlir",
                        commands=["Top:io_cmd_*"], name="accel")
    assert FactSet.read(tmp_path / "facts.json").to_json() == facts.to_json()
    page = (tmp_path / "report.html").read_text()
    assert 'class="hl"' in page and "LOAD_CMD" in page and "Ctrl.scala:8:26" in page

    text = api.show(tmp_path, "decode.Ctrl.io_cmd_funct.7f")
    assert ">     8 |   val is_load = funct === LOAD_CMD" in text
    assert "Lookup.scala" not in text

    assert main(["circt", "show", str(tmp_path), "--kind", "storage"]) == 0
    assert "storage.Spad.banks" in capsys.readouterr().out


def test_command_line_extract(tmp_path, capsys, fixtures):
    status = main(["circt", "extract", "--hw", str(fixtures / "accel.generic.mlir"), "--top", "Top",
                   "--source-root", str(fixtures), "--command", "Top:io_cmd_*", "--out", str(tmp_path)])
    assert status == 0 and "2 decode" in capsys.readouterr().out


def test_extract_can_write_facts_without_an_html_report(tmp_path, fixtures):
    facts = api.extract(top="Top", out=tmp_path, source_root=fixtures, hw=fixtures / "accel.generic.mlir",
                        commands=["Top:io_cmd_*"], html=False)
    assert FactSet.read(tmp_path / "facts.json").to_json() == facts.to_json()
    assert not (tmp_path / "report.html").exists()


def test_configured_extract_accepts_explicit_hw_and_declared_commands(tmp_path, capsys, fixtures):
    design = tmp_path / "test_accel"
    design.mkdir()
    (design / "config.py").write_text('CIRCT = {"name":"accel","top":"Top","commands":["Top:io_cmd_*"]}')
    out = tmp_path / "out"
    status = main(["circt", "extract", "--design", str(design), "--hw", str(fixtures / "accel.generic.mlir"),
                   "--source-root", str(fixtures), "--out", str(out), "--no-html"])
    assert status == 0 and "2 decode" in capsys.readouterr().out
    assert FactSet.read(out / "facts.json").inputs["commands"] == ["Top:io_cmd_*"]
    assert (out / "top.generic.mlir").read_bytes() == (fixtures / "accel.generic.mlir").read_bytes()
    assert not (out / "report.html").exists()


def test_configured_hw_wins_over_a_previous_firrtl_run(tmp_path, monkeypatch):
    design = tmp_path / "test_accel"
    design.mkdir()
    (design / "config.py").write_text('CIRCT = {"name":"accel","top":"Top","env_target":"test_previous"}')
    facts = tmp_path / "facts"
    facts.mkdir()
    fir = tmp_path / "old.fir"
    fir.touch()
    FactSet("accel", "Top", {"firrtl": {"path": str(fir)}}).write(facts / "facts.json")
    hw = tmp_path / "current.generic.mlir"
    hw.touch()
    monkeypatch.setenv("MERLIN_TEST_PREVIOUS_FACTS", str(facts))
    monkeypatch.setenv("MERLIN_TEST_ACCEL_GENERIC_HW", str(hw))

    options = extraction_options("test_accel", design=design)

    assert options["hw"] == hw
    assert "fir" not in options
