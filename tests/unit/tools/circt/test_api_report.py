from merlin.cli import main
from merlin.tools.circt import api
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
