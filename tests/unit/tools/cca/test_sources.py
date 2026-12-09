import json

from merlin.cli import main


def test_assemble_records_good_words_and_refused_sources(tmp_path):
    assembler = tmp_path / "assembler.py"
    assembler.write_text("def assemble(text):\n    return [int(word, 0) for word in text.split()]\n")
    assembly = tmp_path / "assembly"
    assembly.mkdir()
    (assembly / "good.S").write_text("0x13 0x8067")
    (assembly / "bad.S").write_text("invalid")
    out = tmp_path / "words"

    status = main(["cca", "assemble", str(assembler), str(assembly), "--out", str(out)])

    assert status == 1
    assert (out / "good.hex").read_text() == "00000013\n00008067\n"
    assert set(json.loads((out / "assembly-errors.json").read_text())) == {"bad.S"}
    assert not (out / "bad.hex").exists()
