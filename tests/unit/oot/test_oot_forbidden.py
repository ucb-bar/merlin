"""The format tier compiles one program and scans it for the design's forbidden instructions."""

from pathlib import Path

from oot_fixtures import make_compiler

from merlin.oot.grading import forbidden
from merlin.oot.repository import layout

GEMMINI = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini"
RULE = "software.forbidden_instructions.hardware_loop"


def policy():
    return forbidden.load(design=GEMMINI / "spec")


def test_the_policy_names_the_machine_ops_of_the_forbidden_instructions():
    p = policy()
    assert p.ops["loop_ws"] == "LOOP_WS" and p.ops["loop_conv_ws_config_6"] == "LOOP_CONV_WS_CONFIG_6"
    assert "mvin" not in p.ops and forbidden.load(design=GEMMINI.parent / "atlas") is None
    assert forbidden.load(design=GEMMINI).rules == p.rules  # the design directory or its spec/


def test_ops_insn_lines_and_words_of_forbidden_instructions_are_found():
    text = "\n".join([
        '"gemmini_isa.mvin"() : () -> ()',
        "gemmini_isa.loop_ws() {rs1 = 0 : ui64} : () -> ()",
        '%0 = "my_isa.loop_ws_config_bounds"() : () -> i64',
        "// gemmini_isa.loop_conv_ws in a comment is not an operation",
        '"gemmini_isa.loop_ws_extra"() : () -> ()',
        'llvm.inline_asm ".insn r 0x7b, 3, 8, x0, $0, $1"',
        'llvm.inline_asm ".insn r CUSTOM_3, 3, 15, x0, $0, $1"',
        'llvm.inline_asm ".insn r 0x7b, 3, 2, x0, $0, $1"',
        ".word 0x1200307b",
    ])
    found = forbidden.scan(text, policy(), ["gemmini_tile", "gemmini_isa", "my_isa"])
    assert [instruction for _, instruction in found] == [
        "LOOP_WS", "LOOP_WS_CONFIG_BOUNDS", "LOOP_WS", "LOOP_CONV_WS", "LOOP_WS_CONFIG_BOUNDS"]
    assert forbidden.scan(text, policy(), ["gemmini_tile"])[0][1] == "LOOP_WS"  # .insn lines need no dialect


def _emit_loops(repo: Path) -> None:
    conversion = repo / "conversion" / "tile_to_isa" / "__init__.py"
    text = conversion.read_text()
    assert "'gemmini_isa.op()" in text
    conversion.write_text(text.replace("'gemmini_isa.op()", "'gemmini_isa.loop_ws() : () -> ()\\ngemmini_isa.op()"))


def test_the_format_check_compiles_a_program_and_refuses_a_forbidden_op(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_LOOP_DENY", raising=False)
    monkeypatch.delenv("MERLIN_OOT_DESIGN", raising=False)
    clean = make_compiler(tmp_path / "clean")
    report = layout.check(clean, design=GEMMINI / "spec")
    assert report.ok and not [f for f in report.findings if f.code == forbidden.CODE]
    looping = make_compiler(tmp_path / "loops")
    _emit_loops(looping)
    assert layout.check(looping).ok  # no design: nothing to check against
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(GEMMINI / "spec"))
    report = layout.check(looping)
    errors = [f for f in report.errors if f.code == forbidden.CODE]
    assert not report.ok and len(errors) == 1
    assert f"stage isa (ir/2-isa.mlir) holds gemmini_isa.loop_ws (LOOP_WS), forbidden by {RULE}" in errors[0].message


def test_a_compiler_that_does_not_compile_is_left_to_the_probe(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_LOOP_DENY", raising=False)
    repo = make_compiler(tmp_path / "r")
    (repo / "conversion" / "tile_to_isa" / "__init__.py").write_text(
        'PASS = "x"\n\n\ndef convert(text):\n    raise ValueError("no")\n')
    findings = forbidden.check_repository(repo, GEMMINI)
    assert [(severity, code) for severity, code, _ in findings] == [("warning", forbidden.CODE)]
    assert "the probe reports compile failures" in findings[0][2]
