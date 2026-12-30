"""The format tier compiles one program and scans it for the design's forbidden instructions."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from oot_fixtures import make_compiler

from merlin.oot.grading import forbidden
from merlin.oot.repository import layout
from merlin.oot.repository.manifest import load

GEMMINI = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini"
MX = GEMMINI.parent / "mx_gemmini"
RULE = "isa.LOOP_WS.hw_ctrl"


@pytest.fixture(autouse=True)
def software_only(monkeypatch):
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")


def policy():
    return forbidden.load(design=GEMMINI / "spec")


def test_the_policy_names_the_machine_ops_of_the_forbidden_instructions():
    p = policy()
    assert p.ops["loop_ws"] == "LOOP_WS" and p.ops["loop_conv_ws_config_6"] == "LOOP_CONV_WS_CONFIG_6"
    assert len(p.rules) == 18
    assert p.instruction(0x7B, "normalization") == "CONFIG.normalization"
    assert p.instruction(0x7B, "load") is None
    for row in p.modes:
        unavailable = {"CLKGATE_EN": "CLKGATE_EN.clkgate_en", "STORE_SPAD": "STORE_SPAD.store_spad"}
        expected = row["id"] if row["id"].startswith("LOOP_") else unavailable.get(row["id"])
        assert p.instruction(row["match"]) == expected
    assert "mvin" not in p.ops and forbidden.load(design=GEMMINI.parent / "atlas") is None
    assert forbidden.load(design=GEMMINI).rules == p.rules  # the design directory or its spec/
    assert "LOOP_WS" in forbidden.load(design=MX).rules


def test_binary_policy_follows_executable_boundaries(tmp_path, monkeypatch):
    from merlin.infra.toolchains import ToolNotFound
    from merlin.runtime.artifact import llvm_tool

    try:
        assemble = llvm_tool("llvm-mc")
        llvm_tool("llvm-objdump")
    except ToolNotFound as exc:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {exc}")
    obj = tmp_path / "forward.o"
    assembly = ".text\n.globl forward\nforward:\n  c.nop\n  .word 0x1000307b\n  ret\n"
    argv = [assemble, "-triple=riscv64", "-mattr=+c", "-filetype=obj", "-o", obj]
    subprocess.run(argv, input=assembly, text=True, check=True)
    assert "at 0x2 holds LOOP_WS" in forbidden.check_binary(obj, policy())
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "0")
    assert forbidden.check_binary(obj, forbidden.load(design=MX)) == ""
    with monkeypatch.context() as study:
        study.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
        restricted = forbidden.load(design=MX)
        assert len(restricted.rules) == 25
        assert "isa.LOOP_WS.hw_ctrl" in forbidden.check_binary(obj, restricted)
    assert "LOOP_WS" not in forbidden.load(design=MX).rules
    subprocess.run(argv, input=assembly.replace("  .word 0x1000307b\n", "")
                   + '.section .rodata\n  .word 0x1000307b\n', text=True, check=True)
    assert forbidden.check_binary(obj, policy()) == ""


def test_public_compile_checks_parsed_stages_and_target_identity(tmp_path):
    from merlin.oot.grading import probe

    repo = make_compiler(tmp_path / "repo")
    _emit_loops(repo)
    source = tmp_path / "input.mlir"
    source.write_text("module { func.func @forward() { return } }\n")
    with pytest.raises(RuntimeError, match=r"stage isa .*gemmini_isa.loop_ws"):
        probe.compile(repo, source, tmp_path / "filtered", design=GEMMINI / "spec")
    with pytest.raises(RuntimeError, match="design 'mx_gemmini' does not match compiler target 'gemmini'"):
        probe.compile(repo, source, tmp_path / "mismatch", design=MX / "spec")
    with pytest.raises(RuntimeError, match="select an ordinary directory containing the four views"):
        probe.compile(repo, source, tmp_path / "unbound", design=tmp_path / "missing")


def test_public_compile_checks_executable_assembly_sections(tmp_path):
    from merlin.infra.toolchains import ToolNotFound
    from merlin.oot.grading import probe
    from merlin.runtime.artifact import llvm_tool
    from merlin.runtime.toolchain import Tools, ToolsMissing

    try:
        Tools.find()
        llvm_tool("llvm-objdump")
    except (ToolNotFound, ToolsMissing) as exc:
        pytest.skip(f"needs the RISC-V toolchain (set MERLIN_EXT_CHIPYARD) and llvm-objdump (set MERLIN_MLIR_INSTALL): {exc}")

    repo = make_compiler(tmp_path / "repo")
    source = tmp_path / "input.mlir"
    source.write_text("module { func.func @forward() { return } }\n")
    emitter = repo / "conversion" / "isa_to_llvm" / "__init__.py"
    assembly = ".text\n.globl forward\nforward:\n c.nop\n ret\n.section .rodata\n .word 0x1000307b\n"

    def emit(text):
        emitter.write_text(original + "\ndef emit(text, out):\n"
                           f"    (out / 'forward.S').write_text({text!r})\n"
                           "    return 'forward.S'\n")

    original = emitter.read_text()
    emit(assembly)
    assert probe.compile(repo, source, tmp_path / "allowed", design=GEMMINI / "spec")["artifact"] == "forward.S"
    emit(assembly.replace(" ret", " .word 0x1000307b\n ret"))
    with pytest.raises(RuntimeError, match="at 0x2 holds LOOP_WS"):
        probe.compile(repo, source, tmp_path / "denied", design=GEMMINI / "spec")


def test_a_compiler_emitting_loops_passes_under_mx_gemmini(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_LOOP_DENY", raising=False)
    looping = make_compiler(tmp_path / "loops")
    _emit_loops(looping)
    assert [f[:2] for f in forbidden.check_repository(looping, GEMMINI)] == [("error", forbidden.CODE)]
    # Both designs now have form restrictions. Probe with a matching compiler identity.
    assert "does not match compiler target" in forbidden.check_repository(looping, MX)[0][2]
    for path in looping.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".json", ".toml", ".yaml"):
            path.write_text(path.read_text().replace("gemmini", "mx_gemmini"))
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "0")
    assert forbidden.check_repository(looping, MX) == []


def test_ops_insn_lines_and_words_of_forbidden_instructions_are_found():
    text = "\n".join([
        '"gemmini_isa.mvin"() : () -> ()',
        '"gemmini_isa.loop_ws"() {rs1 = 0 : ui64} : () -> ()',
        '%0 = "my_isa.loop_ws_config_bounds"() : () -> i64',
        "// gemmini_isa.loop_conv_ws in a comment is not an operation",
        '"gemmini_isa.loop_ws_extra"() : () -> ()',
        '"test.comment"() {note = "gemmini_isa.loop_ws"} : () -> ()',
        'llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 8, x0, x0, x0", "~{memory}" : () -> ()',
        'llvm.inline_asm has_side_effects ".insn r CUSTOM_3, 3, 15, x0, x0, x0", "~{memory}" : () -> ()',
        'llvm.inline_asm has_side_effects ".insn r 0x7b, 3, 2, x0, x0, x0", "~{memory}" : () -> ()',
    ])
    found = forbidden.scan(text, policy(), ["gemmini_tile", "gemmini_isa", "my_isa"])
    assert [instruction for _, instruction in found] == [
        "LOOP_WS", "LOOP_WS_CONFIG_BOUNDS", "LOOP_WS", "LOOP_CONV_WS"]
    assert forbidden.scan(text, policy(), ["gemmini_tile"])[0][1] == "LOOP_WS"
    assert forbidden.scan("# .word 0\nlabel: .word 0x1200307b", policy(), [], assembly=True)[0][1] == (
        "LOOP_WS_CONFIG_BOUNDS")


def _emit_loops(repo: Path) -> None:
    conversion = repo / "conversion" / "tile_to_isa" / "__init__.py"
    text = conversion.read_text()
    operation = '"gemmini_isa.op"()'
    assert operation in text
    forbidden_op = '"gemmini_isa.loop_ws"() : () -> ()\\n'
    conversion.write_text(text.replace(operation, forbidden_op + operation))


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


def test_every_accepted_family_is_compiled_and_scanned(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_LOOP_DENY", raising=False)
    repo = make_compiler(tmp_path / "r")
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_chain"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    conversion = repo / "conversion" / "tile_to_isa" / "__init__.py"
    text = conversion.read_text()  # loops only for the connected products: five tensors in forward's signature
    conversion.write_text(text.replace("return '", "return ('\"gemmini_isa.loop_ws\"() : () -> ()\\n' "
                                                   "if shape.count(',') >= 4 else '') + '", 1))
    findings = forbidden.check_repository(repo, GEMMINI)
    assert len(findings) == 1 and findings[0][:2] == ("error", forbidden.CODE)
    assert findings[0][2].startswith("matmul_chain_1_") and "(LOOP_WS)" in findings[0][2]
    late = forbidden.check_repository(repo, GEMMINI, budget_s=0)
    assert len(late) == 2
    assert all(severity == "warning" and "budget" in message for severity, _, message in late)


def test_an_accepted_form_without_a_program_is_named(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_LOOP_DENY", raising=False)
    repo = make_compiler(tmp_path / "r")
    for accepts, expected in ((("dispatch_move",), "error"), (("matmul", "dispatch_move"), "warning")):
        accepted = replace(load(repo), accepts=accepts)
        with monkeypatch.context() as patch:
            patch.setattr("merlin.oot.repository.manifest.load", lambda _: accepted)
            (severity, code, message), = found = forbidden.check_repository(repo, GEMMINI)
            accepted = replace(accepted, build=("make",))
            first, *built = forbidden.check_repository(repo, GEMMINI)
        assert (severity, code) == (expected, forbidden.CODE)
        assert message.endswith("no program can be drawn for dispatch_move")
        assert [first] == found and [(kind, "the compiler has a build step" in reason) for kind, _, reason in built] == (
            [("warning", True)] if expected == "warning" else [])


def test_a_whole_phase_compile_holding_a_forbidden_op_fails(tmp_path):
    from merlin.oot.grading.run import Outcome
    from merlin.oot.repository.composition import resolve

    repo = make_compiler(tmp_path / "r")
    compiled = tmp_path / "compile"
    (compiled / "ir").mkdir(parents=True)
    (compiled / "ir" / "2-isa.mlir").write_text('"gemmini_isa.loop_conv_ws"() : () -> ()\n')
    (compiled / "compile.json").write_text(json.dumps({"stages": [{"level": "isa", "ir": "ir/2-isa.mlir"}]}))
    outcome = Outcome("decoder", "whole_phase", {}, True, "correct")
    forbidden.fail_outcome(outcome, compiled, policy(), resolve(repo))
    assert not outcome.passed and outcome.detail.endswith("; correct")
    assert outcome.detail.startswith(f"decoder: stage isa (ir/2-isa.mlir) holds gemmini_isa.loop_conv_ws "
                                     f"(LOOP_CONV_WS), forbidden by isa.LOOP_CONV_WS.hw_ctrl")
    clean = Outcome("decoder", "whole_phase", {}, True, "correct")
    forbidden.fail_outcome(clean, compiled, None, resolve(repo))
    assert clean.passed


def test_a_generated_isa_from_another_isa_is_stale(tmp_path, monkeypatch):
    from merlin.contracts import load_design
    from merlin.contracts.dialects.machine import isa_digest
    from merlin.oot.grading import generated
    from merlin.oot.repository import scaffold
    from merlin.oot.repository.manifest import load

    monkeypatch.delenv("MERLIN_OOT_DESIGN", raising=False)
    repo = tmp_path / "r"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"], design=GEMMINI / "spec")
    manifest = load(repo)
    assert generated.check_machine(repo, manifest, GEMMINI) == []
    assert generated.check_machine(repo, manifest, None) == []  # no design: nothing to compare
    catalog_path = repo / "dialect" / "isa" / "machine.json"
    catalog = json.loads(catalog_path.read_text())
    current = isa_digest(load_design(GEMMINI / "spec"))
    assert catalog["isa_sha256"] == current
    catalog["isa_sha256"] = "0" * 64
    catalog_path.write_text(json.dumps(catalog))
    [(severity, code, message)] = generated.check_machine(repo, manifest, GEMMINI)
    assert (severity, code) == ("error", generated.CODE)
    assert f"generated from ISA 000000000000, but the ISA of {GEMMINI / 'spec'} is now {current[:12]}" in message
    assert f"merlin design machine {GEMMINI / 'spec'} --out" in message and "merlin oot new --design" in message
    del catalog["isa_sha256"]
    catalog_path.write_text(json.dumps(catalog))
    assert "records no isa_sha256" in generated.check_machine(repo, manifest, GEMMINI)[0][2]
    monkeypatch.setenv("MERLIN_OOT_DESIGN", str(GEMMINI / "spec"))
    assert [f.code for f in layout.check(repo).errors if f.code == generated.CODE] == [generated.CODE]


def test_the_isa_hash_ignores_design_changes_outside_the_isa_but_not_the_compiler_use():
    import copy
    from dataclasses import replace

    from merlin.contracts import load_design
    from merlin.contracts.dialects.machine import isa_digest

    design = load_design(GEMMINI / "spec")
    software = copy.deepcopy(design.software)
    software["programming"]["wait_instructions"] = ["MVOUT"]
    other = replace(design, software=software)
    assert other.sha256 != design.sha256 and isa_digest(other) == isa_digest(design)
    isa = copy.deepcopy(design.isa)
    next(row for row in isa["instructions"] if row["id"] == "LOOP_WS")["compiler_use"] = {"policy": "allowed",
                                                                                          "reason": "a test"}
    assert isa_digest(replace(design, isa=isa)) != isa_digest(design)
