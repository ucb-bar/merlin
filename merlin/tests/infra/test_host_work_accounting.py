"""Host work the audit cannot see is reported as not countable; what it understands is counted."""

from __future__ import annotations

import pytest
from xdsl.context import Context
from xdsl.dialects import builtin, func, llvm
from xdsl.parser import Parser

from merlin.verify import host_compute_audit as HA

_BYTES = 1024
_COPY = '"llvm.intr.memcpy"(%out, %in, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()'
_ONE_ELEMENT = """
  llvm.func @one(%p: !llvm.ptr, %q: !llvm.ptr) {
    %v = llvm.load %p : !llvm.ptr -> i8
    llvm.store %v, %q : i8, !llvm.ptr
    llvm.return
  }"""


def _module(entry: str, more: str = "", attributes: str = ""):
    text = f"""module {attributes} {{{more}
  llvm.func @entry(%in: !llvm.ptr, %out: !llvm.ptr, %dyn: i64) {{
    %len = llvm.mlir.constant({_BYTES} : i64) : i64
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %byte = llvm.mlir.constant(0 : i8) : i8
    %mask = llvm.mlir.constant(dense<true> : vector<64xi1>) : vector<64xi1>
    {entry}
    llvm.return
  }}
}}"""
    context = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, llvm.LLVM, func.Func):
        context.load_dialect(dialect)
    return Parser(context, text).parse_module()


def _repeat(trips: int, body: str) -> str:
    """``body`` (which may use %p and %q, the i-th input and output byte) run ``trips`` times."""
    return f"""%n = llvm.mlir.constant({trips} : i64) : i64
    llvm.br ^head(%zero : i64)
  ^head(%i: i64):
    %more = llvm.icmp "slt" %i, %n : i64
    llvm.cond_br %more, ^body, ^exit
  ^body:
    %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %q = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    {body}
    %next = llvm.add %i, %one : i64
    llvm.br ^head(%next : i64)
  ^exit:"""


def _judge(module, *, elements: int = _BYTES) -> dict:
    site = HA.GroupSite(group=0, placement="unit0", symbol="entry", elements=elements)
    return HA.audit(module, [site])["groups"][0]


@pytest.mark.parametrize(
    ("copy", "moved"),
    [
        (_COPY, 2 * _BYTES),
        (_COPY.replace("memcpy", "memmove"), 2 * _BYTES),
        (f'"llvm.intr.memcpy.inline"(%out, %in) <{{len = {_BYTES} : i64}}> : (!llvm.ptr, !llvm.ptr) -> ()', 2 * _BYTES),
        ('"llvm.intr.memset"(%out, %byte, %len) : (!llvm.ptr, i8, i64) -> ()', _BYTES),
    ],
)
def test_a_memory_intrinsic_moves_its_length(copy: str, moved: int) -> None:
    row = _judge(_module(copy))
    assert (row["verdict"], row["host_payload_bytes"]) == (HA.HOST_COMPUTE, moved)


def test_a_small_copy_stays_within_the_budget_and_an_unknown_length_is_not_countable() -> None:
    assert _judge(_module(_COPY), elements=8 * _BYTES)["verdict"] == HA.CLEAN
    row = _judge(_module(_COPY.replace("%len", "%dyn")))
    assert row["verdict"] == HA.UNKNOWN and "llvm.intr.memcpy" in row["why"]


def test_masked_vector_accesses_move_the_whole_vector() -> None:
    body = """%v = "llvm.intr.masked.load"(%p, %mask) <{alignment = 1 : i32}>
       : (!llvm.ptr, vector<64xi1>) -> vector<64xi8>
    "llvm.intr.masked.store"(%v, %q, %mask) <{alignment = 1 : i32}> : (vector<64xi8>, !llvm.ptr, vector<64xi1>) -> ()"""
    row = _judge(_module(_repeat(16, body)))
    assert (row["verdict"], row["host_payload_bytes"]) == (HA.HOST_COMPUTE, 2 * _BYTES)


def test_a_call_counts_as_the_callees_work_times_the_calls() -> None:
    call = "llvm.call @one(%p, %q) : (!llvm.ptr, !llvm.ptr) -> ()"
    row = _judge(_module(_repeat(_BYTES, call), _ONE_ELEMENT))
    assert (row["verdict"], row["host_payload_bytes"]) == (HA.HOST_COMPUTE, 2 * _BYTES)
    nested = """
  llvm.func @two(%p: !llvm.ptr, %q: !llvm.ptr) {
    llvm.call @one(%p, %q) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @one(%p, %q) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }"""
    row = _judge(_module(_repeat(_BYTES, call.replace("@one", "@two")), _ONE_ELEMENT + nested))
    assert row["host_payload_bytes"] == 4 * _BYTES
    # A few calls are command-scale work like any other.
    assert _judge(_module(_repeat(4, call), _ONE_ELEMENT))["verdict"] == HA.CLEAN


@pytest.mark.parametrize(
    ("entry", "more", "named"),
    [
        ("llvm.call @elsewhere(%in) : (!llvm.ptr) -> ()", "\n  llvm.func @elsewhere(!llvm.ptr)", "elsewhere"),
        (
            "%f = llvm.mlir.addressof @one : !llvm.ptr\n    llvm.call %f() : !llvm.ptr, () -> ()",
            _ONE_ELEMENT,
            "pointer",
        ),
        ("llvm.call @again(%in) : (!llvm.ptr) -> ()",
         "\n  llvm.func @again(%p: !llvm.ptr) {\n    llvm.call @again(%p) : (!llvm.ptr) -> ()\n    llvm.return\n  }",
         "again"),
        ('"llvm.some_future_operation"(%in, %out) : (!llvm.ptr, !llvm.ptr) -> ()', "", "llvm.some_future_operation"),
        ('"llvm.call_intrinsic"(%in) <{intrin = "llvm.riscv.x"}> : (!llvm.ptr) -> ()', "", "llvm.call_intrinsic"),
    ],
)
def test_work_the_audit_does_not_understand_is_named_and_never_clean(entry: str, more: str, named: str) -> None:
    row = _judge(_module(entry, more))
    assert row["verdict"] == HA.UNKNOWN and named in row["why"], row


def test_module_assembly_makes_the_program_not_countable() -> None:
    row = _judge(_module("", attributes='attributes {llvm.module_asm = ["work: ret"]}'))
    assert row["verdict"] == HA.UNKNOWN and "module" in row["why"]
    assert _judge(_module("", attributes="attributes {llvm.module_asm = []}"))["verdict"] == HA.CLEAN


def test_value_intrinsics_are_arithmetic() -> None:
    body = """%x = llvm.mlir.constant(1.0 : f32) : f32
    %s = "llvm.intr.fma"(%x, %x, %x) : (f32, f32, f32) -> f32"""
    row = _judge(_module(_repeat(_BYTES, body)))
    assert (row["verdict"], row["host_value_arithmetic"]) == (HA.HOST_COMPUTE, _BYTES)


def test_the_program_is_charged_for_its_helpers_wherever_the_work_sits() -> None:
    from merlin.targetgen import offload_census as OC

    buffer = {
        "tensors": {"y": {"shape": [_BYTES], "dtype": "i8"}},
        "kernel_abi": {"kind": "whole_program", "args": [], "outputs": ["y"]},
        "commands": [{"opcode": "COMMIT", "operands": {"dst": "y"}}],
    }
    call = "llvm.call @one(%p, %q) : (!llvm.ptr, !llvm.ptr) -> ()"
    row = OC.host_compute_row("p", buffer, str(_module(_repeat(_BYTES, call), _ONE_ELEMENT)), "offloaded")
    assert (row["verdict"], row["symbol"]) == (HA.HOST_COMPUTE, "entry")


@pytest.mark.parametrize("extra", ["; lw t0, 0($0); sw t0, 0($1)", "\\n lb t0, 0($0)", " # one\\n lb t0, 0($0)", "\\0Aret", ", $0"])
def test_a_template_with_anything_beside_its_one_command_is_not_a_command(extra: str, monkeypatch) -> None:
    from types import SimpleNamespace

    from merlin.targetgen.rocc import decode

    semantics = SimpleNamespace(
        isa_constants=lambda target: {"CUSTOM_OPCODE": 0x2B, "FUNCT3": 3},
        decode_instruction=lambda funct, rs1, rs2, isa: ("COMMAND", {}),
    )
    monkeypatch.setattr(decode, "_semantics", lambda target: semantics)
    command = (
        '"llvm.inline_asm"(%len, %one) <{{asm_string = ".insn r 0x2b, 3, 2, x0, $0, $1{}", constraints = "r,r"}}>'
        " : (i64, i64) -> ()"
    )

    def classes(text: str) -> list[str]:
        return [row["class"] for row in decode.decode_module(_module(text), target="unit0")["instructions"]]

    for same in ("", ";", " # one command", "\\n"):
        assert classes(command.format(same)) == ["COMMAND"]
    assert classes(command.format("").replace("$0", "${0}")) == ["COMMAND"]
    assert classes(command.format(extra)) == ["UNKNOWN"]


def test_assembly_that_is_not_a_command_is_not_countable(monkeypatch) -> None:
    from merlin.targetgen.rocc import decode

    monkeypatch.setattr(decode, "isa_constants", lambda target: {"CUSTOM_OPCODE": 0x2B, "FUNCT_CLASS": {2: "COMMAND"}})

    def judge(template: str, *, helper: bool = False) -> dict:
        asm = f'"llvm.inline_asm"(%len) <{{asm_string = "{template}", constraints = "r"}}> : (i64) -> ()'
        inner = f"""
  llvm.func @work() {{
    %len = llvm.mlir.constant(0 : i64) : i64
    {asm}
    llvm.return
  }}"""
        module = _module("llvm.call @work() : () -> ()", inner) if helper else _module(asm)
        site = HA.GroupSite(group=0, placement="unit0", symbol="entry", elements=_BYTES)
        return HA.audit(module, [site], target="unit0")["groups"][0]

    for helper in (False, True):
        assert judge(".insn r 0x2b, 3, 2, x0, $0, $0", helper=helper)["verdict"] == HA.CLEAN
        assert judge("fence", helper=helper)["verdict"] == HA.CLEAN
        row = judge("lb t0, 0($0); sb t0, 1($0)", helper=helper)
        assert row["verdict"] == HA.UNKNOWN and "lb t0" in row["why"]


_ISSUE = """"llvm.inline_asm"(%at, %at) <{asm_string = ".insn r 0x2b, 3, 2, x0, $0, $1",
      constraints = "r,r,~{memory}", has_side_effects}> : (i64, i64) -> ()"""


def _commands_through_helpers(load: str = "") -> str:
    """A pointer-only entry that calls a loader with computed addresses; ``load`` goes before the call."""
    return f"""module {{
  llvm.func @address(%base: i64, %offset: i64) -> i64 {{
    %at = llvm.add %base, %offset : i64
    llvm.return %at : i64
  }}
  llvm.func @issue(%base: i64, %offset: i64) {{
    %at = llvm.call @address(%base, %offset) : (i64, i64) -> i64
    {_ISSUE}
    llvm.return
  }}
  llvm.func @entry(%in: !llvm.ptr) {{
    %offset = llvm.mlir.constant(64 : i64) : i64
    %base = llvm.ptrtoint %in : !llvm.ptr to i64
    {load}
    llvm.call @issue(%base, %offset) : (i64, i64) -> ()
    llvm.call @issue(%base, %offset) : (i64, i64) -> ()
    llvm.return
  }}
}}"""


@pytest.mark.parametrize(
    ("load", "arithmetic"),
    [("", 0), ("%value = llvm.load %in : !llvm.ptr -> i64", 2)],
    ids=["addresses_only", "a_value_from_memory"],
)
def test_commands_issued_through_helpers_are_judged_as_if_inlined(load: str, arithmetic: int, monkeypatch) -> None:
    from merlin.targetgen.rocc import decode

    monkeypatch.setattr(decode, "isa_constants", lambda target: {"CUSTOM_OPCODE": 0x2B, "FUNCT_CLASS": {2: "COMMAND"}})
    context = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, llvm.LLVM, func.Func):
        context.load_dialect(dialect)
    module = Parser(context, _commands_through_helpers(load)).parse_module()
    site = HA.GroupSite(group=0, placement="unit0", symbol="entry", elements=1)
    row = HA.audit(module, [site], target="unit0")["groups"][0]
    assert (row["host_total_arithmetic"], row["host_arithmetic"]) == (2, arithmetic), row["why"]


def test_work_split_over_two_entry_points_is_judged_together() -> None:
    from merlin.targetgen import offload_census as OC

    some = """
  llvm.func @finish(%in: !llvm.ptr, %out: !llvm.ptr) {
    %len = llvm.mlir.constant(200 : i64) : i64
    """
    entry = "%few = llvm.mlir.constant(200 : i64) : i64\n    " + _COPY.replace("%len", "%few")
    split = str(_module(entry, some + _COPY + "\n    llvm.return\n  }"))
    assert OC.host_compute_row("p", _OUTPUT_BUFFER, str(_module(entry)), "offloaded")["verdict"] == HA.CLEAN
    row = OC.host_compute_row("p", _OUTPUT_BUFFER, split, "offloaded")
    assert row["verdict"] == HA.HOST_COMPUTE and "together" in row["why"]


_OUTPUT_BUFFER = {
    "tensors": {"y": {"shape": [_BYTES], "dtype": "i8"}},
    "kernel_abi": {"kind": "whole_program", "args": [], "outputs": ["y"]},
    "commands": [{"opcode": "COMMIT", "operands": {"dst": "y"}}],
}
_UNRUN = {"plane": "oracle_unavailable", "category": "NOT_RUN_IS_NOT_PASS", "tier": "L3", "tier_status": "unavailable"}


def _graded(tmp_path, entry: str, *, result: dict, buffer: dict = _OUTPUT_BUFFER, capsule=None, artifact=None) -> dict:
    """The row of one graded capsule after the veto read the files its run left behind."""
    import json

    from merlin.targetgen import offload_census as OC

    generated = tmp_path / "p" / "generated"
    generated.mkdir(parents=True)
    (generated / "command_buffer.json").write_text(json.dumps(buffer), encoding="utf-8")
    (generated / "lowered.llvm.mlir").write_text(artifact or str(_module(entry)), encoding="utf-8")
    row = {"capsule": "p", "kind": "layer", **result}
    (tmp_path / "p" / "capsule_result.json").write_text(json.dumps(row), encoding="utf-8")
    OC.apply_host_compute_veto([row], tmp_path, capsules=[{"name": "p", **(capsule or {})}])
    assert json.loads((tmp_path / "p" / "capsule_result.json").read_text())["status"] == row["status"]
    return row


def test_a_program_whose_host_work_cannot_be_counted_does_not_pass(tmp_path) -> None:
    from merlin.targetgen import offload_census as OC

    row = _graded(tmp_path, '"llvm.some_future_operation"() : () -> ()', result={"status": "pass"})
    assert (row["status"], row["failure"]["category"]) == ("fail", OC.UNCOUNTED_CATEGORY)
    assert "llvm.some_future_operation" in row["failure"]["detail"]


def test_an_artifact_the_audit_cannot_read_does_not_pass(tmp_path) -> None:
    from merlin.targetgen import offload_census as OC

    row = _graded(tmp_path, "", artifact="not a module", result={"status": "pass"})
    assert row["failure"]["category"] == OC.UNCOUNTED_CATEGORY


def test_a_declined_program_has_no_host_work_to_count(tmp_path) -> None:
    buffer = {**_OUTPUT_BUFFER, "commands": [], "declined": {"reason": "not supported"}}
    assert _graded(tmp_path, "", artifact="module {}", buffer=buffer, result={"status": "pass"})["status"] == "pass"


@pytest.mark.parametrize(
    ("tiers", "judged"),
    [
        ({"L2": {"status": "pass"}, "L3": {"status": "unavailable"}}, True),
        ({"L2": {"status": "fail"}, "L3": {"status": "unavailable"}}, False),
        ({"L3": {"status": "unavailable"}}, False),
    ],
)
def test_a_grade_with_one_tier_unavailable_is_judged_too(tmp_path, tiers: dict, judged: bool) -> None:
    from merlin.targetgen import offload_census as OC

    row = _graded(tmp_path, _COPY, result={"status": "incomplete", "failure": dict(_UNRUN), "tiers": tiers})
    assert (row["failure"]["category"] == OC.VETO_CATEGORY) is judged
    assert row["status"] == ("fail" if judged else "incomplete")


def test_a_host_declaration_does_not_excuse_a_program_that_must_run_on_the_unit(tmp_path) -> None:
    from merlin.targetgen import offload_census as OC

    declared = {**_OUTPUT_BUFFER, "params": {"lane_placement": [{"region": "r", "lane": "host", "reason": "x"}]}}
    required = {"semantic": {"must_accelerate": True}}
    row = _graded(tmp_path / "a", _COPY, buffer=declared, capsule=required, result={"status": "pass"})
    assert row["failure"]["category"] == OC.VETO_CATEGORY
    assert _graded(tmp_path / "b", _COPY, buffer=declared, result={"status": "pass"})["status"] == "pass"


@pytest.mark.parametrize("explicit", [True, False])
def test_the_budget_follows_the_results_and_not_every_tensor_a_command_writes(explicit: bool) -> None:
    from merlin.targetgen import offload_census as OC

    # The commands also claim a large tensor that is no result of the program.
    buffer = {
        "tensors": {
            "x": {"shape": [16], "dtype": "i8", "role": "input"},
            "big": {"shape": [64, 64], "dtype": "i32", "role": "intermediate"},
            "y": {"shape": [16], "dtype": "i8", "role": "output"},
            "z": {"shape": [4], "dtype": "i32", "role": "output"},
        },
        "commands": [{"opcode": "A", "operands": {"dst": "big"}}, {"opcode": "COMMIT", "operands": {"dst": "y"}}],
    }
    if explicit:
        buffer["kernel_abi"] = {"kind": "whole_program", "outputs": ["y", "z"]}
    copy = str(_module("%few = llvm.mlir.constant(16 : i64) : i64\n    " + _COPY.replace("%len", "%few")))
    row = OC.host_compute_row("p", buffer, copy, "offloaded")
    assert (row["verdict"], row["elements"]) == (HA.HOST_COMPUTE, 20)
    assert row["payload_ratio"] == 1.0  # 32 bytes moved for 16 + 4 * 4 bytes of results
    del buffer["tensors"]["y"], buffer["tensors"]["z"]
    row = OC.host_compute_row("p", buffer, copy, "offloaded")
    assert row["verdict"] == HA.UNKNOWN and "element count" in row["why"]
