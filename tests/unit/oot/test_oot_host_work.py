import contextlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.compiler.frontend import ir
from merlin.contracts import load_design, write_design
from merlin.oot import designs
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import host_work
from merlin.oot.grading import phase as grading
from merlin.oot.grading.host_work import HostWork, Limits, count, layout, limits, problem

ENTRY, RETURN, STACK = 0x80002000, 0x80003000, 0x80100000
INPUT, OUTPUT, TABLE = 0x80004000, 0x80006000, 0x80005000


def log(*steps):
    """Spike's records for a call at ENTRY. A step is (instruction, effects)."""
    lines = [
        "core   0: 0x0000000080001000 (0x00000013) auipc ra, 0x1",
        f"core   0: 3 0x0000000080001000 (0x00000013) x1 {RETURN:#018x}",
        "core   0: 0x0000000080001004 (0x00000013) c.addi sp, -16",
        f"core   0: 3 0x0000000080001004 (0x00000013) x2 {STACK:#018x}",
    ]
    for index, (instruction, effects) in enumerate(steps):
        pc = f"{ENTRY + 4 * index:#018x} (0x00000013)"
        lines += [f"core   0: {pc} {instruction}", f"core   0: 3 {pc} {effects}"]
    return [*lines, f"core   0: {RETURN:#018x} (0x00000013) c.nop"]


def work(*steps):
    return count(log(*steps), ENTRY, [(INPUT, TABLE + 0x100)], [(INPUT, INPUT + 0x100)])


def load(register, address, op="lw"):
    return f"{op}      {register}, 0(a0)", f"x15 0x0000000000000001 mem {address:#018x}"


def store(register, address, op="sw"):
    return f"{op}      {register}, 0(a1)", f"mem {address:#018x} 0x00000001"


def test_arithmetic_on_an_input_held_in_read_only_memory_counts():
    assert work(load("a5", INPUT), ("addw    a5, a5, a4", "x15 0x2"), store("a5", OUTPUT)) == HostWork(1, 0, 8)


def test_floating_point_is_counted_apart():
    steps = load("fa5", INPUT, "flw"), ("fmul.s  fa5, fa5, fa4", "f15 0x2"), store("fa5", OUTPUT, "fsw")
    assert work(*steps) == HostWork(1, 1, 8)


def test_addresses_counters_and_command_operands_are_free():
    assert work(
        ("addi    a0, a0, 64", "x10 0x1"), ("c.slli  a0, 3", "x10 0x1"), load("a5", TABLE),
        ("c.or    a5, a0", "x15 0x1"), ("custom3 a5, a0", ""), ("csrw    mscratch, a5", "c832_mscratch 0x1"),
    ) == HostWork()


def test_data_stays_data_through_a_compressed_operation_and_the_stack():
    slot = STACK - 8
    assert work(
        ("c.addi  sp, -16", f"x2 {STACK - 16:#018x}"), load("a5", INPUT), store("a5", slot),
        ("c.li    a5, 0", "x15 0x0"), ("c.addw  a5, a4", "x15 0x0"), load("a5", slot),
        ("c.addw  a5, a4", "x15 0x0"),
    ) == HostWork(1, 0, 4)


@pytest.mark.parametrize("source,counted", [(TABLE, 0), (INPUT, 1)])
def test_each_half_of_a_stack_slot_holds_what_was_stored_there(source, counted):
    slot = STACK - 8
    steps = [("c.addi  sp, -16", f"x2 {STACK - 16:#018x}"), load("a5", TABLE, "ld"), store("a5", slot, "sd")]
    if source == INPUT:
        steps += load("a5", INPUT), store("a5", slot + 4)
    assert work(*steps, load("a5", slot + 4), ("c.addw  a5, a4", "x15 0x0")).arithmetic == counted


def test_a_pointer_that_the_caller_passes_on_its_stack_is_not_data():
    ranges = [(INPUT + 16 * i, INPUT + 16 * i + 16) for i in range(10)]  # two more arguments than registers

    def passed(slot):
        steps = load("a5", STACK + slot, "ld"), ("addi    a5, a5, 64", "x15 0x1"), ("custom3 a5, a0", "")
        return count(log(*steps), ENTRY, [], ranges)

    assert passed(0) == passed(8) == HostWork()
    assert passed(16) == HostWork(1, 0, 8)  # above the arguments lies the caller's own data


def test_values_the_accelerator_wrote_are_data():
    assert work(load("a5", OUTPUT), ("mulw    a5, a5, a4", "x15 0x2")).arithmetic == 1


def test_the_global_pointer_ends_no_tensor_and_makes_no_memory_constant():
    symbols = """0000000080002000 T forward
0000000080003000 R merlin_arg0
0000000080003040 R merlin_arg1_expected
0000000080004000 b merlin_arg1
0000000080004800 R __global_pointer$
0000000080006000 B _end
"""
    sections = """  [ 3] .text             PROGBITS        0000000080002000 003000 000800 00  AX  0   0  2
  [ 6] .rodata           PROGBITS        0000000080003000 004340 000080 00   A  0   0 64
  [ 8] .bss              NOBITS          0000000080004000 005808 002000 00  WA  0   0 64
  [11] .comment          PROGBITS        0000000000000000 005880 00001b 01  MS  0   0  1
"""
    assert layout(symbols, sections) == (
        ENTRY, [(0x80002000, 0x80002800), (0x80003000, 0x80003080)],
        [(0x80003000, 0x80003040), (0x80004000, 0x80006000)],
    )


def test_an_uncountable_program_is_refused():
    with pytest.raises(ValueError, match="vector instruction vle8.v"):
        work(("vle8.v  v0, (a0)", "x1 0x1"))
    with pytest.raises(ValueError, match="moved by amoadd.w"):
        work(("amoadd.w a5, zero, (a0)", f"x15 0x1 mem {INPUT:#018x}"))
    with pytest.raises(ValueError, match="moved by csrw"):
        work(load("a5", INPUT), ("csrw    mscratch, a5", "c832_mscratch 0x1"))
    with pytest.raises(ValueError, match="did not return"):
        count(log(load("a5", INPUT))[:-1], ENTRY, [], [])


@pytest.mark.parametrize("measured,message", [
    (HostWork(16, 4, 32), None),
    (HostWork(17, 0, 0), "1.06 host arithmetic"),
    (HostWork(5, 5, 0), "0.31 host floating-point"),
    (HostWork(0, 0, 33), "0.52 bytes of data"),
])
def test_each_limit_applies_per_output_element(measured, message):
    found = problem(measured, Limits(), elements=16, output_bytes=64)
    assert found is None if message is None else message in found


def _spike(directory, *steps, tail=""):
    """An engine and tools whose simulator prints the log of ``steps`` for one program."""
    (directory / "log").write_text("\n".join(log(*steps)) + "\n")
    printed = {"spike": f'cat {directory}/log >&2; {tail}', "nm": f"echo '{ENTRY:x} T forward'; echo '{ENTRY + 64:x} T end'",
               "readelf": "true"}
    for name, script in printed.items():
        tool = directory / (host_work.NM.removesuffix("nm") + name if name != "spike" else name)
        tool.write_text(f"#!/bin/sh\n{script}\n")
        tool.chmod(0o755)
    engine = SimpleNamespace(name="spike", command=lambda *_, **__: [str(directory / "spike")],
                             hold=lambda **_: contextlib.nullcontext())
    return engine, SimpleNamespace(bin=directory)


def test_a_simulator_log_is_counted_as_it_is_printed(tmp_path):
    steps = load("a5", INPUT), ("addw    a5, a5, a4", "x15 0x2"), store("a5", OUTPUT)
    engine, tools = _spike(tmp_path, *steps, tail="yes >&2")
    assert host_work.measure(engine, tools, tmp_path / "forward.elf", timeout=60) == HostWork(1, 0, 8)
    engine, tools = _spike(tmp_path, ("vle8.v  v0, (a0)", "x1 0x1"))
    with pytest.raises(ValueError, match="vector instruction vle8.v"):
        host_work.measure(engine, tools, tmp_path / "forward.elf", timeout=60)
    engine, tools = _spike(tmp_path, ("nop", "x1 0x1"), tail="exec sleep 60")
    (tmp_path / "log").write_text("")
    with pytest.raises(NotMeasured):
        host_work.measure(engine, tools, tmp_path / "forward.elf", timeout=1)


def test_a_design_replaces_only_the_limits_it_states(tmp_path):
    atlas = load_design(designs.root() / "atlas/spec")
    assert limits(atlas) == Limits(1.0, 0.25, 0.5)
    stated = {"float_per_element": 0, "data_bytes_per_output_byte": 1.5}
    one, both = (replace(atlas, software={**atlas.software, "host_work_limits": chosen})
                 for chosen in ({"arithmetic_per_element": 2}, stated))
    assert limits(one) == Limits(2, 0.25, 0.5)
    assert limits(load_design(write_design(both, tmp_path / "spec"))) == Limits(1.0, 0, 1.5)


@pytest.mark.parametrize("measured,passes", [(HostWork(6, 0, 8), True), (HostWork(7, 0, 8), False)])
def test_grading_fails_a_correct_program_above_a_limit(measured, passes, monkeypatch, tmp_path):
    module = ir.parse("""func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
      func.return %x : tensor<2x3xf32>
    }""")
    outcome = SimpleNamespace(passed=True, detail="exact", elf=str(tmp_path / "forward.elf"))
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: measured)
    grading._limit_host_work(outcome, SimpleNamespace(module=module), Limits(), None, None, 1, None)
    assert outcome.passed is passes
    assert ("the host does the work" in outcome.detail) is not passes


def test_a_small_wide_result_does_not_raise_the_byte_limit(monkeypatch):
    module = ir.parse("""func.func @forward(%x: tensor<64xi8>, %n: tensor<1xi64>) -> (tensor<64xi8>, tensor<1xi64>) {
      func.return %x, %n : tensor<64xi8>, tensor<1xi64>
    }""")
    outcome = SimpleNamespace(passed=True, detail="exact", elf="forward.elf")
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: HostWork(0, 0, 37))
    grading._limit_host_work(outcome, SimpleNamespace(module=module), Limits(), None, None, 1, None)
    assert "0.51 bytes of data" in outcome.detail


def test_a_program_without_output_elements_may_do_no_host_work():
    assert problem(HostWork(), Limits(), 0, 0) is None
    assert "host arithmetic" in problem(HostWork(1, 0, 0), Limits(), 0, 0)


def test_the_task_states_the_limits_that_the_design_sets():
    gemmini = designs.root() / "gemmini"
    task = (gemmini.parents[1] / "experiments/gemmini/functional/task.md").read_text()
    stated = limits(load_design(gemmini / "spec"))
    assert (f"at most {stated.arithmetic_per_element} arithmetic operation, of which at most "
            f"{stated.float_per_element} floating-point") in task
    assert f"at most {stated.data_bytes_per_output_byte} bytes of data per output byte" in task
    assert "a program that the hardware cannot compute alone" in task
