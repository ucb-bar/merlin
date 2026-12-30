from merlin.tools.cca.oracle import Command, Trace, commands, compare, entry_registers


def command(funct, rs1, rs2):
    return (funct << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | 0x7B


def addi(rd, imm):
    return (imm << 20) | (rd << 7) | 0x13


LOAD, STORE = command(2, 7, 5), command(3, 0, 0)
# (pc, word, writes): a command before the entry, a call to 0x1014, two commands in it, its return,
# and a command after the return; x7 and sp are written before the call.
RUN = [
    (0x1000, addi(7, 0x30), [(7, 0x30)]),
    (0x1004, STORE, []),                       # before the entry: not counted
    (0x1008, 0x80000137, [(2, 0x80000000)]),   # lui sp, 0x80000
    (0x100C, 0x008000EF, [(1, 0x1010)]),       # jal ra, 0x1014
    (0x1014, addi(5, 0x40), [(5, 0x40)]),
    (0x1018, LOAD, []),                        # LOAD_CMD rs1=x7, rs2=x5
    (0x101C, STORE, []),
    (0x1020, 0x00008067, []),                  # ret
    (0x1010, STORE, []),                       # after the return: not counted
]


def spike_trace():
    lines = ["bbl loader"]
    for pc, word, writes in RUN:
        lines.append(f"core   0: 0x{pc:016x} (0x{word:08x}) disassembly")  # ``-l`` line, no privilege
        lines.append(f"core   0: 3 0x{pc:016x} (0x{word:08x})" + "".join(f" x{r:<2} 0x{v:016x}" for r, v in writes))
    return lines


def verilator_trace():
    regs, lines = [0] * 32, []
    for t, (pc, word, writes) in enumerate(RUN):
        r1, r2 = word >> 15 & 31, word >> 20 & 31
        rd, value = writes[0] if writes else (0, 0)
        lines.append(f"C0: {t:10d} [1] pc=[{pc:016x}] W[r{rd:2d}={value:016x}][1] "
                     f"R[r{r1:2d}={regs[r1]:016x}] R[r{r2:2d}={regs[r2]:016x}] inst=[{word:08x}] DASM({word:08x})")
        regs[rd] = value
    return lines


COMMANDS = [Command(0x1018, LOAD, {"rs1": 0x30, "rs2": 0x40}), Command(0x101C, STORE, {"rs1": 0, "rs2": 0})]
EXECUTED = Trace(COMMANDS, True, {})


def test_spike_and_verilator_traces_give_the_commands_between_the_entry_and_its_return():
    for engine, lines in (("spike", spike_trace()), ("verilator", verilator_trace())):
        trace = commands(lines, engine, entry=0x1014)
        assert (trace.commands, trace.complete) == (COMMANDS, True), engine
        assert entry_registers(trace) == {"sp": 0x80000000}, engine
    assert len(commands(spike_trace(), "spike").commands) == 4  # no entry: the whole trace
    trace = commands(spike_trace(), "spike", entry=0x1014, limit=1)
    assert (trace.commands, trace.complete) == (COMMANDS[:1], False)


def test_a_load_leaves_its_register_unknown_in_a_verilator_trace():
    lines = [("C0: 1 [1] pc=[0000000000001000] W[r 5=0000000000000000][0] R[r 2=0000000080000000] "
             "R[r 0=0000000000000000] inst=[00013283] DASM(00013283)"),  # ld x5, 0(sp)
             (f"C0: 2 [1] pc=[0000000000001004] W[r 0=0000000000000000][0] R[r 7=0000000000000030] "
             f"R[r 5=0000000000000040] inst=[{LOAD:08x}] DASM({LOAD:08x})"),
             (f"C0: 3 [1] pc=[0000000000001008] W[r 0=0000000000000000][0] R[r 0=0000000000000000] "
             f"R[r 0=0000000000000000] inst=[{command(2, 5, 7) & ~(3 << 12):08x}] DASM(0)")]  # xs1 = xs2 = 0
    trace = commands(lines, "verilator")
    assert [c.operands for c in trace.commands] == [{"rs1": 0x30, "rs2": 0x40}, {"rs1": 0x40, "rs2": 0x30}]
    assert commands(lines[:1] + lines[2:], "verilator").commands[0].operands == {"rs1": None, "rs2": None}

def lifted(events, reason, truncated=False):
    rows = [{"seq": i, "pc": pc, "name": name, "form": None, "fields": {},
             "operands": {k: {"register": "x0", "value": v, "write": 0} for k, v in ops.items()}}
            for i, (pc, name, ops) in enumerate(events)]
    return {"commands": {"LOAD_CMD": {"catalog": "command"}, "STORE_CMD": {"catalog": "command"},
                         "fence": {"catalog": None}},
            "events": rows, "status": {"reason": reason, "pc": 0x1018, "steps": 9, "truncated": truncated}}


FENCE = (0x101A, "fence", {})
LOAD_EVENT = (0x1018, "LOAD_CMD", {"rs1": 0x30, "rs2": 0x40})
STORE_EVENT = (0x101C, "STORE_CMD", {"rs1": 0, "rs2": 0})


def test_every_command_matched_to_the_end_is_ok():
    r = compare(EXECUTED, lifted([LOAD_EVENT, FENCE, STORE_EVENT], "returned from the entry"))
    assert (r["verdict"], r["matched"], r["first_mismatch"], r["cca_stopped_early"]) == ("ok", 2, None, False)


def test_exact_command_match_requires_positive_complete_evidence_on_both_sides():
    end = "returned from the entry"
    stream = lifted([LOAD_EVENT, STORE_EVENT], end)
    assert not compare(EXECUTED, stream)["exact_command_match"]
    stream["sites"] = [{"pc": cmd.pc, "word": hex(cmd.word)} for cmd in EXECUTED.commands]
    assert compare(EXECUTED, stream)["exact_command_match"]
    partial = Trace([Command(0x1018, LOAD, {"rs1": None, "rs2": 0x40}), EXECUTED.commands[1]], True, {})
    result = compare(partial, stream)
    assert result["full"] and result["uncompared_operands"] == 1 and not result["exact_command_match"]
    assert not compare(Trace([], True, {}), lifted([], end))["exact_command_match"]
    stream["status"]["reason"] = "step budget of 9 instructions reached"
    assert not compare(EXECUTED, stream)["exact_command_match"]


def test_stopping_early_is_ok_only_with_an_explicit_reason():
    early = [LOAD_EVENT, FENCE]
    assert compare(EXECUTED, lifted(early, "the program called exit"))["verdict"] == "silent stop"
    assert compare(EXECUTED, lifted(early, "returned from the entry"))["verdict"] == "silent stop"
    r = compare(EXECUTED, lifted(early, "branch on an unknown value (bnez a0, 0x1020)"))
    assert (r["verdict"], r["matched"], r["cca_stopped_early"]) == ("ok", 1, True)
    assert compare(EXECUTED, lifted(early, "step budget of 9 instructions reached"))["verdict"] == "ok"
    assert compare(EXECUTED, lifted(early, "branch on an unknown value (x)", truncated=True))["verdict"] == "truncated"


def test_a_wrong_value_or_a_command_never_issued_is_a_mismatch_and_an_unknown_value_is_not():
    r = compare(EXECUTED, lifted([(0x1018, "LOAD_CMD", {"rs1": 0x30, "rs2": 0x50})], "returned from the entry"))
    assert r["verdict"] == "mismatch"
    assert r["first_mismatch"] == {"index": 0, "differs": ["rs2"],
                                   "executed": {"pc": "0x1018", "word": f"0x{LOAD:08x}", "rs1": "0x30", "rs2": "0x40"},
                                   "lifted": {"seq": 0, "pc": "0x1018", "name": "LOAD_CMD", "rs1": "0x30", "rs2": "0x50"}}
    r = compare(EXECUTED, lifted([LOAD_EVENT, STORE_EVENT, STORE_EVENT], "returned from the entry"))
    assert (r["verdict"], r["first_mismatch"]["index"], r["first_mismatch"]["executed"]) == ("mismatch", 2, None)
    r = compare(EXECUTED, lifted([(0x1018, "LOAD_CMD", {"rs1": None, "rs2": 0x40}), STORE_EVENT], "returned from the entry"))
    assert (r["verdict"], r["unknown_operands"]) == ("ok", 1)


def branch(imm, rs1, rs2, f3):
    imm &= 0x1FFF
    return ((imm >> 12 & 1) << 31) | ((imm >> 5 & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) \
        | ((imm >> 1 & 0xF) << 8) | ((imm >> 11 & 1) << 7) | 0x63


def test_the_trace_records_where_each_branch_and_indirect_jump_went_outside_skipped_calls():
    run = [
        (0x100C, 0x008000EF, [(1, 0x1010)]),     # jal ra, 0x1014: the entry's call
        (0x1014, branch(8, 0, 0, 0), []),         # beq x0, x0, +8: taken
        (0x101C, branch(8, 0, 0, 1), []),         # bne x0, x0, +8: not taken
        (0x1020, 0x020000EF, [(1, 0x1024)]),     # jal ra, 0x1040: a skipped call
        (0x1040, branch(8, 0, 0, 0), []),         # inside it: not part of the path
        (0x1048, 0x00008067, []),                 # its ret
        (0x1024, 0x0002_8067, []),                # jalr x0, 0(x5) to 0x1030
        (0x1030, 0x8082, []),                     # c.jr ra (ret) back to 0x1010: the window ends
        (0x1010, 0x00000013, []),
    ]
    lines = [f"core   0: 3 0x{pc:016x} (0x{word:08x})" + "".join(f" x{r:<2} 0x{v:016x}" for r, v in writes)
             for pc, word, writes in run]
    path = commands(lines, entry=0x1014, skip={0x1040}).path
    assert path.branches == {0x1014: bytearray([1]), 0x101C: bytearray([0])}
    assert path.jumps == {0x1024: [0x1030]}  # the window ends before the return resolves
    assert commands(lines, entry=0x1014).path.branches[0x1040] == bytearray([1])


def test_a_full_lift_reaches_the_end_of_the_program_and_a_departure_from_the_path_is_its_own_verdict():
    r = compare(EXECUTED, lifted([LOAD_EVENT, STORE_EVENT], "the program called exit"))
    assert (r["verdict"], r["full"]) == ("ok", True)
    assert compare(EXECUTED, lifted([LOAD_EVENT, STORE_EVENT], "step budget of 9 instructions reached"))["full"] is False
    r = compare(EXECUTED, lifted([LOAD_EVENT], "left the executed path at bne a0, a1, +8: execution 2 went to 0x10"))
    assert (r["verdict"], r["full"]) == ("diverged", False)


def test_trace_without_the_entry_or_its_return_cannot_prove_a_match():
    result = lifted([LOAD_EVENT, STORE_EVENT], "returned from the entry")
    missing = commands(spike_trace(), entry=0x1234)
    assert compare(missing, result)["verdict"] == "incomplete trace"
    truncated = commands(spike_trace()[:-2], entry=0x1014)
    assert len(truncated.commands) == 2 and not truncated.complete
    verdict = compare(truncated, result)
    assert verdict["verdict"] == "incomplete trace" and not verdict["full"]
    assert commands(spike_trace()[:-2], entry=0x1014, stop={0x1020}).complete


def test_oracle_checks_the_instruction_word_at_each_command():
    result = lifted([LOAD_EVENT, STORE_EVENT], "returned from the entry")
    result["sites"] = [{"pc": 0x1018, "word": f"0x{LOAD ^ (1 << 25):08x}"}]
    verdict = compare(EXECUTED, result)
    assert verdict["verdict"] == "mismatch"
    assert verdict["first_mismatch"]["differs"] == ["word"]


def test_spike_commit_record_can_follow_a_diagnostic_on_the_same_line():
    lines = ["Gemmini result 16 16 " + line if line.startswith("core") else line for line in spike_trace()]
    trace = commands(lines, "spike", entry=0x1014)
    assert trace.complete and trace.commands == COMMANDS
