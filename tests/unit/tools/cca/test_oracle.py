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
    lines = ["C0: 1 [1] pc=[0000000000001000] W[r 5=0000000000000000][0] R[r 2=0000000080000000] "
             "R[r 0=0000000000000000] inst=[00013283] DASM(00013283)",  # ld x5, 0(sp)
             f"C0: 2 [1] pc=[0000000000001004] W[r 0=0000000000000000][0] R[r 7=0000000000000030] "
             f"R[r 5=0000000000000040] inst=[{LOAD:08x}] DASM({LOAD:08x})",
             f"C0: 3 [1] pc=[0000000000001008] W[r 0=0000000000000000][0] R[r 0=0000000000000000] "
             f"R[r 0=0000000000000000] inst=[{command(2, 5, 7) & ~(3 << 12):08x}] DASM(0)"]  # xs1 = xs2 = 0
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
