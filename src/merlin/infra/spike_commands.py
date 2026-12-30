"""Read the accelerator commands of one function call, its fences and its host accesses from a Spike log.

The module stays light because a grader starts one process of it per program: ``python -m`` with
``[entry, opcode]`` reads the log on standard input and prints the events as JSON.
"""

import json
import sys

from merlin.infra.spike_log import ACCESS, SIZES, commit_body, record_body, register_writes


def read(lines, entry: int, opcode: int) -> list[dict] | None:
    """The events of the call at ``entry``, in the form of :class:`merlin.oot.grading.rtlchecks.Trace`.

    A host access is kept only while a command may be unfinished, that is after a command and before the next fence.
    Of several equal ones the last is kept, because it sees every command that an earlier one sees.
    """
    regs = [0] * 32
    back, name = None, ""
    events, seen, issued = [], {}, False
    for line in lines:
        body = record_body(line)
        if body.startswith("0x"):
            fields = body.split(None, 3)
            pc, word = int(fields[0], 16), int(fields[1][1:-1], 16)
            name = fields[2] if len(fields) > 2 else ""
            if back is None:
                back = regs[1] if pc == entry else None
            elif pc == back:
                return [event for event in events if event]
            if back is None:
                continue
            if word & 0x7F == opcode:
                events.append({"op": "rocc", "pc": pc, "insn": word, "rs1": regs[word >> 15 & 31],
                               "rs2": regs[word >> 20 & 31]})
                issued = True
            elif word & 0x707F == 0x0F:
                events.append({"op": "fence", "pc": pc})
                seen, issued = {}, False
            continue
        if (record := commit_body(body)) is None:
            continue
        for register, value in register_writes(record.effects):
            regs[register] = value
        if issued and "mem" in record.effects and (access := ACCESS.fullmatch(name)):
            address = int(record.effects[record.effects.index("mem") + 1], 16)
            event = {"op": "load" if access[1].endswith("l") else "store", "pc": record.pc, "addr": address,
                     "size": SIZES[access[2]]}
            key = event["op"], address, event["size"]
            if key in seen:
                events[seen[key]] = None
            seen[key] = len(events)
            events.append(event)
    return None


if __name__ == "__main__":
    sys.stdin.reconfigure(errors="replace")
    print(json.dumps(read(sys.stdin, *json.loads(sys.argv[1]))))
