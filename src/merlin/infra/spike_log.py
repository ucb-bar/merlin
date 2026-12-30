"""Read Spike's disassembly and commit log records."""

import re
from typing import NamedTuple

#: The scalar loads and stores by their disassembled names, and the bytes that each width letter moves.
ACCESS = re.compile(r"(?:c\.)?(f?[ls])([bhwd])u?(?:sp)?")
SIZES = {"b": 1, "h": 2, "w": 4, "d": 8}


class Commit(NamedTuple):
    privilege: int
    pc: int
    word: int
    effects: list[str]


def record_body(line: str, hart: int = 0) -> str:
    """The body of one hart's record, even when console output shares the stream."""
    start = line.find("core ")
    if start < 0:
        return ""
    header, colon, body = line[start:].partition(":")
    return body.strip() if colon and header.split() == ["core", str(hart)] else ""


def commit_body(body: str) -> Commit | None:
    fields = body.split()
    if len(fields) < 3 or fields[0] not in {"0", "1", "2", "3"}:
        return None
    pc, word = fields[1:3]
    if not pc.startswith("0x") or not word.startswith("(0x") or not word.endswith(")"):
        return None
    return Commit(int(fields[0]), int(pc, 16), int(word[1:-1], 16), fields[3:])


def commit(line: str, hart: int = 0) -> Commit | None:
    """A retired instruction and its side effects."""
    return commit_body(record_body(line, hart))


def register_writes(effects):
    """Register writes are recorded before any memory accesses."""
    fields = iter(effects)
    for token in fields:
        if token == "mem":
            break
        if token == "x":
            token += next(fields, "")
        if token.startswith("x") and token[1:].isdecimal():
            yield int(token[1:]), int(next(fields), 16)


def memory_write(effects) -> tuple[int, int] | None:
    if "mem" in effects:
        index = effects.index("mem")
        if len(effects) == index + 3 and effects[-1].startswith("0x"):
            return int(effects[-2], 16), int(effects[-1], 16)
    return None
