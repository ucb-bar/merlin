"""Authored source lines behind locations, and the constants those sources define.

Locations name files relative to the elaboration directory. They are resolved against a source
root. A location whose file is not under the root (Chisel's own library, for example) stays a
reference without text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

from merlin.tools.circt.facts import SourceRef

_INT = r"(?:(\d+)|0x([0-9a-fA-F_]+)|\"h([0-9a-fA-F_]+)\"|\"b([01_]+)\")\.U"
_INT_DEF = re.compile(r"\b(?:val|def)\s+(\w+)\s*(?::\s*UInt\s*)?=\s*" + _INT + r"\b")
_BITPAT_DEF = re.compile(r"\b(?:val|def)\s+(\w+)\s*(?::\s*BitPat\s*)?=\s*BitPat\(\s*\"b([01?_]+)\"\s*\)")
_CASE = re.compile(r"\bis\s*\(([^()]*)\)")
_ARROW = re.compile(r"([\w.]+)\s*->")
_IDENT = re.compile(r"\b[A-Za-z_]\w*\b")


@dataclass(frozen=True)
class Definition:
    name: str
    ref: SourceRef
    value: int | None = None  # an integer constant
    mask: int | None = None  # a BitPat: the cared-for bits and their values
    match: int | None = None


def _int_literal(groups) -> int:
    dec, hex_, hstr, bstr = groups
    if dec:
        return int(dec)
    if hex_ or hstr:
        return int((hex_ or hstr).replace("_", ""), 16)
    return int(bstr.replace("_", ""), 2)


def bitpat(text: str) -> tuple[int, int, int]:
    """``(mask, match, width)`` of a BitPat literal such as ``"b0000??1"``."""
    bits = text.replace("_", "")
    mask = match = 0
    for i, c in enumerate(reversed(bits)):
        if c != "?":
            mask |= 1 << i
            match |= int(c) << i
    return mask, match, len(bits)


class Sources:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, ref: SourceRef) -> Path | None:
        path = self.root / ref.file
        return path if path.is_file() else None

    def authored(self, refs) -> list[SourceRef]:
        """References to existing, non-generated source files, in order."""
        return [r for r in refs if not r.generated and self.path(r) is not None]

    @lru_cache(maxsize=None)
    def lines(self, file: str) -> tuple[str, ...]:
        path = self.root / file
        return tuple(path.read_text(errors="replace").splitlines()) if path.is_file() else ()

    def line(self, ref: SourceRef) -> str:
        lines = self.lines(ref.file)
        return lines[ref.line - 1] if 0 < ref.line <= len(lines) else ""

    def excerpt(self, ref: SourceRef, context: int = 3) -> list[tuple[int, str]]:
        lines = self.lines(ref.file)
        lo, hi = max(1, ref.line - context), min(len(lines), ref.line + context)
        return [(n, lines[n - 1]) for n in range(lo, hi + 1)]

    def cases(self, ref: SourceRef, limit: int = 400) -> list[tuple[SourceRef, str]]:
        """Case keys of a ``switch (x) { is (K) ... }`` or ``MuxLookup(x, d)(Seq(K -> v, ...))``
        starting on the cited line, each with its own line. Chisel cites the selector line for
        the compares of every case."""
        text = self.line(ref)
        if "switch" in text:
            pattern = _CASE
        elif "MuxLookup" in text:
            pattern = _ARROW
        else:
            return []
        lines, found, depth, body = self.lines(ref.file), [], 0, None
        for number in range(ref.line, min(len(lines), ref.line + limit) + 1):
            line = lines[number - 1]
            if number == ref.line or depth == body:  # cases sit at the block's first nesting level
                for m in pattern.finditer(line):
                    found.append((SourceRef(ref.file, number, m.start(1) + 1), m.group(1)))
            depth += sum(line.count(c) for c in "({") - sum(line.count(c) for c in ")}")
            if body is None:
                body = depth
            elif depth <= 0:
                break
        return found

    def index(self, refs) -> DefinitionIndex:
        """Constants defined in the source directories that ``refs`` point into."""
        dirs = sorted({self.path(r).parent for r in refs if not r.generated and self.path(r) is not None})
        return DefinitionIndex(self, dirs)


class DefinitionIndex:
    def __init__(self, sources: Sources, dirs: list[Path]):
        self.sources, self.dirs = sources, dirs

    @cached_property
    def definitions(self) -> list[Definition]:
        found = []
        for directory in self.dirs:
            for path in sorted(directory.glob("*.scala")):
                file = str(path.relative_to(self.sources.root))
                for number, text in enumerate(self.sources.lines(file), 1):
                    for m in _INT_DEF.finditer(text):
                        ref = SourceRef(file, number, m.start(1) + 1)
                        found.append(Definition(m.group(1), ref, value=_int_literal(m.groups()[1:])))
                    for m in _BITPAT_DEF.finditer(text):
                        mask, match, _ = bitpat(m.group(2))
                        found.append(Definition(m.group(1), SourceRef(file, number, m.start(1) + 1),
                                                mask=mask, match=match))
        return found

    @cached_property
    def by_name(self) -> dict[str, list[Definition]]:
        table: dict[str, list[Definition]] = {}
        for d in self.definitions:
            table.setdefault(d.name, []).append(d)
        return table

    def name_on_line(self, line: str, value: int) -> Definition | None:
        """The constant named on a compare's source line whose value is ``value``."""
        hits = {d.name: d for ident in _IDENT.findall(line) for d in self.by_name.get(ident, ()) if d.value == value}
        return next(iter(hits.values())) if len(hits) == 1 else None

    def bitpat(self, mask: int, match: int) -> Definition | None:
        """The unique BitPat with exactly this mask and match."""
        hits = {d.name: d for d in self.definitions if d.mask == mask and d.match == match}
        return next(iter(hits.values())) if len(hits) == 1 else None
