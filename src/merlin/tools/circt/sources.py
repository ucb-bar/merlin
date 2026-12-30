"""Authored source lines behind locations, and the constants those sources define.

Locations name files relative to the elaboration directory. They are resolved against a source
root. A location whose file is not under the root (Chisel's own library, for example) stays a
reference without text.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

from merlin.tools.circt.facts import SourceRef


@dataclass(frozen=True)
class Definition:
    name: str
    ref: SourceRef
    value: int | None = None  # an integer constant
    mask: int | None = None  # a BitPat: the cared-for bits and their values
    match: int | None = None


def tokens(line: str):
    """Tokenize the source subset used to label RTL facts, keeping source columns."""
    i = 0
    while i < len(line):
        start = i
        char = line[i]
        i += 1
        if char.isspace():
            continue
        if line.startswith("//", start):
            break
        if char == '"':
            while i < len(line):
                escaped = line[i] == "\\"
                quote = line[i] == '"'
                i += 2 if escaped else 1
                if quote:
                    break
        elif line.startswith("->", start):
            i += 1
        elif char.isalnum() or char == "_":
            while i < len(line) and (line[i].isalnum() or line[i] == "_"):
                i += 1
        yield line[start:i], start


def assignments(items, keywords):
    """Yield declaration name, source column, optional type and value offset."""
    for i in range(len(items) - 2):
        keyword, _ = items[i]
        name, column = items[i + 1]
        if keyword not in keywords or not name.isidentifier():
            continue
        offset = i + 2
        kind = None
        if items[offset][0] == ":" and offset + 2 < len(items):
            kind = items[offset + 1][0]
            offset += 2
        if items[offset][0] == "=":
            yield name, column, kind, offset + 1


def _int_literal(token: str) -> int | None:
    for prefix, base in (('"h', 16), ('"b', 2)):
        if token.startswith(prefix) and token.endswith('"'):
            token = token[len(prefix):-1]
            break
    else:
        base = 16 if token.lower().startswith("0x") else 10
    try:
        return int(token.replace("_", ""), base)
    except ValueError:
        return None


def _case_keys(line, switch):
    parts = list(tokens(line))
    words = [word for word, _ in parts]
    for i, (word, column) in enumerate(parts):
        if switch and word == "is" and words[i + 1:i + 2] == ["("]:
            end = next((j for j in range(i + 2, len(words)) if words[j] in {"(", ")"}), len(words))
            if end < len(words) and words[end] == ")" and end > i + 2:
                yield parts[i + 1][1] + 1, line[parts[i + 1][1] + 1:parts[end][1]]
        elif not switch and word == "->" and i and words[i - 1].isidentifier():
            start = i - 1
            while start >= 2 and words[start - 1] == "." and words[start - 2].isidentifier():
                start -= 2
            yield parts[start][1], "".join(words[start:i])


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
        identifiers = {word for word, _ in tokens(text)}
        if not identifiers.intersection({"switch", "MuxLookup"}):
            return []
        switch = "switch" in identifiers
        lines, found, depth, body = self.lines(ref.file), [], 0, None
        for number in range(ref.line, min(len(lines), ref.line + limit) + 1):
            line = lines[number - 1]
            if number == ref.line or depth == body:  # cases sit at the block's first nesting level
                for column, key in _case_keys(line, switch):
                    found.append((SourceRef(ref.file, number, column + 1), key))
            depth += sum((word in ("(", "{")) - (word in (")", "}")) for word, _ in tokens(line))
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
                    items = list(tokens(text))
                    words = [word for word, _ in items]
                    for name, column, kind, start in assignments(items, {"val", "def"}):
                        ref = SourceRef(file, number, column + 1)
                        value = words[start:]
                        if kind in (None, "UInt") and len(value) >= 3 and value[1:3] == [".", "U"]:
                            if (constant := _int_literal(value[0])) is not None:
                                found.append(Definition(name, ref, value=constant))
                        if (kind in (None, "BitPat") and len(value) >= 4 and value[:2] == ["BitPat", "("]
                                and value[2].startswith('"b') and value[2].endswith('"') and value[3] == ")"):
                            bits = value[2][2:-1]
                            if bits and all(bit in "01?_" for bit in bits):
                                mask, match, _ = bitpat(bits)
                                found.append(Definition(name, ref, mask=mask, match=match))
        return found

    @cached_property
    def by_name(self) -> dict[str, list[Definition]]:
        table: dict[str, list[Definition]] = {}
        for d in self.definitions:
            table.setdefault(d.name, []).append(d)
        return table

    def name_on_line(self, line: str, value: int) -> Definition | None:
        """The constant named on a compare's source line whose value is ``value``."""
        hits = {d.name: d for ident in (word for word, _ in tokens(line) if word.isidentifier()) for d in self.by_name.get(ident, ()) if d.value == value}
        return next(iter(hits.values())) if len(hits) == 1 else None

    def bitpat(self, mask: int, match: int) -> Definition | None:
        """The unique BitPat with exactly this mask and match."""
        hits = {d.name: d for d in self.definitions if d.mask == mask and d.match == match}
        return next(iter(hits.values())) if len(hits) == 1 else None
