"""Read ``merlin_iface`` v0.1 modules: the per-device-group interface of the previous
full-model pipeline, kept here only as a comparison baseline.

The dialect prints in a custom assembly that upstream MLIR and xDSL cannot parse
without its definition, so this module parses its statement grammar directly:

    module attributes {attr-dict} { statement* }
    statement := [%result (, %result)* =] op-name [operand (, operand)*] [attr-dict] [: signature]
    signature := type | (type (, type)*) -> (type | ())

``contraction_shapes`` reads each ``conv2d`` and ``matmul`` as ``m x n x k`` from the
operand and result types and the packed weight's type.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_TOKEN = re.compile(r"""\s*(?:
    (?P<string>"(?:[^"\\]|\\.)*") |
    (?P<arrow>->) |
    (?P<value>%[\w.$-]+) |
    (?P<type>!?[A-Za-z_][\w.$]*<(?:[^<>]|<[^<>]*>)*>|![A-Za-z_][\w.$]*) |
    (?P<word>[A-Za-z_][\w.$]*) |
    (?P<number>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?) |
    (?P<punct>[{}\[\](),=:])
)""", re.VERBOSE)


class InterfaceParseError(ValueError):
    pass


@dataclass
class Statement:
    results: list[str]
    op: str
    operands: list[str]
    attributes: dict[str, object] = field(default_factory=dict)
    operand_types: list[str] = field(default_factory=list)
    result_types: list[str] = field(default_factory=list)


def _tokens(text: str) -> list[tuple[str, str]]:
    out, position = [], 0
    text = re.sub(r"//[^\n]*", "", text)
    while position < len(text):
        if text[position:].strip() == "":
            break
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            raise InterfaceParseError(f"unexpected text at {text[position:position + 40]!r}")
        kind = match.lastgroup
        out.append((kind, match.group(kind)))
        position = match.end()
    return out


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens, self.index = tokens, 0

    def peek(self, offset: int = 0) -> tuple[str, str] | None:
        i = self.index + offset
        return self.tokens[i] if i < len(self.tokens) else None

    def take(self, kind: str | None = None, value: str | None = None) -> str:
        token = self.peek()
        if token is None or (kind and token[0] != kind) or (value and token[1] != value):
            raise InterfaceParseError(f"expected {value or kind}, found {token}")
        self.index += 1
        return token[1]

    def at(self, value: str) -> bool:
        token = self.peek()
        return token is not None and token[1] == value

    def attribute_value(self) -> object:
        token = self.peek()
        if token[1] == "[":
            self.take(value="[")
            items = []
            while not self.at("]"):
                items.append(self.attribute_value())
                if self.at(","):
                    self.take(value=",")
            self.take(value="]")
            return items
        if token[1] == "{":
            return self.attributes()
        self.index += 1
        if token[0] == "string":
            return token[1][1:-1]
        if token[0] == "number":
            value: object = float(token[1]) if "." in token[1] or "e" in token[1].lower() else int(token[1])
            if self.at(":"):  # typed literal, e.g. 1 : i64
                self.take(value=":")
                self.index += 1
            return value
        return token[1]

    def attributes(self) -> dict[str, object]:
        self.take(value="{")
        out: dict[str, object] = {}
        while not self.at("}"):
            key = self.take()
            out[key] = self.attribute_value() if self.at("=") and self.take(value="=") else True
            if self.at(","):
                self.take(value=",")
        self.take(value="}")
        return out

    def types(self) -> list[str]:
        if self.at("("):
            self.take(value="(")
            items = []
            while not self.at(")"):
                items.append(self.take("type"))
                if self.at(","):
                    self.take(value=",")
            self.take(value=")")
            return items
        return [self.take("type")]

    def statement(self) -> Statement:
        results = []
        if self.peek()[0] == "value" and self.peek(1) is not None and self.peek(1)[1] in ("=", ","):
            results.append(self.take("value"))
            while self.at(","):
                self.take(value=",")
                results.append(self.take("value"))
            self.take(value="=")
        op = self.take("word")
        operands = []
        while self.peek() is not None and self.peek()[0] == "value":
            operands.append(self.take("value"))
            if self.at(","):
                self.take(value=",")
        statement = Statement(results, op, operands)
        if self.at("{"):
            statement.attributes = self.attributes()
        if self.at(":"):
            self.take(value=":")
            first = self.types()
            if self.at("->"):
                self.take("arrow")
                statement.operand_types = first
                statement.result_types = self.types() if not (self.at("(") and self.peek(1)[1] == ")") \
                    else (self.take(value="("), self.take(value=")"), [])[2]
            else:
                statement.result_types = first if results else []
                statement.operand_types = [] if results else first
        return statement


def parse(text: str) -> list[Statement]:
    """The statements of one ``merlin_iface`` v0.1 module."""
    parser = _Parser(_tokens(text))
    parser.take(value="module")
    if parser.at("attributes"):
        parser.take(value="attributes")
        if parser.attributes().get("merlin_iface.version") != "0.1":
            raise InterfaceParseError("not a merlin_iface v0.1 module")
    parser.take(value="{")
    statements = []
    while not parser.at("}"):
        statements.append(parser.statement())
    parser.take(value="}")
    if parser.peek() is not None:
        raise InterfaceParseError(f"text after the module: {parser.peek()}")
    return statements


def _dims(type_text: str) -> list[int]:
    match = re.fullmatch(r"tensor<((?:\d+x)+)[a-z]\w*>", type_text)
    if match is None:
        raise InterfaceParseError(f"{type_text} is not a static tensor type")
    return [int(d) for d in match.group(1).rstrip("x").split("x")]


def contraction_shapes(directory: Path) -> Counter[str]:
    """``m x n x k`` of every conv2d and matmul in a directory of v0.1 modules."""
    shapes: Counter[str] = Counter()
    for path in sorted(directory.glob("*.mlir")):
        if path.name.endswith(".target.mlir"):
            continue
        types: dict[str, str] = {}
        packed: dict[str, list[int]] = {}
        for statement in parse(path.read_text()):
            for name, value_type in zip(statement.results, statement.result_types):
                types[name] = value_type
            if statement.op == "merlin_iface.resident_pack":
                packed[statement.results[0]] = _dims(statement.operand_types[0])
            elif statement.op in ("merlin_iface.conv2d", "merlin_iface.matmul"):
                k, n = packed[statement.operands[1]]
                if statement.op == "merlin_iface.conv2d":
                    m = _dims(statement.result_types[0])[0]
                else:
                    m = _dims(statement.operand_types[0])[0]
                shapes[f"{m}x{n}x{k}"] += 1
    return shapes


__all__ = ["InterfaceParseError", "Statement", "contraction_shapes", "parse"]
