"""Portable source paths in checksum-bound capture and build receipts.

This promotes the reusable path encoding from atlas-mlir #26
``tools/tiny_full/receipt_paths.py`` (SHA-256
``ac66e8599cb01df5ae5ef3e46167147ea7e3213f739f8ae93ac1045405088cc6``).
The caller still authenticates the original receipt and every resolved payload;
path translation alone grants no execution or numerical authority.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _absolute(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("receipt root must be an absolute path without parent traversal")
    return path


def _roots(roots: Mapping[str, str | Path]) -> list[tuple[str, Path]]:
    result = []
    for name, value in roots.items():
        if not name or not all(char.isascii() and (char.isalnum() or char == "_") for char in name):
            raise ValueError("invalid receipt root name")
        result.append((name, _absolute(value)))
    return sorted(result, key=lambda item: (-len(item[1].parts), item[0]))


def _walk(value: Any, translate) -> Any:
    if isinstance(value, str):
        return translate(value)
    if isinstance(value, list):
        return [_walk(item, translate) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            mapped = translate(key) if isinstance(key, str) else key
            if mapped in result:
                raise ValueError("receipt path translation collides with another key")
            result[mapped] = _walk(item, translate)
        return result
    return value


def encode(value: Any, roots: Mapping[str, str | Path]) -> Any:
    """Replace absolute paths under named roots, including dictionary keys."""
    ordered = _roots(roots)

    def translate(text: str) -> str:
        if not text.startswith("/"):
            return text
        path = _absolute(text)
        for name, root in ordered:
            if path.is_relative_to(root):
                return f"@{name}/{path.relative_to(root).as_posix()}"
        return text

    return _walk(value, translate)


def decode(
    value: Any,
    roots: Mapping[str, str | Path],
    relocations: Sequence[tuple[str | Path, str | Path]] = (),
) -> Any:
    """Resolve named paths and optional legacy absolute-prefix relocations."""
    named = dict(_roots(roots))
    legacy = sorted(((_absolute(old), _absolute(new)) for old, new in relocations), key=lambda row: -len(row[0].parts))

    def translate(text: str) -> str:
        if text.startswith("@"):
            name, separator, member = text[1:].partition("/")
            if not separator or name not in named or not member or member.startswith("/"):
                raise ValueError("invalid receipt root or member: " + text)
            if member != "." and any(part in ("", ".", "..") for part in member.split("/")):
                raise ValueError("invalid receipt root or member: " + text)
            if "\\" in member or any(ord(char) < 32 or ord(char) == 127 for char in member):
                raise ValueError("invalid receipt root or member: " + text)
            return str(_absolute(named[name] / member))
        if text.startswith("/"):
            path = _absolute(text)
            for old, new in legacy:
                if path.is_relative_to(old):
                    return str(_absolute(new / path.relative_to(old)))
        return text

    return _walk(value, translate)
