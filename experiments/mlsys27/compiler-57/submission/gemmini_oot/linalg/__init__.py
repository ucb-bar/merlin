"""Matchers for linalg-on-tensors programs.

Each sibling module may define `PRIORITY` (lower runs first, default 50) and
`match(func, text) -> Program | None`.  A matcher returns None when the program is not its form and raises
`Decline` when it recognizes the form but must refuse it.  Dropping a file in is enough.
"""
import importlib
import pkgutil

_mods = [importlib.import_module(f"{__name__}.{m.name}") for m in pkgutil.iter_modules(__path__) if m.name != "ir"]
MATCHERS = sorted((m for m in _mods if hasattr(m, "match")), key=lambda m: (getattr(m, "PRIORITY", 50), m.__name__))
