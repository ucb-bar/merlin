"""The common roles of accelerator commands and their binding to a design's command names.

A design binds each command name decoded by its RTL to one role. Names come from the RTL command
catalog; a binding that names a command the RTL does not decode is refused.
"""

from __future__ import annotations

ROLES = {
    "unsupported": "recognized encoding without a supported execution model",
    "load": "bring data from host memory into accelerator storage",
    "store": "write accelerator storage back to host memory",
    "move": "move data between storage inside the accelerator",
    "compute": "arithmetic on accelerator data",
    "config": "set accelerator state that later commands use",
    "sync": "wait for or order outstanding work",
    "control": "sequencing, timing or bookkeeping without a data effect",
}


def bind_roles(spec: dict[str, list[str]], decoded: set[str]) -> dict[str, str]:
    """``{role: [names]}`` to ``{name: role}``, checked against the vocabulary and the catalog."""
    bound: dict[str, str] = {}
    for role, names in spec.items():
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; roles are {', '.join(ROLES)}")
        for name in names:
            if name not in decoded:
                raise ValueError(f"role {role!r} names {name!r}, which the RTL does not decode")
            if name in bound:
                raise ValueError(f"{name!r} is bound to both {bound[name]!r} and {role!r}")
            bound[name] = role
    return bound
