"""The common roles of accelerator commands and their binding to a design's command names.

A design binds each command name decoded by its RTL to one role. Names come from the RTL command
catalog; a binding that names a command the RTL does not decode is refused.
"""

from __future__ import annotations

from collections import Counter

ROLES = {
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


def summarize(sites: list[dict]) -> dict:
    """Command counts per role and per name over every execution of every site."""
    roles, names = Counter(), Counter()
    for site in sites:
        roles[site["role"] or "unbound"] += site["count"]
        names[site["name"]] += site["count"]
    return {"by_role": dict(sorted(roles.items())), "by_name": dict(sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))),
            "unbound": sorted({s["name"] for s in sites if not s["role"]})}
