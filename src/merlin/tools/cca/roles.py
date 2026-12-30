"""Summaries of target command roles in a lifted program."""

from collections import Counter

from merlin.contracts.isa.command_roles import ROLES as ROLES, bind_roles as bind_roles

def summarize(sites: list[dict]) -> dict:
    """Command counts per role and per name over every execution of every site."""
    roles, names = Counter(), Counter()
    for site in sites:
        roles[site["role"] or "unbound"] += site["count"]
        names[site["name"]] += site["count"]
    return {"by_role": dict(sorted(roles.items())), "by_name": dict(sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))),
            "unbound": sorted({s["name"] for s in sites if not s["role"]})}
