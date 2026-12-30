"""Bind named compiler responsibilities to measured objectives and declared target facts."""

from merlin.agent.config import ConfigError


def resolve(roles, design=None):
    """Each role owns a set of measures and disjoint compiler modules."""
    from merlin.contracts import load_design

    if not isinstance(roles, dict) or not roles:
        raise ConfigError(
            "specialists must be a nonempty mapping of role names to assignments"
        )
    names, focus, measures = [], [], []
    spec = None
    for name, role in roles.items():
        if (
            not isinstance(name, str)
            or not name.replace("-", "_").isidentifier()
            or not isinstance(role, dict)
            or set(role) - {"goal", "measures", "requires"}
        ):
            raise ConfigError(f"invalid specialist declaration {name!r}")
        if name.replace("-", "_") in {previous.replace("-", "_") for previous in names}:
            raise ConfigError(
                f"specialist {name} collides with another compiler module"
            )
        goal, tiers, requires = (
            role.get("goal"),
            role.get("measures"),
            role.get("requires", {}),
        )
        if (
            not isinstance(goal, str)
            or not goal.strip()
            or not isinstance(tiers, list)
            or not tiers
            or not all(isinstance(t, str) and t.strip() for t in tiers)
        ):
            raise ConfigError(
                f"specialist {name} needs a goal and at least one measure"
            )
        if not isinstance(requires, dict) or set(requires) - {
            "mappings",
            "formats",
            "readouts",
            "reductions",
        }:
            raise ConfigError(f"invalid capability requirements for {name}")
        for kind, wanted in requires.items():
            if (
                not design
                or not isinstance(wanted, list)
                or not all(isinstance(x, str) for x in wanted)
            ):
                raise ConfigError(f"specialist {name} needs a design and named {kind}")
            if spec is None:
                spec = load_design(design)
            source = spec.software if kind == "mappings" else spec.numerics
            missing = set(wanted) - set(source.get(kind, {}))
            if missing:
                raise ConfigError(
                    f"specialist {name} requires unavailable {kind}: {sorted(missing)}"
                )
        names.append(name)
        focus.append(f"{name} — {goal.strip()}")
        measures.append(tiers)
    return tuple(names), focus, measures


def ownership(names):
    """Use one allocation for author instructions, receipts and integration."""
    paths = {}
    for name in names:
        module = name.replace("-", "_")
        paths[name] = [f"dialect/transforms/passes/{module}/", f"tests/{module}/", f"notes/{module}.md"]
    return paths


def conflicts(owners, author, changed, removed):
    """Pass cross-owner patches and shared module moves to the integration lead."""
    def owns(name, path):
        parts = path.split("/")
        if len(parts) == 4 and parts[0] == "conversion" and parts[2] == "rules":
            return parts[3] == name.replace("-", "_") + ".py"
        return any(path.startswith(root) if root.endswith("/") else path == root for root in owners[name])

    for path in changed:
        for name in owners:
            if name != author and owns(name, path):
                return f"{path} belongs to {name}"
    for path in removed:
        if not owns(author, path):
            return f"shared path {path} removed or moved"
    return None
