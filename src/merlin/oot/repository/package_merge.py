"""Three-way merge for additive registrations in a scaffold's Python package map."""

import copy
import json
import tomllib


def merge(base, incumbent, candidate):
    """Only extend existing package trees. Keep every other TOML field identical."""
    try:
        original = tomllib.loads(base)
        expected = copy.deepcopy(original)
        config = expected["tool"]["setuptools"]
        packages = config["packages"]
        paths = config["package-dir"]
        if (
            not isinstance(paths, dict)
            or not isinstance(packages, list)
            or set(packages) != paths.keys()
        ):
            return None
        additions = {}
        for text in (incumbent, candidate):
            other = tomllib.loads(text)
            registration = other["tool"]["setuptools"]
            names = registration["packages"]
            mapping = registration["package-dir"]
            if (
                not isinstance(names, list)
                or not isinstance(mapping, dict)
                or names[: len(packages)] != packages
                or len(set(names)) != len(names)
                or set(names) != mapping.keys()
                or not paths.items() <= mapping.items()
            ):
                return None
            for name in names[len(packages) :]:
                parent, _, leaf = name.rpartition(".")
                if (
                    parent not in paths
                    or not leaf.isascii()
                    or not leaf.isidentifier()
                    or mapping[name] != paths[parent] + "/" + leaf
                    or name in additions
                ):
                    return None
                additions[name] = mapping[name]
            registration.update(packages=packages, **{"package-dir": paths})
            if other != original:
                return None
        if not additions or len(set((paths | additions).values())) != len(paths) + len(
            additions
        ):
            return None
        packages.extend(sorted(additions))
        paths.update(additions)
        # Only edit the generated layout. Reparse and compare the entire document.
        prefix, section, rest = base.partition("[tool.setuptools]\n")
        _, newline, rest = rest.partition("\n")
        anchor = "[tool.setuptools.package-dir]\n"
        if not section or not newline or anchor not in rest:
            return None
        lines = "".join(
            f"{json.dumps(k)} = {json.dumps(additions[k])}\n" for k in sorted(additions)
        )
        result = (
            prefix
            + section
            + "packages = "
            + json.dumps(packages)
            + "\n"
            + rest.replace(anchor, anchor + lines, 1)
        )
        return result if tomllib.loads(result) == expected else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
