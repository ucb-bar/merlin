"""Data-only target pass registration. Also shipped in standalone xDSL compilers."""

import json
import keyword


def conversion_rules(directory):
    """Discover local Python rules without importing compiler code in the verifier."""
    rules = directory / "rules"
    if rules.is_symlink() or (rules.exists() and not rules.is_dir()):
        raise ValueError("conversion rules require a local rules directory")
    for path in sorted(rules.glob("*.py")):
        name = path.stem
        if (name.startswith("_") or not name.isidentifier() or not name.isascii()
                or keyword.iskeyword(name) or path.is_symlink() or not path.is_file()
                or (rules / name).exists() or not path.resolve().is_relative_to(directory.resolve())):
            raise ValueError(f"invalid local conversion rule {path.name}")
        yield name


def registrations(pipeline):
    """Read one optional declaration per pass package in deterministic order."""
    directory = pipeline.parent / "passes"
    if directory.is_symlink():
        raise ValueError("pass registrations require a local passes directory")
    ordered = []
    for path in directory.glob("*/pass.json"):
        module = path.parent.name
        if (not module.isidentifier() or not module.isascii() or keyword.iskeyword(module)
                or path.is_symlink() or path.parent.is_symlink() or (path.parent / "__init__.py").is_symlink()
                or not path.is_file() or not path.resolve().is_relative_to(directory.resolve())):
            raise ValueError(f"invalid local registration for {module}")
        if (directory / f"{module}.py").exists() or not (path.parent / "__init__.py").is_file():
            raise ValueError(f"{module}/pass.json needs one unambiguous package with __init__.py")
        row = json.loads(path.read_text())
        if (not isinstance(row, dict) or set(row) != {"name", "after", "order"}
                or not all(isinstance(row[k], str) and row[k].strip() for k in ("name", "after"))
                or type(row["order"]) is not int):
            raise ValueError(f"{module}/pass.json requires name, after and integer order")
        ordered.append((row["order"], module, row))
    for _, module, row in sorted(ordered):
        yield directory / module / "pass.json", {"name": row["name"], "after": row["after"], "module": module}


def entries(pipeline, rows):
    """Preserve hand-ordered passes before package passes at the same level."""
    result = [*rows, *(row for _, row in registrations(pipeline))]
    names = [row.get("name") for row in result if isinstance(row, dict)]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(names) != len(set(names)):
        raise ValueError("pass names must be unique nonempty strings")
    return result
