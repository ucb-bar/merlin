"""List every environment variable the repository reads, and where.

    python -m tests.list_settings                   one row per variable: who uses it, lookup, default, places
    python -m tests.list_settings --undocumented    variables Merlin itself uses that no settings page names

The ``Lookup`` column says where a value may come from:

    environment   the process environment only (``os.environ``, ``os.getenv``)
    .env          the process environment, then a ``.env`` file (``merlin.common.paths.env``, ``ext_path``,
                  ``merlin.oot.designs.env``, the ``"env"`` entries of a simulator declaration)
    by name       Merlin passes the name on or sets the variable for a program it starts

A lookup whose name sits in a variable is not seen, so a row can say less than the code does.

Under ``src`` and ``lib`` every string that is exactly a ``MERLIN_*`` name counts, as do such names in study
files, simulator declarations, notebooks and shell scripts. Names a test file sets itself are test data and are
left out, and in unit tests only ``os.environ`` reads count. The default is the constant the code falls back to,
``-`` when there is none and ``(computed)`` when the fallback is an expression. The meaning of each variable is
in ``docs/13-environment-variables/``.
"""

import argparse
import ast
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("src", "lib", "examples", "tests", "third_party/build-llvm.sh", ".github")
PAGES = ("docs/13-environment-variables", ".env.example", "examples/designs")
NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|RISCV")
OURS = re.compile(r"MERLIN(?:_(?:[A-Z0-9]+|<NAME>))+")
MAPPING = re.compile(r"environ|(?:^|[._(])env\b|environment")
#: Merlin's lookups that fall back to a ``.env`` file.
DOTENV = {"env", "config_env", "ext_path", "lookup", "_setting"}
SETTERS = {"setenv", "delenv", "setdefault", "startswith", "len", "print", "rebase"}
#: Process variables every program has; a row for them would say nothing about Merlin.
ORDINARY = {"HOME", "PATH", "PWD", "TMPDIR", "USER", "SHELL", "LANG", "LC_ALL", "TERM", "PYTHONPATH", "LD_LIBRARY_PATH",
            "VIRTUAL_ENV", "PYTEST_CURRENT_TEST", "GITHUB_ACTIONS", "CI", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}
ENVIRONMENT, FILE, BY_NAME = "environment", ".env", "by name"


def files(entries):
    for entry in entries:
        yield from [ROOT / entry] if (ROOT / entry).is_file() else sorted((ROOT / entry).rglob("*"))


def text_of(node, known):
    """The variable name an expression spells: a string, a module constant, or an f-string as a ``<NAME>`` pattern."""
    if isinstance(node, ast.Name):
        return known.get(node.id)
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "<NAME>" for part in node.values)
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def python_reads(text, ours, unit):
    """(name, line, default, lookup) for each use of a variable in one Python source.

    A unit test (``unit``) exercises Merlin's own lookups with made-up names, so only its ``os.environ`` reads count.
    """
    tree = ast.parse(text)
    known = {target.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
             for target in node.targets if isinstance(target, ast.Name)}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    own = {text_of(node.args[0], known) for node in ast.walk(tree) if isinstance(node, ast.Call) and node.args
           and isinstance(node.func, ast.Attribute) and node.func.attr in ("setenv", "delenv")}

    def default_of(node, fallback):
        above = parents.get(node)
        if fallback is None and isinstance(above, ast.BoolOp) and isinstance(above.op, ast.Or) and above.values[0] is node:
            fallback = above.values[1]
        if fallback is None or (isinstance(fallback, ast.Constant) and fallback.value in (None, "")):
            return "-"
        return repr(fallback.value) if isinstance(fallback, ast.Constant) else "(computed)"

    seen, mapping = set(), re.compile(r"^os\.environ") if unit else MAPPING
    for node in ast.walk(tree):
        names, fallback, lookup = [], None, ENVIRONMENT
        if isinstance(node, ast.Call) and node.args:
            holder, _, method = ast.unparse(node.func).rpartition(".")
            first = text_of(node.args[0], known)
            if method == "getenv" or (method in ("get", "pop") and mapping.search(holder)):
                names, fallback = [first], node.args[1] if len(node.args) > 1 else None
            elif method in DOTENV and not unit:
                given = first or next((text for text in (text_of(a, known) for a in node.args[1:3]) if text), None)
                names, lookup = [f"MERLIN_EXT_{given.upper()}" if method == "ext_path" and given else given], FILE
                fallback = node.args[1] if len(node.args) > 1 and method in ("env", "config_env") else None
            elif method == "target_env_name" and len(node.args) > 1 and (what := text_of(node.args[1], known)):
                names, lookup = [f"MERLIN_<NAME>_{what.upper()}"], BY_NAME  # one variable per design
            elif method not in SETTERS and not unit:  # a helper that takes the variable's name
                names = [name for name in (text_of(a, {}) for a in node.args[:2]) if name and OURS.fullmatch(name)]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and mapping.search(ast.unparse(node.value)):
            names = [text_of(node.slice, known)]
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            names = [text_of(node.left, known)] if mapping.search(ast.unparse(node.comparators[0])) else []
        elif ours and isinstance(node, (ast.Constant, ast.JoinedStr)) and not isinstance(parents.get(node), ast.JoinedStr):
            names, lookup = [name for name in [text_of(node, {})] if name and OURS.fullmatch(name)], BY_NAME
        for name in names:
            if name and NAME.fullmatch(name.replace("<NAME>", "X")) and name not in own and (name, node.lineno) not in seen:
                seen.add((name, node.lineno))
                yield name, node.lineno, default_of(node, fallback), lookup


def text_reads(text, path):
    """``MERLIN_*`` names in study files, declarations, notebooks and scripts, and ``$NAME`` in shell scripts."""
    pattern = r"\bMERLIN(?:_[A-Z0-9]+)+\b" + (rf"|\$\{{?({NAME.pattern})\b" if path.suffix == ".sh" else "")
    for number, line in enumerate(text.splitlines(), 1):
        for match in re.finditer(pattern, line):
            declared = path.suffix == ".json" and f'"env": "{match.group(0)}"' in line
            yield match.group(match.lastindex or 0), number, "-", FILE if declared else BY_NAME


def reads():
    """variable -> list of (who uses it, path, line, default, lookup)."""
    table = defaultdict(list)
    for path in files(FOLDERS):
        if path.suffix not in {".py", ".sh", ".yaml", ".yml", ".json", ".ipynb"} or "fixtures" in path.parts:
            continue
        top = path.relative_to(ROOT).parts[0]
        text, unit = path.read_text(), top == "tests" and "unit" in path.parts
        found = python_reads(text, top in ("src", "lib"), unit) if path.suffix == ".py" else text_reads(text, path)
        for name, line, default, lookup in found:
            if name not in ORDINARY:
                who = "merlin" if top in ("src", "lib") else top
                table[name].append((who, path.relative_to(ROOT).as_posix(), line, default, lookup))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--undocumented", action="store_true",
                        help="print the variables Merlin uses that no settings page names; exit 1 if there are any")
    arguments = parser.parse_args()
    table = reads()
    if arguments.undocumented:
        documented = "\n".join(p.read_text() for p in files(PAGES) if p.suffix == ".md" or p.name == ".env.example")
        documented = re.sub(r"<[A-Z]+>", "<NAME>", documented)  # a page may write MERLIN_<DESIGN>_FACTS
        # A page may also name a family once, as MERLIN_IMAGE_<NAME>; MERLIN_<NAME> alone names no family.
        families = [re.compile(re.escape(family).replace("<NAME>", "[A-Z0-9_]+"))
                    for family in set(re.findall(r"\b[A-Z][A-Z0-9_]*<NAME>[A-Z0-9_<>]*", documented))
                    if re.sub(r"<NAME>|^MERLIN", "", family).strip("_")]
        missing = [name for name, rows in sorted(table.items()) if any(row[0] == "merlin" for row in rows)
                   and not re.search(re.escape(name) + r"(?![A-Z0-9_])", documented)
                   and not any(family.fullmatch(name) for family in families)]
        print("\n".join(missing))
        raise SystemExit(1 if missing else 0)
    print("| Variable | Used by | Lookup | Default | Where |\n| --- | --- | --- | --- | --- |")
    for name, rows in sorted(table.items()):
        users = ", ".join(sorted({row[0] for row in rows}))
        lookup = next(kind for kind in (FILE, ENVIRONMENT, BY_NAME) if any(row[4] == kind for row in rows))
        defaults = ", ".join(sorted({row[3] for row in rows} - {"-"})) or "-"
        more = f" (+{len(rows) - 3})" if len(rows) > 3 else ""
        where = ", ".join(f"{path}:{line}" for _, path, line, _, _ in rows[:3]) + more
        print(f"| `{name}` | {users} | {lookup} | {defaults} | {where} |")


if __name__ == "__main__":
    main()
