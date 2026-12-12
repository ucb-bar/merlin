"""Load Merlin's bundled Gemmini spec and declarative design snapshots."""

from __future__ import annotations

import ast
import hashlib
import math
import operator
from pathlib import Path
import pprint

from .numerics.arithmetic import floating, scalar, signed, unsigned
from .isa.encoding import fields
from .model import Design, VIEWS

_BUILDERS = {"signed": signed, "unsigned": unsigned, "floating": floating, "scalar": scalar, "fields": fields}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.FloorDiv: operator.floordiv, ast.LShift: operator.lshift,
           ast.RShift: operator.rshift, ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def load_design(directory: str | Path) -> Design:
    """Load the bundled Gemmini spec or read portable compiler views.

    Other authored designs can keep their portable views in public/.
    Flat directories are also supported, including exported design snapshots.

    Allowed source consists of a docstring, assignments, public constructor
    imports, and imports between the selected files. Config assertions and
    bounded integer min/max/bit_length expressions are interpreted as data.
    Conditional constants select one declared expression. Arbitrary calls,
    attributes, imports, comprehensions and statement execution are unavailable.
    """
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("select an ordinary directory containing the four views")
    from .authored import bundled_gemmini, _load_gemmini

    if bundled_gemmini(root):
        return _load_gemmini(root)
    public = root / "public"
    if public.exists() or public.is_symlink():
        if public.is_symlink() or not public.is_dir():
            raise ValueError(f"{public}: expected an ordinary directory")
        root = public
    source, hashes = {}, {}
    modules = [*VIEWS]
    for name in ("config", "vector"):
        path = root / (name + ".py")
        if path.exists() or path.is_symlink():
            modules.append(name)
    for name in modules:
        path = root / (name + ".py")
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_048_576:
            raise ValueError(f"{path}: expected an ordinary file of at most 1 MiB")
        source[name] = path.read_bytes()
        hashes[name + ".py"] = hashlib.sha256(source[name]).hexdigest()
    cache, active = {}, set()

    def module(name):
        if name in cache:
            return cache[name]
        if name in active:
            raise ValueError(f"cyclic design imports at {name}")
        active.add(name)
        env = {}
        try:
            tree = ast.parse(source[name], filename=str(root / (name + ".py")))
            if sum(1 for _ in ast.walk(tree)) > 150_000:
                raise ValueError("design declaration is too large")
            for statement in tree.body:
                if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                    continue
                if isinstance(statement, ast.ImportFrom):
                    if statement.level == 0 and statement.module == "merlin.contracts":
                        imported = _BUILDERS
                    elif statement.level == 1 and statement.module in source:
                        imported = module(statement.module)
                    else:
                        raise ValueError("design imports must name merlin.contracts, a design view, config or vector")
                    for alias in statement.names:
                        if alias.name not in imported or alias.asname or alias.name in env:
                            raise ValueError("unknown, aliased or duplicate declaration import")
                        env[alias.name] = imported[alias.name]
                    continue
                if isinstance(statement, ast.Assert) and name == "config":
                    condition = value(statement.test, env)
                    if type(condition) is not bool:
                        raise ValueError("configuration assertions require a boolean expression")
                    if not condition:
                        message = value(statement.msg, env) if statement.msg else "configuration assertion failed"
                        raise ValueError(str(message))
                    continue
                if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                    raise ValueError("design files contain declarations only")
                key = statement.targets[0].id
                if key in env or key.startswith("__"):
                    raise ValueError(f"duplicate or reserved declaration {key}")
                env[key] = value(statement.value, env)
            cache[name] = env
            return env
        finally:
            active.remove(name)

    def value(node, env, depth=0):
        if depth > 64:
            raise ValueError("design expression nesting exceeds 64")
        child = lambda item: value(item, env, depth + 1)
        if isinstance(node, ast.Constant) and (node.value is None or type(node.value) in (int, float, bool, str)):
            if type(node.value) is float and not math.isfinite(node.value):
                raise ValueError("declaration floats must be finite")
            if type(node.value) is int and abs(node.value).bit_length() > 128:
                raise ValueError("declaration integer exceeds 128 bits")
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [child(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            keys = [child(item) for item in node.keys if item is not None]
            if len(keys) != len(node.keys) or any(type(k) not in (str, int) for k in keys) or len(set(keys)) != len(keys):
                raise ValueError("dictionary keys must be unique strings or integers")
            return dict(zip(keys, (child(item) for item in node.values)))
        if isinstance(node, ast.Subscript):
            container, index = child(node.value), child(node.slice)
            if not isinstance(container, (dict, list)) or type(index) not in (str, int):
                raise ValueError("only declared dictionary and list indexing is allowed")
            return container[index]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = child(node.operand)
            if type(operand) is int:
                return -operand
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = child(node.operand)
            if type(operand) is bool:
                return not operand
        if isinstance(node, ast.Compare):
            values = [child(node.left), *[child(item) for item in node.comparators]]
            if not all(type(item) in (int, float, bool, str) for item in values) or any(type(op) not in _COMPARE for op in node.ops):
                raise ValueError("configuration comparisons require scalar values")
            return all(_COMPARE[type(op)](left, right) for op, left, right in zip(node.ops, values, values[1:]))
        if isinstance(node, ast.BoolOp):
            values = [child(item) for item in node.values]
            if any(type(item) is not bool for item in values):
                raise ValueError("configuration boolean expressions require booleans")
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.IfExp):
            condition = child(node.test)
            if type(condition) is not bool:
                raise ValueError("conditional declarations require a boolean expression")
            return child(node.body if condition else node.orelse)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = child(node.left), child(node.right)
            if type(left) is not int or type(right) is not int or (isinstance(node.op, (ast.LShift, ast.RShift)) and not 0 <= right <= 128):
                raise ValueError("declaration arithmetic requires bounded integers")
            result = _BINARY[type(node.op)](left, right)
            if abs(result).bit_length() > 128:
                raise ValueError("declaration arithmetic exceeds 128 bits")
            return result
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
            values = [child(arg) for arg in node.args]
            if len(values) == 1 and isinstance(values[0], list):
                values = values[0]
            if node.keywords or not values or any(type(item) is not int for item in values):
                raise ValueError("min/max require bounded integer arguments")
            return (min if node.func.id == "min" else max)(values)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "bit_length" and not node.args and not node.keywords):
            integer = child(node.func.value)
            if type(integer) is not int or integer < 0:
                raise ValueError("bit_length requires a nonnegative integer")
            return integer.bit_length()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and env.get(node.func.id) in _BUILDERS.values():
            if any(keyword.arg is None for keyword in node.keywords) or len({k.arg for k in node.keywords}) != len(node.keywords):
                raise ValueError("constructor arguments cannot be expanded or duplicated")
            return env[node.func.id](*[child(arg) for arg in node.args], **{k.arg: child(k.value) for k in node.keywords})
        raise ValueError(f"unsupported design syntax: {type(node).__name__}")

    try:
        records = [module(name)[declaration] for name, declaration in VIEWS.items()]
        configuration = module("config")["CONFIG"] if "config" in source else None
        design = Design(*records, hashes, configuration)
    except (KeyError, IndexError, TypeError, SyntaxError, ZeroDivisionError, RecursionError) as error:
        raise ValueError(f"invalid design declarations: {error}") from error
    for name in modules:
        if (root / (name + ".py")).read_bytes() != source[name]:
            raise ValueError("design source changed while loading")
    return design


def write_design(design: Design, directory: str | Path) -> Path:
    """Write the views and optional configuration into a fresh directory."""
    design.validate()
    root = Path(directory)
    if root.exists() or root.is_symlink():
        raise FileExistsError("design output must be a fresh directory")
    root.mkdir(parents=True)
    if design.configuration is not None:
        text = 'CONFIG = ' + pprint.pformat(design.configuration, width=110, sort_dicts=False) + "\n"
        (root / "config.py").write_text(text, encoding="utf-8")
    for key, declaration in VIEWS.items():
        text = f'{declaration} = ' + pprint.pformat(design.record()[key], width=110, sort_dicts=False) + "\n"
        (root / (key + ".py")).write_text(text, encoding="utf-8")
    return root
