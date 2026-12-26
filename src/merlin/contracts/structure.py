"""Check authored design conventions without importing the design or executing user code."""

import ast
from pathlib import Path

ENTRY_POINTS = {
    "__init__.py": ("build", "target"),
    "config.py": ("configuration",),
    "nums.py": ("numerics",),
    "isa_encoding.py": (),
    "isa.py": (),
    "sw.py": ("target",),
    "app.py": ("application",),
}


def _view(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: expected an ordinary source file")
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except SyntaxError as error:
        raise ValueError(f"{path}:{error.lineno}: {error.msg}") from error
    functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    for name in ENTRY_POINTS[path.name]:
        if functions.count(name) != 1:
            raise ValueError(f"{path}: expected one top-level {name}()")
    return tree


def _assignment(tree, name):
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(key, ast.Name) and key.id == name
            for key in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]


def _check_catalog(path, tree):
    catalogs = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name.endswith("ISA")]
    if len(catalogs) != 1 or not any(
        isinstance(base, ast.Name) and base.id == "InstructionCatalog" for base in catalogs[0].bases
    ):
        raise ValueError(f"{path}: declare one <Target>ISA(InstructionCatalog)")
    catalog = catalogs[0]
    prefix = catalog.name.removesuffix("ISA")
    encoding = prefix + "Encoding"
    imports = [
        item.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "isa_encoding"
        for item in node.names
    ]
    if encoding not in imports:
        raise ValueError(f"{path}: import {encoding} from .isa_encoding")
    methods = {node.name for node in catalog.body if isinstance(node, ast.FunctionDef)}
    used = {node.id for node in ast.walk(catalog) if isinstance(node, ast.Name)}
    if encoding not in used:
        raise ValueError(f"{path}: use {encoding} inside {catalog.name}")
    calls = [node.func for node in ast.walk(catalog) if isinstance(node, ast.Call)]
    if "__init__" not in methods or not any(
        isinstance(fn, ast.Attribute)
        and fn.attr == "family"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "self"
        for fn in calls
    ):
        raise ValueError(f"{path}: initialize the catalog and declare commands with self.family()")
    exports = _assignment(tree, "ISA")
    call = exports[0].value if len(exports) == 1 else None
    match call:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=instance), attr="build"), args=[], keywords=[]):
            pass
        case _:
            raise ValueError(f"{path}: export ISA = <catalog>.build() exactly once")
    instances = _assignment(tree, instance)
    init = instances[0].value if len(instances) == 1 else None
    if not (
        isinstance(init, ast.Call)
        and isinstance(init.func, ast.Name)
        and init.func.id == catalog.name
        and init.lineno < call.lineno
    ):
        raise ValueError(f"{path}: construct {catalog.name} before exporting ISA")
    for node in ast.walk(tree):
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name(id="ISA"), attr=method)) if method in {
                "append",
                "extend",
                "clear",
                "insert",
                "pop",
                "remove",
                "reverse",
                "sort",
            }:
                raise ValueError(f"{path}:{node.lineno}: keep ISA as the final catalog export")
            case ast.Subscript(value=ast.Name(id="ISA"), ctx=ast.Store() | ast.Del()):
                raise ValueError(f"{path}:{node.lineno}: keep ISA as the final catalog export")
            case ast.AugAssign(target=ast.Name(id="ISA")):
                raise ValueError(f"{path}:{node.lineno}: keep ISA as the final catalog export")
    return prefix


def _check_declarations(path, tree):
    """Generated schemas and their serialization belong in the shared exporters."""
    for node in ast.walk(tree):
        if (
            path.name == "isa.py"
            and isinstance(node, ast.Call)
            and any(key.arg in {"funct", "funct3", "funct7", "opcode"} for key in node.keywords)
        ):
            raise ValueError(f"{path}:{node.lineno}: put function codes in isa_encoding.py")
        match node:
            case ast.Dict(keys=keys):
                schema = any(isinstance(key, ast.Constant) and key.value == "schema" for key in keys)
            case ast.Call(func=ast.Name(id="dict"), keywords=keywords):
                schema = any(key.arg == "schema" for key in keywords)
            case _:
                continue
        if schema:
            raise ValueError(f"{path}:{node.lineno}: use a declaration instead of a serialized schema")
    for name in ("CIRCT", "PROGRAMMING"):
        for node in _assignment(tree, name):
            if not isinstance(node.value, ast.Call) or ast.unparse(node.value.func) == "dict":
                raise ValueError(f"{path}:{node.lineno}: use a typed declaration for {name}")


def check_structure(directory, *, declarations=True):
    """Check source organization separately from semantic validation of the generated records."""
    root = Path(directory)
    views = {file: _view(root / file) for file in ENTRY_POINTS}
    prefix = _check_catalog(root / "isa.py", views["isa.py"])
    for file, suffix in (("config.py", "Config"), ("isa_encoding.py", "Encoding")):
        classes = [node.name for node in views[file].body if isinstance(node, ast.ClassDef)]
        if classes.count(prefix + suffix) != 1:
            raise ValueError(f"{root / file}: expected one {prefix}{suffix} class")
    software = next(n for n in views["sw.py"].body if isinstance(n, ast.FunctionDef) and n.name == "target")
    if [p.arg for p in software.args.args] != ["cfg", "isa"] or not any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "SoftwareTarget"
        for n in ast.walk(software)
    ):
        raise ValueError(f"{root / 'sw.py'}: target(cfg, isa) must construct a SoftwareTarget")
    if declarations:
        for file, tree in views.items():
            _check_declarations(root / file, tree)
    return prefix
