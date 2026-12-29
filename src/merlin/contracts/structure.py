"""Check authored design conventions without importing the design or executing user code."""

import ast
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

ENTRY_POINTS = {
    "config.py": ("configuration",),
    "nums.py": ("numerics",),
    "isa_encoding.py": (),
    "isa.py": (),
    "sw.py": ("target",),
    "app.py": ("application",),
}


def _software_class(tree: ast.Module) -> ast.ClassDef | None:
    declarations = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("Software")]
    if len(declarations) > 1:
        raise ValueError("expected a single software declaration")
    return declarations[0] if declarations else None


def _check_software(path: Path, tree: ast.Module, node: ast.ClassDef, prefix: str) -> None:
    bases = [ast.unparse(b) for b in node.bases]
    modern = any(b.startswith("Architecture[") for b in bases)
    parent = "Architecture" if modern else "Software"
    source = "merlin.contracts.architecture" if modern else "merlin.contracts.programming"
    base = f"{parent}[{prefix}Config, {prefix}ISA]"
    if node.name != prefix + "Software" or bases != [base]:
        raise ValueError(f"{path}:{node.lineno}: expected {prefix}Software({base})")
    if not any(isinstance(n, ast.ImportFrom) and n.module == source
               and any(a.name == parent and not a.asname for a in n.names) for n in tree.body):
        raise ValueError(f"{path}: import {parent} from {source}")
    if modern:
        if len(_assignment(node, "name")) != 1:
            raise ValueError(f"{path}: name the architecture")
        for item in ast.walk(tree):
            if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute) and item.func.attr in {
                "build", "record", "traffic", "roles"
            }:
                raise ValueError(f"{path}:{item.lineno}: Merlin assembles catalogs and projects effects")
            if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id in {"SoftwareTarget","binding","register_effects"}:
                raise ValueError(f"{path}:{item.lineno}: Merlin assembles catalogs and projects effects")
            if isinstance(item, ast.FunctionDef) and item.name in ("target", "traffic", "apply_profile"):
                raise ValueError(f"{path}: Merlin derives {item.name} from the architecture")
    sections = ("storage", "compute", "transfers", "execution", "interface")
    signatures = [(key, key.title()) for key in sections] if modern else [("target", "SoftwareTarget"), ("traffic", "Record")]
    for name, result in signatures:
        methods = [m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == name]
        if (len(methods) != 1 or methods[0].decorator_list or ast.unparse(methods[0].args) != "self"
                or not isinstance(methods[0].returns, ast.Name) or methods[0].returns.id != result):
            raise ValueError(f"{path}:{node.lineno}: expected def {name}(self) -> {result}")


def _view(path: Path, source: bytes) -> ast.Module:
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        raise ValueError(f"{path}:{error.lineno}: {error.msg}") from error
    functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    if path.name == "sw.py" and _software_class(tree):
        if set(functions) & {"traffic", "target", "command_binding", "configuration_inputs", "apply_profile"}:
            raise ValueError(f"{path}: do not mix software methods and module entry points")
        return tree
    if path.name == "sw.py" and functions.count("traffic") + functions.count("command_binding") != 1:
        raise ValueError(f"{path}: expected a single traffic(cfg, isa) declaration")
    for name in ENTRY_POINTS[path.name]:
        if functions.count(name) != 1:
            raise ValueError(f"{path}: expected one top-level {name}()")
    return tree


def _assignment(tree: ast.Module | ast.ClassDef, name: str) -> list[ast.Assign | ast.AnnAssign]:
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(key, ast.Name) and key.id == name
            for key in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]


def _check_catalog(path: Path, tree: ast.Module) -> str:
    catalogs = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name.endswith("ISA")]
    if len(catalogs) != 1 or not any(
        isinstance(base, ast.Name) and base.id == "InstructionCatalog" for base in catalogs[0].bases
    ):
        raise ValueError(f"{path}: declare one <Target>ISA(InstructionCatalog)")
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module in {"merlin.contracts.isa.rocc", "merlin.contracts.isa.rv32"}
               and any(a.name == "InstructionCatalog" and not a.asname for a in node.names)]
    if len(imports) != 1 or any(isinstance(n, ast.ClassDef) and n.name == "InstructionCatalog" for n in tree.body):
        raise ValueError(f"{path}: import InstructionCatalog from a shared ISA module")
    catalog = catalogs[0]
    prefix = catalog.name.removesuffix("ISA")
    encoding = prefix + "Encoding"
    layouts = [
        item.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "isa_encoding"
        for item in node.names
    ]
    if encoding not in layouts:
        raise ValueError(f"{path}: import {encoding} from .isa_encoding")
    methods = [node for node in catalog.body if isinstance(node, ast.FunctionDef)]
    decorated = [method for method in methods if any(
        isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "family"
        for d in method.decorator_list
    )]
    fields_only = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("fields_only", "sequencer")
        for node in ast.walk(catalog)
    )
    if decorated or fields_only:
        if any(len(m.args.args) != 2 or m.args.posonlyargs or m.args.kwonlyargs
               or m.args.vararg or m.args.kwarg for m in decorated):
            raise ValueError(f"{path}: each @family needs a registrar and a register layout")
        if any(method.name == "__init__" for method in methods):
            raise ValueError(f"{path}: do not override initialization of decorated families")
        selected = _assignment(catalog, "encoding")
        if len(selected) != 1 or not isinstance(selected[0].value, ast.Name) or selected[0].value.id != encoding:
            raise ValueError(f"{path}: bind encoding = {encoding} on the catalog")
    elif not any(isinstance(node, ast.Name) and node.id == encoding for node in ast.walk(catalog)):
        raise ValueError(f"{path}: use {encoding} inside {catalog.name}")
    elif not (any(method.name == "__init__" for method in methods) and any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("family", "sequencer") and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
        for node in ast.walk(catalog)
    )):
        raise ValueError(f"{path}: declare commands with @family or self.family()")
    exports = _assignment(tree, "ISA")
    call = exports[0].value if len(exports) == 1 else None
    match call:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=instance), attr="build"), args=[], keywords=[]):
            pass
        case _:
            raise ValueError(f"{path}: export ISA = <catalog>.build() exactly once")
    bindings = _assignment(tree, "CATALOG")
    if len(bindings) != 1 or (instance != "CATALOG" and not (
            isinstance(bindings[0].value, ast.Name) and bindings[0].value.id == instance)):
        raise ValueError(f"{path}: CATALOG must name the instance that exports ISA")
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


def _check_declarations(path: Path, tree: ast.Module) -> None:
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


def _check_view_types(path: Path, tree: ast.Module, prefix: str) -> None:
    """Make entry points and ownership part of the language, including renamed designs."""
    signatures = {
        "config.py": ("configuration", "Configuration", {"cfg": prefix + "Config"}),
        "nums.py": ("numerics", "Numerics", {}),
        "app.py": ("application", "Application", {}),
        "sw.py": ("target", "SoftwareTarget", {"cfg": prefix + "Config", "isa": prefix + "ISA"}),
    }
    if path.name in signatures and not (path.name == "sw.py" and _software_class(tree)):
        entry, result, inputs = signatures[path.name]
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry)
        if not isinstance(fn.returns, ast.Name) or fn.returns.id != result:
            raise ValueError(f"{path}:{fn.lineno}: {entry} must return {result}")
        params = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
        if fn.args.vararg or fn.args.kwarg or not inputs.keys() <= {p.arg for p in params}:
            raise ValueError(f"{path}:{fn.lineno}: {entry} needs explicit named parameters")
        for param in params:
            kind = ast.unparse(param.annotation) if param.annotation else None
            if kind in (None, "Any", "object") or kind != inputs.get(param.arg, kind):
                expected = inputs.get(param.arg, "an explicit type")
                raise ValueError(f"{path}:{param.lineno}: {entry} parameter {param.arg} needs {expected}")
    if path.name == "sw.py":
        for fn in (node for node in tree.body if isinstance(node, ast.FunctionDef)):
            if fn.name == "traffic":
                signature = [(arg.arg, ast.unparse(arg.annotation) if arg.annotation else "") for arg in fn.args.args]
                if (signature != [("cfg", prefix + "Config"), ("isa", prefix + "ISA")]
                        or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs
                        or not isinstance(fn.returns, ast.Name) or fn.returns.id != "Record"):
                    raise ValueError(f"{path}:{fn.lineno}: expected typed traffic(cfg, isa) returning Record")
    owners = {
        "HostPort": "config.py", "WordPort": "config.py", "RegisterRows": "sw.py",
        "sequencer": "isa.py", "Transition": "isa.py", "machine": "isa.py",
        "Stage": "sw.py", "RowBuffer": "sw.py", "PitchedPlane": "sw.py", "PanelLoads": "sw.py",
        "HostInterface": "sw.py", "Controls": "sw.py", "TileLoad": "sw.py", "PlaneLoad": "sw.py",
        "TableLoad": "sw.py", "RowStore": "sw.py", "Retained": "sw.py", "StoreUpdates": "sw.py",
        "TaggedChannel": "sw.py", "BlockStream": "sw.py", "ResidentProduct": "sw.py",
        "PanelRead": "sw.py", "ScalePlane": "sw.py", "IssueSelectors": "sw.py",
        "LoopInputs": "sw.py", "IndexedTransfer": "sw.py", "RowDMA": "sw.py",
        "Window": "sw.py", "TileGrid": "sw.py", "ProductStages": "sw.py",
        "configuration_record": "config.py", "RTL": "config.py", "workloads": "app.py",
        "numerical_contract": "nums.py", "signed_reduction": "nums.py",
        "SoftwareTarget": "sw.py", "MatrixCapability": "sw.py", "Resource": "sw.py", "Transfer": "sw.py",
    }
    # An application shape and a hardware traversal may have the same mathematical name.
    qualified = {
        ("merlin.contracts.applications", "Matmul"): "app.py",
        ("merlin.contracts.controllers", "Matmul"): "sw.py",
        ("merlin.contracts.isa.matrix", "Matmul"): "sw.py",
    }
    aliases = {a.asname or a.name: (stmt.module, a.name) for stmt in tree.body if isinstance(stmt, ast.ImportFrom)
               and stmt.module and stmt.module.startswith("merlin.contracts") for a in stmt.names}
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        # A named constructor such as LoopInputs.panels has the same owner as LoopInputs.
        constructor = call.func.value if isinstance(call.func, ast.Attribute) else call.func
        if not isinstance(constructor, ast.Name):
            continue
        module, name = aliases.get(constructor.id, ("", ""))
        if name == "assemble":
            raise ValueError(f"{path}:{call.lineno}: Merlin assembles the six authored files")
        owner = qualified.get((module, name), owners.get(name))
        if owner and owner != path.name:
            raise ValueError(f"{path}:{call.lineno}: declare {name} in {owner}")


def check_structure(directory: Path | str, sources: Mapping[str, bytes] | None = None) -> str:
    """Lint the exact bytes used by the trusted importer or read them for standalone lint."""
    root = Path(directory)
    unexpected = {p.name for p in root.iterdir()} - ENTRY_POINTS.keys() - {"__pycache__", ".claude"}
    if unexpected:
        raise ValueError(f"{root}: unexpected spec entries {sorted(unexpected)}")
    files = []
    for name in ENTRY_POINTS:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{path}: expected an ordinary source file")
        files.append(sources[name] if sources is not None else path.read_bytes())
    return _check_views(root, tuple(files))


@lru_cache(maxsize=32)
def _check_views(root: Path, files: tuple[bytes, ...]) -> str:
    views = {name: _view(root / name, source) for name, source in zip(ENTRY_POINTS, files, strict=True)}
    prefix = _check_catalog(root / "isa.py", views["isa.py"])
    for file, suffix in (("config.py", "Config"), ("isa_encoding.py", "Encoding")):
        classes = [node.name for node in views[file].body if isinstance(node, ast.ClassDef)]
        if classes.count(prefix + suffix) != 1:
            raise ValueError(f"{root / file}: expected one {prefix}{suffix} class")
    owner = _software_class(views["sw.py"])
    if owner:
        _check_software(root / "sw.py", views["sw.py"], owner, prefix)
    if owner is None or ast.unparse(owner.bases[0]).startswith("Software["):
        software = next(n for n in (owner or views["sw.py"]).body if isinstance(n, ast.FunctionDef) and n.name == "target")
        if (owner is None and [p.arg for p in software.args.args] != ["cfg", "isa"]) or not any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "SoftwareTarget"
            for n in ast.walk(software)
        ):
            raise ValueError(f"{root / 'sw.py'}: target must construct a SoftwareTarget")
    for file, tree in views.items():
        _check_view_types(root / file, tree, prefix)
        _check_declarations(root / file, tree)
    for file, key in (("config.py", "CONFIG"), ("isa.py", "UNRESOLVED")):
        if len(_assignment(views[file], key)) != 1:
            raise ValueError(f"{root / file}: declare one {key}")
    for file, tree in views.items():
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            args = fn.args
            params = (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
            if fn.returns is None or any(a and a.arg not in ("self", "cls") and a.annotation is None for a in params):
                raise ValueError(f"{root / file}:{fn.lineno}: annotate all parameters and the return of {fn.name}")
    return prefix
