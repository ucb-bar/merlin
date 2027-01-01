"""Check authored design conventions without importing the design or executing user code."""

import ast
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from .ownership import Declarations

ENTRY_POINTS = {
    "config.py": ("configuration",),
    "nums.py": ("numerics",),
    "isa_encoding.py": (),
    "isa.py": (),
    "sw.py": (),
    "app.py": ("application",),
}


# The sections a design writes, in this order. A specialized family supplies the others.
SECTIONS = ("storage", "compute", "dataflow", "transfers", "execution", "interface")
FAMILIES = {
    "Architecture": SECTIONS,
    "SystolicArchitecture": ("compute", "dataflow", "execution", "interface"),
    "RegisterArchitecture": SECTIONS[:3],
    "PacketArchitecture": SECTIONS[:3],
    "LaneArchitecture": ("lanes",),
}


def _check_software(path: Path, tree: ast.Module, prefix: str) -> None:
    names = Declarations(path, tree)

    def declared(expr: ast.expr) -> str:
        return names.qualified(expr).removeprefix("merlin.contracts.architecture.")

    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("Software")]
    node = classes[0] if [n.name for n in classes] == [prefix + "Software"] else None
    parent = node.bases[0] if node and len(node.bases) == 1 else None
    family = declared(parent.value) if isinstance(parent, ast.Subscript) else ""
    if (node is None or not isinstance(parent, ast.Subscript) or family not in FAMILIES
            or ast.unparse(parent.slice) != f"({prefix}Config, {prefix}ISA)"):
        raise ValueError(f"{path}: expected {prefix}Software(Architecture[{prefix}Config, {prefix}ISA]) "
                         "or a family from merlin.contracts.architecture")
    where = f"{path}:{node.lineno}"
    methods = {m.name: m for m in node.body if isinstance(m, ast.FunctionDef)}
    direct = family in ("LaneArchitecture", "RegisterArchitecture")
    sections = FAMILIES[family]
    if engine := _assignment(node, "engine"):
        value = engine[0].value
        if (direct or not isinstance(value, ast.Constant) or not isinstance(value.value, str)
                or not value.value.isidentifier() or "dataflow" in methods):
            raise ValueError(f"{where}: use one named engine or a dataflow method")
    if engine or family in ("PacketArchitecture", "SystolicArchitecture") and "dataflow" not in methods:
        sections = tuple(name for name in sections if name != "dataflow")
    for key in ("name", "unresolved", *(("port",) if direct else ())):
        if len(_assignment(node, key)) != 1:
            raise ValueError(f"{where}: declare {key} once")
    if direct:
        port = _assignment(node, "port")[0].value
        if not isinstance(port, ast.Call) or declared(port.func) != "DirectPort":
            raise ValueError(f"{where}: expected port = DirectPort(registers=...)")
    for name in SECTIONS:
        if name not in FAMILIES[family] and (name in methods or _assignment(node, name)):
            raise ValueError(f"{where}: {family} supplies {name}")
    for item in ast.walk(tree):
        if isinstance(item, ast.Call) and ast.unparse(item.func).rpartition(".")[2] in {
                "build", "record", "traffic", "roles", "SoftwareTarget", "binding", "register_effects"}:
            raise ValueError(f"{path}:{item.lineno}: Merlin assembles catalogs and projects effects")
        if isinstance(item, ast.FunctionDef) and item.name in ("target", "traffic", "apply_profile"):
            raise ValueError(f"{path}: Merlin derives {item.name} from the architecture")
    for name in sections:
        method, result = methods.get(name), name.title()
        if (method is None or method.decorator_list or ast.unparse(method.args) != "self"
                or not method.returns or ast.unparse(method.returns).rpartition(".")[2] not in
                (result, *(("None",) if name == "dataflow" else ()))):
            raise ValueError(f"{where}: expected def {name}(self) -> {result}")
    if tuple(methods)[:len(sections)] != sections:
        raise ValueError(f"{where}: declare {', '.join(sections)} in order before helpers")


def _view(path: Path, source: bytes) -> ast.Module:
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        raise ValueError(f"{path}:{error.lineno}: {error.msg}") from error
    functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    if path.name == "sw.py" and set(functions) & {
        "traffic", "target", "command_binding", "configuration_inputs", "apply_profile", "controllers"
    }:
        raise ValueError(f"{path}: do not mix software methods and module entry points")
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
    names = Declarations(path, tree)
    catalogs = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("ISA")]
    shared = {f"merlin.contracts.isa.{module}.InstructionCatalog" for module in ("rocc", "rv32", "packets")}
    if len(catalogs) != 1 or not shared & {names.qualified(base) for base in catalogs[0].bases}:
        raise ValueError(f"{path}: declare one <Target>ISA(InstructionCatalog) from a shared ISA module")
    catalog = catalogs[0]
    prefix = catalog.name.removesuffix("ISA")
    # A function of the configuration can return the class.
    encoding = next((n for n in (prefix + "Encoding", "encoding") if names.names.get(n) == f".isa_encoding.{n}"), None)
    if encoding is None:
        raise ValueError(f"{path}: import {prefix}Encoding from .isa_encoding")
    if [ast.unparse(k.value) for k in catalog.keywords if k.arg == "encoding"] != [encoding]:
        raise ValueError(f"{path}: bind encoding={encoding} on the catalog")
    for method in (n for n in catalog.body if isinstance(n, ast.FunctionDef)):
        if method.name == "__init__":
            raise ValueError(f"{path}: declare instruction families without __init__")
        args = method.args
        if "family" in map(ast.unparse, method.decorator_list) and (
                [a.arg for a in args.args][:1] != ["self"] or len(args.args) != 2
                or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg):
            raise ValueError(f"{path}: each @family needs self and the selected encoding")
    gaps = _assignment(tree, "UNRESOLVED")
    notes = gaps[0].value if len(gaps) == 1 and tree.body[-1] is gaps[0] else None
    if not isinstance(notes, ast.Tuple) or not all(
            isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.strip() for n in notes.elts):
        raise ValueError(f"{path}: end the catalog with UNRESOLVED, a tuple of nonempty strings")
    return prefix


def _check_declarations(path: Path, tree: ast.Module) -> None:
    """Generated schemas and their serialization belong in the shared exporters."""
    for node in ast.walk(tree):
        if path.name in ("isa.py", "isa_encoding.py") and isinstance(node, ast.ClassDef):
            # Detect shadowed fields before Python discards the earlier declaration.
            for field in ast.walk(node):
                if isinstance(field, ast.Name) and isinstance(field.ctx, ast.Store) and len(_assignment(node, field.id)) > 1:
                    kind = "equation" if path.name == "isa.py" else "field"
                    raise ValueError(f"{path}: duplicate {kind} for {field.id}")
        if isinstance(node, ast.Name) and node.id in {"CATALOG", "ISA", "STATE"}:
            raise ValueError(f"{path}:{node.lineno}: Merlin derives {node.id} from the instruction declarations")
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
    for obsolete in ("COMMAND_ALIASES", "CONTROLLERS"):
        if _assignment(tree, obsolete):
            raise ValueError(f"{path}: declare {obsolete} on the ISA catalog")
    for key, owner in (("CONFIG", "config.py"), ("CIRCT", "config.py"), ("PARENT", "sys.py")):
        if _assignment(tree, key) and path.name != owner:
            raise ValueError(f"{path}: declare {key} in {owner}")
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
    }
    if path.name in signatures:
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
        required = len(fn.args.args) - len(fn.args.defaults)
        if (fn.decorator_list or fn.args.posonlyargs or required != len(inputs)
                or [p.arg for p in fn.args.args[:required]] != list(inputs)
                or any(v is None for v in fn.args.kw_defaults)):
            raise ValueError(f"{path}:{fn.lineno}: expected a callable {entry}({', '.join(inputs)})")
    Declarations(path, tree).visit(tree)


def system_inputs(path: Path, source: bytes, standalone: bool) -> tuple[str | None, tuple[str, ...]]:
    """Read inheritance and named component inputs from the same bytes the package loader will execute."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        raise ValueError(f"{path}:{error.lineno}: {error.msg}") from error
    parents = [n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "PARENT" for target in n.targets)]
    parent = None
    if parents:
        value = parents[0].value
        if (not standalone or len(parents) != 1 or len(parents[0].targets) != 1 or not isinstance(value, ast.Constant)
                or not isinstance(value.value, str) or not value.value.isidentifier()):
            raise ValueError(f"{path}: expected one literal PARENT package in a system-only spec")
        parent = value.value
    parameter = "System" if parent else None if standalone else "Design"
    methods = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "systems"]
    if len(methods) != 1:
        raise ValueError(f"{path}: declare one systems function")
    fn = methods[0]
    args = fn.args
    dependencies = tuple(a.arg for a in args.kwonlyargs)
    if (dependencies and not standalone or any(v is not None for v in args.kw_defaults)
            or any(not a.annotation or ast.unparse(a.annotation) != "Design" for a in args.kwonlyargs)
            or len(set(dependencies)) != len(dependencies)
            or any(k in ("parent", "design", parent, path.parent.parent.name) for k in dependencies)):
        raise ValueError(f"{path}: system inputs must be distinct required keyword-only Design parameters")
    if (fn.decorator_list or args.posonlyargs or args.defaults or args.vararg or args.kwarg
            or len(args.args) != int(parameter is not None)
            or any(not a.annotation or ast.unparse(a.annotation) != parameter for a in args.args)
            or not fn.returns or ast.unparse(fn.returns) != "tuple[System, ...]"):
        argument = "parent: System" if parent else "" if standalone else "design: Design"
        raise ValueError(f"{path}: expected def systems({argument}) -> tuple[System, ...]")
    if _assignment(tree, "PARENT") != parents:
        raise ValueError(f"{path}: expected one literal PARENT package in a system-only spec")
    if parameter and args.args[0].arg != ("parent" if parent else "design"):
        raise ValueError(f"{path}:{fn.lineno}: name the systems parameter {'parent' if parent else 'design'}")
    _check_declarations(path, tree)
    _check_view_types(path, tree, "")
    return parent, dependencies


def component_specs(directory: Path) -> list[Path]:
    """Enumerate component packages, including ones that also provide systems."""
    return sorted(p for p in directory.glob("*/spec") if not system_only(p))


def system_only(root: Path) -> bool:
    return {p.name for p in root.iterdir()} - {"__pycache__", ".claude"} == {"sys.py"}


def check_structure(directory: Path | str, sources: Mapping[str, bytes] | None = None) -> str:
    """Lint the exact bytes used by the trusted importer or read them for standalone lint."""
    root = Path(directory)
    entries = {p.name for p in root.iterdir()} - {"__pycache__", ".claude"}
    if "sys.py" in entries:
        path = root / "sys.py"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{path}: expected an ordinary source file")
        standalone = entries == {"sys.py"}
        system_inputs(path, sources["sys.py"] if sources is not None else path.read_bytes(), standalone)
        if standalone:
            return root.parent.name
    unexpected = entries - ENTRY_POINTS.keys() - {"sys.py"}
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
        body = [*views[file].body, *(item for node in views[file].body if isinstance(node, ast.FunctionDef)
                                     and node.name == suffix.lower() for item in node.body)]
        classes = [node.name for node in body if isinstance(node, ast.ClassDef) and node.name.endswith(suffix)]
        if classes != [prefix + suffix]:
            raise ValueError(f"{root / file}: expected one {prefix}{suffix} class")
    config = views["config.py"]
    cls = next(n for n in config.body if isinstance(n, ast.ClassDef) and n.name == prefix + "Config")
    if not any(isinstance(d, ast.Call) and ast.unparse(d.func) == "dataclass"
               and any(k.arg == "frozen" and isinstance(k.value, ast.Constant) and k.value.value is True
                       for k in d.keywords) for d in cls.decorator_list):
        raise ValueError(f"{root / 'config.py'}:{cls.lineno}: expected @dataclass(frozen=True) on {cls.name}")
    values = _assignment(config, "CONFIG")
    selected = values[0].value if len(values) == 1 else None
    export = next(n for n in config.body if isinstance(n, ast.FunctionDef) and n.name == "configuration")
    if (not isinstance(selected, ast.Call) or ast.unparse(selected.func) != cls.name
            or not cls.lineno < selected.lineno < export.lineno):
        raise ValueError(f"{root / 'config.py'}: select CONFIG = {cls.name}(...) before configuration")
    _check_software(root / "sw.py", views["sw.py"], prefix)
    for file, tree in views.items():
        _check_view_types(root / file, tree, prefix)
        _check_declarations(root / file, tree)
    for file, name in (("app.py", "application"), ("nums.py", "numerics")):
        last = views[file].body[-1]
        if not isinstance(last, ast.FunctionDef) or last.name != name:
            raise ValueError(f"{root / file}:{last.lineno}: end the view with {name}()")
    return prefix
