"""Check authored design conventions without importing the design or executing user code."""

import ast
from collections.abc import Mapping
from functools import lru_cache
from itertools import pairwise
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


REGISTER_SECTIONS = ("storage", "compute", "dataflow")
IO_SECTIONS = ("transfers", "execution", "interface")
SECTIONS = REGISTER_SECTIONS + IO_SECTIONS


def _check_software(path: Path, tree: ast.Module, prefix: str) -> None:
    declarations = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("Software")]
    if len(declarations) != 1 or declarations[0].name != prefix + "Software":
        raise ValueError(f"{path}: expected one {prefix}Software declaration")
    node = declarations[0]
    # A qualified name must resolve to the same public module as a direct import.
    modules = {
        a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
        and not n.level and n.module == "merlin.contracts" for a in n.names if a.name == "architecture"
    }

    def section_type(expr: ast.expr) -> str:
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in modules:
            return expr.attr
        return ast.unparse(expr)

    parent = node.bases[0] if len(node.bases) == 1 else None
    parameters = f"[{prefix}Config, {prefix}ISA]"
    forms = {
        "Architecture": SECTIONS,
        "SystolicArchitecture": ("compute", "dataflow", "execution", "interface"),
        "RegisterArchitecture": REGISTER_SECTIONS,
        "PacketArchitecture": REGISTER_SECTIONS,
        "LaneArchitecture": ("lanes",),
    }
    if (not isinstance(parent, ast.Subscript) or section_type(parent.value) not in forms
            or ast.unparse(parent.slice) != f"({prefix}Config, {prefix}ISA)"):
        raise ValueError(f"{path}: expected {prefix}Software(Architecture{parameters}) or a supported architecture family")
    base = section_type(parent.value)
    sections = forms[base]
    direct = base in ("LaneArchitecture", "RegisterArchitecture")
    imports = {
        a.name for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "merlin.contracts.architecture"
        for a in n.names if not a.asname
    }
    if not isinstance(parent.value, ast.Attribute) and base not in imports:
        raise ValueError(f"{path}: import {base} from merlin.contracts.architecture")
    keys: tuple[str, ...] = ("name", "unresolved", "port") if direct else ("name", "unresolved")
    engine = _assignment(node, "engine")
    if engine:
        value = engine[0].value
        if (direct or not isinstance(value, ast.Constant) or not isinstance(value.value, str)
                or not value.value.isidentifier() or _assignment(node, "dataflow")
                or any(isinstance(m, ast.FunctionDef) and m.name == "dataflow" for m in node.body)):
            raise ValueError(f"{path}:{node.lineno}: use one named engine or a dataflow method")
        keys = (*keys, "engine")
        sections = tuple(name for name in sections if name != "dataflow")
    if base == "SystolicArchitecture":
        keys = (*keys, "scratchpad_format", "accumulator_format", "dma_unordered")
    metadata = [_assignment(node, key) for key in keys]
    if any(len(field) != 1 for field in metadata) or any(
        a[0].lineno >= b[0].lineno for a, b in pairwise(metadata)
    ):
        raise ValueError(f"{path}:{node.lineno}: declare {', '.join(keys)} before the architecture sections")
    if direct:
        port = metadata[-1][0].value
        if ("DirectPort" not in imports or not isinstance(port, ast.Call) or not isinstance(port.func, ast.Name)
                or port.func.id != "DirectPort" or not any(k.arg == "registers" for k in port.keywords)):
            raise ValueError(f"{path}:{node.lineno}: expected port = DirectPort(registers=...)")
    if base != "Architecture":
        for name in SECTIONS:
            if name in sections:
                continue
            if _assignment(node, name) or any(isinstance(m, ast.FunctionDef) and m.name == name for m in node.body):
                raise ValueError(f"{path}:{node.lineno}: {base} supplies {name}")
    for item in ast.walk(tree):
        if isinstance(item, ast.Call):
            constructor = (item.func.attr if isinstance(item.func, ast.Attribute)
                           else item.func.id if isinstance(item.func, ast.Name) else None)
            if constructor in {"build", "record", "traffic", "roles", "SoftwareTarget", "binding", "register_effects"}:
                raise ValueError(f"{path}:{item.lineno}: Merlin assembles catalogs and projects effects")
        if isinstance(item, ast.FunctionDef) and item.name in ("target", "traffic", "apply_profile"):
            raise ValueError(f"{path}: Merlin derives {item.name} from the architecture")
    methods = [m for m in node.body if isinstance(m, ast.FunctionDef)]
    for name in sections:
        matches = [m for m in methods if m.name == name]
        result = "Dataflow" if name == "dataflow" else name.title()
        if (len(matches) != 1 or matches[0].decorator_list or ast.unparse(matches[0].args) != "self"
                or not matches[0].returns or section_type(matches[0].returns) not in
                ((result, "None") if name == "dataflow" else (result,))):
            raise ValueError(f"{path}:{node.lineno}: expected def {name}(self) -> {result}")
    if (tuple(m.name for m in methods[:len(sections)]) != sections
            or methods[0].lineno < metadata[-1][0].lineno):
        raise ValueError(f"{path}:{node.lineno}: declare {', '.join(sections)} in order before helpers")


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
    catalogs = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name.endswith("ISA")]
    if len(catalogs) != 1 or not any(
        isinstance(base, ast.Name) and base.id == "InstructionCatalog" for base in catalogs[0].bases
    ):
        raise ValueError(f"{path}: declare one <Target>ISA(InstructionCatalog)")
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module in {"merlin.contracts.isa.rocc", "merlin.contracts.isa.rv32", "merlin.contracts.isa.packets"}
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
    packet = imports[0].module == "merlin.contracts.isa.packets" and _assignment(catalog, "port")
    if packet:
        port = packet[0].value
        if (len(packet) != 1 or not port or ast.unparse(port) != "encoding.port"
                or len(_assignment(catalog, "pipeline")) != 1 or any(m.name == "__init__" for m in methods)):
            raise ValueError(f"{path}: declare port = encoding.port and one packet pipeline")
    elif decorated or fields_only:
        if any(len(m.args.args) != 2 or m.args.posonlyargs or m.args.kwonlyargs
               or m.args.vararg or m.args.kwarg for m in decorated):
            raise ValueError(f"{path}: each @family needs a registrar and a register layout")
        if any(method.name == "__init__" for method in methods):
            raise ValueError(f"{path}: do not override initialization of decorated families")
    elif not (any(method.name == "__init__" for method in methods) and any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
        and (node.func.attr in ("family", "sequencer") or (
            imports[0].module == "merlin.contracts.isa.rv32" and node.func.attr == "equations" and len(node.args) >= 2
        ))
        for node in ast.walk(catalog)
    )):
        raise ValueError(f"{path}: declare a command family or bind an equation table to its encoding")
    selected = _assignment(catalog, "encoding")
    if selected:
        if len(selected) != 1 or not isinstance(selected[0].value, ast.Name) or selected[0].value.id != encoding:
            raise ValueError(f"{path}: bind encoding = {encoding} on the catalog")
    elif not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == encoding
                 for m in methods if m.name == "__init__" for n in ast.walk(m)):
        raise ValueError(f"{path}: bind encoding = {encoding} or construct it in __init__")
    bindings = _assignment(tree, "CATALOG")
    init = bindings[0].value if len(bindings) == 1 else None
    if (not isinstance(init, ast.Call) or not isinstance(init.func, ast.Name) or init.func.id != catalog.name
            or init.lineno <= catalog.lineno):
        raise ValueError(f"{path}: construct CATALOG = {catalog.name}(...) exactly once")
    exports = _assignment(tree, "ISA")
    call = exports[0].value if len(exports) == 1 else None
    if not call or ast.unparse(call) != "CATALOG.build()" or call.lineno <= init.lineno:
        raise ValueError(f"{path}: export ISA = CATALOG.build() once after constructing CATALOG")
    gaps = _assignment(tree, "UNRESOLVED")
    if len(gaps) != 1 or gaps[0].lineno <= call.lineno:
        raise ValueError(f"{path}: declare UNRESOLVED after the ISA export")
    notes = gaps[0].value
    if not isinstance(notes, ast.Tuple) or any(
        not isinstance(note, ast.Constant) or not isinstance(note.value, str) or not note.value.strip()
        for note in notes.elts
    ):
        raise ValueError(f"{path}:{gaps[0].lineno}: UNRESOLVED must be a tuple of nonempty strings")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node is not call:
            receiver = node.func
            while isinstance(receiver, ast.Attribute):
                receiver = receiver.value
            if isinstance(receiver, ast.Name) and receiver.id == "CATALOG":
                raise ValueError(f"{path}:{node.lineno}: bind effects inside {catalog.name}, not on CATALOG")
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
    if tree.body[-1] is not gaps[0]:
        raise ValueError(f"{path}: end the catalog with UNRESOLVED")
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
    for obsolete in ("COMMAND_ALIASES", "CONTROLLERS"):
        if _assignment(tree, obsolete):
            raise ValueError(f"{path}: declare {obsolete} on the ISA catalog")
    for key, owner in (("CONFIG", "config.py"), ("CIRCT", "config.py"), ("CATALOG", "isa.py"),
                       ("ISA", "isa.py"), ("PARENT", "sys.py")):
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
    Declarations(path).visit(tree)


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
        classes = [node.name for node in views[file].body
                   if isinstance(node, ast.ClassDef) and node.name.endswith(suffix)]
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
