"""Resolve DSL declarations without importing a design or relying on its spelling."""

import ast
from pathlib import Path

# Group public APIs by the question an architect answers in that view. A new
# constructor in a single-view module inherits its owner's rule automatically.
_MODULES = {
    "config.py": (
        "hardware.configuration", "hardware.geometry", "hardware.images", "hardware.profile",
        "hardware.qualification", "hardware.storage", "hardware.windows", "isa.ports",
    ),
    "isa_encoding.py": ("hardware.strips", "isa.fields", "isa.packets", "isa.rocc", "isa.rv32"),
    "isa.py": (
        "isa.blocks", "isa.control", "isa.collective", "isa.lane_memory", "isa.issue", "isa.issue_rules", "isa.operands", "isa.pipeline",
        "isa.transitions", "isa.vector_memory", "isa.vector_ops",
    ),
    "nums.py": (
        "indexed", "numerics.arithmetic", "numerics.blocks", "numerics.declarations",
        "numerics.dot", "numerics.integer", "numerics.quantizer", "numerics.rows", "numerics.scaled",
    ),
    "sw.py": (
        "architecture", "controllers", "dataflow", "hardware.completion", "hardware.divergence",
        "hardware.families", "hardware.ports", "hardware.schedule", "isa.equations", "isa.matrix",
        "isa.registers", "isa.word_stream", "kernels", "programming",
    ),
    "app.py": ("applications", "decoders"),
    "sys.py": ("hardware.components", "hardware.mailbox", "hardware.systems", "hardware.tiles", "isa.tile_words"),
}

# A few modules expose constructors for several views. Qualify them so e.g.
# fields.bits, formulas.bits and applications.Tensor, indexed.Tensor stay distinct.
_SYMBOLS = {
    "config.py": ("hardware.lanes.ScalableVector",),
    "isa_encoding.py": ("isa.microcode.AddressTable",),
    "isa.py": (
        "isa.rocc.family", "isa.rocc.InstructionFamily",
        "isa.rocc.InstructionCatalog", "isa.rv32.InstructionCatalog", "isa.rv32.InstructionFamily",
        "isa.packets.InstructionCatalog", "isa.encoding.Padding",
    ),
    "nums.py": ("numerics.numerical_contract", "kernels.Writeback", "signed", "unsigned", "floating", "scalar"),
    "sw.py": ("hardware.lanes.SIMD", "isa.microcode.AddressProgram", "isa.microcode.Broadcast"),
    "app.py": ("views.Acceptance",),
}
_SHARED = {"isa.operands.Registers", "isa.equations.Equations"}
_MODULE_OWNER = {name: view for view, names in _MODULES.items() for name in names}
_SYMBOL_OWNER = {name: view for view, names in _SYMBOLS.items() for name in names}


def _owner(name: str) -> tuple[str, str] | None:
    """Find the constructor in a dotted path, including named constructors."""
    parts = name.split(".")
    for i, symbol in enumerate(parts):
        module = ".".join(parts[:i])
        key = ".".join(parts[:i + 1])
        if key in _SHARED:
            return None
        if key in _SYMBOL_OWNER:
            return symbol, _SYMBOL_OWNER[key]
        if module in _MODULE_OWNER:
            return symbol, _MODULE_OWNER[module]
    return None


class Declarations(ast.NodeVisitor):
    """Check signatures, constructor calls, class bases and decorators. Type references are free."""

    def __init__(self, path: Path, tree: ast.Module) -> None:
        self.path = path
        self.names: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.Import | ast.ImportFrom):
                self.visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            root = item.name.partition(".")[0]
            self.names[item.asname or root] = item.name if item.asname else root

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for item in node.names:
            if item.name == "*":
                raise ValueError(f"{self.path}:{node.lineno}: import declarations by name")
            self.names[item.asname or item.name] = "." * node.level + f"{node.module}.{item.name}"

    def qualified(self, expr: ast.expr) -> str:
        if isinstance(expr, ast.Name):
            return self.names.get(expr.id, "")
        if isinstance(expr, ast.Subscript):
            return self.qualified(expr.value)
        if isinstance(expr, ast.Attribute):
            return f"{self.qualified(expr.value)}.{expr.attr}"
        return ""

    def _check(self, expr: ast.expr) -> None:
        name = self.qualified(expr)
        if not name.startswith("merlin.contracts."):
            return
        if name.endswith(".assemble"):
            raise ValueError(f"{self.path}:{expr.lineno}: Merlin assembles the six authored files")
        # An inherited system has no local isa_encoding.py for its extension fields.
        if (self.path.name == "sys.py" and "PARENT" in self.names
                and name == "merlin.contracts.isa.fields.bits"):
            return
        result = _owner(name.removeprefix("merlin.contracts."))
        if result and result[1] != self.path.name:
            symbol, view = result
            raise ValueError(f"{self.path}:{expr.lineno}: declare {symbol} in {view}")

    def visit_Call(self, node: ast.Call) -> None:
        self._check(node.func)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.names[target.id] = self.qualified(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        if isinstance(node.target, ast.Name) and node.value:
            self.names[node.target.id] = self.qualified(node.value)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            self._check(base)
        self._scope(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        raise ValueError(f"{self.path}:{node.lineno}: asynchronous declarations are unsupported")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        args = node.args
        params = (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
        if node.returns is None or any(p and p.arg not in ("self", "cls") and p.annotation is None for p in params):
            raise ValueError(f"{self.path}:{node.lineno}: annotate all parameters and the return of {node.name}")
        self._scope(node, params)

    def _scope(self, node: ast.ClassDef | ast.FunctionDef, params: tuple[ast.arg | None, ...] = ()) -> None:
        for decorator in node.decorator_list:
            self._check(decorator)
        outer = self.names
        self.names = outer.copy()
        for param in params:
            if param:
                self.names.pop(param.arg, None)
        self.generic_visit(node)
        self.names = outer
        outer.pop(node.name, None)
