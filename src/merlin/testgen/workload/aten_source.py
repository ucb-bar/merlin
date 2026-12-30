"""Write Python declarations for functional PyTorch test graphs."""

import ast
import inspect
import math
from runpy import run_path


def write_module(model, path, config):
    """Publish a self-contained, parameter-free PyTorch fixture before FX decomposition."""
    cls = type(model)
    if next(model.parameters(), None) is not None or next(model.buffers(), None) is not None:
        raise ValueError("publish stateful layers with their explicit parameter ABI")
    inspect.signature(cls).bind(**config)
    for value in config.values():
        if value is None or type(value) in (bool, int):
            continue
        if type(value) is not float or not math.isfinite(value):
            raise ValueError("fixture arguments must be finite Python scalars or None")
    args = ", ".join(f"{name}={value!r}" for name, value in config.items())
    path.write_text(
        "import torch\n\n\n" + inspect.getsource(cls).rstrip()
        + f"\n\n\nclass Case({cls.__name__}):\n"
        + "    def __init__(self):\n"
        + f"        super().__init__({args})\n"
    )


def write_declaration(export, path, *, required=True):
    """Emit the tensor computation with any lifted weights as explicit arguments."""
    from torch.export.graph_signature import OutputKind, TensorArgument

    module = export.graph_module
    if (any(not isinstance(spec.arg, TensorArgument) for spec in export.graph_signature.input_specs)
            or any(spec.kind != OutputKind.USER_OUTPUT for spec in export.graph_signature.output_specs)
            or any(node.op not in {"placeholder", "call_function", "output"} for node in module.graph.nodes)):
        if required:
            raise ValueError("a Python declaration requires a flat functional tensor graph")
        return False

    code = module.graph.python_code("self")
    tree = ast.parse(code.src)
    forward, = tree.body
    if not isinstance(forward, ast.FunctionDef) or forward.name != "forward":
        raise ValueError("expected one PyTorch forward declaration")
    arguments = {arg.arg for arg in forward.args.args}
    statements = []
    for statement in forward.body:
        # FX clears unused locals after their last use. Python releases them when forward returns.
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant):
            if statement.value.value is None:
                continue
        if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                and ast.unparse(statement.value.func) == "torch.ops.aten._assert_tensor_metadata.default"):
            continue
        statements.append(statement)
    forward.body = statements
    assigned = {node.id for node in ast.walk(forward) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    external = {node.id for node in ast.walk(forward) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    if unknown := external - arguments - assigned - {"torch", "device", "inf", "nan", "NoneType"}:
        if required:
            raise ValueError(f"unsupported globals in PyTorch declaration {path.name}: {sorted(unknown)}")
        return False

    imports = []
    if "device" in external:
        imports.append("from torch import device")
    if "NoneType" in external:
        imports.append("from types import NoneType")
    if any(str(node.target).startswith("quantized_decomposed.") for node in module.graph.nodes):
        imports.append("from torch.ao.quantization.fx import _decomposed  # Registers quantized ATen calls.")
    if any(str(node.target).startswith("m2m_float.") for node in module.graph.nodes):
        imports.append("from m2m.ir import float_storage  # Registers floating code conversions.")
    constants = ", ".join(sorted(external & {"inf", "nan"}))
    if constants:
        imports.append(f"from math import {constants}")
    tree.body = [ast.ClassDef(name="Case", bases=[ast.parse("torch.nn.Module", mode="eval").body],
                              keywords=[], body=[forward], decorator_list=[], type_params=[])]
    path.write_text(
        '"""PyTorch witness generated from the captured graph."""\n\n'
        + "\n".join(["import torch", *imports]) + "\n\n\n" + ast.unparse(tree) + "\n",
        encoding="utf-8",
    )
    return True


def load_declaration(path):
    """Load the editable PyTorch case from a generated repository."""
    return run_path(str(path))["Case"]()
