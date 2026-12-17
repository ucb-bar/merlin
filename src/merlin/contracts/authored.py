"""Project trusted SpecIR declarations into Merlin's portable compiler views."""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import RLock
from types import SimpleNamespace

from .io import load_design
from .model import Design, VIEWS


def _from_record(record, hashes):
    return Design(*(record[key] for key in VIEWS), hashes, record.get("config"))


def bundled_gemmini(directory):
    """Only the package shipped with this checkout may run through the default loader."""
    root = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    return Path(directory).resolve() == root and root.is_dir()


_gemmini_import = RLock()


def _load_gemmini(root):
    """Assemble trusted standalone Gemmini sources and record what was read."""
    root = Path(root).resolve()
    forms = ("__init__", "config", "isa_encoding", "isa", "nums", "sw", "app")
    paths = [root / (form + ".py") for form in forms]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError(f"{root}: expected standalone Gemmini source files")
    sources = {path.name: path.read_bytes() for path in paths}
    name = "_merlin_gemmini"
    with _gemmini_import:
        loaded = {}
        try:
            for form, path in zip(forms, paths):
                qualified = name if form == "__init__" else f"{name}.{form}"
                spec = importlib.util.spec_from_file_location(qualified, path)
                module = importlib.util.module_from_spec(spec)
                loaded[qualified] = sys.modules[qualified] = module
                if qualified != name:
                    setattr(loaded[name], form, module)
                exec(compile(sources[path.name], str(path), "exec", dont_inherit=True), module.__dict__)
            record = loaded[name].build()
        finally:
            for qualified in loaded:
                del sys.modules[qualified]
    return _from_record(record, {key: hashlib.sha256(value).hexdigest() for key, value in sources.items()})


def load_for_generation(directory, specir_source=None, *, mx_vpu_profile=None):
    """Load Gemmini or portable views directly. An explicit source enables SpecIR."""
    if mx_vpu_profile is not None and (specir_source is None or bundled_gemmini(directory)):
        raise ValueError("an MX VPU profile requires the authored MX design and an explicit SpecIR source")
    if specir_source is None or bundled_gemmini(directory):
        return load_design(directory)
    source = Path(specir_source).resolve()
    if not (source / "src/spec/__init__.py").is_file() or not (source / "lib").is_dir():
        raise ValueError("select a SpecIR checkout with src/spec and lib")
    root = Path(directory).resolve()
    pythonpath = os.pathsep.join(map(str, (Path(__file__).resolve().parents[2], source / "src", source)))
    process = subprocess.run(
        [sys.executable, "-B", "-P", "-c",
         "from merlin.contracts.authored import main; main()", str(root),
         *([str(Path(mx_vpu_profile).resolve())] if mx_vpu_profile is not None else [])], cwd=source,
        env={**os.environ, "PYTHONPATH": pythonpath}, capture_output=True, text=True, check=False,
    )
    if process.returncode:
        raise ValueError(process.stderr.strip() or "SpecIR import failed")
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("SpecIR import did not produce a design record") from exc
    return _from_record(result["design"], result["source_hashes"])


def load_package(root):
    """Import the selected package in the trusted SpecIR process."""
    package = importlib.util.spec_from_file_location("_merlin_specir", root / "__init__.py")
    if package is None or package.loader is None:
        raise ValueError(f"{root}: authored SpecIR package is missing")
    module = importlib.util.module_from_spec(package)
    sys.modules[package.name] = module
    package.loader.exec_module(module)
    return module


def instruction_records(catalog):
    """Serialize the public part of a SpecIR catalog in first-match order."""
    try:
        from spec.dsl.intent.operands import payload_record
    except ModuleNotFoundError:
        from spec.compiler_contract import payload_record

    rows, omitted = [], []
    for priority, instruction in enumerate(catalog.instructions):
        row = {**instruction.word_layout(), "priority": priority}
        if instruction.effect:
            row["effect"] = instruction.effect
        if instruction.register_operands:
            row["register_operands"] = [
                {"field": op.name, "register_file": op.register_file or op.unit,
                 "offset": op.offset, "width": op.width, "access": op.access,
                 "span": op.span, "hardwired_zero": op.hardwired_zero, "wait_for_readers": True,
                 **({"enable": {"field": op.enable.name, "offset": op.enable.offset}} if op.enable else {})}
                for op in instruction.register_operands
            ]
        if instruction.payloads:
            row["payloads"] = []
            for form in instruction.payloads:
                payload = payload_record(form)
                for field in ("equations", "loop_storage"):
                    if field in payload:
                        omitted.append(f"{instruction.name}.{form.name}.{field}")
                        del payload[field]
                row["payloads"].append(payload)
        rows.append(row)
    return json.loads(json.dumps(rows)), omitted


def _export_record(root, mx_vpu_profile=None):
    # The worker imports only explicitly selected authored files. A flat public
    # snapshot passed to the ordinary reader never reaches this entry point.
    public = load_design(root / "public")
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*.py")}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())}
    if any(hashes.get(f"public/{name}") != value for name, value in public.source_hashes.items()):
        raise ValueError("public compiler views changed during export")
    package = load_package(root)
    target = public.name
    if target not in ("atlas", "mx_gemmini"):
        raise ValueError(f"{target}: no Merlin binding for this authored design")
    if mx_vpu_profile is not None and target != "mx_gemmini":
        raise ValueError("an MX VPU profile requires the authored MX design")
    binding = importlib.import_module(f"merlin.contracts.specir.{target}")
    source = SimpleNamespace(**{
        name: importlib.import_module(f"{package.__name__}.{name}")
        for name in (*VIEWS, "config")
    })
    record = public.record()
    catalog = binding.bind_profile(record, source)
    authored, _ = instruction_records(catalog)
    previous = {row["id"]: row for row in record["isa"]["instructions"]}
    for row in authored:
        # Compiler restrictions follow mnemonics within this target, independent
        # of their encoding and decoder position.
        policy = previous.get(row["id"], {}).get("compiler_use")
        if policy is not None:
            row["compiler_use"] = policy
    if bind_isa := getattr(binding, "bind_isa", None):
        bind_isa(authored, previous)
    record["isa"]["instructions"] = authored
    if mx_vpu_profile is not None:
        profile = mx_vpu_profile.read_bytes()
        binding.bind_scalar_vpu(record, source, json.loads(profile))
        hashes["vpu-profile.json"] = hashlib.sha256(profile).hexdigest()
    design = _from_record(record, hashes)
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name] for name, path in files.items()):
        raise ValueError("authored sources changed during export")
    binding_path = Path(binding.__file__)
    hashes[f"merlin/contracts/specir/{binding_path.name}"] = hashlib.sha256(binding_path.read_bytes()).hexdigest()
    return {"design": design.record(), "source_hashes": hashes}


def check_selected(configuration, **facts):
    """Check authored geometry against the platform data selected by Merlin."""
    for name, value in facts.items():
        actual = configuration["constants"].get(name)
        if actual != value:
            raise ValueError(f"{name}: authored value {value!r} differs from selected platform value {actual!r}")


def scalar_equation(name, body):
    """Lower a pure integer return, including SpecIR's declared signed narrowing."""
    from spec import s

    from .numerics.arithmetic import scalar

    types = dict(body.annotations)
    tree = body.tree
    statements = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    args = tree.args
    if (body.role != "combinational" or len(statements) != 1 or not isinstance(statements[0], ast.Return)
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults):
        raise ValueError(f"{name}: expected one authored scalar return")
    expr = statements[0].value
    refs = dict(body.references)
    result = types["return"]
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and refs.get(expr.func.id) is s:
        if len(expr.args) != 2 or expr.keywords:
            raise ValueError(f"{name}: expected a width and value for signed narrowing")
        width, value = expr.args
        size = refs.get(width.id) if isinstance(width, ast.Name) else ast.literal_eval(width)
        if size != result.bits or result.name != "sint":
            raise ValueError(f"{name}: authored narrowing differs from the result type")
        expr = value
    if any(dtype.name not in ("sint", "uint") or dtype.shape or dtype.fields for dtype in types.values()):
        raise ValueError(f"{name}: expected scalar integer types")
    ports = [[arg.arg, types[arg.arg].bits, types[arg.arg].name == "sint"] for arg in args.args]
    constants = {key: value for key, value in refs.items() if type(value) is int}
    return scalar(name, ports, [result.bits, result.name == "sint"], ast.unparse(expr), constants)


def matrix_case(application, kernel, name, *, operand, result, generate_inputs=False):
    """Bind a reference case to the authored tensor equation and seed."""
    from spec.dsl.intent.workloads import Matmul, TensorInput

    op = kernel.output
    if not isinstance(op, Matmul) or not isinstance(op.left, TensorInput):
        raise ValueError(f"{name}: expected a matrix product of two input tensors")
    m, k = op.left.shape
    rhs_k, n = op.right.shape
    if (op.transpose_right or rhs_k != k or op.left.dtype != operand
            or op.right.dtype != operand or op.dtype != result):
        raise ValueError(f"{name}: authored matrix signature differs from the selected mapping")
    case = next(case for case in application["matmuls"] if case["name"] == name)
    case.update(m=m, n=n, k=k, seed=kernel.generator.seed)
    if generate_inputs:
        application.setdefault("reference_kernels", {})[name] = {
            "algorithm": kernel.generator.algorithm,
            "inputs": [op.left.name, op.right.name],
        }


def main():
    try:
        print(json.dumps(_export_record(Path(sys.argv[1]), *(Path(arg) for arg in sys.argv[2:])), allow_nan=False))
    except (OSError, ImportError, ValueError, TypeError) as exc:
        sys.exit(f"SpecIR export: {exc}")


if __name__ == "__main__":
    main()
