"""Pack the derived cases into one m2m bundle that an OOT grader can compile and run."""

import hashlib
import shutil

import numpy as np

from merlin.infra.processes import run
from merlin.infra.toolchains import ToolNotFound, resolve


def _names(module, count):
    function = next(op for op in module.walk() if op.name == "func.func")
    declared = function.arg_attrs or [None] * count
    return [attrs.data["prov.arg_name"].data if attrs and "prov.arg_name" in attrs.data else f"arg{i}"
            for i, attrs in enumerate(declared)]


def mlir_verifier():
    """``mlir-opt``, or None on a host without it."""
    try:
        return resolve("mlir-opt")
    except ToolNotFound:
        return None


def refused_by_mlir(tool, path):
    """What MLIR's verifier refuses in this file, or None. xDSL's verifier accepts more."""
    checked = run([tool.path, "--allow-unregistered-dialect", path, "-o", "/dev/null"], check=False, timeout=60)
    return f"invalid MLIR: {checked.output.strip().splitlines()[0]}" if checked.returncode else None


def _content(folder):
    """What a case computes: its program without the names of the calls it came from, its inputs and its results."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.normalize.cse import ANCHOR

    module = ir.parse((folder / "program.mlir").read_text())
    for op in module.walk():
        op.attributes = {name: value for name, value in op.attributes.items()
                         if not name.startswith("prov.") or name == ANCHOR}
        if op.name == "func.func":
            op.arg_attrs = op.res_attrs = None
    digest = hashlib.sha256(ir.print_generic(module).encode())
    with np.load(folder / "tensors.npz") as tensors:
        for name in sorted(tensors.files):
            digest.update(f"{name}:{tensors[name].dtype}:{tensors[name].shape}:".encode() + tensors[name].tobytes())
    return digest.hexdigest(), *((folder / name).exists() for name in ("interface.mlir", "math.json"))


def share_programs(root, cases):
    """Keep one directory for the cases that hold the same program and values.

    Different overloads often import to one program. A test of the design's own conditions keeps its directory, as does
    a case with its own device commands. One without a PyTorch program gives way to one that has it.
    """
    kept = {}
    held = [row for row in cases if "directory" in row and "register_probe" not in row]
    for row in sorted(held, key=lambda row: (row["source"] == "emitted", "call" in row)):
        folder = root / row["directory"]
        first = kept.setdefault(_content(folder), row)
        if first is not row:
            shutil.rmtree(folder)
            row.update({key: first[key] for key in ("directory", "mlir_sha256", "artifacts") if key in first})


def write_programs(root, cases):
    """Write ``root/programs`` and give each case the frontend's refusal, or None when the bundle holds it.

    Returns whether ``mlir-opt`` was found, and so verified each program.
    """
    import torch
    from m2m.api import Argument
    from m2m.bundle import write_manifest, write_program
    from m2m.inspect import census
    from m2m.ir.text import parse_module

    from merlin.compiler.frontend.bundle import open_bundle
    from merlin.compiler.frontend.prepare import FrontendRefusal, prepare_program

    out, programs = root / "programs", {}

    def publish():
        write_manifest(out, {"format": "as_authored", "workload": {"name": "derived_operators"}, "bindings": [],
                             "programs": list(programs.values())})

    stored = {row["directory"].rpartition("/")[2].replace("-", "_"): row for row in cases if "directory" in row}
    for name, row in stored.items():
        folder = root / row["directory"]
        text = (folder / "program.mlir").read_text()
        module = parse_module(text)
        with np.load(folder / "tensors.npz") as tensors:
            arguments = [Argument(i, key, "input", None, torch.from_numpy(tensors[f"arg{i}"]))
                         for i, key in enumerate(_names(module, row["arguments"]))]
            outputs = [tensors[f"out{i}"] for i in range(row["outputs"])]
        entry = write_program(out / name, mlir_text=text, arguments=arguments, outputs=outputs)
        programs[name] = {"name": name, "dir": name, "census": census(module), **entry}
        programs[name] |= {mark: row[mark] for mark in ("host_only", "slow") if row.get(mark)}
    verifier = mlir_verifier()
    if not programs:
        return verifier is not None
    publish()
    bundle, refusals = open_bundle(out), {}
    for program in bundle.programs:
        refusal = verifier and refused_by_mlir(verifier, root / stored[program.name]["directory"] / "program.mlir")
        try:
            prepare_program(program, bundle.format)
        except FrontendRefusal as error:
            refusal = refusal or str(error)
        refusals[stored[program.name]["directory"]] = refusal
        if refusal:
            del programs[program.name]
            shutil.rmtree(out / program.name)
    for row in cases:
        if "directory" in row:
            row["frontend_refusal"] = refusals[row["directory"]]
    publish()
    return verifier is not None
