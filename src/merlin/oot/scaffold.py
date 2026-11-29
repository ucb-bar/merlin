"""Create a new ``merlin.oot.v1`` repository for a target, in either flavor.

The scaffold fixes the structure and the compiler driver; it contains no
lowering. Every dialect level is declared but has no ops, and every conversion
fails with "not implemented", so ``merlin oot check`` and ``merlin oot probe``
fail until the author writes a real compiler. Nothing is target-specific beyond
the names given here.

    merlin oot new --target gemmini --flavor xdsl --levels tile,isa out/oot/gemmini-mlir
"""

from __future__ import annotations

import json
from pathlib import Path

from merlin.oot.manifest import FLAVORS, INPUT, MANIFEST, OUTPUT, SCHEMA, load, parse


def _camel(*words: str) -> str:
    return "".join(part.capitalize() for w in words for part in w.split("_"))


def manifest_for(
    target: str, flavor: str, levels: list[str], *, base: dict | None = None, unit: str | None = None
) -> dict:
    chain = [INPUT, *levels, OUTPUT]
    names = {level: f"{target}_{level}" for level in levels}
    conversions = []
    for a, b in zip(chain, chain[1:], strict=False):
        verb = "convert" if a == INPUT or b == OUTPUT else "lower"
        src = "input" if a == INPUT else names[a].replace("_", "-")
        dst = "llvm" if b == OUTPUT else names[b].replace("_", "-")
        conversions.append({"from": a, "to": b, "path": f"conversion/{a}_to_{b}", "pass": f"{verb}-{src}-to-{dst}"})
    if flavor == "xdsl":
        compiler = {"build": [], "compile": ["{python}", "tools/compile.py", "{input}", "--out", "{out}"]}
    else:
        compiler = {
            "build": ["sh", "-c", "cmake -G Ninja -S . -B build -DMLIR_DIR=$MLIR_DIR && cmake --build build"],
            "compile": ["{python}", "tools/compile.py", "{input}", "--out", "{out}"],
        }
    raw = {
        "schema": SCHEMA,
        "target": target,
        "kind": "compiler",
        "flavor": flavor,
        "input": "merlin.prepared.v1",
        "dialects": [
            {
                "level": level,
                "name": names[level],
                "path": f"dialect/{level}",
                "summary": "TODO: what this level models",
            }
            for level in levels
        ],
        "conversions": conversions,
        "global_opt": {"pipeline": "global-opt/pipeline.json"},
        "compiler": compiler,
    }
    if base is not None:
        unit = unit or f"{target}_unit"
        raw["accepts"] = ["matmul", "matmul_bias"]  # the base must handle what the extension leaves
        raw["extends"] = base
        raw["units"] = [{"name": unit, "summary": "TODO: the hardware unit this SoC adds"}]
        raw["operations"] = [
            {"name": f"{target}.matmul_i8", "action": "add", "unit": unit,
             "summary": "int8 x int8 -> i32 matrix products, claimed for the unit; everything else stays with the base"}
        ]  # fmt: skip
    return raw


def create(
    dest: Path,
    *,
    target: str,
    flavor: str,
    levels: list[str],
    base: Path | None = None,
    base_commit: str | None = None,
    unit: str | None = None,
    design: Path | None = None,
) -> list[Path]:
    """Write a new repository at ``dest`` (which must not exist). Returns the files written.

    With ``base``, the new repository extends that repository: the base is copied to
    ``base/<base target>-mlir/`` and pinned by commit (its git HEAD, or ``base_commit``)
    and content digest, and the manifest declares one unit and one claimed operation.
    """
    if flavor not in FLAVORS:
        raise ValueError(f"flavor {flavor!r} is not one of {FLAVORS}")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    generated = {}
    if design is not None:
        from merlin.contracts import load_design
        from merlin.contracts.machine import machine_files

        spec = load_design(design)
        if spec.name != target or flavor != "xdsl" or "isa" not in levels:
            raise ValueError("the design needs a matching target and an xDSL isa level")
        generated = machine_files(spec)
        generated["dialect/isa/__init__.py"] = f"from .machine import Machine as {_camel(target, 'isa')}\n"
    base_manifest = None
    pin = None
    if base is not None:
        base_manifest = load(base)
        if base_manifest.flavor != flavor:
            raise ValueError(f"the base is a {base_manifest.flavor} repository; an extension must use the same flavor")
        pin = vendor(base, dest, commit=base_commit)
    raw = manifest_for(target, flavor, levels, base=pin, unit=unit)
    manifest = parse(raw)  # the scaffold's own manifest must be valid
    files: dict[str, str] = {
        MANIFEST: json.dumps(raw, indent=2) + "\n",
        "README.md": _readme(raw),
        ".gitignore": "build/\nout/\n__pycache__/\n*.egg-info/\n",
        "global-opt/pipeline.json": json.dumps({"schema": "merlin.oot.pipeline.v1", "passes": []}, indent=2) + "\n",
        "global-opt/fusion/README.md": FUSION,
        "global-opt/passes/README.md": PASSES,
        "global-opt/heuristics/README.md": HEURISTICS,
        "global-opt/quantization/README.md": QUANTIZATION,
        "experiment/README.md": EXPERIMENT,
        "tests/README.md": TESTS,
    }
    files.update(_xdsl(target, manifest) if flavor == "xdsl" else _cpp(target, manifest, base_manifest, pin))
    if generated:
        files["pyproject.toml"] += (
            f'\n[tool.setuptools.package-data]\n"{target}_mlir.dialect.isa" = ["machine.json"]\n'
        )
    files.update(generated)
    written = []
    for rel, text in files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(path)
    return written


def vendor(base: Path, dest: Path, *, commit: str | None = None) -> dict:
    """Copy ``base`` to ``dest/base/<target>-mlir`` and return the ``extends`` pin for it."""
    import shutil
    import subprocess

    from merlin.oot.composition import base_digest

    target = load(base).target
    path = f"base/{target}-mlir"
    if commit is None and (base / ".git").exists():
        proc = subprocess.run(["git", "-C", str(base), "rev-parse", "HEAD"], capture_output=True, text=True)
        commit = proc.stdout.strip() or None
    if commit is None:
        raise ValueError(f"cannot pin {base}: it is not a git checkout; pass the commit it was taken from")
    repo = None
    if (base / ".git").exists():
        proc = subprocess.run(["git", "-C", str(base), "remote", "get-url", "origin"], capture_output=True, text=True)
        repo = proc.stdout.strip() or None
    copy = dest / path
    shutil.copytree(base, copy, ignore=shutil.ignore_patterns(".git", "build", "out", "__pycache__"))
    (copy / "SOURCE.json").write_text(json.dumps({"commit": commit, "repo": repo or str(base)}, indent=2) + "\n")
    return {
        "target": target,
        "path": path,
        "commit": commit,
        "tree_sha256": base_digest(copy),
        "repo": repo or str(base),
    }


# ---- shared text ------------------------------------------------------------------------------

FUSION = """# Fusion

Hooks that decide which operations are fused before lowering into the dialects:
legality (what may be fused), the hook the driver calls, and the record of why a
fusion was taken or refused. Nothing here may depend on a model, case or test name.
"""
PASSES = """# Global optimization passes

Passes that run on the whole program above the dialect levels (on Merlin's input
form), listed in order in `../pipeline.json`. Each entry names a pass the driver
runs before the first conversion.
"""
HEURISTICS = """# Heuristics

Cost models and selection rules (tile sizes, loop orders, placement) and the
facts they come from (design description, RTL facts, measurements). Each rule
states its inputs; none may select behavior by model or case name.
"""
QUANTIZATION = """# Quantization

## Source
Which inputs were quantized and how: the model2MLIR bundle, its `recipe.json`
(path and sha256), and the torchao version recorded in the bundle.

## Scheme
Activations and weights: dtype, granularity (tensor / channel / block), symmetric
or not, observer, value range, calibration samples, bias handling.

## How this compiler consumes it
Where scales and zero points are read, where requantization happens, its rounding
and saturation, and which combinations the compiler refuses.

## Limits
Schemes this compiler does not support yet.
"""
EXPERIMENT = """# Experiment records

Merlin writes this directory for every version of the compiler: `REPORT.md` (what
happened) and `reproduce.json` (every input needed to repeat the run: repository
commits, task, grader, level and tools, model, effort, budget). Do not edit it.
"""
TESTS = """# Tests

One test per dialect level (ops parse, verify and print) and per conversion
(input in, expected IR out), plus end-to-end compiles of whole programs.
"""


def _readme(raw: dict) -> str:
    levels = "\n".join(f"| `{d['level']}` | `{d['name']}` | {d['summary']} |" for d in raw["dialects"])
    chain = " -> ".join([INPUT, *(d["level"] for d in raw["dialects"]), OUTPUT])
    return f"""# {raw["target"]}-mlir

A Merlin out-of-tree compiler for {raw["target"]} ({raw["flavor"]} flavor, `merlin.oot.v1`).

## Dialect levels

| level | dialect | models |
| --- | --- | --- |
{levels}

## Conversion chain

`{chain}`; each step lives in `conversion/<from>_to_<to>/`.

## Global optimization

`global-opt/`: the pipeline (`pipeline.json`), fusion, passes, heuristics, and quantization.

## Build and compile

See `merlin-oot.json` (`compiler.build`, `compiler.compile`).
"""


# ---- xdsl -------------------------------------------------------------------------------------

REPO_HELPER = '''"""Make a repository importable as ``<target>_mlir`` without installing it.

``dialect/``, ``conversion/`` and ``global-opt/`` become ``<target>_mlir.dialect``,
``.conversion`` and ``.global_opt``, the same names ``pyproject.toml`` installs. A
composed repository installs its base the same way, under the base's own name.
"""

import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(root=ROOT, target=None):
    import json

    root = Path(root)
    target = target or json.loads((root / "merlin-oot.json").read_text())["target"]
    package = f"{{target}}_mlir"
    if package in sys.modules:
        return package
    top = types.ModuleType(package)
    top.__path__ = []
    sys.modules[package] = top
    for name, directory in (("dialect", "dialect"), ("conversion", "conversion"), ("global_opt", "global-opt")):
        module = types.ModuleType(f"{{package}}.{{name}}")
        module.__path__ = [str(root / directory)]
        sys.modules[module.__name__] = module
        setattr(top, name, module)
    return package
'''

XDSL_DRIVER = '''"""The compiler driver Merlin runs: ``compile.py INPUT --out DIR``.

It runs, in order: this repository's global pipeline (global-opt/pipeline.json),
its conversions down to its last dialect level, then, when it extends a base, the
base's own pipeline and whole chain on whatever is left, and finally this
repository's last conversion to LLVM. The IR after every step goes to ``DIR/ir/``
and the record of what ran to ``DIR/compile.json``. A conversion module exposes
``convert(text: str) -> str``; a global pass module exposes ``run(text: str) -> str``.

When the last conversion also exposes ``emit(text: str, out: Path) -> str | None``,
its code generation, the driver calls it on the final IR and records the file it
wrote in ``out`` as the ``artifact`` (a RISC-V object or assembly defining ``forward``
with the ``merlin.c.v1`` C signature), which ``merlin oot run`` links and executes.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _repo  # noqa: E402


def plan(root: Path) -> list:
    """(kind, package, entry) in run order, across this repository and its bases."""
    manifest = json.loads((root / "merlin-oot.json").read_text())
    package = _repo.install(root, manifest["target"])
    pipeline = json.loads((root / manifest["global_opt"]["pipeline"]).read_text())
    passes = [("pass", package, entry) for entry in pipeline["passes"]]
    conversions = [("conversion", package, entry) for entry in manifest["conversions"]]
    base = manifest.get("extends")
    if not base:
        return passes + conversions
    return passes + conversions[:-1] + plan(root / base["path"]) + conversions[-1:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    steps = plan(_repo.ROOT)
    text = args.input.read_text()
    (args.out / "ir").mkdir(parents=True, exist_ok=True)
    passes, stages = [], []
    for index, (kind, package, entry) in enumerate(steps, start=1):
        if kind == "pass":
            text = importlib.import_module(f"{package}.global_opt.passes.{entry['module']}").run(text)
            passes.append(entry["name"])
            continue
        module = importlib.import_module(f"{package}.conversion.{Path(entry['path']).name}")
        text = module.convert(text)
        passes.append(entry["pass"])
        ir = f"ir/{index}-{entry['to']}.mlir"
        (args.out / ir).write_text(text)
        if entry["to"] != "llvm" or index == len(steps):  # one llvm stage: the final one
            stages.append({"level": entry["to"], "ir": ir})
    record = {"schema": "merlin.oot.compile.v1", "stages": stages, "passes": passes}
    emit = getattr(module, "emit", None)  # the last step is always this repository's conversion to LLVM
    artifact = emit(text, args.out) if emit is not None else None
    if artifact:
        record["artifact"], record["abi"] = artifact, "merlin.c.v1"
    (args.out / "compile.json").write_text(json.dumps(record, indent=2) + "\\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

# Code generation from the LLVM dialect, shared by both flavors: the final IR becomes forward.o.
EMIT = '''
def emit(text: str, out: Path) -> str:
    """The final LLVM-dialect IR as a RISC-V object, ``forward.o`` in ``out``; returns its name.

    ``merlin oot run`` links it into a harness that calls ``forward`` with the
    ``merlin.c.v1`` C signature: one pointer per argument, then one per result, each a
    row-major array (MLIR's bare-pointer memref calling convention gives exactly that).
    Uses ``mlir-translate`` and ``llc`` from ``$LLVM_BIN`` or ``PATH``.
    """
    import os
    import shutil
    import subprocess

    tools = {}
    for name in ("mlir-translate", "llc"):
        tools[name] = shutil.which(name, path=os.environ.get("LLVM_BIN")) or shutil.which(name)
        if tools[name] is None:
            raise SystemExit(f"{name} not found: set LLVM_BIN or put the LLVM toolchain on PATH")
    ll, obj = out / "forward.ll", out / "forward.o"
    subprocess.run([tools["mlir-translate"], "--mlir-to-llvmir", "-o", str(ll)], input=text, text=True, check=True)
    subprocess.run([tools["llc"], "-O2", "-mtriple=riscv64-unknown-elf", "-mattr=+m,+a,+f,+d,+c",
                    "-target-abi=lp64d", "-code-model=medium", "-filetype=obj", str(ll), "-o", str(obj)], check=True)
    return obj.name
'''
CODEGEN = """ ``emit`` then generates the code Merlin
links and executes from the final IR; replace it if the target needs its own code generation."""


def _xdsl(target: str, manifest) -> dict[str, str]:
    pkg = f"{target}_mlir"
    files = {
        "tools/_repo.py": REPO_HELPER.format(pkg=pkg),
        "tools/compile.py": XDSL_DRIVER,
        "global-opt/__init__.py": '"""Global optimization above the dialect levels."""\n',
        "global-opt/passes/__init__.py": '"""Global passes; each module exposes run(text: str) -> str."""\n',
        "dialect/__init__.py": '"""Dialect levels, from the input side down to the machine."""\n',
        "conversion/__init__.py": '"""One module per step of the conversion chain."""\n',
        "pyproject.toml": _pyproject(target, manifest),
        "tools/package/__init__.py": f'"""The installed root package of {target}-mlir."""\n',
    }
    for d in manifest.dialects:
        cls = _camel(d.name)
        files[f"{d.path}/__init__.py"] = f'''"""The `{d.name}` dialect: level `{d.level}`.

Declare this level's operations with xDSL IRDL (`@irdl_op_definition`) and add
them to the dialect below. Ops of this level print as `{d.name}.<op>`.
"""

from xdsl.ir import Dialect

{cls} = Dialect("{d.name}", [], [])
'''
    for c in manifest.conversions:
        last = c.target == OUTPUT  # the step to LLVM also generates the code Merlin executes
        files[f"{c.path}/__init__.py"] = f'''"""Conversion `{c.pass_name}`: {c.source} -> {c.target}.

Parse the incoming IR, rewrite it into the `{c.target}` level, and print it.{CODEGEN if last else ""}
"""
{chr(10) + "from pathlib import Path" + chr(10) if last else ""}
PASS = "{c.pass_name}"


def convert(text: str) -> str:
    raise NotImplementedError("{c.pass_name} is not implemented yet")
''' + ("\n" + EMIT if last else "")
    return files


def _pyproject(target: str, manifest) -> str:
    pkg = f"{target}_mlir"
    dirs = {pkg: "tools/package", f"{pkg}.dialect": "dialect", f"{pkg}.conversion": "conversion",
            f"{pkg}.global_opt": "global-opt"}  # fmt: skip
    for d in manifest.dialects:
        dirs[f"{pkg}.dialect.{d.level}"] = d.path
    for c in manifest.conversions:
        dirs[f"{pkg}.conversion.{Path(c.path).name}"] = c.path
    dirs[f"{pkg}.global_opt.passes"] = "global-opt/passes"
    mapping = "\n".join(f'"{k}" = "{v}"' for k, v in dirs.items())
    return f"""[project]
name = "{target}-mlir"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["xdsl"]

[tool.setuptools]
packages = [{", ".join(f'"{k}"' for k in dirs)}]

[tool.setuptools.package-dir]
{mapping}
"""


# ---- cpp --------------------------------------------------------------------------------------


def _cpp(target: str, manifest, base=None, pin=None) -> dict[str, str]:
    T = _camel(target)
    files: dict[str, str] = {}
    subdirs = [d.path for d in manifest.dialects] + [c.path for c in manifest.conversions] + [f"tools/{target}-opt"]
    base_cmake = ""
    if base is not None:
        # The base builds as part of this project; its dialects and passes are linked into <target>-opt.
        b = pin["path"]
        base_cmake = (
            f"add_subdirectory({b} EXCLUDE_FROM_ALL)\n"
            f"include_directories(${{PROJECT_SOURCE_DIR}}/{b} ${{PROJECT_BINARY_DIR}}/{b})\n"
        )
    files["CMakeLists.txt"] = (
        f"""cmake_minimum_required(VERSION 3.20)
project({target}-mlir LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${{MLIR_CMAKE_DIR}}" "${{LLVM_CMAKE_DIR}}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
include_directories(${{LLVM_INCLUDE_DIRS}} ${{MLIR_INCLUDE_DIRS}} ${{PROJECT_SOURCE_DIR}} ${{PROJECT_BINARY_DIR}})
add_definitions(${{LLVM_DEFINITIONS}})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${{PROJECT_BINARY_DIR}}/bin)

"""
        + base_cmake
        + "".join(f"add_subdirectory({s})\n" for s in subdirs)
    )
    libs = []
    for d in manifest.dialects:
        cls = _camel(d.name)
        ns = f"::{target}::{d.level}"
        files[f"{d.path}/{cls}Dialect.td"] = f"""#ifndef {cls.upper()}_DIALECT_TD
#define {cls.upper()}_DIALECT_TD

include "mlir/IR/OpBase.td"

def {cls}_Dialect : Dialect {{
  let name = "{d.name}";
  let cppNamespace = "{ns}";
  let summary = "{target} level `{d.level}`";
}}

class {cls}_Op<string mnemonic, list<Trait> traits = []> : Op<{cls}_Dialect, mnemonic, traits>;

#endif
"""
        files[f"{d.path}/{cls}Ops.td"] = f"""#ifndef {cls.upper()}_OPS_TD
#define {cls.upper()}_OPS_TD

include "{d.path}/{cls}Dialect.td"

// Declare this level's operations here, for example:
//   def {cls}_ExampleOp : {cls}_Op<"example"> {{ let arguments = (ins ...); let results = (outs ...); }}

#endif
"""
        inc = f"{d.path}/{cls}"
        files[f"{d.path}/{cls}Dialect.h"] = f"""#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "{inc}Dialect.h.inc"
#define GET_OP_CLASSES
#include "{inc}Ops.h.inc"
"""
        files[f"{d.path}/{cls}Dialect.cpp"] = f"""#include "{inc}Dialect.h"

using namespace mlir;

#include "{inc}Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "{inc}Ops.cpp.inc"

void {ns}::{cls}Dialect::initialize() {{
  addOperations<
#define GET_OP_LIST
#include "{inc}Ops.cpp.inc"
      >();
}}
"""
        files[f"{d.path}/CMakeLists.txt"] = f"""set(LLVM_TARGET_DEFINITIONS {cls}Ops.td)
mlir_tablegen({cls}Ops.h.inc -gen-op-decls)
mlir_tablegen({cls}Ops.cpp.inc -gen-op-defs)
mlir_tablegen({cls}Dialect.h.inc -gen-dialect-decls -dialect={d.name})
mlir_tablegen({cls}Dialect.cpp.inc -gen-dialect-defs -dialect={d.name})
add_public_tablegen_target({cls}IncGen)

add_mlir_dialect_library(MLIR{cls} {cls}Dialect.cpp DEPENDS {cls}IncGen LINK_LIBS PUBLIC MLIRIR MLIRBytecodeOpInterface)
"""
        libs.append(f"MLIR{cls}")
    names = {d.level: d for d in manifest.dialects}
    registrations = []
    for c in manifest.conversions:
        stem = _camel(c.source, "to", c.target)
        produced = names.get(c.target)
        include = (
            f'#include "{produced.path}/{_camel(produced.name)}Dialect.h"\n'
            if produced
            else '#include "mlir/Dialect/LLVMIR/LLVMDialect.h"\n'
        )
        dialect = (
            f"::{target}::{produced.level}::{_camel(produced.name)}Dialect" if produced else "mlir::LLVM::LLVMDialect"
        )
        files[f"{c.path}/{stem}.cpp"] = f"""// Conversion `{c.pass_name}`: {c.source} -> {c.target}.
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
{include}
namespace {{
struct {stem}Pass : public mlir::PassWrapper<{stem}Pass, mlir::OperationPass<mlir::ModuleOp>> {{
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID({stem}Pass)
  llvm::StringRef getArgument() const final {{ return "{c.pass_name}"; }}
  llvm::StringRef getDescription() const final {{ return "{c.source} -> {c.target}"; }}
  void getDependentDialects(mlir::DialectRegistry &registry) const override {{ registry.insert<{dialect}>(); }}
  void runOnOperation() override {{
    getOperation().emitError("{c.pass_name} is not implemented yet");
    signalPassFailure();
  }}
}};
}} // namespace

namespace {target} {{
void register{stem}Pass() {{ mlir::PassRegistration<{stem}Pass>(); }}
}} // namespace {target}
"""
        extra = "MLIRLLVMDialect" if not produced else f"MLIR{_camel(produced.name)}"
        files[f"{c.path}/CMakeLists.txt"] = (
            f"add_mlir_library({T}{stem} {stem}.cpp LINK_LIBS PUBLIC MLIRIR MLIRPass {extra})\n"
        )
        libs.append(f"{T}{stem}")
        registrations.append(stem)
    includes = "".join(f'#include "{d.path}/{_camel(d.name)}Dialect.h"\n' for d in manifest.dialects)
    dialects = ", ".join(f"::{target}::{d.level}::{_camel(d.name)}Dialect" for d in manifest.dialects)
    base_decls = base_calls = ""
    own_calls = "".join(f"  {target}::register{st}Pass();\n" for st in registrations)
    if base is not None:
        bt = base.target
        stems = [_camel(c.source, "to", c.target) for c in base.conversions]
        includes += "".join(f'#include "{d.path}/{_camel(d.name)}Dialect.h"\n' for d in base.dialects)
        dialects += "".join(f", ::{bt}::{d.level}::{_camel(d.name)}Dialect" for d in base.dialects)
        libs += [f"MLIR{_camel(d.name)}" for d in base.dialects] + [f"{_camel(bt)}{stem}" for stem in stems]
        base_decls = f"namespace {bt} {{\n" + "".join(f"void register{st}Pass();\n" for st in stems) + "}\n"
        base_calls = "".join(f"  {bt}::register{st}Pass();\n" for st in stems)
    files[f"tools/{target}-opt/{target}-opt.cpp"] = f"""// {target}-opt: parse, verify and run this repository's passes.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
{includes}
namespace {target} {{
{"".join(f"void register{s}Pass();" + chr(10) for s in registrations)}}}
{base_decls}
int main(int argc, char **argv) {{
{own_calls}{base_calls}  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::LLVM::LLVMDialect,
                  mlir::linalg::LinalgDialect, mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                  mlir::tensor::TensorDialect, {dialects}>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "{target} optimizer\\n", registry));
}}
"""
    files[f"tools/{target}-opt/CMakeLists.txt"] = f"""add_llvm_executable({target}-opt {target}-opt.cpp)
target_link_libraries({target}-opt PRIVATE MLIROptLib MLIRArithDialect MLIRFuncDialect MLIRLLVMDialect
  MLIRLinalgDialect MLIRMemRefDialect MLIRSCFDialect MLIRTensorDialect {" ".join(libs)})
"""
    files["tools/compile.py"] = CPP_DRIVER.format(target=target, emit=EMIT)
    return files


CPP_DRIVER = '''"""The compiler driver Merlin runs: ``compile.py INPUT --out DIR``.

It runs ``build/bin/{target}-opt`` once per step, in order: this repository's global
pipeline (pass names known to {target}-opt), its conversions down to its last
dialect level, then, when it extends a base, the base's pipeline and whole chain
(its passes are linked into {target}-opt), and finally this repository's last
conversion to LLVM. The IR after every step goes to ``DIR/ir/`` and the record of
what ran to ``DIR/compile.json``. Code generation (``emit``) turns the final IR into
``DIR/forward.o``, recorded as the ``artifact`` that ``merlin oot run`` executes.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / "build" / "bin" / "{target}-opt"


def plan(root: Path) -> list:
    manifest = json.loads((root / "merlin-oot.json").read_text())
    pipeline = json.loads((root / manifest["global_opt"]["pipeline"]).read_text())
    passes = [("pass", entry["name"], None) for entry in pipeline["passes"]]
    conversions = [("conversion", entry["pass"], entry["to"]) for entry in manifest["conversions"]]
    base = manifest.get("extends")
    if not base:
        return passes + conversions
    return passes + conversions[:-1] + plan(root / base["path"]) + conversions[-1:]


def opt(text: str, name: str) -> str:
    proc = subprocess.run([str(OPT), f"--{{name}}"], input=text, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    return proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    steps = plan(ROOT)
    text = args.input.read_text()
    (args.out / "ir").mkdir(parents=True, exist_ok=True)
    passes, stages = [], []
    for index, (kind, name, level) in enumerate(steps, start=1):
        text = opt(text, name)
        passes.append(name)
        if kind == "conversion":
            ir = f"ir/{{index}}-{{level}}.mlir"
            (args.out / ir).write_text(text)
            if level != "llvm" or index == len(steps):
                stages.append({{"level": level, "ir": ir}})
    record = {{"schema": "merlin.oot.compile.v1", "stages": stages, "passes": passes,
              "artifact": emit(text, args.out), "abi": "merlin.c.v1"}}
    (args.out / "compile.json").write_text(json.dumps(record, indent=2) + "\\n")
    return 0

{emit}

if __name__ == "__main__":
    sys.exit(main())
'''

__all__ = ["create", "manifest_for", "vendor"]
