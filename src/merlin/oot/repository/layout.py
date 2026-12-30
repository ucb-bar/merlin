"""Check that a repository follows ``merlin.oot`` and looks like a compiler, not a kernel library.

The layout is the same for both flavors; only the file types inside differ::

    <target>-mlir/
      merlin-oot.json          the manifest (merlin.oot.repository.manifest)
      README.md
      dialect/<level>/         one directory per dialect level, from the input side down
      conversion/<a>_to_<b>/   one directory per step: input -> level ... -> llvm
      global-opt/              everything above the dialects (the hooks: merlin.oot.repository.hooks)
        plan.json              merlin.plan: shared transformations and placement choices
        fusion/                upstream fusion and dispatch policy
        heuristics/knobs.json  merlin.oot.knobs: knobs with domain, default and the facts they rest on
        quantization/schemes.json  merlin.oot.quantization: the recipes this compiler consumes
      dialect/transforms/      target-specific passes and their staged pipeline
      tools/                   the compiler driver named in compiler.compile
      tests/                   tests per dialect level and per conversion
      experiment/              written by Merlin for each version, never by the author

=========  ==========================================  ==========================================
flavor     a dialect level holds                        a conversion holds
=========  ==========================================  ==========================================
cpp        ``.td`` with op definitions, C++ sources     ``.cpp`` pass sources (and ``Passes.td``)
xdsl       Python with ``@irdl_op_definition`` ops     Python pass modules
=========  ==========================================  ==========================================

Structural problems are errors. Signs of a kernel library (per-shape dispatch,
golden kernels, names of test cases or models) are warnings, except names listed
with ``forbid``, which are errors. The decisive test is behavioral:
:mod:`merlin.oot.grading.probe` compiles programs the repository has never seen.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

from merlin.oot.repository.manifest import MANIFEST, SHARED_COMMANDS, Manifest, ManifestError, load

REQUIRED = ("README.md", "dialect", "conversion", "global-opt", "tools", "tests")
GLOBAL_OPT = ("fusion", "heuristics", "quantization")
SOURCES = {"cpp": (".cpp", ".h", ".td"), "xdsl": (".py",)}


def _python(text):
    try:
        return ast.parse(text)
    except SyntaxError:
        return None


def _decorated_op(tree):
    return any(isinstance(node, ast.ClassDef) and any(
        isinstance(decorator, ast.Name) and decorator.id == "irdl_op_definition"
        or isinstance(decorator, ast.Attribute) and decorator.attr == "irdl_op_definition"
        for decorator in node.decorator_list
    ) for node in ast.walk(tree)) if tree else False


def _words(text):
    """Tokens needed for TableGen declarations and source diagnostics."""
    for line in text.splitlines():
        for word, group in groupby(line.partition("//")[0], lambda ch: ch.isalnum() or ch == "_"):
            token = "".join(group)
            if word:
                yield token
            else:
                yield from (char for char in token if not char.isspace())


def _tablegen_op(text):
    words = list(_words(text))
    return any(words[i + 2] == ":" and words[i + 3].endswith("Op")
               for i, word in enumerate(words[:-3]) if word == "def")


def _dimension(value):
    return isinstance(value, ast.Name) and (value.id.lower() in {"m", "n", "k"} or value.id.startswith("dim")) or (
        isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == "shape"
    )


def _large_literal(value):
    return isinstance(value, ast.Constant) and type(value.value) is int and value.value >= 10


def _fixed_shapes(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or not _dimension(node.left):
            continue
        for comparison, value in zip(node.ops, node.comparators, strict=True):
            if (isinstance(comparison, ast.Eq) and _large_literal(value)
                    or isinstance(comparison, ast.In) and isinstance(value, (ast.Tuple, ast.Set, ast.List))
                    and any(_large_literal(item) for item in value.elts)):
                yield ast.unparse(node)
                break


def _fixed_cpp_shapes(words):
    """Flag direct comparisons of named dimensions to integer constants."""
    for i, word in enumerate(words):
        if word.casefold() in {"m", "n", "k"} or word.startswith("dim"):
            end = i + 1
        elif word == "shape" and words[i + 1:i + 2] == ["["] and words[i + 3:i + 4] == ["]"]:
            end = i + 4
        else:
            continue
        if (words[end:end + 2] == ["=", "="] and end + 2 < len(words)
                and (value := words[end + 2]).isdecimal() and len(value.lstrip("0")) >= 2):
            yield " ".join(words[i:end]) + f" == {value}"


@dataclass(frozen=True)
class Finding:
    severity: str  # "error" or "warning"
    code: str
    message: str


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    manifest: Manifest | None = None
    composition: object | None = None

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, code: str, message: str) -> None:
        self.findings.append(Finding("error", code, message))

    def warn(self, code: str, message: str) -> None:
        self.findings.append(Finding("warning", code, message))


def check(repo: Path, *, forbid: Iterable[str] = (), design: Path | None = None) -> Report:
    """Layout, manifest, hooks and kernel-library signs. ``design`` (else ``$MERLIN_OOT_DESIGN``) is the
    design description the manifest's ``families`` are checked against."""
    report = Report()
    descriptor = repo / "compiler-provider.json"
    if descriptor.exists() or descriptor.is_symlink():
        report.error("compiler-provider", "target lowering belongs inside the compiler repository")
    try:
        if load(repo).kind == "kernels":
            return _check_kernels(repo, report)
    except ManifestError:
        pass  # reported below, after the directory checks
    for name in REQUIRED:
        if not (repo / name).exists():
            report.error("layout", f"{name} is missing")
    for name in GLOBAL_OPT:
        if not (repo / "global-opt" / name).is_dir():
            report.error("global-opt", f"global-opt/{name}/ is missing")
    if not (repo / "global-opt" / "quantization" / "README.md").is_file():
        report.error("quantization", "global-opt/quantization/README.md must say how inputs were quantized")
    try:
        manifest = load(repo)
    except ManifestError as exc:
        report.error("manifest", str(exc))
        # Without a manifest the flavor is unknown: look for kernel-library signs in any source.
        _library_smells(repo, None, report, [t for t in forbid if t])
        return report
    report.manifest = manifest
    from merlin.oot.repository.prepared_kernels import inventory

    try:
        inventory(repo)
    except (OSError, ValueError) as exc:
        report.error("kernels", str(exc))
    if not manifest.staged_pipeline and not (repo / "global-opt/passes").is_dir():
        report.error("global-opt", "global-opt/passes/ is missing")
    _composition(repo, report)
    _hooks(repo, manifest, report, design)
    _flavor_files(repo, manifest, report)
    _dialects(repo, manifest, report)
    _conversions(repo, manifest, report)
    levels = report.composition.dialects if report.composition else manifest.dialects
    if len(levels) < 2:
        report.warn(
            "levels", "one dialect level: separate a high level (ops, tiles) from a machine level (instructions)"
        )
    _library_smells(repo, manifest, report, [t for t in forbid if t])
    from merlin.oot.grading import forbidden, generated

    report.findings += [Finding(*f) for f in generated.check_machine(repo, manifest, design)]
    if report.ok:  # compiles one program per family and scans it for the design's forbidden instructions
        report.findings += [Finding(*f) for f in forbidden.check_repository(repo, design)]
    return report


def _hooks(repo: Path, manifest: Manifest, report: Report, design: Path | None) -> None:
    """Every hook file is present and valid (:mod:`merlin.oot.repository.hooks`); families fit the design."""
    from merlin.oot.repository.hooks import check_families, load

    hooks = load(repo, manifest)
    for code, message in hooks.problems:
        report.error(code, message)
    for code, message in hooks.warnings:
        report.warn(code, message)
    if design is None and os.environ.get("MERLIN_OOT_DESIGN"):
        design = Path(os.environ["MERLIN_OOT_DESIGN"])
    errors, warnings = check_families(manifest, design)
    for message in errors:
        report.error("families", message)
    for message in warnings:
        report.warn("families", message)


def _composition(repo: Path, report: Report) -> None:
    """Base pin, operation ownership and units: errors from :func:`merlin.oot.repository.composition.resolve`."""
    from merlin.oot.repository.composition import resolve

    comp = resolve(repo)
    for problem in comp.problems:
        report.error("composition", problem)
    report.composition = comp
    if comp.base is not None:
        for finding in check(comp.base.root).errors:
            report.error("base", f"{comp.base.manifest.target}: {finding.message}")


def _check_kernels(repo: Path, report: Report) -> Report:
    """A declared kernel library: every kernel file exists. No chain, and no probe: it is not a compiler."""
    manifest = load(repo)
    report.manifest = manifest
    for kernel in manifest.kernels:
        if not (repo / kernel.path).is_file():
            report.error("kernels", f"kernel {kernel.name}: {kernel.path} is missing")
    if not (repo / "README.md").is_file():
        report.error("layout", "README.md is missing")
    report.warn("kind", "a kernels repository: a compiler must still lower Merlin's input to reach these kernels")
    return report


def _flavor_files(repo: Path, m: Manifest, report: Report) -> None:
    needed = "CMakeLists.txt" if m.flavor == "cpp" else "pyproject.toml"
    if not (repo / needed).is_file():
        report.error("flavor", f"a {m.flavor} repository needs {needed} at its root")
    driver = next((a for a in m.compile if a.startswith("tools/")), None)
    if m.flavor == "xdsl" and (driver is None or not (repo / driver).is_file()):
        report.error("driver", "compiler.compile must run a driver under tools/ that exists")
    if m.flavor == "cpp" and not m.build:
        report.error("driver", "a cpp repository must give compiler.build (how to build its tools)")


def _sources(path: Path, flavor: str) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in SOURCES[flavor])


def _dialects(repo: Path, m: Manifest, report: Report) -> None:
    def declares_op(path):
        text = path.read_text(errors="replace")
        return _tablegen_op(text) if path.suffix == ".td" else _decorated_op(_python(text))
    for d in m.dialects:
        path = repo / d.path
        if not path.is_relative_to(repo / "dialect") or not path.is_dir():
            report.error("dialect", f"dialect level {d.level}: {d.path} must be a directory under dialect/")
            continue
        if d.name == SHARED_COMMANDS:
            continue  # Merlin defines this level's operations
        if not any(declares_op(source) for source in _sources(path, m.flavor)
                   if source.suffix in {".td", ".py"}):
            kind = "a TableGen op definition (def X : ...Op<...>)" if m.flavor == "cpp" else "an @irdl_op_definition op"
            report.error("dialect", f"dialect level {d.level} ({d.path}) declares no ops: add {kind}")


def _conversions(repo: Path, m: Manifest, report: Report) -> None:
    names = {d.level: d.name for d in m.dialects}
    for c in m.conversions:
        path = repo / c.path
        if not path.is_relative_to(repo / "conversion") or not path.is_dir():
            report.error("conversion", f"{c.source} -> {c.target}: {c.path} must be a directory under conversion/")
            continue
        if m.flavor == "xdsl":
            from merlin.oot.repository.pass_registry import conversion_rules

            try:
                list(conversion_rules(path))
            except ValueError as exc:
                report.error("conversion", f"{c.path}: {exc}")
        sources = _sources(path, m.flavor)
        if not sources:
            report.error("conversion", f"{c.source} -> {c.target}: {c.path} holds no {m.flavor} sources")
            continue
        text = "\n".join(p.read_text(errors="replace") for p in sources)
        if c.pass_name not in text:
            report.warn("conversion", f"{c.path} never names its pass {c.pass_name!r}")
        target = names.get(c.target)
        if target and target not in text:
            report.warn("conversion", f"{c.path} never mentions the dialect it produces ({target})")


def _fixed_toolchain(tree: ast.Module) -> int | None:
    """Locate literal tool or bin paths without resolving anything on the grader host."""
    tools = {"clang", "clang++", "llc", "llvm-as", "mlir-translate", "mlir-opt"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            path = Path(node.value)
            if path.is_absolute() and (path.name == "bin" or path.name in tools):
                return node.lineno
    return None


def _library_smells(repo: Path, m: Manifest | None, report: Report, forbid: list[str]) -> None:
    suffixes = SOURCES[m.flavor] if m else (*SOURCES["cpp"], *SOURCES["xdsl"])
    code = [p for p in repo.rglob("*") if p.is_file() and p.suffix in suffixes and _owned(repo, p)]
    for path in code:
        rel = path.relative_to(repo)
        text = path.read_text(errors="replace")
        label = path.name.lower().replace("_", "")
        if any(word in label for word in ("golden", "precompiled", "kernellib", "handtuned")):
            report.warn("library", f"{rel}: the file name suggests a fixed kernel, not a lowering")
        tree = _python(text) if path.suffix == ".py" else None
        if tree:
            if line := _fixed_toolchain(tree):
                report.warn("portability", f"{rel}:{line} embeds a tool path. Resolve tools from "
                            "LLVM_BIN, MERLIN_MLIR_INSTALL or PATH at compile time.")
            names = (node.name for node in ast.walk(tree)
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))
        else:
            words = list(_words(text))
            names = (second for first, second in zip(words, words[1:]) if first in {"class", "def", "struct"})
        kernels = [name for name in names if name.startswith(("Golden", "golden_", "HandTuned", "hand_tuned_"))]
        if kernels:
            report.warn("library", f"{rel}: defines fixed kernels ({', '.join(sorted(set(kernels))[:3])})")
        hits = list(_fixed_shapes(tree)) if tree else list(_fixed_cpp_shapes(words))
        if hits:
            report.warn("library", f"{rel}: {len(hits)} comparison(s) of a dimension with a constant, e.g. {hits[0]!r}")
        for token in forbid:
            if token in text:
                report.error(
                    "forbidden", f"{rel} names {token!r}: behavior may not depend on case, model or test names"
                )


def _owned(repo: Path, path: Path) -> bool:
    """Code the author wrote: skip build output, dependencies, a vendored base and Merlin's own records."""
    parts = path.relative_to(repo).parts
    skip = {"build", "out", "experiment", ".git", "__pycache__", "third_party", "tests"}
    return not (skip & set(parts)) and parts[:1] != ("base",)


__all__ = ["GLOBAL_OPT", "MANIFEST", "REQUIRED", "Finding", "Report", "check"]
