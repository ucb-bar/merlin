"""Invoke a declared OOT compiler with its input context and validate the returned stages."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.oot.repository.manifest import ENCODED_ISA, IFACE, MANIFEST, OUTPUT, load
from merlin.runtime.artifact import check_artifact

COMPILE_SCHEMA = "merlin.oot.compile"


@contextlib.contextmanager
def _compile_env(repo, values, env):
    """Hand the OOT driver legal regions for this input without importing Merlin inside the sandbox."""
    environment = cpu_pool.child_env({**os.environ, **(env or {})})
    design = environment.get("MERLIN_OOT_DESIGN")
    environment.pop("MERLIN_DISPATCH_CANDIDATES", None)
    if not design or "input" not in values or ((repo / MANIFEST).is_file() and load(repo).input == IFACE):
        yield environment
        return
    from merlin.compiler.discovery import discover
    from merlin.compiler.placement import place
    from merlin.contracts import load_design

    source = Path(values["input"]).read_bytes()
    unit = load_design(Path(design))
    text = source.decode()
    candidates = discover(unit, text)
    # Both views refer to exactly the operations handed to the prepared-input driver.
    candidates["dispatch_search"] = place(text, [unit], {"automatic": {}}).search
    candidates["input_sha256"] = hashlib.sha256(source).hexdigest()
    with tempfile.TemporaryDirectory(prefix="merlin-dispatch-") as temporary:
        path = Path(temporary) / "candidates.json"
        path.write_text(json.dumps(candidates))
        environment["MERLIN_DISPATCH_CANDIDATES"] = str(path)
        yield environment


@contextlib.contextmanager
def _context(argv, repo: Path, values: dict, environment: dict):
    """``values`` plus ``context``: the ``merlin.oot.context`` file, when the command asks for ``{context}``.

    A caller compiling part of a model passes ``bundle`` in ``values`` so the context carries its recipe."""
    if not any("{context}" in a for a in argv) or "context" in values:
        yield values
        return
    from merlin.oot.repository.hooks import context_file, recipe_of

    recipe = recipe_of(Path(values["bundle"])) if values.get("bundle") else None
    with context_file(repo, load(repo), recipe=recipe, design=environment.get("MERLIN_OOT_DESIGN"),
                      candidates=environment.get("MERLIN_DISPATCH_CANDIDATES")) as path:
        yield {**values, "context": str(path)}


def run_command(
    argv: tuple[str, ...], repo: Path, values: dict[str, str], timeout_s: float, jail=None, env: dict | None = None
) -> str:
    """Run a manifest command (with ``env`` added to the environment); return "" on success, else why it failed."""
    values = {"python": sys.executable, "repo": str(repo), **values}
    try:
        with _compile_env(repo, values, env) as environment, _context(argv, repo, values, environment) as values:
            command = [*(jail or []), *(a.format(**values) if "{" in a else a for a in argv)]
            proc = subprocess.run(
                command, check=False, cwd=repo, capture_output=True, text=True, timeout=timeout_s, env=environment
            )
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s:.0f}s"
    except OSError as exc:
        return f"could not invoke {argv[0]}: {exc}"
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        errors = [line.strip() for line in lines if "error" in line.lower()]
        return f"exit {proc.returncode}: " + " | ".join(errors[-2:] or lines[-3:])
    return ""


def check_compile_record(plan, out: Path) -> str:
    """Check compile.json against the (possibly composed) chain of ``plan``, a composition.Composition."""
    path = out / "compile.json"
    if not path.resolve().is_relative_to(out.resolve()) or not path.is_file():
        return "no compile.json written"
    try:
        record = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return f"compile.json is not JSON: {exc}"
    if not isinstance(record, dict) or record.get("schema") != COMPILE_SCHEMA:
        return f"compile.json schema is not {COMPILE_SCHEMA}"
    stages = record.get("stages") or []
    if not isinstance(stages, list) or any(not isinstance(s, dict) for s in stages):
        return "compile.json stages must be an ordered list of stage records"
    want = plan.levels
    got = [s.get("level") for s in stages]
    if got != want:
        return f"stages {got} do not follow the chain {want}"
    names = plan.dialects
    native_image = plan.manifest.output == ENCODED_ISA
    final = ""
    for stage in stages:
        path = out / str(stage.get("ir", ""))
        if not path.resolve().is_relative_to(out.resolve()) or not path.is_file():
            return f"stage {stage['level']}: IR file {stage.get('ir')!r} is missing or outside the output directory"
        try:
            final = path.read_text()
        except UnicodeDecodeError:
            return f"stage {stage['level']}: IR file {stage['ir']!r} is not UTF-8"
        prefix = "llvm." if stage["level"] == OUTPUT else names[stage["level"]] + "."
        if not _has_ops(final, prefix):
            return f"stage {stage['level']}: {stage['ir']} holds no {prefix}* operations, so this level was skipped"
    lower_dialects = (n + "." for level, n in names.items() if not (native_image and level == "isa"))
    leftover = [p for p in ("linalg.", "tensor.", "merlin_iface.", *lower_dialects)
                if _has_ops(final, p)]
    if leftover:
        return f"the final stage is not fully lowered: it still holds {', '.join(x + '*' for x in leftover)} operations"
    reported = record.get("passes") or []
    if not isinstance(reported, list) or not all(isinstance(name, str) for name in reported):
        return "compile.json passes must be a list of pass names"
    missing = [s.conversion.pass_name for s in plan.steps if s.conversion.pass_name not in reported]
    if missing:
        return f"passes not reported in compile.json: {', '.join(missing)}"
    from merlin.oot.repository.hooks import check_record
    from merlin.oot.repository.hooks import load as load_hooks

    error = check_record(load_hooks(plan.root, plan.manifest), record, plan)
    if error or not native_image:
        return error or check_artifact(record, out)
    image = record.get("artifact")
    if (not isinstance(image, str) or Path(image).is_absolute() or Path(image).suffix != ".bin"
            or not isinstance(record.get("abi"), str) or record["abi"] in ("", "merlin.c")):
        return "encoded ISA requires a relative .bin artifact and a device ABI"
    path = (out / image).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file() or not path.stat().st_size:
        return "encoded ISA image is missing, empty or outside the output directory"
    if sha256_file(path) != record.get("image_sha256"):
        return "encoded ISA image differs from its declared SHA-256"
    return ""


def _has_ops(text: str, prefix: str) -> bool:
    """Whether ``text`` holds an operation of ``prefix`` at the start of a statement (not in a comment or string)."""
    op = re.escape(prefix) + r"\w"
    return re.search(rf'^\s*(?:%[^=\n]*=\s*)?(?:"{op}|{op})', text, re.MULTILINE) is not None
