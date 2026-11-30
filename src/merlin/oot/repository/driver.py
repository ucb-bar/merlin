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
from merlin.oot.repository.manifest import OUTPUT, load
from merlin.runtime.artifact import check_artifact

COMPILE_SCHEMA = "merlin.oot.compile"


@contextlib.contextmanager
def _compile_env(values, env):
    """Hand the OOT driver legal regions for this input without importing Merlin inside the sandbox."""
    environment = cpu_pool.child_env({**os.environ, **(env or {})})
    design = environment.get("MERLIN_OOT_DESIGN")
    environment.pop("MERLIN_DISPATCH_CANDIDATES", None)
    if not design or "input" not in values:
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
        with _compile_env(values, env) as environment, _context(argv, repo, values, environment) as values:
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
    try:
        record = json.loads((out / "compile.json").read_text())
    except FileNotFoundError:
        return "no compile.json written"
    except json.JSONDecodeError as exc:
        return f"compile.json is not JSON: {exc}"
    if record.get("schema") != COMPILE_SCHEMA:
        return f"compile.json schema is not {COMPILE_SCHEMA}"
    stages = record.get("stages") or []
    want = plan.levels
    got = [s.get("level") for s in stages]
    if got != want:
        return f"stages {got} do not follow the chain {want}"
    names = plan.dialects
    for stage in stages:
        path = out / str(stage.get("ir", ""))
        if not path.is_file() or not path.read_text().strip():
            return f"stage {stage['level']}: IR file {stage.get('ir')!r} is missing or empty"
        prefix = "llvm." if stage["level"] == OUTPUT else names[stage["level"]] + "."
        if not _has_ops(path.read_text(), prefix):
            return f"stage {stage['level']}: {stage['ir']} holds no {prefix}* operations, so this level was skipped"
    final = (out / str(stages[-1]["ir"])).read_text()
    leftover = [p for p in ("linalg.", "tensor.", "merlin_iface.", *(n + "." for n in names.values()))
                if _has_ops(final, p)]
    if leftover:
        return f"the final stage is not fully lowered: it still holds {', '.join(x + '*' for x in leftover)} operations"
    reported = record.get("passes") or []
    missing = [s.conversion.pass_name for s in plan.steps if s.conversion.pass_name not in reported]
    if missing:
        return f"passes not reported in compile.json: {', '.join(missing)}"
    from merlin.oot.repository.hooks import check_record
    from merlin.oot.repository.hooks import load as load_hooks

    return check_record(load_hooks(plan.root, plan.manifest), record, plan) or check_artifact(record, out)


def _has_ops(text: str, prefix: str) -> bool:
    """Whether ``text`` holds an operation of ``prefix`` at the start of a statement (not in a comment or string)."""
    op = re.escape(prefix) + r"\w"
    return re.search(rf'^\s*(?:%[^=\n]*=\s*)?(?:"{op}|{op})', text, re.MULTILINE) is not None
