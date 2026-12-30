"""What makes a compiler version reproducible: ``experiment/reproduce.json`` and ``experiment/REPORT.md``.

``reproduce.json`` (``merlin.oot.experiment``) records everything needed to repeat
the run that produced a version:

- ``repositories``: every git repository involved (Merlin, the compiler's own
  history, the seed, and the repository of every task input), with commit,
  branch, remote and whether its working tree was dirty;
- ``agent``: runner, Codex CLI and SDK versions, model, reasoning effort, sandbox;
- ``experiment``: level, ablation, feedback level and treatments, and the granted
  tools with how each is enforced;
- ``budget``, ``loop`` and roles;
- ``task``: digests of the task text, instructions, grader and skills (the grader's
  contents are hidden from the author, so only its digest is recorded);
- ``inputs``: each path the task names, with its digest and repository;
- ``quantization``: the quantization records found in the inputs and in ``global-opt/quantization/``;
- ``seed``: where the run started from, if it was seeded;
- ``outcome``: stop reason, rounds, tokens, final grade;
- ``environment``: Python, platform and library versions.

The caller (the architect) supplies the run-specific sections; this module adds
repositories, digests and the environment, and renders the report.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SCHEMA = "merlin.oot.experiment"


def _git(path: Path, *args: str) -> str | None:
    proc = subprocess.run(["git", "-c", "core.fsmonitor=false", "-C", str(path), *args], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def repo_info(path: Path) -> dict[str, Any] | None:
    """The git repository containing ``path``: root, commit, branch, remote, dirty. None outside git."""
    probe = path if path.is_dir() else path.parent
    root = _git(probe, "rev-parse", "--show-toplevel")
    if root is None:
        return None
    status = _git(Path(root), "status", "--porcelain", "--untracked-files=no") or ""
    return {
        "root": root,
        "commit": _git(Path(root), "rev-parse", "HEAD"),
        "branch": _git(Path(root), "rev-parse", "--abbrev-ref", "HEAD"),
        "remote": _git(Path(root), "remote", "get-url", "origin"),
        "dirty": bool(status.strip()),
    }


def digest(path: Path, *, exclude: tuple[str, ...] = (".git", "__pycache__")) -> str | None:
    """sha256 of a file, or of a directory's files and their relative names. None if missing.

    Files whose relative path has any component in ``exclude`` are left out.
    """
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        return None
    skip = set(exclude) | {".git", "__pycache__"}
    h = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = item.relative_to(path)
        if skip & set(rel.parts):
            continue
        h.update(str(rel).encode() + b"\0" + item.read_bytes() + b"\0")
    return h.hexdigest()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def environment() -> dict[str, Any]:
    versions = {}
    for package in ("numpy", "xdsl", "openai-codex", "torch", "torchao"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    codex = subprocess.run(["codex", "--version"], capture_output=True, text=True) if _has("codex") else None
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
        "codex_cli": codex.stdout.strip() if codex and codex.returncode == 0 else None,
    }


def _has(program: str) -> bool:
    from shutil import which

    return which(program) is not None


def quantization_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Quantization recipes reachable from the inputs: model2MLIR bundles' recipe.json and any *recipe*.json."""
    found = []
    for path in paths:
        candidates = []
        if path.is_dir():
            bundle = path / "bundle.json"
            if bundle.is_file():
                recipe = (json.loads(bundle.read_text()).get("quantization") or {}).get("recipe") or {}
                if recipe.get("path"):
                    candidates.append(path / recipe["path"])
            candidates += [p for p in path.rglob("*recipe*.json") if p.is_file()]
        elif "recipe" in path.name and path.suffix == ".json":
            candidates.append(path)
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file():
                data = json.loads(candidate.read_text())
                found.append({"path": str(candidate), "sha256": digest(candidate), "schema": data.get("schema")})
    return found


def record(sections: dict[str, Any], *, repositories: dict[str, Path], inputs: dict[str, Path]) -> dict[str, Any]:
    """Assemble ``reproduce.json`` from the caller's sections plus repositories, inputs and environment."""
    repos = {name: repo_info(path) for name, path in repositories.items()}
    described_inputs = {
        name: {"path": str(path), "sha256": digest(path), "repository": repo_info(path)}
        for name, path in inputs.items()
    }
    return {
        "schema": SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **sections,
        "repositories": repos,
        "inputs": described_inputs,
        "quantization": quantization_records(inputs.values()),
        "environment": environment(),
    }


def report_markdown(rec: dict[str, Any], rounds: list[dict[str, Any]], checks: dict[str, Any]) -> str:
    """``REPORT.md``: what this version is, how it was produced, and how to repeat it."""
    a, e, o, b = rec.get("agent", {}), rec.get("experiment", {}), rec.get("outcome", {}), rec.get("budget", {})
    cli = a.get("cli") or rec.get("environment", {}).get("codex_cli")
    lines = [
        f"# {rec.get('target', 'compiler')} — {rec.get('version', 'version')}",
        "",
        f"Produced by `merlin.agent` run `{rec.get('run', {}).get('name')}` on {rec['created_at']}. "
        "Merlin wrote this file; the author did not.",
        "",
        "| | |",
        "|---|---|",
        f"| outcome | **{o.get('stop_reason')}** after {o.get('rounds')} rounds |",
        f"| experiment | `{e.get('grant')}` ({e.get('level_name')}) |",
        f"| feedback | level `{e.get('feedback_level') or 'checks'}`, treatments "
        f"{', '.join(f'`{f}`' for f in e.get('feedback') or ()) or 'none'} |",
        f"| loop / roles | `{rec.get('loop')}` / {', '.join(rec.get('roles', []))} |",
        f"| model / effort | `{a.get('model') or 'Codex default (not pinned)'}` / `{a.get('effort') or 'default'}` |",
        f"| runner | `{a.get('runner')}` ({cli or 'codex version unknown'}, helpers {a.get('helpers', 0)}) |",
        f"| budget | {b.get('max_rounds') or 'wall-limited'} rounds, {b.get('round_timeout_s')} s per round, "
        f"wall {b.get('max_wall_s') or '∞'} s, tokens {b.get('max_total_tokens') or '∞'} |",
        f"| tokens used | {o.get('total_tokens', 0):,}{'' if o.get('usage_complete', True) else ' (lower bound)'} |",
        f"| seed | {rec['seed']['source']} @ `{rec['seed']['commit'][:12]}`" + " |"
        if rec.get("seed")
        else "| seed | none |",
        "",
        "## Rounds",
        "",
        "| round | grade | checks | tier | commit |",
        "|---|---|---|---|---|",
    ]
    for r in rounds:
        lines.append(
            f"| {r['index']} | {r['grade']} | {r['checks']} | {r['tier']} | `{(r.get('commit') or '')[:12]}` |"
        )
    lines += ["", "## Format and compiler checks", ""]
    for name, result in checks.items():
        lines.append(f"- **{name}**: {result}")
    lines += _final_lines(rec.get("final"))
    failing = o.get("failing_checks") or []
    if failing:
        lines += ["", "## Still failing", ""] + [f"- `{c}`" for c in failing]
    lines += ["", "## Repositories", "", "| name | commit | branch | dirty |", "|---|---|---|---|"]
    for name, info in rec.get("repositories", {}).items():
        if info:
            lines.append(
                f"| {name} | `{(info.get('commit') or '')[:12]}` | {info.get('branch')} | {info.get('dirty')} |"
            )
    lines += ["", "## Reproduce", "", "```sh", rec.get("reproduce", {}).get("command", ""), "```", ""]
    lines.append("Every input, digest and version is in `reproduce.json` next to this file.")
    return "\n".join(lines) + "\n"


def _final_lines(final: dict[str, Any] | None) -> list[str]:
    """The final tiers' section: held-out grading the author never saw, and the ELFs to run on FireSim."""
    if not final:
        return []
    verdict = final.get("verdict") or {}
    fraction = final.get("fraction")
    share = f" ({fraction:.0%} of checks)" if isinstance(fraction, (int, float)) else ""
    graders = ", ".join(f"{name} `{(digest or '')[:12]}`" for name, digest in (final.get("graders") or {}).items())
    lines = [
        "", "## Final evaluation", "",
        "Run once after the last round, with an evaluation seed the author never saw.", "",
        "| | |", "|---|---|",
        f"| verdict | **{'pass' if final.get('passed') else 'fail'}**{share} |",
        f"| seed | {final.get('seed') if final.get('seed') is not None else 'fresh'} |",
        f"| commit | `{(final.get('commit') or '')[:12]}` |",
        f"| graders | {graders or 'none recorded'} |",
    ]  # fmt: skip
    if verdict.get("summary"):
        lines.append(f"| summary | {' / '.join(verdict['summary'].splitlines())} |")
    # Each tier's measurement on its own row, labelled with its fidelity and engine; never one merged number.
    by_tier = verdict.get("metrics_by_tier") or {"": verdict.get("metrics") or {}}
    for tier, metrics in by_tier.items():
        basis = ", ".join(str(metrics[k]) for k in ("fidelity", "engine") if metrics.get(k))
        where = " ".join(p for p in (f"`{tier}`" if tier else "", f"({basis})" if basis else "") if p)
        for key in ("cycles", "speedup"):
            if isinstance(metrics.get(key), (int, float)):
                lines.append(f"| {key} (geomean){' ' + where if where else ''} | {metrics[key]:,} |")
    artifacts = verdict.get("artifacts") or []
    if artifacts:
        lines += ["", "Executables (self-checking; each runs on FireSim with the command shown):", ""]
        lines += [f"- `{a.get('path')}` (sha256 `{(a.get('sha256') or '')[:12]}`): `{a.get('run')}`" for a in artifacts]
    return lines


__all__ = ["SCHEMA", "digest", "environment", "quantization_records", "record", "repo_info", "report_markdown"]
