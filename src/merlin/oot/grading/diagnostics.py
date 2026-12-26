"""Bounded development feedback. Never export operands, source text, paths or register values."""

import json
import os
from pathlib import Path

from merlin.common.digest import sha256_text
from merlin.oot.grading import measurement


def failure_graphs(directory):
    """Return only operation kinds and anonymized SSA dependencies from a development probe."""
    from xdsl.utils.exceptions import ParseError

    from merlin.verification import reference

    views = {}
    compiled = directory / "compile"
    for name in ("input.interface.mlir", "host.graph.mlir"):
        path = compiled / name
        if directory.is_symlink() or compiled.is_symlink() or path.is_symlink() or not path.is_file():
            continue
        try:
            if path.stat().st_size > 1_000_000:
                continue
            module = reference.parse(path.read_text())
        except (ValueError, ParseError, OSError, RecursionError, AssertionError):
            continue
        values = {}

        def value(v, values=values):
            return f"%{values.setdefault(id(v), len(values))}"

        lines = []
        for op in module.walk():
            if op.name in ("builtin.module", "func.func"):
                continue
            # Never echo attributes, literals, locations, symbols or unregistered names.
            kind = "external" if op.name == "builtin.unregistered" else op.name
            lhs = ", ".join(value(v) for v in op.results[:4])
            args = ", ".join(value(v) for v in op.operands[:8])
            lines.append((lhs + " = " if lhs else "") + f"{kind}({args})")
        views[name] = lines if len(lines) <= 36 else lines[:18] + ["..."] + lines[-18:]
    return views


def _summary(row):
    result = {k: row[k] for k in ("observable", "elements", "numerical", "right", "skipped") if k in row}
    if trace := row.get("trace"):
        result["trace"] = {
            k: trace[k]
            for k in ("commands", "prefix", "product_readouts", "host_reads", "direct_output_bytes")
            if k in trace
        }
    return result


def publish_failure(index, directory, *, witnesses=(), category="execution", detail=""):
    """Publish only controlled categories, generated SSA and numerical counts for an active grade."""
    tier = os.getenv("MERLIN_PROGRESS_TIER")
    digest = os.getenv("MERLIN_SNAPSHOT_DIGEST")
    root = os.getenv("MERLIN_ROUND_DIR")
    if not (tier and digest and root) or os.getenv("MERLIN_FINAL") == "1":
        return
    record = {"tier": tier, "index": index, "category": category, "digest": digest, "graphs": failure_graphs(directory)}
    count, separator, _ = detail.partition(" output elements wrong")
    if separator and count.isdecimal() and len(count) <= 12:
        record["mismatches"] = int(count)
    if witnesses:
        record["witnesses"] = [_summary(w) for w in witnesses]
    path = Path(root) / "diagnostics" / f"{sha256_text(tier)}-{index:04d}.json"
    try:
        measurement.write(path, record)
    except OSError:
        # Optional feedback must never change a numerical verdict.
        return


def failures(root):
    """Only the latest completed development round or a currently grading snapshot."""
    rounds = (
        sorted(
            (p for p in root.iterdir() if p.name.isdecimal() and p.is_dir() and not p.is_symlink()),
            key=lambda p: int(p.name),
            reverse=True,
        )
        if root.is_dir()
        else []
    )
    for directory in rounds:
        pending = directory / "progress" / "pending"
        verdict = directory / "verdict.json"
        if not pending.exists() and not verdict.exists():
            continue
        rows = []
        try:
            digest = pending.read_text() if pending.exists() else (directory / "diagnostics" / "completed").read_text()
        except OSError:
            if verdict.exists():
                return []
            continue
        if (directory / "diagnostics").is_symlink():
            return []
        for path in sorted((directory / "diagnostics").glob("*.json")):
            try:
                if path.is_symlink() or path.stat().st_size > 65536:
                    continue
                row = json.loads(path.read_text())
                if isinstance(row, dict) and row.pop("digest", None) == digest:
                    clean = {k: row[k] for k in ("tier", "index", "category", "graphs")}
                    if type(row.get("mismatches")) is int:
                        clean["mismatches"] = row["mismatches"]
                    if "witnesses" in row:
                        clean["witnesses"] = [_summary(w) for w in row["witnesses"]]
                    rows.append({"round": int(directory.name), **clean})
            except (ValueError, OSError, KeyError, TypeError, AttributeError):
                continue
            if len(rows) >= 2:
                break
        if rows or verdict.exists():
            return rows
    return []
