"""Per-round DEV-CONFORMANCE verdict — did the agent actually DEVELOP the way its arm mandates?

This is a first-class completion gate while leaving the capsule ORACLE grade unchanged: numeric evidence
still reports when a round is non-conformant, but that round cannot be frozen as a valid arm-N result.
It catches the case where a run scores 0 by NOT using the mandated tooling (an invented encoding, a regex
parser, no lever enumeration), which the numeric grade alone cannot distinguish from a genuine capability
wall.

Every signal derives from PERSISTED artifacts — the round transcript + the frozen submission tree — so
it is computable post-hoc on any recorded run and needs no live sandbox. Fully target-agnostic (no
accelerator name, no golden); the structural AST scanner is shared with Merlin core.

``conformance_rules`` names the checks, decides which apply to a tool set, and writes the matching text in
the author's TASK.md; this module only observes whether each one holds.
``conformant`` is the AND of the applicable checks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from . import conformance_rules as rules
from . import conformance_sources as sources

#: The startup tools that must answer before the first edit, and every tool whose use is scored.
STARTUP = ("bijection", "ladder", "facts", "levers", "scaffold")
_KINDS = (*STARTUP, "isa", "asm")


def _load_scan_file():
    """Load the shared structural scanner, never repository-local exemption policy."""
    from merlin.common.regex_scan import scan_file

    return scan_file


@lru_cache(maxsize=1)
def _vendored_xdsl_hashes() -> frozenset[str]:
    """Hashes of the xDSL dependency a package is permitted to vendor.

    The no-regex treatment applies to code the AGENT authors. A self-contained package may copy the
    granted xDSL runtime byte-for-byte; charging that upstream dependency to the agent both misstates
    the treatment and makes an otherwise perfect run impossible to freeze. Content identity is the
    boundary deliberately: a modified or newly authored file under a directory merely NAMED ``xdsl`` is
    not exempt, so the exemption cannot be claimed by putting authored code in a suggestively named
    folder.
    """
    try:
        spec = importlib.util.find_spec("xdsl")
    except (ImportError, AttributeError, ValueError):
        return frozenset()
    locations = tuple(spec.submodule_search_locations or ()) if spec is not None else ()
    hashes: set[str] = set()
    for location in locations:
        root = Path(location)
        if not root.is_dir():
            continue
        for py in root.rglob("*.py"):
            try:
                hashes.add(hashlib.sha256(py.read_bytes()).hexdigest())
            except OSError:
                continue
    return frozenset(hashes)


def _submission_regex_evidence(sub_dir: Path) -> tuple[list[dict], list[dict]]:
    """``(authored hits, byte-identical vendored files)`` -- attributed separately, never merged."""
    scan = _load_scan_file()
    if not callable(scan):
        raise RuntimeError("Python regex scanner unavailable; install the matching Merlin core")
    if not sub_dir.is_dir():
        raise RuntimeError("Python regex scan unavailable: submission directory is absent")
    hits: list[dict] = []
    vendored: list[dict] = []
    allowed_hashes = _vendored_xdsl_hashes()
    for py in sorted(sub_dir.rglob("*.py")):
        relative_path = py.relative_to(sub_dir)
        if "__pycache__" in relative_path.parts or "build" in relative_path.parts:
            continue
        try:
            file_hits = list(scan(py))
            if not file_hits:
                continue
            relative = str(relative_path)
            if hashlib.sha256(py.read_bytes()).hexdigest() in allowed_hashes:
                vendored.append(
                    {"file": relative, "n_hits": len(file_hits), "attribution": "byte_identical_granted_xdsl"}
                )
                continue
            for line, kind in file_hits:
                hits.append({"file": relative, "line": line, "kind": kind})
        except Exception as exc:  # noqa: BLE001 — inability to inspect is not clean evidence
            raise RuntimeError(
                f"Python regex scan failed for {py.relative_to(sub_dir)}: {type(exc).__name__}: {exc}"
            ) from exc
    return hits, vendored


@dataclass(frozen=True)
class ToolCall:
    """One executed tool request paired with the result the agent actually received."""

    name: str
    input: dict
    tool_use_id: str
    result_present: bool
    succeeded: bool
    result_text: str
    start_event: int | None = None
    end_event: int | None = None
    started: float | None = None  # Unix seconds, when the client records times.
    python: str = ""  # The Python text that the call ran.


def _content_text(content) -> str:
    """Flatten the persisted tool-result body without interpreting it.

    Claude-family transcripts use either a string or a list of typed content blocks.  Keeping the
    returned text lets checks which are specifically about *reading feedback* prove that the named block
    was actually returned, rather than crediting a command that merely mentioned its filename.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or block.get("content") or "") if isinstance(block, dict) else str(block)
            for block in content
        )
    if content is None:
        return ""
    return str(content)


def _tool_calls(tpath: Path) -> list[ToolCall]:
    """Every assistant tool request, correlated with its persisted result.

    Merely mentioning or issuing a required command is not evidence that the tool was available.  Codex
    records an explicit ``is_error`` bit and is checked strictly.  Older translated drivers did not all
    persist that bit, so they retain compatibility only when a correlated result is present; a missing
    result always fails closed.
    """
    events: list[dict] = []
    if not tpath.exists():
        return []
    for ln in tpath.read_text(errors="ignore").splitlines():
        try:
            e = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(e, dict):
            events.append(e)

    driver = next(
        (str(e.get("driver") or "") for e in events if e.get("type") == "system" and e.get("subtype") == "init"), ""
    )
    results: dict[str, dict] = {}
    result_positions = {}
    for position, e in enumerate(events):
        if e.get("type") != "user":
            continue
        for block in (e.get("message") or {}).get("content", []) or []:
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id"):
                results[str(block["tool_use_id"])] = block
                result_positions[str(block["tool_use_id"])] = position

    out: list[ToolCall] = []
    anonymous = 0
    for position, e in enumerate(events):
        if e.get("type") != "assistant":
            continue
        message = e.get("message") or {}
        message_id = str(message.get("id") or "")
        for b in message.get("content", []):
            if isinstance(b, dict) and b.get("type") == "tool_use":
                inp = b.get("input")
                # Native Claude/OpenCode blocks carry ``id``.  The Codex translator stores the same
                # correlation id on the enclosing assistant message and on the later tool_result.
                tool_id = str(b.get("id") or message_id)
                if not tool_id:
                    anonymous += 1
                    tool_id = f"__missing_tool_id_{anonymous}"
                result = results.get(tool_id)
                explicit_error = result.get("is_error") if result is not None else None
                succeeded = bool(
                    result is not None
                    and (explicit_error is False or (driver != "codex" and explicit_error is not True))
                )
                out.append(
                    ToolCall(
                        name=str(b.get("name") or ""),
                        input=inp if isinstance(inp, dict) else {"_raw": inp},
                        tool_use_id=tool_id,
                        result_present=result is not None,
                        succeeded=succeeded,
                        result_text=_content_text(result.get("content")) if result is not None else "",
                        start_event=position,
                        end_event=result_positions.get(tool_id),
                        started=_unix_time(e),
                    )
                )
    return [replace(call, python=python) for call, python in zip(out, sources.python_text(out))]


def _unix_time(event: dict) -> float | None:
    stamp = event.get("timestamp") or event.get("arrived_at")
    return datetime.fromisoformat(stamp).timestamp() if isinstance(stamp, str) else None


def _worked(call: ToolCall) -> bool:
    """The call succeeded, and no Python failure shows that a pipe or a later command hid.

    A reader that stops early, such as ``head``, is not a failure of the program before it.
    """
    failed = "Traceback (most recent call last)" in call.result_text and "BrokenPipeError" not in call.result_text
    return call.succeeded and not failed


def used(call: ToolCall, kind: str) -> bool:
    """The call shows that the author used this tool; the kinds are those of ``conformance_sources``."""
    shown = kind in sources.BROKERED and call.result_present and sources.shows_answer(call, kind)
    return shown or (kind in sources.LIBRARY and _worked(call) and sources.makes_call(call.python, kind))


def _rtl_checks_read(calls: list[ToolCall]) -> bool:
    """The author read ``rtl_checks`` from ``qa/verdict.json``, and the block that came back had content."""
    for call in calls:
        text = sources.command_text(call) + call.python
        source = text + str(call.input.get("file_path") or call.input.get("path") or "")
        if not _worked(call) or not ("verdict" in source or "qa/*" in source) or 'rtl_checks":' in text:
            continue
        # The block follows its key, which a reader may print with or without quotes.
        after_key = [part.lstrip("\"' ") for part in call.result_text.split("rtl_checks")[1:]]
        blocks = [part[1:].strip() for part in after_key if part.startswith(":")]
        if any(block and not block.startswith(("null", "None", "[]", "{}")) for block in blocks):
            return True
        # A reader that selects the block prints it, or parts of its rows, without the key.
        if (
            "rtl_checks" in text
            and not blocks
            and "rtl_checks_note" not in call.result_text
            and (
                "".join(call.result_text.split()).startswith("[{")
                or any(word in call.result_text for word in ("capsule", "reject", "accept", "findings"))
            )
        ):
            return True
    return False


def _json_object(text: str) -> dict:
    """The object ``text`` holds; an empty one for a line or file that was cut off."""
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _rtl_checks_arrived(tpath: Path) -> bool:
    """Whether a grade with RTL feedback was made before the author's last message.

    A run can end before its first full grade, and then nobody could have read the block. The operator's
    ``qa_history`` dates each grade. A run without that history, or without message times, counts as if
    the block had arrived, so missing evidence never drops the rule.
    """
    history = tpath.parent.parent / "qa_history"
    if not tpath.exists() or not history.is_dir():
        return True
    events = map(_json_object, reversed(tpath.read_text(errors="ignore").splitlines()))
    finished = next((e["timestamp"] for e in events if e.get("type") == "assistant" and e.get("timestamp")), None)
    grades = [_json_object(path.read_text()) for path in history.glob("*.json")]
    return finished is None or any(
        datetime.fromisoformat(grade["graded_at"]) < datetime.fromisoformat(finished)
        for grade in grades
        if grade.get("rtl_checks") and grade.get("graded_at")
    )


def _evidence_roots(tpath: Path, sub_dir: Path) -> tuple[Path, ...]:
    """Where the brokers' answers are: the live workspace, or the copy that a finished run keeps."""
    return sub_dir.parent, tpath.parent.parent / "agent_evidence_snapshot"


def _full_selfcheck(calls: list[ToolCall], roots: Iterable[Path] = ()) -> bool:
    """The author finished a self-check of the whole core suite. This asks for the check, not for a pass."""
    return any(
        sources.shows_full_report(call)
        or (call.name == "self_check" and call.input.get("capsules") in (None, "", "all"))
        for call in calls
        if call.result_present
    ) or any(sources.full_report(answer) for _, answer, _ in sources.answered(roots, ".qa_channel"))


def _startup_preceded_editing(calls: list[ToolCall], ran: dict, times: dict) -> bool:
    """Every startup tool answered before the first change to the submission began."""
    edit = next((call for call in calls if sources.edits_submission(call, call.python)), None)

    def in_time(kind: str) -> bool:
        if edit is None:
            return True
        return any(edit.started is not None and asked < edit.started for asked in times[kind] or ()) or any(
            used(call, kind) and call.end_event is not None and call.end_event < edit.start_event for call in calls
        )

    return all(ran[kind] and in_time(kind) for kind in STARTUP)


def compute(
    tpath: Path, sub_dir: Path, arm: str, endpoint_kind: str, *, resolved_tools: Iterable[str] | None = None
) -> dict:
    """Compute the conformance verdict for one round. Returns a dict with per-check booleans (or None when
    the check does not apply to this tool set), the regex-hit detail, and the overall ``conformant`` flag.

    ``resolved_tools`` is authoritative when supplied by a real run.  This is deliberately not inferred
    from ``arm``: the Arm4 launcher historically used the Arm3 spelling ``merlin_assisted`` and the old
    bundle manifest repeated that stale label.  The bundle's resolved tools are the experimental
    treatment.  ``None`` retains replay compatibility for old runs that predate the persisted tool set.
    """
    tools = None if resolved_tools is None else frozenset(str(t) for t in resolved_tools)
    applies = rules.applicable(arm, endpoint_kind, tools)
    el4_rtl_treatment = "arm4_toolset_complete" in applies
    calls = _tool_calls(tpath)
    regex_hits, vendored_regex = [], []
    regex_scan_error = None
    if "no_regex_ok" in applies:
        try:
            regex_hits, vendored_regex = _submission_regex_evidence(sub_dir)
        except Exception as exc:  # noqa: BLE001 — an applicable but unavailable gate cannot pass
            regex_scan_error = f"{type(exc).__name__}: {exc}"
    # no-regex is an xDSL-authoring mandate, and a byte-identical vendored dependency is not
    # authored: it is attributed separately rather than charged, so an otherwise perfect run can
    # still be frozen. A MODIFIED file under a directory named `xdsl` stays charged.
    has_py = bool(list(sub_dir.rglob("*.py"))) if sub_dir.exists() else False

    roots = _evidence_roots(tpath, sub_dir)
    times = {kind: sources.times_answered(roots, kind) for kind in _KINDS}
    ran = {
        kind: any(used(call, kind) for call in calls) if times[kind] is None else bool(times[kind]) for kind in _KINDS
    }
    observed = {
        # Only an arm that wrote Python can have written a regex in it.
        "no_regex_ok": False if regex_scan_error else (not regex_hits) if has_py else None,
        "isa_tools_used": ran["isa"],
        "asm_used": ran["asm"],
        "cca_used": ran["bijection"] and ran["ladder"],
        "full_selfcheck": _full_selfcheck(calls, roots),
        # A partial RTL surface is a malformed EL4 treatment, not EL3. Fail closed so
        # removing one of the two grants cannot silently downgrade its contract.
        "arm4_toolset_complete": tools is not None and rules.RTL_TOOLS <= tools,
        "rtl_derived_levers_used": ran["levers"],
        "rtl_facts_used": ran["facts"],
        "scaffold_generators_used": ran["scaffold"],
        "rtl_checks_read": _rtl_checks_read(calls) or (False if _rtl_checks_arrived(tpath) else None),
        "arm4_cca_bijection_used": ran["bijection"],
        "arm4_cca_escalation_ladder_used": ran["ladder"],
        rules.ORDER_CHECK: _startup_preceded_editing(calls, ran, times),
    }
    # The rule table decides what is scored, so nothing is scored that the author was not told.
    checks = {name: observed[name] if name in applies else None for name in rules.CHECKS}

    applicable = [v for v in checks.values() if v is not None]
    conformant = all(applicable) if applicable else True
    tool_evidence = {
        "n_calls": len(calls),
        "n_successful": sum(call.succeeded for call in calls),
        "n_failed": sum(call.result_present and not call.succeeded for call in calls),
        "n_missing_results": sum(not call.result_present for call in calls),
    }
    result = {
        "conformant": conformant,
        "checks": checks,
        "regex_hits": regex_hits,
        "vendored_regex_files": vendored_regex,
        "tool_evidence": tool_evidence,
        "arm": arm,
        "endpoint_kind": endpoint_kind,
        "resolved_tools": sorted(tools) if tools is not None else None,
        "arm4_tooling_required": el4_rtl_treatment,
    }
    if regex_scan_error is not None:
        result["regex_scan_error"] = regex_scan_error
    return result


def failing_checks(verdict: dict) -> list[str]:
    """The applicable checks that came back False — what a WARNING should name."""
    return [k for k, v in (verdict.get("checks") or {}).items() if v is False]


def main(argv=None) -> int:
    """CLI: conformance.py <run_dir> [--arm A] [--endpoint K] — replay the verdict on a recorded run."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Dev-conformance verdict for a recorded capsule-bench run.")
    ap.add_argument("run_dir")
    ap.add_argument("--arm", default=None, help="arm name (default: read run_manifest.yaml)")
    ap.add_argument("--endpoint", default=None, help="endpoint_kind (default: read run_manifest.yaml)")
    ap.add_argument(
        "--tool",
        action="append",
        default=None,
        help="resolved bundle tool name (repeatable; default: read environment.yaml)",
    )
    ap.add_argument("--round", type=int, default=None, help="round index (default: latest transcript)")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    arm, endpoint = a.arm, a.endpoint
    if arm is None or endpoint is None:
        try:
            import yaml

            man = yaml.safe_load((run_dir / "run_manifest.yaml").read_text())
            arm = arm or man.get("arm") or man.get("track") or ""
            endpoint = endpoint or man.get("endpoint_kind") or ""
        except Exception:  # noqa: BLE001
            arm = arm or ""
            endpoint = endpoint or ""
    rounds = sorted((run_dir / "rounds").glob("round_*.transcript.jsonl"))
    if a.round is not None:
        tpath = run_dir / "rounds" / f"round_{a.round:02d}.transcript.jsonl"
    else:
        tpath = rounds[-1] if rounds else run_dir / "rounds" / "round_00.transcript.jsonl"
    resolved_tools = a.tool
    if resolved_tools is None:
        try:
            import yaml

            environment = yaml.safe_load((run_dir / "environment.yaml").read_text()) or {}
            saved = environment.get("resolved_tools")
            resolved_tools = list(saved) if isinstance(saved, list) else None
        except Exception:  # noqa: BLE001 — old runs have no persisted resolved tool set
            resolved_tools = None
    verdict = compute(tpath, run_dir / "submission", arm, endpoint, resolved_tools=resolved_tools)
    print(json.dumps(verdict, indent=2))
    bad = failing_checks(verdict)
    if bad:
        print(f"\n[conformance] NOT CONFORMANT — failing: {', '.join(bad)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
