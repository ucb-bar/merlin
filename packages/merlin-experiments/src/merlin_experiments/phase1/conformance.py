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

import ast
import hashlib
import importlib.util
import json
import shlex
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from . import conformance_rules as rules
from . import conformance_shell as shell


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
    execution_context: dict | None = None
    discovery_calls: frozenset[str] | None = None
    source_attribution: str | None = None
    source_mutation: bool = False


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
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    execution_context = init.get("conformance_context")
    # Clients without a bound context still record the directory they were started in.
    workspace = (
        execution_context.get("workspace") if isinstance(execution_context, dict) else None
    ) or init.get("cwd")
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
                        execution_context=(execution_context if isinstance(execution_context, dict)
                                           or execution_context is None else {"invalid": True}),
                    )
                )
    from . import conformance_sources as sources

    out = [replace(call, execution_context=sources.validate_context(call.execution_context)) for call in out]
    attributed = sources.attribute(out, unwrap=_unwrap_shell, tokenize=_shell_tokens)
    return [replace(call, discovery_calls=frozenset().union(*(
        sources.discovery(source, {**(call.execution_context or {}), "workspace": workspace,
                                   "command_cwd": evidence.cwd})
        for source in evidence.sources
    )), source_attribution=evidence.reason, source_mutation=any(
        sources.mutates_submission(source)
        for source in evidence.sources
    )) for call, evidence in zip(out, attributed)]


def _command_text(call: ToolCall) -> str:
    return str(call.input.get("command") or call.input.get("cmd") or "")


def _ran_script(call: ToolCall, script: str, *subcommands: str) -> bool:
    """A successful call that runs ``script SUBCOMMAND``, wherever it sits in a composed command."""
    if not call.succeeded:
        return False
    runs = (shell.script_arguments(command, script) for command in shell.commands(_command_text(call)))
    return any(arguments and arguments[0] in subcommands for arguments in runs)


def _shell_tokens(command: str) -> list[str]:
    """Tokenize one simple shell command, stripping unquoted comments.

    Evidence commands deliberately reject shell composition.  That makes ``true # derived_levers(...)``
    and ``echo 'load_facts(...)'`` data, not executable API evidence, while quoted Python ``-c`` source
    remains one token.
    """
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return []


#: Executables that write.
_MUTATING_EXECUTABLES = {"cp", "mv", "install", "mkdir", "touch", "rm", "tee", "truncate", "patch"}


_SHELL_WRAPPERS = {"bash", "sh", "zsh", "dash", "ksh"}


def _unwrap_shell(command: str, depth: int = 0) -> str:
    """Return the command a ``bash -lc "<command>"`` wrapper actually runs.

    Agents routinely wrap their work this way (the codex driver emits ``/bin/bash -lc`` for every
    call), so a matcher that reads only the outer argv sees a shell, never the Python inside it."""
    if depth > 3:
        return command
    tokens = _shell_tokens(command)
    if len(tokens) < 3 or Path(tokens[0]).name not in _SHELL_WRAPPERS:
        return command
    for i, tok in enumerate(tokens[1:-1], start=1):
        if tok.startswith("-") and tok.endswith("c"):
            return _unwrap_shell(tokens[i + 1], depth + 1)
    return command


def _python_fragments(call: ToolCall) -> tuple[str, ...]:
    """Every inline Python source the command runs; a quoted or echoed mention is not one."""
    return shell.python_sources(_command_text(call))


def _qualname(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _qualname(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _python_call_names(call: ToolCall) -> tuple[str, ...]:
    """Qualified names of every Python call the command actually executes (all fragments)."""
    names: list[str] = []
    for source in _python_fragments(call):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        names += [_qualname(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    return tuple(names)


def _call_index(calls: list[ToolCall], predicate) -> int | None:
    return next((i for i, call in enumerate(calls) if call.succeeded and predicate(call)), None)


def _literal_string_list(text: str) -> list[str] | None:
    """Find a printed non-empty Python list/tuple/set of strings in a tool result."""
    candidates = [text.strip(), *(line.strip() for line in reversed(text.splitlines()))]
    # EVERY BALANCED BRACKETED REGION, not the span from the first "[" to the last "]". That span is a
    # single candidate that silently swallows everything between two commands' outputs: measured
    # 2026-09-05 on gemmini arm-4 g4p1, `derived_levers` printed a clean 7-string list and the agent
    # went on, in the SAME composed command, to print a facts blob ending in another "]" -- so the
    # span ran from the levers list through the facts JSON, parsed as nothing, and the corroboration
    # returned None for work that had plainly happened. Scanning each balanced region instead means an
    # extra bracket later in the output cannot hide an earlier valid list.
    depth, opened = 0, -1
    for pos, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                opened = pos
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
            if depth == 0 and opened >= 0:
                candidates.append(text[opened : pos + 1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            value = ast.literal_eval(candidate)
        except (ValueError, SyntaxError):
            continue
        if (
            isinstance(value, (list, tuple, set))
            and value
            and all(isinstance(item, str) and item.strip() for item in value)
        ):
            return list(value)
    return None


def _derived_levers_evidence(call: ToolCall) -> bool:
    return "derived" in _discovery_calls(call)


def _rtl_facts_evidence(call: ToolCall) -> bool:
    """Successful attributed selected API execution; printing the complete facts is unnecessary."""
    return "facts" in _discovery_calls(call)


def _scaffold_generator_evidence(call: ToolCall) -> bool:
    return "scaffold" in _discovery_calls(call)


def _discovery_calls(call: ToolCall) -> frozenset[str]:
    if call.discovery_calls is not None:
        return call.discovery_calls
    from . import conformance_sources as sources

    evidence = sources.attribute([call], unwrap=_unwrap_shell, tokenize=_shell_tokens)[0]
    return frozenset().union(*(sources.discovery(source, {
        **(sources.validate_context(call.execution_context) or {}), "command_cwd": evidence.cwd,
    }) for source in evidence.sources))


def _cca_evidence(call: ToolCall, *, script: str, subcommand: str, api: str) -> bool:
    discovery = "cca_bijection" if api == "check_bijection" else "cca_ladder"
    if discovery in _discovery_calls(call):
        return True
    return _ran_script(call, script, subcommand)


def _cca_ran(calls: list[ToolCall], *, script: str, subcommand: str, api: str) -> bool:
    """The contract tool ran at some point; unlike startup discovery, its order and form are free."""
    return any(
        _cca_evidence(call, script=script, subcommand=subcommand, api=api)
        or (call.succeeded and any(name.rpartition(".")[2] == api for name in _python_call_names(call)))
        for call in calls
    )


def _names_submission(word: str) -> bool:
    """The word is a path at or below ``submission``, or assigns one (``S=submission``, ``--out=submission/x``)."""
    return "submission" in Path(word.rpartition("=")[2]).parts


def _submission_mutation(call: ToolCall) -> bool:
    """Conservative first-authoring boundary used by Arm4's discovery-before-edit requirement."""
    if call.source_mutation:
        return True
    name = call.name.lower().split(".")[-1]
    target_text = " ".join(
        str(call.input.get(k) or "") for k in ("file_path", "path", "patch", "content", "new_string", "_raw")
    )
    targets_submission = "submission/" in target_text or "/submission/" in target_text
    if targets_submission and name in {"write", "edit", "multiedit", "write_file", "apply_patch"}:
        return True

    text = _command_text(call)
    commands = shell.commands(text)
    if not commands:
        return "submission" in text  # Nothing unprovable is waved through.
    words = [word for command in commands for word in (*command.words, *command.writes)]
    if "submission/" not in text and not any(_names_submission(word) for word in words):
        return False
    moved = any(command.program == "cd" for command in commands)

    def in_submission(path: str) -> bool:
        if path == "/dev/null":
            return False
        return _names_submission(path) or "$" in path or (moved and not path.startswith("/"))

    # A command that only mentions the tree is not an edit: `ls submission 2>/dev/null` is typically an
    # author's first call, and reading it as one makes the order rule impossible to satisfy.
    for command in commands:
        if any(in_submission(path) for path in command.writes):
            return True
        argv = command.argv
        if (command.program in _MUTATING_EXECUTABLES or (command.program == "sed" and "-i" in argv)) and any(
            in_submission(word) for word in argv[1:]
        ):
            return True
    from . import conformance_sources as sources

    if any(sources.mutates_submission(source) for source in _python_fragments(call)):
        return True
    if len(commands) > 1:
        return False
    names = _python_call_names(call)
    if any(
        name.endswith((".write_text", ".write_bytes", ".mkdir", ".unlink", ".rename"))
        or name in {"write_text", "write_bytes", "mkdir", "unlink", "rename", "open"}
        for name in names
    ):
        return True
    # Unknown commands touching the answer tree fail closed.  These are the simple readers/checkers the
    # workflow legitimately runs before authoring; everything else establishes the edit boundary.
    return commands[0].program not in {
        "cat",
        "jq",
        "grep",
        "rg",
        "head",
        "tail",
        "sed",
        "awk",
        "ls",
        "find",
        "stat",
        "file",
        "wc",
        "diff",
        "python",
        "python3",
        "isa_tools.py",
        "agent_selfcheck.py",
    }


def _rtl_checks_read(calls: list[ToolCall]) -> bool:
    """Prove that the final authoring round read the RTL feedback produced by the harness.

    ``qa/verdict.json`` is the only allowed arm-4 readback surface.  A successful ``jq``/Python command
    that explicitly selects ``rtl_checks`` is sufficient.  A whole-file read (``cat``/Read) is credited
    only when its persisted result contains the block, so reading a missing/stale verdict cannot pass.
    """
    for call in calls:
        if not call.succeeded:
            continue
        name = call.name.lower().split(".")[-1]
        command = str(call.input.get("command") or call.input.get("cmd") or "")
        ex = command.lower()
        file_path = str(call.input.get("file_path") or call.input.get("path") or "").lower()
        addresses_verdict = "qa/verdict.json" in ex or "qa/verdict.json" in file_path
        if not addresses_verdict:
            continue
        # Direct file-read tools are evidence.  Shell evidence must be one simple read operation; echo,
        # comments and composed commands cannot turn a fabricated string into readback evidence.
        direct_read = name in {"read", "read_file", "open_file"}
        readers = {"cat", "jq", "grep", "rg", "head", "tail", "sed", "awk", "python", "python3"}
        reader = next((c.program for c in shell.commands(command) if c.program in readers), None)
        shell_read = reader is not None
        if not direct_read and not shell_read:
            continue
        if shell_read and reader in {"python", "python3"}:
            calls_in_source = _python_call_names(call)
            if not any(name == "open" or name.endswith((".read_text", ".read_bytes")) for name in calls_in_source):
                continue
        result = call.result_text.strip()
        # jq/awk may print just the selected list (without its key); require a non-empty structured
        # readback.  Whole-file reads must visibly contain the exact key, not ``rtl_checks_error``.
        if (
            reader in {"jq", "awk", "python", "python3"}
            and "rtl_checks" in ex
            and result.lower() not in {"", "null", "none", "[]", "{}"}
        ):
            return True
        result_lower = result.lower()
        if '"rtl_checks"' in result_lower or "'rtl_checks'" in result_lower:
            return True
        # A loop that prints every key of the verdict shows it unquoted: `rtl_checks : [...]`.
        if any(line.partition(":")[0].strip() == "rtl_checks" for line in result_lower.splitlines()):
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


def _full_selfcheck(calls: list[ToolCall], channels: Iterable[Path] = ()) -> bool:
    """Did the agent run the self-check over the WHOLE capsule set?

    This is a workflow check, so it reads the INVOCATION and the fact that a real report came back --
    deliberately NOT the exit status. ``agent_selfcheck.py`` exits non-zero whenever ``all_pass`` is
    false, so gating on success made this a restatement of the score: a run could satisfy it only by
    already passing every capsule, and every partial run was marked non-conformant for a workflow step
    it had in fact performed 76 times (measured, atlas arm-4, 2026-09-04). Forgery is still excluded,
    because a fabricated echo does not produce a capsule report.
    """
    from .conformance_selfcheck import all_invocation, answered_all_request, completed_all_request

    if completed_all_request(calls, tokenize=_shell_tokens) or answered_all_request(calls, channels):
        return True
    for call in calls:
        if not call.result_present:
            continue
        if all_invocation(call, tokenize=_shell_tokens) and _is_selfcheck_report(call.result_text):
            return True
        # the bedrock self_check tool: default (no capsules key) or an explicit "all"
        if call.name == "self_check" and call.input.get("capsules") in (None, "", "all"):
            return True
    return False


def _is_selfcheck_report(result: str) -> bool:
    """A real capsule report came back -- the per-capsule totals the grader itself emits."""
    body = result.lower()
    return "n_capsules" in body and ("n_passed" in body or "all_pass" in body)


def _selfcheck_channels(tpath: Path, sub_dir: Path) -> tuple[Path, ...]:
    """Where the self-check broker's answers are: the live workspace, or the copy a finished run retains."""
    return (
        sub_dir.parent / ".qa_channel",
        tpath.parent.parent / "agent_evidence_snapshot" / ".qa_channel",
    )


def _startup_preceded_editing(calls: list[ToolCall], startup: tuple[int | None, ...]) -> bool:
    """Every startup call ran, and had finished when the first change to the submission began."""
    if any(index is None for index in startup):
        return False
    first_edit = next((call for call in calls if _submission_mutation(call)), None)
    if first_edit is None:
        return True
    return first_edit.start_event is not None and all(
        calls[i].end_event is not None and calls[i].end_event < first_edit.start_event for i in startup
    )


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

    bijection = {"script": "cca_contract.py", "subcommand": "check-bijection", "api": "check_bijection"}
    ladder = {"script": "action_catalog.py", "subcommand": "escalation-ladder", "api": "escalation_ladder"}
    derived_idx = _call_index(calls, _derived_levers_evidence)
    facts_idx = _call_index(calls, _rtl_facts_evidence)
    scaffold_idx = _call_index(calls, _scaffold_generator_evidence)
    bijection_idx = _call_index(calls, lambda call: _cca_evidence(call, **bijection))
    ladder_idx = _call_index(calls, lambda call: _cca_evidence(call, **ladder))
    startup = (bijection_idx, ladder_idx, derived_idx, facts_idx, scaffold_idx)
    observed = {
        # Only an arm that wrote Python can have written a regex in it.
        "no_regex_ok": False if regex_scan_error else (not regex_hits) if has_py else None,
        "isa_tools_used": any(_ran_script(call, "isa_tools.py", "asm", "disasm", "lint", "debug") for call in calls),
        "asm_used": any(_ran_script(call, "isa_tools.py", "asm") for call in calls),
        "cca_used": _cca_ran(calls, **bijection) and _cca_ran(calls, **ladder),
        "full_selfcheck": _full_selfcheck(calls, _selfcheck_channels(tpath, sub_dir)),
        # A partial RTL surface is a malformed EL4 treatment, not EL3. Fail closed so
        # removing one of the two grants cannot silently downgrade its contract.
        "arm4_toolset_complete": tools is not None and rules.RTL_TOOLS <= tools,
        "rtl_derived_levers_used": derived_idx is not None,
        "rtl_facts_used": facts_idx is not None,
        "scaffold_generators_used": scaffold_idx is not None,
        "rtl_checks_read": _rtl_checks_read(calls) or (False if _rtl_checks_arrived(tpath) else None),
        "arm4_cca_bijection_used": bijection_idx is not None,
        "arm4_cca_escalation_ladder_used": ladder_idx is not None,
        rules.ORDER_CHECK: _startup_preceded_editing(calls, startup),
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
        "discovery_source_attribution": dict(Counter(call.source_attribution or "attributed" for call in calls)),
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
