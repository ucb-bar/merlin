"""What shows that an author used a tool: the tool's own answer, or else the Python text that ran.

The broker of a tool records every request and answer in a channel. Where that record exists, it decides, so it
does not matter how the shell command is written, and a command that names a tool without running it earns
nothing. Without the record, the tool's answer in the output of a call counts. Library calls leave no record, so
for them the Python that ran must import and call the function. None of this resists an author who forges a
transcript.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path, PurePath

#: Per brokered tool: its channel, the request commands, and the key sets that only its answers have.
BROKERED = {
    "asm": (".isa_channel", ("asm",), ({"mlir", "n"}, {"words", "word_lines"})),
    "isa": (
        ".isa_channel",
        ("asm", "disasm", "lint", "debug"),
        (
            {"mlir", "n"},
            {"words", "word_lines"},
            {"instructions", "classes"},
            {"records", "n"},
            {"findings", "class_histogram", "capability_utilization"},
            {"findings", "formatted", "coverage"},
        ),
    ),
    "bijection": (".cca_channel", ("check_bijection",), ({"orphan_routes", "ladder_errors"},)),
    "ladder": (".cca_channel", ("escalation_ladder",), ({"target_seam", "forkable_now"},)),
}
#: Per library call: words that name its module, and its functions.
LIBRARY = {
    "bijection": (("cca_contract",), ("check_bijection",)),
    "ladder": (("action_catalog",), ("escalation_ladder",)),
    "facts": (("facts",), ("load_facts",)),
    "levers": (("rtl_backend",), ("derived_levers",)),
    "scaffold": (
        ("targetgen.generate", "from generate", "import generate"),
        ("generate", "generate_skeleton", "emit_contracts"),
    ),
}
_DATA = ("[", "{", '"', "'", "-", "true", "false", "null", "True", "False", "None")
#: Python that writes: the marks that follow the path, those that it follows, and those that take it second.
_AFTER_PATH = (".write_text(", ".write_bytes(", ".mkdir(", ".unlink(", ".touch(", ",'w", ",'a", "mode='w", "mode='a")
_BEFORE_PATH = ("makedirs(", "rmtree(", "os.remove(")
_TO_SECOND = ("copy(", "copy2(", "copyfile(", "copytree(", "move(", "rename(", "replace(")
#: Programs that change what their last argument names, and those that change any path they are given.
_TO_LAST = {"cp", "mv", "install", "rsync", "ln"}
_TO_ANY = {"mkdir", "touch", "rm", "tee", "truncate", "patch", "tar", "unzip", "dd", "apply"}


def execution_context(workspace, target, selected_facts, aliases=()):
    """Bind existing admitted runtime inputs before the client starts; expose metadata only."""
    facts = None
    if selected_facts is not None:
        selected = Path(selected_facts)
        digest = hashlib.sha256(selected.read_bytes()).hexdigest()
        paths = []
        for path in (selected, *map(Path, aliases)):
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                paths.append(str(path.absolute()))
        facts = {"sha256": digest, "paths": sorted(set(paths))}
    return {
        "schema": "merlin.phase1.conformance_execution.v1",
        "workspace": str(Path(workspace).absolute()),
        "target": target,
        "selected_facts": facts,
    }


def command_text(call):
    """The command, without the ``bash -lc`` that some clients put around it."""
    text = str(call.input.get("command") or call.input.get("cmd") or "")
    try:
        words = shlex.split(text) if text.partition(" ")[0].endswith("sh") else []
    except ValueError:
        words = []
    return words[2] if len(words) == 3 and words[1] in {"-c", "-lc"} else text


def shows_answer(call, kind):
    """The output holds this tool's answer: its keys with data after them, as opposed to source code."""

    def key(name):
        values = [part.lstrip() for quote in "\"'" for part in call.result_text.split(f"{quote}{name}{quote}:")[1:]]
        return any(value.startswith(_DATA) or value[:1].isdigit() for value in values)

    text = command_text(call)
    return any(all(key(name) and f'"{name}":' not in text for name in keys) for keys in BROKERED[kind][2])


def _json(text):
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def answered(roots, channel):
    """``(request, answer, time asked)`` for every request below ``roots`` that this broker answered."""
    for root in roots:
        for path in sorted((Path(root) / channel).glob("resp_*.json")):
            request = path.with_name("req_" + path.name.removeprefix("resp_"))
            if request.is_file():
                yield (
                    _json(request.read_text(errors="replace")),
                    _json(path.read_text(errors="replace")),
                    (request.stat().st_mtime),
                )


def times_answered(roots, kind):
    """When the author asked each request of this kind that got an answer; None if no such record was kept."""
    channel, commands, _ = BROKERED.get(kind, (None, (), ()))
    if channel is None or not any((Path(root) / channel).is_dir() for root in roots):
        return None
    return [
        asked
        for request, answer, asked in answered(roots, channel)
        if request.get("cmd") in commands and answer and not answer.get("error")
    ]


def full_report(body):
    """A finished self-check of the whole core suite. It may have failing capsules."""
    rows = body.get("per_capsule")
    return (
        body.get("scope") == "all"
        and body.get("suite") in {None, "core"}
        and not body.get("error")
        and not body.get("partial")
        and isinstance(rows, list)
        and len(rows) == body.get("n_capsules") == body.get("n_result_rows", len(rows)) > 0
    )


def shows_full_report(call):
    text = call.result_text
    starts = [0, *(i + 1 for i, char in enumerate(text) if char == "\n")]
    for start in starts:
        if text.startswith("{", start):
            try:
                body, _ = json.JSONDecoder().raw_decode(text, start)
            except ValueError:
                continue
            if full_report(body):
                return True
    return False


def _split_heredocs(text):
    """The command lines without heredoc bodies, and each body with the line that opens it."""
    lines, outer, bodies = text.splitlines(), [], []
    while lines:
        line = lines.pop(0)
        outer.append(line)
        _, opened, rest = line.partition("<<")
        if opened and rest.lstrip("-").strip() and not rest.startswith("<"):
            end, body = rest.lstrip("-").split()[0].strip("'\";)&|"), []
            while lines and lines[0].strip() != end:
                body.append(lines.pop(0))
            lines[:1] = []
            bodies.append((line, "\n".join(body)))
    return outer, bodies


def python_text(calls):
    """For each call, the Python it ran: heredocs, ``-c`` text, and scripts that the author had saved."""
    saved, out = {}, []
    for call in calls:
        if isinstance(call.input.get("content"), str) and call.input.get("file_path"):
            saved[PurePath(str(call.input["file_path"])).name] = call.input["content"]
        outer, bodies = _split_heredocs(command_text(call))
        for line, body in bodies:
            if "python" not in line:
                targets = (word.strip("'\";") for after in line.split(">")[1:] for word in after.split()[:1])
                saved.update((PurePath(target).name, body) for target in targets)
        ran = [body for line, body in bodies if "python" in line]
        for at, line in enumerate(outer):
            if "python" in line:
                names = {PurePath(word.strip("'\";)")).name for word in line.split()}
                ran += [body for name, body in saved.items() if name in names]
                if " -c" in line:
                    ran.append("\n".join(outer[at:]))
        out.append("\n".join(ran))
    return out


def makes_call(source, kind):
    """``source`` imports the library function and calls it, under its own name or another one."""
    modules, functions = LIBRARY[kind]
    if "import" not in source or not any(module in source for module in modules):
        return False
    names = [name for name in functions if name in source]
    names += [part.split()[0].strip(",;()\"'") for name in names for part in source.split(f"{name} as ")[1:]]
    return any(f"{name}(" in source for name in names)


def names_submission(word):
    """The word is a path at or below ``submission``, or assigns one (``S=submission``, ``--out=submission/x``)."""
    return "submission" in PurePath(word.rpartition("=")[2]).parts


def _statements(line):
    """The words of each simple command on the line."""
    try:
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:  # A quote that spans lines.
        words = line.split()
    statements = [[]]
    for word in words:
        if word and set(word) <= set(";&|()") and word != "&":
            statements.append([])
        else:
            statements[-1].append(word)
    return statements


def _packed(text):
    return text.replace(" ", "").replace('"', "'")


def _python_edits(source):
    """The Python writes to a path that it spells with ``submission``, also through variables."""
    names = set()

    def below(text):
        words = "".join(char if char.isalnum() or char == "_" else " " for char in text).split()
        return "submission" in words or not names.isdisjoint(words)

    for line in source.replace("--submission", "").replace(";", "\n").splitlines():
        packed = _packed(line)
        if (
            any(below(packed.partition(mark)[0]) for mark in _AFTER_PATH if mark in packed)
            or any(below(packed.partition(mark)[2]) for mark in _BEFORE_PATH)
            or any(below(packed.partition(mark)[2].partition(",")[2]) for mark in _TO_SECOND if "shutil" in source)
        ):
            return True
        name, _, value = line.partition(" in " if line.lstrip().startswith("for ") else "=")
        if below(value) and not value.startswith("="):
            names.update(name.replace(",", " ").split())
    return False


def edits_submission(call, python):
    """The call changes ``submission/``. Reading or listing it is not a change."""
    changes = [call.input, *(call.input.get("changes") or ())]
    target = " ".join(
        str(change.get(key) or "") for change in changes for key in ("file_path", "path", "patch", "_raw")
    )
    if call.name.lower().rpartition(".")[2] in {"write", "edit", "multiedit", "write_file", "apply_patch"}:
        return "submission/" in target
    if _python_edits(python):
        return True
    inside, variables = False, []

    def below(word):
        return names_submission(word) or word.startswith(tuple(variables)) or (inside and not word.startswith("/"))

    for words in (words for line in _split_heredocs(command_text(call))[0] for words in _statements(line)):
        variables += [
            mark + word.partition("=")[0]
            for word in words
            if "=" in word and names_submission(word)
            for mark in ("$", "${")
        ]
        programs = {PurePath(word).name for word in words}
        if words[:1] == ["cd"]:
            inside = len(words) > 1 and ".." not in words[1] and below(words[1])
        elif inside and python and any(mark in _packed(python) for mark in _AFTER_PATH):
            return True
        elif any(set(word) <= set("&>") and ">" in word and below(target) for word, target in zip(words, words[1:])):
            return True
        elif programs & _TO_LAST and below(words[-1]):
            return True
        elif programs & _TO_ANY or (
            programs & {"sed", "perl"} and any(word[:1] == "-" and "i" in word.partition(".")[0] for word in words)
        ):
            if any(below(word) for word in words[1:] if word[:1] != "-" or "=" in word):
                return True
    return False
