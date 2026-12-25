"""What counts as the use of a tool, as a finished self-check, and as a change to the submission."""

from __future__ import annotations

import json
import os

import pytest
from merlin_experiments.phase1 import conformance as C
from merlin_experiments.phase1 import conformance_sources as S

ASM = '{\n  "mlir": "llvm.inline_asm \\".insn r 0x7b\\"",\n  "n": 1\n}'
FACTS = """from pathlib import Path
from merlin.targetgen.rtl import facts as F
from rtl_backend import target_profile as profile, derived_levers as levers
f = F.load_facts('fixture')
l = levers(profile('fixture'))
"""


def calls(*commands, output="ok"):
    made = [
        C.ToolCall("Bash", {"command": c} if isinstance(c, str) else c, str(i), True, True, output, 2 * i, 2 * i + 1)
        for i, c in enumerate(commands)
    ]
    return [C.replace(call, python=python) for call, python in zip(made, S.python_text(made))]


# --- a tool behind a broker counts by its answer -------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "python isa_tools.py asm a.s",
        "exec python isa_tools.py asm a.s",
        "uv run python isa_tools.py asm a.s",
        "env -u FOO python isa_tools.py asm a.s",
        "python3 -W ignore -X dev isa_tools.py asm a.s",
        "stdbuf -oL /usr/bin/time -v python isa_tools.py asm a.s",
        "ls *.s | xargs -n1 python isa_tools.py asm",
        "fs=(a.s b.s); python isa_tools.py asm ${fs[0]}",
        "run() { python isa_tools.py asm $1; }; run a.s",
        "out=$(cat <<'X'\nit's here\nX\n); python isa_tools.py asm a.s | tail -5",
        "python -c \"import subprocess; subprocess.run(['python', 'isa_tools.py', 'asm', 'a.s'])\"",
    ],
)
def test_the_answer_counts_however_the_command_is_written(command):
    (call,) = calls(command, output=ASM)
    assert C.used(call, "asm") and C.used(call, "isa")
    assert not C.used(call, "bijection") and not C.used(call, "ladder")


@pytest.mark.parametrize(
    "command, output",
    [
        ("run() { python isa_tools.py asm a.s; }", ""),
        ("if false; then python isa_tools.py asm a.s; fi", ""),
        ("python isa_tools.py --help", "usage: isa_tools.py [-h] {asm,disasm,lint,debug}"),
        ("python isa_tools.py asm missing.s || echo failed", "No such file or directory\nfailed"),
        ("python isa_tools.py asm a.s", '{"error": "asm: unknown mnemonic"}'),
        ("cat isa_tools.py", '        return {"mlir": text, "n": len(rows)}'),
        ("cat cca_contract.py", '            "orphan_routes": report.orphan_routes,\n "ladder_errors": report.x,'),
        ("echo '" + ASM + "'", ASM),
        ("python -c \"if False: check_bijection('t')\"", ""),
        ("python agent_selfcheck.py --attach 1", '{"class_histogram": {"A": 1}, "n_unknown": 0, "rtl_checks": []}'),
    ],
)
def test_a_command_that_ran_nothing_earns_nothing(command, output):
    (call,) = calls(command, output=output)
    assert not any(C.used(call, kind) for kind in ("asm", "isa", "bijection", "ladder"))


def record(root, channel, request, answer, at=None):
    folder = root / channel
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{len(list(folder.iterdir()))}.json"
    (folder / f"req_{name}").write_text(json.dumps(request))
    (folder / f"resp_{name}").write_text(json.dumps(answer))
    if at is not None:
        os.utime(folder / f"req_{name}", (at, at))


def test_a_saved_answer_counts_through_the_brokers_record(tmp_path):
    assert S.times_answered([tmp_path], "isa") is None  # No record was kept, so the calls decide.
    record(tmp_path, ".isa_channel", {"cmd": "asm"}, {"error": "no such mnemonic"})
    record(tmp_path, ".isa_channel", {"cmd": "lint"}, {"findings": []}, at=50)
    assert S.times_answered([tmp_path], "isa") == [50]
    assert S.times_answered([tmp_path], "asm") == []


# --- a library call counts by the Python that ran ------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        f"python3 - <<'PY'\n{FACTS}PY",
        f'python3 -c "\n{FACTS}"',
        f"/bin/bash -lc \"ls; python - <<'PY' 2>&1 | tail -5\n{FACTS}PY\"",
        f"cat > s.py <<'PY'\n{FACTS}PY\npython3 s.py",
        f"exec uv run python -X dev - > out.txt <<'PY'\n{FACTS}PY",
    ],
)
def test_the_python_that_ran_is_seen_in_each_form(command):
    (call,) = calls(command)
    assert C.used(call, "facts") and C.used(call, "levers") and not C.used(call, "scaffold")


def test_a_saved_script_counts_for_the_call_that_runs_it():
    content = {"file_path": "/work/s.py", "content": FACTS}
    used = [
        C.used(call, "facts") for call in calls(content, "cat s.py", "python3 other.py", "cd /work && python3 s.py")
    ]
    assert used == [False, False, False, True]


@pytest.mark.parametrize(
    "command",
    [
        "echo 'from facts import load_facts; load_facts(1)'",
        "true # load_facts('t')",
        "python -c \"print('facts') # load_facts('t')\"",
        'python -c "from facts import load_facts"',
        f"cat > plan.md <<'EOF'\n{FACTS}EOF",
    ],
)
def test_a_mention_of_a_library_call_earns_nothing(command):
    assert not any(C.used(call, "facts") for call in calls(command, "/bin/bash -lc 'cat x && python -c 1'"))


def test_a_failure_that_a_pipe_hides_earns_nothing():
    for error, counts in (("ImportError: x", False), ("BrokenPipeError: [Errno 32] Broken pipe", True)):
        output = f"Traceback (most recent call last):\n{error}"
        (call,) = calls(f"python3 - <<'PY' 2>&1 | head -5\n{FACTS}PY", output=output)
        assert C.used(call, "facts") is counts


# --- a change to the submission ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "mkdir -p submission/pkg && cat > submission/pkg/a.py <<'EOF'\nx = 1\nEOF",
        "cd submission && cat > manifest.yaml <<'EOF'\nx: 1\nEOF",
        "S=/work/space/submission; cp draft.py $S/a.py",
        "ls submission; sed -i s/a/b/ submission/a.py",
        "sed -i.bak s/a/b/ submission/a.py; true",
        "perl -pi -e s/a/b/ submission/a.py",
        "mkdir -p t; rsync -a draft/ submission/; ls submission",
        "mkdir -p tmp && tar -xf a.tar -C submission/",
        "ls submission/; python3 - <<'PY'\nopen('submission/a.py', 'w').write('x')\nPY",
        "python3 -c \"import shutil; shutil.copytree('draft', 'submission/pkg')\"",
        "cat > s.py <<'PY'\nfrom pathlib import Path\nPath('submission/x').write_text('x')\nPY\npython3 s.py",
        "/bin/bash -lc 'cp interface_emit.py submission/parser.py'",
        "python3 - <<'PY'\np = 'submission/a.py'; s = open(p).read()\nopen(p, 'w').write(s)\nPY",
        "python3 - <<'PY'\nfor n in ['submission/a.py']:\n    p = Path(n)\n    p.write_text('x')\nPY",
        "cd submission/pkg && python3 - <<'PY'\nopen('a.py', 'w').write('x')\nPY",
    ],
)
def test_a_change_is_an_edit(command):
    (call,) = calls(command)
    assert S.edits_submission(call, call.python)


@pytest.mark.parametrize(
    "command",
    [
        "ls submission > /dev/null 2>&1; wc -l TASK.md > discovery/size.txt",
        "ls submission/ && cat TASK.md > discovery/t.md",
        "cp -r submission /tmp/backup",
        "du -sh submission/; test -d submission/",
        "mkdir -p scratch; cp submission/README scratch/",
        "cd submission && ls; cd .. && mkdir -p discovery",
        "git diff submission",
        "find submission -name '*.py' | xargs wc -l",
        "python3 -c \"print(open('submission/README.md').read())\"",
        "cat > discovery/plan.md <<'EOF'\nmkdir submission/pkg\nEOF",
        "python3 -c \"import shutil; shutil.copytree('submission', 'variants/next')\"",
        "python3 - <<'PY'\nn = len(open('submission/a.py').read())\nopen('discovery/size', 'w').write(str(n))\nPY",
        "python3 -c \"run(['agent_selfcheck.py', '--submission', 'variants/a']); open('log', 'w')\"",
    ],
)
def test_reading_or_copying_out_is_not_an_edit(command):
    (call,) = calls(command)
    assert not S.edits_submission(call, call.python)


def test_a_file_tool_edits_what_its_path_names():
    note = {"file_path": "/work/discovery/plan.md", "content": "Write submission/manifest.yaml next."}
    source = {"file_path": "/work/submission/a.py", "content": "x = 1"}
    several = {"changes": [{"path": "/work/notes.md"}, {"path": "/work/submission/a.py"}]}
    values = (note, source, several)
    edits = [S.edits_submission(C.ToolCall("Edit", value, "0", True, True, ""), "") for value in values]
    assert edits == [False, True, True]
