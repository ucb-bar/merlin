"""Which commands a composed shell call runs, and which text only looks like one."""

from __future__ import annotations

import pytest
from merlin_experiments.phase1 import conformance_shell as shell


def ran(text, script="tool.py"):
    runs = (shell.script_arguments(command, script) for command in shell.commands(text))
    return [arguments for arguments in runs if arguments is not None]


@pytest.mark.parametrize(
    "text",
    [
        "python3 tool.py go x",
        "python3 -u ./bin/tool.py go x",
        "/bin/bash -lc 'python3 tool.py go x'",
        "W=/work; cd $W && env A=1 timeout 60 python3 tool.py go x 2>&1 | tail -3",
        "for n in a b; do\n  python3 tool.py go x > out_$n.txt &\ndone; wait",
        "id=$(python3 tool.py go x | grep -o 'attach [^ ]*')",
        'echo "started $(python3 tool.py go x)"',
        "(cd sub; python3 tool.py go x)",
        "if true; then python3 tool.py go x; fi",
        "cat > notes.txt <<'EOF'\nplain text\nEOF\npython3 tool.py go x",
        "python3 -m tool go x",
    ],
)
def test_reads_the_command_inside_a_composition(text):
    assert ran(text) == [["go", "x"]]


@pytest.mark.parametrize(
    "text",
    [
        "echo python3 tool.py go x",
        "echo 'a; python3 tool.py go x'",
        "true # python3 tool.py go x",
        "cat > notes.txt <<'EOF'\npython3 tool.py go x\nEOF",
        "grep -n 'python3 tool.py go x' TASK.md",
        "cat tool.py | head -150",
        "run() { python3 tool.py go x; }",
        "echo 'unterminated ; python3 tool.py go x",
        "echo \\; python3 tool.py go x",
    ],
)
def test_text_is_not_a_command(text):
    assert ran(text) == []


def test_redirect_targets_exclude_descriptor_copies():
    (command,) = shell.commands("ls a b 2>&1 >out.txt 2>/dev/null")
    assert command.words == ["ls", "a", "b"]
    assert command.writes == ["out.txt", "/dev/null"]


def test_python_sources_cover_inline_and_heredoc_programs():
    text = "python3 -c 'a()' && python3 - <<'PY'\nb()\nPY\necho \"python3 -c 'c()'\""
    assert shell.python_sources(text) == ("a()", "b()")
