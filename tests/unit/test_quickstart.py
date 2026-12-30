"""Run the published CPU quickstart and compare the documented placements."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_cpu_quickstart(tmp_path):
    guide = (ROOT / "docs/get-started.md").read_text()
    commands = re.findall(r"^```sh\n(.*?)^```", guide, re.MULTILINE | re.DOTALL)
    quickstart, checkout, change, _uv, pip, inspect, lower = commands
    assert quickstart == "uv run examples/quickstart.py\n"
    assert checkout.endswith(quickstart)
    assert pip.endswith("python examples/quickstart.py\n")
    assert quickstart in (ROOT / "README.md").read_text()
    (summary,) = re.findall(r"^```text\n(.*?)^```", guide, re.MULTILINE | re.DOTALL)

    # CI exercises uv independently. Here reuse pytest's interpreter and test paths with spaces.
    out = tmp_path / "first run"

    def example(command):
        args = shlex.split(command.removeprefix("uv run "))
        return subprocess.check_output(
            [sys.executable, *args, "--out", str(out)], text=True, cwd=ROOT
        )

    assert summary in example(quickstart)
    assert "matmul_1    gemmini   host" in example(change)
    sites = json.loads((out / "host/forward/placement.json").read_text())["sites"]
    assert [site["placed"] for site in sites] == ["host", "host", "gemmini"]

    def cli(command):
        args = shlex.split(command.replace("\\\n", "").removeprefix("merlin "))
        if "--out" in args:
            args[args.index("--out") + 1] = str(tmp_path / "cli")
        return subprocess.check_output(
            [sys.executable, "-m", "merlin.cli", *args], text=True, cwd=ROOT
        )

    assert json.loads(cli(inspect))["target"] == "gemmini"
    assert "bit-exact" in cli(lower)
    run = tmp_path / "cli/forward"
    check = json.loads((run / "lowering.json").read_text())["check"]["final"]
    assert check["ok"] and check["outputs_bit_exact"] == [True]
    assert (run / "placement.json").read_bytes() == (out / "default/forward/placement.json").read_bytes()


def test_command_reference_covers_the_cli():
    from merlin.cli import GROUPS

    reference = (ROOT / "docs/commands.md").read_text()
    commands = re.findall(r"^\| `merlin (\w+)` \|", reference, re.MULTILINE)
    assert sorted(commands) == sorted(GROUPS)
