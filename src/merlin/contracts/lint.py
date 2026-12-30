"""Python checks for the six authored views. No package import or user mypy plugins."""

import os
import subprocess
import sys
from pathlib import Path


def check_python(directory: Path) -> None:
    root = directory.resolve()
    source = Path(__file__).resolve().parents[2]
    search = str(root.parent)
    checks = (
        ("ruff", "check", "--isolated", "--no-cache", "--select", "E4,E7,E9,F,B006,B008,B023,RUF012"),
        ("mypy", "--config-file", os.devnull, "--cache-dir", os.devnull, "--explicit-package-bases", "--follow-imports=silent",
         "--strict", "--disallow-any-explicit", "--disallow-any-decorated", "--show-error-codes"),
    )
    errors = []
    for command in checks:
        proc = subprocess.run([sys.executable, "-m", *command, str(root)], text=True,
                              cwd=source, env={**os.environ, "MYPYPATH": search},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            if "No module named" in proc.stdout:
                raise ValueError(f"{command[0]} unavailable. Install merlin[spec] for Python lint.")
            errors.append(proc.stdout.rstrip())
    if errors:
        raise ValueError("\n".join(errors))
