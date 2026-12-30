"""Build the Lean proofs that sit beside Merlin's Python and check them against theorems.json.

The Lake project is generated under out/build/proofs; nothing it needs or makes is kept in the repository.
A theorem passes when it exists, says exactly what theorems.json records, and rests only on Lean's core axioms.

    python -m merlin.verification.proofs            check
    python -m merlin.verification.proofs --accept   record the current statements, for a person to review in the diff
"""

import fcntl
import json
import re
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path

from merlin.common.paths import build_dir

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SOURCES = {"target": REPO / "lib/transformations", "commands": REPO / "src/merlin/compiler/schedule",
           "verification": REPO / "src/merlin"}
#: Programs in this folder, each with the proof that it is built with: the passes on JSON cases, for tests; the judge of whole programs.
PROGRAMS = {"model": (), "judge": ("+verification.whole_program_proof",)}
CORE = {"propext", "Classical.choice", "Quot.sound"}
MARK = "=== "


def installed():
    """The lake executable, or None."""
    found = shutil.which("lake") or str(Path.home() / ".elan/bin/lake")
    return found if Path(found).exists() else None


def lake():
    return installed() or sys.exit("Lean is not installed; see https://lean-lang.org/install")


def project():
    """Write the generated Lake project and return its folder."""
    root = Path(build_dir()) / "proofs"
    root.mkdir(parents=True, exist_ok=True)
    # This folder is inside ``verification`` and holds a program, not a library module.
    globs = {name: [f"{name}.+"] for name in SOURCES}
    globs["verification"] = [f"verification.{path.stem}" for path in sorted(HERE.parent.glob("*.lean"))]
    libraries = "".join(f'\n[[lean_lib]]\nname = "{name}"\nsrcDir = "{source}"\nglobs = {json.dumps(globs[name])}\n'
                        for name, source in SOURCES.items())
    text = (f'name = "merlin_proofs"\ndefaultTargets = {json.dumps([*SOURCES, *PROGRAMS])}\n{libraries}'
            + "".join(f'\n[[lean_exe]]\nname = "{name}"\nsrcDir = "{HERE}"\n' for name in PROGRAMS))
    for name, content in (("lakefile.toml", text), ("lean-toolchain", (HERE / "lean-toolchain").read_text())):
        if not (root / name).exists() or (root / name).read_text() != content:
            (root / name).write_text(content)
    return root


def build(*targets):
    """Build ``targets``, or every proof and program. One build at a time, since they share the folder."""
    root = project()
    with open(root / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = subprocess.run([lake(), "build", *targets], cwd=root, text=True, capture_output=True)
    return root, "" if done.returncode == 0 else (done.stdout + done.stderr)[-1500:]


@cache
def program(name):
    """The path of one of the ``PROGRAMS``, built with its proof."""
    root, failure = build(name, *PROGRAMS[name])
    if failure:
        raise RuntimeError(f"the Lean program {name} does not build: {failure}")
    return root / ".lake/build/bin" / name


def inspect(root, module, theorems):
    """Lean's own answer for each theorem: its full statement and the axioms it rests on."""
    query = f"import {module}\nset_option pp.fullNames true\nset_option format.width 100\n" + "".join(
        f'#eval IO.println "{MARK}{name}"\n#check @{name}\n#print axioms {name}\n' for name in theorems)
    out = subprocess.run([lake(), "env", "lean", "--stdin"], cwd=root, input=query, text=True, capture_output=True).stdout
    answers = {}
    for part in re.sub(r"^<stdin>:\d+:\d+: (info: )?", "", out, flags=re.M).split(MARK)[1:]:
        name, _, body = part.partition("\n")
        statement, _, axioms = body.partition(f"'{name}' ")
        used = re.search(r"depends on axioms: \[([^\]]*)\]", axioms)
        answers[name] = None if re.search(r"\berror:", body) or not axioms else (
            " ".join(statement.split()), {a.strip() for a in used[1].split(",")} if used else set())
    return answers


def check(manifest):
    root, failure = build()
    if failure:
        return [("build", f"does not build: {failure}")], {}
    problems, current = [], {}
    for module, theorems in manifest.items():
        answers = inspect(root, module, theorems)
        for name, recorded in theorems.items():
            if not answers.get(name):
                problems.append((name, "missing"))
                continue
            statement, axioms = answers[name]
            current.setdefault(module, {})[name] = statement
            if axioms - CORE:
                problems.append((name, f"rests on {sorted(axioms - CORE)}"))
            if statement != recorded:
                problems.append((name, "statement changed"))
    return problems, current


def main():
    path = HERE / "theorems.json"
    manifest = json.loads(path.read_text())
    problems, current = check(manifest)
    if "--accept" in sys.argv:
        problems = [p for p in problems if p[1] != "statement changed"]
        if not problems:
            path.write_text(json.dumps(current, indent=1, ensure_ascii=False) + "\n")
    for name, reason in problems:
        print(f"{name}: {reason}")
    print(f"{sum(map(len, manifest.values()))} theorems, {len(problems)} problems")
    return bool(problems)
