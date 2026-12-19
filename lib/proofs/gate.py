"""Axiom gate for lib/proofs: build, then ask Lean which axioms each listed theorem rests on.

A theorem passes only if it exists and depends on nothing beyond Lean's core axioms (propext,
Classical.choice, Quot.sound). sorry, new axioms, native_decide (Lean.ofReduceBool,
Lean.trustCompiler) and bv_decide's per-proof `_native.bv_decide.ax_*` axioms are rejected. The
sources are also scanned for sorry, admit, axiom and native_decide.

    python lib/proofs/gate.py [--json]
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide)\b|^\s*axiom\s", re.MULTILINE)


def lake():
    found = shutil.which("lake") or str(Path.home() / ".elan" / "bin" / "lake")
    if not Path(found).exists():
        sys.exit("lake is unavailable; install elan with the toolchain in lib/proofs/lean-toolchain")
    return found


def scan():
    hits = []
    for path in sorted(ROOT.glob("**/*.lean")):
        if ".lake" in path.parts:
            continue
        text = re.sub(r"/-.*?-/|--[^\n]*", "", path.read_text(), flags=re.DOTALL)
        hits += [f"{path.relative_to(ROOT)}: {m.group(0).strip()}" for m in FORBIDDEN.finditer(text)]
    return hits


def verdict(axioms):
    if axioms is None:
        return "rejected: theorem not found"
    if "sorryAx" in axioms:
        return "rejected: sorry"
    unknown = sorted(set(axioms) - CORE)
    return f"rejected: axioms {unknown}" if unknown else "kernel"


def check(manifest):
    exe = lake()
    started = time.monotonic()
    build = subprocess.run([exe, "build"], cwd=ROOT, text=True, capture_output=True)
    seconds = round(time.monotonic() - started, 2)
    if build.returncode:
        return seconds, [{"theorem": "<build>", "verdict": "rejected: does not build", "detail": build.stdout[-2000:]}]
    rows = []
    for module, theorems in manifest.items():
        query = f"import {module}\n" + "".join(f"#print axioms {t}\n" for t in theorems)
        out = subprocess.run(
            [exe, "env", "lean", "--stdin"], cwd=ROOT, input=query, text=True, capture_output=True, env=os.environ
        ).stdout
        for t in theorems:
            m = re.search(rf"'{re.escape(t)}' depends on axioms: \[([^\]]*)\]", out)
            if m:
                axioms = [a.strip() for a in m[1].split(",") if a.strip()]
            elif f"'{t}' does not depend on any axioms" in out:
                axioms = []
            else:
                axioms = None
            rows.append({"module": module, "theorem": t, "axioms": axioms, "verdict": verdict(axioms)})
    return seconds, rows


def main():
    manifest = json.loads((ROOT / "theorems.json").read_text())
    seconds, rows = check(manifest)
    hits = scan()
    ok = not hits and all(r["verdict"] == "kernel" for r in rows)
    if "--json" in sys.argv:
        print(json.dumps({"ok": ok, "build_seconds": seconds, "theorems": rows, "forbidden": hits}, indent=1))
    else:
        print(f"lake build: {seconds}s")
        for r in rows:
            print(f"{r['verdict']:<28} {r['theorem']}  {r.get('axioms') or ''}")
        for h in hits:
            print(f"forbidden token: {h}")
        print("gate:", "pass" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
