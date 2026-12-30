"""Generate editor support from the checked ISA without changing the six sources."""

import ast
import json
import keyword
import os
import sys
from pathlib import Path

from .authored import bundled
from .io import load_design
from .model import Design


def field_stubs(design: Design) -> str:
    """A Python namespace per instruction, with nested classes for alternative payloads."""
    lines = ["from merlin.contracts.formulas import Formula", ""]

    def identifier(name: str) -> str:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"cannot expose {name!r} as a Python attribute")
        return name

    def fields(names: list[str], indent: str) -> None:
        for name in dict.fromkeys(names):
            lines.append(f"{indent}{identifier(name)}: Formula")
        if not names:
            lines.append(indent + "...")

    for op in design.isa["instructions"]:
        lines.append(f"class {identifier(op['id'])}:")
        payloads = op.get("payloads", ())
        if not payloads:
            fields([f["name"] for f in op["operands"]], "    ")
        for form in payloads:
            indent = "    "
            if len(payloads) > 1:
                lines.append(f"    class {identifier(form['name'])}:")
                indent *= 2
            fields([f["name"] for reg in form["registers"] for f in reg["fields"]], indent)
        lines.append("")
    return "\n".join(lines)


def write_workspace(spec: Path, output: Path) -> Path:
    """Use standard Python completions, Markdown source navigation and a build diagnostic task."""
    if not bundled(spec) or spec.is_symlink():
        raise ValueError("editor export requires a trusted bundled design")
    spec, output = spec.resolve(), output.resolve()
    if output.is_relative_to(spec):
        raise ValueError("keep editor files outside the design")
    design = load_design(spec)
    output.mkdir(parents=True, exist_ok=True)
    stubs = field_stubs(design)
    ast.parse(stubs)
    (output / "design_fields.pyi").write_text(stubs)
    links = [f"# {design.name} declarations", "", f"Contract `{design.sha256}`", ""]
    for path in sorted(spec.glob("*.py")):
        links.extend([f"## {path.name}", ""])
        for node in ast.parse(path.read_bytes()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                links.append(f"- [{node.name}]({os.path.relpath(path, output)}#L{node.lineno})")
        links.append("")
    (output / "declarations.md").write_text("\n".join(links))
    workspace = output / "design.code-workspace"
    workspace.write_text(json.dumps({
        "folders": [{"path": str(spec.parent)}, {"path": ".", "name": "Design reference"}],
        "settings": {"python.defaultInterpreterPath": sys.executable,
                     "python.analysis.extraPaths": [str(Path(__file__).resolve().parents[2]), str(output)]},
        "tasks": {"version": "2.0.0", "tasks": [{
            "label": "Check design", "type": "process", "command": sys.executable,
            "args": ["-m", "merlin.contracts", "lint", str(spec), "--python", "--effects"],
            "group": {"kind": "build", "isDefault": True},
            "problemMatcher": {"owner": "merlin", "fileLocation": "absolute", "pattern": {
                "regexp": r"^(.+\.py):(\d+): (error|warning): (.*)$",
                "file": 1, "line": 2, "severity": 3, "message": 4}},
        }]},
    }, indent=2) + "\n")
    return workspace
