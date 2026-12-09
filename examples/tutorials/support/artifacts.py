"""Presentation helpers shared by the development notebooks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from difflib import unified_diff
from html import escape
from pathlib import Path
from textwrap import dedent
from urllib.parse import quote

from IPython.display import HTML, Markdown, display
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

from merlin.common.paths import repo_root


class Run:
    def __init__(self, name, *, directory=None):
        self.root = repo_root().resolve()
        # A notebook's links are interpreted from its file, regardless of the kernel working directory.
        self.notebook_dir = self.root / "examples/tutorials"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        if directory is None:
            self.out = self.root / "out/tutorials" / name / timestamp
            self.out.mkdir(parents=True)
        else:
            self.out = Path(directory).resolve(strict=True)
        recent = self.root.parent / ".tmp"
        scratch = recent if recent.is_dir() else self.out / "scratch"
        scratch.mkdir(exist_ok=True)
        self.env = {"TMPDIR": str(scratch), "PYTHONDONTWRITEBYTECODE": "1"}

    def command(self, label, *args, extra=None, check=True, timeout=600, cwd=None):
        result = subprocess.run(
            [str(arg) for arg in args],
            cwd=cwd or self.root,
            env={**os.environ, **self.env, **(extra or {})},
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        log = self.out / f"{label}.log"
        log.write_text(result.stdout + result.stderr, encoding="utf-8")
        if check and result.returncode:
            raise RuntimeError(
                f"{label} exited {result.returncode}. See {log}\n{result.stderr[-3500:]}"
            )
        return result

    def merlin(self, label, *args, **options):
        return self.command(label, sys.executable, "-m", "merlin.cli", *args, **options)

    def links(self, **entries):
        """Display links to files produced by this run."""
        links = []
        for label, path in entries.items():
            path = Path(os.path.abspath(self.out / path))
            path.relative_to(self.root)
            if not path.exists():
                raise FileNotFoundError(path)
            relative = quote(os.path.relpath(path, self.notebook_dir))
            links.append(f"[{label.replace('_', ' ')}]({relative})")
        display(Markdown(" · ".join(links)))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def code(text, language="text", *, lines=45):
    """Display a bounded excerpt. Keep the full text in the linked artifact."""
    rows = text.splitlines()
    excerpt = "\n".join(rows[:lines])
    if not excerpt:
        excerpt = "No changes."
    formatter = HtmlFormatter(
        style="github-dark",
        noclasses=True,
        cssclass="merlin-snippet",
        cssstyles="padding: 0.6em 0.8em; border-radius: 0.35em",
        prestyles="color: #e6edf3; background: transparent; margin: 0; overflow-x: auto; white-space: pre",
    )
    rendered = highlight(excerpt, get_lexer_by_name(language), formatter)
    remainder = (
        f"<small>{len(rows) - lines} more lines in the artifact.</small>"
        if len(rows) > lines
        else ""
    )
    display(HTML(f"{rendered}{remainder}"))


def excerpt(path, marker, language="text", *, before=0, after=0):
    """Show a matching line and its immediate context from a generated file."""
    rows = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(rows):
        if marker in line:
            start = max(0, index - before)
            end = min(len(rows), index + after + 1)
            lines = dedent("\n".join(rows[start:end])).splitlines()
            display(Markdown(f"`{path.name}` · lines {start + 1}–{end}"))
            code("\n".join(line[:138] + " …" if len(line) > 140 else line for line in lines),
                 language, lines=len(lines))
            return
    raise ValueError(f"{path.name} has no line containing {marker!r}")


def diff(before, after, path, *, fromfile="before", tofile="after", preview=45):
    """Save the full unified diff and optionally render an excerpt."""
    changes = "\n".join(
        unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
        )
    )
    path.write_text(changes + "\n" if changes else "", encoding="utf-8")
    if preview:
        code(changes, "diff", lines=preview)


def table(columns, rows):
    """Render a small comparison without requiring a dataframe dependency."""
    headings = "".join(f"<th>{escape(str(column))}</th>" for column in columns)
    cells = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    display(
        HTML(f"<table><thead><tr>{headings}</tr></thead><tbody>{cells}</tbody></table>")
    )
