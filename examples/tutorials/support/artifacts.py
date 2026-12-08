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
from urllib.parse import quote

from IPython.display import HTML, display
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

from merlin.common.paths import repo_root


class Run:
    def __init__(self, name):
        self.root = repo_root().resolve()
        self.notebook_dir = Path.cwd().resolve()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.out = self.root / "out/tutorials" / name / timestamp
        self.out.mkdir(parents=True)
        recent = self.root.parent / ".tmp"
        scratch = recent if recent.is_dir() else self.out / "scratch"
        scratch.mkdir(exist_ok=True)
        self.env = {"TMPDIR": str(scratch), "PYTHONDONTWRITEBYTECODE": "1"}
        self.sections = {}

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

    def artifacts(self, section, entries):
        """Publish a relative, standalone HTML index and display just this section."""
        files = [(label, self.out / path) for label, path in entries.items()]
        for _, file in files:
            if not file.exists():
                raise FileNotFoundError(file)
        self.sections[section] = files
        index = self.out / "index.html"
        sections = "".join(
            f"<section><h2>{escape(title)}</h2>{self._links(items, self.out)}</section>"
            for title, items in self.sections.items()
        )
        name = escape(self.out.parent.name)
        index.write_text(
            '<!doctype html><meta charset="utf-8">'
            f"<title>{name} artifacts</title>"
            "<style>body{font:16px/1.5 system-ui;margin:2rem auto;max-width:55rem;padding:0 1rem}"
            "li{margin:.25rem 0}small{opacity:.75}code{overflow-wrap:anywhere}</style>"
            f"<h1>{name} artifacts</h1><p><code>{self.out.name}</code></p>{sections}",
            encoding="utf-8",
        )
        display(
            HTML(
                f"<strong>{escape(section)}</strong>"
                f"{self._links(files, self.notebook_dir)}"
                f'<a href="{self._url(index, self.notebook_dir)}">Open run artifact index</a>'
            )
        )

    @staticmethod
    def _url(path, base):
        return quote(os.path.relpath(path, base))

    def _links(self, entries, base):
        return (
            "<ul>"
            + "".join(
                f'<li><a href="{self._url(path, base)}">{escape(label)}</a>'
                f" <small><code>{escape(path.relative_to(self.out).as_posix())}</code></small></li>"
                for label, path in entries
            )
            + "</ul>"
        )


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
    formatter = HtmlFormatter(noclasses=True, style="friendly")
    rendered = highlight(excerpt, get_lexer_by_name(language), formatter)
    remainder = (
        f"<small>{len(rows) - lines} more lines in the artifact.</small>"
        if len(rows) > lines
        else ""
    )
    display(HTML(f'<div style="overflow:auto">{rendered}</div>{remainder}'))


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
