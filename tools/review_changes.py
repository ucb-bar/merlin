"""Write an offline, file-by-file review of committed changes across task worktrees."""

import argparse
from html import escape
from pathlib import Path
import subprocess


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True, encoding="utf-8", errors="replace")


def render(repo, baseline, out):
    base = git(repo, "rev-parse", "--verify", f"{baseline}^{{commit}}").strip()
    head = git(repo, "rev-parse", "HEAD").strip()
    branch = git(repo, "branch", "--show-current").strip()
    patch = git(repo, "diff", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames", base, head)
    filename = f"{repo.name}.patch"
    (out / filename).write_text(patch)
    commits = git(repo, "log", "--oneline", f"{base}..{head}").strip()
    names = git(repo, "diff", "--name-only", "--no-renames", "-z", base, head).split("\0")
    files = [name for name in names if name]
    title = escape(repo.name)
    rows = [f"<section><h2>{title}</h2><p>{escape(branch)} · <code>{base[:9]}..{head[:9]}</code>"
            f" · {len(files)} files · <a href='{escape(filename)}'>Unified diff</a></p>",
            f"<details><summary>Commits</summary><pre>{escape(commits)}</pre></details>"]
    for name in files:
        change = git(repo, "--literal-pathspecs", "diff", "--no-color", "--no-ext-diff", "--no-textconv",
                     "--no-renames", base, head, "--", name)
        lines = []
        for line in change.splitlines():
            kind = "added" if line.startswith("+") else "removed" if line.startswith("-") else "context"
            lines.append(f'<span class="{kind}">{escape(line)}</span>')
        text = "\n".join(lines)
        rows.append(f'<details data-path="{escape(repo.name + "/" + name)}"><summary>{escape(name)}</summary>'
                    f"<pre>{text}</pre></details>")
    rows.append("</section>")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", nargs=2, action="append", required=True, metavar=("WORKTREE", "BASE"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sections = [render(Path(repo).resolve(), base, args.out) for repo, base in args.repo]
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Compiler change review</title>
<style>
:root{font:16px/1.5 system-ui,sans-serif;color:#172835;background:#f8fafb}
body{max-width:76rem;margin:2rem auto;padding:0 1.25rem}h1,h2{line-height:1.2}
section{margin:2rem 0}input{font:inherit;padding:.35rem .7rem;width:min(32rem,90%)}
details{border:1px solid #cbd5da;background:white;margin:.3rem 0}summary{padding:.4rem .8rem;cursor:pointer}
pre{overflow:auto;margin:0;padding:1rem;border-top:1px solid #cbd5da;font:13px/1.45 monospace}
.added{color:#07552a;background:#e4f5e9}.removed{color:#8a1921;background:#ffebec}a{color:#12578a}
</style><main><h1>Compiler change review</h1>
<label>Filter by repository or file path<br><input type="search" id="filter"></label>
""" + "\n".join(sections) + """</main><script>
document.querySelector('#filter').addEventListener('input', e => {
  const term=e.target.value.toLowerCase();
  for (const row of document.querySelectorAll('[data-path]')) row.hidden=!row.dataset.path.toLowerCase().includes(term);
});
</script></html>
"""
    (args.out / "changes.html").write_text(page)


if __name__ == "__main__":
    main()
