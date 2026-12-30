"""Build GitHub Pages from Merlin's Markdown and chapter reading lists."""

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import tomli_w
from highlights import (
    CALLS,
    FIELDS,
    MLIR,
    OPTIONS,
    band_tokens,
    explain_highlights,
    style_emphasis,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
HOME = HERE / "index.md"
OUTPUT = ROOT / "out/pages/merlin"


def chapter(directory):
    """Use each chapter's own table of contents and catch orphaned guides."""
    index = directory / "README.md"
    text = index.read_text()
    title = text.splitlines()[0].removeprefix("# ")
    order = text.partition("## Pages in reading order")[2]
    names = re.findall(r"^\d+\. \[.*?\]\(([^)]+\.md)\)", order, re.MULTILINE)
    pages = [index, *(directory / name for name in names)]
    missing = set(directory.glob("*.md")) - set(pages)
    if missing:
        raise ValueError(f"Add {missing} to the reading order in {index}")
    return {title: [str(page.relative_to(ROOT)) for page in pages]}


def navigation():
    chapters = {d.name[:2]: chapter(d) for d in DOCS.glob("[0-9][0-9]-*")}
    designs = sorted((ROOT / "examples/designs").glob("*/README.md"))
    # A README is a section index in Zensical. Give standalone READMEs their own
    # section so they don't replace the first entry of their parent tab.
    return [
        {"Home": "index.md"},
        {"Get started": [
            {"CPU quickstart": "docs/get-started.md"},
            "docs/how-merlin-works.md",
        ]},
        {"Notebooks": "examples/tutorials/README.md"},
        {"All guides": "docs/README.md"},
        {"Hardware": [chapters[i] for i in ("01", "02", "03", "04")]},
        {"Compiler": [chapters[i] for i in ("05", "06", "07", "08", "09", "10")]},
        {"Experiments": [chapters["11"], {"Study files": ["examples/experiments/README.md"]}]},
        {"Reference": [
            "docs/commands.md",
            {"Bundled designs": ["examples/designs/README.md", *(str(d.relative_to(ROOT)) for d in designs)]},
            chapters["12"], chapters["13"],
            {"Compiler tests": ["tests/README.md"]}, {"Vector figures": ["docs/figures/README.md"]},
        ]},
    ]


def sources(nav):
    """Only files listed in navigation and public assets go into the site."""
    if isinstance(nav, str):
        yield HOME if nav == "index.md" else ROOT / nav
    else:
        for item in nav.values() if isinstance(nav, dict) else nav:
            yield from sources(item)


def web_links(source, pages, repo):
    """Keep site links local and send other repository links to GitHub."""
    def destination(match):
        link = match.group()
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path:
            return link
        target = (source.parent / url.path).resolve()
        if not target.exists() or not target.is_relative_to(ROOT):
            raise ValueError(f"{source}: broken repository link {link}")
        path = target.relative_to(ROOT).as_posix()
        if target in pages or target.is_relative_to(DOCS / "assets"):
            # The landing page alone moves from docs/site/ to the site root.
            return url._replace(path=path).geturl() if source == HOME else link
        view = "tree" if target.is_dir() else "blob"
        return url._replace(path=f"{repo}/{view}/main/{path}").geturl()

    # Leave fenced examples verbatim, including Markdown inside code samples.
    parts = re.split(r"(^```[^\n]*\n.*?^```$)", source.read_text(), flags=re.MULTILINE | re.DOTALL)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<=\]\()[^\s)]+(?=\))", destination, parts[i])
    # Prompted shell transcripts contain both commands and output.
    for i in range(1, len(parts), 2):
        parts[i] = re.sub(r"^```(?:sh|bash)(?=\n\$ )", "```console", parts[i])
    return "".join(parts)


# Pygments leaves command names and flags as plain text and most Python calls
# as ordinary names. Add roles only inside its highlighted code blocks.
BLOCK = re.compile(
    r'(<div class="language-(python|c|mlir|sh|bash|console|json|yaml) highlight"><pre><span></span><code>)'
    r'(.*?)(</code>)', re.DOTALL
)


def style_snippet(match):
    prefix, language, code, suffix = match.groups()
    if language in ("python", "c"):
        code = re.sub(
            r'<span class="n">(\w+)</span>(?= *<span class="p">\()',
            r'<span class="operation">\1</span>', code,
        )
        code = band_tokens(code, CALLS, "operation")
    elif language in ("json", "yaml"):
        code = band_tokens(code, FIELDS, "nt")
    elif language == "mlir":
        code = re.sub(
            r'<span class="s">("[a-z_]\w*\.[\w.]+")</span>',
            r'<span class="operation">\1</span>', code,
        )
        # Pygments splits bare operations into namespace, dot and name.
        code = re.sub(
            r'<span class="nn">(\w+)</span><span class="p">\.</span><span class="nf">(\w+)</span>',
            r'<span class="operation">\1.\2</span>', code,
        )
        code = band_tokens(code, MLIR, "operation")
    else:
        # Skip quoted arguments, comments and console output already inside spans.
        code = re.sub(
            r'(^|<span class="gp">\$ </span>)([\w./-]+)(?=<span class="w">|$)',
            r'\1<span class="operation">\2</span>', code, flags=re.MULTILINE,
        )

        code = re.sub(r'(?<=</span>)(--[a-zA-Z][\w-]*)', r'<span class="option">\1</span>', code)
        code = band_tokens(code, OPTIONS, "option")
    if re.sub("<[^>]+>", "", match[3]) != re.sub("<[^>]+>", "", code):
        raise ValueError(f"Highlighting changed text in a {language} block")
    return prefix + code + suffix


def style_pages(site):
    for path in site.rglob("*.html"):
        original = path.read_text()
        styled = BLOCK.sub(style_snippet, original)
        styled = explain_highlights(style_emphasis(styled))
        if original != styled:
            path.write_text(styled)


def main():
    config = tomllib.loads((HERE / "zensical.toml").read_text())["project"]
    config["nav"] = navigation()
    order = list(sources(config["nav"]))
    pages = set(order)
    missing = (set(DOCS.glob("[0-9][0-9]-*/README.md")) | set(DOCS.glob("*.md"))) - pages
    if missing:
        raise ValueError(f"Add {missing} to navigation()")

    with TemporaryDirectory() as temp:
        stage = Path(temp)
        docs = stage / "docs"
        for index, source in enumerate(order):
            path = docs / ("index.md" if source == HOME else source.relative_to(ROOT))
            path.parent.mkdir(parents=True, exist_ok=True)
            text = web_links(source, pages, config["repo_url"])
            # Keep GitHub's reading links unless the site footer repeats them.
            link = re.search(r"\nNext(?::| →) \[.*?\]\(([^)]+\.md)\)\s*\Z", text)
            if link and index + 1 < len(order) and (source.parent / link[1]).resolve() == order[index + 1]:
                text = text[:link.start()]
            if source == DOCS / "README.md":
                text = "---\ntemplate: guides.html\n---\n\n" + text
            path.write_text(text)
        shutil.copytree(DOCS / "assets", docs / "docs/assets")
        shutil.copytree(HERE / "templates", stage / "templates")
        shutil.copy(HERE / "merlin.css", docs)
        (stage / "zensical.toml").write_text(tomli_w.dumps({"project": config}))
        subprocess.run([sys.executable, "-m", "zensical", "build", "--strict"], cwd=stage, check=True)
        style_pages(stage / "site")
        if OUTPUT.exists():
            shutil.rmtree(OUTPUT)
        shutil.copytree(stage / "site", OUTPUT)
    print(f"Built {len(pages)} pages in {OUTPUT}")


if __name__ == "__main__":
    main()
