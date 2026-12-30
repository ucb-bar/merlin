"""Render facts next to the IR ops and source lines that establish them: HTML and terminal text."""

from __future__ import annotations

import html
import json

from merlin.tools.circt.facts import Fact, FactSet, SourceRef
from merlin.tools.circt.sources import Sources

KINDS = (
    ("command", "Command catalog", "Every pattern of a command source decoded anywhere in the design."),
    ("decode", "Decode tables", "Equality compares of command bits against constants, per module."),
    ("operand", "Operand fields", "Bit ranges of a command source sliced out and used."),
    ("packed_record", "Packed input records", "Equal-width partitions of selected groups of input ports."),
    ("storage", "Storage", "Memories, grouped into banks, with capacity over all instances."),
    ("register_array", "Register arrays", "Shape and element width of selected indexed RTL registers."),
    ("compute", "Compute arrays", "Repeated multiplying units, their arrangement and widths."),
    ("hierarchy", "Hierarchy", "Instances below the top and the source line creating each."),
)


def _ref_text(sources: Sources, ref: SourceRef) -> str:
    if ref.generated:
        return f"{ref}  (FIRRTL)"
    return str(ref) if sources.path(ref) else f"{ref}  (not under the source root)"


def show(facts: FactSet, fact: Fact, sources: Sources, context: int = 2) -> str:
    """Terminal text for one fact: value, then each IR op and its source excerpt."""
    out = [f"{fact.id}  [{fact.kind}]", fact.summary, "", json.dumps(fact.value, indent=1)]
    for ev in fact.evidence:
        out += ["", f"-- {ev.instance or ev.module}", f"   IR   {ev.ir}"]
        for ref in ev.rtl:
            out.append(f"   RTL  {_ref_text(sources, ref)}")
            if sources.path(ref) and not ref.generated:
                for n, line in sources.excerpt(ref, context):
                    out.append(f"   {'>' if n == ref.line else ' '}{n:6d} | {line}")
    return "\n".join(out)


def listing(facts: FactSet) -> str:
    return "\n".join(f"{f.id:60s} {f.summary}" for f in facts.facts)


# ---- HTML -----------------------------------------------------------------------------------

CSS = """
:root{--bg:#fbfbf9;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e4e3de;--hl:#fff3c4;--code:#f4f3ef;--accent:#2f5d8a}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#e8e6e1;--muted:#9a978f;--card:#1f1f1d;--line:#34332f;--hl:#4a3f12;--code:#262523;--accent:#8db5e0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header,main{max-width:1200px;margin:0 auto;padding:16px}h1{font-size:20px;margin:8px 0}h2{font-size:17px;margin:28px 0 4px}
.muted{color:var(--muted)}nav a{margin-right:14px;color:var(--accent)}code,pre{font:12px/1.4 ui-monospace,monospace}
pre{background:var(--code);padding:8px;overflow-x:auto;margin:4px 0;white-space:pre}
details.fact{background:var(--card);border:1px solid var(--line);border-radius:6px;margin:6px 0;padding:6px 10px}
details.fact>summary{cursor:pointer}details.fact>summary code{color:var(--accent)}
table{border-collapse:collapse;margin:6px 0;display:block;overflow-x:auto}td,th{border:1px solid var(--line);padding:3px 6px;text-align:left;vertical-align:top}
th{background:var(--code)}.src .hl{background:var(--hl);display:block}.ev{border-top:1px dashed var(--line);margin-top:8px;padding-top:6px}
ul.tree{list-style:none;padding-left:18px;margin:0}ul.tree li{margin:1px 0}
input#filter{width:100%;max-width:420px;padding:6px;margin:8px 0;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:4px}
"""

SCRIPT = """
document.getElementById('filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();
document.querySelectorAll('details.fact').forEach(d=>{d.style.display=d.textContent.toLowerCase().includes(q)?'':'none'})});
"""


def _e(x) -> str:
    return html.escape(str(x))


def _value(value) -> str:
    if isinstance(value, dict):
        rows = "".join(f"<tr><th>{_e(k)}</th><td>{_value(v)}</td></tr>" for k, v in value.items())
        return f"<table>{rows}</table>"
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        keys = list(dict.fromkeys(k for v in value for k in v))
        head = "".join(f"<th>{_e(k)}</th>" for k in keys)
        body = "".join("<tr>" + "".join(f"<td>{_value(v.get(k))}</td>" for k in keys) + "</tr>" for v in value)
        return f"<table><tr>{head}</tr>{body}</table>"
    if isinstance(value, list):
        return ", ".join(_e(v) for v in value)
    return "" if value is None else f"<code>{_e(value)}</code>"


def excerpt_html(sources: Sources, ref: SourceRef) -> str:
    if ref.generated or not sources.path(ref):
        return f'<div class="muted">{_e(_ref_text(sources, ref))}</div>'
    lines = "".join(
        f'<span class="{"hl" if n == ref.line else ""}">{n:6d} | {_e(text)}</span>\n'
        for n, text in sources.excerpt(ref))
    return f"<div><code>{_e(ref)}</code></div><pre class=\"src\">{lines}</pre>"


def _evidence(sources: Sources, fact: Fact) -> str:
    parts = []
    for ev in fact.evidence:
        refs = "".join(excerpt_html(sources, r) for r in ev.rtl) or '<div class="muted">no source location</div>'
        parts.append(f'<div class="ev"><div class="muted">{_e(ev.instance or ev.module)}</div>'
                     f"<pre>{_e(ev.ir)}</pre>{refs}</div>")
    return "".join(parts)


def _tree(node: dict) -> str:
    count = f" ×{node['count']}" if node["count"] > 1 else ""
    rtl = f' <span class="muted">{_e(node["rtl"])}</span>' if node["rtl"] else ""
    head = f"<code>{_e(node['instance'])}</code>{count} : {_e(node['module'])}{rtl}"
    if not node["children"]:
        return f"<li>{head}</li>"
    kids = "".join(_tree(c) for c in node["children"])
    return f'<li><details><summary>{head}</summary><ul class="tree">{kids}</ul></details></li>'


def _fact(sources: Sources, fact: Fact) -> str:
    body = (f'<ul class="tree">{_tree(fact.value)}</ul>' if fact.kind == "hierarchy" else _value(fact.value))
    return (f'<details class="fact" id="{_e(fact.id)}"><summary><code>{_e(fact.id)}</code> — {_e(fact.summary)}'
            f"</summary>{body}{_evidence(sources, fact)}</details>")


def render(facts: FactSet, sources: Sources) -> str:
    sections, nav = [], []
    for kind, title, blurb in KINDS:
        chosen = facts.of_kind(kind)
        if not chosen:
            continue
        nav.append(f'<a href="#{kind}">{_e(title)} ({len(chosen)})</a>')
        sections.append(f'<h2 id="{kind}">{_e(title)}</h2><p class="muted">{_e(blurb)}</p>'
                        + "".join(_fact(sources, f) for f in chosen))
    inputs = _value(facts.inputs)
    return (
        f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>RTL facts: {_e(facts.design)}</title>"
        f"<style>{CSS}</style></head><body><header><h1>RTL facts: {_e(facts.design)} (top <code>{_e(facts.top)}</code>)</h1>"
        f"<p class=\"muted\">Each fact lists the CIRCT operations that establish it and the source lines they were "
        f"lowered from. Highlighted lines are the cited locations.</p><nav>{''.join(nav)}</nav>"
        f"<input id=\"filter\" placeholder=\"Filter facts…\"><details><summary>Inputs and tools</summary>{inputs}</details>"
        f"</header><main>{''.join(sections)}</main><script>{SCRIPT}</script></body></html>\n")
