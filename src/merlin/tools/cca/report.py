"""Render a lifted kernel or a comparison: what was lifted, from which instructions, against which RTL."""

from __future__ import annotations

import html
import json

from merlin.tools.cca.roles import ROLES, summarize
from merlin.tools.circt.facts import FactSet, SourceRef
from merlin.tools.circt.report import CSS, SCRIPT, excerpt_html
from merlin.tools.circt.sources import Sources

PROVENANCE_EVENTS = 200  # events whose operand provenance is drawn in full
SHOWN_LOOPS = 20  # loop operations listed by show_summary


def _e(x) -> str:
    return html.escape(str(x))


def _hex(v) -> str:
    return "unknown" if v is None else (f"0x{v:x}" if isinstance(v, int) else str(v))


def chain(lifted: dict, wid) -> list[dict]:
    """The writes behind one value, nearest first."""
    writes, seen, order, todo = lifted["writes"], set(), [], [wid]
    while todo:
        w = str(todo.pop(0))
        if w in seen or w not in writes:
            continue
        seen.add(w)
        order.append(writes[w])
        todo.extend(writes[w]["sources"])
    return order


def _chain_text(lifted: dict, wid) -> list[str]:
    return [f"{_hex(w['pc']):>12}  {w['text']:<34} -> {_hex(w['value'])}" + (f"  ({w['note']})" if w["note"] else "")
            for w in chain(lifted, wid)]


class RtlLinks:
    """Where a command name and an operand slice come from in the RTL facts."""

    def __init__(self, facts_dir: str):
        self.facts = FactSet.read(f"{facts_dir}/facts.json")
        self.sources = Sources(self.facts.inputs["source_root"])
        self.compares: dict[str, list] = {}
        for fact in self.facts.of_kind("decode"):
            for entry, ev in zip(fact.value["entries"], fact.evidence):
                if entry["name"] and entry["compare"] == "==":
                    self.compares.setdefault(entry["name"], []).append(ev)

    def ref(self, text: str | None) -> SourceRef | None:
        if not text:
            return None
        file, line, col = text.rsplit(":", 2)
        return SourceRef(file, int(line), int(col))

    def name_html(self, name: str, info: dict) -> str:
        parts = []
        definition = self.ref(info.get("defined_at"))
        if definition:
            parts.append(f"<div class=\"muted\">defined</div>{excerpt_html(self.sources, definition)}")
        for ev in self.compares.get(name, [])[:3]:
            refs = self.sources.authored(ev.rtl)
            if refs:
                parts.append(f"<div class=\"muted\">decoded in {_e(ev.module)}</div>{excerpt_html(self.sources, refs[0])}")
        return "".join(parts) or '<div class="muted">no RTL decode (scalar instruction)</div>'

    def slice_html(self, fact_id: str) -> str:
        fact = self.facts.get(fact_id)
        uses = [u for u in fact.value["uses"] if u["rtl"]][:2]
        body = "".join(f"<div class=\"muted\">read in {_e(u['module'])}</div>{excerpt_html(self.sources, self.ref(u['rtl']))}"
                       for u in uses)
        names = ", ".join(fact.value["names"]) or "unnamed"
        return f"<details><summary><code>{_e(fact_id)}</code> ({_e(names)})</summary>{body}</details>"


def _slices(rtl: RtlLinks, slices: list[dict], shown: int = 3) -> str:
    if not slices:
        return '<span class="muted">no RTL slice reads these bits</span>'
    more = f'<div class="muted">+{len(slices) - shown} narrower slices</div>' if len(slices) > shown else ""
    return "".join(rtl.slice_html(s["id"]) for s in slices[:shown]) + more


def _table(rows: list[list], head: list[str]) -> str:
    h = "".join(f"<th>{_e(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def _stats(st: dict) -> str:
    if "values" in st and len(st["values"]) <= 4:
        text = ", ".join(_hex(v) for v in st["values"])
    else:
        text = f"{_hex(st['min'])} … {_hex(st['max'])}"
        if "step" in st:
            text += f" step {st['step']:+d}"
        if "distinct" in st:
            text += f" ({st['distinct']})"
    if st["unknown"]:
        text += f", {st['unknown']} unknown"
    return f"<code>{_e(text)}</code>"


def _page(title: str, subtitle: str, body: str) -> str:
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
            f"content=\"width=device-width,initial-scale=1\"><title>{_e(title)}</title><style>{CSS}</style></head>"
            f"<body><header><h1>{_e(title)}</h1><p class=\"muted\">{_e(subtitle)}</p>"
            f"<input id=\"filter\" placeholder=\"Filter…\"></header><main>{body}</main><script>{SCRIPT}</script></body></html>\n")


def _section(anchor: str, title: str, blurb: str, content: str) -> str:
    return (f'<h2 id="{anchor}">{_e(title)}</h2><p class="muted">{_e(blurb)}</p>'
            f'<details class="fact" open><summary>{_e(title)}</summary>{content}</details>')


def render(lifted: dict) -> str:
    rtl = RtlLinks(lifted["target"]["facts"])
    st = lifted["status"]
    summary = summarize(lifted["sites"])
    head = _table([[f"<code>{_e(k)}</code>", _e(v)] for k, v in [
        ("program", lifted["program"]["path"]), ("entry", lifted["program"]["entry"]),
        ("given registers", lifted["program"]["registers"] or "none"), ("design", lifted["target"]["design"]),
        ("write cursors given at origin", ", ".join(lifted["program"].get("write_cursors_at_origin", ())) or "none"),
        ("described by", _described(lifted["target"].get("spec"))),
        ("machine", lifted["target"]["machine"]), ("stopped", f"{st['reason']} at {_hex(st['pc'])}" + (f" with argument {_hex(st['argument'])}" if "argument" in st else "")),
        ("unknown because", "; ".join(st.get("unknown", ())) or "n/a"),
        ("scalar instructions", st["steps"]), ("commands", st["commands"]),
        ("events kept", f"{st['events_kept']}" + (" (truncated; totals below are exact)" if st["truncated"] else "")),
        ("skipped calls", st["skipped_calls"] or "none"),
        ("memory writes", _memory_writes(st.get("memory_writes"))),
        ("hardware loops", hardware_loops_line(lifted).removeprefix("hardware loops: ")),
        ("assumptions", "; ".join(assumption_line(a) for a in st.get("assumptions", ())) or "none")]], ["", ""])
    roles = _table([[_e(r), _e(n), _e(ROLES.get(r, ""))] for r, n in summary["by_role"].items()], ["role", "commands", "meaning"])

    commands = []
    for name, info in lifted["commands"].items():
        fields = "".join(
            f"<tr><td><code>{_e(f['name'])}</code></td><td>{_e(f['from'])}{_e(f['bits'] or '')}</td>"
            f"<td>{_slices(rtl, f['rtl'])}</td></tr>"
            for f in info["fields"])
        fields = f"<table><tr><th>field</th><th>bits</th><th>RTL slices reading these bits</th></tr>{fields}</table>" if fields else ""
        described = f" (described as <code>{_e(info['described_as'])}</code>)" if info.get("described_as") not in (None, name) else ""
        commands.append(f'<details class="fact"><summary><code>{_e(name)}</code>{described} — role {_e(info["role"])}, '
                        f'{summary["by_name"].get(name, 0)} issued, {_e(info["pattern"] or "native")}</summary>'
                        f"{rtl.name_html(name, info)}{fields}</details>")

    loops = _table([[lp["id"], _e(lp["parent"]), f"<code>{_hex(lp['header'])}</code> {_e(lp['text'] or '')}",
                     lp["instructions"], lp["entries"], lp["iterations"],
                     round(lp["iterations"] / max(1, lp["entries"]), 2), lp["commands"]]
                    for lp in lifted["loops"]],
                   ["loop", "inside", "header", "instructions", "entries", "iterations", "per entry", "commands"])

    sites = []
    for s in lifted["sites"]:
        ops = "<br>".join(f"{_e(k)}={_e(v['register'])}: {_stats(v)}" for k, v in s["operands"].items())
        fields = "<br>".join(f"{_e(f['name'])}: {_stats(f)}" for f in s["fields"])
        where = _e(s["source"]) if s["source"] else ""
        sites.append([f"<code>{_hex(s['pc'])}</code>", f"<code>{_e(s['text'])}</code><div class=muted>{where}</div>",
                      _e(s["name"]), _e(s["role"]), s["count"], _e(s["loops"]), ops, fields])
    sites_html = _table(sites, ["pc", "instruction", "command", "role", "count", "loops", "operands", "fields"])

    findings = "none"
    if lifted.get("findings"):
        findings = _table([[f"<code>{_hex(f['pc'])}</code>", _e(f["command"]), _e(f["message"]), f["count"],
                            _e(", ".join(_hex(v) for v in f["values"]))] for f in lifted["findings"]],
                          ["pc", "command", "finding", "count", "values"])

    events = []
    for ev in lifted["events"]:
        fields = ", ".join(f"{n}={_hex(v)}" for n, v in ev["fields"].items())
        if "memory" in ev:
            fields += f"; {_effect(ev['memory'])}"
        ops = ", ".join(f"{k}({o['register']})={_hex(o['value'])}" for k, o in ev["operands"].items())
        prov = ""
        if ev["seq"] < PROVENANCE_EVENTS:
            prov = "".join(f"<div class=muted>{_e(k)} = {_e(o['register'])} came from</div><pre>{_e(chr(10).join(_chain_text(lifted, o['write'])))}</pre>"
                           for k, o in ev["operands"].items())
        events.append(f'<details class="fact"><summary>#{ev["seq"]} <code>{_hex(ev["pc"])}</code> '
                      f"<b>{_e(ev['name'])}</b> {_e(ops)} <span class=muted>{_e(fields)}</span></summary>{prov}</details>")
    stop_chain = ""
    if st.get("writes"):
        stop_chain = "<pre>" + _e("\n".join(f"{_hex(lifted['writes'][str(w)]['pc']):>12}  {lifted['writes'][str(w)]['text']}"
                                         for w in st["writes"] if str(w) in lifted["writes"])) + "</pre>"
    body = (_section("summary", "Summary", "What ran, where it stopped, and the commands per role.", head + roles + stop_chain)
            + _section("commands", "Commands and their RTL", "Each command name with the source line that defines it, "
                       "the compare that decodes it in the RTL, and the RTL slices that read each of its operand fields.",
                       "".join(commands))
            + _section("sites", "Command sites", "Every instruction that issued a command, with exact counts and the "
                       "range of each operand and field over all executions.", sites_html)
            + _section("findings", "Findings", "Local rows outside the memory their address selects, by the spec's "
                       "geometry as checked against the RTL storage facts.", findings)
            + _section("hardware-loops", "Hardware loops", "Each launch of a loop command the accelerator unrolls, "
                       "from the configuration its slot held: shape, host addresses and strides, the bytes it writes "
                       "and reads, the configuration commands that set it, and the primitive commands it unrolls into "
                       "(derived from the RTL source).", _hardware_loops_html(lifted))
            + _section("loops", "Loops", "Natural loops of the executed code (dominator back edges), with exact entry "
                       "and iteration counts.", loops)
            + _section("events", "Command stream", f"Commands in issue order. The first {PROVENANCE_EVENTS} show the "
                       "instructions that produced each register operand.", "".join(events)))
    return _page(f"Lifted commands: {lifted['program']['entry']}", lifted["program"]["path"], body)


def render_comparison(result: dict) -> str:
    def fmt(v):
        return _e(json.dumps(v) if isinstance(v, (list, dict)) else v)

    rows = [[_e(d["axis"]), f"<code>{_e(d['key'])}</code>", fmt(d["a"]), fmt(d["b"])] for d in result["differences"]]
    same = [[_e(d["axis"]), f"<code>{_e(d['key'])}</code>", fmt(d["a"])] for d in result["agreements"]]
    coverage = result.get("coverage")
    evidence = ""
    if coverage is not None:
        unknown = [[_e(row["key"]), _e(row["a"] or "observed"), _e(row["b"] or "observed")]
                   for row in coverage["unknown_axes"]]
        status = "Both lifts reached the end of their entry." if coverage["complete"] else "At least one lift stopped early."
        evidence = _section("coverage", "Comparison coverage", "Counts describe the executions that were lifted.",
                            f"<p>{status} {coverage['compared_axes']} axes compared.</p>"
                            f"<p>A stopped at {_e(coverage['stop']['a'])}. B stopped at {_e(coverage['stop']['b'])}.</p>"
                            + _table(unknown, ["uncompared field", "A", "B"]))
    app = result.get("applicability")
    capability = ""
    if app:
        role_rows = []
        for r in app["roles"]:
            cands = "<br>".join(f"{_e(c['for'].upper())} could use <code>{_e(c['adopt']['command'])}</code> "
                                f"(as {_e(c['used_by'].upper())} does; defined {_e(c['adopt']['defined_at'])}, decoded in "
                                f"{_e(', '.join(c['adopt']['decoded_in']))})" for c in r["candidates"])
            unused = ", ".join(c["command"] for c in r["unused_by_both"])
            role_rows.append([_e(r["role"]), fmt(r["commands"]), fmt(r["used"]), cands or "", _e(unused)])
        field_rows = [[f"<code>{_e(f['command'])}.{_e(f['field'])}</code>", fmt(f["a"][:8]), fmt(f["b"][:8]),
                       _e(f["declared_bits"]),
                       "<br>".join(f"{_e(r['bits'])} bits <code>{_e(r['slice'])}</code> {_e('/'.join(r['names']))}"
                                   for r in f["rtl_readers"])] for f in app["fields"]]
        capability = _section("applicability", "Applicable hardware capabilities",
                              "Commands the RTL decodes for each role that differs, and the RTL readers of each "
                              "field both implementations set differently.",
                              _table(role_rows, ["role", "commands", "used", "candidates", "decoded, used by neither"])
                              + _table(field_rows, ["field", "A", "B", "declared bits", "RTL readers"]))
    body = (evidence + capability + _section("differences", "Differences", "Axes on which the two implementations differ.",
                     _table(rows, ["axis", "key", "A", "B"]))
            + _section("agreements", "Agreements", "Axes on which they agree.", _table(same, ["axis", "key", "value"])))
    return _page("Kernel comparison", f"A = {result['a']}   B = {result['b']}", body)


def hardware_loops_line(lifted: dict) -> str:
    """``hardware loops: RUN_LOOP x3, RUN_CONV_LOOP x0``, or ``none declared``."""
    launches = lifted["status"].get("hardware_loops") or {}
    return "hardware loops: " + (", ".join(f"{k} x{v}" for k, v in launches.items()) or "none declared")


def _values(row: dict, show=lambda v: "unknown" if v is None else str(v)) -> str:
    return " ".join(f"{k}={show(v)}" for k, v in row.items())


def loop_lines(op: dict) -> list[str]:
    """A loop operation as text."""
    configured = ", ".join(f"{k}@{_hex(v)}" for k, v in op["configured_by"].items() if v is not None)
    out = [f"{op['command']} #{op['index']} at {_hex(op['pc'])} (slot {op['slot']}, event {op['event']})",
           f"  shape: {_values(op['shape'])}", f"  addresses: {_values(op['addresses'], _hex)}",
           f"  strides: {_values(op['strides'])}",
           "  flags: " + " ".join(f"{k}={_hex(v)}" for k, v in op["flags"].items() if v),
           f"  configured by: {configured or 'nothing'}"]
    if op["missing"]:
        out.append(f"  not configured for this slot: {', '.join(op['missing'])}")
    out += [f"  unknown {k}: {why}" for k, why in op["unknown"].items()]
    for label, effect in (("writes", op["writes"]), ("reads", op["reads"])):
        if effect is not None:
            out.append(f"  {_effect(effect, label)}")
            out += [f"    {r.get('name', '')}: {_hex(r['address'])}, {r['rows']} rows of {r['row_bytes']} bytes every "
                    f"{r['row_stride']}" + "".join(f", {c} times every {st}" for c, st in r.get("repeat", ()))
                    for r in effect.get("regions", ())]
    if op["unrolls_to"]:
        out.append("  unrolls to: " + ", ".join(f"{k} x{_hex(v) if v is None else v}" for k, v in op["unrolls_to"].items() if v != 0)
                   + f" (derived from {op['derived_from']})")
    return out


def _hardware_loops_html(lifted: dict) -> str:
    ops = lifted.get("hardware_loops") or []
    if not ops:
        return f"<p>{_e(hardware_loops_line(lifted))}</p>"
    rows = [[f"<code>{_hex(op['pc'])}</code>", _e(op["command"]), op["slot"], _e(_values(op["shape"])),
             _e(_values(op["addresses"], _hex)), _e(_effect(op["writes"], "writes") if op["writes"] else ""),
             _e(", ".join(f"{k} x{v}" for k, v in op["unrolls_to"].items() if v != 0)),
             _e("; ".join([*(f"{c} not configured" for c in op["missing"]), *(f"{k}: {w}" for k, w in op["unknown"].items())]))]
            for op in ops]
    return f"<p>{_e(hardware_loops_line(lifted))}</p>" + _table(
        rows, ["pc", "loop", "slot", "shape", "addresses", "writes", "unrolls to", "unknown"])


def _effect(effect: dict, verb: str = "wrote") -> str:
    if "unbounded" in effect:
        if verb == "reads":
            return f"reads not bounded: {effect['unbounded']}"
        return f"may have written any memory: {effect['unbounded']}"
    if "relative_to" in effect:
        return f"{verb} " + ", ".join(f"[sp0{lo:+#x}, sp0{hi:+#x})" for lo, hi in effect["ranges"]) + f", sp0 being {effect['relative_to']}"
    return f"{verb} " + (", ".join(f"[{_hex(lo)}, {_hex(hi)})" for lo, hi in effect["ranges"]) or "nothing")


def _memory_writes(written: dict | None) -> str:
    if not written or not written["commands"]:
        return "none"
    unbounded = f"; {written['unbounded']} without a bound made all memory but code and stack unknown" if written["unbounded"] else ""
    return f"{written['commands']} commands wrote {written['bytes']} bytes{unbounded}"


def assumption_line(a: dict) -> str:
    """One assumption a lift applied: the instruction, what it was taken to do, at which executions, from where."""
    if a["kind"] == "branch direction":
        what = f"branch at {_hex(a['pc'])} ({a['text']}) {'taken' if a['taken'] else 'not taken'}"
    else:
        what = f"jump at {_hex(a['pc'])} ({a['text']}) to {_hex(a['target'])}"
    when = "when its operands are unknown"
    if "visits" in a:
        shown = ", ".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in a["visits"][:8])
        when = f"at execution{'s' * (a['applied'] != 1)} {shown}{', ...' * (len(a['visits']) > 8)} (operands unknown)"
    return f"{what} {when}, applied {a['applied']} times, from {a['from']}"


def _described(spec: dict | None) -> str:
    if not spec:
        return "the target description only"
    parts = [f"{spec['path']} ({spec['target']}, sha256 {spec['sha256'][:12]})"]
    if spec["described_not_decoded"]:
        parts.append("described but not decoded by the RTL: " + ", ".join(spec["described_not_decoded"]))
    if spec["decoded_not_described"]:
        parts.append("decoded by the RTL but not described: " + ", ".join(spec["decoded_not_described"]))
    return "; ".join(parts)


def show_event(lifted: dict, seq: int) -> str:
    ev = lifted["events"][seq]
    info = lifted["commands"].get(ev["name"], {})
    out = [f"#{seq} {_hex(ev['pc'])} {ev['name']} (role {info.get('role')}, {info.get('pattern') or 'native'})"]
    if info.get("defined_at"):
        out.append(f"  defined at {info['defined_at']}")
    if info.get("described_as") and info["described_as"] != ev["name"]:
        out.append(f"  described as {info['described_as']}")
    if ev.get("form"):
        out.append(f"  payload form {ev['form']}")
    if compiler := lifted.get("compiler"):
        occurrence = compiler["events"][seq]
        dispatch = compiler["dispatch"]
        location = (f"ISA operation {occurrence['isa_op']}" if occurrence["isa_op"] is not None
                    else f"physical operation {occurrence['physical_op']}")
        out.append(f"  OOT {dispatch['function']} ({dispatch['mapping']}), {location}")
        if occurrence["tensors"]:
            out.append("  schedule tensors " + ", ".join(occurrence["tensors"]))
    if "memory" in ev:
        out.append(f"  memory: {_effect(ev['memory'])}")
    if "loop" in ev:
        out += ["  " + line for line in loop_lines(lifted["hardware_loops"][ev["loop"]])]
    for name, row in ev.get("local", {}).items():
        where = "garbage" if row.get("garbage") else f"{row['memory']} bank {row['bank']} row {row['row']}"
        out.append(f"  local {name}: {where}" + (" (outside the memory)" if row.get("outside") else ""))
    for f in info.get("fields", []):
        if f["name"] not in ev["fields"]:
            continue
        v = ev["fields"][f["name"]]
        slices = ", ".join(s["id"] for s in f["rtl"][:3]) + (f" (+{len(f['rtl']) - 3} narrower)" if len(f["rtl"]) > 3 else "")
        slices = slices or "no RTL slice"
        out.append(f"  field {f['name']:<16} = {_hex(v):<20} [{f['from']}{f['bits'] or ''}]  RTL: {slices}")
    for k, o in ev["operands"].items():
        out.append(f"  {k} = {o['register']} = {_hex(o['value'])}, produced by:")
        out += [f"    {line}" for line in _chain_text(lifted, o["write"])]
    return "\n".join(out)


def show_summary(lifted: dict) -> str:
    st = lifted["status"]
    s = summarize(lifted["sites"])
    lines = [f"{lifted['program']['path']} from {lifted['program']['entry']}: {st['reason']} after {st['steps']} "
             f"instructions, {st['commands']} commands", "roles: " + ", ".join(f"{k} {v}" for k, v in s["by_role"].items())]
    lines.append(hardware_loops_line(lifted))
    if cursors := lifted["program"].get("write_cursors_at_origin"):
        lines.append("write cursors given at origin: " + ", ".join(cursors))
    lines += [f"  {op['command']} #{op['index']} at {_hex(op['pc'])}: {_values(op['shape'])}; "
              + (_effect(op["writes"]) if op["writes"] else "no write footprint")
              + ("; unknown: " + ", ".join(op["unknown"]) if op["unknown"] else "")
              for op in lifted.get("hardware_loops", ())[:SHOWN_LOOPS]]
    if len(lifted.get("hardware_loops", ())) > SHOWN_LOOPS:
        lines.append(f"  ... {len(lifted['hardware_loops']) - SHOWN_LOOPS} more (show --event N for one)")
    lines += [f"assumed: {assumption_line(a)}" for a in st.get("assumptions", ())]
    lines += [f"finding: {f['message']} at {_hex(f['pc'])} ({f['count']} times)" for f in lifted.get("findings", ())]
    for site in lifted["sites"]:
        lines.append(f"  {_hex(site['pc']):>12} {site['name']:<26} x{site['count']:<7} loops {site['loops']}")
    return "\n".join(lines)
