"""Inspectable analysis sidecar. Keep source reports and their original digests intact."""

from collections import Counter
from html import escape
import json
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.tools.cca import contracts, stages


def costs(lift, schedule):
    roles = {s["pc"]: s.get("role") for s in lift["sites"]}
    counts = Counter(roles[e["pc"]] for e in lift["events"])
    return {
        "static_command_sites": len({e["pc"] for e in lift["events"]}),
        "interpreted_steps": lift["status"].get("steps"),
        "configuration_issues": counts["config"],
        "synchronization_issues": counts["sync"],
        "peak_live_rows": schedule.get("lifetimes", {}).get("peak_live_rows", {}),
        "unresolved_reads": schedule.get("local_dependencies", {}).get("unresolved_reads"),
        "unknown_operands": schedule["coverage"]["unknown_operands"],
        "scope": "decoded issue path and resolved producer-to-last-read intervals",
    }


def difference(initial, final):
    delta = {}
    for k, x in initial.items():
        y = final.get(k)
        if type(x) is int and type(y) is int:
            delta[k] = y - x
    a, b = initial["peak_live_rows"], final["peak_live_rows"]
    delta["peak_live_rows"] = {k: b[k] - a[k] for k in sorted(a.keys() & b.keys())}
    return delta


def describe(cost):
    rows = ", ".join(f"{k} {v}" for k, v in sorted(cost["peak_live_rows"].items())) or "unresolved"
    return (f"Observed {cost['static_command_sites']} command sites, {cost['interpreted_steps']} interpreted steps, "
            f"{cost['configuration_issues']} configuration and {cost['synchronization_issues']} synchronization issues. "
            f"Peak rows over resolved issue intervals were {rows}. Physical occupancy requires timing evidence.")


def write(folder, lift, schedule, source, *, opportunities=None, advice=None, declared=None, lift_sha256=None):
    """Publish a compact, path-local view, never accepting HTML from a compiler."""
    folder = Path(folder)
    library = contracts.catalog()
    compiler = lift.get("compiler", {})
    proposals = (advice or {}).get("probes", [])
    passes = (advice or {}).get("passes", compiler.get("passes", []))
    records = (opportunities or {}).get("observations", [])
    ids = {r["id"] for row in records for r in row["routes"]} | {r["id"] for r in proposals}
    ids.update(p.get("declared_library") for p in passes)
    def sample(key):
        items = schedule.get(key) or []
        return {"count": len(items), "examples": items[:6]}

    data = {
        "mlir": stages.publish(folder, lift, schedule),
        "lift_sha256": lift_sha256 or (advice or {}).get("lift_sha256"),
        "publication_sha256": (lift["target"].get("spec") or {}).get("publication_sha256"),
        "schema": "merlin.cca_phase.v1", "source": source, "source_sha256": sha256_file(folder / source),
        "program_sha256": lift["program"]["sha256"], "command_ir_sha256": compiler.get("commands_sha256"),
        "target": lift["target"].get("effect_identity"), "contract": (advice or compiler).get("contract") or declared,
        "spec_sources": schedule.get("source_hashes"), "numerics": schedule.get("numerics"),
        "encoding": sample("encoding"), "dispatch": schedule.get("dispatch"),
        "mapping": {"compute": sample("compute"), "vectors": sample("vectors")},
        "layout": {"transfers": sample("transfer_shapes"), "ranges": sample("layouts")},
        "scheduling": {k: sample(k) for k in ("loops", "replicated_bodies", "alternating_buffers", "pipelines")},
        "coverage": schedule["coverage"], "costs": costs(lift, schedule),
        "first_compute": schedule.get("first_compute"),
        "load_windows": schedule.get("load_windows"),
        "dependencies": schedule.get("local_dependencies"), "lifetimes": schedule.get("lifetimes"),
        "communication": {"protocol": schedule.get("protocol"), "events": sample("communication")},
        "passes": passes, "proposals": proposals, "opportunities": records,
        "contracts": [library[k] for k in sorted(ids & library.keys())],
    }
    if opportunities is not None:
        data["opportunities_sha256"] = sha256_file(folder / "opportunities.json")
    if advice is not None:
        data.update(citation=advice["citation"], expert=advice["expert"], plan=advice["plan"])
    (folder / "phase.json").write_text(json.dumps(data, indent=2) + "\n")
    (folder / "phase.html").write_text(_html(data))
    return data


def _html(data):
    summary = escape(describe(data["costs"]))
    sections = []
    index = '<a href="opportunities.json">Opportunities</a> · ' if data.get("opportunities_sha256") else ""
    for k in ("first_compute", "plan", "expert", "coverage", "passes", "proposals", "opportunities", "contracts",
              "load_windows", "dependencies", "lifetimes", "communication", "mapping", "layout", "scheduling", "encoding",
              "dispatch", "numerics", "spec_sources", "contract"):
        if data.get(k) is None:
            continue
        value = escape(json.dumps(data[k], indent=2))
        sections.append(f'<details><summary>{k.replace("_", " ").title()}</summary><pre>{value}</pre></details>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Merlin · Common compute abstraction</title>
<style>body{{font:16px/1.5 system-ui;max-width:62rem;margin:3em auto;padding:0 1em;color:#173044}}
h1{{line-height:1.1}}a{{color:#03645b}}summary{{cursor:pointer;font-weight:600}}
pre{{font-size:.88rem;max-height:30rem;overflow:auto;background:#f3f6f7;padding:1em}}
details{{border-top:1px solid #bacbd2;padding:1em 0}}code{{overflow-wrap:anywhere}}</style>
<main><b>MERLIN · COMPILER ANALYSIS</b><h1>Common compute abstraction</h1>
<code>{escape(data['program_sha256'])}</code><p>{summary}</p>
<p><a href="cca.mlir">CCA MLIR</a> · <a href="phase.json">Phase record</a> · {index}<a href="{data['source']}">Full evidence</a></p>
<p>Library eligibility, checked proposals, emitted changes and measured benefit require separate evidence.</p>
{''.join(sections)}</main></html>"""
