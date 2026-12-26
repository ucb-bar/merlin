"""Emit a compact, non-executable CCA view and index retained compiler artifacts.

The view aggregates repeated issues at each PC. A dependence witness names
both dynamic issue numbers as well as the static SSA sites. Absence of an
example says nothing about other edges. The underlying lift remains authoritative.
"""
from collections import Counter
import json
from pathlib import Path

from merlin.common.digest import sha256_bytes, sha256_file, sha256_text


def _literal(value):
    if type(value) is int and -(1 << 63) <= value < (1 << 63):
        return f"{value} : i64"
    # MLIR string escape syntax uses two hexadecimal digits per byte.
    return '"' + "".join(chr(v) if 32 <= v < 127 and v not in (34, 92) else f"\\{v:02X}"
                          for v in str(value).encode()) + '"'


def _attrs(**items):
    return "{" + ", ".join(f"{k} = {_literal(v)}" for k, v in items.items() if v is not None) + "}"


def product_ops(products):
    """The same evidence operations describe planned, emitted and expert products."""
    if not products:
        return
    attrs = _attrs(count=products["count"], **products["sha256"])
    yield f'  "cca.products"() {attrs} : () -> ()'
    for index, row in enumerate(products["examples"]):
        (m, k, n), extent = row["domain"]
        lhs, rhs, resident, previous = row["dependencies"]
        memory, a, b, output, dest = row["placement"]
        attrs = _attrs(index=index, m=m, k=k, n=n, extent=extent, lhs_load=lhs, rhs_load=rhs,
                       resident=int(resident), partial_sum=previous, operands=memory, lhs_row=a,
                       rhs_row=b, output=output, output_row=dest)
        yield f'  "cca.product"() {attrs} : () -> ()'


def render(lift, schedule):
    """Generic MLIR assembly. Parse with unregistered dialects enabled."""
    coverage = schedule["coverage"]
    attrs = _attrs(program_sha256=lift["program"]["sha256"], commands=len(lift["events"]),
                   unknown_operands=coverage["unknown_operands"], barriers=coverage.get("effect_barriers"),
                   numerical_policy=schedule.get("numerics", {}).get("spec_policy_sha256"),
                   scope="static_sites_with_issue_witnesses")
    lines = ["module {", f'  "cca.coverage"() {attrs} : () -> ()']
    lines.extend(product_ops((schedule.get("spatial") or {}).get("products")))
    sites = {s["pc"]: s for s in lift["sites"]}
    counts = Counter(e["pc"] for e in lift["events"])
    ids = {pc: i for i, pc in enumerate(counts)}
    for pc, i in ids.items():
        site = sites[pc]
        attrs = _attrs(pc=pc, command=site.get("name"), role=site.get("role"),
                       encoding=site.get("word"), issues=counts[pc])
        lines.append(f'  %s{i} = "cca.site"() {attrs} : () -> !cca.site')
    for op in schedule.get("compute", ()):
        attrs = _attrs(operation=op.get("first_operation"), form=op.get("form"), issues=op.get("count"),
                       first_issue=op.get("first_event"), mapping=op.get("unique_compatible_mapping"),
                       alternatives=len(op.get("possible_mapping_stages", ())))
        lines.append(f'  "cca.compute"(%s{ids[op["pc"]]}) {attrs} : (!cca.site) -> ()')
    for layout in schedule.get("layouts", ()):
        attrs = _attrs(buffer=layout.get("buffer"), access=layout.get("access"), rows=layout.get("rows"),
                       row_bytes=layout.get("row_bytes"), stride=layout.get("row_stride"),
                       address_order=layout.get("bytes", {}).get("order_sha256"))
        lines.append(f'  "cca.layout"() {attrs} : () -> ()')
    for loop in schedule.get("loops", ()):
        attrs = _attrs(index=loop.get("id"), parent=loop.get("parent"), header=loop.get("header"),
                       entries=loop.get("entries"), iterations=loop.get("iterations"), issues=loop.get("commands"))
        lines.append(f'  "cca.host_loop"() {attrs} : () -> ()')
    for sync in schedule.get("communication", ()):
        attrs = _attrs(action=sync.get("action"), channel=sync.get("channel"), count=sync.get("count"))
        lines.append(f'  "cca.communication"() {attrs} : () -> ()')
    edges = schedule.get("local_dependencies", {}).get("examples", ())
    wanted = {edge[side] for edge in edges for side in ("producer", "consumer")}
    events = {e["seq"]: ids[e["pc"]] for e in lift["events"] if e.get("seq") in wanted}
    for edge in edges:
        a, b = edge["producer"], edge["consumer"]
        read = edge["read"]
        rows = read.get("rows") or (None, None)
        attrs = _attrs(producer_issue=a, consumer_issue=b, memory=read["memory"],
                       first_row=rows[0], end_row=rows[1], completion_issue=edge.get("completion"))
        lines.append(f'  "cca.dependency"(%s{events[a]}, %s{events[b]}) {attrs} : (!cca.site, !cca.site) -> ()')
    return "\n".join([*lines, "}", ""])


def publish(folder, lift, schedule):
    text = render(lift, schedule)
    (folder / "cca.mlir").write_text(text)
    return {"file": "cca.mlir", "sha256": sha256_text(text), "scope": "static_sites_with_issue_witnesses"}


def inventory(phase, lift, compile_dir, *, program_dir=None, lower_dir=None, binary=None):
    """Index explicit roots only. Never follow a source directory recorded in a publication."""
    rows = []
    phase = Path(phase)
    record = json.loads((phase / "phase.json").read_bytes())
    data = Path(lift).read_bytes()
    if not record.get("lift_sha256") or sha256_bytes(data) != record["lift_sha256"]:
        raise ValueError("CCA phase does not pin this lift")
    lift = json.loads(data)
    bound = lift.get("compiler", {})
    if not all(bound.get(key) for key in ("binary_sha256", "compile_record_sha256", "placed_sha256")):
        raise ValueError("stage inventory requires a compiler-bound command lift")

    def add(stage, root, name, expected=None):
        if root is None:
            rows.append({"stage": stage, "status": "not_supplied"})
            return
        root = Path(root).resolve(strict=True)
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"stage outside its root: {stage}")
        if not path.is_file():
            if expected:
                raise ValueError(f"missing pinned stage: {stage}")
            rows.append({"stage": stage, "status": "not_retained"})
            return
        digest = sha256_file(path)
        if expected and digest != expected:
            raise ValueError(f"digest mismatch for {stage}")
        rows.append({"stage": stage, "status": "matched" if expected else "inventory_only",
                     "path": str(path), "sha256": digest})
        return path

    if record["program_sha256"] != lift["program"]["sha256"] or bound["binary_sha256"] != record["program_sha256"]:
        raise ValueError("CCA and compiler must describe the same binary")
    compilation = add("compile", compile_dir, "compile.json", bound["compile_record_sha256"])
    manifest = json.loads(compilation.read_bytes())
    lowering = add("lowering", compile_dir, "input.lowering.json")
    spec = json.loads(lowering.read_bytes()) if lowering else {}
    for name in ("program.py", "source.pt2", "pytorch.fx.py", "torchao.fx.py", "deployed.fx.py",
                 "program.pt2", "model.mlir"):
        add(name, program_dir, name, spec.get("source", {}).get(name))
    add("normalized", lower_dir, "normalized.mlir", spec.get("normalized", {}).get("sha256"))
    for step in spec.get("transforms", ()):
        if "stage" in step:
            add("global_transform", lower_dir, step["stage"], step.get("output_sha256"))
    for name in ("transformed", "placement-input"):
        add(name, lower_dir, name + ".mlir")
    add("placement", compile_dir, "input.placement.json")
    add("dispatch_search", compile_dir, "input.dispatch-search.json")
    add("dispatch", compile_dir, "input.interface.mlir", bound["placed_sha256"])
    add("program_schedule", compile_dir, "input.program-schedule.mlir", spec.get("program_schedule", {}).get("sha256"))
    add("host_graph", compile_dir, "host.graph.mlir", bound.get("host_graph_sha256"))
    checked = {p["pass"]: p for p in bound.get("passes", ())}
    for name in manifest["passes"]:
        pair = manifest.get("pass_ir", {}).get(name)
        if pair:
            for side in ("before", "after"):
                add(f"{name}.{side}", compile_dir, pair[side], checked.get(name, {}).get(side + "_sha256"))
    for stage in manifest["stages"]:
        level = stage["level"]
        add(level, compile_dir, stage["ir"], bound.get(level + "_sha256") if level in ("commands", "isa") else None)
    add("object", compile_dir, manifest["artifact"])
    add("binary", binary.parent if binary else None, binary.name if binary else "", record["program_sha256"])
    if not record.get("mlir", {}).get("sha256"):
        raise ValueError("phase does not pin a CCA module")
    add("cca", phase, "cca.mlir", record["mlir"]["sha256"])
    return {"schema": "merlin.cca_stages.v1", "program_sha256": record["program_sha256"], "stages": rows}
