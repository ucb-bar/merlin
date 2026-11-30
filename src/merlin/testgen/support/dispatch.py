"""Describe the device regions and residual host work of a prepared program."""

import tempfile
from collections import defaultdict
from pathlib import Path

from merlin.api import prepare
from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.discovery import discover
from merlin.testgen.support.coverage import matching_witnesses, read_witnesses


def placement_space(text, found, deployed_sites=()):
    block = ir.entry_function(ir.parse(text)).body.block
    ops = list(block.ops)
    names = {arg: f"arg:{i}" for i, arg in enumerate(block.args)}
    for i, op in enumerate(ops):
        names.update({v: f"op:{i}:{j}" for j, v in enumerate(op.results)})
    regions = found["regions"]
    membership = [[] for _ in ops]
    boundaries = []
    for rid, region in enumerate(regions):
        members = {ops[i] for i in region["ops"]}
        inputs, outputs = set(), set()
        for i in region["ops"]:
            membership[i].append(rid)
            for v in ops[i].operands:
                if v.owner not in members:
                    inputs.add(names[v])
            for v in ops[i].results:
                if any(u.operation not in members for u in v.uses):
                    outputs.add(names[v])
        boundaries.append({"inputs": sorted(inputs), "outputs": sorted(outputs)})

    # Use an enumerated legal partition. The comparison is descriptive and has no cost model.
    def coverage(plan):
        return len({i for r in plan for i in regions[r]["ops"]}), -len(plan)

    chosen = max(found["partitions"], key=coverage)
    operations = []
    site_ops = defaultdict(list)
    selected_ids = set(chosen)
    for i, op in enumerate(ops):
        selected = [r for r in membership[i] if r in selected_ids]
        if selected:
            status = "device_candidate"
        elif membership[i]:
            status = "host_by_choice"
        elif op.name in {"arith.constant", "tensor.empty", "func.return"}:
            status = "ir_plumbing"
        else:
            status = "host_under_current_rules"
        sites = [a.data for a in op.attributes.get("prov.original_sites", ())]
        for site in sites:
            site_ops[site].append(i)
        operations.append(
            {
                "index": i,
                "op": op.name,
                "regions": membership[i],
                "selected_regions": selected,
                "placement": status,
                "body_ops": sorted({x.name for x in op.walk() if x is not op}),
                "sites": sites,
            }
        )
    sites = [
        {
            "site": row["site"],
            "overload": row["overload"],
            "operations": site_ops[row["site"]],
        }
        for row in deployed_sites
    ]
    return {
        "schema": "merlin.dispatch_space",
        "prepared_sha256": sha256_text(text),
        "candidates": found,
        "region_boundaries": boundaries,
        "illustrative_partition": chosen,
        "operations": operations,
        "deployed_sites": sites,
    }


def report_bundles(design, paths, executions=(), limit=256):
    digests = [sha256_file(path / "bundle.json") for path in paths]
    if len(set(digests)) != len(paths):
        raise ValueError("duplicate input bundle")
    witnesses = read_witnesses(design, set(digests), executions)
    consumed = set()
    rows = []
    for path, digest in zip(paths, digests, strict=True):
        for program in prepare(path):
            record = program.program.record
            found = discover(design, program.prepared_text, limit=limit)
            row = placement_space(
                program.prepared_text, found, record.get("deployed_aten_sites", ())
            )
            evidence = [
                matching_witnesses(witnesses, digest, program, region)
                for region in found["regions"]
            ]
            consumed.update(i for group in evidence for i in group)
            rows.append(
                dict(
                    row,
                    program=program.name,
                    bundle_sha256=digest,
                    bundle=str(path),
                    execution_receipts_by_region=evidence,
                    original_sites=[
                        {"site": r["site"], "overload": r["overload"]}
                        for r in record.get("original_aten_sites", ())
                    ],
                )
            )
    if len(consumed) != len(witnesses):
        raise ValueError(
            "execution evidence differs from the prepared program or region"
        )
    return {
        "schema": "merlin.bundle_dispatch_space",
        "design_sha256": design.sha256,
        "execution_receipts": witnesses,
        "programs": rows,
    }


def write_dispatch(design, paths, executions, limit, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError("dispatch discovery requires a fresh output directory")
    report = report_bundles(design, paths, executions, limit)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".dispatch-") as temporary:
        root = Path(temporary) / "reports"
        root.mkdir()
        _write_reports(root, report)
        root.rename(out)
    return report


def _write_reports(out, report):
    write_pretty_json(out / "dispatch.json", report)
    lines = [
        "# Dispatch discovery",
        "",
        "Each program lists legal region IDs, partitions, logical SSA boundaries and residual host operations.",
        "The example partition maximizes covered operations, then minimizes dispatches among enumerated choices.",
        "Evidence counts regions with an exact evaluator receipt. IR plumbing is listed separately.",
        "",
        "| Bundle | Program | Regions | Partitions | Complete for rules | Example dispatches | Residual host ops | Evidence |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for i, row in enumerate(report["programs"]):
        file = f"program-{i:03d}.json"
        write_pretty_json(out / file, row)
        found = row["candidates"]
        label = Path(row["bundle"]).parent.name
        residual = sum(op["placement"].startswith("host") for op in row["operations"])
        lines.append(
            f"| {label} | [{row['program']}]({file}) | {len(found['regions'])} | "
            f"{len(found['partitions'])} | {found['complete_for_rules']} | "
            f"{len(row['illustrative_partition'])} | {residual} | "
            f"{sum(bool(e) for e in row['execution_receipts_by_region'])} |"
        )
    (out / "README.md").write_text("\n".join(lines) + "\n")
