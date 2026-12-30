"""Describe the device regions and residual host work of a prepared program."""

import tempfile
from pathlib import Path

from merlin.api import prepare
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery.space import analyze_dispatch, placement_space
from merlin.testgen.support.coverage import matching_witnesses, read_witnesses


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
            row = analyze_dispatch(design, program.prepared_text, record.get("deployed_aten_sites", ()), limit=limit)
            found = row["candidates"]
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
