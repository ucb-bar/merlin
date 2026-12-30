"""Run region discovery and its proofs on the programs of an archived Gemmini benchmark study.

ARCHIVE is the extracted archive of that study. It is not distributed with the repository.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.discovery.certificate import check_certificate
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen.capsules.proofs import ProofStore, program_proofs

# SHA-256 of the archive's rows.json and summary.json, and of the sorted "<case> <receipt digest>" lines.
ROWS = "617d602a1f225e810063d29688536a13a770846ae1f14fd013cd8b2751251996"
SUMMARY = "58dcd6076b3dca92de84bc8f16a6028333f8097ac67850eda486dcedf794a462"
RECEIPTS = "a27405f3f1a14f2e0c80e5fc6276cc5ea33ae8b52a893e9949e1d1d4d11c7060"


def source_replay_details(enabled):
    if enabled:
        return ("[model2MLIR comparison of the six cases archived as PyTorch source](source-replay/README.md) · "
                "[Source provenance for all 159 cases](source-replay/provenance.json)\n")
    return ("To generate the six source comparisons alongside these results, supply "
            "`--source-inputs SOURCE_INPUTS --source-runner SOURCE_RUNNER` to "
            "`tests/integration/designs/gemmini/replay/historical/historical_capsules.py` "
            "when rebuilding the suite.\n")


def index_core(spec, archive, out, lean_project=None, lake="lake", jobs=1, *, source_inputs=None, source_runner=None):
    if (source_inputs is None) != (source_runner is None):
        raise ValueError("--source-inputs and --source-runner must be supplied together")
    if jobs < 1:
        raise ValueError("expected a positive number of Lean workers")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if sha256_file(archive / "rows.json") != ROWS or sha256_file(archive / "summary.json") != SUMMARY:
        raise ValueError("rows.json or summary.json differs from the pinned archive")
    rows = json.loads((archive / "rows.json").read_text())
    historical = json.loads((archive / "summary.json").read_text())
    receipts = {r["case"]: sha256_file(archive / r["receipt"]) for r in rows}
    stamp = "\n".join(f"{key} {receipts[key]}" for key in sorted(receipts))
    if hashlib.sha256(stamp.encode()).hexdigest() != RECEIPTS:
        raise ValueError("the per-case receipts differ from the pinned archive")
    design = load_design(spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".history-") as staging:
        root = Path(staging) / "capsules"
        root.mkdir()
        store = ProofStore(root)
        cases = []
        counts = Counter()
        for row in rows:
            cid = row["case"]
            receipt = json.loads((archive / row["receipt"]).read_text())
            frontend = receipt.get("frontend", receipt)
            entry = {"case": cid, "receipt": row["receipt"], "receipt_sha256": receipts[cid],
                     "fresh4": row["fresh4"], "fresh5": row["fresh5"], "historical_pytorch_exact": row["exact"]}
            source = Path(cid) / "forward.mlir"
            path = archive / source
            digest = frontend.get("mlir_sha256")
            if digest is None:
                if path.exists():
                    raise ValueError(f"{cid} has unpinned program IR")
                entry["status"] = "source_screen_only"
            else:
                if sha256_file(path) != digest:
                    raise ValueError(f"{cid} has modified program IR")
                module = ir.parse(path.read_text())
                report = discover(design, module)
                size = {"regions": len(report["regions"]), "rewrites": len(report.get("rewrite_candidates", ())),
                        "groups": len(report.get("grouped_products", ())),
                        "readouts": len(report["proof_obligations"]["readouts"])}
                entry.update(mlir=str(source), mlir_sha256=digest, candidates=size,
                             refusals=dict(Counter(r["code"] for r in report["refusals"])))
                if any(size.values()):
                    folder = root / "cases" / cid
                    folder.mkdir(parents=True)
                    entry["status"] = "matched_region"
                    links = program_proofs(design, module, report, folder, store)
                    write_pretty_json(folder / "candidates.json", report)
                    write_pretty_json(folder / "proof-index.json", links)
                    entry["proof_index"] = str((folder / "proof-index.json").relative_to(root))
                else:
                    entry["status"] = "no_matching_region"
            counts[entry["status"]] += 1
            cases.append(entry)

        if lean_project is not None:
            def replay(record):
                return check_certificate(root / record["file"], lean_project, lake)
            records = list(store.records.values())
            with ThreadPoolExecutor(max_workers=jobs) as workers:
                for record, checked in zip(records, workers.map(replay, records), strict=True):
                    record.update(checked)

        index = {"schema": "merlin.historical_capsule_derivations", "design_sha256": design.sha256,
                 "archive_hint": str(archive.resolve()), "rows_sha256": ROWS, "receipts_sha256": RECEIPTS,
                 "roster_sha256": historical["roster_sha256"], "counts": dict(counts),
                 "proofs": store.records, "cases": cases}
        write_pretty_json(root / "index.json", index)
        if source_inputs is not None:
            from historical_source import source_replay

            source_replay(spec, root / "index.json", source_inputs, source_runner, root / "source-replay",
                          lean_project=lean_project, lake=lake)
        shutil.copyfile(Path(__file__).with_name("historical_replay_test.py"), root / "test_historical.py")
        (root / "README.md").write_text(
            "# Historical capsule derivations\n\n"
            f"The archived study contains {len(cases)} cases. Region discovery found "
            f"device regions in {counts['matched_region']} programs. {counts['no_matching_region']} prepared "
            f"programs have no matching region, and {counts['source_screen_only']} cases are archived as PyTorch "
            "source only, without prepared MLIR. A match establishes the linked regional obligations. "
            "The archived grades are preserved per case.\n\n"
            "[Coverage, original identities and proof statuses](index.json) · [Per-case candidates and graphs](cases/) · "
            "[Lean certificates](proofs/)\n\n"
            "Run `python -m pytest tests/historical-capsules` in the compiler repository. Set `MERLIN_HISTORICAL_REPLAY` "
            "to the archive directory when it has moved. Set `MERLIN_DESIGN_SPEC` to repeat candidate discovery.\n\n"
            + source_replay_details(source_inputs is not None))
        root.rename(out)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lean-project", type=Path)
    parser.add_argument("--lake", default="lake")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--source-inputs", type=Path, help="directory with one folder per case archived as PyTorch source only (loader, FX trace, weights, expected outputs)")
    parser.add_argument("--source-runner", type=Path, help="Python file that defines the helpers argument, operation and unpack for the archived FX graphs; pinned by SHA-256")
    args = parser.parse_args()
    print(index_core(args.spec, args.archive, args.out, args.lean_project, args.lake, args.jobs,
                     source_inputs=args.source_inputs, source_runner=args.source_runner)["counts"])
