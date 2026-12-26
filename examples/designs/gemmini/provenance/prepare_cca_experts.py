"""Prepare source and lift inputs from the pinned Exo cross-build bundle."""

import argparse
import json
from pathlib import Path

from merlin.infra.artifacts import file_sha256, write_json
from merlin.tools.cca import analysis, api


def prepare(bundle, facts, out, variants):
    design = Path(__file__).resolve().parents[1]
    pins = json.loads((design / "provenance/exo-experts.json").read_text())
    source = out / "sources"
    source.mkdir(parents=True, exist_ok=True)
    license_path = bundle / "licenses/exo-MIT.txt"
    files = {license_path: pins["license_sha256"]}
    for row in pins["variants"].values():
        files[bundle / "public-reference/source" / row["source"]] = row["source_sha256"]
    for file, digest in files.items():
        content = file.read_bytes()
        if file_sha256(file) != digest:
            raise ValueError(f"{file.name}: source bundle digest differs")
        (source / file.name).write_bytes(content)
    write_json(source / "provenance.json", {
        key: pins[key] for key in ("repository", "revision", "source_directory", "license")
    } | {"source_sha256": {path.name: sha for path, sha in files.items()}})
    receipts, catalog = {}, {}
    for variant in variants:
        row = pins["variants"][variant]
        elf = bundle / "public-reference/elf" / row["elf"]
        if file_sha256(elf) != row["elf_sha256"]:
            raise ValueError(f"{elf.name}: binary bundle digest differs")
        directory = out / "lifts" / variant
        lift = api.lift(elf=elf, target=design / "cca.json", facts=facts, out=directory, entry=row["entry"],
                        registers=row["registers"], buffers={k: (name, size, None)
                                                              for k, (name, size) in row["buffers"].items()},
                        max_events=300_000, budget=2_000_000, html=False)
        status = lift["status"]
        evidence = analysis.analyze(lift)
        del lift
        analysis_path = write_json(directory / "analysis.json", {"schema": "merlin.cca_analysis", "candidate": evidence})
        receipts[variant] = {
            "entry": row["entry"], "scope": row["scope"], "elf_sha256": row["elf_sha256"],
            "lift": (directory / "lifted.json").relative_to(out).as_posix(),
            "analysis": (directory / "analysis.json").relative_to(out).as_posix(),
            "complete": evidence["path"]["complete"], "scalar_steps": status["steps"], "commands": status["commands"],
            "unresolved_effects": len(evidence["barriers"]), "observations": len(evidence["observations"]),
            "scope_of_evidence": "static scalar lift with declared ABI inputs",
        }
        catalog[variant] = {"analysis": analysis_path.relative_to(out).as_posix(),
                            "analysis_sha256": file_sha256(analysis_path), "program_sha256": row["elf_sha256"],
                            "scope": row["scope"], **({"contract": row["contract"]} if "contract" in row else {})}
    write_json(out / "experts.json", {"schema": "merlin.cca_expert_catalog", "experts": catalog})
    return write_json(out / "index.json", {"sources": "sources/provenance.json", "kernels": receipts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--facts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", action="append", choices=("matmul", "convolution"))
    args = parser.parse_args()
    print(prepare(args.bundle, args.facts, args.out, args.variant or ("matmul", "convolution")))


if __name__ == "__main__":
    main()
