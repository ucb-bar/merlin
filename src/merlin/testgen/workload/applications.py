"""Package application captures and account for declared workload coverage."""

import json
import shutil
from collections import Counter
from pathlib import Path

from merlin.api import load_bundle
from merlin.common import cache
from merlin.common.digest import write_pretty_json
from merlin.oot.grading.sections import survey
from merlin.testgen.workload.pytorch_corpus import lower_cases, package_cases
from merlin.testgen.workload.section_replay import package_sections, write_section_outlines
from merlin.testgen.workload.source_exports import exports_from_capture


def export_application(design, folder, name, model, inputs, *, elements=frozenset(), phase_outputs=None,
                        functional_scope=None, oracle=None):
    """Export a CPU PyTorch program and check one witness per live section signature."""
    import torch

    folder = Path(folder)
    source = folder / "source"
    source.mkdir(parents=True)
    export = source / "program.pt2"
    with torch.no_grad():
        result = model(*inputs)
    if oracle is not None:
        write_pretty_json(folder / "phase-oracle.json", oracle(result))
    storage = {torch.bfloat16: torch.uint16, torch.float8_e4m3fn: torch.uint8}
    expected = [value.contiguous().view(storage.get(value.dtype, value.dtype)).numpy()
                for value in torch.utils._pytree.tree_leaves(result)]
    torch.export.save(torch.export.export(model, inputs), export)
    record = package_cases(design, folder, [(name, source, inputs, expected)], elements=elements)
    bundle = folder / "bundle"
    sections = survey(bundle, elements=elements)
    record["pytorch_sections"] = package_sections(
        design, bundle, sections, {name: export}, folder / "pytorch-sections", elements=elements,
    )
    record["sections"] = write_section_outlines(sections, folder)
    if phase_outputs is not None:
        bindings, start = [], 0
        for phase, values in zip(phase_outputs, result, strict=True):
            stop = start + len(torch.utils._pytree.tree_leaves(values))
            bindings.append({"phase": phase, "program": name, "results": list(range(start, stop))})
            start = stop
        write_pretty_json(folder / "phase-outputs.json", bindings)
    if functional_scope is not None:
        write_pretty_json(folder / "scope.json", functional_scope)
        record["scope"] = functional_scope
    return record


def package_application_sections(bundle, source_exports, destinations, *, elements=frozenset()):
    """Capture the same CPU section witnesses once and lower for every selected design."""
    destinations = [(design, Path(folder).resolve()) for design, folder in destinations]
    folders = {folder for _, folder in destinations}
    if not folders or len(folders) != len(destinations):
        raise ValueError("select at least one design and a distinct output directory per design")
    for folder in folders:
        if (folder / "pytorch-sections").exists():
            raise FileExistsError(folder / "pytorch-sections")
    found = survey(bundle, elements=elements)
    first_design, first_folder = destinations[0]
    source = first_folder / "pytorch-sections"
    package_sections(first_design, bundle, found, source_exports, source, elements=elements)
    for design, folder in destinations:
        section_dir = folder / "pytorch-sections"
        if section_dir != source:
            section_dir.mkdir(parents=True)
            cache.link(source / "coverage.json", section_dir / "coverage.json")
            for name in ("source", "bundle"):
                if (source / name).is_dir():
                    shutil.copytree(source / name, section_dir / name, copy_function=cache.place)
            if (section_dir / "bundle").is_dir():
                verified = json.loads((source / "verification.json").read_text())
                lower_cases(design, section_dir, section_dir / "bundle", elements, verified=verified)
        write_section_outlines(found, folder)


def write_workload_inventory(destination, designs, evidence):
    """Report phase obligations and checked snapshots without conflating those with qualification."""
    destination = Path(destination).resolve()
    rows, catalogs = [], {}
    for target, design in designs.items():
        for item in design.application["workloads"]:
            name = item["id"]
            folder = evidence.get((target, name))
            if folder is not None:
                folder = Path(folder).resolve()
                proof = folder / "pytorch-sections/coverage.json"
                census = json.loads((folder / "section-coverage.json").read_text())
                witnesses = {section["signature"]: section["status"]
                             for section in json.loads(proof.read_text())["sections"]}
                phase_output_path = folder / "phase-outputs.json"
                phase_outputs = json.loads(phase_output_path.read_text()) if phase_output_path.is_file() else None
                scope_path = folder / "scope.json"
                scope = json.loads(scope_path.read_text()) if scope_path.is_file() else None
                bundle = load_bundle(folder / census["bundle"])
                if declared_capture(design, bundle, phase_outputs=phase_outputs)["id"] != name:
                    raise ValueError("workload inventory has a different phase declaration")
                for program in bundle.programs:
                    original = Counter(site["overload"] for site in program.record.get("original_aten_sites") or ())
                    deployed = Counter(site["overload"] for site in program.record.get("deployed_aten_sites") or ())
                    key = f"{target}.{name}.{program.name}"
                    catalogs[key] = {"original_aten_sites": dict(sorted(original.items())),
                                     "deployed_aten_sites": dict(sorted(deployed.items())),
                                     "section_coverage": proof.relative_to(destination).as_posix()}
            for index, phase in enumerate(item["phases"]):
                capture_phase = item.get("capture_phases", {}).get(phase, phase)
                row = {"target": target, "workload": name, "phase": phase, "phase_index": index,
                       "capture_phase": capture_phase, "status": "capture_missing"}
                if folder is not None:
                    if phase_outputs is not None:
                        capture_phase = row["capture_phase"] = phase_outputs[index]["program"]
                        row["boundary_tensors"] = phase_outputs[index]["results"]
                        if scope is not None:
                            row["scope"] = scope["kind"]
                    signatures = {s["signature"] for s in census["by_section"]
                                  if s["program"] == capture_phase and s["outputs"]}
                    checked = sum(witnesses.get(signature) == "captured" for signature in signatures)
                    row["section_coverage"] = proof.relative_to(destination).as_posix()
                    if not any(program.name == capture_phase for program in bundle.programs):
                        status = "capture_missing"
                    else:
                        status = "capture_checked" if signatures and checked == len(signatures) else "capture_incomplete"
                    row.update(live_signatures=len(signatures), checked_signatures=checked, status=status)
                missing = [key for key in ("revision", "dataset", "quality")
                           if "unresolved" in json.dumps(item.get(key))]
                if folder is not None and scope:
                    missing.extend(scope.get("unresolved_spec_bindings", ()))
                if missing:
                    row["unresolved_spec_bindings"] = missing
                rows.append(row)
    write_pretty_json(destination / "declared-workloads.json", {"schema": "merlin.prep.workloads.v1", "phases": rows})
    write_pretty_json(destination / "application-aten.json", {"programs": catalogs})


def declared_capture(design, bundle, *, phase_outputs=None):
    """Resolve a model2MLIR capture against the design's declared application and phase order."""
    match = [row for row in design.application["workloads"]
             if row.get("capture", row["id"]) == bundle.workload]
    if len(match) != 1:
        raise ValueError(f"{design.name} has no unique declaration for {bundle.workload}")
    workload, = match
    names = [workload.get("capture_phases", {}).get(phase, phase) for phase in workload["phases"]]
    if phase_outputs is None and names == [program.name for program in bundle.programs]:
        return workload
    if phase_outputs is not None and len(bundle.programs) == 1:
        program, = bundle.programs
        ports = [port for phase in phase_outputs for port in phase["results"]]
        if ([row["phase"] for row in phase_outputs] == list(workload["phases"])
                and all(row["program"] == program.name and row["results"] for row in phase_outputs)
                and ports == list(range(len(program.results)))):
            return workload | {"phases": [program.name], "phase_outputs": phase_outputs}
    raise ValueError(f"{design.name}.{workload['id']} expects captured phases {names}")


def main():
    from argparse import ArgumentParser

    import torch

    from merlin.contracts import load_design

    parser = ArgumentParser(description="Capture and lower CPU witnesses from a saved PyTorch application")
    parser.add_argument("bundle", type=Path, help="model2MLIR capture with saved PyTorch exports")
    parser.add_argument("--target", nargs=2, action="append", required=True, metavar=("SPEC", "OUTPUT"))
    parser.add_argument("--export", nargs=2, action="append", default=[], metavar=("PROGRAM", "FILE"))
    parser.add_argument("--element", action="append", default=[], metavar="MLIR_TYPE")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle = load_bundle(args.bundle)
    sources = exports_from_capture(bundle)
    for name, path in args.export:
        bundle.program(name)
        sources[name] = Path(path).resolve(strict=True)
    destinations = [(load_design(spec), Path(out)) for spec, out in args.target]
    package_application_sections(bundle.path, sources, destinations, elements=frozenset(args.element))


if __name__ == "__main__":
    main()
