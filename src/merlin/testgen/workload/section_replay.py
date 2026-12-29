"""Replay every occurrence in a captured phase and package the verified sections."""

import json
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from merlin.api import load_bundle
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import ir, quant, sections
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.contracts import load_design
from merlin.oot.grading.sections import survey
from merlin.testgen.workload.pytorch_corpus import package_cases
from merlin.testgen.workload.pytorch_sections import generate_pytorch_sections, replay_pytorch_phase
from merlin.testgen.workload.source_exports import saved_export
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, binding_consistency, compare, load_program
from merlin.verification.tile import exact_words


def write_section_outlines(found, destination):
    """Write one outline per live signature with all recorded source occurrences."""
    destination = Path(destination).resolve()
    report = found.describe()
    if found.bundle.is_relative_to(destination):
        report["bundle"] = found.bundle.relative_to(destination).as_posix()
    represented = {group.signature for group in found.groups if group.sections[0].outputs}
    report["live_signature_coverage"] = sections.coverage(found.groups, found.totals, represented)
    section_ir = destination / "section-ir"
    section_ir.mkdir(parents=True, exist_ok=True)
    outlines = []
    for index, group in enumerate(found.groups):
        section = group.sections[0]
        if not section.outputs:
            continue
        part = found.partition(section.program)
        text, conversions = part.section_program(section)
        module = ir.parse(text)
        quant.lower_quantize(module)
        module.verify()
        path = section_ir / f"section-{index:03d}.mlir"
        path.write_text(ir.print_generic(module))
        outlines.append({
            "file": str(path.relative_to(destination)),
            "sha256": sha256_file(path),
            "signature": group.signature,
            "representative": section.describe(),
            "occurrences": [member.label for member in group.sections],
            "inputs": [part.describe_ref(ref) | {"role": role}
                       for ref, role in zip(section.inputs, section.roles, strict=True)],
            "outputs": [part.describe_ref(ref) for ref in section.outputs],
            "int8_conversion_remap": conversions,
        })
    report["outlined_live_signatures"] = outlines
    write_pretty_json(destination / "section-coverage.json", report)
    return report


def write_boundary_coverage(found, folder):
    """Join every actual occurrence and live SSA edge to its verified PyTorch witness."""
    coverage_path = folder / "pytorch-sections/coverage.json"
    coverage = json.loads(coverage_path.read_text())
    bundle_sha256 = sha256_file(found.bundle / "bundle.json")
    if bundle_sha256 != coverage["parent_bundle_sha256"]:
        raise ValueError(f"{folder}: witness and boundary graph use different captures")
    witnesses = {row["signature"]: row for row in coverage["sections"]}
    lowering_path = folder / "pytorch-sections/lowered/lowering.json"
    lowered = json.loads(lowering_path.read_text())["programs"] if lowering_path.is_file() else {}
    programs = {}
    for part in found.partitions:
        graph = part.boundary_graph()
        for occurrence in graph["sections"]:
            if not occurrence["outputs"]:
                occurrence["witness"] = {"status": "dead"}
                continue
            witness = witnesses[occurrence["signature"]]
            program = witness.get("program")
            occurrence["witness"] = {
                "status": witness["status"],
                **({"program": program, "interface_checked": lowered[program]["check"] is True}
                   if program else {"reason": witness["reason"]}),
            }
        programs[part.program] = graph
    path = folder / "boundary-coverage.json"
    write_pretty_json(path, {
        "schema": "merlin.section_boundary_coverage.v1",
        "parent_bundle_sha256": bundle_sha256,
        "signature_coverage_sha256": sha256_file(coverage_path),
        "phase_bindings": binding_consistency(found.bundle),
        "programs": programs,
    })
    return path


def package_sections(design, incoming, found, source_exports, destination, *, elements=frozenset()):
    """Generate one CPU witness per live signature in a surveyed capture."""
    cases = generate_pytorch_sections(incoming, found, source_exports, destination)
    return package_cases(design, destination, cases, elements=elements) if cases else {"programs": []}


def check_phase(bundle, design, program, out, *, elements=frozenset()):
    """Capture, lower, and independently replay every live section of a phase."""
    bundle = load_bundle(bundle)
    program = bundle.program(program)
    found = survey(bundle.path, program=program.name, elements=elements)
    package = partial(package_cases, design, out, elements=elements)
    replay_pytorch_phase(bundle.path, found, program.name, saved_export(program), out, package=package)
    return replay_interfaces(bundle.path, out)


def publish_boundary_coverage(numerical):
    """Rebuild the saved section partitions and attach their verified witnesses."""
    found_by_capture = {}
    for path in sorted(Path(numerical).glob("**/section-coverage.json")):
        census = json.loads(path.read_text())
        bundle = (path.parent / census["bundle"]).resolve()
        if bundle not in found_by_capture:
            elements = frozenset({"bf16"}) if census["format"] == "as_authored" else frozenset()
            found_by_capture[bundle] = survey(bundle, elements=elements)
        found = found_by_capture[bundle]
        if found.describe()["by_section"] != census["by_section"]:
            raise ValueError(f"{path}: rebuilt partition differs from the saved census")
        write_boundary_coverage(found, path.parent)


def _connected_inputs(graph, replayed, arguments, results):
    """Require each live port exactly once, with a producer available at its use."""
    rows = graph["sections"]
    order = [s["index"] for s in rows]
    if (not results or not rows or len(order) != len(set(order))
            or order != [s["index"] for s in replayed]):
        raise ValueError("missing, duplicate or reordered section execution")
    inputs = {i: {} for i in order}
    position = {i: n for n, i in enumerate(order)}
    returned = set()
    for edge in graph["edges"]:
        source = edge["producer"]
        earlier = -1
        if "section" in source:
            earlier = position.get(source["section"], -1)
            if earlier < 0 or not 0 <= source["port"] < rows[earlier]["outputs"]:
                raise ValueError("invalid section output")
        elif not 0 <= source.get("argument", -1) < arguments:
            raise ValueError("missing phase input or unsupported host glue")
        for port in edge["consumers"]:
            i, k = port["section"], port["port"]
            if position.get(i, -1) <= earlier or k in inputs[i]:
                raise ValueError("duplicate or unavailable section input")
            inputs[i][k] = source
        for k in edge["returns"]:
            if k in returned:
                raise ValueError("duplicate phase return")
            returned.add(k)
    if returned != set(range(results)) or any(set(inputs[s["index"]]) != set(range(s["inputs"])) for s in rows):
        raise ValueError("incomplete phase boundary")
    return inputs


def replay_interfaces(parent, folder):
    """Run the saved interfaces on the original phase inputs and live producer outputs."""
    parent, folder = Path(parent), Path(folder)
    replay = json.loads((folder / "replay.json").read_text())
    graph = replay["graph"]
    bundle = load_bundle(folder / "bundle")
    if (sha256_file(parent / "bundle.json") != replay["bundle_sha256"]
            or sha256_file(bundle.path / "bundle.json") != replay["checked_interfaces"]["bundle_sha256"]):
        raise ValueError("phase or section bundle differs from the PyTorch replay")
    parent_program = load_bundle(parent).program(graph["program"])
    phase = load_program(parent, parent_program.name, io_only=True)
    if not replay["ok"]:
        raise ValueError("upstream phase replay failed")
    inputs = _connected_inputs(graph, replay["replayed_sections"], len(phase.arguments), len(phase.goldens))
    live = {}

    def value(source):
        if "argument" in source:
            return phase.arguments[source["argument"]]
        return live[source["section"]][source["port"]]

    def check(actual, expected):
        exact = exact_words(actual, expected)
        metrics = compare(actual, expected, FloatPolicy())
        if expected.dtype.kind not in ("f", "c"):
            metrics["ok"] = exact
        return {**metrics, "bit_exact": exact}

    interfaces = {row["name"]: row for row in replay["checked_interfaces"]["programs"]}
    sections = []
    for section in replay["replayed_sections"]:
        index = section["index"]
        name = f"section_{index:03d}"
        directory = folder / "lowered" / name
        interface = directory / "interface.mlir"
        receipt = json.loads((directory / "lowering.json").read_text())
        sha256 = sha256_file(interface)
        if (sha256 != receipt["interface"]["sha256"]
                or sha256 != interfaces[name]["interface"]["sha256"]
                or not interfaces[name]["final_check"]):
            raise ValueError(f"{name}: interface differs from its checked lowering")
        inputs_for_section = inputs[index]
        # The outliner lifts state into buffers; the remaining argument order is
        # the activation port order in the original SSA boundary.
        activation_sources = [source for _, source in sorted(inputs_for_section.items())
                              if "section" in source
                              or parent_program.arguments[source["argument"]].kind == "input"]
        input_indices = [arg.index for arg in bundle.program(name).arguments if arg.kind == "input"]
        data = load_program(bundle.path, name, io_only=True)
        for position, source in zip(input_indices, activation_sources, strict=True):
            data.arguments[position] = value(source)
        layouts = [WeightLayout(row["argument"], row["name"], tuple(row["permutation"]),
                                tuple(row["stored_shape"]), tuple(row["bound_shape"]))
                   for row in receipt["normalized"]["weight_layouts"]]
        module = reference.parse(interface.read_text(), dialects=bundle.dialects)
        live[index] = reference.evaluate(module, bind_layouts(layouts, data.arguments))
        if not live[index] or len(live[index]) != graph["sections"][len(sections)]["outputs"]:
            raise ValueError("interface output arity differs from the phase boundary")
        sections.append({"index": index, "interface_sha256": sha256,
                         "outputs": [check(actual, expected)
                                     for actual, expected in zip(live[index], data.goldens, strict=True)]})

    returned = {}
    for edge in graph["edges"]:
        for port in edge["returns"]:
            if "rematerialized" in edge["producer"]:
                raise ValueError(f"phase return {port} requires separate host glue")
            returned[port] = check(value(edge["producer"]), phase.goldens[port])
    results = [returned[i] for i in range(len(phase.goldens))]
    report = {"schema": "merlin.interface_section_replay.v1",
              "pytorch_replay_sha256": sha256_file(folder / "replay.json"),
              "sections": sections, "phase_checks": results,
              "ok": all(row["ok"] for row in results)
              and all(out["ok"] for section in sections for out in section["outputs"])}
    write_pretty_json(folder / "interface-replay.json", report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    coverage = subcommands.add_parser("coverage")
    coverage.add_argument("numerical", type=Path)
    phase = subcommands.add_parser("phase")
    phase.add_argument("bundle", type=Path)
    phase.add_argument("--design", type=Path)
    phase.add_argument("--program")
    phase.add_argument("--out", type=Path, required=True)
    phase.add_argument("--element", action="append", default=[])
    phase.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()

    if args.action == "coverage":
        publish_boundary_coverage(args.numerical)
        return
    if args.replay_only:
        report = replay_interfaces(args.bundle, args.out)
    else:
        if args.design is None or args.program is None:
            phase.error("capturing sections requires --design and --program")
        import torch

        torch.set_num_threads(1)
        report = check_phase(args.bundle, load_design(args.design), args.program, args.out,
                             elements=frozenset(args.element))
    if not report["ok"]:
        raise ValueError(f"connected interface replay failed, see {args.out / 'interface-replay.json'}")


if __name__ == "__main__":
    main()
