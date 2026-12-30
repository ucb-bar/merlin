"""Machine-readable tables for auditing a derived compiler study."""

import csv
import inspect
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from merlin.common.digest import write_pretty_json
from merlin.testgen.workload.study_dataflow import attention_chains
from merlin.testgen.workload.study_operators import attention_products, convolution_options


def _csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict, tuple)) else value
                             for key, value in row.items()})


def fx_modules(program):
    """Read graph provenance without deserializing checkpoint tensors."""
    from merlin.testgen.workload.source_exports import saved_export

    name = next((name for name in ("source.pt2", "program.pt2") if name in program.record["files"]), None)
    if name is None:
        return {"status": "missing_export", "modules": []}
    with ZipFile(saved_export(program)) as archive:
        graphs = [key for key in archive.namelist()
                  if key.endswith("/models/model.json") or key == "serialized_exported_program.json"]
        if len(graphs) != 1:
            return {"status": "unrecognized_export_graph", "modules": []}
        source = json.loads(archive.read(graphs[0]))
        graph = source.get("graph_module", {}).get("graph", {})
        nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        return {"status": "unrecognized_export_graph", "modules": []}
    modules = defaultdict(set)
    for node in nodes:
        entries = node.get("metadata", {}).get("nn_module_stack", "").split(";")
        for entry in entries:
            _key, _comma, suffix = entry.partition(",")
            path, separator, kind = suffix.partition(",")
            if separator:
                modules[path, kind].add(node["target"].removeprefix("torch.ops."))
    return {"status": "read" if modules else "no_module_provenance", "export_sha256": program.file_sha256(name),
            "attention_chains": attention_chains(nodes, program.record.get("deployed_aten_sites", ())),
            **({"symbolic_constraints": _symbolic_constraints(source, graph)} if source.get("range_constraints") else {}),
            "modules": [{"path": path, "class": kind, "deployed_targets": sorted(operators)}
                        for (path, kind), operators in sorted(modules.items())]}


def _symbolic_constraints(source, graph):
    values = {key: value for field in ("sym_int_values", "sym_bool_values", "sym_float_values")
              for key, value in graph.get(field, {}).items()}
    uses = []
    for position, node in enumerate(graph["nodes"]):
        args = {arg["name"]: arg["arg"] for arg in node.get("inputs", ())
                if arg["arg"].keys() & {"as_sym_int", "as_sym_bool", "as_sym_float"}}
        if args:
            uses.append({"position": position, "target": node["target"], "symbolic_arguments": args})
    return {"ranges": source["range_constraints"], "values": values, "uses": uses}


def write_tables(report, destination, *, support=None):
    from m2m.coverage import registry
    from torch import nn

    from merlin.testgen.workload.shape_contracts import audit_shapes

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    selected = set(report["performance_cover"]["selected_cases"])
    _csv(destination / "dense-shapes.csv",
         ["case", "selected", "mapping", "m", "k", "n", "macs", "application_occurrences", "padded_storage_bytes",
          "covers", "application_sites"],
         ({"case": key, "selected": key in selected, "mapping": row["mapping"],
           **dict(zip(("m", "k", "n"), row["shape_mkn"], strict=True)), "macs": row["cost"],
           "application_occurrences": row.get("application_occurrences", 0),
           "padded_storage_bytes": row["padded_storage_bytes"], "covers": row["covers"],
           "application_sites": row.get("application_sites", [])}
          for key, row in report["performance_candidates"].items()))

    signatures, sections, modules, configurations, operands = [], [], [], [], []
    observed = defaultdict(set)
    for capture in report["captures"]:
        app = capture["application"]
        sections.extend({"application": app, **section} for section in capture["live_sections"])
        for phase in capture["phases"]:
            name = phase["phase"]
            modules.append({"application": app, "phase": name, **phase["deployed_fx_modules"]})
            for obligation in phase.get("operand_obligations", ()):
                overload = phase["aten_signatures"][obligation["signature"]]["overload"]
                operands.extend({"application": app, "phase": name, "signature": obligation["signature"],
                                 "overload": overload, **port} for port in obligation["ports"])
            for key, row in phase["aten_signatures"].items():
                signatures.append({"application": app, "phase": name, "signature": key, **row})
                observed[row["overload"]].add(f"{app}/{name}")
                try:
                    geometry = convolution_options(row) or attention_products(row)
                    if geometry is None:
                        continue
                except (KeyError, IndexError, ValueError, TypeError, SyntaxError) as error:
                    geometry = {"unresolved": str(error)}
                configurations.append({"application": app, "phase": name, "signature": key,
                                       "overload": row["overload"], "geometry": geometry, "sites": row["sites"]})
    _csv(destination / "application-aten.csv",
         ["application", "phase", "signature", "overload", "args", "kwargs", "result", "sites"], signatures)
    _csv(destination / "live-sections.csv",
         ["application", "signature", "name", "multiplicity", "occurrences", "ops", "contractions", "macs", "work"], sections)
    write_pretty_json(destination / "fx-modules.json", modules)
    write_pretty_json(destination / "operator-configurations.json", configurations)
    _csv(destination / "operand-shapes.csv", ["application", "phase", "signature", "overload", "port", "rank",
                                            "shape", "stride", "dtype", "layout", "axes"], operands)
    write_pretty_json(destination / "logical-contractions.json", report.get("application_precision_candidates", []))
    write_pretty_json(destination / "aten-shape-audit.json", audit_shapes(report))

    probes = defaultdict(list)
    if support:
        if support["design_sha256"] != report["design_sha256"]:
            raise ValueError("ATen witness report belongs to a different design")
        for case in support["cases"]:
            probes[case["overload"]].append({key: case[key] for key in
                ("mapping", "form", "status", "device_execution", "interface_exact", "regions", "groups") if key in case})
    _csv(destination / "aten-registry.csv", ["overload", "schema", "observed_phases", "probe_results"],
         ({"overload": key, "schema": schema, "observed_phases": sorted(observed[key]), "probe_results": probes[key]}
          for key, schema in registry().items()))
    module_inventory = []
    for name, kind in inspect.getmembers(nn, inspect.isclass):
        if name.startswith("_") or not issubclass(kind, nn.Module) or kind is nn.Module:
            continue
        try:
            constructor = str(inspect.signature(kind))
        except (TypeError, ValueError):
            constructor = None
        module_inventory.append({"name": name, "class": f"{kind.__module__}.{kind.__qualname__}", "constructor": constructor})
    _csv(destination / "torch-nn.csv", ["name", "class", "constructor"], module_inventory)
