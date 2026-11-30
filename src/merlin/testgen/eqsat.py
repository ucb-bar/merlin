"""Materialize bounded e-graphs and replay the region's projected equations in Lean."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from merlin.compiler.frontend import ir
from merlin.compiler.global_opt import discover
from merlin.compiler.global_opt.readout_eqsat import readout_graph
from merlin.contracts.arithmetic import signed_bounds
from merlin.contracts.readout import SCALED

LEAN_MLIR_REVISION = "b8c4a771319a044854a4bbb49b8821381ef86ff8"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _orders_in_program(design, mapping, exit_name, bounds, path):
    source = path.read_text()
    ir.parse(source).verify()
    report = discover(design, source, regions_only=True)
    names = {"round_even": "round_even", "arith.maximumf": "lower", "arith.minimumf": "upper"}
    for row in report["regions"]:
        proof = row.get("derivation", {}).get("readout")
        if row["mapping"] != mapping or row["exit"] != exit_name or not proof:
            continue
        stages = proof["source_stages"]
        if len(stages) != 3:
            continue
        order = tuple(names[key] for key, _ in stages)
        if sorted(order) != ["lower", "round_even", "upper"]:
            continue
        literals = dict(stages)
        if (literals["arith.maximumf"], literals["arith.minimumf"]) == bounds:
            yield order, {"ops": row["ops"], "parameters": row["parameters"], "derivation": row["derivation"]}


def _numeric_orders(orders, lower, upper):
    # Include neighboring binary32 values around half ties and both saturation edges.
    ties = np.arange(lower - 2, upper + 3, dtype=np.float32) + np.float32(0.5)
    values = np.concatenate((ties, np.nextafter(ties, np.float32(-np.inf)),
                             np.nextafter(ties, np.float32(np.inf)), np.array([-0., 0.], dtype=np.float32)))
    expected = np.clip(np.rint(values), lower, upper).astype(np.int8)
    stages = {"round_even": np.rint, "lower": lambda x: np.maximum(x, lower), "upper": lambda x: np.minimum(x, upper)}
    for order in orders:
        observed = values
        for stage in order:
            observed = stages[stage](observed)
        np.testing.assert_array_equal(observed.astype(np.int8), expected)
    return values.size


def _readouts(design, mapping, exits, directory, program):
    cases = []
    for exit_name, lower, upper in exits:
        seeds = (_orders_in_program(design, mapping, exit_name, (lower, upper), program) if program is not None
                 else [(("round_even", "lower", "upper"), None)])
        for order, source in seeds:
            graph, orders, edges = readout_graph(lower, upper, order)
            path = directory / f"readout-{len(cases)}.mlir"
            path.write_text(str(graph) + "\n")
            cases.append({"exit": exit_name, "bounds": [lower, upper], "source_order": order, "source_region": source,
                          "orders": orders, "rewrites": edges, "graph": path.name, "graph_sha256": _sha(path),
                          "exact_byte_samples_per_order": _numeric_orders(orders, lower, upper)})
    fractional = 1.5
    graph, orders, _ = readout_graph(fractional, exits[0][2])
    if any(order.index("lower") < order.index("round_even") for order in orders):
        raise ValueError("rounding crossed a fractional endpoint")
    (directory / "fractional-bound.mlir").write_text(str(graph) + "\n")
    return {"kind": "readout", "status": "matched" if cases else "no_matching_region", "regions": cases,
            "negative": {"lower": fractional, "input": 0, "byte_round_after_lower": int(round(fractional)),
                         "byte_lower_after_round": int(fractional),
                         "admitted_orders": orders}}


def _lean_check(path, project, lake):
    project = project.resolve()
    proc = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True, text=True)
    if proc.returncode or proc.stdout.strip() != LEAN_MLIR_REVISION:
        raise ValueError(f"expected lean-mlir revision {LEAN_MLIR_REVISION}")
    executable = shutil.which(lake)
    if executable is None:
        raise ValueError(f"Lake executable unavailable: {lake}")
    executable = os.path.abspath(executable)
    env = {**os.environ, "PATH": os.path.dirname(executable) + os.pathsep + os.environ["PATH"]}
    run = subprocess.run([executable, "env", "lean", "-DwarningAsError=true", str(path.resolve())],
                         cwd=project / "LeanMLIR", env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    printed = set()
    for name, axioms in re.findall(r"'Merlin\.Replay\.(\w+)' depends on axioms: \[([^\]]*)\]", run.stdout):
        if set(axioms.split(", ")) - allowed:
            raise ValueError(f"unexpected Lean axioms for {name}: {axioms}")
        printed.add(name)
    printed.update(re.findall(r"'Merlin\.Replay\.(\w+)' does not depend on any axioms", run.stdout))
    expected = set(re.findall(r"^#print axioms (\w+)$", path.read_text(), re.MULTILINE))
    if run.returncode or not printed or printed != expected:
        raise ValueError("Lean certificate failed:\n" + run.stdout[-3500:])
    path.with_suffix(".log").write_text(run.stdout)
    return {"status": "kernel_checked", "lean_mlir_revision": LEAN_MLIR_REVISION,
            "certificate_sha256": _sha(path), "scope": "projected region equations", "checked_definitions": sorted(printed)}


def write_certificate(report, directory, lean_project=None, lake="lake"):
    from merlin.testgen.eqsat_certificate import certificate

    proof = directory / "Certificate.lean"
    proof.write_text(certificate(report))
    if lean_project is None:
        return {"status": "emitted", "certificate_sha256": _sha(proof)}
    return _lean_check(proof, Path(lean_project), lake)


def generate(design, out, *, mapping=None, program=None, lean_project=None, lake="lake", rule=None, inputs=None):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError("eqsat requires a fresh output directory")
    mappings = design.software["mappings"]
    if mapping is None and len(mappings) == 1:
        mapping = next(iter(mappings))
    if mapping not in mappings:
        raise ValueError("select an existing mapping")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        directory = Path(tmp) / "result"
        directory.mkdir()
        program = Path(program) if program is not None else None
        bindings = design.software.get("readout_bindings", {}).get(mapping, {})
        exits = []
        for name in bindings:
            path = design.numerics["readouts"][name]
            fmt = design.numerics["formats"][path["output"]]
            if path["steps"] == SCALED and fmt == {"kind": "signed_integer", "bits": 8}:
                exits.append((name, *signed_bounds(fmt["bits"])))
        if rule not in {None, "readout", "tile-rows", "padded-dot"}:
            raise ValueError("unknown equality rule")
        use_readout = rule == "readout" or rule is None and exits and inputs is None
        if rule == "padded-dot":
            if program is None or inputs is not None:
                raise ValueError("padded-dot takes a source MLIR program")
            from merlin.compiler.global_opt.padded_dot import transform
            source_text = program.read_text()
            packed, regions = transform(design, source_text, mapping)
            (directory / "source.mlir").write_text(source_text)
            report = {"status": "matched" if regions else "no_matching_region", "regions": regions, "kind": rule}
            if regions:
                graph, graph_regions = transform(design, source_text, mapping, as_graph=True)
                if graph_regions != regions:
                    raise ValueError("inconsistent convolution e-graph projection")
                (directory / "egraph.mlir").write_text(graph)
                from merlin.compiler.interface import verify
                from merlin.compiler.interface.materialize import outline, stamp
                from merlin.compiler.placement import place
                placed = place(packed, [design])
                module = ir.parse(packed)
                function = ir.entry_function(module)
                outline(function, placed.regions, {})
                stamp(module, function.sym_name.data, placed.units)
                module.verify()
                report["interface"] = verify(module)
                (directory / "packed.mlir").write_text(packed)
                (directory / "interface.mlir").write_text(ir.print_generic(module))
        elif use_readout:
            if not exits or inputs is not None:
                raise ValueError("readout requires a scaled signed-byte exit and takes a scalar input")

            report = _readouts(design, mapping, exits, directory, program)
            if program is not None:
                shutil.copyfile(program, directory / "source.mlir")
        else:
            from merlin.testgen.tile_rows import tile_row_experiment
            report = tile_row_experiment(design, mapping, directory, program, inputs)
            report["kind"] = "row_pack"
        report.update({"design": design.name, "design_sha256": design.sha256, "mapping": mapping})
        source = directory / "source.mlir"
        if source.is_file():
            report["source_sha256"] = _sha(source)
        if report["status"] == "matched":
            report["proof"] = write_certificate(report, directory, lean_project, lake)
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        links = [f"[{p.name}]({p.name})" for p in sorted(directory.iterdir())
                 if p.suffix in {".mlir", ".lean", ".log", ".json"}]
        (directory / "README.md").write_text(
            f"# {design.name} equivalence experiment\n\nMapping `{mapping}`. "
            f"Result `{report['status']}`. Proof status `{report.get('proof', {}).get('status', 'no candidate')}`.\n\n"
            + "\n".join(f"- {link}" for link in links) + "\n")
        directory.rename(out)
    return report
