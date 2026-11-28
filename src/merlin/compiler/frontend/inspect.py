"""Inspect what Merlin's frontend received, validated and prepared, as plain files.

``inspect_bundle`` writes one directory per bundle (default ``out/frontend/<workload>/<format>``):

    REPORT.md                      everything below as tables, with links
    inspect.json                   machine-readable summary
    programs/<name>/
      00-received/model.mlir       the bundle's MLIR, as received
      00-received/census.json
      01-validated/arguments.json  each function argument bound to its stored tensor
      01-validated/findings.json   every rule finding, received and prepared
      02-prepared/model.mlir       after preparation, generic form
      02-prepared/census.json
      census-diff.json             op-count changes from received to prepared
      contractions.json            integer contraction shapes (m x n x k, batch first)
      snippets/<family>.mlir       first computing op of each family, prepared
      baseline/                    with a baseline: its census and the diff
      verify/numerical.json        with --verify: the independent numerical checks
      native/                      with --native: the program compiled for and run on the host CPU
      performance.json             wall time of capture (from bundle.json), each frontend stage,
                                   verification, and native compilation and execution

``out/frontend/INDEX.md`` lists every inspected bundle. Apart from ``performance.json``
and the Performance section of REPORT.md, inspecting the same bundle twice writes the
same bytes.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from merlin.compiler.frontend import interface_v01, ir, quant
from merlin.compiler.frontend.bundle import Bundle, open_bundle
from merlin.compiler.frontend.prepare import FrontendProgram, FrontendRefusal, prepare_program
from merlin.infra.artifacts import replace_directory, write_json

SNIPPET_LINES = 40
_SCAFFOLDING = {"arith.constant", "tensor.empty", "tensor.splat", "linalg.yield"}


def _snippet(op: Any, count: int) -> str:
    lines = ir.print_custom(op).splitlines()
    if len(lines) > SNIPPET_LINES:
        lines = lines[:SNIPPET_LINES] + [f"// ... {len(lines) - SNIPPET_LINES} more lines"]
    header = [f"// {ir.op_name(op)}: first of {count} in this group"]
    header += [f"// {k} = {v.data}" for k, v in op.attributes.items()
               if k in ("prov.family", "prov.aten", "prov.fqn", "prov.transform") and hasattr(v, "data")]
    sources = Counter(getattr(o.owner, "name", "argument") for o in op.operands)
    header.append("// operands from: " + ", ".join(f"{n} x{c}" if c > 1 else n for n, c in sources.items()))
    return "\n".join(header + lines) + "\n"


def snippets(module: Any) -> dict[str, str]:
    """First computing op of every ``prov.family``, plus contraction and quantize groups."""
    chosen: dict[str, Any] = {}
    counts: Counter[str] = Counter()

    def offer(group: str, op: Any) -> None:
        counts[group] += 1
        if group not in chosen or (chosen[group].name in _SCAFFOLDING and op.name not in _SCAFFOLDING):
            chosen[group] = op

    for op in module.walk():
        if "prov.family" in op.attributes:
            offer(op.attributes["prov.family"].data, op)
        if ir.integer_contraction(op):
            offer("integer_contraction", op)
        elif ir.float_contraction(op):
            offer("float_contraction", op)
        if quant.is_lowered_quantize(op):
            offer("lowered_quantize", op)
        if ir.op_name(op) == quant.QUANTIZE:
            offer("quant_ext", op)
    return {group: _snippet(op, counts[group]) for group, op in sorted(chosen.items())}


def census_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(set(before["op_counts"]) | set(after["op_counts"]))
    return {k: [before["op_counts"].get(k, 0), after["op_counts"].get(k, 0)]
            for k in keys if before["op_counts"].get(k, 0) != after["op_counts"].get(k, 0)}


def read_baseline(path: Path) -> tuple[dict[str, Any] | None, str]:
    """Census of a baseline ``.mlir``; custom-form text xDSL rejects goes through ``mlir-opt``."""
    text = path.read_text()
    try:
        return ir.census(ir.parse(text)), "parsed"
    except Exception as first:  # noqa: BLE001 - retried through upstream MLIR
        from merlin.infra.processes import run
        from merlin.infra.toolchains import ToolNotFound, resolve

        try:
            tool = resolve("mlir-opt")
        except ToolNotFound:
            return None, f"not parsed ({str(first)[:200]}); mlir-opt not found"
        generic = run([tool.path, "--allow-unregistered-dialect", "--mlir-print-op-generic", path],
                      check=False, timeout=1800)
        if generic.returncode != 0:
            return None, f"mlir-opt failed: {generic.output[-300:]}"
        return ir.census(ir.parse(generic.output)), f"parsed after mlir-opt --mlir-print-op-generic ({tool.version()})"


def _table(rows: list[tuple], header: tuple[str, ...]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def _write_program(root: Path, bundle: Bundle, program: FrontendProgram, *, snapshots: bool,
                   baseline: Path | None, interfaces: Path | None, verify: bool, native: bool) -> dict[str, Any]:
    directory = root / "programs" / program.name
    received, prepared = program.census["received"], program.census["prepared"]
    if snapshots:
        (directory / "00-received").mkdir(parents=True)
        (directory / "00-received" / "model.mlir").write_text(program.received_text)
        (directory / "02-prepared").mkdir(parents=True)
        (directory / "02-prepared" / "model.mlir").write_text(program.prepared_text)
    write_json(directory / "00-received" / "census.json", received)
    write_json(directory / "01-validated" / "arguments.json",
               [{"index": a.index, "name": a.name, "kind": a.kind, "dtype": a.tensor.dtype,
                 "shape": list(a.tensor.shape), "source": f"{a.tensor.file}:{a.tensor.key}"}
                for a in program.program.arguments])
    write_json(directory / "01-validated" / "findings.json",
               [{"rule": f.rule, "severity": f.severity, "stage": f.stage, "count": f.count,
                 "message": f.message, "example": f.example} for f in program.findings])
    write_json(directory / "02-prepared" / "census.json", prepared)
    write_json(directory / "census-diff.json", census_diff(received, prepared))
    write_json(directory / "contractions.json", prepared["integer_contraction_shapes"])
    texts = snippets(program.module)
    for group, text in texts.items():
        path = directory / "snippets" / f"{group}.mlir"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    entry: dict[str, Any] = {"census": {"received": received, "prepared": prepared},
                             "rewrites": program.rewrites, "snippets": sorted(texts),
                             "findings": [[f.rule, f.severity, f.stage, f.count] for f in program.findings],
                             "received_sha256": program.received_sha256,
                             "prepared_sha256": program.prepared_sha256,
                             "capture": program.program.record.get("quantization")}
    if baseline is not None:
        base, how = read_baseline(baseline)
        entry["baseline"] = {"path": str(baseline), "read": how,
                             "diff": census_diff(base, prepared) if base is not None else None,
                             "integer_contractions": [base["integer_contractions"], prepared["integer_contractions"]]
                             if base is not None else None}
        write_json(directory / "baseline" / "diff.json", entry["baseline"])
        if base is not None:
            write_json(directory / "baseline" / "census.json", base)
    if interfaces is not None:
        theirs, ours = interface_v01.contraction_shapes(interfaces), Counter(prepared["integer_contraction_shapes"])
        entry["interfaces"] = {"path": str(interfaces), "baseline_shapes": dict(sorted(theirs.items())),
                               "same_shape_set": set(theirs) == set(ours),
                               "only_baseline": sorted(set(theirs) - set(ours)),
                               "only_prepared": sorted(set(ours) - set(theirs))}
        write_json(directory / "baseline" / "interfaces.json", entry["interfaces"])
    performance = {"frontend_s": program.timing, "capture_s": (bundle.manifest.get("timing") or {}).get(program.name)}
    if verify:
        from merlin.verification.numerical import verify_program

        started = time.perf_counter()
        report = verify_program(bundle.path, program.name, program.received_text, program.prepared_text)
        performance["verification_s"] = round(time.perf_counter() - started, 3)
        write_json(directory / "verify" / "numerical.json", report)
        entry["verify"] = {"ok": report["ok"], "rewrite": report["rewrite"]["ok"],
                           "capture": [[r["ok"], r.get("cosine"), r.get("rel_l2")] for r in report["capture"]],
                           "anchored": None if "anchored" not in report else
                           {k: report["anchored"][k] for k in ("ok", "conversions", "mismatched_elements",
                                                                "max_tie_distance")},
                           "quality": [[r.get("cosine"), r.get("rel_l2")] for r in report.get("quality", [])]}
    if native:
        from merlin.verification.native import native_check

        report = native_check(bundle.path, program.name, program.prepared_text, directory / "native")
        write_json(directory / "verify" / "native.json", report)
        performance["native_compile_s"] = report["compile_s"]
        performance["native_execution_s"] = report["execution_s"]
        entry["native"] = {"ok": report["ok"],
                           "outputs": [[r["ok"], r.get("cosine"), r.get("rel_l2")] for r in report["outputs"]],
                           "anchored": None if "anchored" not in report else
                           {k: report["anchored"][k] for k in ("ok", "conversions", "mismatched_elements",
                                                                "max_tie_distance")}}
    write_json(directory / "performance.json", performance)
    return {**entry, "performance": performance}


def _write_refused(root: Path, program: Any, refusal: FrontendRefusal, *, snapshots: bool) -> dict[str, Any]:
    directory = root / "programs" / program.name
    text = program.mlir_path.read_text()
    received = ir.census(ir.parse(text))
    if snapshots:
        (directory / "00-received").mkdir(parents=True)
        (directory / "00-received" / "model.mlir").write_text(text)
    write_json(directory / "00-received" / "census.json", received)
    write_json(directory / "01-validated" / "findings.json",
               [{"rule": f.rule, "severity": f.severity, "stage": f.stage, "count": f.count,
                 "message": f.message, "example": f.example} for f in refusal.findings])
    return {"refused": str(refusal), "census": {"received": received},
            "findings": [[f.rule, f.severity, f.stage, f.count] for f in refusal.findings]}


def _report(bundle: Bundle, programs: dict[str, Any], session: list[dict[str, Any]] | None) -> str:
    m = bundle.manifest
    out = [f"# {bundle.workload} ({bundle.format})", "",
           f"Bundle `{bundle.path}` (`{m['schema']}`, m2m {m['m2m']['version']} `{m['m2m'].get('git_commit')}`), "
           f"seed {m['workload']['seed']}, params `{json.dumps(m['workload']['params'], sort_keys=True)}`.", ""]
    if bundle.bindings:
        checked = {(json.dumps(r["from"], sort_keys=True), json.dumps(r["to"], sort_keys=True)): r["ok"]
                   for r in session or []}
        out += ["## Session", "", "Programs run in order; bindings pass results between them.", "",
                _table([(f"{b['from']['program']} result {b['from']['result']}",
                         f"{b['to']['program']} input {b['to']['input']}",
                         checked.get((json.dumps(b["from"], sort_keys=True), json.dumps(b["to"], sort_keys=True)),
                                     "not checked"))
                        for b in bundle.bindings], ("from", "to", "recorded values agree")), ""]
    for name, entry in programs.items():
        if "refused" in entry:
            out += [f"## Program `{name}`", "", f"**Refused:** {entry['refused']}", "",
                    _table([tuple(f) for f in entry["findings"]], ("rule", "severity", "stage", "count")), "",
                    f"Findings with first offending ops: `programs/{name}/01-validated/findings.json`.", ""]
            continue
        r, p = entry["census"]["received"], entry["census"]["prepared"]
        errors = [f for f in entry["findings"] if f[1] == "E"]
        out += [f"## Program `{name}`", "", "### Source checks", "",
                f"Admitted and prepared: {'yes' if not errors else 'no'}; rewrites {entry['rewrites']}; "
                f"{p['integer_contractions']} integer and {p['float_contractions']} float contractions; "
                f"func.call ops {p['func_calls']}; provenance on {p['prov_coverage']:.0%} of top-level ops.", "",
                _table([(f[0], f[1], f[2], f[3]) for f in entry["findings"]] or [("-", "-", "-", 0)],
                       ("rule", "severity", "stage", "count")), "",
                "Dialects (received -> prepared):", "",
                _table([(d, r["dialects"].get(d, 0), p["dialects"].get(d, 0))
                        for d in sorted(set(r["dialects"]) | set(p["dialects"]))], ("dialect", "received", "prepared")),
                "", "Element types (prepared):", "", _table(list(p["element_types"].items()), ("type", "results")), "",
                "Changed op counts (received -> prepared):", "",
                _table([(k, a, b) for k, (a, b) in census_diff(r, p).items()] or [("-", 0, 0)],
                       ("op", "received", "prepared")), "",
                "Integer contraction shapes (prepared):", "",
                _table(list(p["integer_contraction_shapes"].items()) or [("-", 0)], ("m x n x k", "count")), "",
                "Snippets: " + ", ".join(f"[{s}](programs/{name}/snippets/{s}.mlir)" for s in entry["snippets"]), ""]
        if "baseline" in entry:
            b = entry["baseline"]
            out += ["### Baseline", "", f"`{b['path']}` ({b['read']})", ""]
            if b["diff"] is not None:
                out += [f"Integer contractions baseline -> prepared: {b['integer_contractions']}.", "",
                        _table([(k, a, c, c - a) for k, (a, c) in b["diff"].items()] or [("-", 0, 0, 0)],
                               ("op", "baseline", "prepared", "delta")), ""]
        if "interfaces" in entry:
            i = entry["interfaces"]
            out += [f"Interface contraction shapes in `{i['path']}`: same set {i['same_shape_set']}; "
                    f"only baseline {i['only_baseline']}; only prepared {i['only_prepared']}.", ""]
        out += ["### Numerical execution", ""]
        if "verify" in entry:
            v = entry["verify"]
            out += [f"- independent check passed: {v['ok']}", f"- rewrite bit-exact: {v['rewrite']}",
                    f"- capture goldens (ok, cosine, rel_l2): {v['capture']}"]
            if v["anchored"]:
                out += [f"- anchored to captured quantize values: {v['anchored']}"]
            if v["quality"]:
                out += [f"- int8 vs fp32 reference (cosine, rel_l2), reported only: {v['quality']}"]
            out += [""]
        else:
            out += ["Numpy reference: not run (use --verify).", ""]
        if "native" in entry:
            n = entry["native"]
            out += [f"- native execution on the host CPU (upstream MLIR/LLVM) passed: {n['ok']}",
                    f"- native outputs vs capture goldens (ok, cosine, rel_l2): {n['outputs']}"]
            if n["anchored"]:
                out += [f"- native, anchored to captured quantize values: {n['anchored']}"]
            out += [""]
        perf = entry["performance"]
        rows = [(f"capture: {k}", v) for k, v in (perf.get("capture_s") or {}).items()]
        rows += [(f"frontend: {k}", v) for k, v in perf["frontend_s"].items()]
        if "verification_s" in perf:
            rows.append(("verification", perf["verification_s"]))
        if "native_execution_s" in perf:
            rows.append(("native: compile for the host CPU", perf["native_compile_s"]))
            rows.append((f"native: execute on the host CPU (median of {perf['native_execution_s']['runs']})",
                         perf["native_execution_s"]["median"]))
        out += ["### Performance", "", "Wall time in seconds on this machine.", "",
                _table(rows, ("stage", "seconds")), ""]
    return "\n".join(out)


def _index(root: Path) -> None:
    rows = []
    for path in sorted(root.glob("*/*/inspect.json")):
        summary = json.loads(path.read_text())
        for name, entry in summary["programs"].items():
            verify = entry.get("verify", {}).get("ok", "not run")
            if "native" in entry:
                verify = f"{verify}, native {entry['native']['ok']}"
            prepared = entry["census"].get("prepared")
            label = path.parent.relative_to(root)
            rows.append((f"[{label}]({label}/REPORT.md)",
                         name, "refused" if "refused" in entry else "prepared",
                         prepared["integer_contractions"] if prepared else "-", verify))
    (root / "INDEX.md").write_text("# Frontend inspections\n\n" + _table(
        rows, ("bundle", "program", "frontend", "integer contractions", "numerics")) + "\n")


def inspect_bundle(bundle_path: str | Path, *, out: str | Path | None = None,
                   baselines: dict[str, Path] | None = None, interfaces: dict[str, Path] | None = None,
                   verify: bool = False, native: bool = False, snapshots: bool = True) -> Path:
    """Write the inspection directory of one bundle; returns it."""
    bundle = open_bundle(bundle_path)
    root = Path(out) if out is not None else Path("out") / "frontend" / bundle.workload / bundle.format
    baselines, interfaces = baselines or {}, interfaces or {}
    unknown = (set(baselines) | set(interfaces)) - {p.name for p in bundle.programs}
    if unknown:
        raise ValueError(f"baselines name programs the bundle does not have: {sorted(unknown)}")
    with replace_directory(root) as staging:
        programs = {}
        for program in bundle.programs:
            try:
                prepared = prepare_program(program, bundle.format)
            except FrontendRefusal as refusal:
                programs[program.name] = _write_refused(staging, program, refusal, snapshots=snapshots)
                continue
            programs[program.name] = _write_program(staging, bundle, prepared, snapshots=snapshots,
                                                    baseline=baselines.get(program.name),
                                                    interfaces=interfaces.get(program.name), verify=verify,
                                                    native=native)
        session = None
        if verify and bundle.bindings:
            from merlin.verification.numerical import binding_consistency

            session = binding_consistency(bundle.path)
        write_json(staging / "inspect.json", {"schema": "merlin.frontend-inspect.v1", "bundle": str(bundle.path),
                                              "workload": bundle.workload, "format": bundle.format,
                                              "bindings": bundle.bindings, "session": session,
                                              "programs": {name: {k: v for k, v in entry.items() if k != "performance"}
                                                           for name, entry in programs.items()}})
        (staging / "REPORT.md").write_text(_report(bundle, programs, session) + "\n")
    _index(root.parent.parent)
    return root


__all__ = ["census_diff", "inspect_bundle", "read_baseline", "snippets"]
