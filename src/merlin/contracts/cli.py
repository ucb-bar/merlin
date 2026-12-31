"""Inspect a shared design or construct one bounded-exact matrix test."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from .io import load_design


def register(subparsers):
    from merlin.testgen.workload import (
        contraction_case,
        corpus,
        functional_gate,
        study_panel,
        study_quantization,
        study_readiness,
    )

    system = subparsers.add_parser("system", help="inspect system profiles and check optional compiler roots")
    system.add_argument("spec", type=Path)
    system.add_argument("--profile")
    system.add_argument("--qualify", action="store_true", help="replay declared component equations on CPU")
    system.add_argument("--gateway-packets", type=Path, help="screen decoded [header, payload, ...] JSON arrays")
    system.add_argument("--gateway-order", type=Path, help="check row reuse in one launch of --gateway-packets")
    system.add_argument("--gateway-writes", type=Path, help="check posted row times against --gateway-packets")
    system.add_argument("--warp-elf", type=Path, help="replay a linked warp entry with --warp-call")
    system.add_argument("--warp-call", type=Path, help="JSON register, memory and entry state for --warp-elf")
    system.add_argument("--handoff-mlir", type=Path, help="check collective handoffs across control flow in profiled MLIR")
    system.add_argument("--oot", action="append", default=[], metavar="TARGET=PATH")
    system.add_argument("--out", type=Path)
    system.set_defaults(func=_checked(_system))
    references = subparsers.add_parser("import-numerics", help="check and cache pinned unary data by digest")
    references.add_argument("spec", type=Path)
    references.add_argument("directory", type=Path)
    references.add_argument("--bundle", type=Path, help="write portable compressed tables here instead of the cache")
    references.set_defaults(func=_checked(_import_numerics))
    lint = subparsers.add_parser("lint", help="check the structure of an authored design without executing it")
    lint.add_argument("spec", type=Path)
    lint.add_argument("--all", action="store_true", help="check every */spec package under the given directory")
    lint.add_argument("--python", action="store_true", help="also run Ruff and mypy (requires merlin[spec])")
    lint.add_argument("--effects", action="store_true", help="load a trusted bundled design and check controller and DMA equations")
    lint.set_defaults(func=_checked(_lint))
    lift = subparsers.add_parser("lift", help="draft storage or dimension declarations from hardware inputs")
    lift.add_argument("source", type=Path, help="CIRCT facts JSON or a JSON/TOML hardware profile")
    lift.add_argument("fields", nargs="*", metavar="name=source", help="storage fact ID or dotted profile key")
    lift.add_argument("--check", type=Path, metavar="SPEC", help="compare with a trusted bundled design")
    lift.set_defaults(func=_checked(_lift))
    editor = subparsers.add_parser("editor", help="export field completions and a design workspace")
    editor.add_argument("spec", type=Path)
    editor.add_argument("output", type=Path)
    editor.set_defaults(func=_checked(_editor))
    modules = subparsers.add_parser("module-tests", help="capture and qualify PyTorch module workloads")
    modules.add_argument("spec", type=Path)
    modules.add_argument("--out", required=True, type=Path)
    modules.add_argument("--modules", action="append", default=[], type=Path, help="trusted Python module library")
    modules.add_argument("--module", action="append", help="registered module to run (repeatable)")
    modules.add_argument("--mapping", help="choose the product supplying the source formats and sizes")
    modules.add_argument("--seed", type=int, default=0)
    modules.add_argument("--sweep", action="store_true", help="include tile boundary sweeps")
    modules.add_argument("--tolerance", type=float, default=0.0, help="relative floating tolerance, default exact")
    modules.add_argument("--require-dispatch", action="store_true", help="fail any program without checked placement")
    modules.add_argument("--compiler", type=Path, help="check a placed-input compiler manifest")
    modules.set_defaults(func=_checked(_module_tests))
    corpus.configure(subparsers.add_parser("corpus", help="prepare a declared PyTorch test corpus"))
    panel = subparsers.add_parser("study-panel", help="derive application and hardware boundary test cases")
    study_panel.configure(panel)
    panel.set_defaults(func=_checked(study_panel.run))
    readiness = subparsers.add_parser("study-readiness", help="audit generated dialect, application and test evidence")
    study_readiness.configure(readiness)
    readiness.set_defaults(func=_checked(study_readiness.run))
    numerics = subparsers.add_parser("study-quantization", help="materialize a study panel's frontend numerical probes")
    study_quantization.configure(numerics)
    numerics.set_defaults(func=_checked(study_quantization.run))
    gate = subparsers.add_parser("functional-gate", help="select and replay per-change functional witnesses")
    functional_gate.configure(gate)
    gate.set_defaults(func=_checked(functional_gate.run))
    performance = subparsers.add_parser("performance-gate", help="select measured cases for a faster tuning gate")
    performance.add_argument("--panel", required=True, type=Path)
    performance.add_argument("--schedule-results", required=True, type=Path)
    performance.add_argument("--engine", required=True)
    performance.add_argument("--baseline", required=True)
    performance.add_argument("--confirm-engine", action="append", default=[])
    performance.add_argument("--holdout-panel", type=Path)
    performance.add_argument("--holdout-results", type=Path)
    performance.add_argument("--out", required=True, type=Path)
    performance.set_defaults(func=_checked(_performance_gate))
    contraction_case.configure(subparsers.add_parser(
        "contraction-case", help="capture and verify shared-weight panels from an application"))
    dispatch = subparsers.add_parser("dispatch", help="enumerate dispatch partitions, boundaries and host operations")
    dispatch.add_argument("spec", type=Path)
    dispatch.add_argument("bundles", nargs="+", type=Path)
    dispatch.add_argument("--execution", type=Path, action="append", default=[], help="execution record written by the grader")
    dispatch.add_argument("--limit", type=int, default=256)
    dispatch.add_argument("--out", required=True, type=Path)
    dispatch.set_defaults(func=_checked(_dispatch))
    dataflow = subparsers.add_parser("quant-dataflow", help="infer candidate inter-layer quantization from an exported workload")
    dataflow.add_argument("spec", type=Path)
    dataflow.add_argument("--mapping", required=True)
    dataflow.add_argument("--workload", required=True)
    dataflow.add_argument("--set", action="append", default=[])
    dataflow.add_argument("--calibration-count", type=int)
    dataflow.add_argument("--compare", type=Path, help="compare with a historical recipe after generation")
    dataflow.add_argument("--capture-record", type=Path, help="compare archived single-phase PT2E counts for --compare")
    dataflow.set_defaults(func=_checked(_quant_dataflow))
    formats = subparsers.add_parser("quant-formats", help="infer numerical formats and admissible logical quantization grids")
    formats.add_argument("spec", type=Path)
    formats.set_defaults(func=_checked(_quant_formats))
    search = subparsers.add_parser("quant-search", help="capture and check design-derived TorchAO observer profiles")
    search.add_argument("spec", type=Path)
    search.add_argument("--workload", required=True, help="app.py workload ID or local model2MLIR workload")
    search.add_argument("--mapping", required=True)
    search.add_argument("--format", help="inferred grid such as W4A8, or all (default: full port width)")
    search.add_argument("--calibration-count", type=int)
    search.add_argument("--set", action="append", default=[])
    search.add_argument("--oot", type=Path, help="check the OOT compiler's quantization schemes")
    search.add_argument("--limit", type=int, default=256)
    search.add_argument("--out", required=True, type=Path)
    search.set_defaults(func=_checked(_quant_search))
    eqsat = subparsers.add_parser("eqsat", help="derive and check equivalent readout or tile programs")
    eqsat.add_argument("spec", type=Path)
    eqsat.add_argument("--mapping", help="select a mapping when the design declares more than one")
    eqsat.add_argument("--rule", choices=("readout", "tile-rows", "padded-dot"), help="choose a rule explicitly")
    eqsat.add_argument("--inputs", type=Path, help="row inputs: argN.bin for a supplied program, or a0.bin, a1.bin, weight.bin for the generated example")
    eqsat.add_argument("--program", type=Path, help="analyze a concrete tensor program in the supported domain")
    eqsat.add_argument("--out", required=True, type=Path)
    eqsat.add_argument("--lean-project", type=Path, help="checkout of opencompl/lean-mlir for kernel replay")
    eqsat.add_argument("--lake", default="lake", help="Lake executable for the project's pinned Lean toolchain")
    eqsat.set_defaults(func=_checked(_eqsat))
    match = subparsers.add_parser("match", help="match a trusted torch.export program to mathematical capabilities")
    match.add_argument("spec", type=Path)
    match.add_argument("program", type=Path, help="trusted torch.export .pt2 artifact")
    match.add_argument("--out", type=Path, required=True)
    match.add_argument("--egraph", type=Path, help="save the verified xDSL equivalence graph as MLIR")
    match.add_argument("--nodes", type=int, default=2048)
    match.add_argument("--iterations", type=int, default=12)
    match.add_argument("--checks", type=int, default=16384)
    match.add_argument("--milliseconds", type=int, default=1000)
    match.set_defaults(func=_checked(_match))
    replay = subparsers.add_parser("qualify-dispatch", help="recheck a dispatch measurement: its compiled programs and counter readings")
    replay.add_argument("spec", type=Path)
    replay.add_argument("measurement", type=Path)
    replay.add_argument("--out", type=Path, required=True)
    replay.set_defaults(func=_checked(_qualify_dispatch))

    support = subparsers.add_parser("support", help="derive PyTorch test obligations and search binary ATen schemas")
    support.add_argument("spec", type=Path)
    support.add_argument("--out", required=True, type=Path)
    support.add_argument("--bundle", action="append", type=Path, default=[], help="also analyze this captured workload")
    support.add_argument("--seed", type=int, help="draw random calls of the matched overloads instead, for a final grade")
    support.add_argument("--repository", type=Path, help="apply this compiler’s admission rules to family probes")
    support.set_defaults(func=_checked(_support))
    core = subparsers.add_parser("core", help="write a program for each core ATen overload, with PyTorch's result")
    core.add_argument("--out", required=True, type=Path)
    core.add_argument("--overload", action="append", default=[], metavar="ATEN.NAME.OVERLOAD",
                      help="add an overload that PyTorch does not tag core")
    core.add_argument("--only", action="append", default=[], metavar="ATEN.NAME.OVERLOAD",
                      help="write only this overload of the roster")
    core.add_argument("--jobs", type=int, help="worker processes (default: the CPUs that Merlin may use)")
    core.set_defaults(func=_checked(_core))
    study = subparsers.add_parser("capture", help="capture and analyze the workload selected in app.py")
    study.add_argument("spec", type=Path)
    study.add_argument("--workload", required=True)
    study.add_argument("--mapping", required=True)
    study.add_argument("--m2m-python", required=True, type=Path)
    study.add_argument("--format", help="logical grid from quant-formats (default: full port width)")
    study.add_argument("--oot", type=Path, help="require the selected OOT to admit this numerical policy")
    study.add_argument("--observer", help="activation observer for PT2E calibration")
    study.add_argument("--calibration-count", type=int, help="override the workload calibration sample count")
    study.add_argument("--set", action="append", default=[])
    study.add_argument("--out", required=True, type=Path)
    study.set_defaults(func=_checked(_capture))
    coverage = subparsers.add_parser("coverage", help="join a pinned ATen inventory to prepared dispatch regions")
    coverage.add_argument("spec", type=Path)
    coverage.add_argument("inventory", type=Path)
    coverage.add_argument("bundles", nargs="+", type=Path)
    coverage.add_argument("--execution", type=Path, action="append", default=[], help="execution record written by the grader")
    coverage.set_defaults(func=_checked(_coverage))
    regress = subparsers.add_parser("regress", help="score pinned complete-session outputs")
    regress.add_argument("spec", type=Path)
    regress.add_argument("--workload", required=True)
    regress.add_argument("--selection", required=True, type=Path)
    regress.set_defaults(func=_checked(_regress))
    profile = subparsers.add_parser("family-profile", help="count eligible test-family geometries in app.py workload captures")
    profile.add_argument("spec", type=Path)
    profile.add_argument("--bundle", type=Path, action="append", required=True)
    profile.add_argument("--out", type=Path, required=True)
    profile.set_defaults(func=_checked(_family_profile))
    capsules = subparsers.add_parser("capsules", help="derive runnable tests and proof artifacts in an OOT repository")
    capsules.add_argument("spec", type=Path)
    capsules.add_argument("--oot", type=Path, required=True)
    capsules.add_argument("--calibrated-format", nargs=2, action="append", default=[], metavar=("MAPPING", "GRID"),
                          help="use this mapping's inferred logical grid in calibrated PyTorch capsules")
    capsules.add_argument("--program", action="append", default=[], type=Path)
    capsules.add_argument("--bundle", action="append", default=[], type=Path)
    capsules.add_argument("--section-bundle", action="append", default=[], type=Path,
                          help="draw PyTorch test sections from a bundle bound by app.py")
    capsules.add_argument("--lean-project", type=Path)
    capsules.add_argument("--lake", default="lake")
    capsules.add_argument("--z3", help="Z3 executable for the IEEE floating step counterexample query")
    capsules.set_defaults(func=_checked(_capsules))
    candidates = subparsers.add_parser("candidates", help="enumerate guarded dispatch regions in prepared MLIR")
    candidates.add_argument("spec", type=Path)
    candidates.add_argument("program", type=Path)
    candidates.add_argument("--limit", type=int, default=256)
    candidates.add_argument("--proof-out", type=Path, help="write the graphs, instantiated Lean proofs and candidate index")
    candidates.add_argument("--lean-project", type=Path, help="kernel-check the emitted certificates")
    candidates.add_argument("--lake", default="lake")
    candidates.set_defaults(func=_checked(_candidates))
    prefix = subparsers.add_parser("prove-prefix", help="check reuse of a signed dot proof for smaller K")
    prefix.add_argument("spec", type=Path)
    prefix.add_argument("--mapping", required=True)
    prefix.add_argument("--smaller-k", required=True, type=int)
    prefix.add_argument("--larger-k", required=True, type=int)
    prefix.add_argument("--out", required=True, type=Path)
    prefix.add_argument("--lean-project", required=True, type=Path)
    prefix.add_argument("--lake", default="lake")
    prefix.set_defaults(func=_checked(_prove_prefix))
    recipe = subparsers.add_parser("recipe", help="derive a quantizer from the selected arithmetic and readout")
    recipe.add_argument("spec", type=Path)
    recipe.add_argument("--mapping", required=True)
    recipe.add_argument("--calibration-count", type=int)
    recipe.add_argument("--workload")
    recipe.add_argument("--oot", type=Path, help="request the selected backend's admitted recipe")
    section = subparsers.add_parser("quant-section", help="capture a PyTorch section using the selected OOT quantizer")
    section.add_argument("spec", type=Path)
    section.add_argument("--oot", type=Path, required=True)
    section.add_argument("--mapping", required=True)
    section.add_argument("--inputs", type=Path, required=True, help="NPZ with logical lhs and rhs arrays")
    section.add_argument("--full-reduction", action="store_true")
    section.add_argument("--out", type=Path, required=True)
    section.set_defaults(func=_checked(_quant_section))
    recipe.add_argument("--format", help="logical grid from quant-formats (default: full port width)")
    recipe.set_defaults(func=_checked(_recipe))
    workload = subparsers.add_parser("workload", help="generate a runnable model2MLIR workload")
    workload.add_argument("spec", type=Path)
    workload.add_argument("--case", required=True)
    workload.add_argument("--out", required=True, type=Path)
    kind = workload.add_mutually_exclusive_group()
    kind.add_argument("--linear", action="store_true", help="generate a floating linear layer for TorchAO calibration")
    kind.add_argument("--batched", action="store_true", help="exercise widened batched products")
    kind.add_argument("--scaled", action="store_true", help="exercise bias, ReLU and a scaled store")
    workload.set_defaults(func=_checked(_workload))
    machine = subparsers.add_parser("machine", help="generate TableGen and xDSL machine dialects and fixtures")
    machine.add_argument("spec", type=Path)
    machine.add_argument("--out", type=Path, required=True)
    machine.set_defaults(func=_checked(_machine))
    inspect = subparsers.add_parser("inspect", help="validate and summarize the design views and configuration")
    inspect.add_argument("spec", type=Path)
    inspect.add_argument("--facts", type=Path,
                         help="`merlin circt` output directory or facts.json: add the schedule machine checked against it")
    inspect.add_argument("--commands", type=Path,
                         help="merlin cca target description binding RTL commands to instructions "
                              "(default: the command binding in the spec)")
    inspect.add_argument("--architecture", action="store_true",
                         help="show command roles, state consumers, sequencer resets and analysis limits")
    inspect.add_argument("--control", action="store_true",
                         help="include controller state, issue effects and compiler emission policy")
    inspect.add_argument("--check-tables", action="store_true", help="verify every pinned unary table in the local cache")
    inspect.set_defaults(func=_checked(_inspect))
    generate = subparsers.add_parser("generate", help="construct one bounded-exact integer matrix test")
    generate.add_argument("spec", type=Path)
    generate.add_argument("--case", required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.set_defaults(func=_checked(_generate))
    export = subparsers.add_parser("export", help="write a portable design snapshot")
    export.add_argument("spec", type=Path)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--profile", type=Path, help="select a variant that the bundled design declares")
    export.set_defaults(func=_checked(_export))


def _checked(callback):
    def call(args):
        try:
            return callback(args) or 0
        except (OSError, ValueError, NotImplementedError) as error:
            print(f"design: {error}", file=sys.stderr)
            return 2
    return call


def _module_tests(args):
    from merlin.testgen.modules.suite import run_modules

    report = run_modules(_generation_design(args), args.out, names=args.module, mapping=args.mapping,
                         seed=args.seed, sweep=args.sweep, files=args.modules, compiler=args.compiler,
                         tolerance=args.tolerance)
    rows = report["modules"]
    if absent := [name for name, row in report["operations"].items() if row["status"] != "placed"]:
        print(f"design: no module placed {', '.join(absent)}", file=sys.stderr)
    print(json.dumps(rows, indent=2))
    required = "checked_with_dispatch" if args.require_dispatch else "checked"
    return int(any("refusal" in r or r["programs"] != r[required] for r in rows.values()))


def _prove_prefix(args):
    from merlin.common.digest import write_pretty_json
    from merlin.compiler.discovery.dispatch_proof import prefix_certificate
    from merlin.testgen.capsules.proofs import ProofStore

    design = load_design(args.spec)
    if args.mapping not in design.software["mappings"]:
        raise ValueError(f"unknown mapping {args.mapping!r}")
    proof = prefix_certificate(design, args.mapping, smaller_k=args.smaller_k, larger_k=args.larger_k)
    args.out.mkdir(parents=True, exist_ok=False)
    store = ProofStore(args.out, args.lean_project, args.lake)
    digest = store.add(proof)
    write_pretty_json(args.out / "prefix-proof.json", {
        "schema": "merlin.signed_prefix_proof.v1", "design_sha256": design.sha256, "mapping": args.mapping,
        "smaller_k": args.smaller_k, "larger_k": args.larger_k, "property": "signed_reduction_no_wrap",
        "proof": store.records[digest],
    })


def _performance_gate(args):
    from merlin.common.digest import write_pretty_json
    from merlin.testgen.workload.study_performance import performance_gate

    def read(path):
        return json.loads(path.read_text())

    holdout = None
    if args.holdout_panel or args.holdout_results:
        if not (args.holdout_panel and args.holdout_results):
            raise ValueError("held-out evaluation needs both --holdout-panel and --holdout-results")
        holdout = {"panel": read(args.holdout_panel), "receipt": read(args.holdout_results)}
    gate = performance_gate(read(args.panel), read(args.schedule_results), engine=args.engine,
                            baseline=args.baseline, confirmations=tuple(args.confirm_engine), holdout=holdout)
    write_pretty_json(args.out, gate, mkdir=True)


def _dispatch(args):
    from merlin.testgen.support.dispatch import write_dispatch

    write_dispatch(load_design(args.spec), args.bundles, args.execution, args.limit, args.out)
    print(args.out / "README.md")


def _quant_dataflow(args):
    from merlin.common.digest import sha256_bytes
    from merlin.testgen.quantization.dataflow import (
        compare_realization,
        compare_reference,
        infer_policy,
    )

    if args.capture_record and not args.compare:
        raise ValueError("--capture-record requires the corresponding --compare recipe")

    result = infer_policy(load_design(args.spec), args.mapping, args.workload, args.set,
                          calibration_count=args.calibration_count)
    if args.compare:
        raw = args.compare.read_bytes()
        reference = json.loads(raw)
        result["comparison"] = compare_reference(result, reference)
        result["comparison"]["reference_file_sha256"] = sha256_bytes(raw)
    if args.capture_record:
        raw = args.capture_record.read_bytes()
        result["realization"] = compare_realization(result, reference, json.loads(raw))
        result["realization"]["capture_record_sha256"] = sha256_bytes(raw)
    print(json.dumps(result, indent=2))
    return int(bool(args.compare and not result["comparison"]["all_checked_fields_agree"]
                    or args.capture_record and not result["realization"]["counts_and_shapes_agree"]))


def _quant_formats(args):
    from .numerics.formats import quant_formats

    print(json.dumps(quant_formats(load_design(args.spec)), indent=2))


def _quant_search(args):
    from merlin.testgen.quantization.search import compare_profiles

    try:
        result = compare_profiles(load_design(args.spec), args.workload, args.mapping, args.calibration_count,
                                  args.set, args.oot, args.limit, args.out, quant_format=args.format)
    except ModuleNotFoundError as error:
        if error.name not in ("torch", "torchao", "m2m"):
            raise
        raise ValueError("quant-search requires the model2MLIR/TorchAO capture environment") from error
    print(args.out / "README.md")
    return 0 if all(v["host_verification_ok"] for v in result["variants"]) else 1


def _eqsat(args):
    from merlin.testgen.eqsat import generate

    generate(load_design(args.spec), args.out, mapping=args.mapping, program=args.program,
             lean_project=args.lean_project, lake=args.lake, rule=args.rule, inputs=args.inputs)
    print(args.out / "README.md")


def _qualify_dispatch(args):
    import json

    from merlin.oot.grading.dispatch_replay import replay

    report = replay(args.measurement, load_design(args.spec))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["counts"])
    return int("refused" in report["counts"])


def _match(args):
    import torch

    from merlin.common.digest import sha256_file, write_pretty_json
    from merlin.compiler.semantic.saturation import Budget
    from merlin.testgen.support.matching import analyze

    budget = Budget(args.nodes, args.iterations, args.checks, args.milliseconds)
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("select a new output file")
    if args.egraph and (args.egraph.resolve() == args.out.resolve() or args.egraph.exists() or args.egraph.is_symlink()):
        raise FileExistsError("select a separate new MLIR file")
    report = analyze(torch.export.load(args.program), load_design(args.spec), budget=budget,
                     include_graph=args.egraph is not None)
    if args.egraph and (text := report.pop("egraph_mlir", None)):
        args.egraph.parent.mkdir(parents=True, exist_ok=True)
        with args.egraph.open("x") as stream:
            stream.write(text)
        report["egraph_sha256"] = sha256_file(args.egraph)
    report["program_sha256"] = sha256_file(args.program)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_pretty_json(args.out, report)
    print(f"{len(report['matches'])} indexed matches, {len(report['fusion_candidates'])} possible handoffs")
    if result := report.get("extraction"):
        print(f"{result['covers']} serial covers, {len(result['frontier'])} Pareto alternatives")
        if not result["complete"]:
            print(f"extraction stopped at {result['limit']}")
            return 1
    return int(not report["complete"])


@contextmanager
def _frontend(command):
    try:
        yield
    except ModuleNotFoundError as error:
        if error.name not in ("torch", "m2m"):
            raise
        raise ValueError(f"run {command} in the model2MLIR/PyTorch capture environment with Merlin installed") from error


def _support(args):
    from merlin.testgen.support import generate_support
    with _frontend("support"):
        report = generate_support(load_design(args.spec), args.out, args.bundle, seed=args.seed, repository=args.repository)
    return int(_wrong_values(report)) or _summary(args, report)


def _wrong_values(report):
    """Print the operations that differ from PyTorch, and say whether a kept case or Merlin's reading of a call does.

    A program that model2MLIR imports with other values gives no case, so it is printed and fails nothing.
    """
    different = {}
    for row in report.get("different_results", []):
        different.setdefault((row["kind"], row["call"].partition("(")[0]), []).append(row)
    for (kind, _), rows in different.items():
        source = "Merlin's region" if kind == "reference_numerical_mismatch" else "model2MLIR's program"
        print(f"{source} differs from PyTorch in {len(rows)} call(s), first {rows[0]['call']} in {rows[0]['computed_in']}")
    cases = [case for case in report["cases"] if case["status"].endswith("numerical_mismatch")]
    for case in cases:
        print(f"{case.get('call') or case['overload']}: {case['status']}")
    return bool(cases) or any(kind == "reference_numerical_mismatch" for kind, _ in different)


def _summary(args, report):
    refused = {case["directory"] for case in report["cases"] if case.get("frontend_refusal")}
    note = f"{len(refused)} programs refused by the frontend"
    if args.seed is not None:
        checked = sum(case["status"] == "checked" and not case.get("frontend_refusal") for case in report["cases"])
        if undrawn := sorted({*report["matched_overloads"]} - {case["overload"] for case in report["cases"]}):
            print("no legal draw for " + ", ".join(undrawn))
        print(f"{args.out / 'support.json'}: {checked}/{len(report['cases'])} drawn calls checked, {note}")
        return 0 if report["cases"] and checked == len(report["cases"]) else 1
    obligations = [o for m in report["mappings"] for o in m["obligations"]]
    satisfied = sum(o["status"] == "satisfied" for o in obligations)
    count = f"{satisfied}/{len(obligations)}" if obligations else "no applicable"
    print(f"{args.out / 'support.json'}: {count} obligations satisfied, {note}")
    direct = report.get("fused_equations", []) + report.get("stateful_equations", [])
    for row in direct:
        print(f"Direct equation {row['mapping']}: {row['status']}")
    floating = [m["virtual_tile"] for m in report["mappings"] if "virtual_tile" in m]
    if floating:
        print(f"{floating.count('sampled')}/{len(floating)} sampled virtual tiles matched independent CPU arithmetic")
        sources = [r for r in report["cases"] if r.get("source") == "mixed_product"]
        checks = sum(r["status"] == "checked" for r in sources)
        differences = sum(r.get("tile_comparison", {}).get("verdict") == "counterexample" for r in sources)
        print(f"{checks}/{len(sources)} floating source products checked, {differences} rounding counterexamples")
        patches = [r for r in report["cases"] if r.get("source") == "mixed_window"]
        matched = sum(r["status"] == "checked" for r in patches)
        print(f"{matched}/{len(patches)} floating convolution layouts checked on CPU and MLIR")
    windows = [row for row in report["cases"] if "window" in row]
    if windows:
        exact = sum(bool(row.get("eager_exact")) for row in windows)
        placed = sum(bool(row.get("window_dispatches")) for row in windows)
        if planes := [r["signed_planes"] for r in windows if "signed_planes" in r]:
            print(f"{len(planes)} spatial references matched {sum(p['tiles'] for p in planes)} signed digit tiles "
                  "with host recombination")
        print(f"{len(windows)} signed window probes, {exact} exact eager checks, {placed} checked placements")
    indexed = [r for r in report["cases"] if r.get("source") == "indexed"]
    checked = sum(r["status"] == "checked" for r in indexed)
    if indexed:
        print(f"{checked}/{len(indexed)} indexed CPU and MLIR checks, device execution unverified")
    products_ok = satisfied == len(obligations) and all(m["status"] == "probed" for m in report["mappings"])
    if not products_ok and floating:
        print("Mapping coverage remains incomplete. See support.json for source and tile evidence.")
    direct_ok = all(row["status"] in {"checked_cpu", "checked_mlir"} or (
        row["status"] == "requires_live_rounding" and row.get("sampled_modes") == list(range(5))
    ) for row in direct)
    return 0 if (obligations or indexed or direct) and products_ok and checked == len(indexed) and direct_ok else 1


def _core(args):
    with _frontend("core"):
        from merlin.testgen.support.core import generate_core
        report = generate_core(args.out, extra=args.overload, only=args.only, jobs=args.jobs)
    refused = [row for row in report["operators"] if "program" not in row]
    for row in refused:
        print(f"{row['overload']}: {row['refusal']}")
    print(f"{args.out / 'core.json'}: {len(report['operators']) - len(refused)}/{len(report['operators'])} operations have a program")
    return 1 if refused else 0


def _capture(args):
    from merlin.compiler.quantization.workload import capture_workload
    print(capture_workload(load_design(args.spec), args.workload, args.mapping, args.m2m_python,
                           args.set, args.out, quant_format=args.format, observer=args.observer,
                           calibration_count=args.calibration_count, oot=args.oot))


def _coverage(args):
    from merlin.testgen.support.coverage import coverage
    print(json.dumps(coverage(load_design(args.spec), args.inventory, args.bundles, args.execution), indent=2))


def _regress(args):
    from merlin.verification.design_quality import score
    result = score(load_design(args.spec), args.workload, args.selection)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["ok"] else 1


def _family_profile(args):
    from merlin.common.digest import write_pretty_json
    from merlin.testgen.workload.families import workload_profile

    report = workload_profile(load_design(args.spec), args.bundle)
    write_pretty_json(args.out, report, mkdir=True)
    print(args.out)


def _capsules(args):
    from merlin.testgen.capsules import write_capsules

    selected = dict(args.calibrated_format)
    if len(selected) != len(args.calibrated_format):
        raise ValueError("select one calibrated format per mapping")
    result = write_capsules(_generation_design(args), args.oot, programs=args.program, bundles=args.bundle,
                            section_bundles=args.section_bundle, calibrated_formats=selected, lean_project=args.lean_project, lake=args.lake, z3=args.z3)
    print(f"{args.oot / 'tests/capsules/index.json'} ({len(result['programs'])} programs, {len(result['proofs'])} certificates)")


def _candidates(args):
    from merlin.compiler.discovery import discover
    design, source = load_design(args.spec), args.program.read_text()
    if args.proof_out:
        from merlin.testgen.capsules.proofs import write_program_evidence
        result = write_program_evidence(design, source, args.limit, args.proof_out, args.lean_project, args.lake)
    else:
        if args.lean_project:
            raise ValueError("supply --proof-out to keep the checked candidate certificates")
        result = discover(design, source, limit=args.limit)
    print(json.dumps(result, indent=2))


def _recipe(args):
    from .numerics.recipes import floating_recipe, recipe

    design = load_design(args.spec)
    if args.oot is not None:
        from merlin.oot.repository.quantization import tile_recipe

        if args.workload or args.calibration_count is not None or args.format is not None:
            raise ValueError("an OOT recipe takes its numerical policy from the design")
        print(json.dumps(tile_recipe(args.oot, design, args.mapping), indent=2))
        return
    profile = floating_recipe(design, args.mapping)
    if profile is not None:
        if args.workload or args.calibration_count is not None or args.format not in (None, profile["operand_dtype"]):
            raise ValueError("the ordered floating tile recipe uses raw finite operands at unit scale")
    else:
        profile = recipe(design, args.mapping, calibration_count=args.calibration_count,
                         workload=args.workload, quant_format=args.format)
    print(json.dumps(profile, indent=2))


def _quant_section(args):
    import numpy as np

    from merlin.oot.repository.quantization import capture_section

    design = load_design(args.spec)
    with np.load(args.inputs, allow_pickle=False) as inputs:
        if not {"lhs", "rhs"} <= set(inputs.files):
            raise ValueError("section inputs must contain lhs and rhs")
        capture_section(args.oot, design, args.mapping, inputs["lhs"], inputs["rhs"], args.out, full_reduction=args.full_reduction)
    print(args.out / "recipe.json")


def _workload(args):
    from merlin.testgen.workload import write_workload
    write_workload(_generation_design(args), args.case, args.out, scaled=args.scaled, batched=args.batched, linear=args.linear)


def _machine(args):
    from .dialects.machine import generate_machine
    generate_machine(_generation_design(args), args.out)


def _import_numerics(args):
    from .numerics.elementwise import import_numerics

    count = import_numerics(load_design(args.spec), args.directory, bundle=args.bundle)
    print(f"Verified {count} unary references")


def _editor(args):
    from .editor import write_workspace
    print(write_workspace(args.spec, args.output))


def _system(args):
    from merlin.oot.repository.systems import bind

    from .authored import load_systems

    definitions = []
    profiles, hashes = load_systems(args.spec, components=definitions)
    selected = [s for s in profiles if args.profile is None or s.name == args.profile]
    if not selected or (args.oot and len(selected) != 1):
        raise ValueError(f"select one --profile from {[s.name for s in profiles]}")
    roots = {}
    for item in args.oot:
        target, _, path = item.partition("=")
        if not target or target in roots or not path:
            raise ValueError("expected a distinct --oot TARGET=PATH")
        roots[target] = Path(path)
    report = {"schema": "merlin.systems.v1", "sources": hashes, "systems": {
        s.name: {**s.record(), "bindings": bind(s, roots)} for s in selected
    }}
    if args.qualify:
        from merlin.testgen.qualification.systems import qualify_system

        for profile in selected:
            report["systems"][profile.name]["qualification"] = qualify_system(profile, definitions)
    if args.gateway_order and not args.gateway_packets:
        raise ValueError("--gateway-order requires --gateway-packets")
    if args.gateway_writes and not args.gateway_packets:
        raise ValueError("--gateway-writes requires --gateway-packets")
    if args.gateway_packets:
        from merlin.verification.mailbox import packet_bounds

        if len(selected) != 1:
            raise ValueError("select one --profile to check a gateway stream")
        trace = None
        if args.gateway_writes:
            trace = json.loads(args.gateway_writes.read_bytes())
            if not isinstance(trace, dict):
                raise ValueError("expected a posted row trace object")
        order = json.loads(args.gateway_order.read_bytes()) if args.gateway_order else None
        if args.gateway_order and not isinstance(order, dict):
            raise ValueError("expected a row order trace object")
        report["gateway"] = packet_bounds(selected[0], definitions, json.loads(args.gateway_packets.read_bytes()),
                                           write_trace=trace, order_trace=order)
    if args.warp_elf or args.warp_call:
        from merlin.verification.warp_program import replay

        if len(selected) != 1 or not (args.warp_elf and args.warp_call):
            raise ValueError("expected one system profile, --warp-elf and --warp-call")
        report["warp_call"] = replay(selected[0], definitions, args.warp_elf, json.loads(args.warp_call.read_bytes()))
    if args.handoff_mlir:
        from merlin.verification.handoffs import check_collectives

        if len(selected) != 1:
            raise ValueError("select one --profile to check handoffs")
        report["handoffs"] = check_collectives(selected[0], args.handoff_mlir.read_text())
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as output:
            print(text, file=output)
    else:
        print(text)


def _lift(args):
    from .lift import lift

    print(lift(args.source, args.fields, check=args.check))


def _lint(args):
    if not args.all:
        return _lint_package(args.spec, args.python, args.effects)
    roots = sorted(args.spec.glob("*/spec"))
    if not roots:
        raise ValueError(f"{args.spec}: no */spec packages")
    failures = []
    count = 0
    for root in roots:
        try:
            _lint_package(root, args.python, args.effects)
            count += len(list(root.glob("*.py")))
        except (ValueError, OSError, NotImplementedError) as error:
            failures.append(f"{root}: {error}")
    if failures:
        raise ValueError("\n".join(failures))
    print(f"Checked {count} files across {len(roots)} packages")


def _lint_package(spec: Path, python: bool, effects: bool) -> None:
    from .structure import check_structure

    name = check_structure(spec)
    if python:
        from .lint import check_python
        check_python(spec)
        print(f"{name}: Ruff and mypy passed")
    if effects:
        from .authored import _call_bundled, bundled, load_systems
        if (spec / "sys.py").is_file():
            profiles, _ = load_systems(spec)
            print(f"{name}: {len(profiles)} system profiles checked")
            if not bundled(spec):
                return
        if not bundled(spec):
            raise ValueError("effect checks require a trusted bundled design")
        _call_bundled(spec, "check_equations")
        print(f"{name}: controller and DMA equations passed")
    print(f"{name}: authored views conform to the design layout")


def _inspect(args):
    from .applications import model_quality_gaps
    from .isa.policy import control_summary
    from .numerics.elementwise import reference_table

    design = _generation_design(args)
    details = {}
    if args.architecture:
        from .authored import _call_bundled, bundled

        if not bundled(args.spec):
            raise ValueError("architecture inspection requires an authored design package")
        architecture, hashes = _call_bundled(args.spec, "architecture")
        if hashes != design.source_hashes:
            raise ValueError("specification changed during inspection")
        details["architecture"] = architecture
    tables = {}
    for name, row in design.numerics.get("elementwise", {}).items():
        if row["rounding"] == "table":
            if args.check_tables:
                reference_table(row)
            tables[name] = {"sha256": row["sha256"], "checked": args.check_tables, "entries": 1 << 16,
                            "sign_insensitive": row.get("sign_insensitive", False)}
    missing = {row["id"]: gaps for row in design.application["workloads"]
               if ("revision" in row or "capture" in row) and (gaps := model_quality_gaps(row))}
    print(json.dumps({"target": design.name, "design_sha256": design.sha256,
                      "instructions": len(design.isa["instructions"]),
                      **details,
                      **({"control": control_summary(design)} if args.control else {}),
                      "memories": {name: design.memory(name) for name in design.software["memories"]},
                      "transfers": design.software.get("transfers", {}),
                      "elementwise_mappings": {
                          name: design.numerics["elementwise"][mapping["semantics"]]["operations"]
                          for name, mapping in design.software.get("elementwise_mappings", {}).items()
                      },
                      **({"storage_resources": design.software["storage_resources"]}
                         if "storage_resources" in design.software else {}),
                      "mappings": list(design.software["mappings"]),
                      **({"dataflow": design.software["dataflow"]} if "dataflow" in design.software else {}),
                      "cases": [row["name"] for row in design.application["matmuls"]],
                      "unary_tables": tables, "model_quality_gaps": missing,
                      "unresolved": {key: view["unresolved"] for key, view in design.record().items()
                                     if isinstance(view, dict) and "unresolved" in view},
                      **({"machine": _schedule_machine(design, args)} if args.facts else {})}, indent=2))


def _schedule_machine(design, args):
    from merlin.compiler.schedule import from_design

    commands = args.commands
    if commands is None:
        from merlin.contracts.isa.command_binding import binding_document, binding_path

        beside = binding_path(args.spec)
        if beside.is_file():
            spec = binding_document(beside).get("spec") or {}
            if "path" in spec:
                root = beside.parent
                if root.name != "spec" or spec["path"] != "spec":
                    root = root / spec["path"]
                if root.resolve() == args.spec.resolve():
                    commands = beside
    return from_design(design, args.facts, commands).to_dict()


def _generate(args):
    from merlin.testgen import generate_matmul

    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("test output must be a fresh directory")
    test = generate_matmul(_generation_design(args), args.case)
    args.out.mkdir(parents=True)
    (args.out / "program.mlir").write_text(test.pop("program"), encoding="utf-8")
    (args.out / "test.json").write_text(json.dumps(test, indent=1) + "\n", encoding="utf-8")
    print(args.out)


def _generation_design(args):
    from .io import load_design

    return load_design(args.spec)


def _export(args):
    from .authored import load_for_generation
    from .io import write_design
    from .isa.command_binding import binding_document, binding_path

    design = load_for_generation(args.spec, profile=args.profile)
    source = binding_path(args.spec)
    binding = binding_document(source) if source.is_file() else None
    path = write_design(design, args.out)
    receipt = {"target": design.name, "design_sha256": design.sha256,
               "source_hashes": design.source_hashes}
    if binding is not None:
        from merlin.common.digest import sha256_file

        artifact = path / "command-binding.json"
        artifact.write_text(json.dumps(binding, indent=2) + "\n", encoding="utf-8")
        receipt["binding_sha256"] = sha256_file(artifact)
    (path / "sources.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="merlin design")
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (OSError, ValueError, NotImplementedError) as error:
        parser.exit(1, f"design: {error}\n")
