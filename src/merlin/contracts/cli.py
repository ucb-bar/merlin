"""Inspect a shared design or construct one bounded-exact matrix test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .io import load_design


def register(subparsers):
    from merlin.testgen.workload import contraction_case, corpus, functional_gate, study_panel, study_quantization, study_readiness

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
    dispatch.add_argument("--execution", type=Path, action="append", default=[], help="trusted evaluator receipt")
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
    aten = subparsers.add_parser("aten", help="find the ATen operators that equal or contain each computation")
    aten.add_argument("--out", required=True, type=Path)
    aten.add_argument("--processes", type=int, default=4)
    aten.set_defaults(func=_checked(_aten))
    isa_tests = subparsers.add_parser("isa-tests", help="optional: check the ISA description itself with tests of its operations")
    isa_tests.add_argument("spec", type=Path)
    isa_tests.add_argument("--out", required=True, type=Path)
    isa_tests.add_argument("--operation", action="append", help="only this operation (repeatable)")
    isa_tests.add_argument("--run", action="store_true", help="run the programs on the functional simulator of the design")
    isa_tests.add_argument("--unpinned", action="store_true", help="accept a simulator build that is not the pinned one")
    isa_tests.add_argument("--processes", type=int, default=4, help="simulators at the same time")
    isa_tests.add_argument("--aten", type=Path, metavar="TABLE",
                           help="the file of `merlin design aten`: PyTorch checks the results a second time")
    isa_tests.set_defaults(func=_checked(_isa_tests))
    modules = subparsers.add_parser("module-tests", help="capture small PyTorch modules that test a design")
    modules.add_argument("spec", type=Path)
    modules.add_argument("--aten", required=True, type=Path, metavar="TABLE", help="the file of `merlin design aten`")
    modules.add_argument("--out", required=True, type=Path)
    modules.add_argument("--modules", action="append", default=[], type=Path, metavar="FILE",
                         help="a Python file with more modules (repeatable)")
    modules.add_argument("--module", action="append", metavar="NAME", help="only this module, and no mixes (repeatable)")
    modules.add_argument("--seed", type=int, default=0, help="mix the operators in another way")
    modules.add_argument("--processes", type=int, default=4, help="captures at the same time")
    modules.set_defaults(func=_checked(_module_tests))
    support = subparsers.add_parser("support", help="derive PyTorch test obligations and search binary ATen schemas")
    support.add_argument("spec", type=Path)
    support.add_argument("--out", required=True, type=Path)
    support.add_argument("--bundle", action="append", type=Path, default=[], help="also analyze this captured workload")
    support.set_defaults(func=_checked(_support))
    study = subparsers.add_parser("capture", help="capture and analyze the workload selected in app.py")
    study.add_argument("spec", type=Path)
    study.add_argument("--workload", required=True)
    study.add_argument("--mapping", required=True)
    study.add_argument("--m2m-python", required=True, type=Path)
    study.add_argument("--format", help="logical grid from quant-formats (default: full port width)")
    study.add_argument("--oot", type=Path, help="require the selected OOT to admit this numerical policy")
    study.add_argument("--observer", default="histogram", help="activation observer for PT2E calibration")
    study.add_argument("--calibration-count", type=int, help="override the workload calibration sample count")
    study.add_argument("--set", action="append", default=[])
    study.add_argument("--out", required=True, type=Path)
    study.set_defaults(func=_checked(_capture))
    coverage = subparsers.add_parser("coverage", help="join a pinned ATen inventory to prepared dispatch regions")
    coverage.add_argument("spec", type=Path)
    coverage.add_argument("inventory", type=Path)
    coverage.add_argument("bundles", nargs="+", type=Path)
    coverage.add_argument("--execution", type=Path, action="append", default=[], help="trusted evaluator receipt")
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
                              "(default: a cca.json beside the spec that names it)")
    inspect.set_defaults(func=_checked(_inspect))
    generate = subparsers.add_parser("generate", help="construct one bounded-exact integer matrix test")
    generate.add_argument("spec", type=Path)
    generate.add_argument("--case", required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.set_defaults(func=_checked(_generate))
    export = subparsers.add_parser("export", help="write a portable design snapshot")
    export.add_argument("spec", type=Path)
    export.add_argument("--out", type=Path, required=True)
    export.set_defaults(func=_checked(_export))


def _checked(callback):
    def call(args):
        try:
            return callback(args) or 0
        except (OSError, ValueError, NotImplementedError) as error:
            print(f"design: {error}", file=sys.stderr)
            return 2
    return call


def _prove_prefix(args):
    from merlin.compiler.discovery.dispatch_proof import prefix_certificate
    from merlin.common.digest import write_pretty_json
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
    from merlin.testgen.quantization.dataflow import compare_realization, compare_reference, infer_policy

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


def _aten(args):
    """Uses PyTorch's plain CPU kernels, since the table must not depend on the vector instructions of this machine."""
    import os

    from merlin.common.digest import write_pretty_json
    os.environ["ATEN_CPU_CAPABILITY"] = "default"
    try:
        import torch
    except ModuleNotFoundError as error:
        raise ValueError("run this command in an environment with PyTorch and Merlin installed") from error
    from merlin.testgen.support.parts import computation_table

    table = computation_table(processes=args.processes)
    write_pretty_json(args.out, {"torch": torch.__version__, **table}, mkdir=True)
    rows, operators = table["computations"].values(), table["operators"].values()
    print(f"{args.out}: {sum(bool(row['whole']) for row in rows)} of {len(rows)} computations equal an ATen operator, "
          f"{sum(bool(row['whole'] or row['part_of']) for row in rows)} equal one or are a part of one")
    # A lowered operator is linked only if one of its steps has a name in the list.
    linked = sum(bool(row["whole"]) or any(step["computation"] for found in row["lowerings"] for step in found)
                 for row in operators)
    print(f"{linked} of {len(operators)} operators are linked")


def _isa_tests(args):
    from merlin.testgen.isa import run_suite

    design, tools, engine, table = load_design(args.spec), None, None, None
    if args.aten:
        table = {name: row["whole"] for name, row in json.loads(args.aten.read_text())["computations"].items()}
    if args.run:
        from merlin.oot.engines import select
        from merlin.runtime.toolchain import Tools
        tools = Tools.find()
        engine = select(design.name, fidelity="functional", tools=tools, unpinned=args.unpinned,
                        design=args.spec.resolve().parent).engine
    report = run_suite(design, args.out, only=args.operation, tools=tools, engine=engine, processes=args.processes, table=table)
    print(", ".join(f"{count} {name}" for name, count in report["checks"].items()))
    for part in ("skipped", "not run"):
        for reason in dict.fromkeys(report[part].values()):
            titles = [title for title, why in report[part].items() if why == reason]
            print(f"{part}, because {reason}: {'; '.join(titles)}")
    if engine:
        rows = report["device"].values()
        print(f"{engine.name}: {sum(row['results'] for row in rows)} results of {len(rows)} format rows, "
              f"{sum(row['elements'] for row in rows)} elements, {sum(row['wrong'] for row in rows)} results wrong")
    if table:
        rows = [row for row in report["pytorch"].values() if isinstance(row, dict)]
        print(f"PyTorch: {len(rows)} format rows, {sum(bool(row['wrong']) for row in rows)} not within 5 %")
    for problem in report["problems"][:20]:
        print(f"wrong: {problem}")
    print(f"{args.out / 'report.json'}: {len(report['problems'])} problems")
    return 1 if report["problems"] else 0


def _module_tests(args):
    try:
        import torch  # noqa: F401
        import m2m  # noqa: F401
    except ModuleNotFoundError as error:
        raise ValueError("run this command in an environment with PyTorch, model2MLIR and Merlin installed") from error
    from merlin.testgen.modules import run_modules

    result = run_modules(load_design(args.spec), args.out, json.loads(args.aten.read_text()),
                         files=args.modules, names=args.module, seed=args.seed, processes=args.processes)
    for name, row in result["modules"].items():
        print(f"{name}: {', '.join(op.removeprefix('aten.').removesuffix('.default') for op in row['operators'])}"
              + (f" (in {len(row['programs'])} shapes)" if len(row["programs"]) > 1 else "")
              + (f" (on the host: {', '.join(row['on the host'])})" if row["on the host"] else ""))
    for name, row in result["mixes"].items():
        print(f"{name}: {', '.join(row['recipe'])}" + (f" (on the host: {', '.join(row['on the host'])})" if row["on the host"] else ""))
    for movement, kinds in result["movement between compute steps"].items():
        print(f"{movement} between compute steps: " + ", ".join(f"{kind} in {len(tests)} tests" for kind, tests in kinds.items()))
    for memory, needs in result["share of the memories"].items():
        print(f"{memory}: " + ", ".join(f"{one['share']:.1%} for the {kind} ({one['test']})" for kind, one in needs.items()))
    print("data goes from " + ", ".join(f"{name.replace(' > ', ' to ')} {count}x" for name, count in result["hand-offs"].items()))
    computations, operators, steps = (result["coverage"][name] for name in ("computations", "operators", "steps"))
    print(f"{len(result['modules'])} modules, {len(result['mixes'])} mixes, {len(result['moves']) + len(result['appended'])} "
          f"programs that move data and {len(result['memory_strain'])} that strain the memories, with a tile of {result['tile']}, test "
          f"{computations['tested']} of {computations['in scope']} computations and call {operators['called']} of "
          f"{operators['in scope']} ATen operators in scope. The modules have {steps['in all modules']} steps, "
          f"{steps['different']} of them different")
    for name, formats in result["missing"]["computations"].items():
        print(f"not tested: {name}, with results in {', '.join(formats)}")
    missing = result["missing"]["operators"]
    for reason in dict.fromkeys(row["because"] for row in missing.values()):
        print(f"not called, because {reason}: " + ", ".join(
            name.removeprefix("aten.").removesuffix(".default") for name, row in missing.items() if row["because"] == reason))
    wrong = [program for row in result["modules"].values() for program, one in row["programs"].items()
             if not one["lowered program equals PyTorch"]]
    wrong += [name for kind in ("mixes", "moves", "appended", "memory_strain") for name, row in result[kind].items()
              if not row["lowered program equals PyTorch"]]
    print(f"{args.out / 'report.json'}: {len(wrong)} programs differ from PyTorch after lowering{': ' * bool(wrong)}{', '.join(wrong)}")
    return 1 if wrong else 0


def _support(args):
    from merlin.testgen.support import generate_support
    try:
        report = generate_support(load_design(args.spec), args.out, args.bundle)
    except ModuleNotFoundError as error:
        if error.name not in ("torch", "m2m"):
            raise
        raise ValueError("run support in the model2MLIR/PyTorch capture environment with Merlin installed") from error
    obligations = [o for m in report["mappings"] for o in m["obligations"]]
    satisfied = sum(o["status"] == "satisfied" for o in obligations)
    print(f"{args.out / 'support.json'}: {satisfied}/{len(obligations)} obligations satisfied")
    return 0 if obligations and satisfied == len(obligations) and all(
        m["status"] == "probed" for m in report["mappings"]) else 1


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
        from merlin.oot.repository.quantization import QuantizationProvider

        if args.workload or args.calibration_count is not None or args.format is not None:
            raise ValueError("an OOT recipe takes its numerical policy from the selected provider")
        print(json.dumps(QuantizationProvider(args.oot, design).recipe(args.mapping), indent=2))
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
    from merlin.oot.repository.quantization import QuantizationProvider

    provider = QuantizationProvider(args.oot, load_design(args.spec))
    with np.load(args.inputs, allow_pickle=False) as inputs:
        if not {"lhs", "rhs"} <= set(inputs.files):
            raise ValueError("section inputs must contain lhs and rhs")
        provider.capture(args.mapping, inputs["lhs"], inputs["rhs"], args.out, full_reduction=args.full_reduction)
    print(args.out / "recipe.json")


def _workload(args):
    from merlin.testgen.workload import write_workload
    write_workload(_generation_design(args), args.case, args.out, scaled=args.scaled, batched=args.batched, linear=args.linear)


def _machine(args):
    from .dialects.machine import generate_machine
    generate_machine(_generation_design(args), args.out)


def _inspect(args):
    from .block_scales import scale_report
    from .isa.operations import limiting_sizes

    design = _generation_design(args)
    scales = scale_report(design)
    print(json.dumps({"target": design.name, "design_sha256": design.sha256,
                      "instructions": len(design.isa["instructions"]),
                      "memories": {name: design.memory(name) for name in design.software["memories"]},
                      **({"storage_resources": design.software["storage_resources"]}
                         if "storage_resources" in design.software else {}),
                      "mappings": list(design.software["mappings"]),
                      "limits": limiting_sizes(design), **({"block_scales": scales} if scales else {}),
                      "cases": [row["name"] for row in design.application["matmuls"]],
                      "unresolved": {key: view["unresolved"] for key, view in design.record().items()
                                     if isinstance(view, dict) and "unresolved" in view},
                      **({"machine": _schedule_machine(design, args)} if args.facts else {})}, indent=2))


def _schedule_machine(design, args):
    from merlin.compiler.schedule import from_design

    commands = args.commands
    if commands is None:
        beside = args.spec.parent / "cca.json"
        if beside.is_file():
            spec = json.loads(beside.read_text()).get("spec") or {}
            if "path" in spec and (beside.parent / spec["path"]).resolve() == args.spec.resolve():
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
    from .io import write_design

    design = load_design(args.spec)
    path = write_design(design, args.out)
    receipt = {"target": design.name, "design_sha256": design.sha256,
               "source_hashes": design.source_hashes}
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
