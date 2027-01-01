"""Grade device images from an OOT candidate with evaluator-owned code and captures."""

import json
import math
import shutil
import struct
import subprocess
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from merlin.api import load_bundle
from merlin.common import cpu_pool
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa import decode
from merlin.contracts.isa.policy import forbidden
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import probe
from merlin.oot.grading.input import compile_context
from merlin.oot.grading.run import interface_inputs, tally, unmeasured
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import hooks
from merlin.oot.repository.manifest import load
from merlin.runtime.device_image import emit_image_call, load_image
from merlin.runtime.output_checks import float_limits
from merlin.testgen.qualification.panel import device_outputs
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, compare, load_arguments, load_program

INPUTS = {name: f"MERLIN_IMAGE_{name.upper()}" for name in ("panel", "checker", "runner")}
IMAGE_PANEL = "merlin.oot.image_panel.v1"
RV64_PANEL = "merlin.oot.rv64_panel.v1"


def required_inputs(argv, cwd, *, defaults=INPUTS, subpaths=None):
    """Resolve explicit panel options and their environment fallbacks for the study doctor."""
    from merlin.common import paths

    def option(name):
        return argv[argv.index(name) + 1] if name in argv else None

    subpaths = subpaths or {}
    for name, default in (*defaults.items(), ("baseline", None)):
        variable = option(f"--{name}-env") or default
        value = option(f"--{name}") or (paths.env(variable) if variable else None)
        if value or variable:
            path = (cwd / value).resolve() if value else None
            if path is not None and name in subpaths:
                path = path / subpaths[name]
            yield variable or name, path


def _file(root, member):
    path = (root / member["path"]).resolve(strict=True)
    if sha256_file(path) != member["sha256"]:
        raise ValueError(f"image panel input changed: {path}")
    return path


def load_panel(path, *, schema=IMAGE_PANEL):
    """Admit a fixed image panel before any compiler runs."""
    path = Path(path).resolve(strict=True)
    record = json.loads(path.read_text())
    if record.get("schema") != schema or not record.get("cases"):
        raise ValueError(f"expected a nonempty {schema} panel")
    cases = {}
    for name, row in record["cases"].items():
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"invalid image panel case name {name!r}")
        cases[name] = (_file(path.parent, row["interface"]), _file(path.parent, row["bundle"]).parent, row["program"])
    return record, cases


def _speedup(baseline, verdict):
    for field in ("panel_sha256", "runner_sha256", "checker_sha256"):
        if baseline.get(field) != verdict[field]:
            raise ValueError(f"image baseline differs in {field}")
    previous, current = baseline["metrics"], verdict["metrics"]
    times = previous["cycles_by_program"]
    if (baseline["passed"] is not True or times.keys() != current["cycles_by_program"].keys()
            or any(type(value) is not int or value <= 0 for value in times.values())
            or any(previous[key] != current[key] for key in ("interlocked", "timing_scope"))):
        raise ValueError("image baseline needs complete exact timing under the same model settings")
    if not verdict["passed"]:
        return None
    return math.exp(math.fsum(math.log(times[name] / cycles)
                             for name, cycles in current["cycles_by_program"].items()) / len(times))


def check_split(development, qualification, *, schema=IMAGE_PANEL):
    """Require two panels with independent input captures and a shared timing model."""
    public, dev = load_panel(development, schema=schema)
    private, held = load_panel(qualification, schema=schema)
    if any(public.get(key) != private.get(key) for key in ("design_sha256", "runner_sha256")):
        raise ValueError("image panels select different designs or runners")
    seen = {(bundle, program) for _, bundle, program in dev.values()}
    held_captures = {(bundle, program) for _, bundle, program in held.values()}
    if seen & held_captures:
        raise ValueError("development and qualification image panels share a capture")

    def fingerprints(captures):
        return {tuple(sha256_bytes(value.tobytes()) for value in load_arguments(load_bundle(bundle).program(name)))
                for bundle, name in captures}

    if fingerprints(seen) & fingerprints(held_captures):
        raise ValueError("development and qualification image panels share input bytes")


def check_study_panels(environment):
    development, qualification = (Path(environment[key]) for key in
                                  ("MERLIN_IMAGE_PANEL", "MERLIN_IMAGE_QUALIFICATION_PANEL"))
    check_split(development, qualification)
    runner = sha256_file(Path(environment["MERLIN_IMAGE_RUNNER"]))
    adapter = Path(environment["MERLIN_IMAGE_CHECKER"])
    for path, variable in ((development, "MERLIN_IMAGE_BASELINE"),
                           (qualification, "MERLIN_IMAGE_QUALIFICATION_BASELINE")):
        record, cases = load_panel(path)
        if record["runner_sha256"] != runner:
            raise ValueError(f"{path}: image runner no longer matches the panel")
        if baseline := environment.get(variable):
            pending = {name: {"passed": False, "summary": "pending", "cycles": None} for name in cases}
            verdict = result_record(path, adapter, runner, pending, interlocked=False)
            _speedup(json.loads(Path(baseline).read_text()), verdict)


def create_panel(design_path, runner, cases, destination):
    """Write a device image panel for checked interfaces and their original captures."""
    write_panel(IMAGE_PANEL, design_path, [(name, ir, bundle, program, {}) for name, ir, bundle, program in cases],
                destination, runner_sha256=sha256_file(runner))


def write_panel(schema, design_path, cases, destination, **metadata):
    """Pin checked interfaces and PyTorch capture manifests in a paired panel."""
    from os.path import relpath

    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)

    def member(path):
        path = Path(path).resolve(strict=True)
        return {"path": relpath(path, destination.parent), "sha256": sha256_file(path)}

    if not cases:
        raise ValueError("a grading panel needs at least one checked interface")
    entries = {}
    for name, interface, bundle, program, options in cases:
        if name in entries or not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"invalid or duplicate panel case {name!r}")
        capture = load_bundle(bundle)
        capture.program(program)
        entries[name] = {**options, "interface": member(interface), "bundle": member(capture.path / "bundle.json"),
                         "program": program}
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_pretty_json(destination, {**metadata, "schema": schema, "cases": entries,
                                    "design_sha256": load_design(design_path).sha256})


def grade(repo, panel, design_path, adapter, runner, out, *, baseline=None, interlocked=False, timeout=120):
    panel = Path(panel).resolve()
    record, cases = load_panel(panel)
    design, manifest = load_design(design_path), load(repo)

    def inputs(interface, bundle, program):
        capture = load_bundle(bundle)
        capture.program(program)
        data = load_program(bundle, program, io_only=True)
        data.arguments = interface_inputs(capture, program, interface, interface.read_text(), data.arguments, design, manifest)
        return data, hooks.recipe_of(bundle)

    return grade_cases(repo, panel, design_path, adapter, runner, out, record, cases, inputs,
                       baseline=baseline, interlocked=interlocked, timeout=timeout)


def grade_cases(repo, panel, design_path, adapter, runner, out, record, cases, inputs, *,
                baseline=None, interlocked=False, timeout=120):
    """Shared image checks for a captured workload or freshly generated evaluator inputs."""
    repo, out = Path(repo).resolve(), Path(out).resolve()
    design_path = Path(design_path).resolve(strict=True)
    design = load_design(design_path)
    prohibited = forbidden(design)
    manifest = load(repo)
    if record.get("design_sha256") != design.sha256 or design.name != manifest.target:
        raise ValueError("image panel, compiler and spec name different targets")
    adapter, runner = (Path(path).resolve(strict=True) for path in (adapter, runner))
    if adapter.is_relative_to(repo) or runner.is_relative_to(repo):
        raise ValueError("the checker and runner must belong to the evaluator")
    runner_sha256 = record["runner_sha256"]
    if sha256_file(runner) != runner_sha256:
        raise ValueError("image runner differs from the selected build pin")
    specification = spec_from_file_location("merlin_evaluator_image_checker", adapter)
    if specification is None or specification.loader is None:
        raise ValueError("expected a Python image checker")
    module = module_from_spec(specification)
    specification.loader.exec_module(module)
    controls = hooks.load(repo, manifest)
    out.mkdir(parents=True, exist_ok=False)
    protected = (out, panel, adapter.parent, runner.parent,
                 *((Path(baseline).parent,) if baseline else ()),
                 *(path for interface, bundle, _ in cases.values() for path in (interface, bundle)))
    results = {}

    def execute(text, recipe, arguments, goldens, destination):
        """Compile one device image in the sandbox and check the bytes that it returns."""
        context = compile_context(controls, design, design_path, text, recipe, ())
        with tempfile.TemporaryDirectory(prefix="merlin-image-grade-") as scratch:
            work = Path(scratch)
            source = work / "input.mlir"
            source.write_text(text)
            settings = work / "context.json"
            write_pretty_json(settings, context)
            built = work / "build" / "compiled"
            with cpu_pool.slot(label=f"compile {destination.name} image"):
                probe.compile(repo, source, built, context=settings, design=design_path, timeout_s=timeout, sandbox=True,
                              deny=protected, scratch=built.parent)
            copied = destination / "compiled"
            shutil.copytree(built, copied, symlinks=True)
        receipt = copied / "compile.json"
        pinned = destination / "input.mlir"
        pinned.write_text(text)
        signature = emit_image_call(pinned, receipt, destination / "linked.mlir", design=design)
        image = load_image(receipt, design)
        if len(image.code) % 4:
            raise ValueError("a device image must contain complete 32-bit words")
        for index, (word,) in enumerate(struct.iter_unpack("<I", image.code)):
            instruction, _ = decode(design.isa["instructions"], word)
            if instruction in prohibited:
                raise ValueError(f"word {index}: {prohibited[instruction].why()}")
        with cpu_pool.slot(label=f"simulate {destination.name} image"):
            try:
                return module.check(image, [value.tobytes() for value in arguments], [value.tobytes() for value in goldens],
                                    destination / "execution", runner=runner, runner_sha256=runner_sha256,
                                    interlocked=interlocked, timeout=timeout, design=design, signature=signature)
            except subprocess.TimeoutExpired as exc:
                return {"passed": None, "summary": str(NotMeasured(runner.name, exc.timeout)), "cycles": None}

    for name, (interface, bundle, program) in cases.items():
        destination = out / name
        destination.mkdir()
        try:
            data, recipe = inputs(interface, bundle, program)
            if manifest.outlined_dispatches:
                placed = PlacedProgram(outlined.adapt_tile_panel(ir.parse(interface.read_text()), design), design)
                results[name] = _run_placed(placed, design, data, recipe, destination, execute)
            else:
                results[name] = execute(interface.read_text(), recipe, data.arguments, data.goldens, destination)
        except (OSError, ValueError, RuntimeError, KeyError, StopIteration, subprocess.TimeoutExpired) as exc:
            results[name] = {"passed": False, "summary": str(exc), "cycles": None}
    verdict = result_record(panel, adapter, runner_sha256, results, interlocked=interlocked)
    if baseline is not None:
        verdict["metrics"]["speedup"] = _speedup(json.loads(Path(baseline).read_text()), verdict)
    write_pretty_json(out / "verification.json", verdict)
    return verdict


def _run_placed(placed, design, data, recipe, destination, execute):
    """Run adjacent device calls as one image, and the host operations between them on the reference interpreter.

    An image has to return the bytes that the spec gives for its inputs, and the program goes on with them. The outputs of the
    program are compared with the capture: within :func:`float_limits` if the device rounded a float, else byte for byte.
    """
    images, rounded = {}, set()

    def run(symbol, program, values):
        expected, rounds = device_outputs(design, program.module, values)
        rounded.add(rounds)
        folder = destination / symbol
        folder.mkdir()
        images[symbol] = execute(ir.print_generic(program.module), recipe, values, expected, folder)
        return expected

    def call(op, env):
        if op.name != "func.call":
            return None
        symbol, values = op.callee.root_reference.data, [env[id(value)] for value in op.operands]
        if symbol in hosts:
            return reference.evaluate(reference.parse(hosts[symbol]), values)
        return run(symbol, PlacedProgram(slices[symbol], design), values)

    groups = []
    for row in placed.dispatches:
        if groups and row.call.prev_op is groups[-1][-1].call:
            groups[-1].append(row)
        else:
            groups.append([row])
    if not groups:
        raise ValueError("the program has no dispatch for a device image")
    if len(ir.entry_function(placed.module).body.block.ops) == len(groups[0]) + 1:
        outputs = run("image_0", placed, data.arguments)
    else:
        order = iter(range(len(placed.dispatches)))
        selection = {tuple(next(order) for _ in group): f"image_{i}" for i, group in enumerate(groups)}
        graph, slices, hosts = placed.image_graph(selection)
        outputs = reference.evaluate(reference.parse(graph), data.arguments, evaluate_bound=call)
    problems = [f"{symbol}: {row['summary']}" for symbol, row in images.items() if not row["passed"]]
    for index, (found, wanted) in enumerate(zip(outputs, data.goldens, strict=True)):
        limits = float_limits(wanted.dtype) if True in rounded else None
        row = compare(found, wanted, limits or FloatPolicy())
        if found.tobytes() != wanted.tobytes() and not (limits and row["ok"]):
            problems.append(f"output {index} differs from the capture: {row}")
    passed = None if any(row["passed"] is None for row in images.values()) else not problems
    return {"passed": passed, "summary": "; ".join(problems) or f"{len(images)} device images exact",
            "cycles": sum(row["cycles"] for row in images.values()) if passed else None, "images": images}


def result_record(panel, adapter, runner_sha256, results, *, interlocked):
    checks = [{"name": name, "passed": row["passed"], "detail": row["summary"]} for name, row in results.items()]
    timing = {name: row["cycles"] for name, row in results.items()}
    profiles = {name: row["profile"] for name, row in results.items()
                if row["passed"] and isinstance(row.get("profile"), dict)}
    found = tally(checks)
    passed = found["counts"]["passed"]
    return {"passed": bool(checks) and passed == len(checks), **found,
            "summary": f"{passed}/{len(checks)} device images exact and timed{unmeasured(checks)}",
            "checks": checks, "metrics": {"cycles_by_program": timing, "timing_scope": "device",
                                         "interlocked": interlocked,
                                         "engine_build": {"pinned": True, "binary_sha256": runner_sha256},
                                         **({"profile_by_program": profiles} if profiles else {})},
            "cases": results, "panel_sha256": sha256_file(panel), "checker_sha256": sha256_file(adapter),
               "runner_sha256": runner_sha256}
