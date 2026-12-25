"""Grade device images from an OOT candidate with evaluator-owned code and captures."""

import json
import math
import shutil
import struct
import subprocess
import tempfile
from functools import partial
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
from merlin.oot.grading import probe
from merlin.oot.repository import hooks
from merlin.oot.repository.manifest import load
from merlin.runtime import image_program
from merlin.runtime.device_image import emit_image_call, load_image
from merlin.verification.numerical import load_arguments, load_program

INPUTS = {name: f"MERLIN_IMAGE_{name.upper()}" for name in ("panel", "checker", "runner")}
IMAGE_PANEL = "merlin.oot.image_panel.v1"
RV64_PANEL = "merlin.oot.rv64_panel.v1"
# What a wrong compiler or image can cause. It fails its program and the grading goes on.
FAILURES = (OSError, ValueError, RuntimeError, KeyError, StopIteration, subprocess.TimeoutExpired)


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


def _program(module, design, arguments, goldens, destination, compile_and_run):
    """Run a program with host operations: the host part on this machine, every group of device calls as one image.

    The expected outputs of an image come from the arithmetic in its placed functions. The program goes on with them, so
    one wrong image does not hide the next one.
    """
    images = image_program.split(module, design)
    with cpu_pool.slot(label=f"compile {destination.name} host program"):
        host = image_program.link(module, images, destination / "host")
        references = [image_program.link(image_program.on_host(ir.parse(image.interface), design), (),
                                         destination / image.symbol / "reference") for image in images]
    runs = {}

    def device(index, values):
        expected = references[index](values)
        image = images[index]
        runs[image.symbol] = compile_and_run(source=image.interface, arguments=values, goldens=expected,
                                             destination=destination / image.symbol)
        return expected

    exact = host(arguments, device) == goldens
    failed = [f"{symbol}: {run['summary']}" for symbol, run in runs.items() if not run["passed"]]
    if not exact:
        failed.append("the program differs from PyTorch with exact images")
    return {"passed": not failed, "summary": "; ".join(failed) or f"exact with {len(runs)} device images",
            "cycles": None if failed else sum(run["cycles"] for run in runs.values()), "images": runs}


def grade(repo, panel, design_path, adapter, runner, out, *, baseline=None, interlocked=False, timeout=120,
          sandbox=True):
    """Compile every program of a panel and compare its results with the capture, byte by byte.

    Without ``sandbox`` the compiler runs like any other program, for a compiler that is trusted or already confined.
    """
    repo, panel, out = (Path(path).resolve() for path in (repo, panel, out))
    design_path = Path(design_path).resolve(strict=True)
    design = load_design(design_path)
    prohibited = forbidden(design)
    manifest = load(repo)
    record, cases = load_panel(panel)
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
    def execute(source, context, arguments, goldens, destination):
        """Compile a placed program to one image and run it with the evaluator's checker."""
        with tempfile.TemporaryDirectory(prefix="merlin-image-grade-") as scratch:
            work = Path(scratch)
            candidate = work / "input.mlir"
            candidate.write_text(source)
            settings = work / "context.json"
            write_pretty_json(settings, context)
            built = work / "build" / "compiled"
            with cpu_pool.slot(label=f"compile {destination.name} image"):
                probe.compile(repo, candidate, built, context=settings, design=design_path, timeout_s=timeout,
                              sandbox=sandbox, deny=protected, scratch=built.parent)
            copied = destination / "compiled"
            shutil.copytree(built, copied, symlinks=True)
        receipt = copied / "compile.json"
        pinned = destination / "input.mlir"
        pinned.write_text(source)
        signature = emit_image_call(pinned, receipt, destination / "linked.mlir", design=design)
        image = load_image(receipt, design)
        if len(image.code) % 4:
            raise ValueError("an Atlas device image must contain complete 32-bit words")
        for index, (word,) in enumerate(struct.iter_unpack("<I", image.code)):
            instruction, _ = decode(design.isa["instructions"], word)
            if instruction in prohibited:
                raise ValueError(f"word {index}: {prohibited[instruction].why()}")
        with cpu_pool.slot(label=f"simulate {destination.name} image"):
            return module.check(image, arguments, goldens, destination / "execution", runner=runner,
                                runner_sha256=runner_sha256, interlocked=interlocked, timeout=timeout, design=design,
                                signature=signature)

    def attempt(**options):
        try:
            return execute(**options)
        except FAILURES as error:
            return {"passed": False, "summary": str(error), "cycles": None}

    results = {}
    for name, (interface, bundle, program) in cases.items():
        destination = out / name
        destination.mkdir()
        try:
            load_bundle(bundle).program(program)
            data = load_program(bundle, program, io_only=True)
            arguments, goldens = ([value.tobytes() for value in values] for values in (data.arguments, data.goldens))
            context = hooks.context(controls, recipe=hooks.recipe_of(bundle), designs={design.name: str(design_path)})
            source = interface.read_text()
            if manifest.outlined_dispatches:
                placed = outlined.adapt_tile_panel(ir.parse(source), design)
                if image_program.has_host_operations(placed, design):
                    results[name] = _program(placed, design, arguments, goldens, destination,
                                             partial(attempt, context=context))
                    continue
                source = ir.print_generic(placed)
            results[name] = execute(source, context, arguments, goldens, destination)
        except FAILURES as exc:
            results[name] = {"passed": False, "summary": str(exc), "cycles": None}
    verdict = result_record(panel, adapter, runner_sha256, results, interlocked=interlocked)
    if baseline is not None:
        verdict["metrics"]["speedup"] = _speedup(json.loads(Path(baseline).read_text()), verdict)
    write_pretty_json(out / "verification.json", verdict)
    return verdict


def result_record(panel, adapter, runner_sha256, results, *, interlocked):
    checks = [{"name": name, "passed": row["passed"], "detail": row["summary"]} for name, row in results.items()]
    timing = {name: row["cycles"] for name, row in results.items()}
    passed = sum(row["passed"] for row in checks)
    return {"passed": bool(checks) and passed == len(checks),
            "summary": f"{passed}/{len(checks)} device images exact and timed",
            "checks": checks, "metrics": {"cycles_by_program": timing, "timing_scope": "device",
                                         "interlocked": interlocked,
                                         "engine_build": {"pinned": True, "binary_sha256": runner_sha256}},
            "cases": results, "panel_sha256": sha256_file(panel), "checker_sha256": sha256_file(adapter),
               "runner_sha256": runner_sha256}
