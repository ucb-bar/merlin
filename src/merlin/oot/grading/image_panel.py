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


class Evaluator:
    """The evaluator's side: compile placed programs with one repository and run the images with its own checker.

    Without ``sandbox`` the compiler runs like any other program, for a compiler that is trusted or already confined.
    """

    def __init__(self, repo, design_path, adapter, runner, out, *, protected=(), interlocked=False, timeout=120,
                 sandbox=True):
        self.repo, self.out = Path(repo).resolve(), Path(out).resolve()
        self.design_path = Path(design_path).resolve(strict=True)
        self.design = load_design(self.design_path)
        self.manifest = load(self.repo)
        if self.design.name != self.manifest.target:
            raise ValueError("the compiler and the spec name different targets")
        self.adapter, self.runner = (Path(path).resolve(strict=True) for path in (adapter, runner))
        if self.adapter.is_relative_to(self.repo) or self.runner.is_relative_to(self.repo):
            raise ValueError("the checker and runner must belong to the evaluator")
        self.runner_sha256 = sha256_file(self.runner)
        specification = spec_from_file_location("merlin_evaluator_image_checker", self.adapter)
        if specification is None or specification.loader is None:
            raise ValueError("expected a Python image checker")
        self.checker = module_from_spec(specification)
        specification.loader.exec_module(self.checker)
        self.controls = hooks.load(self.repo, self.manifest)
        self.prohibited = forbidden(self.design)
        self.interlocked, self.timeout, self.sandbox = interlocked, timeout, sandbox
        self.out.mkdir(parents=True, exist_ok=False)
        self.protected = (self.out, self.adapter.parent, self.runner.parent, *protected)

    def run(self, name, source, recipe, arguments, goldens):
        """Run a placed program and compare its outputs with ``goldens``. A failure is a result, not an exception."""
        destination = self.out / name
        destination.mkdir()
        try:
            context = hooks.context(self.controls, recipe=recipe, designs={self.design.name: str(self.design_path)})
            if self.manifest.outlined_dispatches:
                placed = outlined.adapt_tile_panel(ir.parse(source), self.design)
                if image_program.has_host_operations(placed, self.design):
                    return self._program(placed, context, arguments, goldens, destination)
                source = ir.print_generic(placed)
            return self._image(source, context, arguments, goldens, destination)
        except FAILURES as error:
            return {"passed": False, "summary": str(error), "cycles": None}

    def _image(self, source, context, arguments, goldens, destination):
        with tempfile.TemporaryDirectory(prefix="merlin-image-grade-") as scratch:
            work = Path(scratch)
            candidate = work / "input.mlir"
            candidate.write_text(source)
            settings = work / "context.json"
            write_pretty_json(settings, context)
            built = work / "build" / "compiled"
            with cpu_pool.slot(label=f"compile {destination.name} image"):
                probe.compile(self.repo, candidate, built, context=settings, design=self.design_path,
                              timeout_s=self.timeout, sandbox=self.sandbox, deny=self.protected, scratch=built.parent)
            copied = destination / "compiled"
            shutil.copytree(built, copied, symlinks=True)
        receipt = copied / "compile.json"
        pinned = destination / "input.mlir"
        pinned.write_text(source)
        signature = emit_image_call(pinned, receipt, destination / "linked.mlir", design=self.design)
        image = load_image(receipt, self.design)
        if len(image.code) % 4:
            raise ValueError("a device image must contain complete 32-bit words")
        for index, (word,) in enumerate(struct.iter_unpack("<I", image.code)):
            instruction, _ = decode(self.design.isa["instructions"], word)
            if instruction in self.prohibited:
                raise ValueError(f"word {index}: {self.prohibited[instruction].why()}")
        with cpu_pool.slot(label=f"simulate {destination.name} image"):
            return self.checker.check(image, arguments, goldens, destination / "execution", runner=self.runner,
                                      runner_sha256=self.runner_sha256, interlocked=self.interlocked,
                                      timeout=self.timeout, design=self.design, signature=signature)

    def _program(self, module, context, arguments, goldens, destination):
        """Run the host part of a program on this machine and every group of its device calls as one image.

        The expected outputs of an image come from the arithmetic in its placed functions. The program goes on with them,
        so one wrong image does not hide the next one.
        """
        images = image_program.split(module, self.design)
        with cpu_pool.slot(label=f"compile {destination.name} host program"):
            host = image_program.link(module, images, destination / "host")
            references = [self.reference(ir.parse(image.interface), destination / image.symbol / "reference")
                          for image in images]
        runs = {}

        def device(index, values):
            expected, image = references[index](values), images[index]
            try:
                run = self._image(image.interface, context, values, expected, destination / image.symbol)
            except FAILURES as error:
                run = {"passed": False, "summary": str(error), "cycles": None}
            runs[image.symbol] = run
            return expected

        exact = host(arguments, device) == goldens
        failed = [f"{symbol}: {run['summary']}" for symbol, run in runs.items() if not run["passed"]]
        if not exact:
            failed.append("the program differs from the capture with exact images")
        return {"passed": not failed, "summary": "; ".join(failed) or f"exact with {len(runs)} device images",
                "cycles": None if failed else sum(run["cycles"] for run in runs.values()), "images": runs}

    def reference(self, module, directory):
        return image_program.link(image_program.on_host(module, self.design), (), directory)


def grade(repo, panel, design_path, adapter, runner, out, *, baseline=None, interlocked=False, timeout=120,
          sandbox=True, names=None):
    """Compile the programs of a panel and compare the results with the captures, byte by byte."""
    panel = Path(panel).resolve()
    record, cases = load_panel(panel)
    if record.get("design_sha256") != load_design(Path(design_path)).sha256:
        raise ValueError("the image panel belongs to another design")
    if sha256_file(Path(runner)) != record["runner_sha256"]:
        raise ValueError("image runner differs from the selected build pin")
    if names is not None:
        if unknown := set(names) - cases.keys():
            raise ValueError(f"no program {', '.join(sorted(unknown))}; the panel has {', '.join(cases)}")
        cases = {name: cases[name] for name in names}
    evaluator = Evaluator(repo, design_path, adapter, runner, out, interlocked=interlocked, timeout=timeout,
                          sandbox=sandbox, protected=(
                              panel, *((Path(baseline).parent,) if baseline else ()),
                              *(path for interface, bundle, _ in cases.values() for path in (interface, bundle))))
    results = {}
    for name, (interface, bundle, program) in cases.items():
        load_bundle(bundle).program(program)
        data = load_program(bundle, program, io_only=True)
        results[name] = evaluator.run(name, interface.read_text(), hooks.recipe_of(bundle),
                                      [value.tobytes() for value in data.arguments],
                                      [value.tobytes() for value in data.goldens])
    verdict = result_record(panel, evaluator.adapter, evaluator.runner_sha256, results, interlocked=interlocked)
    if baseline is not None:
        verdict["metrics"]["speedup"] = _speedup(json.loads(Path(baseline).read_text()), verdict)
    write_pretty_json(evaluator.out / "verification.json", verdict)
    return verdict


def draw_arguments(types, seed):
    """Random tensors for a program: integers of the whole range, and normal numbers from 1/8 to 4 with both signs."""
    import numpy as np
    from xdsl.dialects.builtin import IntegerType

    from merlin.contracts.numerics.data_format import BF16, E4M3, F16, F32

    formats, rng, values = {form.mlir: form for form in (E4M3, F16, BF16, F32)}, np.random.default_rng(seed), []
    for typ in types:
        element, shape = typ.element_type, typ.get_shape()
        if isinstance(element, IntegerType):
            values.append(rng.integers(0, 256, (*shape, element.width.data // 8), np.uint8).tobytes())
            continue
        form = formats.get(str(element))
        if form is None:
            raise ValueError(f"cannot draw random inputs of {element}")
        exponent = rng.integers(form.bias - 3, form.bias + 2, shape)
        codes = (rng.integers(0, 2, shape) << form.exponent_bits | exponent) << form.mantissa_bits
        codes |= rng.integers(0, 1 << form.mantissa_bits, shape)
        values.append(codes.astype(f"<u{form.bits // 8}").tobytes())
    return values


def try_program(repo, source, design_path, adapter, runner, out, *, seed=0, interlocked=False, timeout=120):
    """Compile and run a placed program that has no capture.

    Its inputs come from :func:`draw_arguments`, its expected outputs from the arithmetic in its placed functions.
    """
    from merlin.common.digest import canonical_sha256
    from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    evaluator = Evaluator(repo, design_path, adapter, runner, out, interlocked=interlocked, timeout=timeout)
    design, module = evaluator.design, ir.parse(source)
    outlined.verify(module, [design])
    body = {"schema": RECIPE_SET,
            "contracts": [reference_recipe(design, mapping) for mapping in virtual_tile_signatures(design)]}
    arguments = draw_arguments(ir.entry_function(module).function_type.inputs.data, seed)
    goldens = evaluator.reference(module, evaluator.out / "reference")(arguments)
    recipe = {"path": "", "sha256": canonical_sha256(body), "recipe": body}
    return evaluator.run("program", source, recipe, arguments, goldens)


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
