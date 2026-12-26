"""Grade device images from an OOT candidate with evaluator-owned code and captures."""

import json
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from multiprocessing import get_context
from pathlib import Path

from merlin.api import load_bundle
from merlin.common import cpu_pool
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa import decode
from merlin.contracts.isa.encoding import word_bits
from merlin.contracts.isa.operations import operations
from merlin.contracts.isa.policy import forbidden
from merlin.oot.grading import probe
from merlin.oot.grading import run as execution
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
DIFFERS = "the program differs from the capture with exact images"


def required_inputs(argv, cwd, *, defaults=INPUTS, subpaths=None):
    """Resolve explicit panel options and their environment fallbacks for the study doctor."""
    from merlin.common import paths

    def option(name):
        return argv[argv.index(name) + 1] if name in argv else None

    subpaths = subpaths or {}
    if "--operations" in argv:
        defaults = {name: variable for name, variable in defaults.items() if name != "panel"}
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


def _checker(path):
    """The evaluator's image checker. Its ``TIMING_SCOPE`` says what the ``cycles`` of its results count, if not those of the device."""
    source = spec_from_file_location("merlin_evaluator_image_checker", path)
    if source is None or source.loader is None:
        raise ValueError("expected a Python image checker")
    module = module_from_spec(source)
    source.loader.exec_module(module)
    return module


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


def create_panel(design_path, runner, cases, destination, *, placed_arithmetic=False, weight_layouts=None):
    """Write a device image panel for checked interfaces and their original captures.

    The expected results are those of the capture. With ``placed_arithmetic`` they come from the placed functions, for programs
    that PyTorch computes in more bits than the device has. Then only the inputs of a capture count.

    ``weight_layouts`` has the records of the weights that lowering transposed, by the name of the case
    (:class:`merlin.compiler.normalize.weights.WeightLayout`). The grader transposes the weights of the capture in the same way."""
    options = {"expected": "placed"} if placed_arithmetic else {}
    layouts = {name: {"weight_layouts": rows} for name, rows in (weight_layouts or {}).items() if rows}
    write_panel(IMAGE_PANEL, design_path, [(name, ir, bundle, program, options | layouts.get(name, {}))
                                           for name, ir, bundle, program in cases],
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


def difference(found, wanted, kind, tolerance=None):
    """What is wrong with an output of this tensor type, or None. ``found`` holds its bytes, row by row.

    ``wanted`` holds the exact bytes, or the numbers for a ``tolerance`` of each element, where NaN accepts anything. Bytes can have
    such a tolerance as well. The tolerance ``{"l2": t}`` is for the whole tensor (:class:`merlin.oot.grading.probe.Program`),
    without its infinite numbers and NaN, which have to be at the same places. The largest number counts as an infinite one.
    ``wanted`` can also be a tuple of exact bytes, and then every element has to be equal to that of one of them."""
    import numpy as np

    from merlin.verification.reference import storage_dtype

    dtype, shape = np.dtype(storage_dtype(str(kind.element_type))), kind.get_shape()
    if isinstance(wanted, tuple):
        words = np.frombuffer(found, f"V{dtype.itemsize}")
        others = [np.frombuffer(one, words.dtype) for one in wanted]
        right = np.logical_or.reduce([one == words for one in others])
        wanted = np.where(right, words, others[0]).tobytes()
    def clipped(values):
        import ml_dtypes

        if dtype.kind in "iu":
            return values.astype(float)
        largest = float(ml_dtypes.finfo(dtype).max)
        return np.clip(values.astype(float), -largest, largest)

    got, exact = np.frombuffer(found, dtype), isinstance(wanted, bytes) and "absolute" not in (tolerance or {})
    want = np.frombuffer(wanted, dtype) if isinstance(wanted, bytes) else np.asarray(wanted).ravel()
    if exact:
        wrong = np.frombuffer(found, f"V{got.itemsize}") != np.frombuffer(wanted, f"V{got.itemsize}")
    if exact and tolerance and got.dtype.kind in "fV":
        x, y = clipped(got), clipped(want)
        finite = np.isfinite(got.astype(float)) & np.isfinite(want.astype(float))
        wrong &= ~finite & (x != y) & ~(np.isnan(x) & np.isnan(y))
        off, size = np.linalg.norm((x - y)[finite]), np.linalg.norm(y[finite])
        if off > tolerance["l2"] * size:
            return f"{off / size if size else np.inf:.1%} away from the expected tensor, {tolerance['l2']:.1%} are allowed"
    if not exact:
        x, y = clipped(got), clipped(want)
        wrong = ~(np.abs(x - y) <= tolerance["relative"] * np.abs(y) + tolerance["absolute"]) & ~np.isnan(y)
    if not (places := np.flatnonzero(wrong)).size:
        return None
    first, where = places[0], [int(index) for index in np.unravel_index(places[0], shape)] if shape else []
    return (f"{places.size} of {got.size} elements differ, the first at {where}: {got[first]} "
            f"({found[first * got.itemsize:][:got.itemsize][::-1].hex()}) instead of {want[first]}")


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
        self.checker = _checker(self.adapter)
        self.controls = hooks.load(self.repo, self.manifest)
        self.prohibited = forbidden(self.design)
        self.interlocked, self.timeout, self.sandbox = interlocked, timeout, sandbox
        self.out.mkdir(parents=True, exist_ok=False)
        self.protected = (self.out, self.adapter.parent, self.runner.parent, *protected)

    def run(self, name, source, recipe, arguments, goldens=None, tolerance=None):
        """Run a placed program and compare its outputs with ``goldens``. A failure is a result, not an exception.

        Without ``goldens`` they come from the arithmetic in the placed functions, and a program with vector operations may be
        a little off (:data:`merlin.contracts.isa.realize.TOLERANCE`), as these operations are.

        If placed functions round in a way of the design (:mod:`merlin.compiler.interface.rounding`), the images are compared with
        that. ``goldens`` have to be the results of the program with the rounding of its source, bit for bit."""
        destination = self.out / name
        destination.mkdir()
        captured = None
        try:
            context = hooks.context(self.controls, recipe=recipe, designs={self.design.name: str(self.design_path)})
            if self.manifest.outlined_dispatches:
                placed = outlined.adapt_tile_panel(ir.parse(source), self.design)
                if not image_program.is_one_image(placed, self.design):
                    return self._program(placed, context, arguments, goldens, destination)
                source = ir.print_generic(placed)
                if goldens is not None and (written := self._as_written(placed)):
                    if written(arguments) != goldens:
                        raise ValueError(DIFFERS)
                    captured, goldens = goldens, None
            if goldens is None:
                goldens, tolerance = self.expected(ir.parse(source))
                goldens = goldens(arguments)
            result = self._image(source, context, arguments, goldens, destination, tolerance)
            return result if captured is None else result | {
                "summary": result["summary"] + self._distance(placed, captured, goldens)}
        except FAILURES as error:
            return {"passed": False, "summary": str(error), "cycles": None}

    def _image(self, source, context, arguments, goldens, destination, tolerance=None):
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
        bits = word_bits(self.design.isa["instructions"])
        if len(image.code) % (bits // 8):
            raise ValueError(f"a device image must contain complete {bits}-bit words")
        for index in range(len(image.code) * 8 // bits):
            word = int.from_bytes(image.code[index * bits // 8:(index + 1) * bits // 8], "little")
            try:
                instruction, _ = decode(self.design.isa["instructions"], word)
            except ValueError as error:
                raise ValueError(f"word {index} ({word:#x}): {error}") from None
            if instruction in self.prohibited:
                raise ValueError(f"word {index}: {self.prohibited[instruction].why()}")
        results = signature.outputs.data

        def judge(index, found):
            problem = difference(found, goldens[index], results[index], tolerance)
            return problem and f"output {index}: {problem}"

        with cpu_pool.slot(label=f"simulate {destination.name} image"):
            return self.checker.check(image, arguments, goldens, destination / "execution", judge=judge, runner=self.runner,
                                      runner_sha256=self.runner_sha256, interlocked=self.interlocked,
                                      timeout=self.timeout, design=self.design, signature=signature)

    def _program(self, module, context, arguments, goldens, destination):
        """Run the host part of a program on this machine and every group of its device calls as one image.

        The expected outputs of an image come from the arithmetic in its placed functions. The program goes on with them,
        so one wrong image does not hide the next one. The outputs of the program are compared if it has ``goldens``. If images round
        in a way of the design, the program runs once more for that, with the rounding of its source.
        """
        images = image_program.split(module, self.design)
        with cpu_pool.slot(label=f"compile {destination.name} host program"):
            host = image_program.link(module, images, destination / "host")
        placed, runs = [ir.parse(image.interface) for image in images], {}
        references, written = [self.expected(one) for one in placed], [self._as_written(one) for one in placed]

        def device(index, values):
            image, (reference, tolerance) = images[index], references[index]
            expected = reference(values)
            try:
                run = self._image(image.interface, context, values, expected, destination / image.symbol, tolerance)
            except FAILURES as error:
                run = {"passed": False, "summary": str(error), "cycles": None}
            runs[image.symbol] = run
            return expected

        outputs, note = host(arguments, device), ""
        if goldens is not None and any(written):
            note = self._distance(module, goldens, outputs)
            outputs = host(arguments, lambda index, values: (written[index] or references[index][0])(values))
        failed = [f"{symbol}: {run['summary']}" for symbol, run in runs.items() if not run["passed"]]
        if goldens is not None and outputs != goldens:
            failed.append(DIFFERS)
        return {"passed": not failed, "summary": ("; ".join(failed) or f"right with {len(runs)} device images") + note,
                "cycles": None if failed else sum(run["cycles"] for run in runs.values()), "images": runs}

    def expected(self, module):
        """A function for the results of a placed program without host operations, and how far off they may be."""
        import numpy as np

        from merlin.compiler.interface.product import evaluator
        from merlin.verification.reference import evaluate, storage_dtype

        types, on_arrays = ir.entry_function(module).function_type.inputs, evaluator(module, self.design)

        def results(arguments):
            values = [np.frombuffer(value, storage_dtype(str(kind.element_type))).reshape(kind.get_shape())
                      for value, kind in zip(arguments, types, strict=True)]
            return [value.tobytes() for value in evaluate(module, values, evaluate_bound=on_arrays)]

        return results, self._tolerance(module)

    def _as_written(self, module):
        """A function for the results of a placed program with the rounding of its source, or None if it has no other one."""
        written = outlined.as_written(module)
        return written and self.expected(written[0])[0]

    def _distance(self, module, goldens, outputs):
        """How far the outputs of a program are from the capture, as a part of a summary."""
        import numpy as np

        from merlin.verification.numerical import largest_difference
        from merlin.verification.reference import storage_dtype

        kinds = [storage_dtype(str(kind.element_type)) for kind in ir.entry_function(module).function_type.outputs]
        most = max(largest_difference(*(np.frombuffer(value, kind) for value in pair)) for *pair, kind in zip(
            goldens, outputs, kinds, strict=True))
        return f"; the outputs are up to {most:g} away from the capture, since the design rounds in its own way" if most else ""

    def _tolerance(self, module):
        """How far the results of a placed program may be off. Integers are exact, unless the design has a tolerance for an operation."""
        from xdsl.dialects.builtin import IntegerType

        from merlin.contracts.isa.realize import TOLERANCE

        rows = [row for row in outlined.dispatches(module) if row.is_operation]
        if not all(isinstance(kind.element_type, IntegerType) for kind in ir.entry_function(module).function_type.outputs):
            return {"l2": TOLERANCE} if rows else None
        records = operations(self.design.isa) if rows else {}
        names = [records[row.mapping]["tolerance"] for row in rows if "tolerance" in records.get(row.mapping, {})]
        return self.design.numerics["tolerances"][names[0]] if names else None


def _each(run, names):
    """The results by name. Several programs run at once, in forks of this process, since much of the work is reading IR."""
    names = list(names)
    jobs = execution.jobs_for(len(names))
    if jobs == 1:
        return {name: run(name) for name in names}
    with ProcessPoolExecutor(jobs, get_context("fork"), _inherit, (run,)) as pool:      # it notices when a process dies
        return dict(zip(names, pool.map(_inherited, names), strict=True))


def _inherit(run):
    global _run
    _run = run


def _inherited(name):
    return _run(name)


def grade(repo, panel, design_path, adapter, runner, out, *, baseline=None, interlocked=False, timeout=120,
          sandbox=True, names=None):
    """Compile the programs of a panel and compare the results with the captures, byte by byte. If operations round in a way of the
    design, the images are compared with that, and the captures with the program as it is written (:meth:`Evaluator.run`).

    The images of a panel with ``placed_arithmetic`` and those of a program with a host part have a tolerance if they contain
    operations of the ISA. It also holds for matrix products there. :func:`grade_operations` checks those exactly."""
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
    captures = {bundle: load_bundle(bundle) for bundle in {bundle for _, bundle, _ in cases.values()}}

    def run(name):
        interface, bundle, program = cases[name]
        captures[bundle].program(program)
        data, row = load_program(bundle, program, io_only=True), record["cases"][name]
        arguments = bind_layouts([WeightLayout.from_record(one) for one in row.get("weight_layouts", ())], data.arguments)
        return evaluator.run(name, interface.read_text(), hooks.recipe_of(bundle), [value.tobytes() for value in arguments],
                             None if row.get("expected") == "placed" else
                             [value.tobytes() for value in data.goldens])

    results = _each(run, cases)
    verdict = result_record(panel, evaluator.adapter, evaluator.runner_sha256, results, interlocked=interlocked)
    if baseline is not None:
        verdict["metrics"]["speedup"] = _speedup(json.loads(Path(baseline).read_text()), verdict)
    write_pretty_json(evaluator.out / "verification.json", verdict)
    return verdict


def grade_operations(repo, design_path, adapter, runner, out, *, count, seed=None, max_dim=0, only=(), baseline=None,
                     interlocked=False, timeout=120, sandbox=True):
    """Compile and run fresh programs of the ISA operations that the compiler declares
    (:mod:`merlin.oot.grading.operation_programs`). Matrix products have up to ``max_dim`` rows, columns and depth. ``only`` names
    the operations to draw from. ``baseline`` is the verdict of another compiler on the same programs, so it needs a ``seed``."""
    evaluator = Evaluator(repo, design_path, adapter, runner, out, interlocked=interlocked, timeout=timeout, sandbox=sandbox,
                          protected=(Path(baseline).parent,) if baseline else ())
    seed = probe.eval_seed(seed)
    manifest = evaluator.manifest
    if only:
        if missing := set(only) - set(manifest.isa_operations):
            raise ValueError(f"the compiler does not list {', '.join(sorted(missing))} under isa_operations")
        manifest = replace(manifest, isa_operations=tuple(only))
    programs = probe.draw(count, seed, kinds=("dispatch_operation",), unit=evaluator.design.name,
                          manifest=manifest, design=evaluator.design_path, max_dim=max_dim)
    drawn = {program.name: program for program in programs}

    def run(name):
        program = drawn[name]
        expected = [tuple(one.tobytes() for one in value) if isinstance(value, tuple) else
                    value if value.dtype == float else value.tobytes() for value in program.expected]
        return evaluator.run(name, program.text, None, [x.tobytes() for x in program.arguments], expected, program.tolerance)

    results = _each(run, drawn)
    verdict = result_record(None, evaluator.adapter, evaluator.runner_sha256, results, interlocked=interlocked) | {"seed": seed}
    verdict["panel_sha256"] = sha256_bytes(b"".join(
        part for program in programs for part in (program.text.encode(), *(value.tobytes() for value in program.arguments))))
    if baseline is not None:
        verdict["metrics"]["speedup"] = _speedup(json.loads(Path(baseline).read_text()), verdict)
    write_pretty_json(evaluator.out / "verification.json", verdict)
    return verdict


def draw_arguments(types, seed, scales=()):
    """Random tensors for a program: integers of the whole range, and normal numbers from 1/8 to 4 with both signs. Those of 32 bits are
    sums or biases, so they stay below a random power of two up to 2**24. ``scales`` has the largest number of each argument that is an
    FP32 scale for every kernel."""
    import numpy as np
    from xdsl.dialects.builtin import IntegerType

    from merlin.contracts.numerics.data_format import BF16, E4M3, F16, F32

    formats, rng, values = {form.mlir: form for form in (E4M3, F16, BF16, F32)}, np.random.default_rng(seed), []
    for place, typ in enumerate(types):
        element, shape = typ.element_type, typ.get_shape()
        if place in scales:
            values.append((scales[place] * 2.0 ** rng.uniform(-14, 0, shape)).astype("<f4").tobytes())
            continue
        if isinstance(element, IntegerType) and element.width.data == 32:
            limit = 1 << int(rng.integers(8, 25))
            values.append(rng.integers(-limit, limit, shape, "<i4").tobytes())
            continue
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
    from xdsl.ir import BlockArgument

    from merlin.contracts.isa.realize import Device

    evaluator = Evaluator(repo, design_path, adapter, runner, out, interlocked=interlocked, timeout=timeout)
    module = ir.parse(source)
    outlined.verify(module, [evaluator.design])
    largest = {offer.operation: offer.scale.max for offer in Device(evaluator.design).scaled if offer.per_channel}
    scales = {row.call.operands[-1].index: largest[row.mapping] for row in outlined.dispatches(module)
              if row.mapping in largest and isinstance(row.call.operands[-1], BlockArgument)}
    arguments = draw_arguments(ir.entry_function(module).function_type.inputs.data, seed, scales)
    return evaluator.run("program", source, None, arguments)


def result_record(panel, adapter, runner_sha256, results, *, interlocked):
    checks = [{"name": name, "passed": row["passed"], "detail": row["summary"]} for name, row in results.items()]
    timing = {name: row["cycles"] for name, row in results.items()}
    passed = sum(row["passed"] for row in checks)
    return {"passed": bool(checks) and passed == len(checks),
            "summary": f"{passed}/{len(checks)} programs of device images right and timed",
            "checks": checks, "metrics": {"cycles_by_program": timing, "timing_scope": getattr(_checker(adapter), "TIMING_SCOPE", "device"),
                                         "interlocked": interlocked,
                                         "engine_build": {"pinned": True, "binary_sha256": runner_sha256}},
            "cases": results, "panel_sha256": panel and sha256_file(panel), "checker_sha256": sha256_file(adapter),
               "runner_sha256": runner_sha256}
