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
from merlin.common import cpu_pool, paths
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.isa import decode, encode
from merlin.contracts.isa.policy import forbidden
from merlin.oot.grading import probe
from merlin.oot.repository import hooks
from merlin.oot.repository.manifest import load
from merlin.oot.repository.quantization import schemes_for
from merlin.runtime.device_image import emit_image_call, load_image
from merlin.verification.numerical import load_arguments, load_program

INPUTS = {name: f"MERLIN_IMAGE_{name.upper()}" for name in ("panel", "checker", "runner")}
IMAGE_PANEL = "merlin.oot.image_panel.v1"
RV64_PANEL = "merlin.oot.rv64_panel.v1"


def required_inputs(argv, cwd, *, defaults=INPUTS, subpaths=None):
    """Resolve explicit panel options and their environment fallbacks for the study doctor."""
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


def _speedup(baseline, verdict, *, min_case_speedup=None, check_only=()):
    for field in ("panel_sha256", "runner_sha256", "checker_sha256"):
        if baseline.get(field) != verdict[field]:
            raise ValueError(f"image baseline differs in {field}")
    previous, current = baseline["metrics"], verdict["metrics"]
    times = previous["cycles_by_program"]
    if (baseline["passed"] is not True or times.keys() != current["cycles_by_program"].keys()
            or any(type(value) is not int or value <= 0 for value in times.values())
            or any(previous[key] != current[key] for key in ("interlocked", "timing_scope"))):
        raise ValueError("image baseline needs complete exact timing under the same model settings")
    if not times.keys() - set(check_only):
        raise ValueError("paired timing needs at least one scored case")
    if not verdict["passed"]:
        return
    cycles = current["cycles_by_program"]
    if not cycles or any(type(value) is not int or value <= 0 for value in cycles.values()):
        raise ValueError("image speedup needs positive cycle counts for every program")
    ratios = {name: times[name] / value for name, value in cycles.items() if name not in check_only}
    current.update(baseline_cycles_by_program=times, speedup_by_program=ratios,
                   speedup=math.exp(math.fsum(map(math.log, ratios.values())) / len(ratios)))
    if min_case_speedup is not None:
        from merlin.oot.grading.panel import _case_floor

        _case_floor(verdict, list(ratios), min_case_speedup)


def check_split(development, qualification, *, schema=IMAGE_PANEL):
    """Require two panels with independent input captures and a shared timing model."""
    public, dev = load_panel(development, schema=schema)
    private, held = load_panel(qualification, schema=schema)
    if any(public.get(key) != private.get(key) for key in ("design_sha256", "runner_sha256", "facts_sha256")):
        raise ValueError("image panels select different designs, runners or RTL facts")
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
        _check_facts(record, environment.get("MERLIN_RTL_FACTS"))
        if record["runner_sha256"] != runner:
            raise ValueError(f"{path}: image runner no longer matches the panel")
        if baseline := environment.get(variable):
            pending = {name: {"passed": False, "summary": "pending", "cycles": None} for name in cases}
            verdict = result_record(path, adapter, runner, pending, interlocked=False)
            _speedup(json.loads(Path(baseline).read_text()), verdict, check_only=check_only_cases(record))


def check_only_cases(record):
    """Programs required for correctness whose time is excluded from optimization."""
    return {name for name, row in record.get("cases", {}).items() if row.get("check_only") is True}


def timing_facts(design):
    """Bind the same RTL facts for prepared and generated timing probes."""
    if design.software.get("timing", {}).get("register_holds"):
        facts = paths.env("MERLIN_RTL_FACTS")
        if not facts:
            raise ValueError("a timed image panel requires MERLIN_RTL_FACTS")
        return sha256_file(Path(facts) / "facts.json")
    return None


def _check_facts(record, directory):
    if "facts_sha256" in record and (
            not directory or sha256_file(Path(directory) / "facts.json") != record["facts_sha256"]):
        raise ValueError("MERLIN_RTL_FACTS must match the RTL facts used to prepare the image panel")


def create_panel(design_path, runner, cases, destination, *, facts_sha256=None, programs=False, split_before=None,
                 check_panels=()):
    """Pin the lowering and any extra image cuts for fixed-placement program comparisons."""
    rows, cuts = [], dict(split_before or {})
    for name, interface, bundle, program in cases:
        options = {}
        if programs:
            options["lowering_sha256"] = sha256_file(Path(interface).with_name("lowering.json"))
            if name in cuts:
                options["split_before"] = list(cuts.pop(name))
        rows.append((name, interface, bundle, program, options))
    if cuts:
        raise ValueError("image cuts require a selected program case")
    runner_sha256 = sha256_file(runner)
    if check_panels:
        design = load_design(design_path)
        facts_sha256 = facts_sha256 or timing_facts(design)
        for path in check_panels:
            record, checked = load_panel(path)
            if (record["design_sha256"] != design.sha256 or record["runner_sha256"] != runner_sha256
                    or record.get("facts_sha256") != facts_sha256):
                raise ValueError("correctness panel selects a different design, runner or RTL facts")
            for name, case in checked.items():
                rows.append((name, *case, {**record["cases"][name], "check_only": True}))
    write_panel(IMAGE_PANEL, design_path, rows, destination, runner_sha256=runner_sha256,
                **({"facts_sha256": facts_sha256} if facts_sha256 else {}))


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
    design = load_design(design_path)
    if schema == IMAGE_PANEL and "facts_sha256" not in metadata:
        if facts := timing_facts(design):
            metadata["facts_sha256"] = facts
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_pretty_json(destination, {**metadata, "schema": schema, "cases": entries,
                                    "design_sha256": design.sha256})


def grade(repo, panel, design_path, adapter, runner, out, *, baseline=None, min_case_speedup=None,
          interlocked=False, timeout=120, names=None):
    panel = Path(panel).resolve()
    record, cases = load_panel(panel)
    if names is not None:
        if not names or len(names) != len(set(names)) or set(names) - cases.keys():
            raise ValueError("select distinct names from the bound image panel")
        if baseline is not None:
            raise ValueError("paired timing requires the entire panel")
        cases = {name: cases[name] for name in names}

    def inputs(bundle, program):
        load_bundle(bundle).program(program)
        return load_program(bundle, program, io_only=True), hooks.recipe_of(bundle)

    return grade_cases(repo, panel, design_path, adapter, runner, out, record, cases, inputs,
                       baseline=baseline, min_case_speedup=min_case_speedup, interlocked=interlocked, timeout=timeout)


def _checked_run(run, image, goldens, runner_sha256, interlocked):
    """Require the same execution evidence for standalone and connected device images."""
    if (not isinstance(run, dict) or type(run.get("passed")) is not bool
            or not isinstance(run.get("summary"), str)):
        raise ValueError("expected an image checker verdict")
    if not run["passed"]:
        return {**run, "cycles": None}
    if (run.get("memory_exact") is not True or run.get("timing_scope") != "device"
            or type(run.get("cycles")) is not int or run["cycles"] <= 0
            or run.get("completed", True) is not True or run.get("interlocked", interlocked) is not interlocked):
        raise ValueError("passing images need exact memory and positive device cycles under the selected issue mode")
    pins = {"runner_sha256": runner_sha256, "compile_sha256": image.compile_sha256,
            "image_sha256": sha256_bytes(image.code), "golden_sha256": [sha256_bytes(data) for data in goldens]}
    for key, value in pins.items():
        if key in run and run[key] != value:
            raise ValueError(f"image checker disagrees with {key}")
    if run.get("actual_memory_sha256") != run.get("expected_memory_sha256"):
        raise ValueError("image checker reported unequal memory digests")
    return run


def grade_cases(repo, panel, design_path, adapter, runner, out, record, cases, inputs, *,
                baseline=None, min_case_speedup=None, interlocked=False, timeout=120):
    """Shared image checks for a captured workload or freshly generated evaluator inputs."""
    if min_case_speedup is not None and (
        not math.isfinite(min_case_speedup) or min_case_speedup <= 0 or baseline is None
    ):
        raise ValueError("a per-case speedup floor requires a positive finite value and complete paired timing")
    repo, out = Path(repo).resolve(), Path(out).resolve()
    design_path = Path(design_path).resolve(strict=True)
    design = load_design(design_path)
    prohibited = forbidden(design)
    manifest = load(repo)
    if record.get("design_sha256") != design.sha256 or design.name != manifest.target:
        raise ValueError("image panel, compiler and spec name different targets")
    schemes = schemes_for(repo, design)
    adapter, runner = (Path(path).resolve(strict=True) for path in (adapter, runner))
    if adapter.is_relative_to(repo) or runner.is_relative_to(repo):
        raise ValueError("the checker and runner must belong to the evaluator")
    runner_sha256 = record["runner_sha256"]
    if sha256_file(runner) != runner_sha256:
        raise ValueError("image runner differs from the selected build pin")
    target = None
    if design.software.get("timing", {}).get("register_holds") and "facts_sha256" not in record:
        raise ValueError("a timed image panel must pin its RTL facts")
    if "facts_sha256" in record:
        from merlin.contracts.isa.command_binding import load_command_binding
        from merlin.tools.cca.images import raw_image
        from merlin.tools.cca.word_image import check_image

        facts = paths.env("MERLIN_RTL_FACTS")
        _check_facts(record, facts)
        target = load_command_binding(design_path, Path(facts))
    specification = spec_from_file_location("merlin_evaluator_image_checker", adapter)
    if specification is None or specification.loader is None:
        raise ValueError("expected a Python image checker")
    module = module_from_spec(specification)
    specification.loader.exec_module(module)
    out.mkdir(parents=True, exist_ok=False)
    protected = (out, panel, adapter.parent, runner.parent,
                 *((Path(baseline).parent,) if baseline else ()),
                 *(path for interface, bundle, _ in cases.values() for path in (interface.parent, bundle)))

    def run_image(text, destination, recipe, arguments, goldens):
        name = destination.name
        with tempfile.TemporaryDirectory(prefix="merlin-image-grade-") as scratch:
            work = Path(scratch)
            source = work / "input.mlir"
            source.write_text(text)
            pinned = destination / "input.mlir"
            shutil.copyfile(source, pinned)
            built = work / "build" / "compiled"
            with (hooks.context_file(repo, manifest, recipe=recipe, design=design_path, source=source,
                                     directory=work) as settings, cpu_pool.slot(label=f"compile {name} image")):
                schedule = json.loads(settings.read_text()).get("program_schedule")
                probe.compile(repo, source, built, context=settings, design=design_path, timeout_s=timeout, sandbox=True,
                              deny=protected, scratch=built.parent)
            copied = destination / "compiled"
            shutil.copytree(built, copied, symlinks=True)
            receipt = copied / "compile.json"
            signature = emit_image_call(pinned, receipt, destination / "linked.mlir", design=design)
            image = load_image(receipt, design)
            if len(image.code) % 4:
                raise ValueError("a device image must contain complete 32-bit words")
            for index, (word,) in enumerate(struct.iter_unpack("<I", image.code)):
                instruction, fields = decode(design.isa["instructions"], word)
                # Decoding identifies a word even when its operands violate a field's alignment.
                encode(design.isa["instructions"], instruction, fields)
                if instruction in prohibited:
                    raise ValueError(f"word {index}: {prohibited[instruction].why()}")
            if target:
                program_image = raw_image(copied / image.record["device_image"]["path"], image.code)
                check_image(program_image, target, design, mappings=image.mappings, interlocked=interlocked,
                            ports=image.abi, signature=signature, program_schedule=schedule)
        with cpu_pool.slot(label=f"simulate {name} image"):
            expected = [value.tobytes() for value in goldens]
            run = module.check(image, [value.tobytes() for value in arguments], expected, destination / "execution",
                               runner=runner, runner_sha256=runner_sha256, interlocked=interlocked,
                               timeout=timeout, design=design, signature=signature)
            return _checked_run(run, image, expected, runner_sha256, interlocked)

    results = {}
    for name, (interface, bundle, program) in cases.items():
        destination = out / name
        destination.mkdir()
        try:
            data, recipe = inputs(bundle, program)
            if problems := hooks.admit_recipe(schemes, recipe):
                raise hooks.HookRefusal(problems)
            text = interface.read_text()
            if manifest.outlined_dispatches:
                placed = outlined.adapt_tile_panel(ir.parse(text), design)
                text = ir.print_generic(placed)
            case = record.get("cases", {}).get(name, {})
            lowering = case.get("lowering_sha256")
            if "split_before" in case and (not lowering or not isinstance(case["split_before"], list)):
                raise ValueError("expected a list of image cuts for a checked program")
            if lowering:
                if not manifest.outlined_dispatches:
                    raise ValueError("program panels require a placed compiler with outlined dispatches")
                arguments = _bound_inputs(interface, lowering, bundle, program, data.arguments)
                results[name] = _program(text, design, destination, recipe, arguments, data.goldens, run_image,
                                         split_before=case.get("split_before", ()))
            else:
                results[name] = run_image(text, destination, recipe, data.arguments, data.goldens)
        except (OSError, ValueError, RuntimeError, KeyError, StopIteration, subprocess.TimeoutExpired) as exc:
            results[name] = {"passed": False, "summary": str(exc), "cycles": None}
    verdict = result_record(panel, adapter, runner_sha256, results, interlocked=interlocked)
    checks = check_only_cases(record).intersection(results)
    if checks:
        verdict["metrics"]["check_only"] = sorted(checks)
    if baseline is not None:
        _speedup(json.loads(Path(baseline).read_text()), verdict, min_case_speedup=min_case_speedup,
                 check_only=checks)
    write_pretty_json(out / "verification.json", verdict)
    return verdict


def _bound_inputs(interface, digest, bundle, name, arguments):
    from merlin.compiler.normalize.weights import WeightLayout, bind_layouts

    path = interface.with_name("lowering.json")
    if sha256_file(path) != digest:
        raise ValueError("the program lowering changed after panel creation")
    record = json.loads(path.read_bytes())
    files = load_bundle(bundle).program(name).record["files"]
    if (record["program"] != name or record["interface"]["sha256"] != sha256_file(interface)
            or record["source"]["model.mlir"] != files["model.mlir"]["sha256"] or not record["check"]["final"]["ok"]):
        raise ValueError("the checked lowering does not match the program and interface")
    return bind_layouts([WeightLayout.from_record(row) for row in record["normalized"]["weight_layouts"]], arguments)


def _program(text, design, destination, recipe, arguments, goldens, run_image, *, split_before=()):
    """Check every image before using its exact oracle bytes. Only the device is timed here."""
    from merlin.oot.placement import PlacedProgram
    from merlin.oot.repository.dispatch_checks import verify_image_graph
    from merlin.runtime.device_image import link_runtime_calls
    from merlin.verification import reference

    placed = PlacedProgram(text, design)
    selection = placed.adjacent_images(split_before=split_before)
    if not selection:
        raise ValueError("the program has no device dispatch")
    graph, slices, hosts = placed.image_graph(selection)
    runs, bindings = {}, {}

    def call(op, env):
        symbol = op.callee.root_reference.data
        inputs = [env[id(operand)] for operand in op.operands]
        if symbol in hosts:
            return reference.evaluate(ir.parse(hosts[symbol]), inputs)
        source = slices[symbol]
        expected = reference.evaluate(ir.parse(source), inputs)
        folder = destination / symbol
        folder.mkdir()
        run = run_image(source, folder, recipe, inputs, expected)
        if not run["passed"]:
            raise ValueError(f"{symbol}: {run['summary']}")
        runs[symbol] = run
        bindings[symbol] = folder / "input.mlir", folder / "compiled/compile.json"
        return expected

    module = ir.parse(graph)
    actual = reference.evaluate(module, arguments, evaluate_bound=call)
    if any(x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes()
           for x, y in zip(actual, goldens, strict=True)):
        raise ValueError("the image graph differs from the quantized PyTorch capture")
    linked = destination / "linked.mlir"
    link_runtime_calls(module, bindings, linked, design=design)
    assembly = verify_image_graph(text, selection, linked, design=design, program=placed)
    write_pretty_json(destination / "assembly.json", assembly)
    return {"passed": True, "summary": f"{len(runs)} exact images, {len(hosts)} untimed host regions",
            "cycles": sum(row["cycles"] for row in runs.values()), "timing_scope": "device",
            "dispatches": len(placed.dispatches), "host_regions": len(hosts), "images": runs}


def result_record(panel, adapter, runner_sha256, results, *, interlocked):
    checks = [{"name": name, "passed": row["passed"], "detail": row["summary"]} for name, row in results.items()]
    timing = {name: row["cycles"] for name, row in results.items()}
    profiles = {name: row["profile"] for name, row in results.items()
                if row["passed"] and isinstance(row.get("profile"), dict)}
    passed = sum(row["passed"] for row in checks)
    programs = any("images" in row for row in results.values())
    label = "programs exact with device timing" if programs else "device images exact and timed"
    return {"passed": bool(checks) and passed == len(checks),
            "summary": f"{passed}/{len(checks)} {label}",
            "checks": checks, "metrics": {"cycles_by_program": timing, "timing_scope": "device",
                                         "interlocked": interlocked,
                                         "engine_build": {"pinned": True, "binary_sha256": runner_sha256},
                                         **({"profile_by_program": profiles} if profiles else {})},
            "cases": results, "panel_sha256": sha256_file(panel), "checker_sha256": sha256_file(adapter),
               "runner_sha256": runner_sha256}
