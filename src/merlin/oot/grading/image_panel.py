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
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_word_stream
from merlin.contracts.isa import decode
from merlin.contracts.isa.policy import forbidden
from merlin.oot.grading import probe
from merlin.oot.grading.run import geomean
from merlin.oot.repository import hooks
from merlin.oot.repository.forms import forms_of
from merlin.oot.repository.manifest import ENCODED_ISA, IFACE, load
from merlin.runtime.device_image import emit_image_call, load_image
from merlin.verification.numerical import load_arguments, load_program

IMAGE_PANEL = "merlin.oot.image_panel.v1"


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
    for member in record.get("evidence", []):
        _file(path.parent, member)
    cases, captures = {}, {}
    for name, row in record["cases"].items():
        if "score_group" in row and (not isinstance(row["score_group"], str) or not row["score_group"]):
            raise ValueError("a workload score group needs a nonempty name")
        if "useful_macs" in row and (type(row["useful_macs"]) is not int or row["useful_macs"] <= 0):
            raise ValueError("expected a positive count of useful MACs")
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"invalid image panel case name {name!r}")
        manifest = _file(path.parent, row["bundle"])
        if manifest.name != "bundle.json":
            raise ValueError("the pinned capture must be its bundle.json")
        bundle = manifest.parent
        if bundle not in captures:
            captures[bundle] = load_bundle(bundle)
            hooks.recipe_of(bundle)
        captures[bundle].program(row["program"])
        if "plan" in row:
            _file(path.parent, row["plan"])
        cases[name] = (_file(path.parent, row["interface"]), bundle, row["program"])
    return record, cases


def _score_groups(entries):
    groups = {}
    for name, row in entries.items():
        if "score_group" in row:
            groups.setdefault(row["score_group"], []).append(name)
    return groups


def _group_times(times, groups):
    return {key: sum(times[name] for name in group) for key, group in groups.items()}


def _focus(metrics, groups):
    """Use Merlin's per-program metrics for scored workloads. Keep raw times for every control."""
    metrics["scored_programs"] = groups
    profiles = metrics["profile_by_program"]
    # A multi-image graph gets one vote but keeps each image's scheduling feedback.
    metrics["profile_by_program"] = {
        key: {name: profiles[name] for name in group if name in profiles}
        for key, group in groups.items() if any(name in profiles for name in group)
    }
    times = metrics["cycles_by_case"]
    complete = {key: group for key, group in groups.items() if all(times.get(name) for name in group)}
    metrics["cycles_by_program"] = grouped = _group_times(times, complete)
    if metrics["cycles"] is not None:
        metrics["cycles"] = geomean(grouped.values())
        metrics["total_cycles"] = sum(grouped.values())


def _speedup(baseline, verdict, cases, entries):
    for field in ("panel_sha256", "runner_sha256", "checker_sha256"):
        if baseline.get(field) != verdict[field]:
            raise ValueError(f"image baseline differs in {field}")
    previous, current = baseline["metrics"], verdict["metrics"]
    if baseline["passed"] is not True or any(previous[key] != current[key] for key in ("interlocked", "timing_scope")):
        raise ValueError("image baseline needs complete exact timing under the same model settings")
    if not verdict["passed"]:
        return None
    times, measured = previous["cycles_by_case"], current["cycles_by_case"]
    for panel in (times, measured):
        if set(panel) != set(cases) or any(type(v) is not int or v <= 0 for v in panel.values()):
            raise ValueError("expected positive timings for every image panel case")
    groups = _score_groups(entries)
    if not groups:
        # For a placement study freeze one baseline winner per captured program.
        winners = {}
        for name, (_, bundle, program) in cases.items():
            key = bundle, program
            if key not in winners or (times[name], name) < (times[winners[key]], winners[key]):
                winners[key] = name
        groups = {name: [name] for name in winners.values()}
    _focus(current, groups)
    base = _group_times(times, groups)
    current["baseline_cycles_by_program"] = base
    current["baseline_cycles"] = geomean(base.values())
    gains = {key: value / current["cycles_by_program"][key] for key, value in base.items()}
    current["speedup_by_program"] = gains
    # Keep full precision for the promotion threshold.
    return math.exp(math.fsum(math.log(value) for value in gains.values()) / len(gains))


def check_split(development, qualification, *, schema=IMAGE_PANEL):
    """Require two panels with independent input captures and a shared timing model."""
    public, dev = load_panel(development, schema=schema)
    private, held = load_panel(qualification, schema=schema)
    if any(public.get(key) != private.get(key) for key in ("design_sha256", "runner_sha256", "workload")):
        raise ValueError("image panels select different designs, runners or workloads")

    def roster(panel, cases):
        from merlin.compiler.frontend import ir
        from merlin.compiler.interface.tiles import REUSE

        keys = {}
        for name, (interface, bundle, program) in cases.items():
            row = panel["cases"][name]
            # Edge IDs are bound to the source capture, which changes on the held-out split.
            module = ir.parse(interface.read_text())
            edges = module.attributes.pop(REUSE, ())
            selection = [{k: v for k, v in edge.data.items() if k != "id"} for edge in edges]
            recipe = hooks.recipe_of(bundle) or {}
            keys[name] = (program, row.get("graph", False), row.get("score_group"), row.get("useful_macs"),
                          "plan" in row, ir.print_generic(module), selection, recipe.get("sha256"))
        return keys

    if roster(public, dev) != roster(private, held):
        raise ValueError("development and qualification image panels differ in required cases")
    seen = {(bundle, program) for _, bundle, program in dev.values()}
    held_captures = {(bundle, program) for _, bundle, program in held.values()}
    if seen & held_captures:
        raise ValueError("development and qualification image panels share a capture")

    def fingerprints(captures):
        return {tuple(sha256_bytes(value.tobytes()) for value in load_arguments(load_bundle(bundle).program(name)))
                for bundle, name in captures}

    if fingerprints(seen) & fingerprints(held_captures):
        raise ValueError("development and qualification image panels share input bytes")


def create_panel(design_path, runner, cases, destination):
    """Write a device image panel for checked interfaces and their original captures."""
    write_panel(IMAGE_PANEL, design_path, [(name, ir, bundle, program, {}) for name, ir, bundle, program in cases],
                destination, runner_sha256=sha256_file(runner))


def _check_selection(design, capture, program, plan_path, interface):
    """Replay once before sealing the panel. Grading needs only the pinned files."""
    from merlin.compiler.pipeline import load_plan, lower, selected_plan

    plan = load_plan(plan_path)
    recipe = hooks.recipe_of(capture.path)
    ordered = plan["placement"].get("execution") == "ordered"
    mappings = {design.name: tuple(design.software["mappings"])} if ordered else None
    results = lower(capture, [design], plan, check_level="none", ordered_mappings=mappings,
                    tile_recipe=recipe["recipe"] if recipe else None)
    searches = [result.dispatch_search for result in results]
    if not all(searches) or selected_plan(plan, searches) != plan:
        raise ValueError("image panel requires a fully selected placement plan")
    text = Path(interface).read_text()
    if not any(result.name == program and result.text == text for result in results):
        raise ValueError("image interface differs from the selected placement plan")


def panel_member(root, path):
    """Bind a checked artifact relative to its panel so a prepared kit can move."""
    from os.path import relpath

    path = Path(path).resolve(strict=True)
    return {"path": relpath(path, root), "sha256": sha256_file(path)}


def write_panel(schema, design_path, cases, destination, *, evidence=(), **metadata):
    """Pin checked interfaces and PyTorch capture manifests in a paired panel."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)

    def member(path):
        return panel_member(destination.parent, path)

    if not cases:
        raise ValueError("a grading panel needs at least one checked interface")
    design = load_design(design_path)
    entries = {}
    for name, interface, bundle, program, options in cases:
        if name in entries or not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"invalid or duplicate panel case {name!r}")
        capture = load_bundle(bundle)
        capture.program(program)
        if "plan" in options:
            _check_selection(design, capture, program, options["plan"], interface)
            options = {**options, "plan": member(options["plan"])}
        entries[name] = {**options, "interface": member(interface), "bundle": member(capture.path / "bundle.json"),
                         "program": program}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if evidence:
        metadata["evidence"] = [member(path) for path in evidence]
    write_pretty_json(destination, {**metadata, "schema": schema, "cases": entries,
                                    "design_sha256": design.sha256})


def compile_image(repo, interface, design, destination, context, protected, timeout):
    """Compile the exact selected MLIR in isolation and validate its typed image and physical ISA."""
    manifest = load(repo)
    prohibited = forbidden(design)
    if manifest.input != IFACE or manifest.target != design.name or manifest.output != ENCODED_ISA:
        raise ValueError("image compilation requires the selected merlin_iface to encoded_isa target")
    for row in forms_of(interface.read_text()):
        if row["form"] not in manifest.accepts or ("mapping" in row and row["mapping"] not in manifest.tile_mappings):
            raise ValueError(f"unsupported interface form or mapping: {row}")
    with tempfile.TemporaryDirectory(prefix="merlin-image-grade-") as scratch:
        work = Path(scratch)
        source = work / "input.mlir"
        source.write_bytes(interface.read_bytes())
        settings = work / "context.json"
        write_pretty_json(settings, context)
        built = work / "build" / "compiled"
        with cpu_pool.slot(label=f"compile {destination.name} image"):
            probe.compile(repo, source, built, context=settings, timeout_s=timeout, sandbox=True,
                          deny=protected, scratch=built.parent)
        copied = destination / "compiled"
        shutil.copytree(built, copied, symlinks=True)
        receipt = copied / "compile.json"
        signature = emit_image_call(interface, receipt, destination / "linked.mlir", design=design)
        image = load_image(receipt, design)
        stage = copied / image.record["stages"][-1]["ir"]
        if (image.record["artifact"] != image.record["device_image"]["path"]
                or image.record["abi"] != image.abi["schema"]
                or image.record["device_image"]["word_count"] * 4 != len(image.code)
                or len(image.code) > design.software["configuration"]["imem_bytes"]
                or encode_word_stream(design, stage.read_text()) != image.code):
            raise ValueError("image differs from its ISA stage or device ABI")
        if len(image.code) % 4:
            raise ValueError("expected an image of complete 32-bit instruction words")
        for index, (word,) in enumerate(struct.iter_unpack("<I", image.code)):
            instruction, _ = decode(design.isa["instructions"], word)
            if instruction in prohibited:
                raise ValueError(f"word {index}: {prohibited[instruction].why()}")
    return image, signature


def grade(repo, panel, design_path, adapter, runner, out, *, baseline=None, interlocked=False, timeout=120,
          graph=None, compare_images=None, publish=True, deny=()):
    repo, panel, out = (Path(path).resolve() for path in (repo, panel, out))
    design_path = Path(design_path).resolve(strict=True)
    design = load_design(design_path)
    manifest = load(repo)
    if manifest.input != IFACE:
        raise ValueError("image panels require a placed merlin_iface compiler")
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
    if controls.problems:
        raise hooks.HookRefusal([f"{code}: {message}" for code, message in controls.problems])
    out.mkdir(parents=True, exist_ok=False)
    protected = (out, panel.parent, adapter.parent, runner.parent, *deny,
                 *((Path(baseline).parent,) if baseline else ()),
                 *(path for interface, bundle, _ in cases.values() for path in (interface, bundle)))
    results = {}
    for name, (interface, bundle, program) in cases.items():
        destination = out / name
        destination.mkdir()
        try:
            recipe = hooks.recipe_of(bundle)
            if problems := hooks.admit_recipe(controls.schemes, recipe):
                raise hooks.HookRefusal(problems)
            data = load_program(bundle, program, io_only=True)
            # The driver receives the recipe inline. Keep split names and private paths outside the compiler.
            if recipe is not None:
                recipe = {**recipe, "path": "recipe.json"}
            context = hooks.context(controls, recipe=recipe, designs={design.name: str(design_path)})
            if record["cases"][name].get("graph"):
                if graph is None or interlocked:
                    raise ValueError("selected dispatches require a graph evaluator in strict mode")
                results[name] = graph(name, interface, data, destination, context, protected, timeout)
                continue
            compile_group = partial(compile_image, repo, design=design, context=context,
                                    protected=protected, timeout=timeout)
            image, signature = compile_group(interface, destination=destination)
            with cpu_pool.slot(label=f"simulate {name} image"):
                results[name] = module.check(image, [value.tobytes() for value in data.arguments],
                                             [value.tobytes() for value in data.goldens], destination / "execution",
                                             runner=runner, runner_sha256=runner_sha256, interlocked=interlocked,
                                             timeout=timeout, design=design, signature=signature,
                                             interface=interface)
            # Compare only after the original placement qualifies. Keep its score unchanged.
            if compare_images and results[name]["passed"]:
                compare_images(name, interface, data, destination, (image, signature), compile_group, timeout)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration, subprocess.TimeoutExpired) as exc:
            results[name] = {"passed": False, "summary": str(exc), "cycles": None}
    for name, row in results.items():
        if row["passed"] and (type(row.get("cycles")) is not int or row["cycles"] <= 0):
            row.update(passed=False, summary="missing positive device cycle count", cycles=None)
        if row["passed"] and "useful_macs" in record["cases"][name]:
            row.setdefault("profile", {})["useful_macs"] = record["cases"][name]["useful_macs"]
    verdict = result_record(panel, adapter, runner_sha256, results, interlocked=interlocked)
    if baseline is not None:
        verdict["metrics"]["speedup"] = _speedup(json.loads(Path(baseline).read_text()), verdict, cases, record["cases"])
    elif groups := _score_groups(record["cases"]):
        _focus(verdict["metrics"], groups)
    if publish:
        write_pretty_json(out / "verification.json", verdict)
    return verdict


def result_record(panel, adapter, runner_sha256, results, *, interlocked):
    checks = [{"name": name, "passed": row["passed"], "detail": row["summary"]} for name, row in results.items()]
    timing = {name: row["cycles"] for name, row in results.items()}
    passed = sum(row["passed"] for row in checks)
    profiles = {name: row["profile"] for name, row in results.items() if row["passed"] and row.get("profile")}
    exact = bool(checks) and passed == len(checks)
    return {"passed": exact,
            "summary": f"{passed}/{len(checks)} programs exact and timed",
            "checks": checks, "metrics": {"cycles_by_case": timing, "timing_scope": "device",
                                         "cycles_by_program": {k: t for k, t in timing.items() if t},
                                         "cycles": geomean(timing.values()) if exact else None,
                                         "total_cycles": sum(timing.values()) if exact else None,
                                         "profile_by_program": profiles,
                                         "interlocked": interlocked,
                                         "engine_build": {"pinned": True, "sha256": runner_sha256}},
            "cases": results, "panel_sha256": sha256_file(panel), "checker_sha256": sha256_file(adapter),
            "runner_sha256": runner_sha256}
