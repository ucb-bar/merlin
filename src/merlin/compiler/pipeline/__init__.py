"""From a model2MLIR bundle to placed MLIR, including the phases a plan steers and the checks.

    lowered = lower(bundle, [load_design(spec)], plan)     # one Lowered per program
    write(lowered, out)                                    # interface.mlir, placement.json, lowering.json

The phases run in this order, always:

==============  ==============================================================  ===============
phase           what it does                                                    decided by
==============  ==============================================================  ===============
intake          admit and prepare the bundle (``merlin.compiler.frontend``)      Merlin
round           the sums of a matmul are rounded where its unit rounds them     Merlin, from the design
normalize       exact cleanup every program receives (``merlin.compiler.normalize``)  Merlin
transform       exact library passes from ``TRANSFORMS``                        the plan: which, order, options
cleanup         unread values, duplicate work and loop-invariant host scalars   Merlin
place           legal alternatives per site, per unit                           Merlin (legality), the plan (choice)
materialize     each placed region becomes a dispatch; residency intent         Merlin
emit            the interface rules (``merlin.compiler.interface.verify``)             Merlin
check           independent interpreter: bit-exact with the rounded program     Merlin
==============  ==============================================================  ===============

Only ``round`` changes numbers. Its outputs are compared with those of PyTorch, within a tolerance. All later phases keep every
bit of the program that it returns, which is the prepared one if nothing was rounded.

A plan (``merlin.plan``) is data an agent experiment or a person writes; it cannot add a
phase, skip one, or choose an alternative that legality did not offer::

    {"schema": "merlin.plan",
     "transforms": [{"pass": "layout.propagate", "options": {"pointwise_only": true}}],
     "placement": {"units": ["npu"], "prefer": "largest", "shared_operands": false, "sites": {}},
     "why": "free text, recorded"}
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.fusion import live_contractions

if TYPE_CHECKING:
    from merlin.compiler.schedule.program import ProgramSchedule

SCHEMA = "merlin.plan"
PHASES = ("intake", "round", "normalize", "transform", "cleanup", "place", "materialize", "emit", "check")
CHECKS = ("final", "each", "none")


class PlanError(ValueError):
    """A plan that names something the pipeline does not offer."""


class ContractionHidden(ValueError):
    """A transform result in which fewer contractions are recognized than before it ran."""


def _keep_contractions(before, module):
    """The live contractions of a transform result; refuse it if any of ``before`` is gone.

    Transforms do not see the target, so they keep contractions recognizable and leave
    adjacent permutations to placement (rule and cost heuristic:
    ``merlin.compiler.normalize.fusion.contraction``). This check holds every transform,
    including future ones, to that rule; a refused transform is declined like one over
    budget and the previous module is kept."""
    after = live_contractions(ir.entry_function(module))
    lost = before - after
    if lost:
        names = sorted(str(name) for name in lost if name is not None)
        listed = f": {', '.join(names[:5])}{', ...' if len(names) > 5 else ''}" if names else ""
        raise ContractionHidden(f"hides {sum(lost.values())} contraction(s) from placement{listed}")
    return after


def _layout_opportunities(module, designs, *, trace_origins):
    """Count verified window exits and lane operations on the IR placement would see.

    A permutation rewrite can leave a dot recognizable but hide its image
    window. Compare cleaned clones so dead originals cannot mask a loss.
    """
    from collections import Counter
    from itertools import chain

    from merlin.common.digest import canonical_sha256
    from merlin.contracts.numerics.elementwise import SUM
    from merlin.compiler.discovery.contraction import dispatch_candidates, float_products
    from merlin.compiler.discovery.convolution_window import direct_regions
    from merlin.compiler.discovery.elementwise import regions as lanes

    cleaned = module.clone()
    _cleanup(cleaned, trace_origins=trace_origins)
    ops = list(ir.entry_function(cleaned).body.block.ops)
    counts = Counter()
    for design in designs:
        dots = dispatch_candidates(design, ops, regions_only=True, limit=None)["regions"]
        for region in chain(dots, direct_regions(design, ops, dots), lanes(design, ops),
                            float_products(design, ops)):
            params = region["parameters"]
            if "direct_convolution" in params:
                kind = "direct_convolution"
                geometry = params[kind]
            elif "elementwise" in params:
                geometry = params["elementwise"]
                kind = geometry["operation"]
                if kind == SUM or "operands" in geometry:
                    # Saturating sums and plain operations apply the same scalar
                    # law at each position, including after a common permutation.
                    geometry = geometry | {"shape": sorted(geometry["shape"])}
            elif "transposed" in params:
                kind, geometry = "float_product", {}
            else:
                continue
            root = ops[region["ops"][0]]
            origin = root.attributes.get("prov.region_id")
            key = (kind, design.name, region["mapping"], region["exit"], origin.data if origin else None,
                   tuple(sorted(params)), canonical_sha256(geometry))
            counts[key] += 1
    return counts


@dataclass(frozen=True)
class Transform:
    """An exact library pass and the options accepted by a lowering plan."""

    apply: Callable[..., dict[str, Any]]
    options: dict[str, Any]
    summary: str
    minimums: dict[str, int]
    implementation: tuple[str, ...]

    def source_record(self) -> dict[str, Any]:
        """Identify the registry adapter and declared implementation module."""
        modules = (__name__, *self.implementation)
        return {
            "origin": "merlin_library",
            "modules_sha256": {
                name: hashlib.sha256(Path(import_module(name).__file__).read_bytes()).hexdigest()
                for name in modules
            },
        }

    def validate_options(self, name: str, options: object) -> None:
        if not isinstance(options, dict):
            raise PlanError(f"{name}: options must be an object")
        for key, value in options.items():
            if key not in self.options or type(value) is not type(self.options[key]):
                raise PlanError(f"{name}: option {key}={value!r}; options are {self.options}")
            minimum = self.minimums.get(key)
            if minimum is not None and value < minimum:
                raise PlanError(f"{name}: option {key} must be at least {minimum}, got {value}")


def _propagate(module, *, pointwise_only, reduction_channel_block, maximum_added_operations):
    from merlin.compiler.global_opt.layout import propagation

    report = propagation.rewrite_module(module, pointwise_only=pointwise_only,
                                        reduction_channel_block=reduction_channel_block,
                                        maximum_added_operations=maximum_added_operations)
    return {"rewrites": report.requested, "detail": report.to_dict()}


def _cleanup(module, *, trace_origins=False) -> dict[str, Any]:
    """Exact simplification every program gets after its transforms, with the rewrites each step made.

    No target would decline these, so a plan cannot select or skip them. Invariants leave their loops
    first, which exposes duplicates to the elimination that follows.
    """
    from merlin.compiler.global_opt.transforms.structural_rewrites import (
        eliminate_scalar_redundancy, hoist_scalar_invariants,
    )
    from merlin.compiler.normalize.canonical import canonicalize, eliminate_dead
    from merlin.compiler.normalize.cse import eliminate_common

    function = ir.entry_function(module)
    record: dict[str, Any] = {"canonicalize": canonicalize(function)}
    hoisted = hoist_scalar_invariants(module)
    record["eliminate-common"] = eliminate_common(function, trace_origins=trace_origins)
    removed = eliminate_scalar_redundancy(module)
    record["eliminate-dead"] = eliminate_dead(function)
    return {**record, "hoist-scalar-invariants": len(hoisted), "eliminate-scalar-redundancy": len(removed),
            "scalar_witnesses": [asdict(witness) for witness in (*hoisted, *removed)]}


#: Exact rewrites older plans selected and every program now receives in the cleanup phase.
AUTOMATIC = ("scalar.cse", "scalar.licm")

def _quantized_mean(module):
    from merlin.compiler.global_opt.quantized_mean import rewrite_module

    return rewrite_module(module)


#: The selectable passes. Each is exact; whether it pays depends on the target.
TRANSFORMS: dict[str, Transform] = {
    "mean.to_dot": Transform(_quantized_mean, {},
                             "form a signed dot when every spatial mean rounds to the same byte", {},
                             ("merlin.compiler.global_opt.quantized_mean", "merlin.compiler.interface.structured")),
    "layout.propagate": Transform(_propagate, {"pointwise_only": False, "reduction_channel_block": 0,
                                              "maximum_added_operations": 8192},
                                  "carry demanded permutations through pointwise ops, slices and reductions",
                                  {"reduction_channel_block": 0, "maximum_added_operations": 1},
                                  ("merlin.compiler.global_opt.layout.propagation",)),
}


def load_plan(plan: dict[str, Any] | str | Path | None) -> dict[str, Any]:
    """Read and check a plan; ``None`` is the default plan (no transforms, default placement)."""
    if plan is None:
        plan = {"schema": SCHEMA}
    elif not isinstance(plan, dict):
        try:
            plan = json.loads(Path(plan).read_text())
        except (OSError, ValueError) as exc:
            raise PlanError(f"cannot read transform plan {plan}: {exc}") from exc
    if not isinstance(plan, dict) or any(not isinstance(key, str) for key in plan):
        raise PlanError("a plan must be an object with string keys")
    unknown = set(plan) - {"schema", "transforms", "placement", "why"}
    if plan.get("schema") != SCHEMA or unknown:
        raise PlanError(f"a plan is {SCHEMA} with transforms, placement and why; got {sorted(plan)}")
    transforms = plan.get("transforms", [])
    if not isinstance(transforms, list):
        raise PlanError("transforms is a list")
    for row in transforms:
        name = row.get("pass") if isinstance(row, dict) else None
        if name in AUTOMATIC:
            raise PlanError(f"{name} runs on every program in the cleanup phase; remove it from the plan")
        if not isinstance(name, str) or name not in TRANSFORMS or set(row) - {"pass", "options"}:
            raise PlanError(f"{row!r}: a transform is {{pass, options}} with pass one of {sorted(TRANSFORMS)}")
        TRANSFORMS[name].validate_options(name, row.get("options", {}))
    if not isinstance(plan.get("placement", {}), dict):
        raise PlanError("placement is an object")
    return {"schema": SCHEMA, "transforms": transforms, "placement": plan.get("placement", {}),
            **({"why": plan["why"]} if "why" in plan else {})}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class _Clock:
    def __init__(self, timing: dict[str, float]) -> None:
        self.timing, self.last = timing, time.perf_counter()

    def lap(self, phase: str) -> None:
        now = time.perf_counter()
        self.timing[f"{phase}_s"] = round(now - self.last, 3)
        self.last = now


@dataclass
class Lowered:
    name: str
    text: str
    placement: dict[str, Any]
    record: dict[str, Any]
    stages: dict[str, str] = field(default_factory=dict)
    dispatch_search: dict[str, Any] | None = None
    program_schedule: ProgramSchedule | None = None


def _run(
    text: str, arguments: list[np.ndarray], *, dialects=(), evaluate_bound=None, tile_runs=None, share_runs=False
) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
    """Outputs and every recorded int8 conversion, including those committed inside dispatches."""
    from merlin.verification import reference
    from merlin.verification.interface import evaluate_dispatch
    from merlin.verification.numerical import conversion_index

    conversions: dict[int, np.ndarray] = {}

    def record(op, value):
        if (k := conversion_index(op)) is not None:
            conversions[k] = np.array(value, copy=True)

    def evaluate(op, env):
        if op.name == "builtin.unregistered" and op.op_name.data == "merlin_iface.dispatch":
            return evaluate_dispatch(op, env, observe=record)
        return evaluate_bound(op, env) if evaluate_bound is not None else None

    def observe(op, _index, results):
        if results:
            record(op, results[0])

    return reference.evaluate(reference.parse(text, dialects=dialects), arguments, observe=observe,
                              evaluate_bound=evaluate, tile_runs=tile_runs, share_runs=share_runs), conversions


def check(bundle_dir: Path, prepared: Any, normalized: Any, text: str, *, before=None,
          evaluate_bound=None) -> dict[str, Any]:
    """``text`` (on the normalized signature) against the prepared program, bit for bit.

    A program with a bound tile also has to give the words of PyTorch, unless :func:`round_sums` changed it.
    """
    from merlin.compiler.normalize.check import _arguments, read_conversions
    from merlin.verification.tile import answers_source_tiles_only

    share_runs = evaluate_bound is None or answers_source_tiles_only(evaluate_bound)
    if evaluate_bound is None:
        arguments = _arguments(bundle_dir, prepared.name)
    else:
        from merlin.verification.numerical import load_program
        from merlin.verification.tile import exact_words

        golden = load_program(bundle_dir, prepared.name, io_only=True)
        arguments = golden.arguments
        captured = prepared.prepared_sha256 == hashlib.sha256(prepared.prepared_text.encode()).hexdigest()
    options = {"dialects": prepared.dialects, "evaluate_bound": evaluate_bound}
    before = before or _run(prepared.prepared_text, arguments, **options)
    after = _run(text, normalized.bind(arguments), tile_runs=(tile_runs := Counter()), share_runs=share_runs, **options)
    if evaluate_bound is None:
        outputs = [bool(np.array_equal(a, b, equal_nan=True)) for a, b in zip(before[0], after[0], strict=True)]
        against_golden = None
    else:
        outputs = [exact_words(a, b) for a, b in zip(before[0], after[0], strict=True)]
        against_golden = [exact_words(a, b) and exact_words(a, c)
                          for a, b, c in zip(golden.goldens, before[0], after[0], strict=True)] if captured else None
    read = read_conversions(prepared.prepared_text, dialects=prepared.dialects) if before[1] else set()
    differing = sorted(k for k in read | (set(after[1]) & set(before[1]))
                       if k not in after[1] or not np.array_equal(before[1][k], after[1][k]))
    return {"ok": all(outputs) and not differing and (against_golden is None or all(against_golden)),
            "outputs_bit_exact": outputs,
            **({"cpu_golden_bit_exact": against_golden} if against_golden is not None else {}),
            "conversions_compared": len(read | (set(after[1]) & set(before[1]))),
            "differing_conversions": differing[:20],
            # A program whose calls each ran alone has the record that it had before tiles could share a run.
            **({"tile_runs": dict(tile_runs)} if tile_runs["shared"] else {})}


def _dispatch_benchmark(runner, bundle, prepared, normalized, text, kinds, reference, *,
                        evaluate_bound=None, designs=(), tile_recipe=None, structured=False, outlined=False,
                        trace_origins=False, shared_tiles=False):
    from merlin.compiler.interface import verify
    from merlin.compiler.interface.materialize import outline, stamp
    from merlin.compiler.normalize.check import _arguments

    verified = set()

    def measure(candidate):
        nonlocal reference
        trial = ir.parse(text, dialects=prepared.dialects)
        outline(ir.entry_function(trial), candidate.regions, kinds, structured=structured,
                module=trial if outlined else None, trace_origins=trace_origins)
        if outlined:
            from merlin.compiler.placement.outlined import materialize_tiles, stamp as stamp_outlined

            tiles = materialize_tiles(trial, designs, tile_recipe, host=candidate.host_tiles, shared_tiles=shared_tiles)
            stamp_outlined(trial, candidate.units, tiles)
        else:
            if evaluate_bound is not None:
                from merlin.compiler.interface.tiles import materialize_tiles

                materialize_tiles(trial, designs, tile_recipe, host=candidate.host_tiles)
            stamp(trial, prepared.name, candidate.units)
        if outlined:
            from merlin.compiler.placement.outlined import verify as verify_outlined

            verify_outlined(trial, designs)  # also runs the standard MLIR verifier
        else:
            trial.verify()
            verify(trial)
        trial_text = ir.print_generic(trial)
        pin = hashlib.sha256(trial_text.encode()).hexdigest()
        if pin not in verified:
            reference = reference or _run(prepared.prepared_text, _arguments(bundle.path, prepared.name),
                                          dialects=prepared.dialects, evaluate_bound=evaluate_bound)
            if not check(bundle.path, prepared, normalized, trial_text, before=reference,
                         evaluate_bound=evaluate_bound)["ok"]:
                raise ValueError("dispatch alternative failed the independent interface check")
            verified.add(pin)
        return runner.measure(bundle.path, prepared.name, candidate.units, trial_text,
                              normalized.record(), text, candidate.regions)

    return measure, runner.budget, runner.repeats


def _measure_tile_reuse(runner, bundle, prepared, normalized, source, module, placement, options,
                        designs, evaluate_bound, *, outlined=False):
    from merlin.compiler.interface import verify
    from merlin.compiler.interface.tiles import select_reuse
    from merlin.compiler.placement.experiment import compare_residency

    def measure(ids):
        candidate = module.clone()
        if outlined:
            from merlin.compiler.placement.outlined import REUSE, verify as verify_outlined

            edges = select_reuse(candidate, options, ids, attribute=REUSE)
            verify_outlined(candidate, designs)
        else:
            edges = select_reuse(candidate, options, ids)
            verify(candidate, designs)
        text = ir.print_generic(candidate)
        receipt = check(bundle.path, prepared, normalized, text, evaluate_bound=evaluate_bound)
        if not receipt["ok"]:
            raise ValueError(f"{prepared.name}: tile residency changed the CPU golden: {receipt}")
        return runner.measure(bundle.path, prepared.name, placement.units, text, normalized.record(),
                              source, placement.regions, tile_reuse=edges)

    # The cover and residency searches share one per-program experiment budget.
    budget = max(0, runner.budget - len(placement.search["comparisons"]))
    return compare_residency(options, measure, budget, runner.repeats)


def _refuse_forbidden(placement: Any, designs: list[Any]) -> None:
    """Refuse a dispatch whose mapping or exit issues an instruction its design forbids."""
    from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

    by_name = {d.name: d for d in designs}
    for unit, region, sites in placement.regions:
        design = by_name[unit]
        refuse(forbidden(design), instruction_uses(design, region["mapping"], region["exit"]),
               f"the dispatch of {', '.join(sites)} to {unit} (mapping {region['mapping']}, exit {region['exit']})")


def lower(bundle: Any, designs: list[Any], plan: dict[str, Any] | str | Path | None = None, *,
          check_level: str = "final", keep_stages: bool = False, dispatch_runner=None, tile_recipe=None,
          elements: frozenset[str] = frozenset(), tile_mappings=None, dialects=(), storage_type=None,
          supports_region=None, structured=False, outlined=None) -> list[Lowered]:
    """Run every phase on every program of ``bundle``; raises on a refusal or a failed check. An as-authored program may have
    ``elements`` and the short floats that the designs declare."""
    from merlin.api import _bundle
    from merlin.compiler.frontend import prepare
    from merlin.compiler.interface.tiles import RECIPE, RECIPE_SET, float_elements, verified_contract_values

    if outlined is None:
        outlined = not structured
    if check_level not in CHECKS:
        raise ValueError(f"check_level is one of {CHECKS}")
    plan = load_plan(plan)
    if dispatch_runner and plan["placement"].get("automatic") is None:
        raise PlanError("a dispatch runner requires automatic placement")
    bundle = _bundle(bundle, dialects=dialects)
    recipe_ref = (bundle.manifest.get("quantization") or {}).get("recipe", {})
    if tile_recipe is None and recipe_ref.get("schema") in (RECIPE, RECIPE_SET):
        from merlin.oot.repository.hooks import recipe_of

        tile_recipe = recipe_of(bundle.path)["recipe"]
    dialects = dialects or bundle.dialects
    start = time.perf_counter()
    def verify_tiles(module):
        return verified_contract_values(module, designs, tile_recipe)

    programs = prepare(bundle, elements=float_elements(bundle, designs).union(elements), verify_tiles=verify_tiles,
                       dialects=dialects, storage_type=storage_type)
    intake_s = time.perf_counter() - start
    if tile_mappings is not None:
        admit_region = supports_region

        def supports_region(region):
            kind = region.get("kind")
            if kind == "bound_tile" and region["mapping"] not in tile_mappings:
                return False
            return kind != "region" if admit_region is None else admit_region(region)

    return _lower_programs(programs, bundle, designs, plan, intake_s=intake_s,
                           check_level=check_level, keep_stages=keep_stages, dispatch_runner=dispatch_runner,
                           tile_recipe=tile_recipe, dialects=dialects, supports_region=supports_region,
                           structured=structured, outlined=outlined)


def lower_prepared(prepared, designs, plan=None, *, bundle=None, tile_recipe=None, supports_region=None,
                   structured=False, outlined=None) -> Lowered:
    """Apply the compiler pipeline to verified prepared IR whose oracle is checked by the caller."""
    plan = load_plan(plan)
    return _lower_programs([prepared], bundle, designs, plan, intake_s=0,
                           check_level="none", keep_stages=False, dispatch_runner=None, tile_recipe=tile_recipe,
                           dialects=prepared.dialects, supports_region=supports_region, structured=structured,
                           outlined=not structured if outlined is None else outlined)[0]


def _drop_argument_identities(function):
    """Remove the captured argument names. Intake checks them, and a compiler that adds an argument would have to
    extend the list."""
    if function.arg_attrs is None:
        return
    kept = [{key: value for key, value in entry.data.items() if not key.startswith("prov.arg_")}
            for entry in function.arg_attrs]
    function.arg_attrs = ArrayAttr([DictionaryAttr(entry) for entry in kept]) if any(kept) else None


def round_sums(prepared, bundle, designs, supports_region, *, check_level, evaluate_bound):
    """The program that the later phases keep bit for bit, its outputs if they were computed, and a record of what was rounded."""
    from merlin.compiler.interface.tiles import product_formats
    from merlin.compiler.normalize.narrowing import round_before_bias

    products = map(ir.float_product, ir.entry_function(prepared.module).body.block.ops)
    if not any(map(product_formats, designs)) or not any(products):
        return prepared, None, {}
    module = prepared.module.clone()
    if not (count := round_before_bias(ir.entry_function(module), designs, supports_region)):
        return prepared, None, {}
    module.verify()
    text = ir.print_generic(module)
    record = {"sums": count, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    prepared, outputs = replace(prepared, prepared_text=text, module=module), None
    if check_level != "none":
        from merlin.verification.numerical import load_program, same_outputs

        data = load_program(bundle.path, prepared.name, io_only=True)
        outputs = _run(text, data.arguments, dialects=prepared.dialects, evaluate_bound=evaluate_bound)
        record["against_pytorch"] = report = same_outputs(data.goldens, outputs[0])
        if not report["ok"]:
            raise ValueError(f"{prepared.name}: the program with rounded sums is too far from PyTorch: {report}")
    return prepared, outputs, {"rounded": record}


def _lower_programs(programs, bundle, designs, plan, *, intake_s, check_level, keep_stages,
                    dispatch_runner, tile_recipe, dialects, outlined, supports_region=None,
                    structured=False) -> list[Lowered]:
    from merlin.compiler.interface import verify as verify_interface
    from merlin.compiler.interface.materialize import outline, stamp
    from merlin.compiler.interface.tiles import SOURCE, materialize_tiles, reuse_options, select_reuse
    from merlin.compiler.normalize import normalize
    from merlin.compiler.placement import PlacementError, place

    auto = plan["placement"].get("automatic") or {}
    reuse_selection = dict(auto.get("tile_reuse", {})) if isinstance(auto.get("tile_reuse", {}), dict) else {}
    transform_sources = {
        name: TRANSFORMS[name].source_record() for name in dict.fromkeys(row["pass"] for row in plan["transforms"])
    }
    results = []
    for prepared in programs:
        evaluate_bound = None
        if (check_level != "none" or dispatch_runner is not None) and any(
            ir.op_name(op) == SOURCE for op in prepared.module.walk()
        ):
            from merlin.verification.tile import evaluator

            evaluate_bound = evaluator(designs)
        clock = _Clock({"intake_s": round(intake_s, 3)})
        lap, timing = clock.lap, clock.timing
        stages: dict[str, str] = {}
        units = plan["placement"].get("units", [design.name for design in designs])
        elementwise_designs = [design for design in designs if outlined and design.name in units]
        # A plan may ask that a fused or shared operation names every site that came into it.
        trace_origins = plan["placement"].get("trace_origins", False)
        prepared, reference, rounded = round_sums(prepared, bundle, elementwise_designs, supports_region,
                                                  check_level=check_level, evaluate_bound=evaluate_bound)
        lap("round")
        normalized = normalize(prepared, trace_origins=trace_origins, elementwise_designs=elementwise_designs,
                               supports_region=supports_region)
        lap("normalize")
        if keep_stages:
            stages["normalized"] = normalized.text
        module = normalized.module  # the transforms rewrite it in place; normalized.text keeps the original
        from merlin.compiler.global_opt.layout.propagation import LayoutBudgetExceeded

        applied, checks = [], []
        input_sha256 = normalized.sha256
        live = live_contractions(ir.entry_function(module)) if plan["transforms"] else None
        opportunities = (_layout_opportunities(module, elementwise_designs, trace_origins=trace_origins)
                         if plan["transforms"] and elementwise_designs else None)
        for index, row in enumerate(plan["transforms"], 1):
            name = row["pass"]
            transform = TRANSFORMS[name]
            options = {**transform.options, **row.get("options", {})}
            record = {"pass": name, "options": options, "implementation": transform_sources[name],
                      "input_sha256": input_sha256}
            candidate = module.clone()
            before_count = sum(1 for _ in module.walk())
            stage = f"transform-{index:02d}-{name}" if keep_stages else None
            try:
                result = transform.apply(candidate, **options)
                after = _keep_contractions(live, candidate)
                if opportunities is not None:
                    updated = _layout_opportunities(candidate, elementwise_designs, trace_origins=trace_origins)
                    lost = opportunities - updated
                    if lost:
                        losses = {}
                        for key, count in lost.items():
                            losses[key[0]] = losses.get(key[0], 0) + count
                        record["lost_routes"] = losses
                        raise ContractionHidden(f"hides verified placement alternatives {losses}")
                    opportunities = updated
            except (LayoutBudgetExceeded, ContractionHidden) as error:
                record.update(status="declined", reason=str(error), rewrites=0, net_operations=0)
            else:
                candidate.verify()
                module, live = candidate, after
                record.update(result, status="applied" if result["rewrites"] else "unchanged",
                              net_operations=sum(1 for _ in module.walk()) - before_count)
            stage_text = ir.print_generic(module)
            record["output_sha256"] = input_sha256 = hashlib.sha256(stage_text.encode()).hexdigest()
            applied.append(record)
            if stage:
                stages[stage] = stage_text
                record["stage"] = f"{stage}.mlir"
            if check_level == "each" and record["status"] != "declined":
                from merlin.compiler.normalize.check import _arguments

                reference = reference or _run(prepared.prepared_text, _arguments(bundle.path, prepared.name),
                                              dialects=dialects, evaluate_bound=evaluate_bound)
                report = check(bundle.path, prepared, normalized, stage_text, before=reference,
                               evaluate_bound=evaluate_bound)
                checks.append({"after": name, **report})
                if not report["ok"]:
                    raise ValueError(f"{prepared.name}: {name} changed a value: {report}")
        lap("transform")
        cleanup = _cleanup(module, trace_origins=trace_origins)
        function = ir.entry_function(module)
        text = ir.print_generic(module)
        lap("cleanup")
        if keep_stages and (applied or outlined):
            stages["transformed"] = text
        if keep_stages and plan["placement"].get("automatic") is not None:
            stages["placement-input"] = text
        arguments = prepared.program.arguments if prepared.program is not None else ()
        kinds = {a.index: a.kind for a in arguments}
        benchmark = None
        if dispatch_runner is not None:
            benchmark = _dispatch_benchmark(dispatch_runner, bundle, prepared, normalized, text, kinds, reference,
                                            evaluate_bound=evaluate_bound, designs=designs, tile_recipe=tile_recipe,
                                            structured=structured, outlined=outlined, trace_origins=trace_origins,
                                            shared_tiles=plan["placement"].get("shared_tiles", False))
        identity = None
        if plan["placement"].get("automatic") is not None:
            from merlin.common.digest import sha256_file
            source_sha = sha256_file(bundle.path / "bundle.json") if bundle else prepared.prepared_sha256
            identity = [source_sha, prepared.name, normalized.record()["weight_layouts"]]
        placement = place(text, designs, plan["placement"], benchmark=benchmark, identity=identity,
                          dialects=dialects, tile_recipe=tile_recipe, supports_region=supports_region,
                          elementwise=outlined)
        _refuse_forbidden(placement, designs)
        lap("place")
        outline(function, placement.regions, kinds, structured=structured, module=module if outlined else None,
                trace_origins=trace_origins)
        if keep_stages and outlined:
            stages["outlined"] = ir.print_generic(module)
        conditional = []
        if outlined:
            from merlin.compiler.placement.outlined import materialize_tiles as place_tiles, stamp as stamp_outlined

            tiles = place_tiles(module, designs, tile_recipe, host=placement.host_tiles,
                                shared_tiles=plan["placement"].get("shared_tiles", False))
            stamp_outlined(module, placement.units, tiles)
            if any(plan["placement"].get(key) for key in ("conditional", "loops", "tensor_loops")):
                from merlin.compiler.placement.conditional import place_branches

                conditional = place_branches(module, designs, plan["placement"], kinds, supports_region=supports_region)
        else:
            if any(plan["placement"].get(key) for key in ("conditional", "loops", "tensor_loops")):
                raise PlanError("structured placement requires standard outlined MLIR")
            tiles = materialize_tiles(module, designs, tile_recipe, host=placement.host_tiles)
            stamp(module, prepared.name, placement.units)
        placed = placement.record()
        if conditional:
            placed["conditional_dispatches"] = conditional
            placed["dispatches"] += len(conditional)
        if tiles:
            from merlin.common.digest import sha256_text
            from merlin.compiler.placement.experiment import compare_residency

            key = placement.search["program_key"] if placement.search is not None else sha256_text(text)
            if outlined:
                from merlin.compiler.placement.outlined import REUSE, dispatches, tile_calls

                options = reuse_options(function, designs, key, placed=tile_calls(dispatches(module)))
            else:
                options = reuse_options(function, designs, key)
            explicit = key in reuse_selection
            requested = reuse_selection.pop(key, [])
            if explicit and dispatch_runner is not None:
                raise PlacementError("tile reuse replay requires no benchmark runner")
            study = None
            if options and dispatch_runner is not None:
                requested, study = _measure_tile_reuse(
                    dispatch_runner, bundle, prepared, normalized, text, module, placement,
                    options, designs, evaluate_bound, outlined=outlined,
                )
            elif options:
                _, study = compare_residency(options, None, 0, 3)
                if explicit:
                    study["status"] = "replayed"
                elif auto.get("residency"):
                    from merlin.compiler.placement.policy import choose_residency

                    requested = choose_residency(options, auto["residency"])
                    study.update(status="residency_policy", requested=requested)
            selected_reuse = select_reuse(module, options, requested, **({"attribute": REUSE} if outlined else {}))
            placed["bound_tiles"] = tiles
            placed["tile_reuse_candidates"] = options
            placed["selected_tile_reuse"] = selected_reuse
            if placement.search is not None:
                placement.search["bound_tile_count"] = len(tiles)
                placement.search["tile_reuse_candidates"] = options
                placement.search["selected_tile_reuse"] = selected_reuse
                placement.search["tile_reuse_search"] = study
        _drop_argument_identities(ir.entry_function(module))
        if not outlined:
            module.verify()
        lap("materialize")
        schedule = None
        if outlined:
            from merlin.compiler.placement.outlined import verify as verify_outlined
            from merlin.compiler.schedule import program as program_schedule

            census = verify_outlined(module, designs, tiles=tiles)  # also runs the standard MLIR verifier
            schedule = program_schedule.build(module, verified=True)
        else:
            census = verify_interface(module, designs)
        text = ir.print_generic(module)
        lap("emit")
        record: dict[str, Any] = {
            "schema": "merlin.lowering", "program": prepared.name, "bundle": str(bundle.path) if bundle else None,
            "phases": list(PHASES), "plan_sha256": digest(plan), "units": placement.units,
            **rounded, "normalized": normalized.record(), "transforms": applied, "cleanup": cleanup,
            "interface": {"sha256": hashlib.sha256(text.encode()).hexdigest(), **census},
            "placement": {k: v for k, v in placed.items() if k != "sites"},
        }
        if prepared.program is not None:
            captured = prepared.program.record.get("files", {})
            record["source"] = {name: captured[name]["sha256"]
                                for name in ("model.mlir", "program.pt2", "source.pt2", "program.py")
                                if name in captured}
        if structured:
            record["structured_dispatches"] = True
        if schedule is not None:
            record["outlined_dispatches"] = True
            record["program_schedule"] = {"ir": program_schedule.FILENAME, "sha256": schedule.sha256}
        if check_level != "none":
            report = check(bundle.path, prepared, normalized, text, before=reference, evaluate_bound=evaluate_bound)
            record["check"] = {"transforms": checks, "final": report}
            if not report["ok"]:
                raise ValueError(f"{prepared.name}: the interface program differs from the prepared one: {report}")
        lap("check")
        record["timing"] = timing
        results.append(Lowered(prepared.name, text, placed, record, stages, placement.search, schedule))
    if reuse_selection:
        raise PlacementError("tile reuse replay requires matching pinned programs with bound tiles")
    return results


def write(lowered: list[Lowered], out: str | Path, plan: dict[str, Any] | str | Path | None = None) -> Path:
    """Write placed source, schedule, lowering receipt and retained IR for each program."""
    from merlin.compiler.schedule.program import FILENAME

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for result in lowered:
        directory = out / result.name
        directory.mkdir(exist_ok=True)
        (directory / "interface.mlir").write_text(result.text)
        if result.program_schedule is not None:
            (directory / FILENAME).write_text(result.program_schedule.text)
        else:
            (directory / FILENAME).unlink(missing_ok=True)
        (directory / "placement.json").write_text(json.dumps(result.placement, indent=1) + "\n")
        (directory / "lowering.json").write_text(json.dumps(result.record, indent=1) + "\n")
        if result.dispatch_search is not None:
            (directory / "dispatch-search.json").write_text(json.dumps(result.dispatch_search, indent=1) + "\n")
        elif (directory / "dispatch-search.json").is_file():
            (directory / "dispatch-search.json").unlink()
        for stage, text in result.stages.items():
            (directory / f"{stage}.mlir").write_text(text)
    resolved = load_plan(plan)
    (out / "plan.json").write_text(json.dumps(resolved, indent=1) + "\n")
    replay_path = out / "selected-plan.json"
    if lowered and all(result.dispatch_search is not None for result in lowered):
        selections = {result.dispatch_search["program_key"]: result.dispatch_search["selected"] for result in lowered}
        reuse = {
            result.dispatch_search["program_key"]: [row["id"] for row in selected]
            for result in lowered if (selected := result.placement.get("selected_tile_reuse"))
        }
        automatic = {k: v for k, v in resolved["placement"].get("automatic", {}).items()
                     if k not in ("covers", "tile_reuse", "unmatched")} | {"selections": selections}
        if reuse:
            automatic["tile_reuse"] = reuse
        replay = {**resolved, "placement": {**resolved["placement"], "automatic": automatic}}
        replay_path.write_text(json.dumps(replay, indent=1) + "\n")
        lines = ["# Dispatch selection", "", ("Each program links to its legal alternatives, representative comparisons, "
                 "selected cover and timing receipts. Use the selected plan to reproduce the emitted interface."), "",
                 "| Program | Sites | Components | Representative comparisons | Selected dispatches | Status |",
                 "| --- | ---: | ---: | ---: | ---: | --- |"]
        for result in lowered:
            search = result.dispatch_search
            count = sum(len(row["alternatives"]) for row in search["representatives"])
            lines.append(f"| [{result.name}]({result.name}/dispatch-search.json) | {len(result.placement['sites'])} "
                         f"| {len(search['components'])} | {count} | {result.placement['dispatches']} | {search['status']} |")
        lines.extend(["", "[Replayable plan](selected-plan.json) · [Lowering and numerical checks](lowering.json)", ""])
        (out / "dispatch-selection.md").write_text("\n".join(lines))
    elif replay_path.is_file():
        replay_path.unlink()
        (out / "dispatch-selection.md").unlink(missing_ok=True)
    summary = {"schema": "merlin.lowering_summary", "plan_sha256": digest(resolved),
               "programs": {r.name: {"interface": r.record["interface"], "placement": r.record["placement"],
                                     "check": r.record.get("check", {}).get("final", {}).get("ok"),
                                     "timing": r.record["timing"]} for r in lowered}}
    (out / "lowering.json").write_text(json.dumps(summary, indent=1) + "\n")
    return out


__all__ = [
    "CHECKS",
    "PHASES",
    "SCHEMA",
    "TRANSFORMS",
    "Lowered",
    "PlanError",
    "Transform",
    "check",
    "load_plan",
    "lower",
    "write",
]
