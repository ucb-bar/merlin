"""Publish and replay the input-bound dispatch choices stored in an OOT repository."""

import json
from os.path import relpath
from pathlib import Path

from merlin.api import load_bundle
from merlin.common.digest import canonical_sha256, sha256_file, sha256_text, write_canonical_json, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.discovery.space import placement_space
from merlin.compiler.interface.tiles import RECIPE, RECIPE_SET
from merlin.compiler.pipeline import load_plan, lower, write
from merlin.oot.repository import hooks
from merlin.oot.repository.forms import forms_of
from merlin.oot.repository.manifest import PLACED_INPUTS, MANIFEST, load as load_backend

SCHEMA = "merlin.tutorial.dispatch_catalog.v1"


def discovery_digest():
    """Bind published choices to the compiler and the backend admission rules."""
    root = Path(__file__).resolve().parents[2]
    sources = [root / "oot/repository/forms.py", Path(__file__).resolve()]
    for package in ("compiler", "contracts"):
        sources.extend((root / package).rglob("*.py"))
    return canonical_sha256({path.relative_to(root).as_posix(): sha256_file(path) for path in sources})


def check_discovery(record):
    if record.get("discovery_sha256") != discovery_digest():
        raise ValueError("dispatch rules changed or are unpinned. Regenerate the catalog with --refresh-dispatch")


def _json(path):
    return json.loads(path.read_text())


def coverage(search):
    """Separate local covers, multi-op exits and combinations of independent sites."""
    devices = [r for r in search["alternatives"] if r["unit"] != "host"]
    components = search["components"]
    return {
        "source_connections": len(search.get("source_connections", ())),
        "host_reductions": len(search.get("host_reductions", ())),
        "components": len(components),
        "listed_component_covers": sum(len(c["options"]) for c in components),
        "capped_components": sum(not c["complete_for_candidates"] for c in components),
        "multi_op_regions": sum(len(r["ops"]) > 1 for r in devices),
        "multi_site_regions": sum(len(r["sites"]) > 1 for r in devices),
        "sites_with_device_alternatives": len({s for r in devices for s in r["sites"]}),
    }


def publish(bundle, design, repository, *, catalog="witnesses", limit=64, elements=frozenset(), verify_cpu=True):
    """Save the baseline, every legal region and the queue of compatible covers."""
    if not catalog or catalog in (".", "..") or Path(catalog).name != catalog:
        raise ValueError("dispatch catalog must be a single directory name")
    bundle = Path(bundle).resolve(strict=True)
    repository = Path(repository).resolve(strict=True)
    destination = repository / "experiment/dispatch" / catalog
    if destination.resolve() != destination:
        raise ValueError("dispatch catalog output must be local to the selected repository")
    backend = load_backend(repository)
    if backend.target != design.name:
        raise ValueError(f"{repository} targets {backend.target}, expected {design.name}")
    controls = hooks.load(repository, backend)
    if problems := [message for code, message in controls.problems if code == "plan"]:
        raise hooks.HookRefusal(problems)
    plan = load_plan(controls.plan)
    placement = plan["placement"]
    placement.setdefault("units", [design.name])
    automatic = placement.setdefault("automatic", {})
    if not isinstance(automatic, dict):
        raise ValueError("catalog publication requires placement.automatic to be an object")
    automatic.setdefault("priority", "device_first")
    automatic["limit"] = limit
    # Rebuild the candidate space for the current transformed graph.
    for key in ("selections", "covers", "tile_reuse", "fusion"):
        automatic.pop(key, None)
    recipe = hooks.recipe_of(bundle)
    capture = load_bundle(bundle)
    options = {}
    if recipe and recipe["recipe"]["schema"] in (RECIPE, RECIPE_SET):
        options.update(tile_recipe=recipe["recipe"], tile_mappings=backend.tile_mappings)
    options.update(_region_options(backend))
    admitted_elements = elements if capture.format == "as_authored" else frozenset()
    results = lower(capture, [design], plan, keep_stages=True, elements=admitted_elements,
                    check_level="final" if verify_cpu else "none", **options)
    write(results, destination, plan)
    programs = {}
    for result in results:
        program = capture.program(result.name)
        search = result.dispatch_search
        if search["selected"] != search["baseline"]:
            raise ValueError(f"{result.name}: catalog requires the baseline selection")
        prefix = Path(result.name)
        source = result.stages["placement-input"]
        discovery = discover(design, source, limit=limit)
        discovery["input_sha256"] = sha256_text(source)
        paths = {key: prefix / file for key, file in (
            ("placement_input", "placement-input.mlir"), ("interface", "interface.mlir"),
            ("dataflow", "dataflow.json"),
            ("discovery", "discovery.json"), ("search", "dispatch-search.json"))}
        # Large sibling sets repeat their operand and proof records for every window.
        count = len(discovery["regions"]) + len(discovery.get("grouped_products", ()))
        writer = write_canonical_json if count > 256 else write_pretty_json
        writer(destination / paths["discovery"], discovery)
        dataflow = placement_space(source, discovery, program.record.get("deployed_aten_sites", ()))
        del dataflow["candidates"]
        for site in result.placement["sites"]:
            if site["kind"] == "bound_tile":
                dataflow["operations"][site["op"]]["placement"] = "bound_tile"
        write_pretty_json(destination / paths["dataflow"], dataflow)
        tiles = search.get("bound_tile_count", 0)
        programs[result.name] = {
            "program_key": search["program_key"],
            "source_sites": len(result.placement["sites"]),
            "device_sites": sum(site["placed"] != "host" for site in result.placement["sites"]),
            "candidate_regions": sum(row["unit"] != "host" for row in search["alternatives"]),
            **coverage(search),
            "conditional_candidates": len(discovery.get("conditional_candidates", ())),
            "rewrite_candidates": len(discovery.get("rewrite_candidates", ())),
            "rule_partitions_complete": discovery["complete_for_rules"],
            "host_sites": sum(site["placed"] == "host" for site in result.placement["sites"]),
            "queued_trials": len(search["trial_queue"]),
            "components_complete_for_candidates": all(c["complete_for_candidates"] for c in search["components"]),
            "bound_tiles": tiles,
            "bound_tile_mappings": sorted({row["mapping"] for row in result.placement.get("bound_tiles", ())}),
            "bound_tile_reuse_candidates": len(search.get("tile_reuse_candidates", ())),
            "incumbent_dispatch_forms": sorted({row["form"] for row in forms_of(result.text)}),
            **{key: path.as_posix() for key, path in paths.items()},
            "sha256": {key: sha256_file(destination / path) for key, path in paths.items()},
        }
    body = {"schema": SCHEMA, "design": design.name, "design_sha256": design.sha256,
            "discovery_sha256": discovery_digest(),
            "outlined": options.get("outlined", True),
            "validation": {"interface_verified": True, "cpu_checked": verify_cpu},
            "bundle": relpath(bundle, destination), "bundle_sha256": sha256_file(bundle / "bundle.json"),
            "compiler_manifest_sha256": sha256_file(repository / MANIFEST),
            "scaffold_accepts": list(backend.accepts),
            "scaffold_schedules": list(backend.dispatch_schedules),
            "programs": programs, "elements": sorted(elements),
            "plan_sha256": sha256_file(destination / "selected-plan.json")}
    write_pretty_json(destination / "catalog.json", body)
    return destination, body


def read_catalog(repository, catalog, design, *, bundle=None):
    root = Path(repository).resolve() / "experiment/dispatch"
    directory = (root / catalog).resolve()
    if directory.parent != root:
        raise ValueError("dispatch catalog must be a direct child of the OOT dispatch directory")
    record = _json(directory / "catalog.json")
    if record["schema"] != SCHEMA or (record["design"], record["design_sha256"]) != (design.name, design.sha256):
        raise ValueError("dispatch catalog and selected design differ")
    check_discovery(record)
    source = (Path(bundle) if bundle is not None else directory / record["bundle"]).resolve(strict=True)
    if sha256_file(source / "bundle.json") != record["bundle_sha256"]:
        raise ValueError("dispatch catalog and selected bundle differ")
    if sha256_file(Path(repository) / MANIFEST) != record["compiler_manifest_sha256"]:
        raise ValueError("dispatch catalog and selected OOT manifest differ")
    return directory, source, record


def _file(directory, record, field):
    directory = directory.resolve(strict=True)
    path = (directory / record[field]).resolve(strict=True)
    if not path.is_relative_to(directory):
        raise ValueError(f"{field} must stay within the dispatch catalog")
    if (expected := record.get("sha256", {}).get(field)) and sha256_file(path) != expected:
        raise ValueError(f"{field} differs from the dispatch catalog digest")
    return path


def _component_key(component):
    return component["class"], component["baseline"]


def _region_substitution(row, baseline):
    sites = set(row["sites"])
    replaced = [old for old in baseline if not sites.isdisjoint(old["sites"])]
    if ({site for old in replaced for site in old["sites"]} != sites
            or any(not set(row["ops"]).isdisjoint(old["ops"]) for old in baseline if old not in replaced)):
        return None
    return [old["id"] for old in replaced]


def _confirmed_weight_reuse(confirmation, repeats):
    samples = confirmation.get("samples", {})
    loads = [[sample.get("command_trace", {}).get("weight_loads") for sample in samples.get(arm, [])]
             for arm in ("baseline", "candidate")]
    return (all(len(arm) == repeats and all(type(value) is int and value >= 0 for value in arm) for arm in loads)
            and max(loads[1]) < min(loads[0]))


def choices(directory, record, program):
    """List bounded covers, individual substitutions, and bound-tile residency options."""
    if program not in record["programs"]:
        raise ValueError(f"unknown dispatch program {program!r}")
    entry = record["programs"][program]
    search = _json(_file(directory, entry, "search"))
    if entry["program_key"] != search["program_key"]:
        raise ValueError("dispatch search and catalog program identities differ")
    cover = [{"kind": "cover", "choice": canonical_sha256([search["program_key"], row]), **row}
             for row in search["trial_queue"]]
    visited = set()
    for component in search["components"]:
        key = _component_key(component)
        if key not in visited:
            visited.add(key)
            continue
        for option in component["options"]:
            if option != component["baseline"]:
                row = {"class": key[0], "baseline": key[1], "option": option, "sites": component["sites"]}
                cover.append({"kind": "cover", "choice": canonical_sha256([search["program_key"], row]), **row})
    residency = [{"kind": "residency", "choice": row["id"], "edge": row}
                 for row in search.get("tile_reuse_candidates", ())]
    alternatives = search.get("alternatives", ())
    incumbent = set(search.get("baseline", ()))
    baseline = [row for row in alternatives if row["id"] in incumbent]
    route_ids = {row["id"] for row in alternatives if "contract_sha256" in row["signature"]}
    regions = [{"kind": "region", "choice": canonical_sha256([search["program_key"], "region", row["id"]]),
                "region": row["id"], "sites": row["sites"], "unit": row["unit"],
                **({"mapping": row["signature"]["mapping"],
                    "contract_sha256": row["signature"]["contract_sha256"]} if row["id"] in route_ids else {}),
                "parameters": row["signature"].get("parameters", {}), "replaces": replaced}
               for row in alternatives if row["id"] not in incumbent and (row["unit"] != "host" or row["id"] in route_ids)
               if (replaced := _region_substitution(row, baseline))]
    return cover + residency + regions, search


def _stored_plan(directory, record):
    path = directory / "selected-plan.json"
    if (expected := record.get("plan_sha256")) and sha256_file(path) != expected:
        raise ValueError("selected plan differs from the dispatch catalog digest")
    return _json(path)


def _region_options(backend):
    from .forms import supports_region

    if backend.input not in PLACED_INPUTS:
        return {}
    return {"supports_region": lambda region: supports_region(backend, region),
            "structured": backend.structured_dispatches, "outlined": backend.outlined_dispatches}


def _import_options(repository, source, record):
    recipe = hooks.recipe_of(source)
    tile = recipe and recipe["recipe"]["schema"] in (RECIPE, RECIPE_SET)
    elements = frozenset(record.get("elements", ()))
    if _json(source / "bundle.json")["format"] != "as_authored":
        elements = frozenset()
    backend = load_backend(Path(repository))
    return {"elements": elements, "outlined": record.get("outlined", False),
            **({"tile_mappings": backend.tile_mappings} if tile else {}),
            **_region_options(backend)}


def _output(directory, destination):
    destination = Path(destination).resolve()
    if destination.is_relative_to(directory) or directory.is_relative_to(destination):
        raise ValueError("dispatch results need an output directory separate from their catalog")
    return destination


def replay(repository, catalog, design, program, option, destination, *, bundle=None):
    """Recheck a composition of advertised covers and residency requests."""
    directory, source, record = read_catalog(repository, catalog, design, bundle=bundle)
    destination = _output(directory, destination)
    offered, search = choices(directory, record, program)
    requested = [option] if isinstance(option, str) else list(option)
    by_choice = {row["choice"]: row for row in offered}
    if len(by_choice) != len(offered):
        raise ValueError("dispatch catalog contains duplicate choice IDs")
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("dispatch replay requires distinct choice IDs")
    unknown = set(requested) - by_choice.keys()
    if unknown:
        raise ValueError(f"unknown advertised dispatch choices: {', '.join(sorted(unknown))}")
    selected = set(requested)
    trials = [row for row in offered if row["choice"] in selected]
    plan = _stored_plan(directory, record)
    automatic = plan["placement"]["automatic"]
    key = search["program_key"]
    if automatic["selections"][key] != search["baseline"]:
        raise ValueError("dispatch catalog no longer describes its baseline")
    covers = {}
    edges = []
    substitutions = []
    for trial in trials:
        if trial["kind"] == "residency":
            edges.append(trial["choice"])
            continue
        if trial["kind"] == "region":
            substitutions.append((trial["replaces"], [trial["region"]]))
            continue
        component = next(c for c in search["components"] if _component_key(c) == _component_key(trial)
                         and ("sites" not in trial or c["sites"] == trial["sites"]))
        sites = tuple(component["sites"])
        if sites in covers:
            raise ValueError(f"multiple dispatch covers selected for sites {', '.join(sites)}")
        covers[sites] = trial["option"]
        substitutions.append((component["options"][component["baseline"]], component["options"][trial["option"]]))
    if substitutions:
        replaced, added = set(), []
        for before, after in substitutions:
            if not replaced.isdisjoint(before):
                raise ValueError("dispatch choices replace overlapping baseline regions")
            replaced.update(before)
            added.extend(after)
        automatic["selections"][key] = [item for item in search["baseline"] if item not in replaced] + added
    if edges:
        automatic.setdefault("tile_reuse", {})[key] = edges
    results = lower(source, [design], plan, **_import_options(repository, source, record))
    result = next(item for item in results if item.name == program)
    baseline = _file(directory, record["programs"][program], "interface")
    if result.text == baseline.read_text():
        raise ValueError("dispatch choice did not change the verified baseline interface")
    write(results, destination, plan)
    receipt = {"catalog_sha256": sha256_file(directory / "catalog.json"),
               "program": program, "choices": trials, "baseline_sha256": sha256_file(baseline),
               "interface_sha256": sha256_text(result.text), "check": result.record["check"]["final"]}
    if len(trials) == 1:
        receipt["choice"] = trials[0]
    write_pretty_json(Path(destination) / "catalog-replay.json", receipt)
    return receipt


def tune(repository, catalog, design, destination, runner, *, bundle=None):
    """Run paired trials only after confirming that lowering still offers the saved choices."""
    directory, source, record = read_catalog(repository, catalog, design, bundle=bundle)
    destination = _output(directory, destination)
    plan = _stored_plan(directory, record)
    automatic = plan["placement"]["automatic"]
    if automatic.get("tile_reuse"):
        raise ValueError("dispatch catalog must start with no selected residency edges")
    saved = {}
    for name, entry in record["programs"].items():
        _, search = choices(directory, record, name)
        if automatic["selections"].get(search["program_key"]) != search["baseline"]:
            raise ValueError("dispatch catalog no longer describes its baseline")
        saved[name] = (search, sha256_file(_file(directory, entry, "interface")))
    automatic.pop("selections")

    def check_catalog(name, search, interface):
        previous, digest = saved[name]
        fields = ("program_key", "baseline", "alternatives", "components", "trial_queue",
                  "tile_reuse_candidates")
        if digest != sha256_text(interface) or any(search.get(key) != previous.get(key) for key in fields):
            raise ValueError(f"{name}: dispatch options changed since the catalog was published")

    options = _import_options(repository, source, record)
    checked = lower(source, [design], plan, **options)
    if set(saved) != {item.name for item in checked}:
        raise ValueError("dispatch catalog and bundle programs differ")
    for item in checked:
        check_catalog(item.name, item.dispatch_search, item.text)
    results = lower(source, [design], plan, dispatch_runner=runner, **options)
    write(results, destination, plan)
    receipt = {"catalog_sha256": sha256_file(directory / "catalog.json"), "runner_sha256": runner.identity,
               "programs": {item.name: {"cover": item.dispatch_search["status"],
                  "residency": (item.dispatch_search.get("tile_reuse_search") or {}).get("status"),
                  "interface_sha256": sha256_text(item.text)} for item in results}}
    write_pretty_json(Path(destination) / "catalog-tuning.json", receipt)
    return receipt


def qualify_policy(repository, catalog, design, destination, runner, plan, *, bundle=None, min_speedup=1.0):
    """Compare a reusable policy against the catalog baseline before installing it."""
    from math import isfinite

    from merlin.compiler.placement.experiment import compare_choices
    from merlin.compiler.pipeline import load_plan

    directory, source, record = read_catalog(repository, catalog, design, bundle=bundle)
    destination = _output(directory, destination)
    if not record["validation"]["cpu_checked"]:
        raise ValueError("policy qualification requires a CPU-checked catalog")
    baseline_plan = _stored_plan(directory, record)
    policy = load_plan(plan)
    if problem := hooks.production_plan_problem(policy):
        raise ValueError(problem)
    automatic = policy["placement"].get("automatic") or {}
    fusion = automatic.get("fusion")
    if not ((isinstance(fusion, dict) and fusion.get("prefer")) or "bound_tiles" in policy["placement"]):
        raise ValueError("the production plan must declare a fusion or bound tile placement policy")
    policy["placement"]["automatic"] = automatic
    if not isfinite(min_speedup) or min_speedup <= 0:
        raise ValueError("policy minimum speedup must be positive and finite")
    options = _import_options(repository, source, record)
    baseline = lower(source, [design], baseline_plan, keep_stages=True, **options)
    candidate = lower(source, [design], policy, keep_stages=True, **options)
    comparisons = {}
    for before, after in zip(baseline, candidate, strict=True):
        if before.name != after.name:
            raise ValueError("policy and catalog use different programs")
        if before.text != _file(directory, record["programs"][before.name], "interface").read_text():
            raise ValueError(f"{before.name}: baseline differs from the catalog")
        if before.text == after.text:
            comparisons[before.name] = {"status": "unchanged"}
            continue
        arms = {"baseline": before, "policy": after}
        search = after.dispatch_search
        selected = set(search["selected"])
        trace_weights = any(row["signature"]["parameters"].get("retain") == "rhs"
                            for row in search["alternatives"] if row["id"] in selected)

        def measure(ids):
            item = arms[ids[0]]
            search = item.dispatch_search
            selected = set(search["selected"])
            regions = [(row["unit"], {"ops": row["ops"], "mapping": row["signature"]["mapping"],
                                      "parameters": row["signature"]["parameters"]}, row["sites"])
                       for row in search["alternatives"] if row["id"] in selected and row["unit"] != "host"]
            return runner.measure(source, item.name, item.placement["units"], item.text,
                                  item.record["normalized"], item.stages["placement-input"], regions,
                                  **({"trace_weights": True} if trace_weights else {}))

        component = {"class": before.name, "sites": [before.name], "baseline": "baseline",
                     "options": {"baseline": ["baseline"], "policy": ["policy"]}, "complete_for_candidates": True}
        _, receipt = compare_choices([component], ["baseline"], measure, 0, runner.repeats,
                                     model_proposal=["policy"])
        confirmation = receipt["confirmation"] or {}
        ratio = confirmation.get("median_ratio")
        evidence = {"fewer_weight_loads": _confirmed_weight_reuse(confirmation, runner.repeats)} if trace_weights else {}
        comparisons[before.name] = {
            "passed": ratio is not None and ratio <= 1 / min_speedup and all(evidence.values()),
            **evidence, **receipt,
        }
    changed = [row for row in comparisons.values() if "passed" in row]
    passed = bool(changed) and all(row["passed"] for row in changed)
    write(candidate, destination, policy)
    result = {"passed": passed, "programs": comparisons, "catalog_sha256": sha256_file(directory / "catalog.json"),
              "runner_sha256": runner.identity, "min_speedup": min_speedup}
    write_pretty_json(destination / "policy-qualification.json", result)
    if passed:
        write_pretty_json(destination / "compiler-plan.json", policy)
    else:
        (destination / "compiler-plan.json").unlink(missing_ok=True)
    return result
