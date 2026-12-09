"""Publish and replay the input-bound dispatch choices stored in an OOT repository."""

from pathlib import Path
import json

from merlin.common.digest import canonical_sha256, sha256_file, sha256_text, write_pretty_json
from merlin.compiler.discovery import discover
from merlin.compiler.pipeline import load_plan, lower, write
from merlin.oot.repository import hooks
from merlin.oot.repository.forms import forms_of
from merlin.oot.repository.manifest import IFACE, MANIFEST, load as load_backend

SCHEMA = "merlin.tutorial.dispatch_catalog.v1"


def _json(path):
    return json.loads(path.read_text())


def publish(bundle, design, repository, *, catalog="witnesses", limit=64, elements=frozenset()):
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
    plan = load_plan(repository / hooks.PLAN if backend.input == IFACE else None)
    placement = plan["placement"]
    placement.setdefault("units", [design.name])
    automatic = placement.setdefault("automatic", {})
    if not isinstance(automatic, dict):
        raise ValueError("catalog publication requires placement.automatic to be an object")
    automatic.setdefault("priority", "device_first")
    automatic["limit"] = limit
    # Rebuild the candidate space for the current transformed graph.
    for key in ("selections", "tile_reuse"):
        automatic.pop(key, None)
    recipe = hooks.recipe_of(bundle)
    options = {}
    if recipe and recipe["recipe"]["schema"] == "merlin.oot.tile_recipe.v1":
        options.update(tile_recipe=recipe["recipe"], tile_mappings=backend.tile_mappings)
    results = lower(bundle, [design], plan, keep_stages=True, elements=elements, **options)
    write(results, destination, plan)
    programs = {}
    for result in results:
        search = result.dispatch_search
        if search["selected"] != search["baseline"] or not result.record["check"]["final"]["ok"]:
            raise ValueError(f"{result.name}: catalog requires a checked incumbent")
        prefix = Path(result.name)
        source = result.stages["placement-input"]
        discovery = discover(design, source, limit=limit)
        discovery["input_sha256"] = sha256_text(source)
        paths = {key: prefix / file for key, file in (
            ("placement_input", "placement-input.mlir"), ("interface", "interface.mlir"),
            ("discovery", "discovery.json"), ("search", "dispatch-search.json"))}
        write_pretty_json(destination / paths["discovery"], discovery)
        tiles = search.get("bound_tile_count", 0)
        programs[result.name] = {
            "program_key": search["program_key"],
            "source_sites": len(result.placement["sites"]) + tiles,
            "device_sites": sum(site["placed"] != "host" for site in result.placement["sites"]) + tiles,
            "candidate_regions": sum(row["unit"] != "host" for row in search["alternatives"]),
            "queued_trials": len(search["trial_queue"]),
            "components_complete_for_candidates": all(c["complete_for_candidates"] for c in search["components"]),
            "bound_tiles": tiles,
            "bound_tile_reuse_candidates": len(search.get("tile_reuse_candidates", ())),
            "incumbent_dispatch_forms": sorted({row["form"] for row in forms_of(result.text)}),
            **{key: path.as_posix() for key, path in paths.items()},
            "sha256": {key: sha256_file(destination / path) for key, path in paths.items()},
        }
    body = {"schema": SCHEMA, "design": design.name, "design_sha256": design.sha256,
            "bundle": str(bundle), "bundle_sha256": sha256_file(bundle / "bundle.json"),
            "compiler_manifest_sha256": sha256_file(repository / MANIFEST),
            "scaffold_accepts": list(backend.accepts), "programs": programs, "elements": sorted(elements),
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
    source = Path(bundle or record["bundle"]).resolve(strict=True)
    if sha256_file(source / "bundle.json") != record["bundle_sha256"]:
        raise ValueError("dispatch catalog and selected bundle differ")
    if sha256_file(Path(repository) / MANIFEST) != record["compiler_manifest_sha256"]:
        raise ValueError("dispatch catalog and selected OOT manifest differ")
    return directory, source, record


def _file(directory, record, field):
    path = (directory / record[field]).resolve(strict=True)
    if not path.is_relative_to(directory):
        raise ValueError(f"{field} must stay within the dispatch catalog")
    if (expected := record.get("sha256", {}).get(field)) and sha256_file(path) != expected:
        raise ValueError(f"{field} differs from the dispatch catalog digest")
    return path


def _component_key(component):
    return component["class"], component["baseline"]


def choices(directory, record, program):
    """Flatten the queued covers and bound-tile residency options for a caller."""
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
    return cover + residency, search


def _stored_plan(directory, record):
    path = directory / "selected-plan.json"
    if (expected := record.get("plan_sha256")) and sha256_file(path) != expected:
        raise ValueError("selected plan differs from the dispatch catalog digest")
    return _json(path)


def _import_options(repository, source, record):
    recipe = hooks.recipe_of(source)
    tile = recipe and recipe["recipe"]["schema"] == "merlin.oot.tile_recipe.v1"
    elements = frozenset(record.get("elements", ()))
    return {"elements": elements,
            **({"tile_mappings": load_backend(Path(repository)).tile_mappings} if tile else {})}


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
    for trial in trials:
        if trial["kind"] == "residency":
            edges.append(trial["choice"])
            continue
        component = next(c for c in search["components"] if _component_key(c) == _component_key(trial)
                         and ("sites" not in trial or c["sites"] == trial["sites"]))
        sites = tuple(component["sites"])
        if sites in covers:
            raise ValueError(f"multiple dispatch covers selected for sites {', '.join(sites)}")
        covers[sites] = trial["option"]
    if covers:
        replaced, added = set(), []
        for component in search["components"]:
            sites = tuple(component["sites"])
            if sites in covers:
                replaced.update(component["options"][component["baseline"]])
                added.extend(component["options"][covers[sites]])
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
