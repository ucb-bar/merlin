"""Generate a repeatable workload per module and check its actual pre-OOT placement.

The matmul mappings of the design give the sizes and formats. Each of them gets a run of ``PRODUCT``, a module with a single
matmul, in which placement cannot choose another mapping. The report says for every mapping whether a checked program placed
it, and why not.
"""

import json
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts.isa.policy import forbidden, instruction_uses
from merlin.contracts.numerics.arithmetic import floating, signed
from merlin.testgen.qualification.operations import catalog

PRODUCT = "matmul_edges"


def profiles(design, table):
    """Select a format and tile from the same admitted product, never from independent maxima."""
    banned = forbidden(design)
    usable, missing = {}, {}
    for name, op in table["mappings"].items():
        if op["family"] != "product":
            continue
        if blocked := sorted(set(instruction_uses(design, mapping=name)).intersection(banned)):
            missing[name] = "excluded by compiler policy: " + ", ".join(blocked)
            continue
        if not op["geometry"]:
            missing[name] = "no checked virtual tile"
            continue
        fmt = op["formats"]
        if (fmt["operand"], fmt["result"]) == (signed(8), signed(32)):
            operand, vector = "i8", "i32"
        elif (fmt["operand"], fmt["result"]) == (floating("fp8.e4m3.raw", 8), floating("bf16.raw", 16)):
            operand, vector = "f8E4M3FN", "bf16"
        else:
            missing[name] = "no source module recipe for this format pair"
            continue
        usable[name] = {"mkn": list(op["geometry"]), "operand": operand, "vector": vector}
        if codes := design.reduction_policy(name).get("encoding", {}).get("admitted_codes"):
            usable[name]["admitted"] = codes
    return usable, missing


def _workload(folder, name, profile, seed, sweep, files):
    folder.mkdir()
    (folder / "model.py").write_text("from merlin.testgen.modules.library import build\n")
    (folder / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "module_tests"\nentry = "model:build"\n'
        f'seed = {seed}\n\n[params]\nnames = {json.dumps([name])}\nmkn = {json.dumps(profile["mkn"])}\n'
        f'sweep = {json.dumps(sweep)}\nfiles = {json.dumps(files)}\n\n[params.formats]\n'
        f'operand = "{profile["operand"]}"\nvector = "{profile["vector"]}"\n'
        f'admitted = {json.dumps(profile.get("admitted", []))}\n'
    )


def _coverage(mappings, missing, results, known):
    """What the checked programs did with each mapping, and why none placed it. ``results`` has the module of each program.
    ``known`` has the reasons that the runs gave: for a matmul mapping, the run in which it was the only choice."""
    placed, offered, refused = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for module, row in results:
        for name in row["candidates"]:
            offered[name].add(module)
        for name, count in row["placements"].items():
            placed[name][module] += count
        for name, forms in row.get("excluded_forms", {}).items():
            refused[name].update(forms)

    rows = {}
    for name in mappings:
        if name in missing:
            status, reason = "excluded", missing[name]
        elif placed[name]:
            status, reason = "placed", None
        elif offered[name]:
            status, reason = "offered", "legal alternative not selected by placement"
        elif refused[name]:
            status, reason = "untested", f"the compiler repository does not accept {', '.join(sorted(refused[name]))}"
        else:
            status = "untested"
            reason = known.get(name, "no checked program has this operation in a form that placement finds")
        rows[name] = {"status": status, "reason": reason, "modules": sorted(placed[name] or offered[name]),
                      "dispatches": placed[name].total()}
    return rows


def _failure(row):
    if "refusal" in row:
        return row["refusal"]
    if not row["rewrite"]["ok"]:
        return "rewrite check failed"
    if not row["interface_check"]["ok"]:
        return "final interface check failed"
    if above := [error for error in row.get("device_arithmetic", ()) if not error["ok"]]:
        return "above the error limit of the design: " + ", ".join(
            f"{error['mapping']} {error['tile_rel_l2']:.4g} > {error['maximum']}" if error["same_nonfinite"]
            else f"{error['mapping']} has other infinities or NaNs" for error in above)
    return "source output outside tolerance"


def run_modules(design, out, *, names=None, mapping=None, seed=0, sweep=False, files=(), compiler=None,
                tolerance=0.0):
    """One refusal cannot remove the results of another module."""
    import torch
    from m2m.capture import capture

    from merlin.testgen.qualification.panel import qualify

    from .library import registry

    if not 0 <= tolerance < 1:
        raise ValueError("expected a relative tolerance in [0, 1)")
    table = catalog(design)
    available, missing = profiles(design, table)
    others = sorted(available) if mapping is None else []
    if mapping is None and available:
        mapping = max(sorted(available), key=lambda key: max(available[key]["mkn"]))
    if mapping not in available:
        raise ValueError(f"no usable module profile for {mapping!r}, available={sorted(available)}, reasons={missing}")
    profile = available[mapping]
    files = [str(Path(f).resolve(strict=True)) for f in files]
    examples = registry(files)
    names = list(names or sorted(examples))
    if len(names) != len(set(names)) or any(n not in examples or not n.isidentifier() for n in names):
        raise ValueError(f"expected distinct registered module names from {sorted(examples)}")
    out = Path(out)
    out.mkdir(parents=True)
    write_pretty_json(out / "operations.json", table)
    runs = {name: (name, mapping if name == PRODUCT else None) for name in names}
    if PRODUCT in names:
        runs |= {f"{PRODUCT}_{other}": (PRODUCT, other) for other in others if other != mapping}
    regions = design.software.get("region_mappings", ())
    unrun = dict.fromkeys(available, f"no run of {PRODUCT} was requested for it")
    if compiler is None:
        unrun |= dict.fromkeys(regions, "placement forms a region only for a compiler repository that accepts it")
    rows, results, known = {}, [], {}
    report = {
        "schema": "merlin.module_tests.v1", "design_sha256": design.sha256, "seed": seed,
        "source_profile": profile, "profile_mapping": mapping, "available_profiles": available, "tolerance": tolerance,
        "unavailable": missing, "sweep": sweep, "modules": rows, "device_execution": "unmeasured",
        "scope": "source storage formats, pre-OOT placement and the arithmetic of the spec, with every block scale at one",
        "requested": names, "torch": str(torch.__version__),
        "library_sha256": {name: sha256_file(Path(__file__).with_name(name))
                           for name in ("library.py", "formats.py", "sizes.py")},
        "files": {path: sha256_file(Path(path)) for path in files},
    }
    for name, (module, product) in runs.items():
        folder = out / name
        folder.mkdir()
        workload = folder / "workload"
        _workload(workload, module, available[product or mapping], seed, sweep, files)
        stage = "capture"
        try:
            bundle = capture(workload, format="as_authored", out=folder / "bundle", keep_exports=True, emit_fx=True)
            stage = "qualification"
            checked = qualify(design, bundle, folder / stage, elements={"bf16", "f8E4M3FN"},
                              repository=compiler, tolerance=tolerance, product=product)
            rows[name] = {key: checked[key] for key in (
                "programs", "checked", "exact_outputs", "checked_with_dispatch", "checked_placements",
                "without_checked_dispatch", "refused")}
            programs = json.loads((folder / stage / "programs.json").read_text())
            done = [programs.pop(program) for program in checked["checked_programs"]]
            results += [(module, row) for row in done]
            rows[name]["failures"] = {program: _failure(row) for program, row in programs.items()}
            for used in chain.from_iterable(row.get("placements", ()) for row in programs.values()):
                known.setdefault(used, "every program that uses it failed its check")
            why = {reason for row in done for reason in row["host_reasons"]} or set(rows[name]["failures"].values())
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            rows[name] = {"stage": stage, "refusal": f"{type(exc).__name__}: {exc}"}
            why = {f"{stage} refused it: {exc}"}
        if product is not None:
            known[product] = "; ".join(sorted(why))
        report["complete"] = len(rows) == len(runs)
        report["operations"] = _coverage([*table["mappings"], *regions], missing, results, unrun | known)
        report["summary"] = {
            "module_refusals": sum("refusal" in row for row in rows.values()),
            **{field: sum(row.get(field, 0) for row in rows.values())
               for field in ("programs", "refused", "exact_outputs", "checked", "checked_with_dispatch")},
        }
        write_pretty_json(out / "report.json", report)
    return report
