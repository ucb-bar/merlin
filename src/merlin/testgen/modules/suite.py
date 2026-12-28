"""Generate a repeatable workload per module and check its actual pre-OOT placement.

The mappings that the design declares choose what runs. A module runs if one of its PyTorch calls computes an operation of a
mapping (``formats.CALLS``), and once more at the tile size of a vector operation that its usual size does not fit. Every
matmul mapping that placement would not choose by itself gets a run of ``PRODUCT``, a module that is nothing but one matmul.
The report says for every mapping whether a checked program placed it.
"""

import json
from collections import Counter
from inspect import signature
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.contracts.isa.policy import forbidden, instruction_uses
from merlin.contracts.numerics.arithmetic import floating, signed
from merlin.testgen.qualification.operations import catalog

from .sizes import usual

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


def _workload(folder, name, profile, seed, sweep, files, sizes):
    folder.mkdir()
    (folder / "model.py").write_text("from merlin.testgen.modules.library import build\n")
    (folder / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "module_tests"\nentry = "model:build"\n'
        f'seed = {seed}\n\n[params]\nnames = {json.dumps([name])}\nmkn = {json.dumps(profile["mkn"])}\n'
        f'sweep = {json.dumps(sweep)}\nfiles = {json.dumps(files)}\n\n[params.formats]\n'
        f'operand = "{profile["operand"]}"\nvector = "{profile["vector"]}"\nadmitted = {json.dumps(profile.get("admitted", []))}\n\n'
        + "\n".join(["[params.sizes]", *(f"{key} = {size}" for key, size in sizes.items()), ""])
    )


def _users(table, calls):
    """The modules that call for each mapping."""
    from .formats import CALLS

    return {name: sorted(module for module, found in calls.items()
                         if any(found & CALLS.get(op, {op}) for op in row["operations"]))
            for name, row in table["mappings"].items()}


def _runs(names, users, table, examples, available, mapping):
    """{run: (module, the only matmul mapping it may use, sizes)}"""
    runs = {name: (name, None, {}) for name in names}
    longest = max(available[mapping]["mkn"])
    for name, row in table["mappings"].items():
        if row["family"] != "elementwise" or not row["geometry"]:
            continue
        rows, columns = row["geometry"]
        tile = {"tokens": min(rows, longest), "width": columns, "hidden": columns}
        for module in set(names).intersection(users[name]):
            takes = {"tokens", "width", *signature(examples[module].module).parameters}
            if not examples[module].sweep and any(usual(longest)[size] > tile[size] for size in takes & tile.keys()):
                runs[f"{module}_{tile['tokens']}x{columns}"] = module, None, tile
    if PRODUCT in names:
        runs |= {f"{PRODUCT}_{other}": (PRODUCT, other, {}) for other in sorted(available.keys() - {mapping})}
    return runs


def _coverage(users, missing, results):
    """What the checked programs did with each mapping. An ``offered`` one had a region, but placement chose another mapping. An
    ``unmatched`` one has modules that call for it, but no region with its arithmetic and shape."""
    placed, offered = Counter(), Counter()
    for row in results:
        placed.update(row["placements"])
        offered.update(row["candidates"])
    return {name: {"modules": modules, "dispatches": placed[name], "status":
                   "excluded" if name in missing else "placed" if placed[name] else "offered" if offered[name]
                   else "unmatched" if modules else "untested"} for name, modules in users.items()}


def _failure(row):
    if "refusal" in row:
        return row["refusal"]
    if not row["rewrite"]["ok"]:
        return "rewrite check failed"
    if not row["interface_check"]["ok"]:
        return "final interface check failed"
    if above := [error for error in row.get("device_arithmetic", ()) if not error["ok"]]:
        return "above the error limit of the design: " + ", ".join(
            f"{error['mapping']} {error['tile_rel_l2']:.4g} > {error['maximum']}" for error in above)
    return "source output outside tolerance"


def run_modules(design, out, *, names=None, mapping=None, seed=0, sweep=False, files=(), compiler=None,
                tolerance=0.0):
    """Run the modules that the design has mappings for, or ``names``. One refusal cannot remove the results of another module."""
    import torch
    from m2m.capture import capture

    from merlin.testgen.qualification.panel import qualify

    from .library import EXAMPLES, build, registry

    if not 0 <= tolerance < 1:
        raise ValueError("expected a relative tolerance in [0, 1)")
    table = catalog(design)
    available, missing = profiles(design, table)
    if mapping is None and available:
        mapping = max(sorted(available), key=lambda key: max(available[key]["mkn"]))
    if mapping not in available:
        raise ValueError(f"no usable module profile for {mapping!r}, available={sorted(available)}, reasons={missing}")
    profile = available[mapping]
    files = [str(Path(f).resolve(strict=True)) for f in files]
    examples = registry(files)
    calls = {program.name: program.module.calls for program in build(
        {"names": sorted(examples), "mkn": profile["mkn"], "sweep": False, "files": files,
         "formats": {key: profile[key] for key in ("operand", "vector")}}, seed=seed)}
    users = _users(table, calls)
    names = list(names or sorted(examples.keys() - EXAMPLES.keys() | set().union(*users.values())))
    if len(names) != len(set(names)) or any(n not in examples or not n.isidentifier() for n in names):
        raise ValueError(f"expected distinct registered module names from {sorted(examples)}")
    out = Path(out)
    out.mkdir(parents=True)
    write_pretty_json(out / "operations.json", table)
    runs = _runs(names, users, table, examples, available, mapping)
    rows, results = {}, []
    report = {
        "schema": "merlin.module_tests.v1", "design_sha256": design.sha256, "seed": seed,
        "source_profile": profile, "profile_mapping": mapping, "available_profiles": available, "tolerance": tolerance,
        "unavailable": missing, "sweep": sweep, "modules": rows, "device_execution": "unmeasured",
        "scope": "source storage formats and pre-OOT placement only; no block scale simulation",
        "requested": names, "torch": str(torch.__version__),
        "library_sha256": {name: sha256_file(Path(__file__).with_name(name))
                           for name in ("library.py", "formats.py", "sizes.py")},
        "files": {path: sha256_file(Path(path)) for path in files},
    }
    for name, (module, product, sizes) in runs.items():
        folder = out / name
        folder.mkdir()
        workload = folder / "workload"
        _workload(workload, module, available[product or mapping], seed, sweep, files, sizes)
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
            results += [programs[program] for program in checked["checked_programs"]]
            rows[name]["failures"] = {
                program: _failure(row)
                for program, row in programs.items() if program not in checked["checked_programs"]
            }
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            rows[name] = {"stage": stage, "refusal": f"{type(exc).__name__}: {exc}"}
        report["complete"] = len(rows) == len(runs)
        report["operations"] = _coverage(users, missing, results)
        report["summary"] = {
            "module_refusals": sum("refusal" in row for row in rows.values()),
            **{field: sum(row.get(field, 0) for row in rows.values())
               for field in ("programs", "refused", "exact_outputs", "checked", "checked_with_dispatch")},
        }
        write_pretty_json(out / "report.json", report)
    return report
