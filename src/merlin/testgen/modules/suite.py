"""Generate a repeatable workload per module and check its actual pre-OOT placement.

The design decides what a module tests: its products give the sizes and formats, and placement compares each computation with
the operations that it declares. Every matmul mapping that is not excluded gets a run of ``PRODUCT``, a module that is nothing
but one matmul, in which placement cannot choose another one.
The report says for every mapping whether a checked program placed it.
"""

import json
from collections import Counter, defaultdict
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
        f'operand = "{profile["operand"]}"\nvector = "{profile["vector"]}"\nadmitted = {json.dumps(profile.get("admitted", []))}\n'
    )


def _coverage(mappings, missing, results):
    """What the checked programs did with each mapping. An ``offered`` one fits a program, but placement chose another one."""
    placed, offered = defaultdict(Counter), defaultdict(set)
    for module, row in results:
        for name in row["candidates"]:
            offered[name].add(module)
        for name, count in row["placements"].items():
            placed[name][module] += count
    return {name: {"modules": sorted(placed[name] or offered[name]), "dispatches": placed[name].total(), "status":
                   "excluded" if name in missing else "placed" if placed[name] else "offered" if offered[name] else "untested"}
            for name in mappings}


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
        runs |= {f"{PRODUCT}_{other}": (PRODUCT, other) for other in sorted(available.keys() - {mapping})}
    rows, results = {}, []
    report = {
        "schema": "merlin.module_tests.v1", "design_sha256": design.sha256, "seed": seed,
        "source_profile": profile, "profile_mapping": mapping, "available_profiles": available, "tolerance": tolerance,
        "unavailable": missing, "sweep": sweep, "modules": rows, "device_execution": "unmeasured",
        "scope": "pre-OOT placement and the arithmetic of the specification; no simulator",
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
            results += [(module, programs[program]) for program in checked["checked_programs"]]
            rows[name]["failures"] = {
                program: _failure(row)
                for program, row in programs.items() if program not in checked["checked_programs"]
            }
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            rows[name] = {"stage": stage, "refusal": f"{type(exc).__name__}: {exc}"}
        report["complete"] = len(rows) == len(runs)
        report["operations"] = _coverage(table["mappings"], missing, results)
        report["summary"] = {
            "module_refusals": sum("refusal" in row for row in rows.values()),
            **{field: sum(row.get(field, 0) for row in rows.values())
               for field in ("programs", "refused", "exact_outputs", "checked", "checked_with_dispatch")},
        }
        write_pretty_json(out / "report.json", report)
    return report
