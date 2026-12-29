"""Check whether generated command programs actually exercise each declared case."""

import argparse
from collections import Counter
from math import lcm
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operands import commands, is_setting, operation, references, tiles
from merlin.oot import spec_test
from merlin.oot.engines import select
from merlin.verification.command_stream import Abstained, Machine, Refuted


def trace(design, program):
    """Resolve the selected predicate and its input settings from the issued commands."""
    machine = Machine(design)
    writers = {}
    for step, group in enumerate(program.steps):
        for position, (key, fields) in enumerate(group):
            name, form = machine.commands[key]
            if step == program.target_step and position == len(group) - 1:
                values = {**machine.fixed[key.partition(".")[0]], **fields}
                for index, case in enumerate(form["cases"]):
                    if all(bool(machine.value(expr, values)) == expected for expr, expected in case["when"]):
                        break
                else:
                    raise Abstained("no described predicate selected")
                reads = []
                for ref in dict.fromkeys(tuple(r) for r in references(case) if r[0] == "last"):
                    scope = ref[1:-1]
                    if len(scope) == 2 and isinstance(scope[1], str):
                        scope = (scope[0], values[scope[1]])
                    value = machine.value(list(ref), values)
                    writer_step, writer_pos = writers[scope]
                    reads.append({"setting": list(scope), "field": ref[-1], "value": value,
                                  "writer": writers[scope], "writer_form": program.steps[writer_step][writer_pos][0]})
                return key, index, reads
            if is_setting(form):
                machine.operands(key, fields)
                bank = (fields[form["bank"]],) if form.get("bank") else ()
                writers[name, *bank] = [step, position]
    raise Abstained("no tested command")


def _observe(generator, program):
    """A known byte must differ when the command and its own settings are omitted."""
    expected = program.expected
    unknown = sum(value is None for value in expected.values())
    result = {"predicted_bytes": len(expected) - unknown, "unknown_bytes": unknown,
              "expected_sha256": canonical_sha256(sorted(expected.items()))}
    steps = program.steps
    try:
        control = generator.predict(steps[:program.target_step] + steps[program.target_step + 1:])
    except (Refuted, Abstained) as error:
        return {**result, "control_error": str(error)}
    changed = [at for at, value in expected.items() if value is not None
               and control.get(at, spec_test.SENTINEL) not in (None, value)]
    result["distinguishing_bytes"] = len(changed)
    if program.readbacks:
        result["outputs"] = [{"range": [lo, hi], "distinguishing_bytes": sum(lo <= i < hi for i in changed)}
                             for lo, hi in program.readbacks]
        if not all(row["distinguishing_bytes"] for row in result["outputs"]):
            result["distinguishing_bytes"] = 0
    if changed:
        at = min(changed)
        result["witness"] = {"offset": at, "expected": expected[at],
                             "without_step": control.get(at, spec_test.SENTINEL)}
    return result


def _place_buffers(generator):
    """Relocate prediction-only buffers for narrow absolute host address fields."""
    isa = generator.isa
    limits = [isa.limits[key][tile["at"][1]] for key, form in isa.forms.items() for tile in tiles(form)
              if tile["memory"] == "host" and isinstance(tile["at"], list) and tile["at"][0] == "this"]
    if not limits or min(limits) >= generator.output.stop - 1:
        return
    alignment = lcm(8, *(isa.mover[side]["address_multiple"] for side in ("load", "store")))
    generator.input_at = alignment  # keep address zero available as a sentinel
    first = alignment * (1 + (len(generator.inputs) + alignment - 1) // alignment)
    generator.output = range(first, first + len(generator.output))


def _draw(design, generator, key, index, case):
    if not case["op"] and not case.get("numerical"):
        raise Abstained("operation is undescribed")
    if not case["writes"] or not any(isinstance(r, dict) and r["memory"] != "host"
                                     for r in case["reads"] + case["writes"]):
        raise Abstained("the generator needs an addressable local tile")
    program = generator.case(key, case)
    modes = {m["id"]: m for m in design.isa["instructions"]}
    for step in program.steps:
        for name, fields in step:
            # A direct word is already concrete. Register contents and domain values
            # still need materialization by the selected emitter.
            mode = modes[name.partition(".")[0]]
            if (not mode.get("payloads") and not mode["operand_domains"]
                    and not any(r["register_file"] == "scalar_register" for r in mode.get("register_operands", ()))):
                encode(modes.values(), name, fields)
            for field, value in fields.items():
                limit = generator.isa.limits[name].get(field)
                if limit is not None and not 0 <= value <= limit:
                    raise Abstained(f"{name}.{field}={value} exceeds operand range 0..{limit}")
    selected, actual, reads = trace(design, program)
    if (selected, actual) != (key, index):
        raise Abstained(f"requested {key}[{index}], issued {selected}[{actual}]")
    result = {"target_step": program.target_step, "settings": reads, **_observe(generator, program)}
    return program, result


def _setting_usage(isa, rows):
    """Separate latch declarations from reads in the selected target steps, excluding setup traffic."""
    usage = {}
    for key, name, _, form in commands(isa):
        if is_setting(form):
            usage[key] = {"name": name, "bank": form.get("bank"), "consumers": [], "reads": 0}
    for key, _, _, form in commands(isa):
        names = {r[1] for r in references(form.get("cases", ())) if r[0] == "last"}
        for item in usage.values():
            if item["name"] in names:
                item["consumers"].append(key)
    for owner, rule in isa.get("controllers", {}).items():
        if rule["kind"] != "launch":
            continue
        launch = next(key for key, *_ in commands(isa) if key.partition(".")[0] == owner)
        for key, item in usage.items():
            if key.partition(".")[0] in rule["configured_by"] and launch not in item["consumers"]:
                item["consumers"].append(launch)
    for row in rows:
        if "selected" not in row:
            continue
        for read in row["attempts"][row["selected"]]["settings"]:
            usage[read["writer_form"]]["reads"] += 1
    return usage


def _execute(design, out, scheduled, runnable, *, seed, choice, jobs, probe_unused):
    if not choice.engine_build.get("pinned"):
        raise ValueError("command qualification requires a pinned simulator")
    for arm in (["canonical", "perturbed"] if probe_unused else ["canonical"]):
        results = spec_test.run(design, design.name, out / arm, seed=seed, jobs=jobs, cases=runnable,
                                perturb_unused="including_reserved" if arm == "perturbed" else False, choice=choice)
        for i, (row, result) in enumerate(zip(scheduled, results, strict=True)):
            folder = out / arm / f"{i:03d}"
            row[arm] = {"matched": result.passed, "detail": result.detail, "execution": f"{arm}/{i:03d}",
                        "source_sha256": sha256_file(folder / "case.c"), "elf_sha256": sha256_file(folder / "case.elf")}
            if arm == "canonical":
                row["device"] = "failed"
                if result.passed:
                    row["device"] = "matched" if row["prediction"] == "complete" else "known_bytes_matched"
            elif row["canonical"]["source_sha256"] == row[arm]["source_sha256"]:
                row["unused_bits"] = "unchanged"
            elif not row["canonical"]["matched"]:
                row["unused_bits"] = "no passing baseline"
            else:
                row["unused_bits"] = "matched" if result.passed else "sensitive"
    return choice.engine_build


def generate(design, out, *, seed=0, attempts=3, engine=None, sims=None, jobs=2, probe_unused=False, images=False):
    """One obligation per non-setting case, with explicit gaps and optional host simulation."""
    if images and engine:
        raise ValueError("select native images or host simulation")
    if probe_unused and not engine:
        raise ValueError("testing unnamed bits requires a simulator")
    if attempts < 1 or jobs < 1:
        raise ValueError("attempts and jobs must be positive")
    out = Path(out)
    out.mkdir(parents=True)
    rows, runnable, scheduled = [], [], []
    choice = select(design.name, engine=engine, sims=sims) if engine else None
    driver = choice.engine.driver if choice else None
    generator = spec_test.generator(design, seed, driver=driver) if len(design.software["transfers"]) == 1 else None
    if generator:
        if not engine and not images:
            _place_buffers(generator)
        (out / "inputs.bin").write_bytes(generator.inputs)
    for key, _, _, form in commands(design.isa):
        for index, case in enumerate(form.get("cases", ())):
            if case["op"] == "config":
                continue
            row = {"form": key, "case": index, "operation": operation(case, driver) or case.get("identity"), "attempts": [],
                   "prediction": "blocked", "device": "unmeasured"}
            rows.append(row)
            if not generator:
                row["reason"] = "command programs require exactly one declared data mover"
                continue
            best = None
            for _ in range(attempts):
                try:
                    program, evidence = _draw(design, generator, key, index, case)
                except (Abstained, Refuted, ValueError) as error:
                    row["attempts"].append({"refusal": str(error)})
                    continue
                row["attempts"].append(evidence)
                observable = bool(evidence.get("distinguishing_bytes"))
                complete = observable and not evidence["unknown_bytes"]
                if not best or complete or (observable and row["prediction"] == "unobservable"):
                    best = program
                    row["prediction"] = "complete" if complete else "partial" if observable else "unobservable"
                    row["selected"] = len(row["attempts"]) - 1
                if complete:
                    break
            if best is None:
                continue
            path = out / f"program-{len(rows) - 1}.json"
            write_pretty_json(path, {"steps": best.steps, "waits": sorted(best.waits), "target_step": best.target_step})
            row.update(program=path.name, sha256=sha256_file(path))
            if images and row["prediction"] == "complete":
                from .native import export

                row["image"] = export(design.isa, best, out / f"image-{len(rows) - 1}")
            if engine and row["prediction"] in ("complete", "partial"):
                try:
                    spec_test.source(design.isa, best, generator.inputs, perturb_unused=False)
                except ValueError as error:
                    row.update(device="blocked", reason=str(error))
                    continue
                scheduled.append(row)
                runnable.append(best)
    build = None
    if runnable:
        build = _execute(design, out, scheduled, runnable, seed=seed, choice=choice,
                         jobs=jobs, probe_unused=probe_unused)
    report = {"schema": "merlin.command_probes.v1", "design_sha256": design.sha256, "seed": seed,
              "inputs_base": generator.input_at if generator else None,
              "outputs_base": generator.output.start if generator else None,
              "inputs_sha256": sha256_file(out / "inputs.bin") if generator else None, "engine": engine,
              "engine_build": build, "attempt_limit": attempts,
              "settings": _setting_usage(design.isa, rows),
              "scope": "declared non-setting ISA cases with local storage and one data mover",
              "unused_bits": dict(Counter(r["unused_bits"] for r in rows if "unused_bits" in r)),
              "predictions": dict(Counter(row["prediction"] for row in rows)),
              "execution": dict(Counter(row["device"] for row in rows)), "cases": rows}
    write_pretty_json(out / "streams.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--engine", help="declared host simulator for trusted designs")
    parser.add_argument("--images", action="store_true", help="emit serialized native RV32 probe images and byte oracles")
    parser.add_argument("--probe-unused", action="store_true", help="repeat on a simulator with unnamed bits randomized")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    report = generate(load_design(args.spec), args.out, seed=args.seed, attempts=args.attempts,
                      engine=args.engine, jobs=args.jobs, sims=args.spec.parent / "sims", probe_unused=args.probe_unused, images=args.images)
    print(report["predictions"], report["execution"], report["unused_bits"])
    failed = (not report["cases"] or "sensitive" in report["unused_bits"]
              or any(r["prediction"] != "complete" or args.engine and r["device"] != "matched" for r in report["cases"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
