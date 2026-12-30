"""Check whether generated command programs actually exercise each declared case."""

import argparse
from collections import Counter
from dataclasses import replace
from math import lcm
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.operands import (
    commands,
    is_setting,
    operation,
    references,
    tiles,
)
from merlin.oot import spec_test
from merlin.oot.engines import select
from merlin.verification.command_stream import Abstained, Refuted
from merlin.verification.tile_numerics import ConversionDisagreement

from .state import trace


def _without_step(generator, program):
    """Reinterpret the remaining steps, keeping the original readback extent even for an omitted store."""
    start = program.target_step
    steps = program.steps[:start] + program.steps[start + 1:]
    expected = generator.predict(steps)
    if program.expected:
        expected.setdefault(max(program.expected), spec_test.SENTINEL)
    return replace(program, steps=steps, expected=expected, waits=generator.waits, target_step=-1)


def _observe(generator, program):
    """A known byte must differ when the command and its own settings are omitted."""
    expected = program.expected
    unknown = sum(value is None for value in expected.values())
    result = {"predicted_bytes": len(expected) - unknown, "unknown_bytes": unknown,
              "expected_sha256": canonical_sha256(sorted(expected.items()))}
    try:
        control = _without_step(generator, program).expected
    except (Refuted, Abstained) as error:
        return {**result, "control_error": str(error)}
    result["omitted_sha256"] = canonical_sha256(sorted(control.items()))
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
        if identity := case.get("identity"):
            raise Abstained(f"{identity}: dependencies declared without a standalone numerical evaluator")
        raise Abstained("operation is undescribed")
    if not case["writes"] or not any(isinstance(r, dict) and r["memory"] != "host"
                                     for r in case["reads"] + case["writes"]):
        raise Abstained("the generator needs an addressable local tile")
    program = generator.case(key, case, witness=True)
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


def _ignored_trials(isa, trials):
    """An unchanged program or a failed baseline cannot demonstrate padding invariance."""
    eligible = []
    for row, case in trials:
        if not row["canonical"]["matched"]:
            row["unused_bits"] = "no passing baseline"
            continue
        changed = 0
        for step in case.steps:
            for key, fields in step:
                _, clean = spec_test.words(isa, key, fields, perturb_unused=False)
                _, noisy = spec_test.words(isa, key, fields, perturb_unused="ignored")
                changed += sum((a ^ b).bit_count() for a, b in zip(clean, noisy, strict=True))
        row["ignored_bit_flips"] = changed
        if changed:
            eligible.append((row, case))
        else:
            row["unused_bits"] = "no_declared_ignored_bits"
    return eligible


def _omission_trials(generator, trials):
    """Require a fully predicted baseline and an observable omission for every output."""
    for row, program in trials:
        if row["device"] != "matched":
            continue
        evidence = row["attempts"][row["selected"]]
        if not evidence.get("distinguishing_bytes"):
            continue
        control = _without_step(generator, program)
        if canonical_sha256(sorted(control.expected.items())) != evidence["omitted_sha256"]:
            raise ValueError("omission prediction changed since probe generation")
        if not any(control.steps) or None in control.expected.values():
            continue
        yield row, control


def _run_arm(design, out, arm, trials, *, seed, jobs, choice):
    results = spec_test.run(design, design.name, out / arm, seed=seed, jobs=jobs,
                            cases=[case for _, case in trials], choice=choice,
                            perturb_unused="ignored" if arm == "perturbed" else False)
    for i, ((row, _), result) in enumerate(zip(trials, results, strict=True)):
        folder = out / arm / f"{i:03d}"
        row[arm] = {"matched": result.passed, "detail": result.detail, "execution": f"{arm}/{i:03d}",
                    "source_sha256": sha256_file(folder / "case.c"), "elf_sha256": sha256_file(folder / "case.elf")}


def _check_updates(design, out, *, seed, choice, jobs, attempts):
    """For each eligible field isolate the setting change from the consuming instruction."""
    from dataclasses import asdict

    from .updates import candidates, trial

    rows, pending = [], []
    for update in candidates(design):
        row = {**asdict(update), "status": "blocked", "refusals": []}
        rows.append(row)
        if len(design.software["transfers"]) != 1:
            row["refusals"].append("expected one data mover")
            continue
        generator = spec_test.generator(design, seed, driver=choice.engine.driver)
        for _ in range(attempts):
            try:
                evidence, programs = trial(design, generator, update)
                for program in programs:
                    spec_test.source(design.isa, program, generator.inputs, perturb_unused=False)
            except (Abstained, Refuted, ValueError) as error:
                row["refusals"].append(str(error))
                continue
            row.update(evidence, status="failed")
            pending.append((row, programs))
            break
    arms = ("full", "patched", "unpatched")
    for index, arm in enumerate(arms):
        if not pending:
            break
        trials = [(row, programs[index]) for row, programs in pending]
        _run_arm(design, out, arm, trials, seed=seed, choice=choice, jobs=jobs)
        pending = [(row, programs) for row, programs in pending if row[arm]["matched"]]
    for row, _ in pending:
        if len({row[arm]["source_sha256"] for arm in arms}) != len(arms):
            raise ValueError("setting update did not change the executed program")
        row["status"] = "matched"
    return rows


def _execute(design, out, scheduled, runnable, *, seed, choice, jobs, probe_unused, generator, check_omissions):
    baseline = list(zip(scheduled, runnable, strict=True))
    arms = ["canonical"]
    if check_omissions:
        arms.append("omitted")
    if probe_unused:
        arms.append("perturbed")
    for arm in arms:
        trials = baseline
        if arm == "omitted":
            trials = list(_omission_trials(generator, baseline))
        if arm == "perturbed":
            trials = _ignored_trials(design.isa, baseline)
        if not trials:
            continue
        _run_arm(design, out, arm, trials, seed=seed, jobs=jobs, choice=choice)
        for row, _ in trials:
            passed = row[arm]["matched"]
            if arm == "canonical":
                row["device"] = "failed"
                if passed:
                    row["device"] = "matched" if row["prediction"] == "complete" else "known_bytes_matched"
            elif arm == "omitted":
                if row["canonical"]["source_sha256"] == row[arm]["source_sha256"]:
                    raise ValueError("omission did not change the executed program")
                row["omission"] = "matched" if passed else "failed"
            elif row["canonical"]["source_sha256"] == row[arm]["source_sha256"]:
                row["unused_bits"] = "unchanged"
            else:
                row["unused_bits"] = "matched" if passed else "sensitive"


def generate(design, out, *, seed=0, attempts=3, engine=None, sims=None, jobs=2, probe_unused=False,
             check_omissions=False, images=False):
    """One obligation per non-setting case, with explicit gaps and optional host simulation."""
    if images and engine:
        raise ValueError("select native images or host simulation")
    if check_omissions and not engine:
        raise ValueError("checking omissions requires a simulator")
    if probe_unused and not engine:
        raise ValueError("testing unnamed bits requires a simulator")
    if attempts < 1 or jobs < 1:
        raise ValueError("attempts and jobs must be positive")
    out = Path(out)
    out.mkdir(parents=True)
    rows, runnable, scheduled = [], [], []
    choice = select(design.name, engine=engine, sims=sims) if engine else None
    if choice and not choice.engine_build.get("pinned"):
        raise ValueError("command qualification requires a pinned simulator")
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
            if check_omissions:
                row["omission"] = "blocked"
            rows.append(row)
            if not generator:
                row["reason"] = "command programs require exactly one declared data mover"
                continue
            best = None
            for _ in range(attempts):
                try:
                    program, evidence = _draw(design, generator, key, index, case)
                except ConversionDisagreement as error:
                    row["attempts"].append({"refusal": str(error), "conversion_disagreement": error.report})
                    continue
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

                control = _without_step(generator, best).expected
                if canonical_sha256(sorted(control.items())) != row["attempts"][row["selected"]]["omitted_sha256"]:
                    raise ValueError("omission prediction changed since probe generation")
                known = control.keys() <= best.expected.keys() and None not in control.values()
                omitted = {k: control.get(k, spec_test.SENTINEL) for k in best.expected} if known else None
                row["image"] = export(design, best, out / f"image-{len(rows) - 1}", omitted_expected=omitted)
            if engine and row["prediction"] in ("complete", "partial"):
                try:
                    spec_test.source(design.isa, best, generator.inputs, perturb_unused=False)
                except ValueError as error:
                    row.update(device="blocked", reason=str(error))
                    continue
                scheduled.append(row)
                runnable.append(best)
    build = choice.engine_build if choice else None
    if runnable:
        _execute(design, out, scheduled, runnable, seed=seed, choice=choice,
                 jobs=jobs, probe_unused=probe_unused, generator=generator, check_omissions=check_omissions)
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
    if check_omissions:
        report["omissions"] = dict(Counter(r["omission"] for r in rows))
        report["updates"] = _check_updates(design, out, seed=seed, choice=choice, jobs=jobs, attempts=attempts)
        report["stride_updates"] = dict(Counter(r["status"] for r in report["updates"]))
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
    parser.add_argument("--check-omissions", action="store_true", help="execute paired programs without the tested step")
    parser.add_argument("--probe-unused", action="store_true", help="repeat passing programs with explicitly ignored payload bits inverted")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.check_omissions and not args.engine:
        parser.error("--check-omissions requires --engine")
    report = generate(load_design(args.spec), args.out, seed=args.seed, attempts=args.attempts,
                      engine=args.engine, jobs=args.jobs, sims=args.spec.parent / "sims", probe_unused=args.probe_unused,
                      images=args.images, check_omissions=args.check_omissions)
    print(report["predictions"], report["execution"], report["unused_bits"])
    if args.check_omissions:
        print(report["omissions"], "omission controls", report["stride_updates"], "partial stride updates")
    failed = (not report["cases"] or "sensitive" in report["unused_bits"]
              or args.check_omissions and (set(report["omissions"]) != {"matched"}
                                           or not set(report["stride_updates"]) <= {"matched"})
              or any(r["prediction"] != "complete" or args.engine and r["device"] != "matched" for r in report["cases"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
