"""Time the kernel objects of one archived compiler on the pinned Annotated Spike. The archive is not distributed."""

import argparse
import csv
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.oot.grading.archive import ARCHIVE
from merlin.oot.grading import historical_cases, measurement, phase, run

SYSTEM = "F10-FULL-NOREF-NOCCA"


def archive_rows(archive, cases):
    slots, firesim = {}, {}
    for manifest in sorted(archive.glob("measurements/cca-raw-full-v1-s*/image-manifest.json")):
        for slot in measurement.read(manifest)["slots"]:
            if slot["system"] != SYSTEM:
                continue
            name = slot["case_id"]
            fields = ("abi", "kernel_o_sha256", "outputs", "caller_intermediates")
            if name in slots and any(slot[k] != slots[name][k] for k in fields):
                raise ValueError(f"{name} has inconsistent archive receipts")
            slots[name] = slot
        with manifest.with_name("results.csv").open() as stream:
            for row in csv.DictReader(stream):
                if (row["system"] != SYSTEM or row["cache_profile"] != "warm_repeat"
                        or row["rankable"] != "True" or not row["median_cycles"]):
                    continue
                name = row["case_id"]
                operands, outputs = historical_cases.tensor_order(cases[name])
                for field, names in (("input_sha256s", operands), ("reference_sha256s", outputs)):
                    if json.loads(row[field]) != {k: cases[name]["tensors"][k]["sha256"] for k in names}:
                        raise ValueError(f"{name} has different fixture bytes in the measurement")
                firesim.setdefault(name, []).append(int(row["median_cycles"]))
    if slots.keys() != cases.keys():
        raise ValueError("archive image manifests do not cover the exact historical roster")
    return slots, firesim


def adapter_source(case, slot):
    """Match the frozen caller ABI by tensor identity, including multiple live results."""
    operands, outputs = historical_cases.tensor_order(case)
    names = operands + outputs
    if (slot["caller_intermediates"] or sorted(names) != sorted(slot["abi"])
            or outputs != slot["outputs"] or len(set(names)) != len(names)):
        raise ValueError("unsupported archive ABI or output order")
    params = ", ".join(f"{'' if k in outputs else 'const '}void *arg{i}" for i, k in enumerate(names))
    args = ", ".join(f"(void *)arg{names.index(k)}" for k in slot["abi"])
    prototype = ", ".join("void *" for _ in names)
    return (f"extern void kernel_entry({prototype});\n"
            "extern void kernel_complete(void);\n"
            f"void forward({params}) {{ kernel_entry({args}); kernel_complete(); }}\n")


def inventory(archive):
    path = historical_cases.pinned(archive, {"path": ARCHIVE["INVENTORY"], "sha256": ARCHIVE["INVENTORY_SHA256"]})
    return {row["path"]: row["sha256"] for row in measurement.read(path)["files"]}


def checked_object(archive, files, case, slot):
    def pinned(leaf):
        name = f"kernels/{SYSTEM}/{case['case_id']}/{leaf}"
        return historical_cases.pinned(archive, {"path": name, "sha256": files[name]})

    obj = pinned("kernel.o")
    original = measurement.read(pinned("result.json"))
    if (original["system"] != SYSTEM or original["case_id"] != case["case_id"]
            or original["interface_sha256"] != case["interface_sha256"]
            or not sha256_file(obj) == slot["kernel_o_sha256"] == original["kernel_sha256"]):
        raise ValueError(f"{obj} failed the object or interface check")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "fixtures", "captures", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.jobs < 1 or args.timeout < 1:
        parser.error("jobs and timeout must be positive")
    args.out = args.out.resolve()
    files = inventory(args.archive)
    catalog = args.fixtures / "cases.json"
    jobs = list(historical_cases.cases(args.fixtures, args.captures))
    cases = {case["case_id"]: case for case in measurement.read(catalog)["cases"]}
    slots, firesim = archive_rows(args.archive, cases)
    tools = run.Tools.find()
    choice = run.select(ARCHIVE["target"], tools=tools, fidelity="cycle-approx")
    phase.check_runtime_evidence(choice)
    args.out.mkdir(parents=True)

    def replay(job):
        name, program, load = job
        slot = slots[name]
        obj = checked_object(args.archive, files, cases[name], slot)
        dest = args.out / name
        dest.mkdir()
        adapter = dest / "historical-abi.c"
        adapter.write_text(adapter_source(cases[name], slot))
        sources = phase.harness(dest, run.signature(program.text), *load(), exact_float=True, warmup=True)
        elf = dest / "forward.elf"
        result = run.Outcome(name, program.family, program.shape, False)
        with cpu_pool.slot(label="link " + name):
            error = tools.link([*sources, adapter, obj], elf)
            if error:
                raise ValueError(f"{name} failed to link. {error}")
            result.elf, result.sha256 = str(elf), sha256_file(elf)
        with choice.engine.hold(label="historical replay " + name):
            choice.engine.execute(tools, [run.Job(elf, dest, ARCHIVE["target"], result, None)], args.timeout)
        report = measurement.read(dest / "spike-timing.json")
        if not (result.passed and measurement.genuine_cycles(result.cycles)
                and report["execution_completed"] and report["timing_complete"]
                and report["estimated_cycles"] == result.cycles
                and report["model_sha256"] == choice.engine_build["sha256"]["model"]
                and report["elf_sha256"] == measurement.counter_scope(report).get("elf_sha256") == result.sha256):
            raise ValueError(f"{name} has no valid result and timing pair. {result.detail}")
        row = dict(family=program.family, passed=result.passed, cycles=result.cycles, elf_sha256=result.sha256,
                   object_sha256=slot["kernel_o_sha256"],
                   firesim_cycles=statistics.median(firesim[name]) if name in firesim else None)
        measurement.write(dest / "outcome.json", dict(row, engine=choice.engine_build))
        return name, row

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(replay, jobs))
    path = args.out / "historical-reference.json"
    measurement.write(path, dict(schema=historical_cases.REFERENCE_SCHEMA, name=SYSTEM, catalog_sha256=sha256_file(catalog),
                                 protocol=measurement.WARM_PROTOCOL, engine=choice.engine_build, cases=results))
    historical_cases.timed_reference(path, catalog, choice.engine_build)
    print(path)


if __name__ == "__main__":
    main()
