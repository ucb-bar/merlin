"""Replay the original library objects in the current historical harness."""

from pathlib import Path

from merlin.common import cpu_pool
from merlin.oot.grading.archive import ARCHIVE
from merlin.common.digest import sha256_file
from merlin.oot.grading import historical_cases, measurement, phase, run
from merlin.runtime.abi import Param
from merlin.runtime.toolchain import host_link_inputs

SYSTEMS = tuple(ARCHIVE["SYSTEMS"])
INVENTORY = ARCHIVE["INVENTORY"]
INVENTORY_SHA256 = ARCHIVE["INVENTORY_SHA256"]


def _adapter(arguments, order):
    if len(order) != len(arguments) or set(order) != set(arguments):
        raise ValueError("archived library ABI differs from the checked historical case")
    parameters = ", ".join(f"void *p{i}" for i in range(len(arguments)))
    operands = ", ".join(f"(int64_t)(uintptr_t)p{arguments.index(name)}" for name in order)
    types = ", ".join("int64_t" for _ in arguments)
    return (f"#include <stdint.h>\nextern void kernel_entry({types});\n"
            f"extern void kernel_complete(void);\nvoid forward({parameters}) {{\n"
            f"  kernel_entry({operands});\n  kernel_complete();\n}}\n")


def replay(archive, panel, captures, out, *, names=None, jobs=None, timeout=900):
    """Link the pinned objects into the same exact-output, warm-call harness as the candidate."""
    archive, panel, captures, out = map(Path.resolve, (archive, panel, captures, out))
    inventory = historical_cases.pinned(archive, {"path": INVENTORY, "sha256": INVENTORY_SHA256})
    files = {row["path"]: row["sha256"] for row in measurement.read(inventory)["files"]}
    catalog = {row["case_id"]: row for row in measurement.read(panel / "cases.json")["cases"]}
    cases = list(historical_cases.cases(panel, captures, names=names))
    selected = {case for case, _, _ in cases}
    if not selected or (names and selected != set(names)):
        raise ValueError("requested library replay case is outside the frozen historical panel")
    tools = run.Tools.find()
    choice = run.select(ARCHIVE["target"], fidelity="cycle-approx", tools=tools)
    phase.check_runtime_evidence(choice)
    identity = {"catalog_sha256": historical_cases.CATALOG_SHA256, "inventory_sha256": INVENTORY_SHA256,
                "programs": [case for case, _, _ in cases], "protocol": measurement.WARM_PROTOCOL,
                "engine": choice.engine_build, "toolchain": measurement.toolchain_identity(tools),
                "core": measurement.compiler_identity(Path(__file__).resolve().parents[2])}

    with measurement.claim(out):
        session = measurement.open_measurement(out, identity)

        def run_case(job):
            system, index = job
            name, program, load_io = cases[index]
            if cached := session.completed(system, index, name):
                return cached
            case = catalog[name]
            inputs, outputs = historical_cases.tensor_order(case)
            arguments = inputs + outputs
            prefix = f"kernels/{system}/{name}"
            receipt_path, object_path = (f"{prefix}/{leaf}" for leaf in ("result.json", "kernel.o"))
            receipt = measurement.read(historical_cases.pinned(archive, {"path": receipt_path, "sha256": files[receipt_path]}))
            obj = historical_cases.pinned(archive, {"path": object_path, "sha256": files[object_path]})
            if (receipt["case_id"] != name or receipt["system"] != system
                    or receipt["interface_sha256"] != case["interface_sha256"]
                    or receipt["kernel_sha256"] != files[object_path]):
                raise ValueError(f"{system}/{name}: archived object receipt does not match the case")
            dest = out / system / name
            dest.mkdir(parents=True, exist_ok=True)
            outcome = run.Outcome(name, program.family, {}, False)
            elf = dest / "forward.elf"
            with cpu_pool.slot(label=f"link {system} {name}"):
                session.update(system, index, name, "compiling")
                params = [Param(key, case["tensors"][key]["dtype"], tuple(case["tensors"][key]["shape"]), key in outputs)
                          for key in arguments]
                sources = phase.harness(dest, params, *load_io(), exact_float=True, warmup=True)
                adapter = dest / "adapter.c"
                adapter.write_text(_adapter(arguments, receipt["abi_argument_order"]))
                outcome.detail = tools.link([*sources, adapter, obj], elf, link_inputs=host_link_inputs(tools.profile))
            if not outcome.detail:
                outcome.elf, outcome.sha256 = str(elf), sha256_file(elf)
                session.update(system, index, name, "queued")
                with choice.engine.hold(label=f"{system} {name}"):
                    session.update(system, index, name, "simulating")
                    choice.engine.execute(tools, [run.Job(elf, dest, ARCHIVE["target"], outcome)], timeout)
                if system == SYSTEMS[1]:
                    phase.require_device_work(outcome)
            session.finish(system, index, name, outcome)
            return outcome

        todo = [(system, index) for system in SYSTEMS for index in range(len(cases))]
        outcomes = run.ordered(run_case, todo, run.jobs_for(len(todo), jobs))
        result = {"schema": "merlin.historical_library_replay", **identity, "systems": {system: {} for system in SYSTEMS}}
        for (system, _), outcome in zip(todo, outcomes, strict=True):
            result["systems"][system][outcome.program] = {
                "passed": outcome.passed, "cycles": outcome.cycles if outcome.passed else None,
                "detail": outcome.detail, "elf_sha256": outcome.sha256,
                "timing_limitations": outcome.profile.get("unresolved", []),
            }
        measurement.write(out / "libraries.json", result)
        return result
