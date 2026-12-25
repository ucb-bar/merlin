#!/usr/bin/env python3
"""Public operation suite: the 57 device operations on every public program, as one grading tier.

``form-cases.jsonl`` holds quantized and exact forms of each operation; ``spec-cases.jsonl`` holds the reduced
core-ATen cases.  An expected result is the exact PyTorch result, except where a form states a quantized model of a
floating operation.  A case passes only when the compiler lowers it on the device with exact values, host work within
the grader's budget and a legal instruction trace.  Prints one verdict in the protocol of
``merlin.agent.nodes.steps.grade``.  The compiler runs only inside the sandbox recorded for its run.

Every step is the capsule grader's own: its entrypoint walk, functional oracle, trace check and host-work audit.  The
target, its kernel names, toolchain, simulator and opcodes come from the selected contract and facts
(``MERLIN_TARGET_CONTRACT``, ``MERLIN_RTL_FACTS`` and the tool variables the contract names).

    MERLIN_LOOP_WORKSPACE=<compiler package> MERLIN_TIER_SANDBOX=<sandbox.json> tier.py [CASE NAME PREFIX...]
"""

import contextlib
import functools
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SUITE = Path(__file__).resolve().parent
WORKERS = int(os.environ.get("OPERATION_TIER_WORKERS", "4"))
TIMEOUT = 120
# No case starts after this many seconds, so a slow compiler still gets a verdict before the caller's own limit.
START_LIMIT = float(os.environ.get("OPERATION_TIER_START_LIMIT", "300"))
OWNED_TENSORS = (
    "wrong interface: every tensor in the command buffer must be a program value or a declared compiler temporary"
)
ON_CPU = "computed on the CPU: this case must run on the accelerator"


class Rejected(Exception):
    """The case does not pass.  The message says what is wrong and what is required, then the detail."""


@contextlib.contextmanager
def required(sentence):
    """Put ``sentence`` in front of a failure of the wrapped step."""
    from merlin.targetgen.package_runtime import BackendDeclined

    try:
        yield
    except (BackendDeclined, Rejected):
        raise
    except subprocess.TimeoutExpired as failure:
        raise Rejected(f"timed out: each step of a case must finish within {TIMEOUT} seconds. {sentence}") from failure
    except Exception as failure:  # noqa: BLE001 -- whatever stopped this step, the case does not pass
        where = getattr(failure, "plane", type(failure).__name__)
        raise Rejected(f"{sentence}. {where}: {failure}") from failure


def load_cases(prefixes=()):
    cases = []
    for source in ("form-cases.jsonl", "spec-cases.jsonl"):
        cases += [json.loads(line) for line in (SUITE / source).read_text().splitlines()]
    return [c for c in cases if not prefixes or c["name"].startswith(tuple(prefixes))]


@functools.cache
def grader(package_path, calls):
    """The selected target, its functional oracle and backend, and the compiler behind its recorded sandbox."""
    from merlin_experiments.phase1.feedback.inrun_execution import InRunExecutor, RecordedSandbox

    from merlin.model_check.models import target_from_contract
    from merlin.runtime.backends import base
    from merlin.targetgen import capsule_runner, package_runtime

    target = target_from_contract()
    adapters = capsule_runner.oracle_adapters(target)
    executor = InRunExecutor(RecordedSandbox.load(os.environ["MERLIN_TIER_SANDBOX"], package_path), calls)
    package = package_runtime.load_package(package_path)
    return target, adapters[min(adapters)], base.get_backend(target), executor, package


def leaves(value):
    return [leaf for item in value for leaf in leaves(item)] if isinstance(value, list) else [value]


def pad_empty_tensors(command_buffer):
    """Give a tensor without elements one unused element: the shared harness cannot allocate an empty buffer."""
    document = json.loads(command_buffer.read_text())
    empty = [spec for spec in (document.get("tensors") or {}).values() if 0 in (spec.get("shape") or ())]
    for spec in empty:
        spec["shape"] = [1]
    if empty:
        command_buffer.write_text(json.dumps(document))


def lower(case, work):
    from merlin.targetgen import capsule_common, package_runtime

    _, _, _, executor, package = grader(*case["compiler"])
    bundled = package_runtime.analysis_emission_entrypoints(package) == ("emit_analysis_bundle",)

    def invoke(package, name, input_mlir, output_json=None, *, timeout):
        if bundled and name == "lower_interface_to_target":
            # The bundle command returns everything graded here, so the separate target text is not requested.
            return subprocess.CompletedProcess([], 0, "not requested\n", "")
        done = executor.run_entrypoint(package, name, input_mlir, output_json, timeout=timeout)
        if output_json is not None and Path(output_json).is_file():
            with contextlib.suppress(ValueError):  # the grader reports a malformed buffer itself
                pad_empty_tensors(Path(output_json))
        return done

    program = work / "program.mlir"
    program.write_text(case["program"])
    with required("the compiler failed: every command in its manifest must succeed and write its output"):
        return capsule_common.lower_interface(
            package, program, work / "lowered", contract=None, timeout=TIMEOUT, invoke=invoke
        )


def pointer_names(cb):
    """The program's inputs in argument order and its results in result order."""
    from merlin.runtime.commandbuffer import whole_program_entry_bindings
    from merlin.targetgen.contract.harness_render import logical_abi, logical_interface

    buffers = logical_interface(cb, logical_abi())
    inputs = whole_program_entry_bindings(cb) or [b.name for b in buffers if b.kind == "input"]
    results = (cb.get("kernel_abi") or {}).get("outputs") or [b.name for b in buffers if b.kind == "output"]
    return inputs, results


def with_inputs(cb, names, inputs):
    from merlin.common.quant_formats import get

    if len(names) != len(inputs):
        raise Rejected(
            "wrong interface: the command buffer must declare the program's own inputs. "
            f"It has {len(names)} and the program has {len(inputs)}"
        )
    if isinstance(inputs, dict):  # a program with named operands; a compiler may rename them in order
        inputs = [inputs[name] for name in names] if set(names) == set(inputs) else list(inputs.values())
    view = json.loads(json.dumps(cb))
    view["canonical_inputs"] = {}
    for name, value in zip(names, inputs, strict=True):
        spec, values = view["tensors"][name], leaves(value) or [0]
        exact = [(float if get(spec["dtype"]).is_float else int)(leaf) for leaf in values]
        if exact != values:
            raise Rejected(
                "wrong interface: each input tensor must have a data type that holds the program's values. "
                f"{name} is declared {spec['dtype']}"
            )
        spec["data"] = exact
        view["canonical_inputs"][name] = dict(shape=spec["shape"], values=exact)
    return view


def check_declared_results(case, cb, names):
    """Values alone cannot tell an int32 result from the int64 result the program declares, nor [2, 3] from [3, 2]."""
    from merlin.common.quant_formats import get

    expected = case["expected"]
    declared = expected["items"] if isinstance(expected, dict) and expected["kind"] == "tuple" else expected
    for name, result in zip(names, declared if isinstance(declared, list) else [declared], strict=False):
        stored = cb["tensors"][name]["dtype"]
        if get(stored) != get(result["dtype"]):
            raise Rejected(
                "wrong result type: every output tensor must have the type the program returns. "
                f"{name} must be {result['dtype']}, and it is declared {stored}"
            )
        shape = cb["tensors"][name].get("shape")
        if shape is not None and list(shape) != result["shape"]:
            raise Rejected(
                "wrong result shape: every output tensor must have the shape the program returns. "
                f"{name} must be {result['shape']}, and it is declared {list(shape)}"
            )


def same(got, want):
    """Equal values; two NaNs are equal, and a float zero must have the right sign."""
    if got != got or want != want:
        return got != got and want != want
    return got == want and (not isinstance(want, float) or math.copysign(1, got) == math.copysign(1, want))


def compare(case, names, outputs):
    several = isinstance(case["expected"], list) or case["expected"].get("kind") == "tuple"
    golden = case["golden"] if several else [case["golden"]]
    if len(golden) != len(names):
        raise Rejected(f"wrong result: the program must return {len(golden)} tensors, and it returns {len(names)}")
    for name, reference in zip(names, golden, strict=True):
        got, want = leaves(outputs.get(name, [])), leaves(reference)
        if len(got) != len(want):
            raise Rejected(f"wrong result: {name} must have {len(want)} elements, and it has {len(got)}")
        bad = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if not same(a, b)]
        if bad:
            raise Rejected(
                "wrong result: every output element must equal the expected result exactly. "
                f"{name}: {len(bad)} of {len(want)} elements differ, the first at flat index {bad[0]}"
            )


def traced_command(backend, elf, target):
    """The functional engine's own command, logging every retired instruction word to stderr."""
    from merlin.perf.executed_trace import trace_invocation

    argv, environment = trace_invocation(target, elf)
    declared = getattr(backend, "execution_argv_template", None)
    operands = [part.replace("{elf}", str(elf)) for part in declared("spike")] if declared else [str(elf)]
    # The commit log adds register writes, which nothing here reads and which take most of the run.
    return [*(part for part in argv if part not in ("--log-commits", str(elf))), *operands], environment


def executed_on_device(backend, elf, target, trace):
    """Accelerator instructions the functional model retired; an emitted instruction may never run."""
    from merlin.targetgen.core_aten_device import executed_device_instructions

    argv, environment = traced_command(backend, elf, target)
    with trace.open("wb") as log:
        subprocess.run(
            argv, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log, timeout=TIMEOUT
        )
    try:
        return executed_device_instructions(trace, Path(elf), target)["executed_instructions"]
    finally:
        trace.unlink()


def check_host_work(case, cb, artifact, target):
    from merlin.targetgen import offload_census
    from merlin.verify import host_compute_audit

    outcome = offload_census.program_row(case["name"], cb)["outcome"]
    if outcome == "silent":
        raise Rejected(
            "no accelerator work declared: the command buffer must list the commands the program issues. "
            "It has no command, no placement and no decline"
        )
    row = offload_census._source_host_compute(case["name"], {}, cb, artifact, outcome, target=target)
    if row["verdict"] == host_compute_audit.CLEAN:
        return
    if row["verdict"] == host_compute_audit.DECLARED_HOST:
        raise Rejected(f"{ON_CPU}, and declaring host placement does not pass it")
    if row["verdict"] == host_compute_audit.HOST_COMPUTE:
        sentence = "too much CPU work: the CPU may issue commands and compute addresses, not work on every element"
    else:
        sentence = "CPU work not countable: the grader must be able to count the CPU work of the emitted program"
    raise Rejected(f"{sentence}. {row['verdict']}: {row['why']}")


def check_trace_legality(cb, artifact, target):
    """Decoding, ordering, fences and address provenance.  It does not say which instructions a case must use."""
    from merlin.targetgen import trace_check
    from merlin.targetgen.rocc import decode
    from merlin.targetgen.runner_config import selected_runner_config

    if selected_runner_config(target, None, "").trace_gate is None:
        return
    module = decode._parse_module(artifact)
    if module is None:
        trace = decode.decode_text(artifact, source="lowered.llvm.mlir", target=target)
    else:
        trace = decode.decode_module(module, source="lowered.llvm.mlir", target=target)
    result = trace_check.check(
        trace,
        {},
        cb=cb,
        address_model="pointer_args",
        subsumes=trace_check.subsumption_for(target),
        target=target,
        lowered_module=module,
    )
    if not trace_check.requirements_complete(result):
        status = result.get("trace_requirement_status") or result["status"]
        raise Rejected(
            "illegal accelerator program: its instructions must decode and follow the target's order, fence and "
            f"address rules. {status}: {'; '.join(result['violations'])}"
        )


def grade_case(case, work):
    from merlin.targetgen.capsule_lane_evidence import oracle_source_scope

    target, oracle, backend, _, _ = grader(*case["compiler"])
    cb, artifact = lower(case, work)
    inputs, results = pointer_names(cb)
    view = with_inputs(cb, inputs, case["inputs"])
    source = {"interface_mlir": "program.mlir", "__dir__": str(work)}
    with required(OWNED_TENSORS), oracle_source_scope(source, view, artifact, target=target):
        with required("the compiled program failed: it must build with the grader's harness and run to its end"):
            run = oracle(view, artifact, work / "lowered", TIMEOUT)
    compare(case, results, run["outputs"])
    check_declared_results(case, cb, results)
    if not executed_on_device(backend, run["elf"], target, work / "trace.log"):
        raise Rejected(f"{ON_CPU}, and the program executed no accelerator instruction")
    check_host_work(case, cb, artifact, target)
    check_trace_legality(cb, artifact, target)


def run_one(job):
    from merlin.runtime.backends.chipyard_rocc_bound import reusing_verified_semantics
    from merlin.targetgen.package_runtime import BackendDeclined

    case, directory, start_before = job
    if time.time() > start_before:
        return f"not run: no case starts after {START_LIMIT:g} seconds, so the compiler must be faster on earlier cases"
    work = Path(directory)
    work.mkdir(parents=True)
    try:
        with contextlib.redirect_stdout(sys.stderr), reusing_verified_semantics():
            grade_case(case, work)
    except Rejected as failure:
        return str(failure)
    except BackendDeclined as declined:
        return f"declined: this case must run on the accelerator, and declining it does not pass. {declined.reason}"
    except Exception as failure:  # noqa: BLE001 -- a case that cannot be measured does not pass
        return f"not measured: the grader could not finish this case. {type(failure).__name__}: {failure}"
    return ""


def grade(package, cases):
    from merlin.runtime.backends.chipyard_rocc_bound import reusing_verified_semantics

    with tempfile.TemporaryDirectory(prefix="operations-", dir=os.environ.get("MERLIN_LOOP_RUN_DIR")) as temporary:
        root = Path(temporary)
        start_before = time.time() + START_LIMIT
        compiler = (package, root / "calls")
        jobs = [({**c, "compiler": compiler}, root / f"case-{i:03d}", start_before) for i, c in enumerate(cases)]
        # The forked workers inherit this selection.  If it fails, every case reports why.
        with contextlib.suppress(Exception), contextlib.redirect_stdout(sys.stderr), reusing_verified_semantics():
            grader(*compiler)
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
            details = list(pool.map(run_one, jobs))
    return [
        dict(name=case["name"], passed=not detail, detail=detail[:1200])
        for case, detail in zip(cases, details, strict=True)
    ]


def verdict(cases, checks):
    operations = {}
    for case, check in zip(cases, checks, strict=True):
        operations.setdefault(case["overload"], []).append(check["passed"])
    whole = sum(map(all, operations.values()))
    passed = sum(check["passed"] for check in checks)
    summary = f"{whole}/{len(operations)} operations and {passed}/{len(checks)} cases pass"
    return dict(passed=passed == len(checks) > 0, score=passed / max(len(checks), 1), summary=summary, checks=checks)


if __name__ == "__main__":
    selected = load_cases(sys.argv[1:])
    print(json.dumps(verdict(selected, grade(Path(os.environ["MERLIN_LOOP_WORKSPACE"]).resolve(), selected))))
