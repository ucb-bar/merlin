"""Prove zero-padding omissions using the commands of the measured invocation."""

import json
from collections import Counter
from math import prod
from pathlib import Path
from subprocess import TimeoutExpired

from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts import load_design
from merlin.oot.grading import dispatch_commands, dispatch_trace
from merlin.oot.grading.dispatch_replay import verify_bindings
from merlin.oot.grading.input import design_path
from merlin.runtime.abi import Param
from merlin.verification.command_stream import Abstained, Refuted
from merlin.verification.schedule import TransferProfile, check_schedule


def _key(window, filters):
    return Window2D(**{k: tuple(window[k]) for k in ("kernel", "stride", "padding", "dilation", "input_shape")}), filters


def selected_windows(placement):
    """Match sites by geometry and multiplicity, independent of the target's schedule names."""
    windows = Counter()
    for site in placement["sites"]:
        if site["placed"] == "host" or site["kind"] != "integer":
            continue
        for option in site["alternatives"]:
            if option["unit"] != site["placed"] or option["variant"] != site["variant"]:
                continue
            geometry = option.get("parameters", {}).get("direct_convolution")
            if geometry and any(geometry["padding"]):
                window, filters = _key(geometry, geometry["filters"])
                depth = prod(window.kernel) * window.input_shape[-1]
                batch, height, width, channels = window.input_shape
                top, left, bottom, right = window.padding
                native = (batch, channels, height + top + bottom, width + left + right,
                          filters, channels, *window.kernel)
                matrix = (batch * prod(window.output_spatial), depth, depth, filters)
                shape = tuple(site["shape"])
                if shape == native:
                    if tuple(site.get("output_shape", ())) != (batch, filters, *window.output_spatial):
                        raise ValueError("window output dimensions disagree with selected contraction")
                elif shape != matrix:
                    raise ValueError("window dimensions disagree with selected contraction")
                windows[window, filters] += 1
    return windows


def check_window(spec, row, contract, arguments, events):
    """Check the exact tap set, store arithmetic and completion before counting omitted work."""
    window, filters = _key(contract["window"], row["outputs"][0]["shape"][-1])
    ports = row["inputs"] + row["outputs"]
    tensors = []
    for i, (port, address) in enumerate(zip(ports, arguments, strict=True)):
        shape = tuple(port["shape"])
        size = Param("", port["element"], shape).nbytes // prod(shape)
        tensors.append(dict(name=str(i), address=address, shape=shape, bytes=size))
    if len(row["outputs"]) != 1 or tensors[0]["shape"] != window.input_shape:
        raise ValueError("expected a single result and a contiguous NHWC input")
    if tensors[1]["shape"] != (*window.kernel, window.input_shape[-1], filters):
        raise ValueError("expected weights in kernel, channel and output order")
    geometry = (*window.kernel, *window.stride, *window.dilation, *window.padding)
    profile = TransferProfile()
    stream = list(dispatch_commands.issued(spec, events))
    check_schedule(spec, stream, *tensors, window=geometry, profile=profile)
    counts = dispatch_commands.check(spec, row, contract, arguments, stream)
    dense = prod(tensors[-1]["shape"]) * prod(window.kernel) * window.input_shape[-1]
    return {"symbol": row["symbol"], "dense_macs": dense, "executed_macs": profile.product_macs,
            "omitted_macs": max(0, dense - profile.product_macs), **counts}


def check_calls(spec, rows, contracts, calls, expected):
    pending = expected.copy()
    proofs = []
    for row, (name, arguments, events) in zip(rows, calls, strict=True):
        if row["symbol"] != name:
            raise ValueError("window proof requires calls in checked program order")
        contract = contracts[row["index"]]
        window = contract.get("window")
        if window and any(window["padding"]):
            key = _key(window, row["outputs"][0]["shape"][-1])
            pending[key] -= 1
            proofs.append(check_window(spec, row, contract, arguments, events))
    if any(pending.values()) or not proofs:
        raise ValueError("executed padded windows disagree with the placement")
    return proofs


def _placement_calls(outcome, rows, tools, target, design, *, timeout, choice):
    """Prove execution even if the engine declined to price a completed invocation.

    Only the cache-service refusal leaves the full command observation usable
    here. Timeouts, partial traces and unknown model failures stay unverified.
    Never use a partial window's cycle counter for scoring.
    """
    from merlin.oot.engines.drivers.annotated_spike import summarize
    from merlin.oot.grading.measurement import counter_scope

    if outcome.profile.get("timing_complete") is not False:
        return dispatch_trace.capture(outcome, rows, tools, target, design, timeout=timeout, ordered=True, choice=choice)
    if (not outcome.passed or outcome.cycles is not None or not outcome.profile.get("report")
            or outcome.profile.get("timing_refusal") != "write_epoch_shared_cache"):
        raise ValueError("placement needs a completed invocation with a known timing refusal")
    report = json.loads(Path(outcome.profile["report"]).read_text())
    scope = counter_scope(report)
    build = choice.engine_build
    if (not build.get("pinned") or choice.engine.driver != "annotated-spike" or not outcome.sha256
            or report.get("model_sha256") != build["sha256"]["model"]
            or report.get("execution_completed") is not True or report.get("functional_status") != "PASS"
            or report.get("elf_sha256") != outcome.sha256 or scope.get("elf_sha256") != outcome.sha256
            or report.get("timing_complete") is not False or report.get("estimated_cycles") is not None):
        raise ValueError("placement replay requires a pinned, digest-bound execution with only a cache timing refusal")
    profile = summarize(report)
    if profile.get("timing_refusal") != "write_epoch_shared_cache" or len(profile["unresolved"]) != 1:
        raise ValueError("placement replay cannot explain the timing refusal")
    return dispatch_trace.replay(outcome, scope, rows, tools, target, design, timeout=timeout, ordered=True, choice=choice)


def verify(outcome, directory, expected, *, choice, tools, design, timeout, prepared_sha256):
    """Only straight-line, measured, linked dispatches are eligible for this additional proof."""
    compiled = (directory / "compile").resolve(strict=True)
    target = choice.engine.option.target
    spec = load_design(design_path(target, design))
    contracts, placement = {}, {}
    bindings = verify_bindings(compiled, {"sha256": prepared_sha256}, spec, contracts=contracts, placement=placement)
    if placement.get("conditional"):
        raise ValueError("padding proof needs an unconditional dispatch sequence")
    rows = json.loads((compiled / "dispatch-lowering.json").read_text())
    calls = _placement_calls(outcome, rows, tools, target, design, timeout=timeout, choice=choice)
    proofs = check_calls(spec, rows, contracts, calls, expected)
    return {"elf_sha256": outcome.sha256, "bindings": bindings, "calls": proofs}


def reconcile(evidence, placement, outcome, directory, **context):
    """Retry just a MAC shortfall. No discount for any unverified site or surplus work."""
    observed = evidence["observed_device_macs"]
    expected = evidence["expected_contraction_macs"]
    if (type(expected) is not int or evidence["eligible_on_host"] or not evidence["observed_device_computes"]
            or type(observed) is not int or not 0 < observed < expected):
        return
    try:
        windows = selected_windows(placement)
        if not windows:
            return
        proof = verify(outcome, directory, windows, **context)
        calls = proof["calls"]
        if proof["elf_sha256"] != evidence["elf_sha256"]:
            raise ValueError("padding proof belongs to a different executable")
        if sum(call["computes"] for call in calls) > evidence["observed_device_computes"]:
            raise ValueError("window commands exceed the measured phase compute count")
        remaining = expected - sum(call["dense_macs"] for call in calls)
        if remaining < 0 or observed != remaining + sum(call["executed_macs"] for call in calls):
            raise ValueError("padded windows do not exactly explain the measured MAC count")
    except (ValueError, OSError, Refuted, Abstained, TimeoutExpired, ParseError, VerifyException) as exc:
        evidence["detail"] = f"unverified window MAC shortfall: {exc}"
        return
    evidence.update(passed=True, verified_window_commands=proof, omitted_padding_macs=expected - observed)
