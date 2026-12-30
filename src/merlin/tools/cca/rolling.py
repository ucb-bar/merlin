"""Verify paired rolling schedules against the same captured input."""
import json
from pathlib import Path

from merlin.contracts import load_design
from merlin.tools.cca import api
from . import mixed
from .paired import _check, _publish
from .profitability import timing_verdict


def rolling(*, root, target, facts, out, before_rtl=None, after_rtl=None):
    """Relink a trusted evaluator harness and compare the two native rolling routes."""
    from math import prod
    from tempfile import TemporaryDirectory

    from merlin.common.digest import sha256_file
    from merlin.oot.repository.rolling import placed_dispatch, compare_transport
    from merlin.runtime.toolchain import Tools
    from merlin.tools.cca import feedback

    _check((before_rtl is None) == (after_rtl is None), "both RTL receipts or neither")
    source = root / "interface.mlir"
    design = load_design(Path(api.load_target(target, facts).spec["path"]))
    tools = Tools.find()
    arms = []
    for route, rtl in (("rolling", before_rtl), ("rolling_grouped", after_rtl)):
        directory = root / route
        record = json.loads((directory / "mixed.json").read_bytes())
        dispatch, row = placed_dispatch(source.read_text(), record, 0, design=design)
        _check(len(record["dispatches"]) == 1 and row["path"] == route and record["artifact"] == "forward.o",
               "a single native rolling dispatch in each arm")
        elf = directory / "forward.elf"
        timing = directory / "run/spike-timing/spike-timing.json"
        contract = mixed.window_contract(dispatch, row, design)
        buffers = {f"a{i}": (t["name"], prod(t["shape"]) * {"i8": 1, "i32": 4}[t["dtype"]], None)
                   for i, t in enumerate(contract["tensors"])}
        lift = api.lift(elf=elf, max_events=100_000, target=target, facts=facts, out=out / route,
                        html=False, entry=row["symbol"],
                        compile_dir=directory, compile_input=source, compile_timing=timing, buffers=buffers)
        digest = lift["program"]["sha256"]
        with TemporaryDirectory() as folder:
            rebuilt = Path(folder) / "forward.elf"
            error = tools.link([root / "harness.c", root / "capture.S", directory / "forward.o"], rebuilt, host=True)
            _check(not error and sha256_file(rebuilt) == digest, "a byte-identical relink with the shared harness")
        t = json.loads(timing.read_bytes())
        window, = t["counter_windows"]
        report = json.loads((directory / "run/elf-replay.json").read_bytes())
        _check(report["elf_sha256"] == digest and t["estimated_cycles"] == window["estimated_cycles"]
               and t["timing_complete"] and t["execution_completed"] and t["functional_status"] == "PASS"
               and {r["engine"] for r in report["runs"]} == {"spike", "spike-timing"}
               and all(r["passed"] and r["engine_build"]["pinned"] and r["engine_build"]["state"] == "match"
                       and (r["engine"] != "spike-timing" or r["timed_cycles"] == t["estimated_cycles"])
                       for r in report["runs"]), "a pinned passing functional and modeled call")
        domain = {k: t[k] for k in ("scope_sha256", "model_sha256", "device_sha256", "domain_sha256",
                                    "memory_initial_state", "engine_qualification")}
        arm = dict(elf_sha256=digest, modeled_cycles=t["estimated_cycles"], domain=domain,
                   replay=lift["compiler"]["replay"]["matched_calls"], timing_sha256=sha256_file(timing),
                   functional_receipt_sha256=sha256_file(directory / "run/elf-replay.json"))
        if rtl:
            arm["rtl"] = feedback._rtl(rtl, arm)
        arms.append(arm)
    a, b = arms
    pair = api.analyze(out / "rolling", out / "comparison", expert=out / "rolling_grouped")
    delta = pair.get("rolling_delta")
    _check(a["domain"] == b["domain"] and delta and delta["same_non_fence_counts"]
           and delta["fences_removed"] > 0 and delta["expert"]["rows_per_group"] > 1,
           "matched rolling coverage, non-fence counts and an emitted reduction in fences")
    timing = {"modeled_cycle_delta": b["modeled_cycles"] - a["modeled_cycles"]}
    if before_rtl:
        _check(a["rtl"]["emulator"] == b["rtl"]["emulator"], "same RTL build")
        timing["rtl_cycle_delta"] = b["rtl"]["call_cycles"] - a["rtl"]["call_cycles"]
    # Reconstruct the actual group factor from checked emitted IR. The default
    # two-row trial is not evidence of an eight-row schedule.
    transport = compare_transport(dispatch, design, out, rows_per_group=delta["expert"]["rows_per_group"])
    _check(transport["status"] == "checked" and transport["rolling_readout"]["status"] == "compatible",
           "source transport and compatible readout")
    for side, key in (("candidate", "rolling"), ("expert", "grouped")):
        emitted, planned = delta[side], transport[key]
        _check(emitted["rows_per_group"] == planned["rows_per_group"] and
               emitted["staged_rows_per_panel"] == planned["dynamic_stage_rows"],
               "same group and staged row count as the checked source transport")
    transport["physical_cache_delta"] = delta["extra_cache_bytes"]

    profit = timing_verdict(timing["modeled_cycle_delta"], timing.get("rtl_cycle_delta"))
    return _publish(out, "spatial.grouped_rolling_window", transport=transport, profitability=profit,
                    admission="source indexing and transport checks",
                    emitted_effect=delta, before=a, after=b, contract=contract, timing=timing,
                    numerics="matched evaluator harness and passing functional replay",
                    sources={name: sha256_file(root / name) for name in
                             ("interface.mlir", "harness.c", "capture.bin", "capture.S")})
