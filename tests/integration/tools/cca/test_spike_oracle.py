"""Every command CCA lifts from a Gemmini bare-metal test is one Spike executes, in order.

Runs only when the inputs are given: MERLIN_GEMMINI_PROGRAMS (gemmini-rocc-tests build/bareMetalC),
MERLIN_GEMMINI_FACTS (a `merlin circt extract` directory) and MERLIN_SPIKE (a spike built with the
Gemmini extension; its `../lib` joins LD_LIBRARY_PATH). Spike first runs to main for the stack,
global and thread pointers; CCA then runs main(0, 0) from them for at most MERLIN_CCA_BUDGET scalar
instructions (default 10 million; the longest lift that ends here takes 8 million). Spike runs again
until it has issued one command more than CCA lifted, or the program ends. A Spike that exceeds MERLIN_SPIKE_TIMEOUT seconds (default 300), dies,
or exits nonzero (the program failed under Spike's Gemmini model) leaves no oracle, and the test
skips. Run in parallel with `-n 16`.
"""

import json
import os
import subprocess
import threading
from pathlib import Path

import pytest

from merlin.tools.cca import oracle
from merlin.tools.cca.lifting import lift, load_elf, load_target

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"
MEMORY_WRITES = ("CCA ignores accelerator writes to host memory: the result check reads stale data, "
                 "and CCA reports the program called exit(1) where Spike passes it")
KNOWN = {name: MEMORY_WRITES for name in ("matmul", "matmul_os", "matmul_ws", "mvin_mvout_acc", "mvin_mvout_acc_stride",
                                          "mvin_mvout_stride", "tiled_matmul_option")}


def _programs():
    programs = os.environ.get("MERLIN_GEMMINI_PROGRAMS")
    return sorted(Path(programs).glob("*-baremetal")) if programs else []


def _param(elf: Path):
    name = elf.name.removesuffix("-baremetal")
    marks = [pytest.mark.xfail(strict=True, reason=KNOWN[name])] if name in KNOWN else []
    return pytest.param(elf, id=name, marks=marks)


def spike_trace(spike: Path, elf: Path, entry: int, limit: int | None, timeout: float):
    """Spike's trace from ``entry`` up to ``limit`` commands, or ``None`` and why no oracle exists."""
    env = dict(os.environ)
    lib = spike.resolve().parent.parent / "lib"
    if lib.is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), env.get("LD_LIBRARY_PATH")]))
    proc = subprocess.Popen([spike, "--extension=gemmini", "--log-commits", elf], stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, errors="replace", env=env)
    fired = threading.Event()
    timer = threading.Timer(timeout, lambda: (fired.set(), proc.kill()))
    timer.start()
    try:
        trace = oracle.commands(proc.stderr, "spike", entry=entry, limit=limit)
        if trace.complete:
            proc.stderr.read()  # let Spike finish the program after the entry returns
        else:
            proc.kill()
        code = proc.wait()
    finally:
        timer.cancel()
        proc.kill()
        proc.stderr.close()
    if fired.is_set():
        return None, f"Spike ran past {timeout:.0f} s"
    if trace.complete and code < 0:
        return None, f"Spike died on signal {-code}"
    if trace.complete and code > 0:
        return None, f"Spike exited with {code}"
    return trace, None


@pytest.mark.parametrize("elf", [_param(e) for e in _programs()])
def test_every_lifted_command_is_executed_and_cca_never_stops_silently(elf, tmp_path):
    facts, spike = os.environ.get("MERLIN_GEMMINI_FACTS"), os.environ.get("MERLIN_SPIKE")
    if not (facts and spike):
        pytest.skip("set MERLIN_GEMMINI_FACTS, MERLIN_SPIKE")
    program, timeout = load_elf(elf), float(os.environ.get("MERLIN_SPIKE_TIMEOUT", 300))
    entry = program.symbols["main"]
    head, why = spike_trace(Path(spike), elf, entry, 0, timeout)
    if head is None:
        pytest.skip(f"oracle unavailable: {why}")
    lifted = lift(program, load_target(DESIGNS / "gemmini" / "cca.json", Path(facts)),
                  registers={"a0": 0, "a1": 0, **oracle.entry_registers(head)},
                  budget=int(os.environ.get("MERLIN_CCA_BUDGET", 10_000_000)), max_events=1_000_000)
    trace, why = spike_trace(Path(spike), elf, entry, len(oracle.lifted_commands(lifted)) + 1, timeout)
    if trace is None:
        pytest.skip(f"oracle unavailable: {why}")
    result = oracle.compare(trace, lifted)
    (tmp_path / "oracle.json").write_text(json.dumps({"program": elf.name, **result}, indent=1) + "\n")
    assert result["verdict"] == "ok", (result["why"], result["first_mismatch"], result["stop"])
