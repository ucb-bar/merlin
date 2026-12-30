"""CCA lifts every Gemmini bare-metal test to its end, issuing the commands Spike executes, in order.

Runs only when the inputs are given: MERLIN_GEMMINI_PROGRAMS (gemmini-rocc-tests build/bareMetalC),
MERLIN_GEMMINI_FACTS (a `merlin circt extract` directory) and MERLIN_SPIKE (a spike built with the
Gemmini extension; its `../lib` joins LD_LIBRARY_PATH). Spike runs the program once, and its trace
gives the stack, global and thread pointers at main, every command main issues, and where each
branch and indirect jump went. CCA then runs main(0, 0) from those pointers for at most
MERLIN_CCA_BUDGET scalar instructions (default 100 million; the longest lift,
conv_with_input_dilation_and_rot180, takes 94 million), following the trace (``oracle``
``follow``) where a decision rests on an unknown value, such as the program's check of results
only the accelerator computed; each such decision is an assumption of the lift marked
``from: trace``. The verdict compares the full command stream: CCA must reach the end of the
program (or a lowered step budget, explicitly) without leaving the traced path, and issue every
command Spike executed with the same operands. A Spike that exceeds MERLIN_SPIKE_TIMEOUT seconds
(default 900), dies, or exits nonzero (matmul_spad and mvin_mvout_spad: Spike's Gemmini model
has no STORE_SPAD_CMD) leaves no oracle, and the test skips. Run in parallel with `-n 16`.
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


def _programs():
    programs = os.environ.get("MERLIN_GEMMINI_PROGRAMS")
    return sorted(Path(programs).glob("*-baremetal")) if programs else []


def _param(elf: Path):
    return pytest.param(elf, id=elf.name.removesuffix("-baremetal"))


def spike_trace(spike: Path, elf: Path, entry: int, skip: set[int], stop: set[int], timeout: float):
    """Spike's whole trace from ``entry``, or ``None`` and why no oracle exists."""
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
        trace = oracle.commands(proc.stderr, "spike", entry=entry, skip=skip, stop=stop)
        proc.stderr.read()  # let Spike finish after the entry returns or reaches a terminal call
        code = proc.wait()
    finally:
        timer.cancel()
        proc.kill()
        proc.stderr.close()
    if fired.is_set():
        return None, f"Spike ran past {timeout:.0f} s"
    if code < 0:
        return None, f"Spike died on signal {-code}"
    if code > 0:
        return None, f"Spike exited with {code}"
    return trace, None


@pytest.mark.parametrize("elf", [_param(e) for e in _programs()])
def test_cca_lifts_the_full_command_stream_spike_executes(elf, tmp_path):
    facts, spike = os.environ.get("MERLIN_GEMMINI_FACTS"), os.environ.get("MERLIN_SPIKE")
    if not (facts and spike):
        pytest.skip("set MERLIN_GEMMINI_FACTS, MERLIN_SPIKE")
    program = load_elf(elf)
    target = load_target(DESIGNS / "gemmini" / "spec", Path(facts))
    skip = {program.symbols[s] for s in target.skip_calls if s in program.symbols}
    stop = {program.symbols[s] for s in target.stop_calls if s in program.symbols}
    trace, why = spike_trace(Path(spike), elf, program.symbols["main"], skip, stop,
                             float(os.environ.get("MERLIN_SPIKE_TIMEOUT", 900)))
    if trace is None:
        pytest.skip(f"the Spike in MERLIN_SPIKE gave no trace: {why}")
    lifted = lift(program, target, registers={"a0": 0, "a1": 0, **oracle.entry_registers(trace)},
                  budget=int(os.environ.get("MERLIN_CCA_BUDGET", 100_000_000)), max_events=1_000_000,
                  path=trace.path)
    result = oracle.compare(trace, lifted)
    assumed = lifted["status"]["assumptions"]
    (tmp_path / "oracle.json").write_text(json.dumps({"program": elf.name, **result, "assumptions": assumed},
                                                     indent=1) + "\n")
    assert result["verdict"] == "ok", (result["why"], result["first_mismatch"], result["stop"])
    assert result["full"] or result["stop"]["reason"].startswith("step budget"), result["stop"]
    # the lift took nothing from the trace but the directions it reports, each where a value was unknown
    assert all(a["from"] == "trace" and a["kind"] == "branch direction" for a in assumed)
    assert result["assumed_from_trace"]["decisions"] == sum(a["applied"] for a in assumed)
