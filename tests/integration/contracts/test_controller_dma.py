"""Check launch footprints against the compiled benchmark's actual tensor extents."""

import os
from pathlib import Path
import subprocess

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import load_command_binding
from merlin.oot.engines import Job, select
from merlin.runtime.toolchain import Tools
from merlin.testgen.qualification.replay import replay
from merlin.tools.cca.oracle import commands


def symbol_ranges(elf, names):
    listing = subprocess.check_output(["readelf", "-sW", elf], text=True)
    symbols = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[3] == "OBJECT" and fields[-1].partition(".")[0] in names:
            start = int(fields[1], 16)
            symbols[fields[-1].partition(".")[0]] = (start, start + int(fields[2]))
    assert set(symbols) == set(names)
    return union(symbols.values())


def union(spans):
    ranges = []
    for lo, hi in sorted(spans):
        if ranges and ranges[-1][1] >= lo:
            ranges[-1][1] = max(hi, ranges[-1][1])
        else:
            ranges.append([lo, hi])
    return ranges


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_LOOP_DMA"), reason="needs pinned bare-metal benchmarks and Spike")
@pytest.mark.parametrize("program, inputs, outputs", [
    ("tiled_matmul_ws", ("full_A", "full_B"), ("full_C",)),
    *((program, ("input", "weights_mat", "bias"), ("output_mat",)) for program in (
        "conv", "conv_trans_input_3120", "conv_trans_output_1203", "conv_trans_weight_0132",
        "conv_trans_weight_1203", "conv_with_rot180", "conv_with_kernel_dilation", "conv_with_input_dilation")),
    *((program, ("input", "weights_mat", "bias"), ("pool_output_mat",))
      for program in ("conv_with_pool", "conv_rect_pool")),
])
def test_launch_covers_exact_symbols(tmp_path, program, inputs, outputs):
    elf = Path(os.environ["MERLIN_TEST_LOOP_DMA"]).resolve() / f"{program}-baremetal"
    spec = Path("examples/designs/gemmini/spec")
    binding = load_command_binding(spec, Path(os.environ["MERLIN_CIRCT_FACTS"]) / "gemmini")
    design = load_design(spec)
    choice = select(design.name, engine="spike")
    assert choice.engine_build["pinned"]
    engine = choice.engine
    cmd = engine.command(Tools.find(), elf)
    with subprocess.Popen([cmd[0], "--log-commits", *cmd[1:]], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp_path,
                          env=engine.env(Job(elf, tmp_path, design.name, None))) as proc:
        trace = commands(proc.stdout)
        assert proc.wait() == 0 and trace.complete
    events = replay(design, binding, [cmd.to_json() for cmd in trace.commands])
    launches = [event["loop"] for event in events if "loop" in event]
    assert launches
    for side, names in (("reads", inputs), ("writes", outputs)):
        assert union(span for launch in launches for span in launch[side]["ranges"]) == symbol_ranges(elf, names)
