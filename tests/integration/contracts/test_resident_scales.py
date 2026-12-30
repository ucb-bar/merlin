"""Observe a scratchpad producer through the following product, holding host results fixed."""

import os
from pathlib import Path
import subprocess

import pytest

from merlin.common.digest import sha256_file
from merlin.oot.engines import Job, select
from merlin.runtime.toolchain import Tools


def array(dtype, name, rows):
    values = ",".join("{" + ",".join(map(str, row)) + "}" for row in rows)
    return f"static const {dtype} {name}[{len(rows)}][{len(rows[0])}] __attribute__((aligned(64))) = {{{values}}};\n"


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_MX_CHAIN"), reason="set MERLIN_TEST_MX_CHAIN to a gemmini-rocc-tests checkout with mx/templates/chain_vpu_spad_requant.c; also needs MERLIN_EXT_CHIPYARD and the spike-mx engine")
def test_consume_resident_scales(tmp_path):
    root = Path(os.environ["MERLIN_TEST_MX_CHAIN"]).resolve()
    headers = Path(os.environ["MERLIN_EXT_CHIPYARD"]) / "generators/gemmini/software/gemmini-rocc-tests"
    template = root / "mx/templates/chain_vpu_spad_requant.c"
    assert sha256_file(template) == "675311b2483b9d22fa9964354325b49d7ad874fc8ec96d7e555fdcecc6991d7e"
    # Exact powers of two vary by row and by block. Multiplication by the identity
    # after the VPU doubles the value preserves every normalized code and exponent.
    exponents = [[125 + (i + 2 * b) % 5 for b in range(2)] for i in range(64)]
    data = "#define MATMUL_M 64\n#define MATMUL_N 64\n#define MATMUL_K 64\n#define MATMUL_GN 2\n"
    data += array("uint16_t", "C1_out_bf16", [[e << 7 for e in row for _ in range(32)] for row in exponents])
    data += array("uint8_t", "B2_in", [[56 * (i == j) for i in range(64)] for j in range(64)])
    data += array("uint8_t", "B2_scales_col", [[127] * 64] * 2)
    for name in ("C1_out", "C2_out"):
        data += array("uint8_t", name, [[56] * 64] * 64)
    data += array("uint8_t", "C2_scales_out", exponents)
    (tmp_path / "data.h").write_text(data)
    tools = Tools.find()
    choice = select("mx_gemmini", engine="spike-mx")
    assert choice.engine_build["pinned"]
    source = template.read_text()
    assert source.count("(uint64_t)c1_scales, 1);") == 1
    for bit in (1, 0):
        path = tmp_path / f"chain{bit}.c"
        path.write_text(source.replace("(uint64_t)c1_scales, 1);", f"(uint64_t)c1_scales, {bit});"))
        elf = path.with_suffix(".elf")
        error = tools.link([path, '-DMX_DATA_H="data.h"', "-DMESH_DIM=16", "-DBAREMETAL=1",
                            f"-I{tmp_path}", f"-I{root}/mx", f"-I{root}", f"-I{headers}"], elf)
        assert not error, error
        result = subprocess.run(choice.engine.command(tools, elf), cwd=tmp_path, text=True,
                                env=choice.engine.env(Job(elf, tmp_path, "mx_gemmini", None)),
                                capture_output=True, timeout=30)
        (tmp_path / f"run{bit}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 1 - bit
        wrong = 0 if bit else sum(e + 1 != 127 for row in exponents for e in row)
        assert f"C1 codes 0, C1 scales 0, C2 codes 0, C2 scales {wrong} mismatches (0 clamped" in result.stdout


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_MX_CHAIN"), reason="set MERLIN_TEST_MX_CHAIN to a gemmini-rocc-tests checkout with mx/templates/fp8_dramloop_nc.c; also needs MERLIN_EXT_CHIPYARD and the spike-mx engine")
@pytest.mark.parametrize("launches,reverse", [(1, False), (2, False), (1, True)])
def test_application_reduction(tmp_path, launches, reverse):
    import numpy as np

    from merlin.contracts import load_design
    from merlin.testgen.qualification.application import generate

    root = Path(os.environ["MERLIN_TEST_MX_CHAIN"]).resolve()
    headers = Path(os.environ["MERLIN_EXT_CHIPYARD"]) / "generators/gemmini/software/gemmini-rocc-tests"
    template = root / "mx/templates/fp8_dramloop_nc.c"
    assert sha256_file(template) == "48baad4964697f4954add77336c4c920da44871686ce32db981434184aae2f5d"
    row, = generate(load_design("examples/designs/mx_gemmini/spec"), tmp_path)
    with np.load(tmp_path / row["directory"] / "words.npz") as words:
        a, b, expected = words["lhs"], words["rhs"], words["expected"]
    # Permute corresponding K panels on both sides, keeping the ordered golden fixed.
    if reverse:
        a, b = a[::-1], b[::-1]
    m, n = expected.shape
    k = row["case"]["k"]
    data = f"#define MATMUL_M {m}\n#define MATMUL_N {n}\n#define MATMUL_K {k}\n#define MATMUL_GK {len(a)}\n"
    data += array("uint8_t", "A_in", a[:, :, :-1].transpose(1, 0, 2).reshape(m, k))
    data += array("uint8_t", "B_in", b[:, :-1, :].reshape(k, n))
    data += array("uint8_t", "A_scales_row", a[:, :, -1])
    data += array("uint8_t", "B_scales_col", b[:, -1, :])
    data += array("uint16_t", "C_out_bf16", expected)
    (tmp_path / "data.h").write_text(data)
    tools = Tools.find()
    choice = select("mx_gemmini", engine="spike-mx")
    assert choice.engine_build["pinned"]
    elf = tmp_path / "application.elf"
    # The headers already define elem_t. The template uses only its byte width.
    source = tmp_path / "application.c"
    source.write_text(template.read_text().replace("typedef uint8_t elem_t;", '_Static_assert(sizeof(elem_t) == 1, "width");'))
    error = tools.link([source, '-DMX_DATA_H="data.h"', '-DMX_TEST="application"', "-DMESH_DIM=16",
                        "-DBAREMETAL=1", "-DNCHUNKS=1", "-DLOOP_SCALES", f"-DK_TILES={launches}",
                        f"-I{tmp_path}", f"-I{root}/mx", f"-I{root}", f"-I{headers}"], elf)
    assert not error, error
    result = subprocess.run(choice.engine.command(tools, elf), cwd=tmp_path, text=True,
                            env=choice.engine.env(Job(elf, tmp_path, "mx_gemmini", None)),
                            capture_output=True, timeout=30)
    (tmp_path / "run.log").write_text(result.stdout + result.stderr)
    if reverse:
        changes = row["reversed_panel_differences"]
        assert changes > 0 and f"FAILED with {changes} mismatches" in result.stdout, result.stdout
    else:
        assert result.returncode == 0 and "PASSED (no mismatches)" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_MX_CHAIN"), reason="set MERLIN_TEST_MX_CHAIN to a gemmini-rocc-tests checkout with the MX headers in mx/; also needs MERLIN_EXT_CHIPYARD and the spike-mx-timed engine")
@pytest.mark.parametrize("activation,weight,resident", [(1, 1, 0), (0, 1, 1), (1, 0, 0), (0, 1, 0)])
def test_managed_load_progress(tmp_path, activation, weight, resident):
    """A waiting configuration can deadlock even when the simulator exits successfully."""
    from merlin.contracts import load_design
    from merlin.oot.engines.base import MARKER, read_result
    from merlin.verification.command_stream import Abstained, Machine

    design = load_design("examples/designs/mx_gemmini/spec")
    machine = Machine(design)
    loads = []
    for selector, enabled in enumerate((activation, weight)):
        if enabled:
            fields = dict(select=selector, destination=0, dram=256, pitch=16, rows=1, row_bytes=16, gated=1)
            machine.begin_plane(selector, "MX_LOAD_SCALES.mx_load_scales", fields)
            machine.complete_plane(selector)
            loads.append(f"gemmini_mx_load_scales_2d_gated(data,16,1,16,0,{selector});")
    config = dict(managed=1, act_in_place=resident, act_half=0, weight_half=0, lut_log2_rows=1,
                  weight_codebooks_in_half=0, act_codebooks_in_half=0)
    try:
        machine.issue(2, "CONFIG_SCALE_MEM.config_scale_mem", config)
        blocked = False
    except Abstained as exc:
        assert "waiting for gated load" in str(exc)
        blocked = True
    root = Path(os.environ["MERLIN_TEST_MX_CHAIN"]).resolve()
    headers = Path(os.environ["MERLIN_EXT_CHIPYARD"]) / "generators/gemmini/software/gemmini-rocc-tests"
    source = tmp_path / "probe.c"
    source.write_text(f"""
#include <stdint.h>
#include <stdio.h>
#include "include/gemmini_testutils.h"
static uint8_t data[16] __attribute__((aligned(64)));
int main() {{
    gemmini_flush(0);
    gemmini_fence();
    {" ".join(loads)}
    gemmini_mxquant_config_mvout_managed(0,1,1,2,0,0,1,{resident});
    gemmini_fence();
    return 0;
}}
""")
    tools = Tools.find()
    choice = select("mx_gemmini", engine="spike-mx-timed")
    assert choice.engine_build["pinned"]
    elf = tmp_path / "probe.elf"
    error = tools.link([source, "-DMESH_DIM=16", "-DBAREMETAL=1",
                        f"-I{root}/mx", f"-I{root}", f"-I{headers}"], elf)
    assert not error, error
    result = subprocess.run(choice.engine.command(tools, elf), cwd=tmp_path, text=True,
                            env=choice.engine.env(Job(elf, tmp_path, "mx_gemmini", None)),
                            capture_output=True, timeout=30)
    log = result.stdout + result.stderr
    assert result.returncode == 0 and ("MODEL DEADLOCK" in log) == blocked, log
    assert f"scales: {16 * len(loads)} bytes" in (tmp_path / "gemmini-perf.txt").read_text()
    # Even a success marker cannot override a simulator failure.
    ok, _, _ = read_result(log + f"\n{MARKER} cycles=42 mismatches=0\n", result.returncode,
                           failure_markers=choice.engine.option.run["failure_markers"])
    assert ok != blocked
