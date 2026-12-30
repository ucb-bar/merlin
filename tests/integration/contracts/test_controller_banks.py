"""Do stage-local accumulator cursors survive a skipped port on the preceding launch?"""

import os
import re
import subprocess
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.engines import Job, select
from merlin.runtime.toolchain import Tools
from merlin.testgen.qualification.protocols import controllers
from merlin.testgen.qualification.suite import encodings
from merlin.tools.cca.analysis import analyze
from merlin.tools.cca.lifting import lift, load_elf
from tests.integration.contracts.test_controller_service import command_binding

pytestmark = pytest.mark.skipif(
    not os.getenv("MERLIN_TEST_LOOP_BANKS"),
    reason="set MERLIN_TEST_LOOP_BANKS=1 with pinned Spike and GSIM engines and MERLIN_CIRCT_FACTS",
)


def _execute(choice, target, tools, elf):
    engine = choice.engine
    env = engine.env(Job(elf, elf.parent, target, None))
    run = subprocess.run(engine.command(tools, elf), env=env, cwd=elf.parent, text=True,
                         capture_output=True, check=True, timeout=90)
    log = run.stdout + run.stderr
    values, = re.findall(r"slots ((?:\d+ ){5}\d+)", log)
    return list(map(int, values.split()))


def _expected(mask, no_lhs):
    # Two preinitialized rows. A disabled store leaves its host sentinel.
    lhs = 2 if no_lhs or mask & 8 else 5
    rhs = 3 if mask & 16 else 7
    seed, product, result = (int(not mask & bit) for bit in (32, 64, 128))
    rows = [11 if seed else 13, 17]
    if product:
        rows[0] += lhs * rhs
    # Without execution, the isolated controller issues STORE before LOAD3.
    first = (rows[0] if product else 13) if result else 99
    before = rows.copy()
    rows[seed] = 23
    rows[product] += 5 * 7
    return [first, *before, rows[result], *rows]


def test_two_launches(tmp_path):
    design, binding = command_binding()
    tools = Tools.find()
    spike, rtl = (select(design.name, engine=name) for name in ("spike", "gsim"))
    for choice in (spike, rtl):
        assert choice.engine_build["pinned"] and choice.engine_build["state"] == "match"
    source = Path(__file__).with_name("row_reference") / "BankPair.c"
    cases = controllers(design.isa, dict(encodings(design.isa)))["LOOP_WS"]["progress"]["cases"]
    masks = [case["registers"]["rs2"] for case in cases if case["can_start"]]
    assert sorted(masks) == list(range(0, 248, 8))
    outputs = []
    for mask, no_lhs in [(0, True), *((m, False) for m in masks)]:
        work = tmp_path / ("null" if no_lhs else f"mask-{mask}")
        work.mkdir()
        c_file, elf = work / "two.c", work / "two.elf"
        c_file.write_text(f"#define SKIP {mask}\n#define NULL_A {int(no_lhs)}\n" + source.read_text())
        tools.link([c_file], elf)
        digest = sha256_file(elf)
        trace = lift(load_elf(elf), binding, entry="forward", budget=1024)
        assert trace["status"]["reason"] == "returned from the entry"
        first, second = trace["hardware_loops"]
        assert (first["slot"], second["slot"]) == (0, 1)
        bases = {stage: 0 if mask & bit else 512 for stage, bit in (("seed", 32), ("product", 64), ("store", 128))}
        assert first["rotation"]["base_rows"] == dict.fromkeys(bases, 0)
        assert second["rotation"]["base_rows"] == bases
        assert second["rotation"]["aligned"] == (len(set(bases.values())) == 1)
        assert analyze(trace)["hardware_loop_launches"][1]["rotation"] == second["rotation"]
        observed = _execute(rtl, design.name, tools, elf)
        functional = _execute(spike, design.name, tools, elf)
        assert sha256_file(elf) == digest
        assert observed == _expected(mask, no_lhs), (mask, no_lhs)
        # The pinned functional extension reuses the same physical partition
        # and only honors null pointers. Keep this disagreement visible.
        value = 25 if no_lhs else 46
        assert functional == [value, value, 17, 58, 58, 17]
        outputs.append({"mask": mask, "null_a": no_lhs, "elf_sha256": digest, "rtl": observed,
                        "functional": functional, "second_launch": second["rotation"]})
    write_pretty_json(tmp_path / "outputs.json", {
        "design": design.sha256, "cases": outputs,
        "functional": spike.engine_build, "rtl": rtl.engine_build,
    })
    assert len(outputs) == 32
    assert sum(x["rtl"][0] != x["functional"][0] for x in outputs) == 30
    assert sum(x["rtl"][3] != x["functional"][3] for x in outputs) == 24
