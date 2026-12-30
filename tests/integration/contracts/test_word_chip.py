"""Recheck two archived programs and a wrong-operand control on the whole simulated chip."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.runtime.toolchain import Tools
from merlin.tools.cca.lifting import load_target
from tests.integration.contracts.word_replay import (
    PINS,
    SPEC,
    emit,
    frame,
    overwrite,
    padded,
    recover,
)

pytestmark = pytest.mark.skipif(
    not (os.getenv("MERLIN_TEST_WORD_ARCHIVE") and os.getenv("MERLIN_ATLAS_VERILATOR")),
    reason="set MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository), "
           "MERLIN_ATLAS_VERILATOR to the Verilator simulator of the Atlas chip and MERLIN_CIRCT_FACTS",
)


def chip(tmp_path, program, data, *, wrong=False):
    assert sha256_file(Path(os.environ["MERLIN_ATLAS_VERILATOR"])) == PINS["simulator_sha256"]
    size = len(data.initial)
    code = program.read_bytes()
    assert len(code) % 4 == size % 4 == 0 and 0 < len(code) <= 32768 * 4
    assert 0x90000000 <= data.address < data.address + size <= 0x91000000
    source = tmp_path / "probe.c"
    harness = Path(__file__).parent / "row_reference/WordReplay.c"
    source.write_text(f"#define WORDS {len(code)//4}\n#define FRAME {size//4}\n#define BASE {data.address}UL\n"
                      + harness.read_text())
    blobs = {"program": code, "initial": data.initial, "expected": data.expected,
             "alternate": data.alternate or data.expected}
    assembly = tmp_path / "data.S"
    with assembly.open("w") as out:
        print(".section .rodata", file=out)
        for name, value in blobs.items():
            path = tmp_path / f"{name}.bin"
            path.write_bytes(value)
            print(f'.align 6\n.global {name}\n{name}:\n.incbin "{path}"', file=out)
    elf = tmp_path / "probe.elf"
    Tools.find().link([source, assembly], elf)
    binary = elf.read_bytes()
    assert all(value in binary for value in blobs.values())
    digest = sha256_file(elf)
    outdir = tmp_path / "run"
    result = subprocess.run(["merlin", "runtime", "run-elf", elf, "--target", "atlas", "--engine", "verilator-atlas",
                             "--sha256", digest, "--timeout", "210", "--out", outdir],
                            text=True, capture_output=True, timeout=240, check=False)
    receipt = outdir / "elf-replay.json"
    assert receipt.exists(), result.stdout + result.stderr
    report = json.loads(receipt.read_bytes())
    run, = report["runs"]
    engine = run["engine_build"]
    work = outdir / "verilator-atlas"
    assert digest == report["elf_sha256"] == sha256_file(work / elf.name)
    assert engine["pinned"] and engine["state"] == "match" and run["fidelity"] == "cycle-accurate"
    assert engine["sha256"]["simulator"] == PINS["simulator_sha256"]
    values = dict(re.findall(r"(\w+)=(\d+)", (work / "verilator-atlas.log").read_text()))
    assert values["status"] == "5" and values["done"] == "1" and int(values["polls"]) < 3000
    assert int(values["frame"]) * 4 == size and int(values["instructions"]) * 4 == len(code)
    assert run["passed"] == (not wrong)
    if wrong:
        assert data.alternate is not None and int(values["errors"]) > 0 and int(values["alternate"]) == 0
    else:
        assert result.returncode == 0 and int(values["errors"]) == 0


@pytest.mark.parametrize(("count", "variant"), [(2, "native"), (4, "native"), (4, "padded"), (2, "overwrite")])
def test_chip(tmp_path, count, variant):
    images, _ = inventory(Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"]), PINS["index_sha256"])
    target = load_target(SPEC, Path(os.environ["MERLIN_CIRCT_FACTS"]) / "atlas")
    item, = (q for q in images.values() if len(q.inputs) == count)
    words, trace = recover(item, target)
    code = item.binary
    if variant == "padded":
        code = emit(tmp_path / "padded.bin", padded(words, trace["bank_timing"], load_design(SPEC).isa))
    if variant == "overwrite":
        code = emit(tmp_path / "overwrite.bin", overwrite(words))
    chip(tmp_path, code, frame(item), wrong=variant == "overwrite")
