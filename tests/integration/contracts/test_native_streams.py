"""Optional C++ and RTL comparisons, built from the specimen's pinned sources."""

import hashlib
import itertools
import json
import os
import runpy
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.hardware.divergence import MaskTrace
from merlin.contracts.hardware.families import read_family
from merlin.testgen.qualification.packets import execute
from tests.integration.contracts.test_packet_execution import (
    lane_program,
    program,
    synchronization_cases,
)
from tests.integration.contracts.test_packet_readout import connected_cases

HERE = Path(__file__).parent


def pinned(variable, name, key=None):
    if variable not in os.environ:
        pytest.skip(f"set {variable} to the pinned source directory")
    root = Path(os.environ[variable]).resolve()
    pins = json.loads(Path("examples/designs", name, "provenance/sources.json").read_text())
    if key is None:
        source, = pins["sources"].values()
    else:
        source = pins["sources"][key]
    for path, digest in source["sha256"].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
    return root


def test_packet_reference(tmp_path):
    root = pinned("MERLIN_TEST_VTA_SRC", "vta")
    ap = Path(os.environ["MERLIN_TEST_AP_INCLUDE"]).resolve()
    cfg = json.loads((root / "config/vta_config.json").read_text())
    package = runpy.run_path(str(root / "config/pkg_config.py"))
    flags = package["PkgConfig"](cfg).macro_defs
    hls = root / "hardware/xilinx/src"
    harness = HERE / "packet_reference"
    # The C simulation includes this AXI header but uses no AXI types.
    (tmp_path / "ap_axi_sdata.h").touch()
    exe = tmp_path / "probe"
    subprocess.run(["g++", "-std=c++14", "-O1", "-fno-strict-aliasing", f"-I{tmp_path}", f"-I{harness}",
                    f"-I{root / 'include'}", f"-I{ap}", f"-I{hls}", *flags, hls / "vta.cc",
                    harness / "probe.cc", "-o", exe], check=True, cwd=tmp_path, timeout=120)
    design = load_design("examples/designs/vta/spec")
    products = (program(*args) for args in itertools.product((19, 47, 101, 129), (0, 1), (False, True), range(4)))
    lanes = (lane_program(op, imm, reset, repeat=repeat) for op, imm, reset, repeat in
             itertools.product(range(4), (None, -32768, -5, 0, 8, 32767), (0, 1), (False, True)))
    shifts = (lane_program(3, amount, 0) for amount in range(32))
    copies = itertools.chain(products, synchronization_cases(), connected_cases())
    cases = itertools.chain(((False, case) for case in copies),
                            ((True, case) for case in itertools.chain(lanes, shifts)))
    for arithmetic, (packets, images, expected) in cases:
        for name, data in dict(images, packets=b"".join(packets)).items():
            (tmp_path / f"{name}.bin").write_bytes(data)
        actual = tmp_path / "actual.bin"
        actual.unlink(missing_ok=True)
        dump = tmp_path / "accumulator.bin"
        dump.unlink(missing_ok=True)
        args = [exe, "--arithmetic"] if arithmetic else [exe]
        subprocess.run(args, cwd=tmp_path, timeout=10, check=True)
        result = execute(design, packets, images)
        assert actual.read_bytes() == expected == result.external["output"]
        if arithmetic:
            assert dump.read_bytes() == result.local["acc", 0] + result.local["acc", 1]

    from merlin.testgen.support.writeback import generate_updates

    generated = 0
    for row in generate_updates(tmp_path, design):
        proof = row["packet_execution"]
        assert proof["status"] == "checked_cpu" and not proof["device_executed"]
        with np.load(tmp_path / row["directory"] / "tensors.npz", allow_pickle=False) as bank:
            for name in ("input", "weight", "microcode", "acc", "output"):
                # The C harness opens every image, including the two unused ports for ALU.
                image = bank.get("external." + name)
                (tmp_path / f"{name}.bin").write_bytes(image.tobytes() if image is not None else bytes(8))
            for i in range(proof["cases"]):
                (tmp_path / "packets.bin").write_bytes(bank[f"stream{i}"].tobytes())
                actual.unlink(missing_ok=True)
                subprocess.run([exe], cwd=tmp_path, timeout=10, check=True)
                assert actual.read_bytes() == bank[f"readout{i}"].tobytes()
                generated += 1
    assert generated == 10


def test_warp_control(tmp_path):
    root = pinned("MERLIN_TEST_VORTEX_SRC", "vortex")
    harness = HERE / "warp_reference"
    shutil.copy(harness / "tb.sv", tmp_path)
    subprocess.run(["bash", harness / "build.sh", tmp_path, root], check=True, timeout=150)
    spec = load_design("examples/designs/vortex/spec")
    family = read_family(spec.software["dataflow"]["families"]["threads"])
    control = replace(family, first="taken")
    states = [MaskTrace(family, 15) for _ in range(4)]
    negative = 0
    masks, predicates, joins, leaders = set(), set(), set(), set()
    for line in (tmp_path / "trace.txt").read_text().splitlines():
        key, *fields = line.split()
        if key == "leader":
            active, lane, bit = map(int, fields)
            assert family.leader_index(active) == lane and bit == 1 << lane
            leaders.add(active)
        elif key == "mask":
            warp, inv, active, bits, first, second = map(int, fields)
            pred = bits ^ (15 if inv else 0)
            assert family.partition(active, pred) == (first, second)
            negative += control.partition(active, pred) != (first, second)
            masks.add((warp, inv, active, bits))
        elif key == "pred":
            inv, active, bits, fallback, selected = map(int, fields)
            source = tuple(0xFFFFFFFE | ((bits >> i) & 1) for i in range(4))
            assert family.predicate(active, source, invert=bool(inv), fallback=fallback) == selected
            predicates.add((fallback, inv, active, bits))
        elif key in ("nest", "restore"):
            warp, depth, ptr, mask, pc = map(int, fields)
            state = states[warp]
            assert pc == 0x9004 + 32 * warp + 4 * depth and ptr == depth + 1
            if key == "nest":
                assert state.split(1 << depth) == depth
                assert not state.join(depth)
            else:
                assert state.join(depth)
            assert state.active == mask
            joins.add((key, warp, depth))
    assert leaders == set(range(1, 16))
    assert masks == set(itertools.product(range(4), range(2), range(1, 16), range(16)))
    assert predicates == {(5 * w, inv, active, bits) for w, inv, active, bits in masks}
    assert joins == set(itertools.product(("nest", "restore"), range(4), range(3)))
    for state in states:
        state.finish()
        assert state.active == 15
    assert negative == 224
