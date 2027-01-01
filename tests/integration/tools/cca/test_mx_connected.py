"""Replay connected MX-Gemmini compiler outputs, including ABI stack arguments.

MERLIN_MX_CONNECTED is the output directory of tests/integration/designs/mx_gemmini/replay_connected.py and
MERLIN_GEMMINI_MX_FACTS the extracted facts directory of the MX-Gemmini design.
"""

import gzip
import json
import os
import shutil
from pathlib import Path

import pytest

from merlin.common.digest import sha256_bytes
from merlin.tools.cca import api, compiler
from merlin.tools.cca.lifting import load_target

MX = Path(__file__).resolve().parents[4] / "examples/designs/mx_gemmini"


@pytest.mark.parametrize("case,count,end", [("narrow", 118, 101), ("square", 134, 109)])
def test_connected_elf_projection(tmp_path, case, count, end):
    keys = ("MERLIN_MX_CONNECTED", "MERLIN_GEMMINI_MX_FACTS")
    if not all(os.environ.get(k) for k in keys):
        pytest.skip("set " + ", ".join(keys))
    publication, facts = (Path(os.environ[key]) for key in keys)
    directory = tmp_path / case
    shutil.copytree(publication / case, directory, ignore=shutil.ignore_patterns("cca-*"))
    shutil.copytree(publication / "profiles", tmp_path / "profiles")
    target = MX / "spec"
    out = tmp_path / "output"
    lifted = api.lift(target=target, facts=facts, elf=directory / "declared-layout.elf", compile_dir=directory,
                      entry="main", out=out, html=False, write_cursors_at_origin=True)
    assert not lifted["status"]["assumptions"]
    assert len(lifted["compiler"]["events"]) == count + 11
    candidate = api.analyze(out, tmp_path / "analysis")["candidate"]
    assert candidate["path"]["write_cursors_at_origin"] == ["CONFIG_SCALE_MEM.counter_reset"]
    assert candidate["schedule"]["coverage"]["unknown_operands"] == 0
    outputs = candidate["compiler"]["trace_outputs"]
    assert len(outputs) == 5
    assert sum(t["bytes"] for t in outputs.values()) == (14528 if case == "narrow" else 16640)
    assert outputs["c1_scales"]["dma_sha256"] != outputs["c1_scales"]["reference_sha256"]
    assert candidate["effect_profile"]["host_footprints"]["write"]["by_buffer"]["c2_scales"]["unique_bytes"] == (
        64 if case == "narrow" else 128)
    products = [row for row in candidate["schedule"]["compute"] if row["command"]=="LOOP_WS"]
    assert [p["unique_compatible_mapping"] for p in products] == ["projection","projection"]
    assert [p["observed_readout"] for p in products] == ["BF16","tiled E4M3"]
    vector, = candidate["schedule"]["vectors"]
    assert (vector["operation"],vector["logical_elements_per_command"])==("muls",4096)
    witness, = candidate["block_scaled"]["witnesses"]
    assert (witness["producer"], witness["consumer"], witness["scale_bytes"]) == (82, end, 128)
    ports, = candidate["compiler"]["rtl_port_projections"]
    assert ports["distinct_write_cycles"] == 264
    assert ports["simultaneous_write_cycles"] == {"codes+resident_scales":8, "codes+host_scales":0,
                                                   "host_scales+resident_scales":4}
    assert [ports["ports"][name]["writes"] for name in ("codes", "resident_scales", "host_scales")] == [256, 16, 4]

    # Keep all command operands and the pass flag intact. Rehash a one-byte
    # mutation to exercise the independent numerical check beyond trace identity.
    buffers = lifted["program"].pop("buffers")
    binding = load_target(target, facts)
    trace = directory / "commit.log.gz"
    receipt = directory / "checked-commands.json"
    original, data = trace.read_bytes(), receipt.read_bytes()
    model = lifted["compiler"]["functional_model"]
    for key in ("spike_sha256", "extension_sha256", "params_sha256"):
        assert model[key] == json.loads(data)[key]
        receipt.write_text(json.dumps(json.loads(data) | {key: "0" * 64}))
        with pytest.raises(ValueError, match="functional receipt"):
            compiler.bind(lifted, binding, directory, max_events=5000)
    receipt.write_bytes(data)
    raw = bytearray(gzip.decompress(original))
    token = f"mem {buffers['c1_scales']['address']:#018x} 0x".encode()
    offset = raw.index(token) + len(token)
    raw[offset:offset + 2] = f"{int(raw[offset:offset + 2], 16) ^ 1:02x}".encode()
    trace.write_bytes(gzip.compress(raw))
    receipt.write_text(json.dumps(json.loads(data) | {"trace_sha256": sha256_bytes(raw)}))
    with pytest.raises(ValueError, match="trace differs from c1_scales_ref"):
        compiler.bind(lifted, binding, directory, max_events=5000)
    trace.write_bytes(original)
    receipt.write_bytes(data)
    path = directory / "rtl-ports.json"
    ports = json.loads(path.read_bytes())
    ports["transactions"][0]["ports"]["codes"][0][1] += 1
    path.write_text(json.dumps(ports))
    with pytest.raises(ValueError, match="codes port"):
        compiler.bind(lifted, binding, directory, max_events=5000)
    path = directory / "object/physical_program.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="compiler products"):
        compiler.bind(lifted, binding, directory, max_events=5000)
