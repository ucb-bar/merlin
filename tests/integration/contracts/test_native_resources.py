"""Clock selected generated modules in isolation with controlled input and return signals."""

import shutil
import subprocess
from pathlib import Path

from merlin.contracts import load_design
from tests.integration.contracts.test_native_streams import pinned

HARNESS = Path(__file__).with_name("row_reference")
DESIGN = load_design("examples/designs/atlas/spec")


def verilate(tmp_path, top):
    rtl = pinned("MERLIN_TEST_ROW_RTL", "atlas", "ee290_rtl")
    assert shutil.which("verilator")
    subprocess.run([
        "verilator", "--cc", "--exe", "--build", "-MAKEFLAGS", "VM_PARALLEL_BUILDS=0",
        "--top-module", top, "-Wno-fatal", "-y", rtl, rtl / f"{top}.sv", HARNESS / f"{top}.cpp",
    ], cwd=tmp_path, check=True, timeout=180)
    return tmp_path / "obj_dir" / f"V{top}"


def test_slot_read_port_and_wrapped_pair(tmp_path):
    module = verilate(tmp_path, "InnerProductTreesSequencer")
    rows = DESIGN.software["timing"]["mappings"]["mxu1_matmul"]["rows"]
    assert DESIGN.software["programming"]["row_ports"]["shared_accumulator_read"]
    records = subprocess.check_output([module], text=True, timeout=10).splitlines()
    assert len(records) == 14
    for line in records[:12]:
        fields = line.split()
        fn, gap = int(fields[1]), int(fields[4])
        assert int(fields[12]) == (max(0, rows - gap) if fn == 6 else 0)
    # The sequencer wraps the high half. This is distinct from compiler and simulator admission.
    assert DESIGN.isa["state"]["mreg"]["wraps"]
    assert all(f"reg63 accesses {rows} reg0 accesses {rows}" in line for line in records[12:])


def test_every_vector_pair_and_stalled_writeback(tmp_path):
    from merlin.contracts.hardware.completion import CompletionTrace

    fsm = verilate(tmp_path, "VectorFSM")
    pools = DESIGN.software["programming"]["writeback"]
    # VectorIO.scala orders the FSM operation IDs separately from instruction opcodes.
    # The generic FP8 entry has no public encoding.
    ids = ["VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VRECIP_BF16", "VSQRT", "VSIN", "VCOS", "VTANH", "VLOG2", "VEXP", "VEXP2", "VSQUARE_BF16", "VCUBE_BF16", "VREDSUM_ROW_BF16", "VREDSUM_BF16", "_", "VFP8PACK", "VFP8UNPACK", "VRELU", "VREDMAX_ROW_BF16", "VREDMIN_ROW_BF16", "VREDMAX_BF16", "VREDMIN_BF16", "VMAX_BF16", "VMIN_BF16", "VMOV", "VLI_ONE", "VLI_COL", "VLI_ROW", "VLI_ALL"]
    assert set(ids) - {"_"} == set(pools["vpu"]["instructions"])
    allowed = denied = 0
    records = subprocess.check_output([fsm], text=True, timeout=10).splitlines()
    assert len(records) == len(ids) - 1
    for line in records:
        op, _, mask, a, b, x, y, first, _ = map(int, line.split())
        name = ids[op]
        for i, other in enumerate(ids):
            if other == "_":
                continue
            trace = CompletionTrace(pools)
            trace.issue("x", name)
            try:
                trace.issue("y", other)
            except ValueError:
                denied += 1
                assert not (mask >> i & 1), (name, other)
            else:
                allowed += 1
                assert mask >> i & 1, (name, other)
        direct, service = CompletionTrace(pools), CompletionTrace(pools)
        for trace in (direct, service):
            trace.issue("x", name)
        for port, (responses, writes) in enumerate(((a, x), (b, y))):
            if responses:
                direct.accept("x", port, writes)
                if not port and first > 1:
                    assert not service.respond("x", port, first - 1, writes=0)
                    responses -= first - 1
                service.respond("x", port, responses, writes=writes)
        direct.finish()
        service.finish()
    assert (allowed, denied) == (402, 439)


def test_scalar_load_writebacks_and_visibility(tmp_path):
    import pytest

    from merlin.contracts.isa import encode
    from merlin.contracts.isa.setting_effects import schedule

    core = verilate(tmp_path, "ScalarCore")
    program = tmp_path / "program.bin"
    peers = {
        "SELD": dict(scale_register=2, rs1=0, immediate=4),
        "LW": dict(rd=4, rs1=0, immediate=4),
        "SELI": dict(scale_register=2, scale_bits=3),
        "ADDI": dict(rd=4, rs1=0, immediate=7),
        "VFP8PACK": dict(source=0, destination=2, scale_register=1),
    }
    loads = [("SELD", dict(scale_register=1, rs1=0, immediate=0)), ("LW", dict(rd=1, rs1=0, immediate=0))]
    for load in loads:
        for name, fields in peers.items():
            for gap in range(1, 5):
                delay = [("DELAY", dict(cycles=gap - 2))] if gap > 1 else []
                commands = [load, *delay, (name, fields), ("DELAY", dict(cycles=8)), ("ECALL", {})]
                program.write_bytes(b"".join(encode(DESIGN.isa["instructions"], *op).to_bytes(4, "little")
                                             for op in commands))
                result = subprocess.run([core, program], capture_output=True, timeout=5, text=True)
                hazard = None
                if name in ("SELD", "LW") and gap < 3:
                    hazard = "prior load response pending"
                elif name in ("SELI", "ADDI") and gap == 3:
                    hazard = "response collides"
                if hazard:
                    assert result.returncode and hazard in result.stdout + result.stderr
                else:
                    result.check_returncode()
                # The scalar core does not interlock a scale read. Observe the value at the VPU port.
                stale = load[0] == "SELD" and name == "VFP8PACK" and gap < 4
                if load[0] == "SELD" and name == "VFP8PACK":
                    assert result.stdout.splitlines() == [f"scale {0 if stale else 127}"]
                if hazard or stale:
                    with pytest.raises(ValueError, match="before ready"):
                        list(schedule(DESIGN.isa, commands))
                else:
                    assert list(schedule(DESIGN.isa, commands))[-3]["issue"] == gap


def test_local_bank_grants_and_backpressure(tmp_path):
    """DMA can retry a denied beat. The scalar and vector paths cannot share a bank."""
    rtl = pinned("MERLIN_TEST_ROW_RTL", "atlas", "memory_banks")
    banks = DESIGN.software["programming"]["bank_port"]["banks"]
    assert banks == 6
    subprocess.run([
        "verilator", "--cc", "--exe", "--build", "-MAKEFLAGS", "CFG_CXXFLAGS_PCH_I=-include",
        "--assert", "--x-initial", "0", "--top-module", "Vmem", "-Wno-fatal",
        rtl / "Vmem.sv", *(rtl / f"banks_{i}.sv" for i in range(banks)),
        rtl / "chipyard.harness.TestHarness.EE290SimConfig.top.mems.v", HARNESS / "Vmem.cpp",
    ], cwd=tmp_path, check=True, timeout=180)
    sim = tmp_path / "obj_dir/VVmem"
    result = subprocess.check_output([sim], cwd=tmp_path, text=True, timeout=10)
    assert "48 same-bank denials, 240 different-bank grants" in result
    assert "28 blocked cycles then grant, exact readback" in result
    assert "PASS 36 DMA pairs" in result
    collision = subprocess.run([sim, "collision"], cwd=tmp_path, text=True, capture_output=True, timeout=10, check=False)
    assert collision.returncode != 0
    assert "scalar load and VLOAD target same VMEM bank" in collision.stdout + collision.stderr
