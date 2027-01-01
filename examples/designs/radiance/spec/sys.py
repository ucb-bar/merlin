"""Single-cluster simulator profile pending hardware qualification.

radiance-mlir fd091ebfcdff profiles/single-cluster-full-mx.yaml and lib/VerifyProfile.cpp
mx-gemmini-mlir 98abac5f0ee5 mx_gemmini_support/command_ir.py
"""

from merlin.contracts.hardware.components import Component, System
from merlin.contracts.hardware.mailbox import CommandPort, Mailbox, RegisterPage
from merlin.contracts.hardware.systems import (
    Backend,
    Collective,
    Fabric,
    Handoff,
    PostedRows,
)
from merlin.contracts.model import Design

PARENT = "muon"


# Uniform launch across both cores. The two cluster barriers count all participating warps.
COLLECTIVE = Collective(
    profile="single-cluster-full-mx",
    sha256="facc919bcc7b155b485f21f98d1108c16a670f0a34bb6f6db8481256842ee499",
    site="site_id", warps_per_core="warps_per_core", participants="num_warps", slot="barrier_id",
    consumer="bufferization.to_tensor", instruction="NU_SYNC_WARPS",
)

HANDOFFS = (
    Handoff("matrix", "simt", ("readout_to_smem", "wait", "smem_fence", "barrier", "launch")),
    Handoff("simt", "matrix", ("launch", "barrier", "smem_fence", "use")),
)


def matrix_port(receiver: Design) -> CommandPort:
    """WithRadianceMxGemmini at 266c593 has a 32-byte DMA port and 8192 shared rows."""
    load = {"destination_columns": 6}
    store = {"source_columns": 6}
    # Zero marks absent fields. ConfigsFP also bypasses the load scaler.
    fields = {
        "CONFIG.load": {"block_stride": 13, "scale": 0},
        "MVIN": load, "MVIN2": load, "MVIN3": load,
        "MVOUT": store, "STORE_SPAD": store,
        "PRELOAD": {"preload_tile_k": 0, "destination_tile_i": 0, "destination_tile_j": 0},
        "LOOP_WS": {"lut_per_k_block": 0},
        "CONFIG_SCALE_MEM": {
            "shared_accumulator": 0, "act_codebooks_in_half": 0, "weight_codebooks_in_half": 0,
            "weight_codebooks_per_k_block": 0, "weight_mixed_k": 0, "act_mixed_k": 0,
        },
        "MX_LOAD_LUT": {"half_mode": 0, "half": 0, "gated": 0},
    }
    # The gateway carries register values separately and fixes the header register indices.
    port = CommandPort.bind(receiver, ("rs1", "rs2"), field_bits=fields, rd=0, xs1=1, xs2=1, xd=0, rs1=1, rs2=2)
    absent = "No function code in the cluster receiver's GemminiISA.scala."
    return port.without(
        LOOP_WS_CONFIG_LUTS=absent, LOOP_WS_CONFIG_KMIX=absent, LOOP_WS_CONFIG_KMASK=absent,
        LOOP_WS_CONFIG_KMIX_A=absent, QUEUE_FREE=absent,
        VPU_EXEC="The vector port requires a local dual-ported scratchpad.",
        SPAD_REQUANT="The base configuration omits the scratchpad requantization sequencer.",
        COUNTER_OP="The cluster instantiates zero performance counters.",
    )


def systems(parent: System, *, mx_gemmini: Design) -> tuple[System, ...]:
    core, = parent.cores
    port = matrix_port(mx_gemmini)
    matrix = Component(
        "matrix", port.commands, (),
        parameters=(("mesh_rows", 16), ("mesh_columns", 16)),
        unresolved=("Verify runtime mailbox addresses, idle observations, and each numerical mode.",),
    )
    mailbox = Mailbox(
        port=port, page=RegisterPage("shared", base=0x84000, size=4096, prefix=0x40000000),
        word_bits=32, store="SW_SHARED", load="LW_SHARED",
        payloads=((0x10, 0x14), (0x18, 0x1C)), submit=0, busy=0x20,
        fences=("FENCE_RW", "FENCE_SHARED"), flush_before_drain=("global",),
    )
    cluster = Fabric(
        # WithRadianceMxGemmini shares its scratchpad with the cluster.
        memory="smem", size_bytes=128 * 1024, banks=4,
        shared_store="scratchpad",
        private_bytes=(("accumulator", 32 * 1024),), private_banks=(("accumulator", 1),),
        # Each external bank accepts two queued writes outside the receiver busy signal.
        posted_writes=PostedRows(depth=2),
        # The profile puts GPU DRAM at 0x1_0000_0000. The issuer passes its address in two words.
        issuer="simt", transport="mmio", pointer_bits=32, receiver_address_bits=33,
        mailbox=mailbox, collective=COLLECTIVE, handoffs=HANDOFFS,
    )
    radiance = parent.derive(
        "radiance", cores=core.replicate(2), shared=(matrix,), fabric=cluster,
        add=(Backend(port.target, "matrix"),), coordinator="radiance",
    )
    return (radiance,)
