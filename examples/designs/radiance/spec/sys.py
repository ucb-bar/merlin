"""Single-cluster simulator profile pending hardware qualification.

radiance-mlir fd091ebfcdff profiles/single-cluster-full-mx.yaml and lib/VerifyProfile.cpp
mx-gemmini-mlir 98abac5f0ee5 mx_gemmini_support/command_ir.py
"""

from merlin.contracts.hardware.components import Component, System
from merlin.contracts.hardware.mailbox import CommandPort, Mailbox, RegisterPage
from merlin.contracts.hardware.systems import Backend, Collective, Fabric, Handoff, PostedRows
from merlin.contracts.model import Design

PARENT = "muon"


def systems(parent: System, *, mx_gemmini: Design) -> tuple[System, ...]:
    core, = parent.cores
    # The gateway carries register values separately and fixes the header register indices.
    port = CommandPort.bind(mx_gemmini, ("rs1", "rs2"), rd=0, xs1=1, xs2=1, xd=0, rs1=1, rs2=2)
    # WithRadianceMxGemmini uses defaultMxFPConfig with shared external memory.
    # Scratchpad.scala requires local banks for the vector read port.
    port = port.without(
        VPU_EXEC="The vector port requires a local dual-ported scratchpad.",
        SPAD_REQUANT="The base configuration omits the scratchpad requantization sequencer.",
        COUNTER_OP="The cluster instantiates zero performance counters.",
    )
    matrix = Component(
        "matrix", port.commands, (),
        parameters=(("mesh_rows", 16), ("mesh_columns", 16)),
        unresolved=("Verify runtime mailbox addresses, idle observations, and each numerical mode.",),
    )
    cluster = Fabric(
        # WithRadianceMxGemmini shares its scratchpad with the cluster.
        memory="smem", size_bytes=128 * 1024, banks=4,
        shared_store="scratchpad", private_bytes=(("accumulator", 32 * 1024),),
        # Each external bank accepts two queued writes outside the receiver busy signal.
        posted_writes=PostedRows(depth=2),
        issuer="simt", transport="mmio", pointer_bits=32,
        mailbox=Mailbox(
            port=port, page=RegisterPage("shared", base=0x84000, size=4096, prefix=0x40000000),
            word_bits=32, store="SW_SHARED", load="LW_SHARED",
            payloads=((0x10, 0x14), (0x18, 0x1C)), submit=0, busy=0x20,
            fences=("FENCE_RW", "FENCE_SHARED"), flush_before_drain=("global",),
        ),
        # Uniform launch across both cores. The two cluster barriers count all participating warps.
        collective=Collective(
            profile="single-cluster-full-mx",
            sha256="facc919bcc7b155b485f21f98d1108c16a670f0a34bb6f6db8481256842ee499",
            site="site_id", warps_per_core="warps_per_core", participants="num_warps", slot="barrier_id",
            consumer="bufferization.to_tensor", instruction="NU_SYNC_WARPS",
        ),
        handoffs=(
            Handoff("matrix", "simt", ("readout_to_smem", "wait", "smem_fence", "barrier", "launch")),
            Handoff("simt", "matrix", ("launch", "barrier", "smem_fence", "use")),
        ),
    )
    radiance = parent.derive(
        "radiance", cores=core.replicate(2), shared=(matrix,), fabric=cluster,
        add=(Backend(port.target, "matrix"),), coordinator="radiance",
    )
    return (radiance,)
