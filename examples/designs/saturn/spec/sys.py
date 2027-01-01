"""Two vector geometries. Only EE290SimConfig has an independent RTL witness."""

from merlin.contracts.hardware.components import Core, System

PARENT = "rvv"


def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector")
    comparison = vector.vector_mode(register_bits=512, element_bits=8, active=8)
    ee290 = comparison.vector_mode(register_bits=256, dlen=128, interleaved_banks=4)
    return (
        parent.derive("saturn", cores=(Core("vector", (comparison,)),)),
        parent.derive("saturn_ee290", cores=(Core("vector", (ee290,)),), unresolved=(
            "The alternate format bit is live. Base vector replay excludes alternate arithmetic.",
            "Segmented FP32/64 arithmetic reports invalid in fflags bit 0 and omits the other flags.",
            "An immediate vxsat read can precede vector completion.",
        )),
    )
