"""Two vector geometries. Only EE290SimConfig has an independent RTL witness."""

from merlin.contracts.hardware.components import Core, System

PARENT = "rvv"


def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector")
    comparison = vector.vector_mode("vector", register_bits=512, element_bits=8, active=8)
    ee290 = vector.vector_mode("vector", register_bits=256, dlen=128, element_bits=8, active=8)
    return (
        parent.derive("saturn", cores=(Core("vector", (comparison,)),)),
        parent.derive("saturn_ee290", cores=(Core("vector", (ee290,)),)),
    )
