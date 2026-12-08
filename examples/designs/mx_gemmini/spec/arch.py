"""Software-visible MX-Gemmini architecture."""

from spec import architecture

from .isa import VPU_OPS



def architecture_spec(catalog):
    @architecture
    class HostArchitecture:
        instruction_set = catalog
        vector_operations = VPU_OPS
        optional_vector_operations = VPU_OPS[12:]

    return HostArchitecture
