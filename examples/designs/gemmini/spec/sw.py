"""Merlin target declarations. The RoCC entry accepts an instruction word and host register values."""

from dataclasses import dataclass
from functools import partial

from lib.protocols.rocc import command, decode_command
from spec.dsl.intent.isa import InstructionSet

from .arch import GemminiArchitecture
from .nums import GemminiNumerics


@dataclass(frozen=True)
class GemminiSoftware:
    architecture: GemminiArchitecture
    isa: InstructionSet
    numerics: GemminiNumerics

    @property
    def decode(self):
        return partial(decode_command, self.isa)

    @property
    def operands(self):
        return partial(command, self.isa)

    @property
    def host_entry(self):
        return self.architecture.system.run_host

    @property
    def decoded_operations(self):
        """Direct engine entry points for callers that already have row transfers or waves."""
        s = self.architecture.system
        return {"row_transfer": s.move, "mesh_waves": s.compute, "loop_waves": s.unroll}

    @property
    def constraints(self):
        sp, acc = (self.architecture.storage[k] for k in ("scratchpad", "accumulator"))
        return {"scratchpad_rows": sp.banks * sp.depth, "accumulator_rows": acc.banks * acc.depth,
                "scratchpad_row_bytes": sp.data_bits // 8, "accumulator_row_bytes": acc.data_bits // 8,
                "host_address_unit": "byte", "local_address_unit": "row",
                "move_out": "source rows use the configured conversion, pooling and host byte stride",
                "mesh_writeback": "masked scratchpad bytes or accumulator lanes, with optional accumulation",
                "loop_input": "encoded loop configuration followed by LOOP_WS or LOOP_CONV_WS",
                "load_completion": "local rows written", "store_completion": "local rows dispatched"}

    @property
    def semantics(self):
        """Match weight-stationary dot against the 20-bit wrapping recurrence for this mesh."""
        return {"weight_stationary_dot": self.numerics.dot, "pe_mac": self.numerics.mac,
                "output_stationary_readout": self.numerics.shifted_cell_output}
