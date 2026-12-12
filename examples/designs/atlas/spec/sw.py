"""Merlin can select either matrix instruction sequence for a compatible reduction."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spec.dsl.body import Body
from spec.dsl.intent.isa import Instruction
from spec.dsl.intent.programming import RegisterScheduling

from .block.adder_tree import AtlasAdderTree
from .block.matrix_storage import AtlasMatrixOperands
from .block.systolic_array import AtlasSystolicArray
from .public.sw import BF16_RELU, VECTOR_LOAD, VECTOR_STORE

if TYPE_CHECKING:
    from .sys import Atlas


@dataclass(frozen=True)
class MatrixCapability:
    __spec_derived__ = ("weight_slots", "accumulator_banks")
    engine: AtlasSystolicArray | AtlasAdderTree
    operands: AtlasMatrixOperands
    equation: Body
    load_weights: Instruction
    first_product: Instruction
    next_product: Instruction
    readout_bf16: Instruction

    @property
    def weight_slots(self):
        return self.operands.W.dtype.shape[0]

    @property
    def accumulator_banks(self):
        return self.operands.C.banks


class AtlasTarget:
    weight_layout = ("output_column", "reduction_term")

    def __init__(self, core: "Atlas"):
        config, numerics, isa = core.config, core.nums, core.isa
        self.isa = isa
        self.tile = (config.tile,) * 3           # logical M, N, K
        self.dot = tuple(
            MatrixCapability(engine, operands, equation, isa[f"VMATPUSH_W_{unit}"],
                             isa[f"VMATMUL_{unit}"], isa[f"VMATMUL_ACC_{unit}"], isa[f"VMATPOP_BF16_{unit}"])
            for unit, engine, operands, equation in (
                ("MXU0", core.mxu0, core.mxu0_operands, numerics.mxu0),
                ("MXU1", core.mxu1, core.mxu1_operands, numerics.mxu1),
            )
        )
        self.bf16_pack_requires = (numerics.exact_pack, numerics.reciprocal_scales)
        self.readout_fp32 = numerics.readout_fp32
        self.vector = tuple(
            (isa[name], core.vpu.execute, core.vpu.instructions[name])
            for name in ("VSIN", "VCOS", BF16_RELU["instruction"], "VREDSUM_ROW_BF16", "VREDSUM_BF16", "VFP8PACK", "VFP8UNPACK")
        )
        self.transpose = (isa["VTRPOSE_XLU"], core.xlu.transpose)
        self.vector_load = (isa[VECTOR_LOAD], core.lsu.vload)
        self.vector_store = (isa[VECTOR_STORE], core.lsu.vstore)
        self.mreg_ports = core.mreg.panel.storage.permits_accesses
        self.mreg_scheduling = RegisterScheduling(isa, "mreg", bypass_pending_readers=(isa[VECTOR_LOAD],))
        self.wait_channel = isa["DMA_WAIT_ANY"]  # waits only for the selected channel
