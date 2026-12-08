"""Each MXU has two resident weight tiles and two private BF16 accumulator banks."""

from spec import ppa
from typing import NamedTuple

from spec import BF16, FP8, MemoryInterface, SRAM, Storage, spatial, temporal
from ..nums import AtlasMath
from .memory import MatrixRegisterView


class AtlasMatrixOperands(NamedTuple):
    A: MemoryInterface           # shared physical MREG
    W: Storage                   # MXU owns the weight registers: W[slot, output column, reduction term].
    C: MemoryInterface           # [accumulator, row] of BF16 vectors

    panel_transfer = ppa.Profile.TRANSFER

    @ppa.observe(panel_transfer)
    def transfer(self, cmd, bf16: MatrixRegisterView):
        op = cmd.operation
        if op not in ("push_weight", "push_fp8", "push_bf16", "pop_fp8", "pop_bf16"):
            raise ValueError(op)
        slot = cmd.slot if op == "push_weight" else cmd.accumulator
        if slot not in (0, 1):
            raise ValueError("weight slot must be 0 or 1" if op == "push_weight" else "accumulator must be 0 or 1")
        register = cmd.register
        bank, first = bf16.location(register, 0)
        lanes = bf16.lanes

        match op:
            case "push_weight":
                for column in temporal(self.C.depth, ii=1):
                    self.W[slot, column].write(self.A.load(bank=bank, addr=first + column))
                return self.W
            case "push_fp8":
                for row in temporal(self.C.depth, ii=1):
                    raw = self.A.load(bank=bank, addr=first + row)
                    word = [AtlasMath.mxu_push_fp8(raw[k]) for k in spatial(len(raw))]
                    self.C.store(bank=slot, addr=row, value=word)
                return self.C
            case "push_bf16":
                for row in temporal(self.C.depth, ii=1):
                    lo, hi = [bf16.load(bank=(register + h) % 64, addr=row) for h in spatial(2)]
                    self.C.store(bank=slot, addr=row, value=lo + hi)
                return self.C
            case "pop_bf16":
                for row in temporal(self.C.depth, ii=1):
                    word = self.C.load(bank=slot, addr=row)
                    for h in spatial(2):
                        bf16.store(bank=(register + h) % 64, addr=row, value=word[h * lanes:(h + 1) * lanes])
            case "pop_fp8":
                for row in temporal(self.C.depth, ii=1):
                    word = self.C.load(bank=slot, addr=row)
                    raw = [AtlasMath.mxu_pop_fp8(word[k], cmd.scale) for k in spatial(len(word))]
                    self.A.store(bank=bank, addr=first + row, value=raw)
        return self.A


def atlas_mxu_operands(mreg, *, name):
    tile = mreg.data_bits // 8
    weights = Storage(f"{name}.weights", FP8[2, tile, tile], kind="register", reset=0)
    accumulators = SRAM(f"{name}.accumulators", BF16[tile], banks=2, depth=tile, ports="1R1W")
    return AtlasMatrixOperands(mreg, weights, accumulators)
