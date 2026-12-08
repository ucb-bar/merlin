"""One shared exponent per output, widening integer reduction, BF16 writeback."""

from spec import ppa
from spec import BF16, FP8, I32, MemoryInterface, PipelinedBlock, Register, Storage, at, broadcast, spatial, temporal, wires


class AtlasAdderTree(PipelinedBlock):
    # The row read issues at cycle 0. Each tuple groups operations in one later cycle.
    pipeline = (
        ("multiply", "scale"),  # cycle 1
        ("align", "reduce", "convert"),  # cycle 2
    )

    command = ppa.Profile.COMMAND
    column = ppa.Profile.COMPUTE
    multiplier = ppa.Profile.COMPUTE
    activation_read = ppa.Profile.SRAM_READ
    accumulator_read = ppa.Profile.SRAM_READ
    writeback = ppa.Profile.SRAM_WRITE

    @ppa.observe(command)
    def execute(
        self,
        A: MemoryInterface["sram", FP8["K"]],
        W: Storage["register", FP8[2, "N", "K"]],  # MXU weight bank, filled by VMATPUSH_W in matrix_storage.py.
        C: MemoryInterface["sram", BF16["N"]],
        *,
        register: int,     # Activation MREG number.
        slot: int,         # Weight tile in W (0 or 1).
        accumulator: int,  # Bank in C (0 or 1).
        accumulate: bool,  # VMATMUL_ACC starts from C. VMATMUL starts from zero.
    ) -> MemoryInterface["sram", BF16["N"]]:
        """One tile of ordinary finite inputs. A zero contributes exponent -1024."""
        _, N, K = W.dtype.shape
        half, bank = divmod(register, A.banks)
        # Reserve room for K products and the initial column sum to add with the same sign.
        headroom = (K + 1).bit_length() + 1

        # ii spaces row launches in cycles. Overlap lets earlier rows finish in later stages.
        for m in temporal(C.depth, ii=1, overlap=True):
            # One MREG row, interpreted as K E4M3 bytes, feeds every column.
            row = A.load(bank=bank, addr=half * C.depth + m, observe=self.activation_read)
            activations = broadcast(row, lanes=N)
            previous = C.load(bank=accumulator, addr=m, observe=self.accumulator_read) if accumulate else [BF16(0)] * N

            result = wires(N)
            for n in spatial(N, observe=self.column):
                # Each output column has its own tree with K parallel multipliers.
                product = wires(K)
                aligned = wires(K)
                # Each column has one register bank per cut. Its shift() call names the payload.
                cycle = self.cycle
                products_q = Register(shift=cycle["scale"] - cycle["multiply"])
                scale_q = Register(shift=cycle["align"] - cycle["scale"])
                aligned_q = Register(shift=cycle["reduce"] - cycle["align"])
                sum_q = Register(shift=cycle["convert"] - cycle["reduce"])
                result_q = Register(shift=1)
                with at(cycle["multiply"]):
                    w = W.read()[slot, n]
                    initial_sum = previous[n]
                    for k in spatial(K, observe=self.multiplier):
                        product[k] = activations[n][k] * w[k]
                product, initial_sum = products_q.shift((product, initial_sum))

                with at(cycle["scale"]):
                    largest = max(max(p.exponent for p in product), initial_sum.exponent)
                    anchor = largest + headroom
                    # One integer count represents this much of the final sum.
                    unit = 2 ** (anchor - 31)
                product, initial_sum, unit = scale_q.shift((product, initial_sum, unit))

                with at(cycle["align"]):
                    for k in spatial(K):
                        aligned[k] = I32(int(product[k] / unit))
                    aligned_initial_sum = I32(int(initial_sum / unit))
                aligned, aligned_initial_sum, unit = aligned_q.shift((aligned, aligned_initial_sum, unit))

                with at(cycle["reduce"]):
                    # All terms now share the same scale, including the old accumulator value.
                    total = I32(sum(aligned) + aligned_initial_sum)
                total, unit = sum_q.shift((total, unit))

                with at(cycle["convert"]):
                    # Round once per column, then carry its BF16 result forward one cycle.
                    result[n] = result_q.shift(BF16(total * unit))

            # Column lanes -> one accumulator-bank row write.
            C.store(bank=accumulator, addr=m, value=result, observe=self.writeback)
        return C
