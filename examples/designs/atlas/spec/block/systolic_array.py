"""Atlas MXU0. Each PE rounds its partial sum to BF16 before forwarding it."""

from spec import ppa
from ..nums import mxu0_mac
from spec import BF16, FP8, MemoryInterface, MeshSchedule, RowMesh, RowSchedule, Register, Storage, at, east, north, south, spatial, temporal, west, wires


class AtlasSystolicArray(RowMesh):
    # A stage is the logic between clocked registers down one PE column.
    schedule: RowSchedule = RowSchedule(mapping=MeshSchedule(rows_per_stage=1))

    command = ppa.Profile.COMMAND
    pe = ppa.Profile.PE
    activation_read = ppa.Profile.SRAM_READ
    accumulator_read = ppa.Profile.SRAM_READ
    partial_sum_link = ppa.Profile.TIMING_PATH
    writeback = ppa.Profile.SRAM_WRITE

    @schedule.mesh
    @ppa.observe(command)
    def execute(
        self,
        A: MemoryInterface["sram", FP8["K"]],
        W: Storage["register", FP8[2, "N", "K"]],  # MXU-owned registers outside the mesh. VMATPUSH_W fills the selected tile.
        C: MemoryInterface["sram", BF16["N"]],
        *,
        register: int,     # Activation MREG number.
        slot: int,         # Weight tile in W (0 or 1).
        accumulator: int,  # Bank in C (0 or 1).
        accumulate: bool,  # VMATMUL_ACC starts from C. VMATMUL starts from zero.
    ) -> MemoryInterface["sram", BF16["N"]]:
        """One tile. The selected schedule places these ordered MACs."""
        # Each weight slot holds N output columns, with K reduction terms per column.
        _, N, K = W.dtype.shape
        # The register selects both an activation bank and a tile-sized region within it.
        half, bank = divmod(register, A.banks)

        for m in temporal(C.depth, ii=1, overlap=True):
            # The issue interval spaces row launches while earlier rows cross the mesh.
            a_row = A.load(bank=bank, addr=half * C.depth + m, observe=self.activation_read)
            previous = C.load(bank=accumulator, addr=m, observe=self.accumulator_read) if accumulate else [BF16(0)] * N
            bottom = wires(N)
            # K PE rows run top to bottom and N columns run left to right. PE (k, n) selects from W[:, n, k].
            for k in spatial(K):
                # Two rows per stage gives row stages 0, 0, 1, 1, ... .
                row_stage = k // self.pe_rows_per_stage
                next_stage = (k + 1) // self.pe_rows_per_stage
                west_input = Register(shift=row_stage)  # FP8 activation and its one-bit slot, at the left edge.
                for n in spatial(N, observe=self.pe):
                    north_input = Register(shift=n)  # BF16 initial sum at the top edge.
                    east_output = Register(shift=1)  # FP8 activation and slot at this PE's output.
                    south_output = Register(shift=next_stage - row_stage)  # BF16 sum. Zero stages gives a wire.
                    row_output = Register(shift=N - 1 - n)  # Bottom edge, align column n for writeback.
                    with at(1 + row_stage + n):  # SRAM reply + vertical stages + horizontal hops.
                        # The west neighbor sends (activation, slot). The north neighbor sends its rounded sum.
                        a, pe_weight_slot = west(edge=(a_row[k], slot), pipeline=west_input)
                        partial_sum = north(edge=previous[n], pipeline=north_input)
                        # Two FP8 wires from the weight bank feed a mux inside this PE.
                        w = W[1, n, k].read() if pe_weight_slot else W[0, n, k].read()
                        rounded = mxu0_mac(a, w, partial_sum)
                        east((a, pe_weight_slot), pipeline=east_output)
                        south(rounded, pipeline=south_output, observe=self.partial_sum_link)
                        if k == K - 1:
                            bottom[n] = row_output.shift(rounded)
            self.write_result(C, accumulator, m, bottom, K)
        return C

    def write_result(self, C, accumulator, row, bottom, terms):
        # Commit all N output columns to one accumulator-bank row.
        C.store(bank=accumulator, addr=row, value=bottom, observe=self.writeback)


def rewrite_systolic_array(rule, **options):
    """Render a candidate from the default MXU0 schedule."""
    from lib.optimizations.rewrites import rewrite_row_mesh

    return rewrite_row_mesh(AtlasSystolicArray, rule, **options)
