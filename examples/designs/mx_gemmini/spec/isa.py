"""MX-Gemmini RoCC instructions, with explicit mixed-precision extensions."""

from copy import deepcopy

from merlin.contracts.isa.encoding import validate_modes

from .isa_encoding import MxGemminiEncoding, payload


class MxGemminiISA:
    """Gemmini command families and MX extensions in the native catalog order."""

    def __init__(self, *, row_bits=14, opcode=0x7B):
        self.encoding = encoding = MxGemminiEncoding(row_bits, opcode)
        self._instructions = []

        self.config_and_tiles(encoding.Config, encoding.tiles)
        self.command("FLUSH", 7, encoding.Control.flush, "Flush translation state.")
        self.matrix_loop(encoding.MatrixLoop)
        self.convolution_loop(encoding.ConvolutionLoop)
        self.command("CLKGATE_EN", 22, encoding.Control.clock_gate, "Select clock gating.")
        self.scratchpad_commands(encoding.tiles)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(encoding.ScaleMemory)
        self.mixed_precision_loop(encoding.MixedPrecisionLoop, encoding.ScaleMemory)
        self.control(encoding.Control)
        self.vector_commands(encoding.vector)

    def add(self, mnemonic, funct, forms):
        self._instructions.append(self.encoding.instruction(mnemonic, funct, forms, len(self._instructions)))

    def build(self):
        validate_modes(self._instructions)
        return deepcopy(self._instructions)

    def config_and_tiles(self, config, tiles):
        forms = (
            config.execute("Configure the mesh dataflow, operand formats and strides."),
            config.load("Configure one load stream."),
            config.store("Configure output layout, pooling and scale."),
            config.normalization("Configure normalization statistics."),
        )
        self.add("CONFIG", 0, forms)
        for mnemonic, funct in (("MVIN2", 1), ("MVIN", 2), ("MVOUT", 3), ("MVIN3", 14)):
            layout = tiles.move_out if mnemonic == "MVOUT" else tiles.move_in
            self.command(mnemonic, funct, layout, "Transfer a tile using the configured load or store stream.")
        self.command("COMPUTE_PRELOADED", 4, tiles.compute, "Compute with newly preloaded operands.")
        self.command("COMPUTE_ACCUMULATE", 5, tiles.compute, "Compute with the resident operands.")
        self.command("PRELOAD", 6, tiles.preload, "Preload mesh operands and select output.")

    def matrix_loop(self, encoding):
        self.command("LOOP_WS", 8, encoding.launch, "Launch the configured weight-stationary loop.")
        self.command("LOOP_WS_CONFIG_BOUNDS", 9, encoding.bounds, "Set loop padding and tile counts.")
        self.register_pair_command("LOOP_WS_CONFIG_ADDRS_AB", 10, "a", "b", "Set operand base addresses.")
        self.register_pair_command("LOOP_WS_CONFIG_ADDRS_DC", 11, "d", "c", "Set bias and result addresses.")
        self.register_pair_command("LOOP_WS_CONFIG_STRIDES_AB", 12, "a_stride", "b_stride", "Set operand row pitches.")
        self.register_pair_command("LOOP_WS_CONFIG_STRIDES_DC", 13, "d_stride", "c_stride", "Set bias and result row pitches.")

    def convolution_loop(self, encoding):
        self.command("LOOP_CONV_WS", 15, encoding.launch, "Launch the configured convolution.")
        self.command("LOOP_CONV_WS_CONFIG_1", 16, encoding.tensor_shape, "Set input and output geometry.")
        self.command("LOOP_CONV_WS_CONFIG_2", 17, encoding.pool_bounds, "Set pooling, kernel and output tile extents.")
        self.command("LOOP_CONV_WS_CONFIG_3", 18, encoding.kernel_bounds, "Set kernel tile extents and padding.")
        self.command("LOOP_CONV_WS_CONFIG_4", 19, encoding.tensor_strides, "Set output bounds, kernel dilation and strides.")
        self.register_pair_command("LOOP_CONV_WS_CONFIG_5", 20, "weights", "output", "Set weights and output addresses.")
        self.register_pair_command("LOOP_CONV_WS_CONFIG_6", 21, "bias", "input", "Set bias and input addresses.")

    def scratchpad_commands(self, tiles):
        self.command("STORE_SPAD", 23, tiles.store_scratchpad, "Store to scratchpad.")
        self.register_pair_command("LOOP_WS_CONFIG_SPAD_AB", 24, "a", "b", "Set local operand addresses.")
        self.command("LOOP_WS_CONFIG_SPAD_C", 25, {}, "Consume the selector without updating the loop configuration.",
                     availability="reserved", requirement="The selected loop controller has no payload for this selector.")

    def scale_memory(self, encoding):
        self.command("CONFIG_SCALE_MEM", 26, encoding.configure, "Select scale windows, tile bounds and LUT granularity.")
        self.command("MX_LOAD_SCALES", 27, encoding.load_scales, "DMA scale rows into the selected scale window.")
        self.command("MX_READ_SMEM", 28, encoding.read_bf16, "Drain BF16 values to host memory.",
                     availability="disabled",
                     requirement="The selected RTL decodes no funct 28: GemminiISA.scala names it, but no controller "
                                 "compares against it and the reservation station accepts no such command.")
        self.command("MX_LOAD_LUT", 29, encoding.load_lut, "Load little-endian packed 16-entry codebooks.")
        self.command("MX_LUT_DISABLE", 30, {}, "Disable runtime LUT use.")

    def mixed_precision_loop(self, encoding, scales):
        self.register_pair_command("LOOP_WS_CONFIG_SCALES", 31, "a", "b", "Bind scale planes to the loop.")
        self.register_pair_command("LOOP_WS_CONFIG_SCALE_STRIDES", 32, "a_stride", "b_stride", "Bind scale byte pitches.")
        self.register_pair_command("LOOP_WS_CONFIG_LUTS", 35, "a", "b", "Bind activation and weight codebooks.")
        self.command("LOOP_WS_CONFIG_KMIX", 36, encoding.select_b, "Select alternate B and direct FP6 subformat.",
                     requirement="Mixed-K execution needs DIM >= 16, supported operand formats and at most 16 low-precision K blocks.")
        self.register_pair_command("LOOP_WS_CONFIG_KMASK", 37, "low64", "high64", "Select low precision per 32-element K block.")
        self.command("MX_SCALE_FMT", 38, scales.format, "Select scale codecs and signed exponent-base byte patterns.",
                     availability="disabled", requirement="The four decoder mesh profiles use fixed E8M0 scale decoding.")
        self.command("LOOP_WS_CONFIG_KMIX_A", 39, encoding.select_a, "Select alternate A using the primary row stride.",
                     requirement="Mixed-K execution needs DIM >= 16, loop-managed activation scales, no A transpose and no row padding.")

    def control(self, encoding):
        self.command("QUEUE_FREE", 125, {}, "Return free raw command queue entries in rd.")
        self.command("COUNTER_OP", 126, encoding.counter,
                     "Read the selected live or snapshotted counter in rd and apply requested updates.")

    def vector_commands(self, encoding):
        self.command("VPU_EXEC", 33, encoding.execute, "Operate on BF16 scratchpad rows.")
        self.command("SPAD_REQUANT", 34, encoding.requantize, "Convert BF16 rows to packed operands and block scales.")

    def command(self, mnemonic, funct, layout, effect, **profile):
        """Match a RoCC funct selector and describe its rs1/rs2 payload."""
        self.add(mnemonic, funct, (payload(mnemonic.lower(), effect, registers=layout, **profile),))

    def register_pair_command(self, mnemonic, funct, rs1_field, rs2_field, effect):
        layout = MxGemminiEncoding.host_register_pair(rs1_field, rs2_field)
        self.command(mnemonic, funct, layout, effect)


def catalog(row_bits=14, opcode=0x7B):
    return MxGemminiISA(row_bits=row_bits, opcode=opcode).build()


ISA = catalog()
