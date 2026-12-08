"""Gemmini RoCC instructions, register payloads and software-visible effects."""

from copy import deepcopy

from merlin.contracts.isa.encoding import validate_modes

from .isa_encoding import COMPUTE_ACCUMULATE, COMPUTE_PRELOADED, PRELOAD, XLEN, GemminiEncoding, payload


class GemminiISA:
    """RoCC commands in decode order for the advertised tile and memory sizes."""

    def __init__(self, *, tile_extent=16, scratchpad_rows=16384, accumulator_rows=1024):
        encoding = GemminiEncoding(tile_extent, scratchpad_rows, accumulator_rows)
        self._instructions = []

        self.config_and_tiles(encoding.config, encoding.tiles)
        self.matrix_loop(encoding.matrix)
        self.convolution_loop(encoding.ConvolutionLoop)
        self.control(encoding.Control)

    def add(self, mnemonic, funct, forms):
        self._instructions.append(GemminiEncoding.instruction(mnemonic, funct, forms, len(self._instructions)))

    def build(self):
        validate_modes(self._instructions)
        return deepcopy(self._instructions)

    def config_and_tiles(self, config, tiles):
        forms = (
            config.execute("Set dataflow, transpose, shifts and row strides."),
            config.load("Configure one of three move-in contexts."),
            config.store("Set store stride, scale and pooling window."),
            config.normalization("Set normalization constants.", availability="disabled",
                                 requirement="Normalization is unavailable in this ISA profile."),
        )
        self.add("CONFIG", 0, forms)
        for mnemonic, funct in {"MVIN2": 1, "MVIN": 2, "MVIN3": 14}.items():
            self.command(mnemonic, funct, tiles.move_in, "Load a host tile into local rows.", payload_name="move_in")
        self.command("MVOUT", 3, tiles.move_out, "Store local rows to host.")
        self.command("STORE_SPAD", 23, tiles.store_scratchpad, "Store to local scratchpad.", availability="disabled",
                requirement="STORE_SPAD is unavailable in this ISA profile.")
        self.command("COMPUTE_PRELOADED", COMPUTE_PRELOADED, tiles.compute, "Compute with newly loaded state.", payload_name="compute")
        self.command("COMPUTE_ACCUMULATE", COMPUTE_ACCUMULATE, tiles.compute, "Compute with resident state.")
        self.command("PRELOAD", PRELOAD, tiles.preload, "Set the stationary operand and result window.")

    def matrix_loop(self, encoding):
        self.command("LOOP_WS", 8, encoding.launch, "Launch a weight-stationary matrix or residual loop.")
        self.command("LOOP_WS_CONFIG_BOUNDS", 9, encoding.bounds, "Set matrix tile counts and padding.")
        self.register_pair_command("LOOP_WS_CONFIG_ADDRS_AB", 10, "a_address", "b_address")
        self.register_pair_command("LOOP_WS_CONFIG_ADDRS_DC", 11, "d_address", "c_address")
        self.register_pair_command("LOOP_WS_CONFIG_STRIDES_AB", 12, "a_stride", "b_stride")
        self.register_pair_command("LOOP_WS_CONFIG_STRIDES_DC", 13, "d_stride", "c_stride")
        self.command("LOOP_WS_CONFIG_SPAD_AB", 24, encoding.scratchpad_bounds, "Set local A start and exclusive B end.")
        self.command("LOOP_WS_CONFIG_SPAD_C", 25, {}, "Consume the selector.", availability="reserved",
                requirement="This selector has no payload or configuration update.")

    def convolution_loop(self, encoding):
        self.command("LOOP_CONV_WS", 15, encoding.launch, "Launch a weight-stationary convolution.")
        self.command("LOOP_CONV_WS_CONFIG_1", 16, encoding.tensor_shape, "Set tensor geometry.")
        self.command("LOOP_CONV_WS_CONFIG_2", 17, encoding.pool_bounds, "Set pooling geometry and loop bounds.")
        self.command("LOOP_CONV_WS_CONFIG_3", 18, encoding.kernel_bounds, "Set kernel bounds and input padding.")
        self.command("LOOP_CONV_WS_CONFIG_4", 19, encoding.tensor_strides, "Set bounds, dilation and tensor strides.")
        self.register_pair_command("LOOP_CONV_WS_CONFIG_5", 20, "weight_address", "output_address")
        self.register_pair_command("LOOP_CONV_WS_CONFIG_6", 21, "bias_address", "input_address")

    def control(self, encoding):
        self.command("FLUSH", 7, encoding.flush, "Invalidate frontend translations.")
        self.command("CLKGATE_EN", 22, encoding.clock_gate, "Set clock enable while idle.", availability="disabled",
                requirement="Clock control is unavailable in this ISA profile.")
        self.command("COUNTER_OP", 126, encoding.counter, "Read and update a selected counter.")

    def command(self, mnemonic, funct, layout, effect, *, payload_name=None, **profile):
        """Match the RoCC funct field and interpret rs1/rs2 using this register layout."""
        form = payload(payload_name or mnemonic.lower(), effect, registers=layout, **profile)
        self.add(mnemonic, funct, (form,))

    def register_pair_command(self, mnemonic, funct, rs1_field, rs2_field):
        layout = GemminiEncoding.host_register_pair(rs1_field, rs2_field)
        self.command(mnemonic, funct, layout, f"Set {rs1_field} and {rs2_field}.")


def catalog(**geometry):
    return GemminiISA(**geometry).build()


ISA = catalog()
