"""Gemmini's weight-stationary array accepts explicit products or two hardware loops."""

from functools import cached_property

from merlin.contracts import controllers as ctrl
from merlin.contracts.architecture import (
    Compute,
    Execution,
    Interface,
    RowEvent,
    SystolicArchitecture,
    VectorUnit,
)
from merlin.contracts.controllers import ElementWidths, MatrixLayout, ProductLoop
from merlin.contracts.formulas import Symbols, all_of, negate, select
from merlin.contracts.hardware.families import SystolicArray
from merlin.contracts.programming import LinearRegion, MatrixCapability, signed_result

from .config import HOST, POOL_BITS, TARGET, GemminiConfig
from .isa import LOCAL, GemminiISA
from .nums import ACCUMULATOR_RANGE, LANES, MATRIX, OPERAND_RANGE, Accumulator, Element

WIDTH = ElementWidths(Element.bits, Accumulator.bits)
narrow_if = WIDTH.narrow_if
OFFSET_BITS = 32
v = Symbols()


class GemminiSoftware(SystolicArchitecture[GemminiConfig, GemminiISA]):
    name = TARGET
    unresolved = ("Bind the platform host-memory visibility event before claiming completed device execution.",)
    engine = "array"

    scratchpad_format = "operand", Element
    accumulator_format = "accumulator", Accumulator
    scratchpad_mapping = "contiguous_rows"
    dma_unordered = ("load", "store")
    whole_rows = True

    def compute(self) -> Compute:
        array = SystolicArray(tile=self.cfg.mesh_dim, arithmetic=MATRIX, stationary="rhs")
        scratchpad = self.memory["scratchpad"]
        accumulator = self.memory["accumulator"]
        rows = self.rows
        matmul = rows.mapping(
            "matmul", product=array, registers=self.isa.mesh,
            operand=scratchpad, accumulator=accumulator, accumulate="accumulate_destination",
            result=signed_result(Accumulator.bits), readout=rows.raw,
        )
        vector = VectorUnit.local(accumulator, *LANES)
        scaled = rows.scaled(matmul)
        narrow = {"control": scaled["scaled"]["control"]}
        return Compute(
            (matmul,), vector, regions=self.regions(matmul),
            readouts={name: scaled for name in (matmul.name, "accumulate", "weighted")}
            # One read writes the 32-bit value unchanged, or activates and scales it, then saturates to 8 bits.
            # No single read wraps a value or returns a rectified one that is wider than 8 bits.
            | {"weighted_wide": {"raw": scaled["raw"], "wrapped": narrow, "rectified": narrow}},
        )

    def execution(self) -> Execution:
        return Execution.reserved(
            rows=self.rows.transfer(flush="FLUSH", repeat="pixel_repeats"), ingress="rocc_ready_valid",
            load=RowEvent.WRITTEN, store=RowEvent.DISPATCHED, extensions=("zba", "zbb", "zbs"),
            visibility="Bind the final host memory write and its visibility to the software completion event.",
        )

    def interface(self) -> Interface:
        rows = self.rows
        dma = rows.dma(
            width=v.sw.mesh_dim, address_bits=v.config.DMA_ADDRESS_BITS,
            copy_fields=("shrink", "scale_bits"), broadcast_zero_stride=True, zero_is_period=True,
            window=ctrl.WindowCopies(partitions=2),
        )
        return ctrl.RowInterface(
            host=HOST, banks=self.cfg.memories(), dma=dma,
            products=rows.port(preload="preload"),
            local=LOCAL,
            controls=("FLUSH_CMD", "CLKGATE_EN", "COUNTER_OP"), moves=("STORE_SPAD_CMD",),
            controllers={"LOOP_WS": self.matrix(), "LOOP_CONV_WS": self.convolution()},
        )

    def regions(self, unit: MatrixCapability) -> dict[str, LinearRegion]:
        """A weight that no operand holds is the sum of several commands, so a wide row takes any accumulator value."""
        step = self.isa.step
        load, store = step("MVIN", destination_is_accumulator=0), step("MVOUT", source_is_accumulator=0)
        add = step("MVIN", destination_accumulate="accumulate_destination", destination_is_accumulator=1)
        read = step("MVOUT", source_is_accumulator=1)
        either = ("operand", "accumulator")
        return {
            "transfer": LinearRegion((("load", load), ("store", store))),
            "accumulate": LinearRegion((("load", add), ("readout", read)), either, "accumulator"),
            "weighted": LinearRegion(unit.steps, ("operand",), "accumulator", OPERAND_RANGE),
            "weighted_wide": LinearRegion((("load", load), *unit.steps[:-1], ("reload", add), ("readout", read)),
                                          either, "accumulator", ACCUMULATOR_RANGE, products=unit.name),
        }

    @cached_property
    def rows(self) -> ctrl.ScaledRows:
        return ctrl.ScaledRows(
            isa=self.isa, stages=ctrl.ProductStages.resident(self.isa, "PRELOAD"),
            config="CONFIG", execute="execute", unused="b",
            load=("MVIN", "load"), store=("MVOUT", "store"), destination_flag="destination_is_accumulator",
            source_flag="source_is_accumulator", full="source_read_full",
        )

    def matrix(self) -> ProductLoop:
        """Keep B in the array while A and D stream past it."""
        loop = self.isa.registers("LOOP_WS")
        bounds = loop.bounds
        grid = MatrixLayout(
            widths=WIDTH, tile=self.cfg.mesh_dim, offset_bits=OFFSET_BITS, burst_bytes=self.cfg.dma.max_bytes,
            bounds={"i": bounds.max_i, "j": bounds.max_j, "k": bounds.max_k},
            padding=(bounds.pad_i, bounds.pad_j, bounds.pad_k),
        )
        ab, dc = loop.operands, loop.result
        inputs, outputs = loop.operand_strides, loop.result_stride
        lhs  = grid.input("A", ab.a_address, inputs.a_stride, v.skip_load_a)
        rhs  = grid.input("B", ab.b_address, inputs.b_stride, v.skip_load_b)
        bias = grid.input("D", dc.d_address, outputs.d_stride, v.skip_load_d, narrow_when="shrink")
        out  = grid.output("C", dc.c_address, outputs.c_stride, v.skip_store)

        rows = self.rows
        MVIN, MVIN2, MVIN3 = rows.load_ports("MVIN", "MVIN2", "MVIN3")
        MVOUT = rows.store_pitch
        A = lhs.via(MVIN, transpose=v.transpose_a)
        B = rhs.via(MVIN2, transpose=v.transpose_b, trim=False)
        D = bias.via(MVIN3, spacing=narrow_if(v.low_d))
        C = out.via(MVOUT, full=v.full_c)

        product = C.write(A @ B + D)
        fits = product.fits(
            operand_rows=loop.rows_per_slot(self.cfg.scratchpad.rows),
            result_rows=loop.rows_per_slot(self.cfg.accumulator.rows),
        )
        return product.stationary(
            "rhs", rows.stages, source="LoopMatmul.scala", overwrites={"CONFIG_CMD": 1},
            bypass=v.residual_add, skip=v.skip_execute, local=v.scratchpad_only,
            enabled=(negate(all_of(v.transpose_a, v.transpose_b)), fits),
            requires=(v.activation <= 1,),
        )

    def convolution(self) -> ProductLoop:
        """Sweep the input image for each filter tile, then pool on the store path."""
        loop = self.isa.registers("LOOP_CONV_WS")
        image, tile, kernel = loop.image, loop.tile, loop.kernel
        layout, inputs, outputs = loop.strides, loop.inputs, loop.outputs

        source = ctrl.ImagePlane(
            inputs.input_address, shape=(image.input_rows, kernel.input_columns),
            channels=image.input_channels, pitch=layout.input_stride, batch_inner=v.transpose_input_3120,
        )
        weights = ctrl.FilterPlane(
            outputs.weight_address, side=tile.kernel_dim, pitch=layout.weight_stride,
            input_outer=v.transpose_weight_1203, swap=v.transpose_weight_0132, channelwise=v.depthwise,
        )
        destination = ctrl.ImagePlane(
            outputs.output_address, shape=(image.output_rows, image.output_columns),
            channels=image.output_channels, pitch=layout.output_stride, batch_inner=v.transpose_output_1203,
        )
        bias = ctrl.Bias(inputs.bias_address, skip=v.no_bias, element_bytes=WIDTH.full)

        sampling = ctrl.Sampling(
            stride=image.stride, dilation=layout.kernel_dilation, expand=v.input_dilated, decimate=v.downsample,
            vertical=(kernel.up_padding, kernel.down_padding), horizontal=(kernel.left_padding, kernel.right_padding),
        )
        window = ctrl.PoolWindow(
            stride=tile.pool_stride, size=tile.pool_size, field_bits=POOL_BITS,
            left=kernel.pool_left_padding, top=layout.pool_up_padding,
        )
        pool = ctrl.Pooling(
            bypass=v.no_pool, image=(image.pool_output_rows, tile.pool_output_columns), counter_bits=8, window=window,
        )
        stencil = ctrl.Stencil(
            inputs=source, weights=weights, bias=bias, outputs=destination,
            batch=image.batch, tile=ctrl.axis_fields(tile, "batches", "rows", "columns", "channels"),
            reduction=ctrl.axis_fields(kernel, "kernel_rows", "kernel_columns", "kernel_channels"),
            taps_per_issue=select(v.max_pixels_per_row == 0, 1, v.max_pixels_per_row),
            before_pool=(layout.output_rows, layout.output_columns), sampling=sampling, pool=pool,
            counter_bits=15, offset_bits=OFFSET_BITS,
        )

        # Stride two can drop alternate input pixels only on the unpadded 1x1 path.
        decimate = all_of(
            image.stride == 2, tile.kernel_dim == 1, v.no_pool,
            negate(v.input_dilated), negate(v.transpose_input_3120), *sampling.unpadded(),
        )
        layout_limits = (
            negate(all_of(v.transpose_weight_1203, v.transpose_weight_0132)),
            negate(all_of(v.transpose_input_3120, v.transpose_weight_0132)),
        )
        return stencil.stationary(
            source="LoopConv.scala", lanes=self.cfg.mesh_dim, store_pitch=self.rows.store_pitch,
            pool_when=negate(v.transpose_output_1203), decimate_when=decimate, layout_limits=layout_limits,
            overwrites={"CONFIG_CMD.load": 1, "CONFIG_CMD.execute": 1, "CONFIG_CMD.store": negate(v.no_pool)},
        )
