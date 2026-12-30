"""Gemmini's weight-stationary array accepts explicit products or two hardware loops."""

from merlin.contracts.architecture import Architecture, Compute, Execution, Interface, RowEvent, Storage, Transfers, VectorUnit
from merlin.contracts.controllers import (
    axis_fields, Bias, ElementWidths, FilterPlane, ImagePlane, Panel, Pooling, PoolWindow,
    ProductLoop, ProductStages, RowInterface, Sampling, ScaledRows, Stencil, TiledProduct, WindowCopies,
)
from merlin.contracts.dataflow import Dataflow, dataflow
from merlin.contracts.formulas import Symbols, all_of, negate, select
from merlin.contracts.hardware.families import Matrix
from merlin.contracts.hardware.read_packets import GreedyReads
from merlin.contracts.programming import Memory, Mover, signed_result

from .config import HOST, POOL_BITS, TARGET, GemminiConfig
from .isa import LOCAL, GemminiISA
from .nums import ACCUMULATOR_BITS, LANES, MATRIX, OPERAND_BITS


STAGES = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")
WIDTH = ElementWidths(OPERAND_BITS, ACCUMULATOR_BITS)
OFFSET_BITS = 32
v = Symbols()


class GemminiSoftware(Architecture[GemminiConfig, GemminiISA]):
    name = TARGET
    unresolved = ("Bind the platform host-memory visibility event before claiming completed device execution.",)

    def storage(self) -> Storage:
        cfg = self.cfg
        spad = Memory.view("scratchpad", cfg.scratchpad, format="operand", bits=OPERAND_BITS,
                           bank_mapping="contiguous_rows")
        sums = Memory.view("accumulator", cfg.accumulator, format="accumulator", bits=ACCUMULATOR_BITS)
        return Storage((spad, sums))

    def compute(self) -> Compute:
        array, dim = self.array(), self.cfg.mesh_dim
        spad, sums = self.memory.memories
        unit = array.mapping(
            "matmul", tile=(dim,) * 3, registers=self.isa.mesh, operand=spad, accumulator=sums,
            equation=MATRIX, result=signed_result(ACCUMULATOR_BITS), accumulate="accumulate_destination",
            readout=array.raw,
        )
        return Compute((unit,), VectorUnit.local(sums, *LANES), readouts={unit.name: array.scaled(unit)})

    def dataflow(self) -> Dataflow:
        return dataflow(Matrix("systolic", stationary="rhs").engine("array", *self.engines.matrix))

    def transfers(self) -> Transfers:
        width = max(mem.row_bytes for mem in self.memory.memories)
        bus = self.cfg.dma
        dma = Mover.symmetric("dma", bus, minimum_bytes=width, unordered=("load", "store"),
                              read_packets=GreedyReads.from_dma(bus))
        return Transfers((dma,))

    def execution(self) -> Execution:
        return Execution.reserved(
            rows=self.array().transfer(flush="FLUSH", repeat="pixel_repeats"), ingress="rocc_ready_valid",
            load=RowEvent.WRITTEN, store=RowEvent.DISPATCHED, extensions=("zba", "zbb", "zbs"),
            visibility="Bind the final host memory write and its visibility to the software completion event.",
        )

    def interface(self) -> Interface:
        array = self.array()
        dma = array.dma(width=v.sw.mesh_dim, address_bits=v.config.DMA_ADDRESS_BITS,
                        copy_fields=("shrink", "scale_bits"), broadcast_zero_stride=True, zero_is_period=True,
                        window=WindowCopies(partitions=2))
        return RowInterface(
            host=HOST, banks=self.cfg.memories(), dma=dma,
            products=array.port(preload="preload"),
            local=LOCAL,
            controls=("FLUSH_CMD", "CLKGATE_EN", "COUNTER_OP"), moves=("STORE_SPAD_CMD",),
            controllers={"LOOP_WS": self.matrix(), "LOOP_CONV_WS": self.convolution()},
        )

    def array(self) -> ScaledRows:
        return ScaledRows(
            isa=self.isa, stages=STAGES, config="CONFIG", execute="execute", unused="b",
            load=("MVIN", "load"), store=("MVOUT", "store"), destination_flag="destination_is_accumulator",
            source_flag="source_is_accumulator", full="source_read_full",
        )

    def matrix(self) -> ProductLoop:
        loop = self.isa.registers("LOOP_WS")
        bounds, ab, dc = loop.bounds, loop.operands, loop.results
        inputs, outputs = loop.input_strides, loop.output_strides
        array = self.array()
        seed = array.load_settings("MVIN3")
        product = TiledProduct(
            tile=self.cfg.mesh_dim, offset_bits=OFFSET_BITS, burst_bytes=self.cfg.dma.max_bytes,
            bounds={"i": bounds.max_i, "j": bounds.max_j, "k": bounds.max_k},
            padding=(bounds.pad_i, bounds.pad_j, bounds.pad_k),
            lhs=Panel("A", ab.a_address, inputs.a_stride, array.load_pitch("MVIN"), v.skip_load_a,
                      WIDTH.narrow, transpose=v.transpose_a),
            # LoopMatmulLdB fetches complete row groups even on a padded reduction.
            rhs=Panel("B", ab.b_address, inputs.b_stride, array.load_pitch("MVIN2"), v.skip_load_b,
                      WIDTH.narrow, transpose=v.transpose_b, trim=False),
            seed=Panel("D", dc.d_address, outputs.d_stride, seed.host_stride_bytes, v.skip_load_d,
                       WIDTH.narrow_if(seed.shrink), spacing=WIDTH.narrow_if(v.low_d)),
            result=Panel("C", dc.c_address, outputs.c_stride, array.store_pitch, v.skip_store, WIDTH.full_if(v.full_c)),
        )
        return product.stationary(
            "rhs", STAGES, source="LoopMatmul.scala", overwrites={"CONFIG_CMD": 1},
            bypass=v.residual_add, skip=v.skip_execute, local=v.scratchpad_only,
            enabled=(negate(all_of(v.transpose_a, v.transpose_b)), product.fits(
                operand_rows=loop.rows_per_slot(self.cfg.scratchpad.rows),
                result_rows=loop.rows_per_slot(self.cfg.accumulator.rows),
            )),
            requires=(v.activation <= 1,),
        )

    def convolution(self) -> ProductLoop:
        loop = self.isa.registers("LOOP_CONV_WS")
        image, tile, kernel = loop.image, loop.tile, loop.kernel
        layout, out, inp = loop.strides, loop.outputs, loop.inputs
        sampling = Sampling(
            stride=image.stride, dilation=layout.kernel_dilation, expand=v.input_dilated, decimate=v.downsample,
            vertical=(kernel.up_padding, kernel.down_padding), horizontal=(kernel.left_padding, kernel.right_padding),
        )
        pool = Pooling(
            bypass=v.no_pool, image=(image.pool_output_rows, tile.pool_output_columns), counter_bits=8,
            window=PoolWindow(stride=tile.pool_stride, size=tile.pool_size, field_bits=POOL_BITS,
                              left=kernel.pool_left_padding, top=layout.pool_up_padding),
        )
        stencil = Stencil(
            batch=image.batch, tile=axis_fields(tile, "batches", "rows", "columns", "channels"),
            reduction=axis_fields(kernel, "kernel_rows", "kernel_columns", "kernel_channels"),
            taps_per_issue=select(v.max_pixels_per_row == 0, 1, v.max_pixels_per_row),
            before_pool=(layout.output_rows, layout.output_columns), sampling=sampling, pool=pool,
            inputs=ImagePlane(inp.input_address, (image.input_rows, kernel.input_columns),
                              image.input_channels, layout.input_stride, v.transpose_input_3120),
            weights=FilterPlane(out.weight_address, tile.kernel_dim, layout.weight_stride,
                                v.transpose_weight_1203, v.transpose_weight_0132, channelwise=v.depthwise),
            outputs=ImagePlane(out.output_address, (image.output_rows, image.output_columns),
                               image.output_channels, layout.output_stride, v.transpose_output_1203),
            bias=Bias(inp.bias_address, v.no_bias, WIDTH.full), counter_bits=15, offset_bits=OFFSET_BITS,
        )
        return stencil.stationary(
            source="LoopConv.scala", lanes=self.cfg.mesh_dim, store_pitch=self.array().store_pitch,
            pool_when=negate(v.transpose_output_1203),
            decimate_when=all_of(image.stride == 2, tile.kernel_dim == 1, v.no_pool, negate(v.input_dilated),
                                 negate(v.transpose_input_3120), *sampling.unpadded()),
            layout_limits=(negate(all_of(v.transpose_weight_1203, v.transpose_weight_0132)),
                           negate(all_of(v.transpose_input_3120, v.transpose_weight_0132))),
            overwrites={"CONFIG_CMD.load": 1, "CONFIG_CMD.execute": 1, "CONFIG_CMD.store": negate(v.no_pool)},
        )
