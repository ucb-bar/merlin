"""Bind matrix products, DMA, readout and completion to Gemmini instructions."""

from merlin.contracts.architecture import Architecture, Compute, Execution, Interface, Storage, Transfers, VectorUnit
from merlin.contracts.formulas import Symbols, all_of, negate
from merlin.contracts.isa.contraction import ElementWidths, Panel, TiledProduct
from merlin.contracts.isa.rocc_binding import settings
from merlin.contracts.isa.row_interface import BankedDMA, LocalAddress, RowInterface
from merlin.contracts.isa.row_products import PreloadedRows
from merlin.contracts.isa.spatial import PoolWindow
from merlin.contracts.isa.stencil import Bias, FilterPlane, ImagePlane, Pooling, Sampling, Stencil
from merlin.contracts.isa.traversal import ProductLoop, ProductStages
from merlin.contracts.programming import Memory, Mover, reservation_station, signed_result

from .config import HOST, POOL_BITS, TARGET, GemminiConfig
from .isa import WEIGHTS_STAY, GemminiISA
from .nums import ACCUMULATOR_BITS, LANES, MATRIX, OPERAND_BITS


# The reservation station accepts primitive commands or work issued by a sequencer.
STAGES = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")
v = Symbols()
WIDTH = ElementWidths(OPERAND_BITS, ACCUMULATOR_BITS)
OFFSET_BITS = 32


class GemminiSoftware(Architecture[GemminiConfig, GemminiISA]):
    name = TARGET
    unresolved = ("Bind the platform host-memory visibility event before claiming completed device execution.",)

    def storage(self) -> Storage:
        cfg = self.cfg
        return Storage((
            Memory.view("scratchpad", cfg.scratchpad, format="operand", bits=OPERAND_BITS,
                        bank_mapping="contiguous_rows"),
            Memory.view("accumulator", cfg.accumulator, format="accumulator", bits=ACCUMULATOR_BITS),
        ))

    def transfers(self) -> Transfers:
        width = max(mem.row_bytes for mem in self.memory.memories)
        return Transfers((Mover.symmetric("dma", self.cfg.dma, minimum_bytes=width, unordered=("load", "store")),))

    def array(self) -> PreloadedRows:
        return PreloadedRows(
            isa=self.isa, stages=STAGES, config="CONFIG", execute="execute",
            unused="b", destination_flag="destination_is_accumulator",
        )

    def compute(self) -> Compute:
        isa, dim = self.isa, self.cfg.mesh_dim
        scratchpad, accumulator = self.memory.memories
        unit = self.array().mapping(
            "matmul", tile=(dim,) * 3, registers=isa.mesh, operand=scratchpad, accumulator=accumulator,
            equation=MATRIX, result=signed_result(ACCUMULATOR_BITS), accumulate="accumulate_destination",
            readout=isa.step("MVOUT", source_is_accumulator=1, source_read_full=1),
        )
        exits = unit.scaled_readout(
            full="source_read_full", bias=isa.step("MVIN", destination_is_accumulator=1),
            setting=isa.step("CONFIG", "store", activation=1, accumulator_scale_bits="scale"),
            scale="accumulator_scale_bits", relu="activation", columns=dim,
        )
        return Compute((unit,), VectorUnit.local(accumulator, *LANES), readouts={unit.name: exits})

    def execution(self) -> Execution:
        rows = self.array().rows(
            flush="FLUSH", load="load", store="store", host_pitch="host_stride_bytes",
            gain="accumulator_scale_bits", repeat="pixel_repeats",
        )
        protocol = reservation_station(
            rows=rows, ingress="rocc_ready_valid", load_ready="local rows written",
            store_ready="local rows dispatched",
            host_visibility="Bind the final host memory write and its visibility to the software completion event.",
        )
        return Execution(protocol, extensions=("zba", "zbb", "zbs"))

    def interface(self) -> Interface:
        isa = self.isa
        dma = BankedDMA(
            config=isa["CONFIG"], load=isa["MVIN"], load_mode="load", store_mode="store",
            selector="destination_is_accumulator", copy_fields=("shrink", "scale_bits"),
            width=v.sw.mesh_dim, address_bits=v.config.DMA_ADDRESS_BITS,
            broadcast_zero_stride=True, zero_is_period=True,
        )
        products = self.array().port(
            preload="preload", mode=("dataflow", WEIGHTS_STAY), require_clear=("transpose_a", "strides_only"),
        )
        return RowInterface(
            host=HOST, banks=self.cfg.memories(), dma=dma, products=products,
            local=LocalAddress(row="_row", select="_is_accumulator", garbage="_garbage"),
            controls=("FLUSH_CMD", "CLKGATE_EN", "COUNTER_OP"), moves=("STORE_SPAD_CMD",),
            controllers={"LOOP_WS": self.matrix(), "LOOP_CONV_WS": self.convolution()},
        )

    def matrix(self) -> ProductLoop:
        """A, B and the seed sample different load contexts. C uses the store context."""
        bounds, ab, dc, inputs, outputs, _ = settings(self.isa, "LOOP_WS")
        load, store = v.CONFIG_CMD.load, v.CONFIG_CMD.store
        product = TiledProduct(
            tile=self.cfg.mesh_dim, offset_bits=OFFSET_BITS,
            bounds=dict(i=bounds.max_i, j=bounds.max_j, k=bounds.max_k),
            padding=(bounds.pad_i, bounds.pad_j, bounds.pad_k),
            lhs=Panel("A", ab.a_address, inputs.a_stride, load.state0.host_stride_bytes, v.skip_load_a, WIDTH.narrow),
            rhs=Panel("B", ab.b_address, inputs.b_stride, load.state1.host_stride_bytes, v.skip_load_b, WIDTH.narrow),
            seed=Panel("D", dc.d_address, outputs.d_stride, load.state2.host_stride_bytes, v.skip_load_d, WIDTH.narrow_if(v.low_d)),
            result=Panel("C", dc.c_address, outputs.c_stride, store.host_stride_bytes, v.skip_store, WIDTH.full_if(v.full_c)),
        )
        return product.stationary(
            "rhs", STAGES, source="LoopMatmul.scala", overwrites={"CONFIG_CMD": 1},
            bypass=v.residual_add, skip=v.skip_execute, local=v.scratchpad_only,
            transposed=(v.transpose_a, v.transpose_b), requires=(v.activation <= 1,),
        )

    def convolution(self) -> ProductLoop:
        """The filter slides over the unpooled image. Pooling changes the store geometry."""
        image, tile, kernel, layout, out, inp = settings(self.isa, "LOOP_CONV_WS")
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
            batch=image.batch, tile=dict(batches=tile.batches, rows=tile.rows, columns=tile.columns, channels=tile.channels),
            reduction=dict(kernel_rows=kernel.kernel_rows, kernel_columns=kernel.kernel_columns,
                           kernel_channels=kernel.kernel_channels),
            before_pool=(layout.output_rows, layout.output_columns), sampling=sampling, pool=pool,
            inputs=ImagePlane(inp.input_address, (image.input_rows, kernel.input_columns),
                              image.input_channels, layout.input_stride, v.transpose_input_3120),
            weights=FilterPlane(out.weight_address, tile.kernel_dim, layout.weight_stride,
                                v.transpose_weight_1203, v.transpose_weight_0132),
            outputs=ImagePlane(out.output_address, (image.output_rows, image.output_columns),
                               image.output_channels, layout.output_stride, v.transpose_output_1203),
            bias=Bias(inp.bias_address, v.no_bias, WIDTH.full), counter_bits=15, offset_bits=OFFSET_BITS,
        )
        return stencil.stationary(
            STAGES, source="LoopConv.scala", lanes=self.cfg.mesh_dim, store_pitch=v.CONFIG_CMD.store.host_stride_bytes,
            unpacked=v.max_pixels_per_row <= 1, dense=negate(v.depthwise), pool_when=negate(v.transpose_output_1203),
            decimate_when=all_of(image.stride == 2, tile.kernel_dim == 1, v.no_pool, negate(v.input_dilated),
                                 negate(v.transpose_input_3120), *sampling.unpadded()),
            layout_limits=(negate(all_of(v.transpose_weight_1203, v.transpose_weight_0132)),
                           negate(all_of(v.transpose_input_3120, v.transpose_weight_0132))),
            overwrites={"CONFIG_CMD.load": 1, "CONFIG_CMD.execute": 1, "CONFIG_CMD.store": negate(v.no_pool)},
        )
