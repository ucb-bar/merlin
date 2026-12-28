"""Bind matrix products, DMA, readout and completion to Gemmini instructions."""

from merlin.contracts.formulas import (
    Formula, Symbols, all_of, any_of, ceil_div, implies, negate, positive_counts, select, within,
)
from merlin.contracts.isa.effects import footprint
from merlin.contracts.isa.equations import Bytes, walk
from merlin.contracts.isa.spatial import FilterTile, PoolWindow, SpatialTile, WindowAxis
from merlin.contracts.isa.rocc_binding import Fields, RoCCBinding
from merlin.contracts.isa.row_effects import banked_rows
from merlin.contracts.isa.traversal import ProductLoop, ProductStages, TileGrid
from merlin.contracts.iteration import MATMUL
from merlin.contracts.programming import (
    PRODUCT_INDEXING, MatrixCapability, MatrixOperands, Memory, Mover, RegisterFile, RowTransfer, Software, SoftwareTarget,
    reservation_station, signed_result,
)
from merlin.contracts.views import Record

from .config import CONFIG, HOST, POOL_BITS, TARGET, GemminiConfig
from .isa import WEIGHTS_STAY, GemminiISA
from .isa_encoding import GemminiEncoding
from .nums import ACCUMULATOR_BITS, OPERAND_BITS


class GemminiSoftware(Software[GemminiConfig, GemminiISA]):
    def target(self) -> SoftwareTarget:
        """One weight-stationary array and one DMA engine sharing the local memories."""
        cfg, isa = self.cfg, self.isa
        dim = cfg.mesh_dim
        scratchpad = Memory.view("scratchpad", cfg.scratchpad, format="operand", bits=OPERAND_BITS,
                                  bank_mapping="contiguous_rows")
        accumulator = Memory.view("accumulator", cfg.accumulator, format="accumulator", bits=ACCUMULATOR_BITS)
        dma = Mover.symmetric("dma", cfg.dma, minimum_bytes=max(scratchpad.row_bytes, accumulator.row_bytes),
                              unordered=("load", "store"))

        # PRELOAD supplies the weights, so the product's second operand is the unused-address sentinel.
        preload = isa.step("PRELOAD", destination_accumulate="accumulate_destination", destination_is_accumulator=1)
        product = isa.step("COMPUTE_PRELOADED", b_row=cfg.scratchpad.rows - 1, b_garbage=1, b_read_full=1,
                           b_accumulate=1, b_is_accumulator=1)
        unit = MatrixCapability(
            "matmul", (dim,) * 3, MatrixOperands(scratchpad, RegisterFile("mesh", isa.mesh), accumulator),
            "raw_i8", signed_result(ACCUMULATOR_BITS), retained=("rhs",), indexing=PRODUCT_INDEXING,
            load_weights=preload, first_product=product, next_product=product,
            readout=isa.step("MVOUT", source_is_accumulator=1, source_read_full=1),
        )
        exits = unit.scaled_readout(
            full="source_read_full", bias=isa.step("MVIN", destination_is_accumulator=1),
            setting=isa.step("CONFIG", "store", activation=1, accumulator_scale_bits="scale"),
            scale="accumulator_scale_bits", relu="activation", columns=dim,
        )
        lanes = ("byte_sum", "byte_pool")
        return SoftwareTarget(
            TARGET, isa, memories=(scratchpad, accumulator), movers=(dma,), programming=self.programming(),
            dot=(unit,), readouts={unit.name: exits}, extensions=("zba", "zbb", "zbs"),
            lanes={op: dict(semantics=op, storage=accumulator.name) for op in lanes},
            unresolved=("Bind the platform host-memory visibility event before claiming completed device execution.",),
        )

    def traffic(self) -> Record:
        return bind_traffic(self.target(), self.cfg)

    def programming(self) -> Record:
        """A store retires at dispatch. Host visibility requires a separate synchronization rule."""
        load = self.isa.step("CONFIG", "load")
        execute = self.isa.step("CONFIG", "execute")
        store = self.isa.step("CONFIG", "store")
        rows = RowTransfer(
            flush=self.isa["FLUSH"].name,
            host_pitch=load.field("host_stride_bytes", store),
            input_pitch=execute.field("a_stride"),
            output_pitch=execute.field("c_stride"),
            gain=execute.field("accumulator_scale_bits", store),
            repeat=load.field("pixel_repeats"),
            unused_operand="b",
        )
        return reservation_station(
            rows=rows,
            ingress="rocc_ready_valid",
            load_ready="local rows written",
            store_ready="local rows dispatched",
            host_visibility="Bind the final host memory write and its visibility to the software completion event.",
        )


# The reservation station accepts primitive commands or work issued by a sequencer.
STAGES = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")
v = Symbols()
OFFSET_LIMIT = 1 << 32


def bind_traffic(software: SoftwareTarget, cfg: GemminiConfig = CONFIG) -> Record:
    isa = software.isa
    if not isinstance(isa, GemminiISA):
        raise TypeError("expected the configured instruction catalog")
    port = HOST.connect(GemminiEncoding.rocc)
    port.local_addresses(cfg.memories(), row="_row", select="_is_accumulator", garbage="_garbage")
    port.roles(control=("FLUSH_CMD", "CLKGATE_EN", "COUNTER_OP"), move=("STORE_SPAD_CMD",))
    bind_products(port, software.programming["row_transfer"])
    banked_rows(
        port, software, config="CONFIG", config_command="CONFIG_CMD", load="MVIN", store="STORE_CMD",
        load_mode="load", store_mode="store", selector="destination_is_accumulator",
        width=v.sw.mesh_dim, address_bits=v.config.DMA_ADDRESS_BITS, copy_fields=("shrink", "scale_bits"),
        broadcast_zero_stride=True, zero_is_period=True,
    )
    return port.products(isa.controllers, STAGES, LOOP_WS=matrix(cfg), LOOP_CONV_WS=convolution(cfg))


def bind_products(binding: RoCCBinding, rows: Record) -> None:
    """Only unit-stride weight-stationary products have checked row effects."""
    execute = Fields(GemminiEncoding.Config.execute, scope="CONFIG_CMD.execute")
    preload = GemminiEncoding.Tiles.PRELOAD
    dest = Fields(preload, operand="destination")
    prior = Fields(preload, scope="PRELOAD_CMD", operand="destination")
    ws = execute.dataflow == WEIGHTS_STAY
    unit = getattr(execute, rows["output_pitch"]) == 1

    binding.command("PRELOAD_CMD", reads=("preload",), requires=all_of(ws, unit, dest.is_accumulator))
    product = all_of(ws, negate(execute.transpose_a), negate(execute.strides_only), unit, prior.is_accumulator)
    binding.operation("matmul", extra_reads=(rows["unused_operand"],), requires=product)


def matrix(cfg: GemminiConfig) -> ProductLoop:
    """LoopMatmul groups contiguous column tiles and uses each load port's live pitch inside a tile."""
    tile = cfg.mesh_dim
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    ab, dc = v.LOOP_WS_CONFIG_ADDRS_AB, v.LOOP_WS_CONFIG_ADDRS_DC
    strides, out = v.LOOP_WS_CONFIG_STRIDES_AB, v.LOOP_WS_CONFIG_STRIDES_DC
    load = v.CONFIG_CMD.load
    padding = bounds.pad_i, bounds.pad_j, bounds.pad_k
    valid = all_of(negate(v.transpose_a), negate(v.transpose_b), negate(v.residual_add),
                   negate(v.scratchpad_only), negate(v.skip_execute), v.activation <= 1,
                   *(n > 0 for n in (v.i, v.j, v.k)),
                   *(n < tile for n in padding))

    tiles = MATMUL.bind(v.i, v.j, v.k)
    grid = TileGrid(tiles, padding, Formula.constant(tile), OFFSET_LIMIT)
    a = grid.optional("lhs", "A", ab.a_address, skip=v.skip_load_a, stride=strides.a_stride,
                      pitch=Bytes(load.state0.host_stride_bytes), element=Bytes(1))
    b = grid.optional("rhs", "B", ab.b_address, skip=v.skip_load_b, stride=strides.b_stride,
                      pitch=Bytes(load.state1.host_stride_bytes), element=Bytes(1))
    seed = grid.optional("out", "D", dc.d_address, skip=v.skip_load_d, stride=out.d_stride,
                         pitch=Bytes(load.state2.host_stride_bytes), element=Bytes(4 - 3 * v.low_d))
    result = grid.optional("out", "C", dc.c_address, skip=v.skip_store, stride=out.c_stride,
                           pitch=Bytes(v.CONFIG_CMD.store.host_stride_bytes), element=Bytes(1 + 3 * v.full_c))
    return ProductLoop(
        source="LoopMatmul.scala",
        dimensions=dict(i=bounds.max_i, j=bounds.max_j, k=bounds.max_k),
        counts=STAGES.stationary(tiles, "rhs"),
        when=all_of(negate(v.residual_add), negate(v.skip_execute), negate(v.scratchpad_only)),
        overwrites={"CONFIG_CMD": 1},
        reads=footprint(*a.regions(), *b.regions(), *seed.regions(), requires=valid),
        writes=footprint(*result.regions(), requires=valid),
    )


# Each register group describes one part of the convolution window.
image, window, kernel = v.LOOP_CONV_WS_CONFIG_1, v.LOOP_CONV_WS_CONFIG_2, v.LOOP_CONV_WS_CONFIG_3
layout, out, inp = v.LOOP_CONV_WS_CONFIG_4, v.LOOP_CONV_WS_CONFIG_5, v.LOOP_CONV_WS_CONFIG_6


def convolution(cfg: GemminiConfig) -> ProductLoop:
    """Mesh reuse depends on the number of positions sharing a weight block."""
    dim = cfg.mesh_dim
    channel_tiles = ceil_div(v.channels, dim) * ceil_div(v.kernel_channels, dim)
    h = select(v.no_pool, v.rows, layout.output_rows)
    w = select(v.no_pool, v.columns, layout.output_columns)
    positions = select(v.transpose_input_3120, ceil_div(v.batches, dim) * h * w, v.batches * h * ceil_div(w, dim))
    vertical = WindowAxis(h, v.kernel_rows, kernel.up_padding, kernel.down_padding)
    horizontal = WindowAxis(w, v.kernel_columns, kernel.left_padding, kernel.right_padding)
    blocks = channel_tiles * vertical.active_taps(v.input_dilated) * horizontal.active_taps(v.input_dilated)

    # Count expanded inputs only when every active filter tap has the same reuse.
    uniform = all_of(negate(v.downsample), negate(v.transpose_input_3120),
                     image.stride == 1, layout.kernel_dilation == 1,
                     vertical.equal_parity_groups(), horizontal.equal_parity_groups(dim), blocks > 0)
    positions = select(v.input_dilated, v.batches * ceil_div(h, 2) * ceil_div(w, 2 * dim), positions)
    reads, writes = convolution_dma()
    return ProductLoop(
        source="LoopConv.scala",
        dimensions=dict(batches=window.batches, rows=window.rows, columns=window.columns, channels=window.channels,
                        kernel_rows=kernel.kernel_rows, kernel_columns=kernel.kernel_columns,
                        kernel_channels=kernel.kernel_channels),
        counts=STAGES.uniform(blocks, positions),
        when=all_of(v.max_pixels_per_row <= 1, h > 0, w > 0, any_of(negate(v.input_dilated), uniform),
                    negate(v.depthwise)),
        overwrites={"CONFIG_CMD.load": 1, "CONFIG_CMD.execute": 1, "CONFIG_CMD.store": negate(v.no_pool)},
        reads=reads, writes=writes,
    )


def convolution_dma() -> tuple[Record, Record]:
    """Pooling changes the output plane. The input spans the unpooled window."""
    oh, ow = layout.output_rows, layout.output_columns
    vertical = WindowAxis(oh, v.kernel_rows, kernel.up_padding, kernel.down_padding)
    horizontal = WindowAxis(ow, v.kernel_columns, kernel.left_padding, kernel.right_padding)
    h = vertical.span(image.stride, layout.kernel_dilation)
    w = horizontal.span(image.stride, layout.kernel_dilation)
    factor = 1 + v.input_dilated + v.downsample
    height = vertical.samples(image.stride, layout.kernel_dilation, factor)
    width = horizontal.samples(image.stride, layout.kernel_dilation, factor)

    pool = PoolWindow(stride=window.pool_stride, size=window.pool_size, field_bits=POOL_BITS,
                      left=kernel.pool_left_padding, top=layout.pool_up_padding)
    pooled = image.pool_output_rows, window.pool_output_columns
    pooling = all_of(negate(v.transpose_output_1203), *pool.limits(
        rows=v.rows, columns=v.columns, image=pooled, counter_bits=8,
        counters=(oh, ow, v.rows, v.columns, window.pool_output_columns),
    ))
    downsampling = all_of(
        image.stride == 2, window.kernel_dim == 1, v.no_pool, negate(v.input_dilated),
        negate(v.transpose_input_3120), kernel.up_padding + kernel.down_padding == 0,
        kernel.left_padding + kernel.right_padding == 0,
    )
    batch_inner, output_batch_inner = v.transpose_input_3120, v.transpose_output_1203
    channel_outer, swap = v.transpose_weight_1203, v.transpose_weight_0132
    cin, cout = image.input_channels, image.output_channels
    valid = all_of(
        v.max_pixels_per_row <= 1, negate(v.depthwise), image.stride > 0, layout.kernel_dilation > 0,
        select(v.no_pool, all_of(oh == v.rows, ow == v.columns), pooling),
        negate(all_of(channel_outer, swap)), negate(all_of(batch_inner, swap)),
        implies(batch_inner, v.batches == image.batch), implies(v.downsample, downsampling),
        implies(v.input_dilated, image.stride == 1),
        *within((height, width, v.batches), (image.input_rows, kernel.input_columns, image.batch)),
        *within((oh, ow), (image.output_rows, image.output_columns)),
        *within((v.kernel_rows, v.kernel_columns), (window.kernel_dim, window.kernel_dim)),
        *within((v.kernel_channels, v.channels), (cin, cout)),
        v.kernel_channels <= layout.input_stride, v.channels <= layout.weight_stride,
        v.channels <= layout.output_stride,
        *positive_counts(15, height, width, h, w, oh, ow, v.batches, v.channels,
                         v.kernel_channels, v.kernel_rows, v.kernel_columns, v.rows, v.columns),
    )

    inputs = SpatialTile(v.batches, height, width, v.kernel_channels)
    filters = FilterTile(v.kernel_rows, v.kernel_columns, v.kernel_channels, v.channels)
    outputs = SpatialTile(v.batches, v.rows, v.columns, v.channels)
    activation = inputs.activation(
        "input", inp.input_address, image=(image.input_rows, kernel.input_columns), pitch=layout.input_stride,
        batch_inner=batch_inner, batch_pitch=image.batch, step=1 + v.downsample, limit=OFFSET_LIMIT,
    )
    weights = filters.read(
        "weights", out.weight_address, side=window.kernel_dim, channels=(cin, cout), pitch=layout.weight_stride,
        input_outer=channel_outer, swap=swap, limit=OFFSET_LIMIT,
    )
    bias = walk("bias", inp.bias_address, width=Bytes(v.channels * (ACCUMULATOR_BITS // 8)),
                when=all_of(negate(v.no_bias), inp.bias_address != 0))

    pitch = select(output_batch_inner, image.batch * cout, layout.output_stride)
    result = outputs.result(
        "output", out.output_address, pitch=pitch, batch_inner=output_batch_inner, batch_pitch=cout,
        image=(select(v.no_pool, image.output_rows, pooled[0]), select(v.no_pool, image.output_columns, pooled[1])),
        requires=any_of(negate(v.no_pool), v.CONFIG_CMD.store.host_stride_bytes == pitch), limit=OFFSET_LIMIT,
    )
    return footprint(activation, weights, bias, requires=valid), footprint(result, requires=valid)


# Controller mnemonics used in the equations, paired with the ISA declarations.
COMMAND_ALIASES = dict(
    FLUSH_CMD="FLUSH", STORE_SPAD_CMD="STORE_SPAD", LOAD_CMD="MVIN", LOAD2_CMD="MVIN2", LOAD3_CMD="MVIN3",
    CONFIG_CMD="CONFIG", STORE_CMD="MVOUT", PRELOAD_CMD="PRELOAD",
    COMPUTE_AND_FLIP_CMD="COMPUTE_PRELOADED", COMPUTE_AND_STAY_CMD="COMPUTE_ACCUMULATE",
)
