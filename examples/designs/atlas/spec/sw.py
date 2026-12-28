"""A scalar core issues transfers and products. Both matrix engines feed the vector unit."""

from merlin.contracts.dataflow import Engine
from merlin.contracts.formulas import Formula, Symbols, sext
from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.ports import RegisterRows, register_effects
from merlin.contracts.isa.registers import RegisterProducts, VectorTransfer
from merlin.contracts.numerics.lanes import LaneOps
from merlin.contracts.programming import (
    AddressSpace, IssueTiming, Memory, Move, Mover, Software, SoftwareTarget, TransferLimit, tagged_dma,
)
from merlin.contracts.views import Record

from . import config
from .config import PLATFORM, WORD_BYTES, AtlasConfig
from .isa import AtlasISA
from .isa_encoding import AtlasEncoding, MReg
from .nums import BF16, ROW_EQUATIONS, SCALED_PACK_HEADROOM


# Both arrays read the same register files. Only their arithmetic and timing differ.
MXU = AtlasEncoding.MXU
ARRAY = RegisterProducts(
    activation=MReg.bank, weights=MXU.weights, sums=MXU.accumulators, transpose_weights=True,
    push="VMATPUSH_W", seed="VMATPUSH_ABF16", first="VMATMUL", accumulate="VMATMUL_ACC", pop="VMATPOP_BF16",
)
RESULT = {"readout": {"dtype": BF16.name, "bits": BF16.bits},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "widen_bf16"}

# A product spends one cycle in the command register and one reading its activation row.
PRODUCT_START_CYCLES = 2
# A VLOAD or VSTORE adds its command register, the memory read and the response register.
VECTOR_TRANSFER_OVERHEAD_CYCLES = 3


class AtlasSoftware(Software[AtlasConfig, AtlasISA]):
    def target(self) -> SoftwareTarget:
        cfg, isa = self.cfg, self.isa
        tile = cfg.tile
        vmem = Memory.view("vmem", cfg.vmem, format="operand", bits=8, unit="word", unit_bytes=WORD_BYTES)
        # Host addresses and sizes use whole bus beats. The store queue limits both directions.
        limit = TransferLimit(cfg.dma_max_bytes, PLATFORM.system_bytes, PLATFORM.system_bytes)
        dma = Mover("dma", limit, limit, channels=cfg.dma_channels)

        systolic = ARRAY.unit(isa, "mxu0_matmul", suffix="_MXU0", tile=(tile,) * 3, result=RESULT,
                              equation="fp8_bf16_systolic", timing=systolic_timing(cfg))
        tree = ARRAY.unit(isa, "mxu1_matmul", suffix="_MXU1", tile=(tile,) * 3, result=RESULT,
                          equation="anchored_dot", timing=inner_product_timing(cfg))
        lanes, references = self.vector_unit()
        vpu = Engine("vpu", tuple(name for name in lanes if name not in {"transpose", "power_of_two"}))

        return SoftwareTarget(
            "atlas", isa, memories=(vmem,), movers=(dma,), dot=(systolic, tree), programming=self.programming(),
            flow=(systolic.engine("systolic") | tree.engine("tree")).feeds(vpu),
            lanes=lanes, references=references,
            moves={"gather": Move("operand", (tile, tile), (isa["LBU"], isa["SB"]))},
            address_spaces=dict(
                instruction=AddressSpace("word", WORD_BYTES), scalar=AddressSpace("byte", 1),
                vmem_word=AddressSpace(vmem.unit, vmem.address_unit), vector=AddressSpace("line", vmem.row_bytes),
            ),
            issue_period=1,
            transfer_cycles={isa[name].name: tile + VECTOR_TRANSFER_OVERHEAD_CYCLES for name in ("VLOAD", "VSTORE")},
            unresolved=(
                "Merlin's allocation check does not place matrix registers or pair them for BF16 results. Its schedule "
                "checker covers VMEM transfers and matrix commands, not DMA, vector or scalar ones.",
                "Bind platform memory visibility before claiming completed device execution.",
            ),
        )

    def traffic(self) -> Record:
        cfg, isa = self.cfg, self.isa
        if cfg.vmem.row_bytes != PLATFORM.system_bytes:
            raise ValueError("DMA needs exactly one transfer beat per VMEM line")
        instructions = {item["id"]: item for item in isa.build()}
        line_slice = cfg.vmem.row_slice(unit_bytes=WORD_BYTES)
        dma = AlignedDMA.channel(
            instructions, load="DMA_LOAD_ANY", store="DMA_STORE_ANY", wait="DMA_WAIT_ANY",
            rule=isa.controllers["DMA_WAIT_ANY"], line_slice=line_slice, address_bits=PLATFORM.address_bits,
            row_bytes=str(LINE), beat_bytes=str(sw.system_bytes),
        )
        matrix = ARRAY.commands(instructions, selector=MXU.engine.name, engines=MXU.engines,
                                variants=MXU.command.selectors, conversions=("seed_fp8", "narrow_fp8"))
        moves = ["VLOAD", "VSTORE", "VMOV", "VTRPOSE_XLU", *matrix.moves]
        compute = [*matrix.products, *vector_commands(isa)]
        effects = register_effects(instructions.values(), moves + compute + ["SELI", "SELD"],
                                   files=REGISTER_ROWS, ignore=("scalar_register",))
        effects.update(dma.effects(LINE), DMA_CONFIG_ANY={}, DELAY={}, FENCE={})

        # Vector addresses count words. The scale load uses a byte displacement.
        vector = VectorTransfer(
            memory=dma.transfer.memory, rows=sw.tile, row_bytes=LINE,
            row=VectorTransfer.line(v.rs1, AtlasEncoding.Memory.vector_offset, line_slice),
            capacity=hw.VMEM_LINES, bank_rows=sw.vmem_bank_bytes // LINE,
        )
        stores = vector.bind(effects, load="VLOAD", store="VSTORE")
        scale = ((v.rs1 + sext(v.immediate, 12)) & hw.VMEM_BYTE_MASK) // LINE
        effects["SELD"].update(reads=[dict(memory="vmem", row=scale, rows=Formula.constant(1), columns=LINE)])

        return config.INSTRUCTIONS.traffic(
            address_bits=dma.transfer.address_bits, effects=effects, reads=dma.reads(), writes=dma.writes() | stores,
            roles=dict(load=[dma.load], store=[dma.store], move=moves, compute=compute,
                       config=["DMA_CONFIG_ANY", "SELD", "SELI"], sync=[dma.wait, "FENCE"], control=["DELAY"]),
            word_image=config.IMAGE.bind(dma, matrix, delay="DELAY", capacity=cfg.imem_bytes, tile=cfg.tile),
            effect_sources=config.EFFECT_SOURCES, effect_memories=config.physical_storage(cfg, MXU.engines),
            register_storage=dict(excluded=["vmem"], scalar_writable=dict(scale_registers=[2144, 2175])),
        )

    def programming(self) -> Record:
        cfg, isa = self.cfg, self.isa
        # DELAY advances scalar time. Only the selected wait retires a DMA channel.
        issue = tagged_dma(
            ingress="host_run_csr",
            wait=(isa["DMA_WAIT_ANY"],),
            ready_region="dma.transfer",
            scalar_halt=dict(byte_offset=8, mask=1, read="host.csr_read"),
            host_visibility=(
                "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                "on the reset edge."
            ),
        )
        # Even FP8 arguments reserve a full BF16 tile. Integer ports require a separate image.
        return dict(
            **issue,
            image_capacity=dict(
                slot_bytes=cfg.tile * cfg.tile * (BF16.bits // 8),
                imem_bytes=cfg.imem_bytes,
                frame_bytes=cfg.frame_bytes,
                frame_guard_bytes=cfg.frame_guard_bytes,
            ),
            separate_port_types=["i32"],
            scaled_pack_headroom=SCALED_PACK_HEADROOM,
        )

    def vector_unit(self) -> tuple[Record, Record]:
        """Advertise the checked subset. Composite operations name an anchor instruction."""
        cfg, isa = self.cfg, self.isa
        lanes = LaneOps.select(isa, isa.vector_operations)
        mappings = lanes.mappings(
            "relu", "pack_fp8", "peak", "sum", "maximum", "minimum", "subtract", "scale", "bias",
            "exp", "reciprocal", "square", "sqrt", "tanh", "sin", "cos",
            width=cfg.tile, rows=cfg.tile, transpose="VTRPOSE_XLU", peak_exponent="VREDMAX_BF16",
            pack_scaled=lanes.rules["pack_fp8"], power_of_two="VREDMAX_BF16",
        )
        return mappings, lanes.references(ROW_EQUATIONS)


def systolic_timing(cfg: AtlasConfig) -> IssueTiming:
    """MXU0. Activations travel across the columns while sums travel down the PE stages."""
    last_stage = (cfg.tile - 1) // cfg.pe_rows_per_stage
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + last_stage + cfg.tile - 1,
                       weight_read_cycles=cfg.tile + last_stage, tracker_depth=cfg.systolic_trackers,
                       serialize_weight_fill=False, serialize_accumulator_fill=False, read_ports=2)


def inner_product_timing(cfg: AtlasConfig) -> IssueTiming:
    """MXU1. Each cut of the adder tree adds one pipeline stage."""
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + 1 + len(cfg.inner_product_cuts),
                       weight_read_cycles=cfg.tile, tracker_depth=cfg.inner_product_trackers,
                       serialize_weight_fill=True, serialize_accumulator_fill=True, read_ports=2)


# Physical register and transfer effects.
v = Symbols()
sw, hw = v.sw, v.config
LINE = sw.vmem_line_bytes


def vector_commands(isa: AtlasISA) -> list[str]:
    """Decode order within each selector family, excluding register copies."""
    vpu = AtlasEncoding.VPU
    unary = vpu.unary.selectors | vpu.convert.selectors
    ordered = sorted(unary, key=lambda name: unary[name]["funct7"])
    return [name for name in (*vpu.binary.selectors, *ordered, *vpu.fill.selectors)
            if isa.vector_operations[name] != "move"]


# Reductions broadcast across both registers. A partial fill zeroes all unselected lanes.
REGISTER_ROWS = {
    "mreg": RegisterRows("mreg", sw.tile),
    "e8m0_scale_register": RegisterRows("scale_registers", 1),
    "mxu_weight_slot": RegisterRows("mxu{engine}_weights", sw.tile),
    "mxu_accumulator_slot": RegisterRows("mxu{engine}_accumulator", sw.tile),
}
