"""Atlas software interface.

target() binds each matrix unit to its instructions, registers and issue timing. Products read matrix
registers and weight slots and keep their sums in the unit's own accumulators. VLOAD and VSTORE move
registers to VMEM, and DMA moves VMEM to the host. Software places every wait.
"""

from merlin.contracts.formulas import Formula, Symbols, bits, sext
from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.ports import RegisterRows, register_effects
from merlin.contracts.isa.rv32 import Instruction, RegisterBankEncoding
from merlin.contracts.programming import (
    IssueTiming, MatrixCapability, MatrixOperands, Memory, Mover, RegisterFile, RowProgram, RowPrograms, RowValue,
    SoftwareTarget, Step, TransferLimit, tagged_dma,
)
from merlin.contracts.views import Record

from . import config
from .config import PLATFORM, AtlasConfig
from .isa import AtlasISA
from .isa_encoding import AtlasEncoding, MReg
from .nums import BF16, SCALED_PACK_HEADROOM

RESULT = {"readout": {"dtype": BF16.name, "bits": BF16.bits},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "widen_bf16"}

# A product spends one cycle in the command register and one reading its activation row.
PRODUCT_START_CYCLES = 2
# A VLOAD or VSTORE adds its command register, the memory read and the response register.
VECTOR_TRANSFER_OVERHEAD_CYCLES = 3


def register_file(bank: RegisterBankEncoding) -> RegisterFile:
    return RegisterFile(bank.register_file, bank.storage)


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


def matrix_unit(cfg: AtlasConfig, isa: AtlasISA, unit: str, equation: str, timing: IssueTiming,
                *, seeded: bool) -> MatrixCapability:
    weights, sums = register_file(AtlasEncoding.MXU.weights), register_file(AtlasEncoding.MXU.accumulators)

    def step(name: str) -> Step:
        return Step.selecting(isa[f"{name}_{unit}"], weights, sums)

    return MatrixCapability(
        f"{unit.lower()}_matmul", (cfg.tile,) * 3, MatrixOperands(register_file(MReg.bank), weights, sums),
        equation, RESULT, load_weights=step("VMATPUSH_W"), load_seed=step("VMATPUSH_ABF16") if seeded else None,
        first_product=step("VMATMUL"), next_product=step("VMATMUL_ACC"), readout=step("VMATPOP_BF16"),
        tracker=timing, transpose_weights=True,
    )


def vector_mapping(cfg: AtlasConfig, name: str, instruction: Instruction) -> Record:
    return {"semantics": name, "columns": cfg.tile, "max_rows": cfg.tile, "instruction": {"id": instruction.name}}


def programming(cfg: AtlasConfig, isa: AtlasISA) -> Record:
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


def row_programs(isa: AtlasISA) -> Record:
    rows = RowPrograms(
        isa, add="VADD_BF16", sub="VSUB_BF16", mul="VMUL_BF16", maximum="VMAX_BF16",
        reduce_sum="VREDSUM_ROW_BF16", reduce_max="VREDMAX_ROW_BF16", recip="VRECIP_BF16",
        exponential="VEXP", tanh_op="VTANH", square_op="VSQUARE_BF16", sqrt="VSQRT",
    )
    floor = 0xc300  # -128 prevents exponential wrap on masked lanes.

    def inverse_std(r: RowProgram, squares: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.total = r.reduce_sum(squares, 0)
        r.variance = r.mul(r.total, inv_n)
        r.adjusted = r.add(r.variance, epsilon)
        r.root = r.sqrt(r.adjusted)
        r.scale = r.recip(r.root)

    @rows
    def phase(r: RowProgram, x: RowValue, frequencies: RowValue) -> None:
        r.angle = r.mul(x, frequencies)

    @rows
    def sigmoid(r: RowProgram, x: RowValue) -> None:
        r.negative = r.sub(0, x)
        r.clamped = r.maximum(r.negative, floor)
        r.exp = r.exponential(r.clamped)
        r.denominator = r.add(0x3f80, r.exp)
        r.gate = r.recip(r.denominator)

    @rows
    def silu(r: RowProgram, x: RowValue) -> None:
        sigmoid(r, x)
        r.out = r.mul(x, r.gate)

    @rows
    def gelu_tanh(r: RowProgram, x: RowValue) -> None:
        r.square = r.mul(x, x)
        r.cube = r.mul(r.square, x)
        r.cubic = r.mul(r.cube, 0x3d37)  # 0.044715
        r.sum = r.add(x, r.cubic)
        r.scaled = r.mul(r.sum, 0x3f4c)  # sqrt(2/pi)
        r.tanh = r.tanh_op(r.scaled)
        r.shifted = r.add(r.tanh, 0x3f80)
        r.gate = r.mul(r.shifted, 0x3f00)
        r.out = r.mul(x, r.gate)

    @rows
    def residual_add(r: RowProgram, x: RowValue, residual: RowValue) -> None:
        r.out = r.add(x, residual)

    @rows
    def rms_norm(r: RowProgram, x: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.squares = r.square_op(x)
        inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.mul(x, r.scale)

    @rows
    def layer_norm(r: RowProgram, x: RowValue, inv_n: RowValue, epsilon: RowValue) -> None:
        r.sum = r.reduce_sum(x, 0)
        r.mean = r.mul(r.sum, inv_n)
        r.centered = r.sub(x, r.mean)
        r.squares = r.mul(r.centered, r.centered)
        inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.mul(r.centered, r.scale)

    @rows
    def softmax(r: RowProgram, x: RowValue) -> None:
        r.peak = r.reduce_max(x, 0xff80)
        r.shifted = r.sub(x, r.peak)
        r.clamped = r.maximum(r.shifted, floor)
        r.exp = r.exponential(r.clamped)
        r.sum = r.reduce_sum(r.exp, 0)
        r.scale = r.recip(r.sum)
        r.out = r.mul(r.exp, r.scale)

    return rows.records


def target(cfg: AtlasConfig, isa: AtlasISA) -> SoftwareTarget:
    vmem = Memory("vmem", cfg.vmem_bytes, cfg.vmem_line_bytes, cfg.vmem_line_bytes, "operand", cfg.vmem_banks,
                  unit="word", unit_bytes=4)
    # One DMA command moves at most dma_max_bytes (DmaParams.scala maxTransferBytes); its host address
    # and size are whole system-bus beats (DMA_ALIGN). DMA.scala sizes the store data queue for exactly
    # that many bytes and overflows past it. Its beat counter would let a longer load through, but the
    # documented maximum covers both directions.
    beat = PLATFORM.system_bytes
    limit = TransferLimit(cfg.dma_max_bytes, size_multiple=beat, address_multiple=beat)
    # A generated program computes peak_exponent, pack_scaled, and power_of_two. Each names one instruction of it.
    vector = {"relu": "VRELU", "pack_fp8": "VFP8PACK",
              "peak_exponent": "VREDMAX_BF16", "pack_scaled": "VFP8PACK",
              "power_of_two": "VREDMAX_BF16",
              "peak": "VREDMAX_ROW_BF16", "sum": "VREDSUM_ROW_BF16",
              "maximum": "VMAX_BF16", "minimum": "VMIN_BF16", "subtract": "VSUB_BF16",
              "scale": "VMUL_BF16", "bias": "VADD_BF16",
              "exp": "VEXP", "reciprocal": "VRECIP_BF16",
              "square": "VSQUARE_BF16", "sqrt": "VSQRT", "tanh": "VTANH",
              "sin": "VSIN", "cos": "VCOS", "transpose": "VTRPOSE_XLU"}
    return SoftwareTarget(
        "atlas", isa, (vmem,),
        (matrix_unit(cfg, isa, "MXU0", "fp8_bf16_systolic", systolic_timing(cfg), seeded=True),   # rounds at every PE
         matrix_unit(cfg, isa, "MXU1", "anchored_dot", inner_product_timing(cfg), seeded=True)),  # rounds once per product
        (Mover("dma", limit, limit, channels=cfg.dma_channels),), programming(cfg, isa),
        ("Merlin's allocation check does not place matrix registers or pair them for BF16 results. Its schedule "
         "checker covers VMEM transfers and matrix commands, not DMA, vector or scalar ones.",
         "Bind platform memory visibility before claiming completed device execution."),
        address_spaces={"instruction": {"unit": "word", "bytes_per_unit": 4},
                        "scalar": {"unit": "byte", "bytes_per_unit": 1},
                        "vmem_word": {"unit": vmem.unit, "bytes_per_unit": vmem.address_unit},
                        "vector": {"unit": "line", "bytes_per_unit": vmem.row_bytes}},
        issue_period=1,
        transfer_cycles={isa[name].name: cfg.tile + VECTOR_TRANSFER_OVERHEAD_CYCLES for name in ("VLOAD", "VSTORE")},
        extra={
            "row_programs": row_programs(isa),
            "elementwise_mappings": {name: vector_mapping(cfg, name, isa[op]) for name, op in vector.items()},
            # The scalar core moves E4M3 codes in VMEM one by one.
            "move_mappings": {"gather": {"formats": ["operand"], "tile": [cfg.tile, cfg.tile],
                                         "instructions": [isa[name].name for name in ("LBU", "SB")]}},
        },
    )


# Physical register and transfer effects.
v = Symbols()
sw, hw = v.sw, v.config
LINE = sw.vmem_line_bytes
LINE_SLICE = (3, 16)  # VMEM lines use bits 18:3 of the local word address.
SOURCES = (
    ("atlas/scalar/ScalarCore", 111, 174, 294),
    ("atlas/mxu/AccumulationBuffers", 79),
    ("atlas/mxu/WeightBuffers", 55),
    ("atlas/scalar/ScalingFactorRegFile", 24),
    ("atlas/mxu/sa/SystolicArraySequencer", 568),
    ("atlas/mxu/ipt/InnerProductTreesSequencer", 301, 605),
    ("atlas/xlu/XLU", 149),
    ("atlas/scalar/ScalarCore", 497, 528),
    ("atlas/lsu/LSU", 164),
    ("diplomatic/top/AtlasCore", 172),
    ("diplomatic/memory/DMA", 165),
)


def memories(cfg: AtlasConfig, engines: Record) -> Record:
    """One physical accumulator and weight store per matrix engine."""
    files = dict(
        vmem=dict(rtl="storage.Vmem.banks", rows=sw.vmem_banks * sw.vmem_bank_bytes // LINE,
                  row_bytes=LINE),
        mreg=dict(rtl="storage.MregFile.banks", rows=hw.MREGS * sw.tile, row_bytes=hw.MREG_ROW_BYTES),
        scale_registers=dict(rtl="register_array.AtlasCore.scalar.scaleRF.reg", row_bytes="1", allow_missing=True),
    )
    for engine in engines.values():
        unit = f"mxu{engine}"
        files[f"{unit}_accumulator"] = dict(
            rtl=[f"storage.AccumulationBuffers.buffer{i}" for i in range(cfg.accumulators)],
            instance=f"AtlasCore/{unit}/accBuf", rows=hw.ACCUMULATORS * sw.tile,
            row_bytes=sw.tile * v.bytes.accumulator,
        )
        files[f"{unit}_weights"] = dict(
            rtl=[f"register_array.AtlasCore.{unit}.wbuf.weightSlot{i}" for i in range(cfg.weight_slots)],
            rows=hw.WEIGHT_SLOTS * sw.tile, row_bytes=sw.tile * v.bytes.operand, allow_missing=True,
        )
    return files


def roles(encoding: type[AtlasEncoding], isa: AtlasISA, instructions: Record) -> Record:
    """Matrix variants share an operation. A vector copy leaves the element encoding unchanged."""
    matrix_moves, products = [], []
    for name in encoding.MXU.command.selectors:
        variants = [name + suffix for suffix in encoding.MXU.engines]
        ops = {case["op"] for op in (instructions[key] for key in variants) for case in op["cases"]}
        if ops == {"matmul"}:
            products.extend(variants)
        elif ops == {"move"} or (ops == {None} and name in {"VMATPUSH_AFP8", "VMATPOP_FP8"}):
            matrix_moves.extend(variants)
        else:
            raise ValueError(f"unknown matrix operation {name}")
    vpu = encoding.VPU
    unary = vpu.unary.selectors | vpu.convert.selectors
    ordered = sorted(unary, key=lambda name: unary[name]["funct7"])
    vector = [name for name in (*vpu.binary.selectors, *ordered, *vpu.fill.selectors)
              if isa.vector_operations[name] != "move"]
    return dict(
        load=["DMA_LOAD_ANY"], store=["DMA_STORE_ANY"],
        move=["VLOAD", "VSTORE", "VMOV", "VTRPOSE_XLU", *matrix_moves],
        compute=[*products, *vector], config=["DMA_CONFIG_ANY", "SELD", "SELI"],
        sync=["DMA_WAIT_ANY", "FENCE"], control=["DELAY"],
    )


# A write to a subset of the lanes cannot establish a whole-register producer.
PARTIAL = {"column_sum", "column_min", "column_max", "row_sum", "row_min", "row_max",
           "fill_row", "fill_col", "fill_one"}
REGISTER_ROWS = {
    "mreg": RegisterRows("mreg", sw.tile),
    "e8m0_scale_register": RegisterRows("scale_registers", 1),
    "mxu_weight_slot": RegisterRows("mxu{engine}_weights", sw.tile),
    "mxu_accumulator_slot": RegisterRows("mxu{engine}_accumulator", sw.tile),
}


def traffic(cfg: AtlasConfig, isa: AtlasISA) -> Record:
    encoding = AtlasEncoding
    if cfg.vmem_line_bytes != config.PLATFORM.system_bytes:
        raise ValueError("DMA needs exactly one transfer beat per VMEM line")
    instructions = {item["id"]: item for item in isa.build()}
    wait = isa.controllers["DMA_WAIT_ANY"]
    dma = AlignedDMA.from_moves(
        instructions["DMA_LOAD_ANY"], instructions["DMA_STORE_ANY"], line_slice=LINE_SLICE,
        row_bytes=str(LINE), beat_bytes=str(sw.system_bytes), address_bits=PLATFORM.address_bits,
        reset_high=wait["initial"]["DMA_CONFIG_ANY.host_base_register"],
    )

    def lines(row: Formula, count: Formula | int) -> list[Record]:
        return [dict(memory="vmem", row=row, rows=count, columns=LINE)]

    # A vector transfer stays within the bank containing its first line.
    offset = encoding.Memory.vector_offset
    immediate, = offset.parts
    low, width = LINE_SLICE
    displacement = sext(Formula.symbol(immediate.name), immediate.bit_width) * offset.step
    row = bits(v.rs1 + displacement, low, width)
    bank = sw.vmem_bank_bytes // LINE
    fits = row % bank + sw.tile <= bank
    scale_row = ((v.rs1 + sext(v.immediate, 12)) & hw.VMEM_BYTE_MASK) // LINE

    classes = roles(encoding, isa, instructions)
    effects = register_effects(
        instructions.values(), classes["move"] + classes["compute"] + ["SELI", "SELD"],
        files=REGISTER_ROWS, ignore=("scalar_register",),
        partial=(key for key, op in isa.vector_operations.items() if op in PARTIAL),
    )
    effects["SELD"].update(reads=lines(scale_row, Formula.constant(1)))
    effects["VLOAD"].update(reads=lines(row, sw.tile), requires=fits)
    effects["VSTORE"].update(writes=lines(row, sw.tile), requires=fits, host_write=False)
    effects.update(
        DMA_CONFIG_ANY={}, DMA_WAIT_ANY=dict(completes=wait["channel"]), DELAY={}, FENCE={},
        DMA_LOAD_ANY=dict(host_write=False, issues=wait["channel"], writes=[dma.local_rows()],
                          copy_fields=[LINE], requires=dma.aligned),
        DMA_STORE_ANY=dict(issues=wait["channel"], reads=[dma.local_rows()], requires=dma.aligned),
    )
    return config.INSTRUCTIONS.traffic(
        address_bits=dma.address_bits,
        word_image=dict(
            namespace="atlas", revision=config.REVISION, capacity=cfg.imem_bytes, tile=cfg.tile,
            stage="atlas-machine.mlir", emitter_digest="atlas_emit_sha256",
            layouts={"f8E4M3FN": ["fp8_e4m3fn", "row_major", 1],
                     "bf16": ["bf16", "bf16_column_halves", 2]},
            delay_instruction="DELAY", load="DMA_LOAD_ANY", store="DMA_STORE_ANY", wait="DMA_WAIT_ANY",
            local="vmem", slot="weight_slot",
            weight_writes={f"VMATPUSH_W{s}": i for s, i in AtlasEncoding.MXU.engines.items()},
            weight_reads={f"{op}{s}": i for s, i in AtlasEncoding.MXU.engines.items()
                          for op in ("VMATMUL", "VMATMUL_ACC")},
            product_policy="mxu0-e4m3-ordered-bf16-finite-v1",
            pack_policy="fp8-e4m3-scaled-e8m0-rtl-rne-flush-clamp-0-255-v1",
        ),
        effect_sources=[f"atlas-npu@{config.REVISION}:src/main/scala/{file}.scala:{line}"
                        for file, *numbers in SOURCES for line in numbers],
        effect_memories=memories(cfg, encoding.MXU.engines), roles=classes, effects=effects,
        register_storage=dict(excluded=["vmem"], scalar_writable=dict(scale_registers=[2144, 2175])),
        reads=dict(DMA_LOAD_ANY=dma.host_region()),
        writes=dict(
            DMA_STORE_ANY=dma.host_region(), DMA_LOAD_ANY=dma.local_write(),
            VSTORE=dict(regions=[dict(address=row * LINE, row_bytes=sw.tile * LINE)]),
        ),
    )
