"""Atlas software interface.

target() binds each matrix unit to its instructions, registers and issue timing. Products read matrix
registers and weight slots and keep their sums in the unit's own accumulators. VLOAD and VSTORE move
registers to VMEM, and DMA moves VMEM to the host. Software places every wait.
"""

from merlin.contracts.formulas import Formula, Symbols, bits, sext
from merlin.contracts.programming import (
    IssueTiming, MatrixCapability, MatrixOperands, Memory, Mover, RegisterFile, SoftwareTarget, Step, TransferLimit,
    RowPrograms, tagged_dma,
)

from merlin.contracts.isa.dma_effects import AlignedDMA
from merlin.contracts.isa.effects import binding

from . import config
from .config import PLATFORM
from .isa_encoding import AtlasEncoding, MReg
from .nums import SCALED_PACK_HEADROOM

RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "widen_bf16"}

# A product spends one cycle in the command register and one reading its activation row.
PRODUCT_START_CYCLES = 2
# A VLOAD or VSTORE adds its command register, the memory read and the response register.
VECTOR_TRANSFER_OVERHEAD_CYCLES = 3


def register_file(bank):
    return RegisterFile(bank.register_file, bank.holds)


def systolic_timing(cfg):
    """MXU0. Activations travel across the columns while sums travel down the PE stages."""
    last_stage = (cfg.tile - 1) // cfg.pe_rows_per_stage
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + last_stage + cfg.tile - 1,
                       weight_read_cycles=cfg.tile + last_stage, tracker_depth=cfg.systolic_trackers,
                       serialize_weight_fill=False, serialize_accumulator_fill=False, read_ports=2)


def inner_product_timing(cfg):
    """MXU1. Each cut of the adder tree adds one pipeline stage."""
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + 1 + len(cfg.inner_product_cuts),
                       weight_read_cycles=cfg.tile, tracker_depth=cfg.inner_product_trackers,
                       serialize_weight_fill=True, serialize_accumulator_fill=True, read_ports=2)


def matrix_unit(cfg, isa, unit, equation, timing, *, seeded):
    weights, sums = register_file(AtlasEncoding.MXU.weights), register_file(AtlasEncoding.MXU.accumulators)

    def step(name):
        return Step.selecting(isa[f"{name}_{unit}"], weights, sums)

    return MatrixCapability(
        f"{unit.lower()}_matmul", (cfg.tile,) * 3, MatrixOperands(register_file(MReg.bank), weights, sums),
        equation, RESULT, load_weights=step("VMATPUSH_W"), load_seed=step("VMATPUSH_ABF16") if seeded else None,
        first_product=step("VMATMUL"), next_product=step("VMATMUL_ACC"), readout=step("VMATPOP_BF16"),
        tracker=timing, transpose_weights=True,
    )


def vector_mapping(cfg, name, instruction):
    return {"semantics": name, "columns": cfg.tile, "max_rows": cfg.tile, "instruction": {"id": instruction.name}}


def programming(cfg, isa):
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
            slot_bytes=cfg.tile * cfg.tile * (RESULT["readout"]["bits"] // 8),
            imem_bytes=cfg.imem_bytes,
            frame_bytes=cfg.frame_bytes,
            frame_guard_bytes=cfg.frame_guard_bytes,
        ),
        separate_port_types=["i32"],
        scaled_pack_headroom=SCALED_PACK_HEADROOM,
    )


def row_programs(isa):
    rows = RowPrograms(
        isa, add="VADD_BF16", sub="VSUB_BF16", mul="VMUL_BF16", maximum="VMAX_BF16",
        reduce_sum="VREDSUM_ROW_BF16", reduce_max="VREDMAX_ROW_BF16", recip="VRECIP_BF16",
        exponential="VEXP", tanh_op="VTANH", square_op="VSQUARE_BF16", sqrt="VSQRT",
    )
    floor = 0xc300  # -128 prevents exponential wrap on masked lanes.

    def inverse_std(r, squares, inv_n, epsilon):
        r.total = r.reduce_sum(squares, 0)
        r.variance = r.mul(r.total, inv_n)
        r.adjusted = r.add(r.variance, epsilon)
        r.root = r.sqrt(r.adjusted)
        r.scale = r.recip(r.root)

    @rows
    def phase(r, x, frequencies):
        r.angle = r.mul(x, frequencies)

    @rows
    def sigmoid(r, x):
        r.negative = r.sub(0, x)
        r.clamped = r.maximum(r.negative, floor)
        r.exp = r.exponential(r.clamped)
        r.denominator = r.add(0x3f80, r.exp)
        r.gate = r.recip(r.denominator)

    @rows
    def silu(r, x):
        sigmoid(r, x)
        r.out = r.mul(x, r.gate)

    @rows
    def gelu_tanh(r, x):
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
    def residual_add(r, x, residual):
        r.out = r.add(x, residual)

    @rows
    def rms_norm(r, x, inv_n, epsilon):
        r.squares = r.square_op(x)
        inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.mul(x, r.scale)

    @rows
    def layer_norm(r, x, inv_n, epsilon):
        r.sum = r.reduce_sum(x, 0)
        r.mean = r.mul(r.sum, inv_n)
        r.centered = r.sub(x, r.mean)
        r.squares = r.mul(r.centered, r.centered)
        inverse_std(r, r.squares, inv_n, epsilon)
        r.out = r.mul(r.centered, r.scale)

    @rows
    def softmax(r, x):
        r.peak = r.reduce_max(x, 0xff80)
        r.shifted = r.sub(x, r.peak)
        r.clamped = r.maximum(r.shifted, floor)
        r.exp = r.exponential(r.clamped)
        r.sum = r.reduce_sum(r.exp, 0)
        r.scale = r.recip(r.sum)
        r.out = r.mul(r.exp, r.scale)

    return rows.records


def target(cfg, isa):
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


def memories(cfg, engines):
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


def roles(encoding, isa):
    """Matrix variants share an operation. A vector copy leaves the element encoding unchanged."""
    matrix_moves, products = [], []
    for name in encoding.MXU.command.selectors:
        variants = [name + suffix for suffix in encoding.MXU.engines]
        ops = {case["op"] for op in isa.ISA if op["id"] in variants for case in op["cases"]}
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
              if isa.atlas.vector_operations[name] != "move"]
    return dict(
        load=["DMA_LOAD_ANY"], store=["DMA_STORE_ANY"],
        move=["VLOAD", "VSTORE", "VMOV", "VTRPOSE_XLU", *matrix_moves],
        compute=[*products, *vector], config=["DMA_CONFIG_ANY", "SELD", "SELI"],
        sync=["DMA_WAIT_ANY", "FENCE"], control=["DELAY"],
    )


def register_effects(isa, commands):
    """Partial writes cannot establish a whole-register producer."""
    partial = {"column_sum", "column_min", "column_max", "row_sum", "row_min", "row_max",
               "fill_row", "fill_col", "fill_one"}
    for op in isa.ISA:
        name = op["id"]
        if name not in commands or isa.atlas.vector_operations.get(name) in partial:
            continue
        files = dict(mreg=dict(memory="mreg", rows=sw.tile),
                     e8m0_scale_register=dict(memory="scale_registers", rows="1"))
        if (engine := op["fixed"].get("engine")) is not None:
            files.update(mxu_weight_slot=dict(memory=f"mxu{engine}_weights", rows=sw.tile),
                         mxu_accumulator_slot=dict(memory=f"mxu{engine}_accumulator", rows=sw.tile))
        used = {operand["register_file"] for operand in op["register_operands"]} - {"scalar_register"}
        if used:
            record = dict(register_files={key: files[key] for key in sorted(used)})
            if used.intersection({"mxu_weight_slot", "e8m0_scale_register"}):
                record["scope"] = "operand_only"
            yield name, record


def command_binding(isa):
    encoding = AtlasEncoding
    cfg = config.AtlasConfig()
    if cfg.vmem_line_bytes != config.PLATFORM.system_bytes:
        raise ValueError("DMA needs exactly one transfer beat per VMEM line")
    instructions = {item["id"]: item for item in isa.ISA}
    dma = AlignedDMA.from_moves(
        instructions["DMA_LOAD_ANY"], instructions["DMA_STORE_ANY"], line_slice=LINE_SLICE,
        row_bytes=str(LINE), beat_bytes=str(sw.system_bytes), address_bits=PLATFORM.address_bits, reset_high=0,
    )

    def lines(row, count):
        return [dict(memory="vmem", row=row, rows=count, columns=LINE)]

    # A vector transfer stays within the bank containing its first line.
    offset = encoding.Memory.vector_offset
    immediate, = offset.parts
    low, width = LINE_SLICE
    displacement = sext(Formula.symbol(immediate.name), immediate.width) * offset.step
    row = bits(v.rs1 + displacement, low, width)
    bank = sw.vmem_bank_bytes // LINE
    fits = row % bank + sw.tile <= bank
    scale_row = ((v.rs1 + sext(v.immediate, 12)) & hw.VMEM_BYTE_MASK) // LINE

    classes = roles(encoding, isa)
    effects = dict(register_effects(isa, classes["move"] + classes["compute"] + ["SELI", "SELD"]))
    effects["SELD"].update(reads=lines(scale_row, "1"))
    effects["VLOAD"].update(reads=lines(row, sw.tile), requires=fits)
    effects["VSTORE"].update(writes=lines(row, sw.tile), requires=fits, host_write=False)
    effects.update(
        DMA_CONFIG_ANY={}, DMA_WAIT_ANY=dict(completes="channel"), DELAY={}, FENCE={},
        DMA_LOAD_ANY=dict(host_write=False, issues="channel", writes=[dma.local_rows()],
                          copy_fields=[LINE], requires=dma.aligned),
        DMA_STORE_ANY=dict(issues="channel", reads=[dma.local_rows()], requires=dma.aligned),
    )
    return binding(
        host_registers="scalar_register",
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
        machine=dict(pc_unit="word", extensions="", reset_zero=True, csr_storage=["0xC10-0xC11"]),
        commands=dict(catalog="command.io_instr", field=[0, 32], decoded_in=["ScalarDecoder"]),
        sources=dict(word="io_instr"), host_address_bits=dma.address_bits, image_format="raw-le32",
        effect_sources=[f"atlas-npu@{config.REVISION}:src/main/scala/{file}.scala:{line}"
                        for file, *numbers in SOURCES for line in numbers],
        effect_memories=memories(cfg, encoding.MXU.engines), roles=classes, command_effects=effects,
        register_storage=dict(excluded=["vmem"], scalar_writable=dict(scale_registers=[2144, 2175])),
        memory_reads=dict(DMA_LOAD_ANY=dma.host_region()),
        memory_writes=dict(
            DMA_STORE_ANY=dma.host_region(), DMA_LOAD_ANY=dma.local_write(),
            VSTORE=dict(regions=[dict(address=row * LINE, row_bytes=sw.tile * LINE)]),
        ),
    )
