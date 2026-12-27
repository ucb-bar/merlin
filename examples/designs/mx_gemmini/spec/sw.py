"""MX-Gemmini software interface and the host-side lowering of its projection loops.

target() binds each projection format to the commands of the native loop. The loop sequences the products,
so these units expose no product steps, weight slots or issue timing of their own.
"""

from dataclasses import dataclass
import hashlib

from merlin.contracts.formulas import UNKNOWN, Formula, Symbols, all_of, any_of, bits, ceil_div, maximum, minimum, negate
from merlin.contracts.model import canonical, configuration_digest
from merlin.contracts.programming import (
    PRODUCT_INDEXING, MatrixCapability, MatrixOperands, Memory, Mover, SoftwareTarget, Step, TransferLimit,
    fenced_queues,
)

from merlin.contracts.isa import rocc
from merlin.contracts.isa.controller import immediate_rows
from merlin.contracts.isa.effects import binding, bind_controls, clear_fields, footprint, region

from . import config, isa_encoding as layouts
from .config import DMA_ALIGNED_TO, DMA_MAX_BYTES, SCALE_BLOCK, MxGemminiConfig
from .isa_encoding import FULL_PRECISION, VECTOR_ROW_LENGTH_BITS, VPU_OPS
from .nums import BF16, SCALAR_VPU_ARITHMETIC, ProjectionFormat

# region 1. Geometry and host buffers

@dataclass(frozen=True)
class Buffers:
    """Physical byte addresses. A/B scales are [K/32][M] and [K/32][N]."""
    a: int
    b: int
    c: int
    a_scale: int
    b_scale: int
    a_lut: int = 0
    b_lut: int = 0


# endregion

# region 2. Decoder reduction schedules

@dataclass(frozen=True)
class DecoderSchedule:
    rms_columns_per_sum: int
    attention_key_blocks: tuple[int, ...]

    @classmethod
    def derive(cls, layer, mesh, projection):
        # Each bank pair streams eight BF16 token rows and the RMS weights.
        tokens = 8
        lanes = mesh.vector_lanes
        input_bytes = 2 * (tokens + 1)
        output_bytes = 2 * tokens + tokens // projection.elements_per_byte
        for columns in range(layer.hidden // 128 * 128, 0, -128):
            if (layer.hidden % columns == 0
                    and columns * input_bytes <= mesh.bank_bytes
                    and columns * output_bytes + 16 * mesh.dim <= mesh.bank_bytes
                    and columns // lanes <= (1 << VECTOR_ROW_LENGTH_BITS)):
                break
        else:
            raise ValueError("no RMS reduction chunk fits the banks and VPU row counter")
        keys = 64 if mesh.dim == 4 else 128
        if layer.past < keys or layer.past % keys or not 0 < layer.tokens <= keys:
            raise ValueError("unsupported cached-prefix and query lengths for the decoder mapping")
        return cls(columns, (keys,) * (layer.past // keys) + (layer.tokens,))

    def record(self):
        return {"rms_columns_per_sum": self.rms_columns_per_sum,
                "attention_key_blocks": list(self.attention_key_blocks)}

# endregion

# region 3. Matmul loop mapping

CANDIDATE_BLOCKS = (512, 256, 128, 64, 32, 16, 8)
SCALE_ELEMENTS_PER_HALF = 4096


@dataclass(frozen=True)
class NativeProjection:
    mesh: MxGemminiConfig
    projection: ProjectionFormat
    instruction_set: list

    def tiling(self, m, k, n):
        dim = self.mesh.dim
        tile = dim * self.projection.elements_per_byte
        if min(m, k, n) <= 0 or m % tile or n % tile or k % SCALE_BLOCK or m % 8 or n % 8:
            raise ValueError("shape violates native projection tile or scale-plane alignment")
        candidates = CANDIDATE_BLOCKS
        for nc in candidates:
            if nc < tile or n % nc or m * nc > self.mesh.accumulator_rows // 2 * (4 * dim):
                continue
            if self.projection.codebook_entries:
                group = 1 << self.projection.codebook_log2_rows
                if any(count % group or count // group > self.mesh.codebooks_per_half or count // group * self.projection.codebook_bytes % 8
                       for count in (m, nc)):
                    continue
            for kt in candidates:
                if (kt >= SCALE_BLOCK and k % kt == 0
                    and (m + nc) * kt <= self.mesh.scratchpad_rows // 2 * tile
                    and kt // SCALE_BLOCK * max(m, nc) <= SCALE_ELEMENTS_PER_HALF):
                    return nc, kt
        raise ValueError("no tiling fits the accumulator, scratchpad and scale/codebook windows")

    def lower(self, workload, buffers, *, first_loop=0):
        """Configure streams and emit ordered loop commands for C = A @ B with dense row pitches."""
        m, k, n = workload.m, workload.k, workload.n
        nc, kt = self.tiling(m, k, n)
        if type(first_loop) is not int or first_loop < 0:
            raise ValueError("first_loop must count preceding submissions")
        if any(type(address) is not int or not 0 < address < 1 << 64 for address in
               (buffers.a, buffers.b, buffers.c, buffers.a_scale, buffers.b_scale)):
            raise ValueError("native loops require nonzero physical buffer addresses")
        uses_lut = bool(self.projection.codebook_entries)
        if (any(address % 8 for address in (buffers.a_scale, buffers.b_scale, buffers.a_lut, buffers.b_lut))
                or buffers.c % 2 or (uses_lut and min(buffers.a_lut, buffers.b_lut) <= 0)
                or (not uses_lut and (buffers.a_lut or buffers.b_lut))):
            raise ValueError("buffer alignment or codebook addresses disagree with the projection format")
        dim = self.mesh.dim
        code = self.projection.config_code
        packing = self.projection.elements_per_byte
        ldb = n // packing
        cmds = []

        def emit(name, rs1=None, rs2=None, form=None):
            cmds.append(rocc.command(self.instruction_set, name, form=form, rs1=rs1, rs2=rs2))

        emit("CONFIG", {"ws": 1, "lut": int(uses_lut), "a_format": code, "b_format": code,
                            "out_format": FULL_PRECISION, "a_stride": 1}, {"c_stride": 1}, "execute")
        if uses_lut:
            emit("CONFIG_SCALE_MEM", {"i": 1, "j": 1, "k": 1}, {"lut_log2_rows": self.projection.codebook_log2_rows})
        for stream, stride in enumerate((k, ldb)):
            emit("CONFIG", {"stream": stream, "pixel_repeats": 1, "block_stride": dim}, {"byte_stride": stride}, "load")
        emit("CONFIG", {}, {"byte_stride": 2 * packing * n}, "store")
        for col in range(0, n, nc):
            for depth in range(0, k, kt):
                if uses_lut:
                    offset = (col >> self.projection.codebook_log2_rows) * self.projection.codebook_bytes
                    emit("LOOP_WS_CONFIG_LUTS", {"a": buffers.a_lut}, {"b": buffers.b_lut + offset})
                emit("LOOP_WS_CONFIG_SCALES", {"a": buffers.a_scale + depth // SCALE_BLOCK * m},
                     {"b": buffers.b_scale + depth // SCALE_BLOCK * n + col})
                emit("LOOP_WS_CONFIG_SCALE_STRIDES", {"a_stride": m}, {"b_stride": n})
                emit("LOOP_WS_CONFIG_BOUNDS", {}, {"i": m // (packing * dim), "j": nc // (packing * dim), "k": kt // dim})
                emit("LOOP_WS_CONFIG_ADDRS_AB", {"a": buffers.a + depth}, {"b": buffers.b + depth * ldb + col // packing})
                emit("LOOP_WS_CONFIG_ADDRS_DC", {}, {"c": buffers.c + 2 * col if depth + kt == k else 0})
                emit("LOOP_WS_CONFIG_STRIDES_AB", {"a_stride": k}, {"b_stride": ldb})
                emit("LOOP_WS_CONFIG_STRIDES_DC", {}, {"c_stride": n})
                half = 1 + first_loop % 2
                emit("LOOP_WS", {"accumulate": int(depth > 0), "a_half": half, "b_half": half}, {})
                first_loop += 1
        return tuple(cmds)

    def parameters(self):
        """The loop shapes and buffer layout lower() accepts."""
        return {
            "contiguous_operands": True,
            "m_and_n_multiple": self.mesh.dim * self.projection.elements_per_byte,
            "m_and_n_multiple_of_eight": True,
            "k_multiple": SCALE_BLOCK,
            "candidate_blocks": list(CANDIDATE_BLOCKS),
            "scale_layouts": {"a": f"[K/{SCALE_BLOCK}][M]", "b": f"[K/{SCALE_BLOCK}][N]"},
            "double_buffering": "alternate half 1/2 using preceding loop count",
            "buffer_alignment": {"scales_and_luts_bytes": 8, "bf16_output_bytes": 2},
            "loop_storage": {"scratchpad_halves": 2, "accumulator_halves": 2,
                             "scale_elements_per_half": SCALE_ELEMENTS_PER_HALF,
                             "codebook_tables_per_half": self.mesh.codebooks_per_half},
            "row_pitch_bytes": {"a": "K", "b": "N // elements_per_byte", "store": "2 * elements_per_byte * N"},
        }


def scalar_vpu_binding():
    """Bind one BF16 immediate operation per VPU_EXEC, with two live DMA buffers."""
    return {
        "command": "VPU_EXEC",
        "payload": "vpu_exec",
        "register": "rs2",
        "selector": "op",
        "immediate": "immediate",
        "row_count": ("rs1", "rows"),
        "addresses": ("src1", "dst"),
        "opcodes": {"add": VPU_OPS.index("adds"), "multiply": VPU_OPS.index("muls")},
        "live_buffers": 2,
    }


# endregion

# region 4. Compiler-visible software view

BF16_RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16}, "application": {"dtype": "fp32.raw", "bits": 32}}


def projection_loop(isa, *, codebooks=False):
    """The commands of one native loop, in issue order."""
    names = [("configure", "CONFIG"),
             *([("load_activation_codebooks", "MX_LOAD_LUT"), ("bind_weight_codebooks", "LOOP_WS_CONFIG_LUTS")]
               if codebooks else []),
             ("bind_scales", "LOOP_WS_CONFIG_SCALES"), ("bind_scale_strides", "LOOP_WS_CONFIG_SCALE_STRIDES"),
             ("bounds", "LOOP_WS_CONFIG_BOUNDS"), ("operands", "LOOP_WS_CONFIG_ADDRS_AB"),
             ("result", "LOOP_WS_CONFIG_ADDRS_DC"), ("operand_strides", "LOOP_WS_CONFIG_STRIDES_AB"),
             ("result_stride", "LOOP_WS_CONFIG_STRIDES_DC"), ("compute", "LOOP_WS")]
    return tuple((role, Step(isa[name])) for role, name in names)


def matrix_units(cfg, isa, operands):
    def unit(name, tile, equation, retained=(), codebooks=False):
        return MatrixCapability(name, tile, operands, equation, BF16_RESULT, retained=retained,
                                loop=projection_loop(isa, codebooks=codebooks), indexing=PRODUCT_INDEXING)

    single, packed = (cfg.dim,) * 3, (2 * cfg.dim, 2 * cfg.dim, SCALE_BLOCK)
    return (unit("projection", single, "mx_fp8", ("rhs",)), unit("matmul_fp4", packed, "mx_fp4"),
            unit("matmul_fp6_lut", packed, "mx_fp6_lut", codebooks=True))


PROGRAMMING = fenced_queues(
    ingress="rocc_ready_valid",
    store_state=(
        "A store reads the output format and CONFIG_SCALE_MEM state last issued before it: the RTL "
        "applies a CONFIG execute or CONFIG_SCALE_MEM from the host after the older stores that read it "
        "and before the younger ones. The codebook flag is outside this order: a host MX_LOAD_LUT or "
        "MX_LUT_DISABLE changes it when it is dispatched."
    ),
    host_visibility="Fence before host observation. Bind the selected MX hardware and platform completion event.",
)


def target(cfg, isa):
    scratchpad = Memory("scratchpad", cfg.scratchpad_bytes, cfg.dim, cfg.dim, "packed_byte", cfg.scratchpad_banks)
    accumulator = Memory("accumulator", cfg.accumulator_bytes, cfg.accumulator_row_bytes, cfg.bf16_results_per_row, "bf16")
    # LoadController.scala also admits one mesh-wide row of the accumulator type when that is
    # wider than DMA_MAX_BYTES. The spec does not state that type's width, so the bound is
    # DMA_MAX_BYTES alone, which may refuse a legal single accumulator row (see unresolved).
    limit = TransferLimit(DMA_MAX_BYTES, DMA_ALIGNED_TO, DMA_ALIGNED_TO)
    return SoftwareTarget(
        "mx_gemmini", isa, (scratchpad, accumulator),
        matrix_units(cfg, isa, MatrixOperands(scratchpad, None, accumulator)),
        # ReservationStation.scala holds a load only until the loads before it have issued, not finished, so two
        # loads into the same rows may land in either order. A fence, or a command that uses the rows, orders them.
        # It compares local rows only, so a load and a store of the same host bytes need a fence in between.
        (Mover("dma", limit, limit, unordered=("load", "store")),), PROGRAMMING,
        ("The source host profile specifies accumulator row capacity but not its bank partition.",
         "The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.",
         "Native projection uses separate scale and codebook windows per loop half. See "
         "config.py for limits. The physical scale banks do not define the logical window mapping "
         "or arbitration. The minimum tile-storage check covers the matrix data tiles.",
         "The native projection uses hardware-loop instructions. These are description data, not a "
         "new Merlin backend.",
         "Bind the selected MX hardware implementation and memory visibility before claiming device "
         "execution.",
         "The DMA row bound omits the accumulator-type row LoadController.scala also admits; state "
         "the accumulator type's width to widen it."),
        # DIM=16 RTL configuration (ConfigsMx.scala and ScaleFactorMem.scala).
        # The loop owns placement within this storage. This describes physical banks.
        extra={"storage_resources": {"scale_memory": {"bytes": 16 * 1024, "banks": 8, "row_bytes": 16,
                                                      "rtl_fact": "storage.ScalingFactorMem.subs"}}},
    )

# endregion

# region 5. Rocket VPU profile

PROFILE_SCHEMA = "mx_gemmini.target_profile.v2"
PINNED_SOURCES = ("src/main/scala/gemmini/GemminiISA.scala", "src/main/scala/gemmini/vpu/Vpu.scala")


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _maximum(field):
    return field.get("maximum", (1 << field["width"]) - 1)


def bind_scalar_vpu(record, cfg, profile):
    """Select the DIM16 Rocket VPU ABI supported by the placed backend."""
    if (not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA
            or profile.get("transport") != "rocket_rocc"
            or profile.get("qualification") != "structural_unqualified"
            or not isinstance(profile.get("name"), str) or not profile["name"]):
        raise ValueError("expected a source-bound MX Rocket VPU profile v2")
    geometry, resources = (profile.get(name, {}) for name in ("geometry", "resources"))
    if not isinstance(geometry, dict) or not isinstance(resources, dict):
        raise ValueError("MX VPU profile requires geometry and resource records")
    expected = {"mesh_rows": cfg.dim, "mesh_columns": cfg.dim, "tile_rows": 1, "tile_columns": 1}
    if cfg.dim != 16 or geometry != expected or resources.get("vpu") is not True:
        raise ValueError("MX scalar compiler requires the DIM16 Rocket VPU geometry")
    scratchpad = record["sw"]["memories"]["scratchpad"]
    vpu = resources.get("vpu_config")
    if (not isinstance(vpu, dict) or type(vpu.get("units")) is not int or vpu["units"] < 1
            or resources.get("scratchpad_bytes") != scratchpad["bytes"]
            or resources.get("scratchpad_banks") != scratchpad["banks"]
            or resources.get("accumulator_bytes") != record["sw"]["memories"]["accumulator"]["bytes"]):
        raise ValueError("MX VPU profile and selected design disagree on storage or VPU resources")
    provenance = profile.get("source")
    if (not isinstance(provenance, dict) or not all(
        isinstance(revision := provenance.get(name), str) and len(revision) == 40
        and all(char in "0123456789abcdef" for char in revision)
        for name in ("gemmini_revision", "mxgen_revision")
    )):
        raise ValueError("MX VPU profile requires pinned Gemmini and MxGen revisions")
    hashes = provenance.get("sha256")
    if not isinstance(hashes, dict) or any(not _is_sha256(hashes.get(path)) for path in PINNED_SOURCES):
        raise ValueError("MX VPU profile lacks pinned RTL decoder and VPU sources")

    arithmetic = SCALAR_VPU_ARITHMETIC
    if arithmetic["format"] != BF16:
        raise ValueError("MX scalar VPU arithmetic requires BF16")
    binding = scalar_vpu_binding()
    payload = next((form for row in record["isa"]["instructions"] if row["id"] == binding["command"]
                    for form in row.get("payloads", ()) if form["name"] == binding["payload"]), None)
    if payload is None:
        raise ValueError("MX scalar VPU binding requires the selected instruction payload")
    fields = {(reg["register"], field["name"]): field
              for reg in payload["registers"] for field in reg["fields"]}
    addr_register, _ = binding["row_count"]
    limits = [1 + _maximum(fields[addr_register, address]) for address in binding["addresses"]]
    row_bytes = cfg.vector_lanes * (BF16.bits // 8)
    if row_bytes != cfg.dim or row_bytes * cfg.scratchpad_rows != scratchpad["bytes"]:
        raise ValueError("BF16 vector lanes do not occupy exactly one selected scratchpad row")
    # A transfer covers one mesh tile or a final partial tile, starting at a
    # tile-aligned local row. Bank sizes must be integral tiles, so no DMA
    # command straddles a bank. Two disjoint tile-aligned buffers cover both
    # independent materialization and ping-pong through the grouped chain.
    capacity = min(resources["scratchpad_bytes"] // row_bytes, *limits)
    bank_rows, leftover = divmod(capacity, resources["scratchpad_banks"])
    if leftover or bank_rows % cfg.dim:
        raise ValueError("scratchpad banks do not contain whole scalar DMA tiles")
    max_rows = min(_maximum(fields[binding["row_count"]]),
                   capacity // (cfg.dim * binding["live_buffers"]) * cfg.dim)
    if max_rows < 1:
        raise ValueError("MX scalar buffers do not fit the selected scratchpad")
    record["nums"]["elementwise"] = {"scalar_bf16": {
        "format": "bf16", "rounding": arithmetic["rounding"], "operations": list(arithmetic["operations"]),
    }}
    record["sw"]["elementwise_mappings"] = {"vpu_scalar": {
        "semantics": "scalar_bf16", "columns": cfg.vector_lanes, "max_rows": max_rows,
        "instruction": {
            "id": binding["command"], "payload": binding["payload"], "register": binding["register"],
            "selector": binding["selector"], "immediate": binding["immediate"],
            "rows": list(binding["row_count"]), "opcodes": binding["opcodes"],
        },
    }}
    config = record["config"]
    config["parameters"] = {**config["parameters"], "mx_vpu_profile": {
        "name": profile["name"], "sha256": hashlib.sha256(canonical(profile) + b"\n").hexdigest(),
    }}
    record["sw"]["configuration"] = config["parameters"]
    record["isa"]["configuration_sha256"] = configuration_digest(config)

# endregion


# Physical transfer and launch equations.
v = Symbols()  # Names resolved against the active command, ISA settings and earlier equations.
sw, size = v.sw, v.bytes
dim = sw.mesh_dim
D = v.DIM
OFFSET_LIMIT = Formula.constant(1) << 32
ADDRESS_LIMIT = Formula.constant(1) << 40
load, store = v.CONFIG_CMD.load, v.CONFIG_CMD.store
scales = v.CONFIG_SCALE_MEM


def _geometry():
    return dict(
        DIM=dim, dma_bytes=str(DMA_MAX_BYTES), addr_bits="40", acc_bytes=v.config.ACCUMULATOR_ROW_BYTES // v.DIM
    )


def _blocks():
    def capacity(width):
        return maximum(v.dma_bytes // (v.DIM * width), 1)

    return dict(block_len=capacity(size.operand), block_len_acc=capacity(v.acc_bytes))


def _readout(*, split):
    """A stride-only update retains the previous execution mode."""
    cfg = v.CONFIG_CMD.execute.strides_only0

    def quad(fmt, alt):
        direct = all_of(fmt == layouts.MX_FP6, negate(v.uselut))
        return all_of(any_of(fmt != layouts.MX_FP8, alt), negate(direct))

    mode = dict(
        fmt_a=cfg.a_format,
        fmt_w=cfg.b_format,
        alt=cfg.alt_format,
        uselut=cfg.lut,
        alt_w=(cfg.alt_format + cfg.weight_alt_xor) % 2,
        out_format=cfg.out_format,
        act_quad=quad(v.fmt_a, v.alt),
        weight_quad=quad(v.fmt_w, v.alt_w),
        bf16=v.out_format == FULL_PRECISION,
        beat=(1 + v.bf16) * dim * size.bf16,
    )
    if split:
        mode["apart"] = any_of(
            v.bf16,
            all_of(v.out_format == layouts.MX_FP8, negate(v.alt)),
            all_of(v.out_format == layouts.MX_FP6, negate(v.uselut)),
        )
    return dict(mode, S=store.byte_stride)


def _scale_walk():
    rows, cols = v.scale_tiles_i, v.scale_tiles_j
    groups = cols * (1 + v.weight_quad) * dim // sw.scale_block
    return dict(
        walk_rows=(1 - v.act_quad) * ceil_div(rows, 2) + v.act_quad * rows,
        walk_bytes=maximum(groups * v.walk_rows * 2 * dim, cols // 2 * rows * dim),
    )


def _configured_scales():
    return dict(scale_base=scales.dram, scale_tiles_i=scales.i, scale_tiles_j=scales.j, **_scale_walk())


def _block_storage(pointwise):
    """Direct tiled launches with paired code and scale banks."""

    def operation(action, requires=None, **fields):
        return {"action": action, "fields": fields, "requires": requires or {}}

    execute = {
        "execute." + key: [0]
        for key in (
            "strides_only",
            "lut",
            "alt_format",
            "weight_alt_xor",
            "a_format",
            "b_format",
            "transpose_a",
            "transpose_b",
            "activation",
        )
    }
    execute.update({"execute." + key: [1] for key in ("ws", "a_stride", "c_stride")})
    config = operation("configuration")
    return {
        "accumulator_group": 2,
        "accumulator_bits": 64,
        "dma_alignment": 32,
        "format": "fp8.e4m3.raw",
        "encoding": "E4M3",
        "scale_encoding": "E8M0",
        "config_code": 0,
        "outputs": {str(layouts.MX_FP8): "tiled E4M3", str(layouts.FULL_PRECISION): "BF16"},
        "left_base": "A_spad",
        "right_end": "B_spad_end",
        "product_stage": "PRELOAD_CMD",
        "unused_addresses": ["A_lut", "B_lut", "A_scale", "B_scale"],
        "commands": {
            "CONFIG_CMD": {
                "forms": {
                    "load": config,
                    "store": config,
                    "execute": operation("configure", execute, output="execute.out_format"),
                }
            },
            "CONFIG_SCALE_MEM": operation(
                "select",
                {"managed": [0], "act_in_place": [0]},
                i="i",
                j="j",
                k="k",
                left="act_half",
                right="weight_half",
                resident="resident",
            ),
            "LOOP_WS_CONFIG_SPAD_AB": config,
            "LOOP_WS_CONFIG_BOUNDS": config,
            "FLUSH_CMD": operation("reset"),
            "LOAD_CMD": operation("codes", base="destination_row"),
            "MX_LOAD_SCALES": operation(
                "scales", gated="gated", destination="destination", width="row_bytes", select="select"
            ),
            "STORE_CMD": operation("readout", width="source_columns", base="source_row", rows="source_rows"),
            "LOOP_WS": operation(
                "product",
                {
                    "skip_stages": [7],
                    "spad_only": [1],
                    "transpose_a": [0],
                    "transpose_b": [0],
                    "activation": [0],
                    "full_c": [0],
                    "resadd": [0],
                },
                destination="c_spad_row",
                advance="inc_acc_address",
                accumulate="accumulate",
                tiled="reuse_tiled",
            ),
            "VPU_EXEC": pointwise,
            "SPAD_REQUANT": operation("requantize", tiled="tiled", m="m", n="n", resident="resident"),
        },
    }


def _loop_ws():
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    ab, dc = v.LOOP_WS_CONFIG_ADDRS_AB, v.LOOP_WS_CONFIG_ADDRS_DC
    ab_pitch, dc_pitch = v.LOOP_WS_CONFIG_STRIDES_AB, v.LOOP_WS_CONFIG_STRIDES_DC
    return dict(
        resets=clear_fields(
            LOOP_WS_CONFIG_SCALES="a b",
            LOOP_WS_CONFIG_LUTS="a b",
            LOOP_WS_CONFIG_KMIX="alt direct_fp6",
            LOOP_WS_CONFIG_KMIX_A="alt direct_fp6",
            LOOP_WS_CONFIG_KMASK="low64 high64",
        ),
        source="LoopMatmul.scala (gemmini 6ef699ba)",
        slots=2,
        values=dict(
            **_geometry(),
            T=maximum(sw.scale_block // D, 1),
            I=bounds.i,
            J=bounds.j,
            K=bounds.k,
            pad_I=bounds.pad_i % D,
            pad_J=bounds.pad_j % D,
            pad_K=bounds.pad_k % D,
            A=ab.a,
            A_spad=v.LOOP_WS_CONFIG_SPAD_AB.a,
            B_spad_end=v.LOOP_WS_CONFIG_SPAD_AB.b,
            B=ab.b,
            D=dc.d,
            C=dc.c,
            A_stride=ab_pitch.a_stride,
            B_stride=ab_pitch.b_stride,
            D_stride=dc_pitch.d_stride,
            C_stride=dc_pitch.c_stride,
            A_scale=v.LOOP_WS_CONFIG_SCALES.a,
            B_scale=v.LOOP_WS_CONFIG_SCALES.b,
            A_scale_stride=v.LOOP_WS_CONFIG_SCALE_STRIDES.a_stride,
            B_scale_stride=v.LOOP_WS_CONFIG_SCALE_STRIDES.b_stride,
            A_lut=v.LOOP_WS_CONFIG_LUTS.a,
            B_lut=v.LOOP_WS_CONFIG_LUTS.b,
            kmix=v.LOOP_WS_CONFIG_KMIX,
            akmix=v.LOOP_WS_CONFIG_KMIX_A,
            skip_A=bits(v.skip_stages, 0, 1),
            skip_B=bits(v.skip_stages, 1, 1),
            skip_D=bits(v.skip_stages, 2, 1),
            skip_ex=bits(v.skip_stages, 3, 1),
            skip_store=bits(v.skip_stages, 4, 1),
            **_readout(split=True),
            narrow_act=any_of(v.act_quad, v.A_lut != 0),
            narrow_type=any_of(v.weight_quad, v.B_lut != 0),
            shared=all_of(negate(v.narrow_act), negate(v.narrow_type)),
            ipair=negate(v.narrow_act),
            pair=negate(v.narrow_type),
            iter_I=v.ipair * ((v.I + 1) // 2) + (1 - v.ipair) * v.I,
            iter_J=v.pair * ((v.J + 1) // 2) + (1 - v.pair) * v.J,
            st_pad_I=(bounds.pad_i + v.ipair * (v.I % 2) * D) % (2 * D),
            pair_pad=v.pair * (v.J % 2) * D // 2,
            rows_full=(1 + v.ipair) * D,
            rows_last=v.rows_full - v.st_pad_I,
            last_col_full=v.pad_J + v.pair_pad == 0,
            quad_nd=v.pair * v.J + (1 - v.pair) * 2 * v.J,
            C_row_tile=(
                v.full_c * 2 * D * v.C_stride
                + (1 - v.full_c) * (v.bf16 * 4 * D * v.C_stride + (1 - v.bf16) * v.quad_nd * D)
            ),
            C_col_tile=v.full_c * D * D // 2 + (1 - v.full_c) * (v.bf16 * 4 * D + (1 - v.bf16) * D // 8),
            tag_paired=any_of(all_of(v.weight_quad, negate(v.act_quad)), v.shared),
            tag_split=any_of(v.act_quad, v.weight_quad, v.shared),
            P=(1 + v.tag_paired) * v.S,
            layernorm=any_of(v.activation == 2, v.activation == 4),
            **_blocks(),
            A_blocks=minimum(v.transpose_a * v.I + (1 - v.transpose_a) * v.K, v.block_len),
            B_blocks=minimum(v.transpose_b * v.K + (1 - v.transpose_b) * v.J, v.block_len),
            D_blocks=minimum(v.J, v.low_d * v.block_len + (1 - v.low_d) * v.block_len_acc),
            loads_A=all_of(v.A != 0, negate(v.skip_A)),
            loads_B=all_of(v.B != 0, negate(v.skip_B)),
            loads_D=all_of(v.D != 0, negate(v.skip_D)),
            executes=negate(v.skip_ex),
            scale_managed=v.A_scale != 0,
            A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
            stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
            stores_spad=all_of(negate(v.skip_store), v.spad_only),
            byte_codes=any_of(
                all_of(v.out_format == 1, negate(v.uselut)), all_of(v.out_format == 0, negate(v.alt), UNKNOWN)
            ),
            tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes),
            G=bits(scales.lut_log2_rows, 0, 5),
            lut_bits_a=6 * all_of(v.fmt_a == 1, v.uselut) + 8 * (1 - all_of(v.fmt_a == 1, v.uselut)),
            lut_bits_b=6 * all_of(v.fmt_w == 1, v.uselut) + 8 * (1 - all_of(v.fmt_w == 1, v.uselut)),
            act_books=v.I * D << v.narrow_act >> v.G,
            weight_books=(
                maximum(v.J * D << v.narrow_type >> v.G, 1)
                * (v.lut_per_k_block * (v.K // v.T) + (1 - v.lut_per_k_block))
            ),
            scale_rows=maximum(bits(v.K // v.T, 0, 8), 1),
            A_scale_row=(v.I << v.narrow_act) * D // 8 * 8,
            B_scale_row=(v.J << v.narrow_type) * D // 8 * 8,
            scale_base=(1 - all_of(v.scale_managed, v.executes)) * scales.dram,
            scale_tiles_i=(
                all_of(v.scale_managed, v.executes) * bits(v.I, 0, 9)
                + (1 - all_of(v.scale_managed, v.executes)) * scales.i
            ),
            scale_tiles_j=(
                all_of(v.scale_managed, v.executes) * bits(v.J, 0, 9)
                + (1 - all_of(v.scale_managed, v.executes)) * scales.j
            ),
            **_scale_walk(),
        ),
        shape=[v.I, v.J, v.K, v.pad_I, v.pad_J, v.pad_K],
        addresses=[v.A_spad, v.B_spad_end, v.A, v.B, v.C, v.D, v.A_scale, v.B_scale, v.A_lut, v.B_lut],
        strides=[v.A_stride, v.B_stride, v.C_stride, v.D_stride, v.A_scale_stride, v.B_scale_stride],
        unrolls_when=all_of(
            v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix), negate(v.layernorm)
        ),
        unrolls_to=dict(
            MX_LOAD_SCALES=v.A_scales_loaded + v.scale_managed,
            MX_LOAD_LUT=(v.A_lut != 0) + (v.B_lut != 0),
            LOAD_CMD=(
                v.loads_A
                * (
                    v.transpose_a * ceil_div(v.I, v.A_blocks) * v.K
                    + (1 - v.transpose_a) * v.I * ceil_div(v.K, v.A_blocks)
                )
            ),
            LOAD2_CMD=(
                v.loads_B
                * (
                    v.transpose_b * v.J * ceil_div(v.K, v.B_blocks)
                    + (1 - v.transpose_b) * ceil_div(v.J, v.B_blocks) * v.K
                )
            ),
            LOAD3_CMD=v.loads_D * v.I * ceil_div(v.J, v.D_blocks),
            CONFIG_SCALE_MEM=v.executes * v.scale_managed,
            PRELOAD_CMD=v.executes * v.I * v.J * v.K,
            COMPUTE_AND_FLIP_CMD=v.executes * v.J * v.K,
            COMPUTE_AND_STAY_CMD=v.executes * (v.I - 1) * v.J * v.K,
            STORE_CMD=v.stores_C * v.iter_I * v.iter_J,
            STORE_SPAD_CMD=v.stores_spad * v.iter_J * (v.iter_I + v.tsplit * (v.iter_I - 1 + (v.st_pad_I < D))),
        ),
        overwrites={
            "CONFIG_SCALE_MEM": all_of(v.executes, v.scale_managed),
            "CONFIG_CMD.norm": all_of(v.stores_C, v.layernorm),
        },
    )


def _loop_conv_ws():
    shape, kernel, padding = v.LOOP_CONV_WS_CONFIG_1, v.LOOP_CONV_WS_CONFIG_2, v.LOOP_CONV_WS_CONFIG_3
    strides, arrays, io = v.LOOP_CONV_WS_CONFIG_4, v.LOOP_CONV_WS_CONFIG_5, v.LOOP_CONV_WS_CONFIG_6
    return dict(
        source="LoopConv.scala (gemmini 6ef699ba)",
        slots=2,
        values=dict(
            **_geometry(),
            batch_size=shape.batch,
            in_rows=shape.input_rows,
            in_channels=shape.input_channels,
            out_channels=shape.output_channels,
            out_rows=shape.output_rows,
            out_cols=shape.output_columns,
            stride=shape.stride,
            padding=shape.padding,
            kernel_dim=kernel.kernel_size,
            pochs=kernel.channels,
            batches=kernel.batches,
            lpad=padding.left_pad,
            kchs=padding.kernel_channels,
            kcols=padding.kernel_cols,
            krows=padding.kernel_rows,
            in_cols=padding.input_cols,
            dpad=padding.down_pad,
            upad=padding.up_pad,
            rpad=padding.right_pad,
            orows=strides.output_rows,
            ocols=strides.output_cols,
            out_stride=strides.output_stride,
            weight_stride=strides.weight_stride,
            in_stride=strides.input_stride,
            weights=arrays.weights,
            output=arrays.output,
            bias=io.bias,
            input=io.input,
            kernel_dilation=strides.kernel_dilation,
            **_readout(split=True),
            **_configured_scales(),
            paired=negate(v.act_quad),
            P=(1 + v.paired) * v.S,
            irows_unpadded=v.orows * v.stride
            + v.krows
            + (v.kernel_dilation - 1) * (v.krows - 1)
            - 1
            - v.upad
            - v.dpad,
            icols_unpadded=v.ocols * v.stride
            + v.kcols
            + (v.kernel_dilation - 1) * (v.kcols - 1)
            - 1
            - v.lpad
            - v.rpad,
            **_blocks(),
            pixels_per_row_eff=maximum(v.pixels_per_row, 1),
            bias_och_step=minimum(v.pochs, v.block_len_acc * D),
            weight_och_step=minimum(v.pochs, v.block_len * D),
            weight_loads=(ceil_div(v.pochs, v.weight_och_step) * v.krows * v.kcols * ceil_div(v.kchs, D)),
            new_weights=(
                ceil_div(v.pochs, D) * v.krows * ceil_div(v.kcols, v.pixels_per_row_eff) * ceil_div(v.kchs, D)
            ),
            matmuls=v.new_weights * v.batches * v.orows * ceil_div(v.ocols, D),
            last_pixels=v.ocols % D,
        ),
        shape=[
            v.batch_size,
            v.in_rows,
            v.in_cols,
            v.in_channels,
            v.out_rows,
            v.out_cols,
            v.out_channels,
            v.kernel_dim,
            v.stride,
            v.padding,
            v.batches,
            v.orows,
            v.ocols,
            v.pochs,
            v.krows,
            v.kcols,
            v.kchs,
        ],
        addresses=[v.input, v.weights, v.bias, v.output],
        strides=[v.in_stride, v.weight_stride, v.out_stride],
        unrolls_when=(
            all_of(v.batches > 0, v.orows > 0, v.ocols > 0, v.pochs > 0, v.krows > 0, v.kcols > 0, v.kchs > 0)
        ),
        unrolls_to=dict(
            LOAD2_CMD=(v.weights != 0) * v.weight_loads,
            LOAD3_CMD=(
                (v.bias != 0) * v.batches * v.orows * ceil_div(v.ocols, D) * ceil_div(v.pochs, v.bias_och_step)
            ),
            PRELOAD_CMD=v.matmuls,
            COMPUTE_AND_FLIP_CMD=v.new_weights,
            COMPUTE_AND_STAY_CMD=v.matmuls - v.new_weights,
            STORE_CMD=((v.output != 0) * v.batches * v.orows * ceil_div(v.ocols, D) * ceil_div(v.pochs, D)),
            CONFIG_CMD=(v.bias != 0) + (v.input != 0) + (v.weights != 0),
        ),
        overwrites={"CONFIG_CMD.load": any_of(v.bias != 0, v.input != 0, v.weights != 0)},
    )


def _matrix_inputs():
    """A and bias trim the last row group. B always fetches full row groups."""

    def panels(
        name, base, stride, blocks, bank, rows, cols, row_pad, col_pad, enabled, width, *, trim=True, guard=None
    ):
        pitch = stride * v.DIM * width
        last = (rows - 1) * stride + (cols - 1) // blocks * blocks
        fits = last * v.DIM * width < OFFSET_LIMIT
        row_size = (cols * v.DIM - col_pad) * width
        yield region(
            name,
            base,
            row_size,
            rows=v.DIM,
            when=enabled,
            row_stride=bank.byte_stride,
            repeat=[[rows - 1 if trim else rows, pitch]],
            requires=all_of(guard, fits) if guard is not None else fits,
        )
        if trim:
            yield region(
                name + " last row tile",
                base + (rows - 1) * stride * v.DIM * width,
                row_size,
                rows=v.DIM - row_pad,
                when=enabled,
                row_stride=bank.byte_stride,
                requires=guard,
            )

    i, j, k = v.I, v.J, v.K
    for transposed in (False, True):
        suffix = " transposed" if transposed else ""
        rows, cols = (k, i) if transposed else (i, k)
        pads = (v.pad_K, v.pad_I) if transposed else (v.pad_I, v.pad_K)
        yield from panels(
            "A" + suffix,
            v.A,
            v.A_stride,
            v.A_blocks,
            load.stream0,
            rows,
            cols,
            *pads,
            all_of(v.loads_A, v.transpose_a if transposed else negate(v.transpose_a)),
            size.operand,
        )
    for transposed in (False, True):
        suffix = " transposed" if transposed else ""
        rows, cols = (j, k) if transposed else (k, j)
        pads = (v.pad_J, v.pad_K) if transposed else (v.pad_K, v.pad_J)
        yield from panels(
            "B" + suffix,
            v.B,
            v.B_stride,
            v.B_blocks,
            load.stream1,
            rows,
            cols,
            *pads,
            all_of(v.loads_B, v.transpose_b if transposed else negate(v.transpose_b)),
            size.operand,
            trim=False,
        )
    yield from panels(
        "D",
        v.D,
        v.D_stride,
        v.D_blocks,
        load.stream2,
        i,
        j,
        v.pad_I,
        v.pad_J,
        v.loads_D,
        v.low_d * size.operand + (1 - v.low_d) * v.acc_bytes,
        guard=v.low_d == load.stream2.shrunk,
    )


def _paired_rows(paired, count, second):
    half = count // 2 if second else ceil_div(count, 2)
    return paired * half + (1 - paired) * count


def _matrix_outputs():
    """An odd paired group issues one fewer second beat."""
    end = (v.iter_I - 1) * v.C_row_tile + (v.iter_J - 1) * v.C_col_tile
    fits = all_of(
        v.st_pad_I < v.rows_full,
        v.pad_J + v.pair_pad < v.DIM,
        v.C < 1 << v.addr_bits,
        v.C_stride < 1 << v.addr_bits,
        store.pool_size == 0,
        end < OFFSET_LIMIT,
    )
    for second in (False, True):
        for last in (False, True):
            label = "C last row tile" if last else "C"
            address = v.C + (v.iter_I - 1) * v.C_row_tile if last else v.C
            rows = v.rows_last if last else v.rows_full
            when = v.stores_C
            if second:
                label += ", second beats" if last else " second beats"
                address += v.P // 2
                when = all_of(when, v.tag_split, v.apart)
            repeat = [[v.iter_J - 1 + v.last_col_full if second else v.iter_J, v.C_col_tile]]
            if not last:
                repeat.append([v.iter_I - 1, v.C_row_tile])
            yield region(
                label,
                address,
                v.beat,
                when=when,
                repeat=repeat,
                row_stride=v.P,
                rows=_paired_rows(v.tag_paired, rows, second),
                requires=fits if not last and not second else None,
            )


def _scale_words(when):
    return region("requantizer scales", v.scale_base, (v.walk_bytes + 31) // 32 * 32, when=when)


def _output_beats():
    """Split the last spatial block and model the odd row of a paired transfer."""
    for second in (False, True):
        for tail in (False, True):
            title = "output last pixel block" if tail else "output"
            base = v.output + v.ocols // v.DIM * v.DIM * v.out_stride if tail else v.output
            n = v.last_pixels if tail else v.DIM
            dims = [[v.batches, v.out_rows * v.out_cols * v.out_stride], [v.orows, v.out_cols * v.out_stride]]
            if not tail:
                dims.append([v.ocols // v.DIM, v.DIM * v.out_stride])
            if second:
                title += ", second beats" if tail else " second beats"
                base += v.P // 2
            dims.append([v.pochs // v.DIM if second else ceil_div(v.pochs, v.DIM), v.DIM])
            yield region(
                title,
                base,
                v.beat,
                repeat=dims,
                when=v.apart if second else None,
                rows=_paired_rows(v.paired, n, second),
                row_stride=v.P,
            )


def _memory_writes():
    return dict(
        STORE_CMD=footprint(
            region(
                "scratchpad rows",
                v.host_address,
                v.c,
                when=negate(v.from_acc),
                requires=v.c <= 64,
                rows=v.n,
                row_stride=v.S,
            ),
            region(
                "accumulator rows",
                v.host_address,
                v.beat,
                when=v.from_acc,
                requires=all_of(v.c >= 1, v.c <= sw.mesh_dim),
                rows=v.paired * ((v.n + 1) // 2) + (1 - v.paired) * v.n,
                row_stride=v.P,
            ),
            region(
                "accumulator rows, second beats",
                v.host_address + v.P // 2,
                v.beat,
                when=all_of(v.from_acc, v.c == sw.mesh_dim, v.apart),
                rows=v.paired * (v.n // 2) + (1 - v.paired) * v.n,
                row_stride=v.P,
            ),
            _scale_words(all_of(v.from_acc, negate(v.bf16))),
            requires=store.pool_size == 0,
            values=dict(
                from_acc=v.source_is_accumulator,
                n=v.source_rows,
                c=v.source_columns,
                **_readout(split=True),
                **_configured_scales(),
                paired=negate(v.act_quad),
                P=(1 + v.paired) * v.S,
            ),
        ),
        STORE_SPAD_CMD=footprint(
            _scale_words(all_of(v.from_acc, negate(v.bf16))),
            values=dict(from_acc=v.source_is_accumulator, **_readout(split=False), **_configured_scales()),
        ),
        SPAD_REQUANT=footprint(
            region(
                "scales [group][row]",
                v.scale_dram,
                v.m,
                when=all_of(v.n % sw.scale_block == 0, v.m * (v.n // sw.scale_block) % 32 == 0),
                rows=v.n // sw.scale_block,
                row_stride=v.m,
            ),
            region(
                "scale DMA byte bound",
                v.scale_dram,
                (v.m * v.n // sw.scale_block + 31) // 32 * 32,
                when=any_of(v.n % sw.scale_block != 0, v.m * (v.n // sw.scale_block) % 32 != 0),
            ),
            when=all_of(v.m != 0, v.n >= sw.scale_block),
            requires=v.scale_dram % 32 == 0,
        ),
        LOOP_WS=footprint(
            *_matrix_outputs(),
            _scale_words(all_of(any_of(v.stores_C, v.stores_spad), negate(v.bf16))),
            requires=all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm)),
        ),
        LOOP_CONV_WS=footprint(
            *_output_beats(),
            _scale_words(negate(v.bf16)),
            when=v.output != 0,
            requires=(
                all_of(
                    v.batches > 0,
                    v.pochs > 0,
                    v.orows > 0,
                    v.ocols > 0,
                    v.output < 1 << v.addr_bits,
                    store.pool_size == 0,
                    (
                        (v.batches - 1) * v.out_rows * v.out_cols
                        + (v.orows - 1) * v.out_cols
                        + (v.ocols - 1) // D * D
                    )
                    * v.out_stride
                    + (v.pochs - 1) // D * D
                    < OFFSET_LIMIT,
                )
            ),
        ),
    )


def _memory_reads():
    return dict(
        LOAD_CMD=footprint(
            region(
                "scratchpad tile",
                v.host_address,
                v.destination_columns * size.operand,
                rows=v.destination_rows,
                row_stride=load.stream0.byte_stride,
            ),
            requires=(
                all_of(
                    negate(v.destination_is_accumulator),
                    negate(v.destination_accumulate),
                    negate(v.destination_garbage),
                    load.stream0.pixel_repeats == 1,
                    v.destination_rows > 0,
                    v.destination_rows <= sw.mesh_dim,
                    v.destination_columns > 0,
                    v.destination_columns <= sw.mesh_dim,
                    v.host_address > 0,
                    v.host_address + (v.destination_rows - 1) * load.stream0.byte_stride + v.destination_columns
                    <= ADDRESS_LIMIT,
                )
            ),
        ),
        MX_LOAD_SCALES=footprint(
            region(
                "E8M0 scale DMA",
                v.dram,
                v.row_bytes // 8 * 8,
                rows=maximum(v.rows, 1),
                row_stride=v.pitch + (v.pitch == 0) * (v.row_bytes // 8 * 8),
            ),
            requires=(
                all_of(
                    v.dram % 8 == 0,
                    v.pitch % 8 == 0,
                    v.destination % 8 == 0,
                    v.row_bytes >= 8,
                    v.dram + (maximum(v.rows, 1) - 1) * maximum(v.pitch, v.row_bytes) + v.row_bytes
                    <= ADDRESS_LIMIT,
                )
            ),
        ),
        LOOP_WS=footprint(
            *_matrix_inputs(),
            region(
                "A scales",
                bits(v.A_scale, 0, 40),
                v.A_scale_row,
                when=v.A_scales_loaded,
                rows=v.scale_rows,
                row_stride=bits(v.A_scale_stride, 0, 24) + (bits(v.A_scale_stride, 0, 24) == 0) * v.A_scale_row,
            ),
            region(
                "B scales",
                bits(v.B_scale, 0, 40),
                v.B_scale_row,
                when=v.scale_managed,
                rows=v.scale_rows,
                row_stride=bits(v.B_scale_stride, 0, 24) + (bits(v.B_scale_stride, 0, 24) == 0) * v.B_scale_row,
            ),
            region(
                "activation codebooks",
                v.A_lut,
                (v.act_books * 2 * v.lut_bits_a + 7) // 8 * 8,
                when=v.A_lut != 0,
                requires=(v.act_books * 2 * v.lut_bits_a + 7) // 8 < 128,
            ),
            region(
                "weight codebooks",
                v.B_lut,
                (v.weight_books * 2 * v.lut_bits_b + 7) // 8 * 8,
                when=v.B_lut != 0,
                requires=(v.weight_books * 2 * v.lut_bits_b + 7) // 8 < 128,
            ),
            requires=(
                all_of(
                    v.I > 0,
                    v.J > 0,
                    v.K > 0,
                    negate(v.resadd),
                    negate(v.kmix),
                    negate(v.akmix),
                    any_of(v.skip_A, v.A < 1 << v.addr_bits),
                    any_of(v.skip_B, v.B < 1 << v.addr_bits),
                    any_of(v.skip_D, v.D < 1 << v.addr_bits),
                )
            ),
        ),
        LOOP_CONV_WS=footprint(
            region(
                "input",
                v.input,
                v.kchs * size.operand,
                when=v.input != 0,
                requires=(
                    all_of(
                        negate(v.downsample),
                        v.irows_unpadded > 0,
                        v.icols_unpadded > 0,
                        v.kchs > 0,
                        (
                            (
                                (v.batches - 1) * v.in_rows * v.in_cols
                                + (v.irows_unpadded - 1) * v.in_cols
                                + v.icols_unpadded
                                - 1
                            )
                            * v.in_stride
                            + v.kchs
                            - 1
                        )
                        * size.operand
                        < OFFSET_LIMIT,
                    )
                ),
                repeat=[
                    [v.batches, v.in_rows * v.in_cols * v.in_stride * size.operand],
                    [v.irows_unpadded, v.in_cols * v.in_stride * size.operand],
                ],
                rows=v.icols_unpadded,
                row_stride=v.in_stride * size.operand,
            ),
            region(
                "weights",
                v.weights,
                v.pochs * size.operand,
                when=all_of(v.weights != 0, negate(v.depthwise)),
                repeat=[
                    [v.krows, v.kernel_dim * v.in_channels * v.weight_stride * size.operand],
                    [v.kcols, v.in_channels * v.weight_stride * size.operand],
                ],
                rows=v.kchs,
                row_stride=v.weight_stride * size.operand,
            ),
            region(
                "weights depthwise",
                v.weights,
                minimum(v.pochs, v.block_len * D) * size.operand,
                when=all_of(v.weights != 0, v.depthwise),
                repeat=[[v.krows, v.kernel_dim * size.operand], [v.kcols, size.operand]],
                rows=minimum(D, v.kchs),
                row_stride=size.operand,
            ),
            region("bias", v.bias, v.pochs * v.acc_bytes, when=all_of(v.bias != 0, negate(v.no_bias))),
            requires=(
                all_of(
                    v.batches > 0,
                    v.pochs > 0,
                    v.input < 1 << v.addr_bits,
                    v.weights < 1 << v.addr_bits,
                    v.bias < 1 << v.addr_bits,
                )
            ),
        ),
    )


def _row_effects(vector_effect):
    def rows(base, count, width=sw.mesh_dim):
        return [dict(memory="vpu_scratchpad", row=base, rows=count, columns=width)]

    return dict(
        CONFIG_CMD={},
        CONFIG_SCALE_MEM={},
        LOOP_WS_CONFIG_BOUNDS={},
        LOOP_WS_CONFIG_SPAD_AB={},
        LOOP_WS=dict(scope="operand_only"),
        MX_LOAD_SCALES=dict(scope="operand_only"),
        LOAD_CMD=dict(
            requires=all_of(
                negate(v.destination_is_accumulator),
                negate(v.destination_accumulate),
                negate(v.destination_garbage),
                load.stream0.pixel_repeats == 1,
                v.destination_rows <= sw.mesh_dim,
            ),
            writes=rows(v.destination_row, v.destination_rows, v.destination_columns),
            copy_fields=[load.stream0.byte_stride, load.stream0.shrunk, load.stream0.scale],
        ),
        STORE_CMD=dict(
            requires=all_of(
                negate(v.source_is_accumulator),
                negate(v.source_garbage),
                store.pool_stride == 0,
                store.pool_size == 0,
            ),
            reads=rows(v.source_row, v.source_rows, v.source_columns),
        ),
        VPU_EXEC=vector_effect,
        SPAD_REQUANT=dict(
            requires=all_of(
                negate(v.fp4),
                negate(v.fp6),
                negate(v.alt),
                negate(v.lut),
                v.m > 0,
                v.m % sw.mesh_dim == 0,
                v.n >= sw.scale_block,
                v.n % sw.scale_block == 0,
            ),
            scope="operand_only",
            reads=rows(v.src, v.m * v.n * size.bf16 // sw.mesh_dim),
            writes=rows(v.dst, v.m * v.n // sw.mesh_dim),
        ),
    )


def command_binding(isa):
    selector = rocc.word(config.ROCC_OPCODE).selector
    (form,) = next(op for op in isa.ISA if op["id"] == "VPU_EXEC")["payloads"]
    vector_effect, guards, scalar = immediate_rows(
        form["cases"],
        memories={"scratchpad": "vpu_scratchpad"},
        row_width="config.VECTOR_LANES * bytes.bf16",
        selector="op",
        disabled="broadcast",
        formats={"bf16"},
        operations={"adds", "muls"},
    )
    pointwise = dict(action="pointwise", requires=guards, fields={"op": "op", "immediate": scalar})

    loops = {"LOOP_WS": _loop_ws(), "LOOP_CONV_WS": _loop_conv_ws()}
    loop_config = bind_controls(isa.ISA, loops)
    return binding(
        host_registers="host_gpr",
        block_object=dict(
            namespace="mx_gemmini",
            model="spike-mx",
            revision_field="gemmini_revision",
            layout="requant_scale_layout",
            scale_axes=["column_group", "row"],
            ordered_outputs={
                "output_tile_major_bf16": "physical16",
                "tile_major_fp8": "tiled8",
                "group_major_e8m0_scales": "group_major8",
            },
            port_fields=dict(src="src", dst="dst", m="m", n="n", scale_addr="scale_dram"),
            host_word_bytes=32,
            scale_word_bytes=8,
        ),
        hardware_loops=loops,
        memory_reads=_memory_reads(),
        memory_writes=_memory_writes(),
        command_effects=_row_effects(vector_effect),
        dataflow=dict(
            protocol=_block_storage(pointwise),
            profile="mx.e4m3_spad.v1",
            model_limits={
                "spike-mx": {
                    "accumulator_rows": 512,
                    "source": "sims/functional.json#options/0/binaries/gemmini-params",
                    "spike_sha256": "437f312a1be92e0876a671a95f6863c34040c59e244f2e8092f43041dd498eff",
                    "params_sha256": "ffbe72e15d45ff54c28618ed0eeb76f4a816aa6b2914120b93c4963894effc0b",
                    "extension_sha256": "f44dcf511bab2a4e2acd8822843e762cf4b05a654450cb74c182228396f23406",
                }
            },
        ),
        machine=dict(object_base=2147483648, pc_unit="byte", delay_slots=0, extensions="imafdc"),
        commands=dict(catalog="command.io_cmd_bits_inst_funct", field=[selector.offset, selector.width]),
        sources=dict(rs1="io_cmd_bits_rs1", rs2="io_cmd_bits_rs2"),
        roles=dict(
            load=["LOAD_CMD", "LOAD2_CMD", "LOAD3_CMD", "MX_LOAD_SCALES", "MX_LOAD_LUT"],
            store=["STORE_CMD"],
            move=["PRELOAD_CMD", "STORE_SPAD_CMD"],
            compute=[
                "COMPUTE_AND_FLIP_CMD",
                "COMPUTE_AND_STAY_CMD",
                "LOOP_WS",
                "LOOP_CONV_WS",
                "VPU_EXEC",
                "SPAD_REQUANT",
            ],
            config=["CONFIG_CMD", "CONFIG_SCALE_MEM", "MX_SCALE_FMT", "MX_LUT_DISABLE", *loop_config],
            sync=["QUEUE_FREE"],
            control=["FLUSH_CMD", "CLKGATE_EN", "COUNTER_OP"],
        ),
        skip_calls=["printf", "putchar", "printMatrix", "printhex", "printstr", "sprintf", "vprintfmt"],
        stop_calls=["exit", "abort", "tohost_exit"],
        local_addresses=dict(
            row="_row",
            select="_is_accumulator",
            garbage="_garbage",
            memories=[
                ["scratchpad", "storage.ScratchpadBank.mem"],
                ["accumulator", "storage.AsymmetricTwoPortSyncMem.banks"],
            ],
        ),
        effect_sources=[
            "gemmini-mx 573c801c LoopMatmul.scala:442-478,1623-1640,1908-1955,2016-2027 (tiled A, B end, shared accumulator groups and scratchpad stores)",
            "gemmini-mx 573c801c Controller.scala:470-488 and ScaleFactorMem.scala:236-250 (E8M0 transfer and K group addressing)",
            "gemmini-mx 573c801c MxRequantizer.scala:647-699 (opposite activation half for matmul, half zero for SPAD_REQUANT)",
            "CIRCT: storage.ScalingFactorMem.subs and storage.AsymmetricTwoPortSyncMem.banks",
            "spec/isa_encoding.py: VPU_OPS selectors 3 and 4",
            "spec/sw.py: scalar_vpu_binding",
            "CIRCT: storage.ScratchpadBank.mem",
            "src/main/scala/gemmini/SpadRequant.scala: SpadRequantRows, for full non-LUT E4M3 tiles",
            "src/main/scala/gemmini/MxRequantizer.scala: group * M_rows + row, with 32-byte scale DMA words",
        ],
        effect_memories=dict(
            vpu_scratchpad=dict(
                rtl="storage.ScratchpadBank.mem",
                rows="config.SCRATCHPAD_ROWS",
                row_bytes="config.VECTOR_LANES * bytes.bf16",
            )
        ),
        config_banks={"CONFIG_CMD.load": "stream", "CONFIG_CMD.execute": "strides_only"},
    )
