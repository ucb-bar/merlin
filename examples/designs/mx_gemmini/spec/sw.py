"""Host-side lowering for native contiguous MX projection loops."""

from dataclasses import dataclass

from lib.protocols.rocc import command
from spec.dsl.intent.isa import InstructionSet
from spec.dsl.intent.workloads import Matmul, TensorInput, TensorOperation

from .isa_encoding import FULL_PRECISION, VPU_OPS, VectorRowLength
from .config import MxGemminiConfig
from .nums import SCALE_BLOCK, ProjectionFormat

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
                    and columns // lanes <= (1 << VectorRowLength.bits)):
                break
        else:
            raise ValueError("no RMS reduction chunk fits the banks and VPU row counter")
        keys = 64 if mesh.dim == 4 else 128
        if layer.past < keys or layer.past % keys or not 0 < layer.tokens <= keys:
            raise ValueError("unsupported cached-prefix and query lengths for the decoder mapping")
        return cls(columns, (keys,) * (layer.past // keys) + (layer.tokens,))

# endregion

# region 3. Matmul loop mapping

@dataclass(frozen=True)
class NativeProjection:
    mesh: MxGemminiConfig
    projection: ProjectionFormat
    instruction_set: InstructionSet
    operation: TensorOperation = TensorOperation.MATMUL

    def tiling(self, m, k, n):
        dim = self.mesh.dim
        tile = dim * self.projection.elements_per_byte
        if min(m, k, n) <= 0 or m % tile or n % tile or k % SCALE_BLOCK or m % 8 or n % 8:
            raise ValueError("shape violates native projection tile or scale-plane alignment")
        candidates = (512, 256, 128, 64, 32, 16, 8)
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
                    and kt // SCALE_BLOCK * max(m, nc) <= 4096):
                    return nc, kt
        raise ValueError("no tiling fits the accumulator, scratchpad and scale/codebook windows")

    def lower(self, workload, buffers, *, first_loop=0):
        """Configure streams and emit ordered loop commands for C = A @ B with dense row pitches."""
        op = workload.output
        if (not isinstance(op, Matmul) or op.transpose_right or not isinstance(op.left, TensorInput)
                or not isinstance(op.right, TensorInput)):
            raise ValueError("native projection requires an untransposed matrix product")
        m, k = op.left.shape
        _, n = op.right.shape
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
            cmds.append(command(self.instruction_set, name, form=form, rs1=rs1, rs2=rs2))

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


@dataclass(frozen=True)
class MxGemminiSoftware:
    """Compiler-facing schedule and projection bindings for a selected profile."""

    mapping: NativeProjection
    decoder_schedule: DecoderSchedule

    @classmethod
    def for_profile(cls, config, projection, catalog, application):
        return cls(NativeProjection(config, projection, catalog),
                   DecoderSchedule.derive(application.selected_decoder, config, projection))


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
