"""Host-side lowering for native contiguous MX projection loops."""

from dataclasses import dataclass
from functools import cached_property
import hashlib
from types import SimpleNamespace

from merlin.contracts.isa import encode_payload
from merlin.contracts.isa.operations import Use, refusal
from merlin.contracts.model import canonical

from .config import (SCALE_BLOCK, SCALE_MEMORY_BANKS, SCALE_MEMORY_BYTES, VECTOR_GROUP_ROWS, MxGemminiConfig,
                     constants)
from .isa_encoding import FULL_PRECISION, VPU_OPS
from .isa_operations import operations
from .nums import BF16, PROJECTIONS, SCALAR_VPU_ARITHMETIC, ProjectionFormat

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


@dataclass(frozen=True)
class RoCCCommand:
    instruction: dict
    rs1: int
    rs2: int

    @property
    def mnemonic(self):
        return self.instruction["id"]


def command(catalog, mnemonic, *, form=None, rs1=None, rs2=None):
    """Pack fields with the architectural catalog. Unspecified control bits are zero."""
    instruction = next((row for row in catalog if row["id"] == mnemonic), None)
    if instruction is None:
        raise ValueError(f"unknown MX-Gemmini instruction {mnemonic!r}")
    forms = instruction["payloads"]
    if form is None and len(forms) != 1:
        raise ValueError(f"{mnemonic} requires a payload form")
    payload = next((row for row in forms if row["name"] == form), None) if form else forms[0]
    if payload is None:
        raise ValueError(f"{mnemonic}: unknown form {form!r}")
    if payload.get("availability") in ("disabled", "reserved", "unresolved"):
        raise ValueError(f"{mnemonic}: {payload.get('requirement') or payload['availability']}")
    supplied = {name: value for name, value in (("rs1", rs1), ("rs2", rs2)) if value is not None}
    operands = {}
    for register in payload["registers"]:
        name = register["register"]
        values = {field["name"]: 0 for field in register["fields"]}
        selector = payload.get("selector")
        if selector and selector["register"] == name:
            values.pop(selector["field"])
        operands[name] = values | supplied.pop(name, {})
    if supplied:
        raise ValueError(f"{mnemonic} does not consume {', '.join(supplied)}")
    values = encode_payload(instruction, payload["name"], operands)
    return RoCCCommand(instruction, values.get("rs1", 0), values.get("rs2", 0))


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
                    and columns // lanes <= VECTOR_GROUP_ROWS):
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


@dataclass(frozen=True)
class NativeProjection:
    mesh: MxGemminiConfig
    projection: ProjectionFormat
    instruction_set: list

    @cached_property
    def hardware(self):
        """The operations of this mesh and the sizes that limit them."""
        return SimpleNamespace(isa={"instructions": self.instruction_set, "operations": operations(self.mesh)},
                               configuration={"constants": constants(self.mesh)})

    def tiling(self, m, k, n):
        """The widest loop that divides the product and that the hardware accepts, and then the deepest."""
        if min(m, k, n) <= 0 or m % (self.mesh.dim * self.projection.elements_per_byte):
            raise ValueError("the native projection takes whole tiles")
        formats, reason = {"a": self.projection.name, "b": self.projection.name, "c": "bf16"}, None
        for nc in CANDIDATE_BLOCKS:
            for kt in CANDIDATE_BLOCKS:
                if n % nc == 0 and k % kt == 0:
                    if not (reason := refusal(self.hardware, Use("loop_matmul", formats, {"m": m, "n": nc, "k": kt}))):
                        return nc, kt
        raise ValueError(f"no tiling fits: {reason or 'no candidate block divides the product'}")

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


def native_loop_parameters(mesh):
    """The loop shapes and buffer layout NativeProjection.lower accepts, for every format the mesh builds."""
    return {
        "contiguous_operands": True,
        "m_and_n_multiple": {p.name: max(SCALE_BLOCK, mesh.dim * p.elements_per_byte) for p in PROJECTIONS
                             if mesh.dim in p.decoder_meshes},
        "m_and_n_multiple_of_eight": True,
        "k_multiple": SCALE_BLOCK,
        "candidate_blocks": list(CANDIDATE_BLOCKS),
        "scale_layouts": {"a": f"[K/{SCALE_BLOCK}][M]", "b": f"[K/{SCALE_BLOCK}][N]"},
        "double_buffering": "alternate half 1/2 using preceding loop count",
        "buffer_alignment": {"scales_and_luts_bytes": 8, "bf16_output_bytes": 2},
        # ScaleFactorMem.scala: each operand owns half of the banks. The LOOP_ constants say what one loop can use.
        "scale_memory_banks": {"weight": list(range(SCALE_MEMORY_BANKS // 2)),
                               "activation": list(range(SCALE_MEMORY_BANKS // 2, SCALE_MEMORY_BANKS))},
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

NATIVE_STAGES = [{"role": role, "instruction": instruction, "controls": []} for role, instruction in (
    ("configure", "CONFIG"), ("bind_scales", "LOOP_WS_CONFIG_SCALES"),
    ("bind_scale_strides", "LOOP_WS_CONFIG_SCALE_STRIDES"), ("bounds", "LOOP_WS_CONFIG_BOUNDS"),
    ("operands", "LOOP_WS_CONFIG_ADDRS_AB"), ("result", "LOOP_WS_CONFIG_ADDRS_DC"),
    ("operand_strides", "LOOP_WS_CONFIG_STRIDES_AB"), ("result_stride", "LOOP_WS_CONFIG_STRIDES_DC"),
    ("compute", "LOOP_WS"),
)]
CODEBOOK_STAGES = [
    {"role": "load_activation_codebooks", "instruction": "MX_LOAD_LUT", "controls": []},
    {"role": "bind_weight_codebooks", "instruction": "LOOP_WS_CONFIG_LUTS", "controls": []},
]
INDEXING = {"loops": ["m", "n", "k"], "reduce": "k", "lhs": ["m", "k"], "rhs": ["k", "n"], "out": ["m", "n"]}
BF16_RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16}, "application": {"dtype": "fp32.raw", "bits": 32}}


def _matmul(tile, reduction, retained, stages):
    return {"operation": "matmul", "tile": tile, "reduction": reduction, "indexing": INDEXING,
            "retained_inputs": retained, "operand_storage": "scratchpad", "result_storage": "accumulator",
            "transpose_weights": False, "weight_slots": None, "result": BF16_RESULT, "stages": stages}


# The mapping that computes a projection in each format.
PROJECTION_MAPPINGS = {"mxfp8": "projection", "mxfp6_lut": "matmul_fp6_lut", "mxfp4": "matmul_fp4"}


class MxGemminiTarget:
    """Compiler-facing schedule and projection bindings for the selected projection and decoder layer."""

    def __init__(self, cfg, projection, catalog, application):
        self.cfg = cfg
        self.mapping = NativeProjection(cfg, projection, catalog)
        self.decoder_schedule = DecoderSchedule.derive(application.selected_decoder, cfg, projection)

    def software(self, parameters):
        cfg = self.cfg
        dim, block = cfg.dim, [2 * cfg.dim, 2 * cfg.dim, SCALE_BLOCK]
        return {
            "schema": "merlin.design.sw",
            "target": "mx_gemmini",
            "configuration": parameters,
            "memories": {
                "scratchpad": {"bytes": cfg.scratchpad_bytes, "banks": cfg.scratchpad_banks, "row_elements": dim,
                               "format": "packed_byte", "address_unit": {"kind": "local_row", "bytes": dim}},
                "accumulator": {"bytes": cfg.accumulator_bytes, "banks": None,
                                "row_elements": cfg.bf16_results_per_row, "format": "bf16",
                                "address_unit": {"kind": "local_row", "bytes": cfg.accumulator_row_bytes}},
            },
            # The loop owns placement within this storage. This describes physical banks.
            "storage_resources": {"scale_memory": {"bytes": SCALE_MEMORY_BYTES, "banks": SCALE_MEMORY_BANKS,
                                                   "row_bytes": dim, "rtl_fact": "storage.ScalingFactorMem.subs"}},
            "address_spaces": {"host": {"unit": "byte", "bytes_per_unit": 1},
                               "scratchpad": {"unit": "local_row", "bytes_per_unit": dim},
                               "accumulator": {"unit": "local_row", "bytes_per_unit": cfg.accumulator_row_bytes}},
            "mappings": {
                "projection": _matmul([dim, dim, dim], "mx_fp8", ["rhs"], NATIVE_STAGES),
                "matmul_fp8": _matmul(block, "mx_fp8", [], NATIVE_STAGES),
                # FP8 numbers without scales. The loop still reads some, so the lowering binds a buffer of ones (127).
                "matmul_fp8_unscaled": _matmul(block, "mx_fp8_unscaled", [], NATIVE_STAGES),
                "matmul_fp4": _matmul(block, "mx_fp4", [], NATIVE_STAGES),
                "matmul_fp6_lut": _matmul(block, "mx_fp6_lut", [],
                                          NATIVE_STAGES[:1] + CODEBOOK_STAGES + NATIVE_STAGES[1:]),
            },
            "programming": {"ingress": "rocc_ready_valid",
                            "issue_order": "dependency_ready_per_queue",
                            "hazard_policy": "reservation_station",
                            "wait_instructions": [],
                            "store_state": "A store reads the output format and CONFIG_SCALE_MEM state last issued "
                                           "before it: the RTL applies a CONFIG execute or CONFIG_SCALE_MEM from the "
                                           "host after the older stores that read it and before the younger ones. The "
                                           "codebook flag is outside this order: a host MX_LOAD_LUT or MX_LUT_DISABLE "
                                           "changes it when it is dispatched.",
                            "retirement": "fence_before_host_observation",
                            "completion": {"unresolved": "Fence before host observation. Bind the selected MX "
                                                         "hardware and platform completion event."}},
            "unresolved": ["The source host profile specifies accumulator row capacity but not its bank partition.",
                           "The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.",
                           "Native projection uses separate scale and codebook windows per loop half: see the limits "
                           "of loop_matmul. Arbitration between the halves is not described. The minimum tile-storage "
                           "check covers the matrix data tiles.",
                           "The native projection uses hardware-loop instructions. These are description data, not a "
                           "new Merlin backend.",
                           "Bind the selected MX hardware implementation and memory visibility before claiming device "
                           "execution."],
        }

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

# endregion
