"""The state MX-Gemmini keeps between commands, and what its commands compute in which formats."""

from .config import SCALE_BLOCK, VECTOR_GROUP_ROWS
from .isa_encoding import FULL_PRECISION, MX_FP4, MX_FP6, MX_FP8, VPU_OPS, MxGemminiEncoding
from .nums import FP6_LUT, PROJECTIONS

# region 1. State

# The codebook banks MX_LOAD_LUT fills.
WEIGHTS, ACTIVATIONS, RESULTS = range(3)

FORMATS = ("a_format", "b_format", "out_format", "lut", "alt_format", "weight_alt_xor")
MESH = ("ws", "transpose_a", "transpose_b", "shift")
STRIDES = ("a_stride", "c_stride")
LOAD = ("shrunk", "pixel_repeats", "block_stride", "byte_stride")
POOL = ("pool_size", "up_pad", "left_pad", "pool_out_dim", "pool_rows", "pool_cols", "out_rows", "out_cols")
STORE = (*POOL, "byte_stride")
# Layouts that only a loop selects, for the scales and codebooks it loads by itself.
LOOP_LAYOUTS = ("shared_accumulator", "act_codebooks_in_half", "weight_codebooks_in_half",
                "weight_codebooks_per_k_block", "weight_mixed_k", "act_mixed_k")
# A LOOP_WS that loads its own scales overwrites these. It keeps lut_log2_rows.
SCALE_WINDOWS = ("i", "j", "k", "act_half", "weight_half", "dram", "resident", *LOOP_LAYOUTS)


def _widths(layout, names):
    known = {field.name: field.width for field in layout.rs1 + layout.rs2}
    return {name: known[name] for name in names}


def csrs(scale_memory):
    config = MxGemminiEncoding.Config
    return {
        "formats": {"meaning": "Data formats of the operands and results of the mesh.",
                    "fields": _widths(config.execute, FORMATS)},
        "mesh_settings": {"meaning": "Dataflow, transposes, shift and row strides of the mesh.",
                          "fields": _widths(config.execute, MESH + STRIDES)},
        "load_settings": {"meaning": "How MVIN (0), MVIN2 (1) and MVIN3 (2) step through host and local rows.",
                          "count": 3, "fields": _widths(config.load, LOAD)},
        "store_settings": {"meaning": "Host row pitch and pooling window of MVOUT.",
                           "fields": _widths(config.store, STORE)},
        "scale_memory_settings": {
            "meaning": "Where a matmul finds its block scales and codebooks, and where a requantizing store puts the "
                       "scales it computes.",
            "fields": _widths(scale_memory.configure, (*SCALE_WINDOWS, "lut_log2_rows"))},
        "codebooks": {"meaning": "Whether the weights (0), activations (1) or results (2) are codebook indices.",
                      "count": 3, "fields": {"enabled": 1}},
    }


def _write(csr, names, **condition):
    """A command sets these CSR fields from its fields of the same name."""
    return {"csr": csr, "fields": {name: name for name in names}, **condition}


CONFIG_EXECUTE = (_write("formats", FORMATS, unless={"strides_only": 1}),
                  _write("mesh_settings", MESH, unless={"strides_only": 1}), _write("mesh_settings", STRIDES))
CONFIG_LOAD = (_write("load_settings", LOAD, index="stream"),)
CONFIG_STORE = (_write("store_settings", STORE),)
CONFIG_SCALE_MEM = (_write("scale_memory_settings", (*SCALE_WINDOWS, "lut_log2_rows")),)
# A codebook load that a hardware loop issues for its own operands (gated) leaves the flags alone.
LOAD_CODEBOOKS = ({"csr": "codebooks", "index": "bank", "fields": {"enabled": 1}, "unless": {"gated": 1}},)
DISABLE_CODEBOOKS = ({"csr": "codebooks", "fields": {"enabled": 0}},)

# endregion

# region 2. Formats of the mesh

FORMAT_CODES = {"mxfp8": MX_FP8, "mxfp6": MX_FP6, "mxfp6_lut": MX_FP6, "mxfp4": MX_FP4, "bf16": FULL_PRECISION}

PACKING = {fmt.name: fmt.elements_per_byte for fmt in PROJECTIONS}


def mesh_formats(pairs, results, sizes, *, limits, registers=lambda packing: {}, layout=lambda packing: {},
                 loads_codebooks=False):
    """The format rows of a matmul: every operand pair of the mesh with every result it can be stored as.

    ``sizes`` gives the fields that hold m and n, and ``registers`` the CSR values that follow from the arguments, for
    the number of elements in one byte. ``limits`` gives the room a product takes, for that number and the result, and
    ``layout`` the order of the operands in memory.
    ``loads_codebooks`` is for a loop that brings its own operand codebooks.
    """
    rows = []
    for a, b in pairs:
        for c in results:
            # One lut bit covers all three formats, and an E4M3 result needs every codebook flag off.
            if {"mxfp6", "mxfp6_lut"} <= {a, b, c} or c == "mxfp8" and "mxfp6_lut" in (a, b):
                continue
            indexed = {bank for bank, name in ((WEIGHTS, b), (ACTIVATIONS, a), (RESULTS, c)) if name == "mxfp6_lut"}
            packing = PACKING.get(a, 1)
            values = {"formats.a_format": FORMAT_CODES[a], "formats.b_format": FORMAT_CODES[b],
                      "formats.out_format": FORMAT_CODES[c], "formats.lut": int(bool(indexed)), **registers(packing)}
            row = {"a": a, "b": b, "c": c, "csrs": values, "fields": sizes(packing), "limits": limits(packing, c),
                   "layout": layout(packing)}
            if indexed:
                values["scale_memory_settings.lut_log2_rows"] = FP6_LUT.codebook_log2_rows
            if loads_codebooks and indexed:
                # The RTL leaves the flags alone and Spike turns them on, so a program cannot rely on either.
                row["fields"] |= {"LOOP_WS_CONFIG_LUTS.a": "a.codebook", "LOOP_WS_CONFIG_LUTS.b": "b.codebook"}
                # The weights can have a set of codebooks for each scale block along k.
                sets = f"(1 + LOOP_WS.lut_per_k_block * (k / {SCALE_BLOCK} - 1))"
                row["limits"]["CODEBOOKS_PER_HALF"] = [f"m / {1 << FP6_LUT.codebook_log2_rows}",
                                                       f"n / {1 << FP6_LUT.codebook_log2_rows} * {sets}"]
                row |= {"instructions": ["LOOP_WS_CONFIG_LUTS"],
                        "csr_writes": {f"codebooks[{bank}]": None for bank in sorted(indexed)}}
            else:
                needed = range(3) if c in ("mxfp8", "mxfp6_lut") else (WEIGHTS, ACTIVATIONS)
                values |= {f"codebooks[{bank}].enabled": int(bank in indexed) for bank in needed}
            row["csr_reads"] = [name for name in values if name.startswith(("scale_memory", "codebooks"))]
            rows.append(row)
    return rows

# endregion

# region 3. Operations

MATMUL = {"kind": "matmul", "unit": "mesh", "operands": {"a": ["m", "k"], "b": ["k", "n"], "c": ["m", "n"]},
          "results": ["c"], "init": "c", "product": "mesh",
          "axes": {"a": {"block": "k", "group": "m"}, "b": {"block": "k", "group": "n"},
                   "c": {"block": "n", "group": "m"}}}
# Loop options the MX operand layouts do not support: bias, transposes, residual addition, and K or N padding.
LOOP_FIXED = {f"LOOP_WS.{name}": 0 for name in ("full_c", "low_d", "transpose_a", "transpose_b", "resadd")} | {
    "LOOP_WS_CONFIG_BOUNDS.pad_j": 0, "LOOP_WS_CONFIG_BOUNDS.pad_k": 0}
EXECUTE = {"mesh_settings.ws": 1, "mesh_settings.a_stride": 1, "mesh_settings.shift": 0, "mesh_settings.transpose_a": 0,
           "mesh_settings.transpose_b": 0, "formats.alt_format": 0, "formats.weight_alt_xor": 0}
EXECUTE_LOOP = {**EXECUTE, "mesh_settings.c_stride": 1}
NO_OPERAND = {"row": 0x3FFF, "garbage": 1, "norm_command": 7, "read_full": 1, "accumulate": 1, "is_accumulator": 1}


def local(prefix, row, rows=None, columns=None, **flags):
    """The fields of one local operand: its first row, its shape, and the address flags, which are 0."""
    values = {"row": row, "garbage": 0, "norm_command": 0, "read_full": 0, "accumulate": 0, "is_accumulator": 0,
              "rows": rows, "columns": columns, **flags}
    return {f"{prefix}_{key}": value for key, value in values.items() if value is not None}


def matmuls(dim, pairs):
    block = SCALE_BLOCK // dim  # tiles along one scale block
    streams = {f"load_settings[{stream}].{name}": value for stream, operand in enumerate("ab") for name, value in (
        ("shrunk", 0), ("pixel_repeats", 1), ("block_stride", dim), ("byte_stride", f"{operand}.pitch"))}

    def loop_sizes(packing):
        """The loop counts tiles. Four-bit elements put two rows of a and two columns of b in one byte. k fills whole
        scale blocks, and n too, because a store writes a row of results in pieces of 32. Only m may end inside a tile."""
        if packing == 1:
            sizes = {"i": f"(m + {dim - 1}) // {dim}", "pad_i": f"-m % {dim}",
                     "j": f"{block} * (n / {SCALE_BLOCK})"}
        else:
            sizes = {"i": f"m / {packing * dim}", "pad_i": 0, "j": f"n / {packing * dim}"}
        sizes["k"] = f"{block} * (k / {SCALE_BLOCK})"
        return {f"LOOP_WS_CONFIG_BOUNDS.{name}": value for name, value in sizes.items()}

    def tile_rows(packing):
        """The local rows of one column of a, as whole tiles."""
        return f"(m + {dim - 1}) // {dim} * {dim}" if packing == 1 else f"m / {packing}"

    def accumulator_rows(packing):
        """Two by two tiles of one-byte elements share a group of rows, as large as one tile of four-bit elements."""
        if packing > 1:
            return f"m * n / {packing * packing * dim}"
        return f"(m + {2 * dim - 1}) // {2 * dim} * ((n + {2 * dim - 1}) // {2 * dim}) * {dim}"

    def loop_room(packing):
        """A loop owns half of the accumulator, and of the scale memory for each operand."""
        return {"LOOP_ACCUMULATOR_ROWS": [accumulator_rows(packing)],
                "LOOP_OPERAND_SCALES": [f"{packing} * ({tile_rows(packing)}) * (k / {SCALE_BLOCK})",
                                        f"n * (k / {SCALE_BLOCK})"]}

    def host_room(packing, result):
        """The operands also share one half of the scratchpad, or both when a starts in the first and b ends in the
        second."""
        rows = f"(({tile_rows(packing)}) * k + n / {packing} * k) / {dim}"
        return {"LOOP_SCRATCHPAD_ROWS": [f"{rows} // (1 + (LOOP_WS.a_half == 1 and LOOP_WS.b_half == 2))"],
                **loop_room(packing), "LOOP_SCALE_ROWS": [f"k / {SCALE_BLOCK}"]}

    def host_layout(packing):
        """Four-bit elements put two rows of a, or two columns of b, in one byte. Scales have one row for each block."""
        packed = {} if packing == 1 else {"a": [f"m / {packing}", "k", f"m % {packing}"],
                                          "b": ["k", f"n / {packing}", f"n % {packing}"]}
        return {**packed, "a.scales": ["k", "m"], "b.scales": ["k", "n"]}

    def local_room(packing, result):
        stored = {"bf16": 2}.get(result, f"1 / {PACKING.get(result, 1)}")
        return {"SCRATCHPAD_ROWS": [f"a + ({tile_rows(packing)}) * k / {dim}", f"b + n / {packing} * k / {dim}",
                                    f"c + {packing} * ({tile_rows(packing)}) * n * {stored} / {dim}"],
                **loop_room(packing)}

    def local_sizes(packing):
        """b is given by the row after its last one."""
        return {**loop_sizes(packing), "LOOP_WS_CONFIG_SPAD_AB.b": f"b + n / {packing * dim} * k"}

    def scale_windows(packing):
        """The scale memory counts the tiles of the loop to find the scales of each."""
        return {f"scale_memory_settings.{name}": loop_sizes(packing)[f"LOOP_WS_CONFIG_BOUNDS.{name}"] for name in "ijk"}

    local_formats = mesh_formats(pairs, ["bf16", "mxfp8", "mxfp4", "mxfp6_lut"], local_sizes, registers=scale_windows,
                                 limits=local_room)
    for row in local_formats:
        if row["c"] != "bf16":
            row["csrs"]["scale_memory_settings.dram"] = "c.scales"
            row["csr_reads"] += ["scale_memory_settings.dram", "scale_memory_settings.resident"]
            if (row["a"] == "mxfp8") != (row["c"] == "mxfp8"):  # the scales would arrive in the layout of a
                row["csrs"]["scale_memory_settings.resident"] = 0

    def tile_room(resident):
        def limits(packing, result):
            """A tile of four-bit elements fills a group of accumulator rows, any other a quarter of it."""
            weights = [] if resident else ["b + k"]
            return {"MESH_DIM": [f"m / {packing}", f"n / {packing}", "k"],
                    "SCRATCHPAD_ROWS": [f"a + m / {packing}", *weights],
                    "ACCUMULATOR_ROWS": [f"c + {dim if packing > 1 else dim // 4}"]}
        return limits

    def tile_sizes(compute):
        def sizes(packing):
            m, n = ("m", "n") if packing == 1 else ("m / 2", "n / 2")
            weights = local("PRELOAD.preload", "b", "k", n) if compute == "COMPUTE_PRELOADED" else local(
                "PRELOAD.preload", **NO_OPERAND, rows=dim, columns=dim)
            return {**weights, **local("PRELOAD.destination", "c", m, n, accumulate=None, is_accumulator=1),
                    **local(f"{compute}.a", "a", m, "k"), **local(f"{compute}.b", **NO_OPERAND, rows=dim, columns=dim)}
        return sizes

    return {
        "loop_matmul": {
            **MATMUL, "storage": {"a": ["host"], "b": ["host"], "c": ["host"]},
            "instructions": ["LOOP_WS_CONFIG_SCALES", "LOOP_WS_CONFIG_SCALE_STRIDES", "LOOP_WS_CONFIG_BOUNDS",
                             "LOOP_WS_CONFIG_ADDRS_AB", "LOOP_WS_CONFIG_ADDRS_DC", "LOOP_WS_CONFIG_STRIDES_AB",
                             "LOOP_WS_CONFIG_STRIDES_DC", "LOOP_WS"],
            "optional": ["LOOP_WS_CONFIG_SPAD_AB"],
            "fields": {**LOOP_FIXED, "LOOP_WS.spad_only": 0, "LOOP_WS.c_spad_row": 0,
                       "LOOP_WS_CONFIG_ADDRS_DC.d": 0, "LOOP_WS_CONFIG_STRIDES_DC.d_stride": 0,
                       "LOOP_WS_CONFIG_ADDRS_AB.a": "a", "LOOP_WS_CONFIG_ADDRS_AB.b": "b",
                       "LOOP_WS_CONFIG_ADDRS_DC.c": "c",
                       "LOOP_WS_CONFIG_STRIDES_AB.a_stride": "a.pitch", "LOOP_WS_CONFIG_STRIDES_AB.b_stride": "b.pitch",
                       "LOOP_WS_CONFIG_STRIDES_DC.c_stride": "c.pitch / 2",
                       "LOOP_WS_CONFIG_SCALES.a": "a.scales", "LOOP_WS_CONFIG_SCALES.b": "b.scales",
                       "LOOP_WS_CONFIG_SCALE_STRIDES.a_stride": "a.scales.pitch",
                       "LOOP_WS_CONFIG_SCALE_STRIDES.b_stride": "b.scales.pitch"},
            "csr_reads": ["formats", "mesh_settings", "load_settings[0]", "load_settings[1]", "store_settings.pool_size",
                          "store_settings.byte_stride"],
            "csrs": {**EXECUTE_LOOP, **streams, "store_settings.pool_size": 0},
            "csr_writes": {f"scale_memory_settings.{name}": None for name in SCALE_WINDOWS},
            "formats": mesh_formats(pairs, ["bf16"], loop_sizes, loads_codebooks=True, limits=host_room, layout=host_layout,
                                    registers=lambda packing: {
                                        "store_settings.byte_stride": "c.pitch" if packing == 1 else f"{packing} * c.pitch"}),
            "note": "The loop moves the operands, their scales and codebooks, and the result by itself. A result "
                    "address of 0 keeps the partial sums in the accumulator for the next loop. The columns of a "
                    "result do not depend on each other, so a product with fewer than 32 columns can run with n = 32: "
                    "the loop then also reads 32 columns and scales of b, and writes 32 columns of c.",
        },
        "loop_matmul_local": {
            **MATMUL, "storage": {"a": ["scratchpad"], "b": ["scratchpad"], "c": ["scratchpad"]},
            "instructions": ["LOOP_WS_CONFIG_BOUNDS", "LOOP_WS_CONFIG_SPAD_AB", "LOOP_WS"],
            "fields": {**LOOP_FIXED, "LOOP_WS.spad_only": 1, "LOOP_WS.c_spad_row": "c",
                       "LOOP_WS_CONFIG_SPAD_AB.a": "a"},
            "csr_reads": ["formats", "mesh_settings", *(f"scale_memory_settings.{name}" for name in (
                "i", "j", "k", "act_half", "weight_half", *LOOP_LAYOUTS))],
            "csrs": {**EXECUTE_LOOP, **{f"scale_memory_settings.{name}": 0 for name in LOOP_LAYOUTS}},
            "formats": local_formats, "scale_rule": "requantizer",
            "note": "Operand scales and codebooks are in the scale memory and the codebook tables already, in the "
                    "halves that act_half and weight_half name. The scales of a block-scaled result go to host "
                    "memory, and with resident set also to the activation half that this loop does not read.",
        },
        "tile_matmul": {
            **MATMUL, "storage": {"a": ["scratchpad"], "b": ["scratchpad"], "c": ["accumulator"]},
            "instructions": ["PRELOAD", "COMPUTE_PRELOADED"],
            "csr_reads": ["formats", "mesh_settings", *(f"scale_memory_settings.{name}" for name in SCALE_WINDOWS)],
            "csrs": EXECUTE,
            "formats": mesh_formats(pairs, ["bf16"], tile_sizes("COMPUTE_PRELOADED"), limits=tile_room(False)),
            "note": "One mesh tile. PRELOAD names the weights and the result, COMPUTE_PRELOADED the activations. "
                    "The options PRELOAD.preload_tile_k, destination_tile_i and destination_tile_j say which tile of "
                    "a larger product this is, to find its scales.",
        },
        "tile_matmul_resident": {
            **MATMUL, "storage": {"a": ["scratchpad"], "c": ["accumulator"]},
            "instructions": ["PRELOAD", "COMPUTE_ACCUMULATE"],
            "csr_reads": ["formats", "mesh_settings", *(f"scale_memory_settings.{name}" for name in SCALE_WINDOWS)],
            "csrs": EXECUTE,
            "formats": mesh_formats(pairs, ["bf16"], tile_sizes("COMPUTE_ACCUMULATE"), limits=tile_room(True)),
            "note": "The same with the weights that the previous tile left in the mesh.",
        },
    }


# What each VPU_EXEC operation computes, step by step.
VPU_STEPS = {
    "add": ["add"], "sub": ["sub"], "mul": ["mul"], "max": ["max"], "adds": ["add"], "muls": ["mul"],
    "exp": ["exp"], "rcp": ["reciprocal"], "rsqrt": ["rsqrt"], "rmax": ["reduce_max"], "rsum": ["reduce_sum"],
    "ramax": ["abs", "reduce_max"], "expsub": ["sub", "exp"], "expsum": ["sub", "exp", "reduce_sum"],
}
SCALAR_OPS = ("adds", "muls")            # b is the BF16 immediate
BINARY_OPS = ("add", "sub", "mul", "max", "expsub", "expsum")


def vpu_operation(op, lanes, *, broadcast=False):
    """One VPU_EXEC operation on groups of ``row_length`` scratchpad rows, which hold ``lanes`` BF16 values each.

    A value per group is one row that holds it in every lane: what a reduction writes, and what b is with
    ``broadcast``.
    """
    steps = VPU_STEPS[op]
    group = ["group", "element"]
    fields = {"VPU_EXEC.op": VPU_OPS.index(op), "VPU_EXEC.broadcast": int(broadcast), "VPU_EXEC.src2": 0,
              "VPU_EXEC.immediate": 0, "VPU_EXEC.dst": "y",
              "VPU_EXEC.row_length": f"element / {lanes} % {VECTOR_GROUP_ROWS}",  # the largest group is written as 0
              "VPU_EXEC.rows": f"group * (element / {lanes})"}
    if op in (*SCALAR_OPS, *BINARY_OPS):
        operands = {"a": group, "b": [] if op in SCALAR_OPS else ["group"] if broadcast else group}
        fields |= {"VPU_EXEC.src1": "a", "VPU_EXEC.immediate" if op in SCALAR_OPS else "VPU_EXEC.src2": "b"}
    else:
        operands = {"x": group}
        fields["VPU_EXEC.src1"] = "x"
    results = {"y": ["group"] if steps[-1].startswith("reduce") else group}
    if op == "expsum":  # it keeps the exponentials and also writes their sum
        results = {"y": group, "sum": ["group"]}
        fields["VPU_EXEC.immediate"] = "sum"
    operands |= results
    rows = {name: fields["VPU_EXEC.rows"] if index == group else "group" for name, index in operands.items() if index}
    layout = {name: group if index == group else ["group", lanes] for name, index in operands.items() if index}
    return {
        **({"kind": steps[0]} if len(steps) == 1 else {"steps": steps}), "unit": "vpu", "instructions": ["VPU_EXEC"],
        "operands": operands, "results": list(results), "tolerance": "vector",
        "storage": {name: ["scratchpad"] for name in rows}, "layout": layout, "fields": fields,
        "limits": {"VECTOR_GROUP_ROWS": [f"element / {lanes}"],
                   "SCRATCHPAD_ROWS": [f"{name} + {count}" for name, count in rows.items()]},
        "formats": [dict.fromkeys(operands, "bf16")],
    }


def vector_operations(lanes):
    named = {f"vpu_{op}": vpu_operation(op, lanes) for op in VPU_OPS}
    return named | {f"vpu_{op}_broadcast": vpu_operation(op, lanes, broadcast=True) for op in BINARY_OPS}


def copy(unit, instruction, source, target, formats, **more):
    return {"kind": "copy", "unit": unit, "instructions": [instruction],
            "operands": {"x": ["row", "column"], "y": ["row", "column"]}, "results": ["y"],
            "storage": {"x": [source], **({"y": [target]} if target else {})},
            "formats": [{"x": before, "y": after} for before, after in formats], **more}


def moves(dim):
    """Transfers. MVIN and scratchpad stores move bytes. A store from the accumulator converts BF16."""
    transfer = {"MESH_DIM": ["row"], "DMA_MAX_BYTES": ["column"]}
    blocks = f"((column + {dim - 1}) // {dim} - 1)"  # blocks of columns, as wide as the mesh, after the first one
    # An accumulator row holds two rows of results.
    order = [f"column / {dim}", "row % {}", f"column % {dim}"]
    exits = {"MESH_DIM": ["(row + 1) // 2"], "ACCUMULATOR_ROWS": ["x + (row + 1) // 2"]}
    plain = {"csr_reads": ["store_settings.pool_size", "store_settings.byte_stride"],
             "csrs": {"store_settings.pool_size": 0, "store_settings.byte_stride": "y.pitch"}}
    block = {"block_stride": "Local rows from one block of columns, as wide as the mesh, to the next. At least row, also "
                             "for a single block."}
    loads = {name: copy("load", mnemonic, "host", "scratchpad", [("bytes", "bytes")], arguments=block,
                        layout={"y": [entry.format("block_stride") for entry in order]},
                        fields={f"{mnemonic}.host_address": "x",
                                **local(f"{mnemonic}.destination", "y", "row", "column")},
                        csr_reads=[f"load_settings[{stream}]"],
                        csrs={f"load_settings[{stream}].{key}": value for key, value in (
                            ("shrunk", 0), ("pixel_repeats", 1), ("block_stride", "block_stride"),
                            ("byte_stride", "x.pitch"))},
                        limits={**transfer, "SCRATCHPAD_ROWS": [f"y + {blocks} * block_stride + row"]})
             for stream, (name, mnemonic) in enumerate((("move_in", "MVIN"), ("move_in_2", "MVIN2"),
                                                        ("move_in_3", "MVIN3")))}
    scales = [f"scale_memory_settings.{name}" for name in ("dram", "i", "j", "k", "resident")]
    stored = {
        "mxfp8": {"csrs": {"formats.out_format": MX_FP8, "scale_memory_settings.dram": "y.scales",
                           **{f"codebooks[{bank}].enabled": 0 for bank in range(3)}},
                  "csr_reads": ["codebooks", *scales]},
        "mxfp4": {"csrs": {"formats.out_format": MX_FP4, "scale_memory_settings.dram": "y.scales"}, "csr_reads": scales},
    }

    def store(instruction, columns="column", **flags):
        return local(f"{instruction}.source", "x", "row", columns, **flags)

    # The operand formats that are set when a store runs decide how it reads the accumulator. This is the way for
    # activations with one element per byte. The command counts rows of results, and columns in pairs.
    pairs = {"sizes": {"column": 2 * dim}, "limits": exits,
             "note": "It stores results of FP8 operands. After a product of four-bit operands the command counts rows of "
                     "the accumulator, which this does not describe."}
    single = {"formats.a_format": MX_FP8, "formats.alt_format": 0, "formats.lut": 0}
    result = {**pairs, "fields": {"MVOUT.host_address": "y", **store("MVOUT", "column / 2", is_accumulator=1)},
              "csr_reads": ["formats.out_format", *single, *plain["csr_reads"]], "csrs": {**single, **plain["csrs"]}}
    scale_room = {"OPERAND_SCALES": ["y + row * column"]}
    scale_fields = {"MX_LOAD_SCALES.dram": "x", "MX_LOAD_SCALES.pitch": "x.pitch", "MX_LOAD_SCALES.destination": "y",
                    "MX_LOAD_SCALES.rows": "row", "MX_LOAD_SCALES.row_bytes": "column"}
    quantized = copy("store", "MVOUT", "accumulator", "host", [("bf16", "mxfp8"), ("bf16", "mxfp4")], **result,
                     axes={"y": {"block": "column", "group": "row"}})
    quantized |= {"kind": "quantize", "scale_rule": "requantizer"}
    for row in quantized["formats"]:
        row |= stored[row["y"]]
    return {
        **loads,
        "move_out": copy("store", "MVOUT", "scratchpad", "host", [("bytes", "bytes")],
                         fields={"MVOUT.host_address": "y", **store("MVOUT")}, **plain,
                         layout={"x": [entry.format(dim) for entry in order]},
                         limits={**transfer, "SCRATCHPAD_ROWS": [f"x + {blocks} * {dim} + row"]}),
        "store_result": copy("store", "MVOUT", "accumulator", "host", [("bf16", "bf16")],
                             **{**result, "csrs": {**result["csrs"], "formats.out_format": FULL_PRECISION}}),
        "store_quantized": quantized,
        "move_result": copy("store", "STORE_SPAD", "accumulator", "scratchpad", [("bf16", "bf16")],
                            **{**pairs, "limits": {**exits, "SCRATCHPAD_ROWS": [
                                f"y + (row - 1) * y.pitch + column * 2 / {dim}"]}},
                            # The step leads from one pair of result rows to the next.
                            fields={**store("STORE_SPAD", "column / 2", is_accumulator=1), "STORE_SPAD.source_bf16": 1,
                                    **local("STORE_SPAD.destination", "y"),
                                    "STORE_SPAD.stride": "(1 << 31) + 2 * y.pitch"},
                            csr_reads=["formats.out_format", *single],
                            csrs={**single, "formats.out_format": FULL_PRECISION}),
        # The scale memory lays scales out for the operand format that is set when they arrive: plain FP8, or any other.
        "load_activation_scales": copy("scale_loader", "MX_LOAD_SCALES", "host", "scale_memory", [("e8m0", "e8m0")],
                                       fields={**scale_fields, "MX_LOAD_SCALES.select": 0}, limits=scale_room,
                                       csr_reads=["formats.a_format", "formats.alt_format", "codebooks[1].enabled"],
                                       csrs={"formats.alt_format": 0}),
        "load_weight_scales": copy("scale_loader", "MX_LOAD_SCALES", "host", "scale_memory", [("e8m0", "e8m0")],
                                   fields={**scale_fields, "MX_LOAD_SCALES.select": 1}, limits=scale_room,
                                   csr_reads=["formats.b_format", "formats.weight_alt_xor", "codebooks[0].enabled"],
                                   csrs={"formats.weight_alt_xor": 0}),
        "load_codebooks": copy("codebook_loader", "MX_LOAD_LUT", "host", None, [("e3m2", "e3m2")],
                               sizes={"column": FP6_LUT.codebook_entries},
                               limits={"CODEBOOK_TABLES": ["row * (1 + MX_LOAD_LUT.half_mode)"]},
                               fields={"MX_LOAD_LUT.gated": 0, "MX_LOAD_LUT.dram": "x", "MX_LOAD_LUT.books": "row",
                                       "MX_LOAD_LUT.entry_bits": 6},
                               note="One row is one codebook. It fills the tables of the bank it names, which have no "
                                    "address of their own."),
    }


def requantize(dim, *, resident):
    """SPAD_REQUANT picks its result format by its own fields. A resident one also files the scales for a matmul."""
    def row(name, **choice):
        flags = {"fp4": 0, "lut": 0, "fp6": 0, "alt": 0, "lut_log2_rows": 0} | choice
        result = {"x": "bf16", "y": name, "fields": {f"SPAD_REQUANT.{key}": bit for key, bit in flags.items()}}
        if resident:  # they arrive in the layout of the activation format
            result |= {"csr_reads": ["formats.a_format", "formats.alt_format"],
                       "csrs": {"formats.a_format": FORMAT_CODES[name], "formats.alt_format": 0}}
        rows = f"y + (m + -m % {packed(name) * dim} * SPAD_REQUANT.tiled) * n / {packed(name) * dim}"
        order = ["m", "n"] if packed(name) == 1 else [f"m / {packed(name)}", "n", f"m % {packed(name)}"]
        return result | {"limits": {"SCRATCHPAD_ROWS": [f"x + m * n / {dim // 2}", rows]},
                         "layout": {"x": ["m", "n"], "y": order, "y.scales": ["n", "m"]}}

    def packed(name):
        return PACKING[name]

    formats = [row("mxfp8"), row("mxfp4", fp4=1),
               row("mxfp6_lut", lut=1, fp6=1, lut_log2_rows=FP6_LUT.codebook_log2_rows)]
    # A plain result becomes codebook indices while a codebook flag is on.
    formats[0]["csr_reads"] = [*formats[0].get("csr_reads", ()), "codebooks"]
    formats[0]["csrs"] = formats[0].get("csrs", {}) | {f"codebooks[{bank}].enabled": 0 for bank in range(3)}
    return {
        "kind": "quantize", "unit": "requantizer", "instructions": ["SPAD_REQUANT"], "scale_rule": "requantizer",
        "operands": {"x": ["m", "n"], "y": ["m", "n"]}, "results": ["y"],
        "axes": {"y": {"block": "n", "group": "m"}},
        "storage": {"x": ["scratchpad"], "y": ["scratchpad"]}, "formats": formats,
        "fields": {"SPAD_REQUANT.src": "x", "SPAD_REQUANT.dst": "y", "SPAD_REQUANT.scale_dram": "y.scales",
                   "SPAD_REQUANT.m": "m", "SPAD_REQUANT.n": "n", "SPAD_REQUANT.resident": int(resident)},
        # The scales leave in groups of 32, one for each block of 32 elements.
        "limits": {"REQUANTIZE_SCALES": [f"32 * (m * n / {32 * SCALE_BLOCK})"]},
        "note": "The scales go to host memory" + (", and to the first half of the activation scales." if resident
                                                   else "."),
    }


def operations(cfg):
    return {**matmuls(cfg.dim, cfg.operand_pairs), **vector_operations(cfg.vector_lanes),
            **moves(cfg.dim), "requantize": requantize(cfg.dim, resident=False),
            "requantize_resident": requantize(cfg.dim, resident=True)}

# endregion
