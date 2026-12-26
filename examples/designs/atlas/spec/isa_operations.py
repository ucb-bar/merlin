"""The state Atlas keeps between instructions, and what its accelerator instructions compute in which formats."""

# region 1. State

# Scale registers, weight slots, accumulators and MREGs are register files that instructions name as operands. The
# upper host address is the only state an instruction reads without naming it.
CSRS = {"dma_settings": {"meaning": "Upper bits of every host address a transfer uses.", "fields": {"host_base": 32}}}
SET_HOST_BASE = ({"csr": "dma_settings", "fields": {"host_base": "host_base_register"}},)

# endregion

# region 2. Operations

TILE = ["row", "column"]
SIZE = 32              # rows and columns of every tile. A BF16 tile fills a pair of registers.
VECTOR_KINDS = {"add": "add", "sub": "sub", "mul": "mul", "minimum": "min", "maximum": "max",
                "reciprocal": "reciprocal", "exp": "exp", "exp2": "exp2", "square": "square", "sin": "sin", "cos": "cos",
                "tanh": "tanh", "log2": "log2", "sqrt": "sqrt"}
BINARY = {"add", "sub", "mul", "minimum", "maximum"}
CONSTANTS = {"cube": ("powf", 3), "relu": ("max", 0)}
TOLERANCES = {"sin": "sine", "cos": "sine", "tanh": "tanh"}
# The operands for which the tables of the RTL are right. exp(-400) is inf, exp(-1e9) is 1 and exp2(100) is inf.
DOMAINS = {"exp": [-334.0, None], "exp2": [-256.0, 88.5], "sin": [-28.0, 28.0], "cos": [-28.0, 28.0],
           "reciprocal": [-2.0**127, 2.0**127]}
LANES = SIZE // 2      # BF16 numbers in a row of one register
SPREAD = {"row": "Every column of a row gets its number.",
          "column": "The rows of both registers of the pair are the rows, so a tile whose halves are in two registers needs two "
                    "reductions. Every row gets the number of its column."}
# Where the numbers of a BF16 tile are in its pair of registers. Most vector operations do not depend on it.
HALVES = "The first register of the pair has columns 0 to 15 of the tile, the second one columns 16 to 31."
ROW_BY_ROW = "The pair has the tile row by row: rows 2r and 2r + 1 of its 64 rows are row r of the tile."
HALF_BY_HALF = [f"column / {LANES}", "row", f"column % {LANES}"]
# A result that rounds to 480 becomes NaN when an array gives FP8, and 448 in VFP8PACK. 464 is the last one that rounds to 448.
READ_FP8 = {"y": [-464.0, 464.0]}


def operation(unit, mnemonics, operands, results, formats, named, **more):
    """``named`` says which instruction field holds which operand. Tiles are square unless ``more`` has other sizes."""
    return {"unit": unit, "instructions": list(mnemonics), "operands": operands, "results": results,
            "formats": formats, "sizes": dict.fromkeys((index for row in operands.values() for index in row), SIZE),
            "fields": {f"{mnemonics[0]}.{field}": operand for field, operand in named.items()}, **more}


def matmuls():
    """One tile product and its accumulator exits. Weights are resident, one column pushed at a time."""
    rows = {}
    for engine in ("MXU0", "MXU1"):
        name = engine.lower()
        product = {"a": ["m", "k"], "b": ["k", "n"], "c": ["m", "n"]}
        where = {"a": ["mreg"], "b": ["mxu_weight_slot"], "c": ["mxu_accumulator_slot"]}
        formats = [{"a": "fp8", "b": "fp8", "c": "bf16"}]
        accumulator, tile = ["mxu_accumulator_slot"], {"x": TILE, "y": TILE}
        inputs = {"activation": "a", "weight_slot": "b", "accumulator": "c"}
        push, pop = {"source": "x", "accumulator": "y"}, {"destination": "y", "accumulator": "x"}

        # Row n of a weight slot has the weights of column n of the result.
        matmul = {"kind": "matmul", "product": name, "storage": where, "layout": {"b": ["n", "k"]}}

        def move(mnemonic, source, target, before, after, named, **more):
            return operation(name, [f"{mnemonic}_{engine}"], tile, ["y"], [{"x": before, "y": after}], named, kind="copy",
                             storage={"x": source, "y": target}, **more)

        rows |= {
            f"{name}_matmul": operation(name, [f"VMATMUL_{engine}"], product, ["c"], formats, inputs, **matmul),
            f"{name}_matmul_accumulate": operation(name, [f"VMATMUL_ACC_{engine}"], product, ["c"], formats, inputs, init="c",
                                                   **matmul),
            f"{name}_load_weights": move("VMATPUSH_W", ["mreg"], ["mxu_weight_slot"], "fp8", "fp8",
                                         {"source": "x", "weight_slot": "y"}),
            f"{name}_seed": move("VMATPUSH_ABF16", ["mreg"], accumulator, "bf16", "bf16", push, note=HALVES,
                                 layout={"x": HALF_BY_HALF}),
            f"{name}_seed_fp8": move("VMATPUSH_AFP8", ["mreg"], accumulator, "fp8", "bf16", push, tolerance="fp8"),
            f"{name}_read": move("VMATPOP_BF16", accumulator, ["mreg"], "bf16", "bf16", pop, note=HALVES,
                                 layout={"y": HALF_BY_HALF}),
            f"{name}_read_fp8": operation(
                name, [f"VMATPOP_FP8_{engine}"], {"x": TILE, "factor": [], "y": TILE}, ["y"],
                [{"x": "bf16", "factor": "e8m0", "y": "fp8"}], {**pop, "scale_register": "factor"}, steps=["mul", "quantize"],
                storage={"x": accumulator, "factor": ["e8m0_scale_register"], "y": ["mreg"]}, tolerance="fp8", domain=READ_FP8,
                note="It multiplies by its scale register, where VFP8PACK divides."),
        }
    return rows


def vector_operations(named):
    """``named`` maps each vector mnemonic to its operation, as isa.py declares them."""
    rows = {}
    for mnemonic, name in named.items():
        axis, _, reduction = name.partition("_")
        more = {}
        if name in VECTOR_KINDS:
            kind = VECTOR_KINDS[name]
            operands = {"a": TILE, "b": TILE, "y": TILE} if name in BINARY else {"x": TILE, "y": TILE}
        elif name in CONSTANTS:
            kind, constant = CONSTANTS[name]
            operands, more = {"a": TILE, "b": [], "y": TILE}, {"constants": {"b": constant}}
        elif axis in ("row", "column"):
            kind = f"reduce_{reduction}"
            operands, more = {"x": TILE, "y": [axis]}, {"note": SPREAD[axis] if axis == "column" else f"{HALVES} {SPREAD[axis]}"}
            more["layout"] = {"x": HALF_BY_HALF, "y": [2, "row", LANES]}
            if axis == "column":
                more |= {"sizes": {"row": 2 * SIZE, "column": LANES}, "layout": {"y": [2 * SIZE, "column"]}}
        else:
            continue
        files = {key: ["mreg"] for key, index in operands.items() if index}
        named_fields = {"lhs": "a", "rhs": "b"} if name in BINARY else {"source": "a" if name in CONSTANTS else "x"}
        rows[name] = operation("vpu", [mnemonic], operands, ["y"], [dict.fromkeys(operands, "bf16")],
                               {**named_fields, "destination": "y"}, kind=kind,
                               storage=files, tolerance=TOLERANCES.get(name, "vector"),
                               **({"domain": {"x": DOMAINS[name]}} if name in DOMAINS else {}), **more)
    scaled = {"x": TILE, "scale": [], "y": TILE}
    where = {"x": ["mreg"], "scale": ["e8m0_scale_register"], "y": ["mreg"]}
    pair = {"operands": {"x": TILE, "y": TILE}, "results": ["y"]}
    files = {"x": ["mreg"], "y": ["mreg"]}
    unary = {"source": "x", "destination": "y"}
    return rows | {
        "move": operation("vpu", ["VMOV"], **pair, formats=[{"x": "bytes", "y": "bytes"}], named=unary, kind="copy",
                          storage=files, sizes={"row": 2 * SIZE, "column": SIZE}),
        "pack": operation("vpu", ["VFP8PACK"], scaled, ["y"], [{"x": "bf16", "scale": "e8m0", "y": "fp8"}],
                          {**unary, "scale_register": "scale"}, kind="quantize", storage=where, tolerance="fp8",
                          note=ROW_BY_ROW),
        "unpack": operation("vpu", ["VFP8UNPACK"], scaled, ["y"], [{"x": "fp8", "scale": "e8m0", "y": "bf16"}],
                            {**unary, "scale_register": "scale"}, kind="dequantize", storage=where, tolerance="fp8",
                            note=ROW_BY_ROW),
        "transpose": operation("vpu", ["VTRPOSE_XLU"], {"x": TILE, "y": TILE[::-1]}, ["y"],
                               [{"x": "fp8", "y": "fp8"}], unary, kind="transpose", storage=files),
        **{name: operation("vpu", [mnemonic], {"x": [], "y": TILE}, ["y"], [{"x": "bf16", "y": "bf16"}],
                           {"immediate": "x", "destination": "y"}, kind="fill", storage={"y": ["mreg"]},
                           sizes={"row": rows, "column": columns}, layout={"y": layout},
                           **({} if name == "fill" else {"note": "The other numbers of its registers become 0."}))
           for name, mnemonic, rows, columns, layout in (
               ("fill", "VLI_ALL", SIZE, SIZE, HALF_BY_HALF),
               ("fill_row", "VLI_ROW", 1, SIZE, [f"column / {LANES}", f"row % {SIZE}", f"column % {LANES}"]),
               ("fill_column", "VLI_COL", SIZE, 1, ["row", f"column % {LANES}"]),
               ("fill_one", "VLI_ONE", 1, 1, [f"row % {SIZE}", f"column % {LANES}"]))},
    }


def moves(bank_lines):
    """Transfers. The addresses and the byte count are in scalar registers. An address in VMEM counts words of four
    bytes, but SELD takes it in bytes."""
    def copy(unit, mnemonic, source, target, named, **more):
        return operation(unit, [mnemonic], {"x": ["byte"], "y": ["byte"]}, ["y"], [{"x": "bytes", "y": "bytes"}],
                         named, kind="copy", storage={"x": [source], "y": [target]}, **more)

    scalar = {"operands": {"x": [], "y": []}, "results": ["y"], "formats": [{"x": "e8m0", "y": "e8m0"}]}

    def lines(mnemonic, address):
        """A vector move takes the lines of one register, from a multiple of its size on. Its immediate counts 32 words."""
        words = f"({address} + {SIZE} * sext({mnemonic}.immediate, 12))"
        return {"sizes": {"byte": SIZE * SIZE}, "registers": {f"{address}_register": address}, "limits": {
            "VMEM_LINES": [f"{SIZE} * ({words} / {SIZE * SIZE // 4}) + {SIZE}"],
            "VMEM_LINES_PER_BANK": [f"{words} // {SIZE // 4} % {bank_lines} + {SIZE}"]}}

    def transfer(host, local):
        """A transfer takes whole lines, at most DMA_MAX_BYTES of them. ``dma_settings`` has the upper half of the host address."""
        return {"sizes": {}, "csr_reads": ["dma_settings"], "csrs": {"dma_settings.host_base": f"bits({host}, 32, 32)"},
                "limits": {"DMA_MAX_BYTES": [f"{SIZE} * (byte / {SIZE})"], "VMEM_BYTES": [f"4 * {local} + byte"]},
                "registers": {f"{host}_register": f"bits({host}, 0, 32)", f"{local}_register": local, "size_register": "byte"}}

    return {
        "load": copy("vector_memory", "VLOAD", "vmem", "mreg", {"rs1": "x_register", "destination": "y"},
                     **lines("VLOAD", "x")),
        "store": copy("vector_memory", "VSTORE", "mreg", "vmem", {"source": "x", "rs1": "y_register"},
                      **lines("VSTORE", "y")),
        "transfer_in": copy("dma", "DMA_LOAD_ANY", "host", "vmem", {
            "size_register": "size_register", "host_address_register": "x_register",
            "local_address_register": "y_register"}, **transfer("x", "y")),
        "transfer_out": copy("dma", "DMA_STORE_ANY", "vmem", "host", {
            "size_register": "size_register", "local_address_register": "x_register",
            "host_address_register": "y_register"}, **transfer("y", "x")),
        "load_scale": operation("scalar", ["SELD"], **scalar, named={"rs1": "x_register", "scale_register": "y"},
                                kind="copy", registers={"x_register": "4 * x"},
                                storage={"x": ["vmem"], "y": ["e8m0_scale_register"]}),
        "set_scale": operation("scalar", ["SELI"], **scalar, named={"scale_bits": "x", "scale_register": "y"},
                               kind="fill", storage={"y": ["e8m0_scale_register"]}),
    }


def operations(vector_mnemonics, bank_lines):
    """``bank_lines`` is VMEM_LINES_PER_BANK."""
    return {**matmuls(), **vector_operations(vector_mnemonics), **moves(bank_lines)}

# endregion
