"""CSRs, operations and formats of the bundled designs, and the instruction order that follows from them."""

from copy import deepcopy
from dataclasses import replace
import importlib.util
from itertools import permutations, product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.csr import Command, CsrFile, encode_command
from merlin.contracts.isa.computations import COMPUTATIONS
from merlin.contracts.isa.realize import Device
from merlin.contracts.isa.operations import (TooLarge, Use, commands, dependencies, largest, lower, operation_of,
                                             operations, refusal, select, steps, unbound, unplaced_instructions)
from merlin.contracts.numerics.computations import REFERENCES

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
MX = load_design(DESIGNS / "mx_gemmini/spec")
NO_CODEBOOKS = {f"codebooks[{bank}].enabled": 0 for bank in range(3)}


def loop(a, b=None, **arguments):
    """One hardware loop on small dense operands."""
    names = ("a", "b", "c", "a.scales", "b.scales", *(("a.codebook", "b.codebook") if a == "mxfp6_lut" else ()))
    shape = {"m": 32, "n": 32, "k": 32, "a.pitch": 32, "b.pitch": 32, "c.pitch": 64, "a.scales.pitch": 32,
             "b.scales.pitch": 32}
    return Use("loop_matmul", {"a": a, "b": b or a, "c": "bf16"},
               {**shape, **{name: 4096 * i for i, name in enumerate(names, 1)}, **arguments})


def names(program):
    return [command.form if command.instruction == "CONFIG" else command.instruction for command in program
            if CsrFile(MX.isa).writes(command)]


def test_a_command_writes_the_registers_it_declares():
    file = CsrFile(MX.isa)
    load = file.writes(Command("CONFIG", {"stream": 1, "byte_stride": 96}, "load"))
    assert load["load_settings[1].byte_stride"] == 96 and all(name.startswith("load_settings[1].") for name in load)
    strides = file.writes(Command("CONFIG", {"strides_only": 1, "c_stride": 2, "a_format": 2}, "execute"))
    assert strides == {"mesh_settings.a_stride": 1, "mesh_settings.c_stride": 2}
    assert file.writes(Command("MX_LOAD_LUT", {"bank": 2})) == {"codebooks[2].enabled": 1}
    assert file.writes(Command("MX_LUT_DISABLE")) == NO_CODEBOOKS
    # Which stream a run-time value selects is unknown, so every copy is.
    unknown = file.writes(Command("CONFIG", {"stream": None, "byte_stride": 96}, "load"))
    assert len(unknown) == 12 and set(unknown.values()) == {None}


def test_a_launch_goes_on_with_the_other_settings():
    """NVDLA configures one of two register groups while a layer runs on the other one."""
    design = load_design(DESIGNS / "nvdla/spec")

    def pool(group, column):
        sizes = {"x_row": 4, "x_column": column, "channel": 8, "row": 4, "column": column, "x_line": 8 * column, "x.pitch": 32 * column,
                 "y_line": 8 * column, "y.pitch": 32 * column, "window_rows": 1, "window_columns": 1, "stride_rows": 1, "stride_columns": 1}
        return Use("max_pool", {"x": "int8", "y": "int8"}, {
            "pdp_group": group, "x": 0, "y": 4096, **dict.fromkeys(("pad_top", "pad_left", "pad_bottom", "pad_right"), 0), **sizes})

    def settings(program):
        return [command.instruction for command in program if CsrFile(design.isa).writes(command)]

    first, live = lower(design, [pool(0, 16)])
    second, live = lower(design, [pool(1, 32)], live)
    assert first[-1].fields == {"producer": 1} and set(settings(first)) == set(settings(second))
    assert (live["pdp[0].cube_in_width"], live["pdp[1].cube_in_width"]) == (15, 31)
    third, _ = lower(design, [pool(0, 16)], live)
    assert not settings(third)


def test_a_register_operand_leaves_its_contents_unknown():
    atlas = load_design(DESIGNS / "atlas/spec").isa
    file = CsrFile(atlas)
    assert file.writes(Command("DMA_CONFIG_ANY", {"host_base_register": 5})) == {"dma_settings.host_base": None}
    (command,), live = file.configure({}, {"dma_settings.host_base": 3})
    assert command.contents == {"host_base_register": 3} and live == {"dma_settings.host_base": 3}


def test_arguments_become_the_fields_and_registers_of_an_operation():
    program, live = lower(MX, [loop("mxfp4", m=64, k=96, **{"c.pitch": 128})], NO_CODEBOOKS)
    bounds = next(command for command in program if command.instruction == "LOOP_WS_CONFIG_BOUNDS")
    assert bounds.fields == {"i": 2, "j": 1, "k": 6, "pad_i": 0, "pad_j": 0, "pad_k": 0}  # FP4 packs two per byte
    assert live["store_settings.byte_stride"] == 256
    partial = next(command for command in commands(MX, loop("mxfp8", m=20)) if "pad_i" in command.fields)
    assert (partial.fields["i"], partial.fields["pad_i"]) == (2, 12)
    # A tile names its operand rows, and marks the operand it does not use.
    preload, compute = commands(MX, Use("tile_matmul", {"a": "mxfp8", "b": "mxfp8", "c": "bf16"},
                                            {"a": 3, "b": 5, "c": 7, "m": 16, "n": 8, "k": 16}))
    assert (preload.fields["preload_row"], preload.fields["destination_row"], compute.fields["a_row"]) == (5, 7, 3)
    assert compute.fields["b_garbage"] == compute.fields["b_is_accumulator"] == 1


@pytest.mark.parametrize("change, message", (
    ({"n": 16}, "not a multiple of 32"),
    ({"k": 48}, "not a multiple of 32"), ({"k": 1 << 21}, "does not fit"),
    ({"depth": 1}, "no option"), ({"LOOP_WS.full_c": 1}, "no option"),
))
def test_an_argument_the_instructions_cannot_carry_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        lower(MX, [loop("mxfp8", **change)], NO_CODEBOOKS)


def test_a_field_that_counts_in_steps_refuses_a_size_between_them():
    with pytest.raises(ValueError, match="9 does not fit SPAD_REQUANT.m"):
        commands(MX, Use("requantize", {"x": "bf16", "y": "mxfp4"}, {"x": 0, "y": 512, "y.scales": 0, "m": 9, "n": 64}))


@pytest.mark.parametrize("name, change, message", (
    ("mxfp8", {"k": 2080}, "8320 of LOOP_SCRATCHPAD_ROWS, which is 8192"),
    ("mxfp8", {"k": 2080, "LOOP_WS.a_half": 1, "LOOP_WS.b_half": 2}, None),  # one loop with the whole scratchpad
    # Two by two tiles share a group of accumulator rows, and an odd row of tiles leaves half of its group empty.
    ("mxfp8", {"m": 512, "n": 32}, None), ("mxfp8", {"m": 528, "n": 32}, "272 of LOOP_ACCUMULATOR_ROWS, which is 256"),
    ("mxfp4", {"m": 512, "n": 32}, None), ("mxfp4", {"m": 544, "n": 32}, "272 of LOOP_ACCUMULATOR_ROWS, which is 256"),
    # One set of weight codebooks serves the whole loop, or each block of 32 along k has its own.
    ("mxfp6_lut", {"n": 256, "k": 128}, None),
    ("mxfp6_lut", {"n": 256, "k": 128, "LOOP_WS.lut_per_k_block": 1}, "64 of CODEBOOKS_PER_HALF, which is 32"),
))
def test_a_use_that_takes_more_than_config_py_gives_is_refused(name, change, message):
    reason = refusal(MX, loop(name, **change))
    assert reason is None if message is None else isinstance(reason, TooLarge) and message in str(reason)


@pytest.mark.parametrize("name, index", (("mxfp8", "m"), ("mxfp8", "k"), ("mxfp4", "n")))
def test_the_largest_size_is_the_last_one_that_is_accepted(name, index):
    """The addresses are not known yet. Most indices only take every 32nd size, so the search has gaps."""
    use = Use("loop_matmul", loop(name).formats, {"m": 32, "n": 32, "k": 32})
    legal = [size for size in range(1, 700) if not refusal(MX, replace(use, arguments={**use.arguments, index: size}))]
    for most in (32, 48, 100, 699):
        assert largest(MX, use, index, most) == max((size for size in legal if size <= most), default=None)


def test_a_store_counts_result_rows_and_pairs_of_columns():
    """The commands of fp8.c in gemmini-rocc-tests and of the store unit of the hardware loop, for 32 x 32 results."""
    tile = {"x": 0, "y": 4096, "row": 32}
    to_host, = commands(MX, Use("store_result", {"x": "bf16", "y": "bf16"}, {**tile, "y.pitch": 64}))
    assert (to_host.fields["source_rows"], to_host.fields["source_columns"]) == (32, 16)
    # 32 results fill four scratchpad rows. The command gives the step from one pair of result rows to the next.
    local = Use("move_result", {"x": "bf16", "y": "bf16"}, {**tile, "y.pitch": 4})
    assert commands(MX, local)[0].fields["stride"] == (1 << 31) + 8
    last = MX.configuration["constants"]["SCRATCHPAD_ROWS"] - 32 * 4
    assert refusal(MX, replace(local, arguments={**local.arguments, "y": last})) is None
    assert "SCRATCHPAD_ROWS" in str(refusal(MX, replace(local, arguments={**local.arguments, "y": last + 1})))


def test_the_longest_vector_group_is_encoded_as_zero():
    def reduction(elements):
        return Use("vpu_rsum", {"x": "bf16", "y": "bf16"}, {"x": 0, "y": 2048, "group": 1, "element": elements})

    assert commands(MX, reduction(8192))[0].fields["row_length"] == 0
    assert largest(MX, reduction(8), "element", 1 << 16) == 8192


def test_a_size_that_no_register_holds_is_refused():
    pitch = Use("move_out", {"x": "bytes", "y": "bytes"}, {"row": 16, "column": 16, "y.pitch": 1 << 32})
    assert isinstance(refusal(MX, pitch), TooLarge)


def test_a_smaller_memory_in_config_py_gives_smaller_loops():
    smaller = replace(MX, configuration=deepcopy(MX.configuration))
    smaller.configuration["constants"]["LOOP_SCRATCHPAD_ROWS"] //= 2
    use = Use("loop_matmul", loop("mxfp8").formats, {"m": 32, "n": 32})
    assert (largest(MX, use, "k", 8192), largest(smaller, use, "k", 8192)) == (2048, 1024)


@pytest.mark.parametrize("name, use, message", (
    ("gemmini", Use("load_accumulator", {"x": "int32", "y": "int32"}, {"row": 16, "column": 32}), "DMA_MAX_BYTES"),
    ("gemmini", Use("load_accumulator", {"x": "int8", "y": "int32"}, {"row": 16, "column": 32}), None),
    ("gemmini", Use("loop_residual_add", {"a": "int8", "b": "int8", "scale": "fp32", "y": "int8"}, {"row": 528, "column": 16}),
     "LOOP_ACCUMULATOR_ROWS"),
    ("atlas", Use("transfer_in", {"x": "bytes", "y": "bytes"}, {"byte": 4128}), "DMA_MAX_BYTES"),
    ("atlas", Use("load", {"x": "bytes", "y": "bytes"}, {"x": 393216}), "VMEM_LINES"),
))
def test_every_target_states_its_limits(name, use, message):
    reason = refusal(load_design(DESIGNS / name / "spec"), use)
    assert reason is None if message is None else isinstance(reason, TooLarge) and message in str(reason)


def test_a_gemmini_loop_fits_exactly_when_its_c_library_says_so():
    """The rule of tiled_matmul_auto in gemmini.h, with every size in tiles of 16."""
    gemmini, formats = load_design(DESIGNS / "gemmini" / "spec"), {"a": "int8", "b": "int8", "d": "int32", "c": "int8"}
    for i, j in product((1, 2, 5, 16, 31, 32, 33), repeat=2):
        for k in {1, 512 // (i + j), 512 // (i + j) + 1}:
            fits = (i * k + k * j) * 16 <= 4 * 4096 // 2 and i * j * 16 <= 1024 // 2
            use = Use("loop_matmul", formats, {"m": 16 * i, "n": 16 * j, "k": 16 * k})
            assert (refusal(gemmini, use) is None) == fits, (i, j, k)


def test_every_function_has_a_meaning_unless_the_formats_decide_it():
    assert set(COMPUTATIONS) - set(REFERENCES) == {"quantize", "dequantize"} and set(REFERENCES) <= set(COMPUTATIONS)


@pytest.mark.parametrize("name, x, expected", (
    ("ctlz", np.array([-1, 2**63 - 1, 1]), [0, 1, 63]),
    ("reduce_logsumexp", np.array([1000.0, 1000.0]), 1000 + np.log(2)),
    ("log_softmax", np.array([0.0, -1000.0]), [0, -1000]),
))
def test_a_meaning_holds_for_large_numbers(name, x, expected):
    attributes = {"axis": -1} if name == "log_softmax" else {}
    np.testing.assert_allclose(REFERENCES[name](x, **attributes), expected, rtol=1e-12)


def test_a_format_switch_writes_only_what_changes():
    def setup(*uses, live=NO_CODEBOOKS):
        return names(lower(MX, uses, live)[0])

    first = ["execute", "load", "load", "store"]
    assert setup(loop("mxfp8")) == first
    assert setup(loop("mxfp8"), loop("mxfp8")) == first
    assert setup(loop("mxfp8"), loop("mxfp8", "mxfp6")) == [*first, "execute"]
    # A store of four-bit operands writes two rows at once, so its pitch changes as well.
    assert setup(loop("mxfp8"), loop("mxfp4")) == [*first, "execute", "store"]
    # A codebook loop leaves the codebook flags unknown, so the next format turns them off.
    assert setup(loop("mxfp6_lut"), loop("mxfp8")) == [
        *first, "CONFIG_SCALE_MEM", "execute", "store", "MX_LUT_DISABLE"]
    assert setup(loop("mxfp8"), live={})[-1] == "MX_LUT_DISABLE"


def test_scales_kept_for_the_next_product_need_its_operand_format():
    def setup(operation):
        use = Use(operation, {"x": "bf16", "y": "mxfp4"}, {"x": 0, "y": 512, "y.scales": 4096, "m": 32, "n": 64})
        return names(lower(MX, [use], NO_CODEBOOKS)[0])

    assert setup("requantize") == []
    assert setup("requantize_resident") == ["execute"]


def test_an_operation_depends_on_the_last_writer_of_each_register():
    program, _ = lower(MX, [loop("mxfp8")], NO_CODEBOOKS)
    setters = [command for command in program if CsrFile(MX.isa).writes(command)]
    sequence = [*setters, loop("mxfp8"), setters[0], loop("mxfp8")]
    assert dependencies(MX.isa, sequence) == [[], [], [], [], [0, 1, 2, 3], [], [1, 2, 3, 5]]


def test_an_operation_can_also_set_a_register():
    codebooks = Use("load_codebooks", {"x": "e3m2", "y": "e3m2"}, {"x": 4096, "row": 2, "MX_LOAD_LUT.bank": 0})
    scales = Use("load_weight_scales", {"x": "e8m0", "y": "e8m0"},
                 {"x": 8192, "x.pitch": 32, "y": 0, "row": 1, "column": 32})
    other = replace(codebooks, arguments={**codebooks.arguments, "MX_LOAD_LUT.bank": 1})
    assert dependencies(MX.isa, [codebooks, other, scales]) == [[], [], [0]]
    assert operation_of(MX.isa, ["CONFIG", "MX_LOAD_LUT"]) == "load_codebooks"


@pytest.mark.parametrize("live", ({}, {0: 1, 2: 1}))
def test_a_command_that_clears_every_copy_comes_before_one_that_sets_a_copy(live):
    """MX_LUT_DISABLE clears all three codebook flags, and MX_LOAD_LUT sets one."""
    wanted = {"codebooks[0].enabled": 1, "codebooks[1].enabled": 0, "codebooks[2].enabled": 0}
    for order in permutations(wanted):
        program, after = CsrFile(MX.isa).configure({f"codebooks[{bank}].enabled": bit for bank, bit in live.items()},
                                                   {register: wanted[register] for register in order})
        assert [command.instruction for command in program] == ["MX_LUT_DISABLE", "MX_LOAD_LUT"]
        assert after == wanted


def test_a_use_is_refused_when_the_hardware_or_the_state_lacks_it():
    with pytest.raises(ValueError, match="does not compute mxfp8 x mxfp4"):
        select(MX.isa, loop("mxfp8", "mxfp4"))
    for change, message in (({"arguments": {}}, "needs a, b, c"), ({"csrs": {"formats.a_format": 2}}, "already decide"),
                            ({"csrs": {"load_settings[2].shrunk": 0}}, "does not read")):
        with pytest.raises(ValueError, match=message):
            lower(MX, [replace(loop("mxfp8"), **change)])


@pytest.mark.parametrize("name", ("mxfp8", "mxfp4"))
def test_the_operation_table_gives_the_commands_of_the_native_lowering(name):
    """sw.py writes its CONFIG commands by hand. The formats of loop_matmul must lead to the same words."""
    root = DESIGNS / "mx_gemmini/spec"
    spec = importlib.util.spec_from_file_location("_mx_operations_spec", root / "__init__.py",
                                                  submodule_search_locations=[str(root)])
    sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(sys.modules[spec.name])
        from _mx_operations_spec import config, isa, nums, sw

        projection = nums.select_projection(name, 16)
        native = sw.NativeProjection(config.MxGemminiConfig(), projection, isa.ISA).lower(
            SimpleNamespace(m=32, k=1024, n=32), sw.Buffers(a=1 << 16, b=2 << 16, c=3 << 16, a_scale=4 << 16,
                                                            b_scale=5 << 16))
    finally:
        for module in [module for module in sys.modules if module.startswith(spec.name)]:
            del sys.modules[module]
    # The same tiling, as uses: k is split in two, and the first loop keeps its sums in the accumulator.
    pitches = {"m": 32, "n": 32, "k": 512, "a.pitch": 1024, "b.pitch": 32 // projection.elements_per_byte,
               "c.pitch": 64, "a.scales.pitch": 32, "b.scales.pitch": 32}
    uses = [Use("loop_matmul", loop(name).formats, {
        **pitches, "a": (1 << 16) + depth, "b": (2 << 16) + depth * pitches["b.pitch"], "c": (3 << 16) if depth else 0,
        "a.scales": (4 << 16) + depth, "b.scales": (5 << 16) + depth, "LOOP_WS.accumulate": int(depth > 0),
        "LOOP_WS.a_half": half, "LOOP_WS.b_half": half}) for depth, half in ((0, 1), (512, 2))]
    modes = {mode["id"]: mode for mode in MX.isa["instructions"]}
    words = [(c.instruction, encode_command(modes[c.instruction], c)) for c in lower(MX, uses, NO_CODEBOOKS)[0]]
    zero = {"rs1": 0, "rs2": 0}
    assert words == [(c.mnemonic, zero | {"rs1": c.rs1, "rs2": c.rs2}) for c in native]


SCALAR_CORE = {"ADD", "SUB", "SLL", "SLT", "SLTU", "XOR", "SRL", "SRA", "OR", "AND", "ADDI", "SLTI", "SLTIU", "XORI",
               "ORI", "ANDI", "SLLI", "SRLI", "SRAI", "BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "JAL", "JALR", "DELAY",
               "LUI", "AUIPC", "CSRRW", "CSRRS", "CSRRC", "CSRRWI", "CSRRSI", "CSRRCI", "ECALL", "EBREAK", "FENCE", "LB",
               "LH", "LW", "LBU", "LHU", "SB", "SH", "SW"}
CONTROL = {"FLUSH", "CLKGATE_EN", "COUNTER_OP", "LOOP_WS_CONFIG_SPAD_C"}


@pytest.mark.parametrize("name, other", (
    ("atlas", SCALAR_CORE | {"DMA_WAIT_ANY"}),
    ("gemmini", CONTROL | {"STORE_SPAD"}),
    ("mx_gemmini", CONTROL | {"QUEUE_FREE", "MX_READ_SMEM", "MX_SCALE_FMT", "LOOP_CONV_WS", "LOOP_WS_CONFIG_KMIX",
                              "LOOP_WS_CONFIG_KMIX_A", "LOOP_WS_CONFIG_KMASK",
                              *(f"LOOP_CONV_WS_CONFIG_{i}" for i in range(1, 7))}),
))
def test_every_instruction_has_a_place(name, other):
    """An instruction computes something, sets a CSR, or is listed here as control or not described yet."""
    assert set(unplaced_instructions(load_design(DESIGNS / name / "spec").isa)) == other


def test_every_size_and_address_comes_from_an_argument():
    gaps = {name: {operation for operation, record in operations(load_design(DESIGNS / name / "spec").isa).items()
                   if any(unbound(record, row) for row in record["formats"])} for name in ("atlas", "gemmini", "mx_gemmini")}
    # Not described yet: the convolution loops, and that b is y when a load accumulates.
    assert gaps == {"atlas": set(), "mx_gemmini": set(), "gemmini": {
        "loop_convolution", "loop_depthwise_convolution", "accumulate", "accumulate_2", "accumulate_3"}}


def test_one_instruction_can_do_several_steps():
    table = operations(MX.isa)
    assert steps(table["vpu_expsum"]) == ["sub", "exp", "reduce_sum"] and steps(table["vpu_rcp"]) == ["reciprocal"]


EXPSUM = ("operations", "vpu_expsum")


def test_a_compiler_is_only_offered_steps_that_follow_each_other():
    def offers(*rows):
        isa = deepcopy(MX.isa)
        _edit((*EXPSUM, "steps"), list(rows))(isa)
        return [offer for offer in Device(replace(MX, isa=isa)).offers if offer.operation == "vpu_expsum"]

    rest = [{"kind": "exp", "inputs": ["d"]}, "reduce_sum"]
    assert offers({"kind": "sub", "inputs": ["a", "b"], "result": "d"}, *rest) == offers("sub", "exp", "reduce_sum") != []
    assert offers({"kind": "sub", "inputs": ["b", "a"], "result": "d"}, *rest) == []


def _edit(path, value):
    def edit(isa):
        for key in path[:-1]:
            isa = isa[key]
        isa[path[-1]] = value
    return edit


LOOP = ("operations", "loop_matmul")


@pytest.mark.parametrize("edit, message", (
    (_edit((*LOOP, "kind"), "torch.matmul"), "one known kind"),
    (_edit((*LOOP, "formats", 0, "a"), "fp7"), "one known format"),
    (_edit((*LOOP, "axes"), {}), "blocks along"),
    (_edit((*LOOP, "tolerance"), "small"), "no tolerance of this name"),
    (_edit((*LOOP, "instructions"), ["CLKGATE_EN"]), "instructions the design has"),
    (_edit((*LOOP, "csrs"), {"scale_memory_settings.i": 1}), "does not read"),
    (_edit((*LOOP, "fields", "LOOP_WS.activation"), 1), "cannot be fixed"),
    (_edit((*LOOP, "fields", "LOOP_WS.accumulate"), "depth"), "not a field, operand or constant"),
    (_edit((*LOOP, "storage", "a"), ["dram"]), "unknown storage"),
    (_edit((*LOOP, "layout"), {"a": ["m"]}), "must place each of its indices"),
    (_edit((*EXPSUM, "steps", 1), {"kind": "exp", "inputs": ["c"]}), "no operand and no result of an earlier step"),
    (_edit((*EXPSUM, "steps", 1), {"kind": "exp", "input": ["a"]}), "a step has no"),
    (_edit((*EXPSUM, "steps", 1), {"kind": "exp", "attributes": {"slope": 1}}), "exp has no slope"),
    (_edit((*EXPSUM, "steps", 1), "leaky_relu"), "needs its slope"),
    (_edit((*EXPSUM, "steps", 1), "logical_not"), "cannot take"),
    (_edit((*EXPSUM, "steps", 2), {"kind": "reduce_sum", "attributes": {"axes": ["k"]}}), "k is no index"),
    (_edit((*EXPSUM, "steps", 2), {"kind": "reduce_sum", "result": "total"}), "no step gives"),
    (_edit((*EXPSUM, "steps", 0), "exp"), "no step takes"),
    (_edit(("csrs", "status"), {"meaning": "Nothing writes it.", "fields": {"busy": 1}}), "no instruction writes"),
    (_edit(("csrs", "load_settings", "reset"), {"shrunk": 2}), "invalid reset"),
))
def test_an_inconsistent_description_is_refused(edit, message):
    isa = deepcopy(MX.isa)
    edit(isa)
    with pytest.raises(ValueError, match=message):
        replace(MX, isa=isa)
