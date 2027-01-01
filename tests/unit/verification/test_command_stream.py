"""The command checker accepts correct streams and refutes planted bugs, on three targets.

The Gemmini streams are recorded from a compiler (``tests/unit/oot/data/rtlchecks``). The Atlas and
MX-Gemmini ones are written here and go through the real instruction encodings.
"""

import ast
import copy
import json
from collections import Counter
from pathlib import Path

import pytest

import merlin.contracts.isa.operands as operands_module
import merlin.verification.command_stream as checker_module
from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode, decode_payload, encode, encode_payload
from merlin.contracts.isa.operands import coverage, validate
from merlin.oot.grading import command_checks
from merlin.verification.command_stream import Abstained, Refuted, check, check_limits, check_matmul
from tests.assertions import product_tensors

ROOT = Path(__file__).resolve().parents[3]
DESIGNS = {name: load_design(ROOT / "examples/designs" / name / "spec") for name in ("gemmini", "atlas", "mx_gemmini")}


def tensor(name, address, shape, size, **options):
    return {"name": name, "address": address, "shape": shape, "bytes": size, **options}


def edited(target, *changes):
    """The design with some spec entries replaced: (command, path, new value)."""
    isa = copy.deepcopy(DESIGNS[target].isa)
    for command, path, new in changes:
        name, _, form = command.partition(".")
        row = next(r for r in isa["instructions"] if r["id"] == name)
        node = next(p for p in row["payloads"] if p["name"] == form) if form else row
        for part in path[:-1]:
            node = node[part]
        assert node[path[-1]] != new
        node[path[-1]] = new
    design = copy.copy(DESIGNS[target])
    object.__setattr__(design, "isa", isa)
    return design


# ---- Gemmini: recorded ------------------------------------------------------------------------


def gemmini():
    trace = json.loads((ROOT / "tests/unit/oot/data/rtlchecks/matmul_0_40x17x23.json").read_text())
    return [list(c) for c in command_checks.stream(DESIGNS["gemmini"], trace["events"])], product_tensors(trace["params"])


def commands(stream, name, **fields):
    return [n for n, (_, command, f) in enumerate(stream) if (command or "").startswith(name) and all(f[k] == v for k, v in fields.items())]


def test_a_recorded_product_is_exact():
    stream, io = gemmini()
    assert check_matmul(DESIGNS["gemmini"], stream, **io) == {"terms": 40 * 17 * 23}


def last_product_dropped(stream):
    at = commands(stream, "PRELOAD", destination_accumulate=1)[-1]
    del stream[at:at + 2]


def accumulation_lost(stream):
    stream[commands(stream, "PRELOAD", destination_accumulate=1)[-1]][2]["destination_accumulate"] = 0


def wrong_weights(stream):
    stream[commands(stream, "PRELOAD", preload_garbage=0)[-1]][2]["preload_row"] += 1


@pytest.mark.parametrize("bug", [last_product_dropped, accumulation_lost, wrong_weights])
def test_wrong_products_are_refuted(bug):
    stream, io = gemmini()
    bug(stream)
    with pytest.raises(Refuted, match="products missing"):
        check_matmul(DESIGNS["gemmini"], stream, **io)


def test_a_row_longer_than_the_data_mover_allows_is_refuted():
    stream, _ = gemmini()
    check_limits(DESIGNS["gemmini"], stream)
    stream[commands(stream, "MVIN")[0]][2]["destination_columns"] = 112
    with pytest.raises(Refuted, match="moves 112 bytes in one row; dma allows 64"):
        check_limits(DESIGNS["gemmini"], stream)


def test_stride_patch_restores_recorded_product_addresses():
    stream, io = gemmini()
    design = DESIGNS["gemmini"]
    expected = check_matmul(design, stream, **io)
    _, command, full = stream[0]
    patch = full | {"strides_only": 1, "dataflow": 0}
    full["c_stride"] = 3
    with pytest.raises(Refuted, match="products missing"):
        check_matmul(design, stream, **io)
    patched = [stream[0], (1, command, patch), *((i + 1, k, row) for i, k, row in stream[1:])]
    assert check_matmul(design, patched, **io) == expected


def test_modes_the_spec_does_not_cover_are_undecided():
    stream, io = gemmini()
    stream[commands(stream, "CONFIG.execute")[0]][2]["dataflow"] = 0
    with pytest.raises(Abstained, match="dataflow=0"):
        check_matmul(DESIGNS["gemmini"], stream, **io)


def full_store(columns, accumulator):
    """A store that asks for full numbers, after the settings it needs."""
    isa = {key: names for key, _, names, _ in operands_module.commands(DESIGNS["gemmini"].isa)}
    fields = {"host_address": 4096, "source_rows": 1, "source_columns": columns, "source_read_full": 1, "source_is_accumulator": accumulator}
    return [(0, "CONFIG.store", {**dict.fromkeys(isa["CONFIG.store"], 0), "host_stride_bytes": 64}),
            (1, "MVOUT.mvout", {**dict.fromkeys(isa["MVOUT.mvout"], 0), **fields})]


def test_a_program_that_breaks_a_rule_of_the_hardware_is_wrong():
    check_limits(DESIGNS["gemmini"], full_store(16, accumulator=0))
    check_limits(DESIGNS["gemmini"], full_store(16, accumulator=1))
    with pytest.raises(Refuted, match="must not be wider than the mesh: source_read_full=1, source_columns=17"):
        check_limits(DESIGNS["gemmini"], full_store(17, accumulator=0))


def described(body):
    """The cases of a command with these lines. They are text because pytest gives every `assert` in this file a reason."""
    space = {"assume": operands_module.assume}
    exec("def command(rows, columns):\n    " + "\n    ".join(body), space)
    cases, forbidden = operands_module.trace(space["command"])
    return [case.record() for case in cases], forbidden


def test_a_rule_needs_a_reason_and_a_limit_of_the_spec_does_not():
    with pytest.raises(ValueError, match="needs a reason"):
        described(["assert rows <= 4"])
    cases, forbidden = described(["assume(rows <= 4)", "assert columns <= 8, 'too wide'"])
    fits = [["<=", ["this", "rows"], 4], True]
    assert [case["when"] for case in cases] == [[fits, [["<=", ["this", "columns"], 8], True]]]
    assert forbidden == [{"when": [fits, [["<=", ["this", "columns"], 8], False]], "why": "too wide"}]


def test_wrong_specs_no_longer_match_correct_programs():
    stream, io = gemmini()
    compute, resident = "COMPUTE_PRELOADED.compute", "COMPUTE_ACCUMULATE.compute_accumulate"
    transposed = edited("gemmini", (compute, ["cases", 0, "reads", 1, "transposed"], True), (resident, ["cases", 0, "reads", 1, "transposed"], True))
    replaces = edited("gemmini", (compute, ["cases", 0, "writes", 0, "accumulate"], False), (resident, ["cases", 0, "writes", 0, "accumulate"], False))
    for design in (transposed, replaces):
        with pytest.raises(Refuted):
            check_matmul(design, stream, **io)


# ---- Atlas: encoded by hand -------------------------------------------------------------------


def atlas(depth, bug=None):
    """C[32,32] = A[32,depth] @ W[32,depth]^T on MXU1. Host addresses are bytes, VMEM addresses words."""
    isa, program = DESIGNS["atlas"].isa["instructions"], []
    lhs, weights, output = 0x1_0000_0000, 0x1_1000_0000, 0x1_2000_0000

    def op(name, registers=(), **fields):
        program.append((encode(isa, name, fields), {0: 0, **dict(registers)}))

    def dma(name, host, vmem, size):
        op(name, {1: vmem, 2: host & 0xFFFFFFFF, 3: size}, local_address_register=1, channel=0,
           host_address_register=2, size_register=3)

    op("DMA_CONFIG_ANY", {1: 1}, channel=0, host_base_register=1)
    for tile in range(depth // 32):
        for host, vmem, register in ((lhs, 0, 0), (weights, 256, 1)):
            for row in range(32):
                dma("DMA_LOAD_ANY", host + row * depth + 32 * tile, vmem + 8 * row, 32)
            op("DMA_WAIT_ANY", channel=0)
            op("VLOAD", {1: vmem}, rs1=1, immediate=0, destination=register)
        slot = 0 if bug == "stale weights" else tile % 2
        if not (tile and bug == "stale weights"):
            op("VMATPUSH_W_MXU1", source=1, weight_slot=slot)
        if tile and bug == "depth tile dropped":
            continue
        op("VMATMUL_ACC_MXU1" if tile and bug != "overwrites" else "VMATMUL_MXU1", activation=0, weight_slot=slot, accumulator=0)
    op("VMATPOP_BF16_MXU1", destination=2, accumulator=0)
    op("VSTORE", {1: 512}, rs1=1, immediate=0, source=2)
    op("VSTORE", {1: 768}, rs1=1, immediate=0, source=3)
    if bug == "transfer too long":
        dma("DMA_STORE_ANY", output, 512, 8160)
    for row in range(32):
        for half in range(2):
            dma("DMA_STORE_ANY", output + 64 * row + 32 * half, 512 + 256 * half + 8 * row, 32)
    io = tensor("lhs", lhs, [32, depth], 1), tensor("rhs", weights, [32, depth], 1, transposed=True), tensor("output", output, [32, 32], 2)
    return list(decoded(isa, program)), io


def decoded(isa, program):
    """Instruction words as fields; a scalar-register field becomes the value that register holds."""
    rows = {row["id"]: row for row in isa}
    for at, (word, registers) in enumerate(program):
        name, fields = decode(isa, word)
        row = rows[name]
        for operand in row.get("register_operands", ()):
            if operand["register_file"] == "scalar_register":
                fields[operand["field"]] = registers[fields[operand["field"]]]
        for domain in row["operand_domains"]:
            raw, low, width = 0, 0, {o["name"]: o["width"] for o in row["operands"]}
            for part in domain["fields"]:
                raw |= fields.pop(part) << low
                low += width[part]
            fields[domain["name"]] = (raw - (raw >> low - 1 << low)) * domain["step"]
        yield at, name, fields


@pytest.mark.parametrize("depth", [32, 96])
def test_atlas_products_are_exact(depth):
    stream, io = atlas(depth)
    assert check_matmul(DESIGNS["atlas"], stream, *io) == {"terms": 32 * 32 * depth}


@pytest.mark.parametrize("bug", ["stale weights", "depth tile dropped", "overwrites", "transfer too long"])
def test_atlas_bugs_are_refuted(bug):
    stream, io = atlas(64, bug)
    with pytest.raises(Refuted):
        check_matmul(DESIGNS["atlas"], stream, *io)


def test_a_command_without_an_operation_only_affects_results_that_use_it():
    stream, io = atlas(32)
    check_matmul(DESIGNS["atlas"], [(-1, "VTRPOSE_XLU", {"destination": 60, "source": 61}), *stream], *io)
    with pytest.raises(Abstained, match="does not describe"):
        check_matmul(edited("atlas", ("VMATPOP_BF16_MXU1", ["cases", 0, "op"], None)), stream, *io)


# ---- MX-Gemmini: a vector program -------------------------------------------------------------


def mx_gemmini(operations=((4, 3), (3, 5)), rows=64):
    """y = adds(muls(x, 3), 5) on 32x16 BF16."""
    isa, stream = {r["id"]: r for r in DESIGNS["mx_gemmini"].isa["instructions"]}, []

    def op(name, form, **values):
        layout = next(p for p in isa[name]["payloads"] if p["name"] == form)
        registers = {r["register"]: {f["name"]: values.pop(f["name"], 0) for f in r["fields"]} for r in layout["registers"]}
        assert not values
        _, fields = decode_payload(isa[name], encode_payload(isa[name], form, registers))
        stream.append((len(stream), f"{name}.{form}", {k: v for r in fields.values() for k, v in r.items()}))

    op("CONFIG", "load", config_type=1, scale=0x3F800000, byte_stride=16, block_stride=16)
    op("CONFIG", "store", config_type=2, byte_stride=16)
    for tile in range(4):
        op("MVIN", "mvin", host_address=4096 + 256 * tile, destination_row=16 * tile, destination_columns=16, destination_rows=16)
    for n, (code, value) in enumerate(operations):
        op("VPU_EXEC", "vpu_exec", src1=64 * n, dst=64 * (n + 1), rows=rows, op=code, immediate=value)
    for tile in range(4):
        op("MVOUT", "mvout", host_address=65536 + 256 * tile, source_row=128 + 16 * tile, source_columns=16, source_rows=16)
    return stream


def test_mx_gemmini_vector_programs():
    x, y = tensor("x", 4096, [32, 16], 2), tensor("y", 65536, [32, 16], 2)

    def required(i, j):
        return Counter({(("apply", "adds", ("apply", "muls", ("x", i, j), ("constant", 3)), ("constant", 5)),): 1})

    check(DESIGNS["mx_gemmini"], mx_gemmini(), [x], y, required)
    stream = mx_gemmini()
    mul, add = (fields for _, command, fields in stream if command == "VPU_EXEC.vpu_exec")
    mul["dst"] = add["src1"] = 0
    check(DESIGNS["mx_gemmini"], stream, [x], y, required)
    mul["dst"] = add["src1"] = 16
    with pytest.raises(Abstained, match="not described"):
        check(DESIGNS["mx_gemmini"], stream, [x], y, required)
    for wrong in (mx_gemmini(operations=((3, 5), (4, 3))), mx_gemmini(rows=32)):
        with pytest.raises(Refuted):
            check(DESIGNS["mx_gemmini"], wrong, [x], y, required)


def test_concurrent_row_writers_share_a_bank_until_a_fence():
    design = DESIGNS["mx_gemmini"]
    _, name, fields = mx_gemmini()[6]
    first = (0, name, fields | {"src1": 4096, "dst": 1024})
    second = (2, name, fields | {"src1": 64, "dst": 0})
    with pytest.raises(Abstained, match="write queue"):
        check_limits(design, [first, second])
    check_limits(design, [first, (1, None, {}), second])
    check_limits(design, [first, (2, name, fields | {"src1": 64, "dst": 8192})])
    # A two-source instruction interlocks on a common read bank, even at disjoint addresses.
    add = second[2] | {"op": 0, "src2": 4224}
    check_limits(design, [first, (2, name, add)])
    with pytest.raises(Abstained, match="write queue"):
        check_limits(design, [first, (2, name, add | {"src2": 8192})])


def test_vector_range_ending_at_capacity_loses_the_interlock():
    design = DESIGNS["mx_gemmini"]
    _, name, fields = mx_gemmini()[6]
    # The second operation reads the first one's result. The exclusive end wraps to zero.
    first = (0, name, fields | {"dst": 16320})
    second = (2, name, fields | {"src1": 16320})
    with pytest.raises(Refuted, match="fence required"):
        check_limits(design, [first, second])
    check_limits(design, [first, (1, None, {}), second])
    upper = (0, name, fields | {"src2": 16320})
    check_limits(design, [upper, (2, name, fields)])
    with pytest.raises(Refuted, match="fence required"):
        check_limits(design, [(0, name, upper[2] | {"op": 0}), (2, name, fields)])


# ---- the specs and the rule that Merlin names no target ---------------------------------------


@pytest.mark.parametrize("target, change, reason", [
    ("gemmini", ("MVOUT.mvout", ["cases", 0, "reads", 0, "at"], ["this", "source_rwo"]), "source_rwo is not a field"),
    ("gemmini", ("COMPUTE_PRELOADED.compute", ["cases", 0, "reads", 0, "stride"], ["last", "exec", "a_stride"]), "exec.a_stride is not a field"),
    ("atlas", ("VLOAD", ["cases", 0, "reads", 0, "memory"], "vmen"), "vmen is not a declared memory"),
    ("atlas", ("VMATMUL_MXU1", ["cases", 0, "op"], "matmull"), "matmull is not a shared operation"),
    ("mx_gemmini", ("VPU_EXEC.vpu_exec", ["cases", 0, "writes", 0, "format"], "bf61"), "bf61 is not a declared format"),
])
def test_misspelled_names_are_refused(target, change, reason):
    design = edited(target, change)
    with pytest.raises(ValueError, match=reason):
        validate(design.isa, design.software["memories"], design.numerics["formats"])


def test_described_commands_never_shrink():
    described = {name: len(coverage(design.isa)["operation"]) for name, design in DESIGNS.items()}
    assert described["gemmini"] >= 11 and described["atlas"] >= 33 and described["mx_gemmini"] >= 7


def test_the_checker_names_no_target():
    names = set(DESIGNS) | {row["id"].lower() for design in DESIGNS.values() for row in design.isa["instructions"]}
    memories = {m for design in DESIGNS.values() for m in (*design.software["memories"], *design.isa.get("state", {}))}
    for module in (checker_module, operands_module, command_checks):
        tree = ast.parse(Path(module.__file__).read_text())
        words = {n.value.lower() for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        words |= {n.id.lower() for n in ast.walk(tree) if isinstance(n, ast.Name)}
        # A fence is also what the host does in every recorded trace.
        assert not words & ((names | memories) - operands_module.OPS - {"fence"}), module.__name__


# ---- loads that may finish in either order ------------------------------------------------------


def second_load(stream, *between, host=64):
    """A second load into the rows of the first, with ``between`` issued before it."""
    first = commands(stream, "MVIN.")[0]
    at, command, fields = stream[first]
    again = [at, command, {**fields, "host_address": fields["host_address"] + host}]
    return stream[:first + 1] + list(between) + [again]


@pytest.mark.parametrize("target", ["gemmini", "mx_gemmini"])
def test_two_loads_into_the_same_rows_need_a_wait_or_a_use_in_between(target):
    stream = gemmini()[0] if target == "gemmini" else mx_gemmini()
    raced = second_load(stream)
    with pytest.raises(Refuted, match="scratchpad row 0 while an earlier load"):
        check_limits(DESIGNS[target], raced)
    check_limits(DESIGNS[target], second_load(stream, [0, None, {}]))  # a fence orders them
    check_limits(DESIGNS[target], second_load(stream, host=0))  # the same bytes: the order does not matter


def test_using_the_rows_orders_the_loads():
    stream, _ = gemmini()
    first = commands(stream, "MVIN.")[0]
    use = stream[first + 1:commands(stream, "COMPUTE_PRELOADED")[0] + 1]
    check_limits(DESIGNS["gemmini"], second_load(stream, *use))


def test_only_a_target_that_says_so_has_unordered_loads():
    stream, _ = gemmini()
    ordered = copy.copy(DESIGNS["gemmini"])
    mover = {k: v for k, v in ordered.software["transfers"]["dma"].items() if k != "unordered"}
    object.__setattr__(ordered, "software", {**ordered.software, "transfers": {"dma": mover}})
    check_limits(ordered, second_load(stream))


@pytest.mark.parametrize("scale, first, second, wrong", [
    (0x3F800000, 1, 1, None), (0x3F800000, 0, 1, "earlier load"), (0x3F800000, 1, 0, "earlier load"), (0x3F000000, 0, 0, "earlier load"),
])
def test_loads_that_only_add_may_overlap(scale, first, second, wrong):
    """Into the accumulator when the scale is one; a scaled load goes to the scratchpad, and is a load too."""
    design = DESIGNS["gemmini"]
    fields = {key: dict.fromkeys(own, 0) for key, _, own, _ in operands_module.commands(design.isa)}
    summed = int(scale == 0x3F800000)
    setting = {**fields["CONFIG.load"], "config_type": 1, "scale_bits": scale, "host_stride_bytes": 64, "block_stride": 16}

    def load(at, add):
        return at, "MVIN.move_in", {**fields["MVIN.move_in"], "host_address": 4096 * at, "destination_rows": 2, "destination_columns": 4,
                                    "destination_is_accumulator": summed, "destination_accumulate": add * summed}

    stream = [(0, "CONFIG.load", setting), (1, None, {}), load(2, first), load(3, second)]
    if wrong is None:
        return check_limits(design, stream)
    with pytest.raises(Refuted, match=wrong):
        check_limits(design, stream)
    check_limits(design, [*stream[:3], (3, None, {}), stream[3]])  # a wait in between settles it


def test_a_number_split_between_two_bus_words_loses_a_carry():
    """The RTL test found this: the spec describes an adding load only when each number is aligned."""
    design = DESIGNS["gemmini"]
    fields = {key: dict.fromkeys(own, 0) for key, _, own, _ in operands_module.commands(design.isa)}
    setting = (0, "CONFIG.load", {**fields["CONFIG.load"], "config_type": 1, "host_stride_bytes": 64, "block_stride": 16})
    for add, address in ((0, 4097), (1, 4096)):
        load = {**fields["MVIN.move_in"], "host_address": address, "destination_rows": 2, "destination_columns": 4,
                "destination_is_accumulator": 1, "destination_accumulate": add}
        check_limits(design, [setting, (1, "MVIN.move_in", load)])
    with pytest.raises(Abstained, match="multiples of 4 bytes"):
        check_limits(design, [setting, (1, "MVIN.move_in", {**load, "host_address": 4097})])


def test_a_race_fails_the_grade():
    stream, io = gemmini()
    at = commands(stream, "MVIN.")[1]
    stream.insert(at, [0, "MVIN.move_in", {**stream[at][2], "host_address": stream[at][2]["host_address"] + 16}])
    with pytest.raises(Refuted, match="earlier load"):
        check_matmul(DESIGNS["gemmini"], stream, **io)


@pytest.mark.parametrize("name,field,code", [
    ("CONFIG.store", "activation", 2),
    ("CONFIG.store", "activation", 3),
    *(("MVOUT", "source_norm_command", n) for n in range(1, 8)),
])
def test_readout_must_establish_a_plain_host_write(name, field, code):
    stream, io = gemmini()
    stream[commands(stream, name)[0]][2][field] = code
    with pytest.raises(Abstained, match="not described"):
        check_matmul(DESIGNS["gemmini"], stream, **io)
