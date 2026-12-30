"""Word-indexed Atlas control and register evidence without external tools."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.tools.cca.images import load_image
from merlin.tools.cca.registers import register_dependencies
from merlin.contracts import isa, load_design
from merlin.contracts.isa.command_binding import _spec_layout
from merlin.contracts.isa.command_effects import command_effects
from merlin.contracts.isa.effect_memory import EffectError, LocalMemory
from merlin.contracts.isa.host import HostMachine
from merlin.tools.cca import word_image as atlas


DESIGN = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"


def test_raw_image_is_little_endian_and_requires_complete_words(tmp_path):
    path = tmp_path / "image.bin"
    for data in (b"", b"\x73\0\0"):
        path.write_bytes(data)
        with pytest.raises(ValueError, match="whole instruction"):
            load_image(path)
    path.write_bytes(b"\x73\0\0\0")
    assert load_image(path).words == [0x73]


def test_shape_specific_ports_bind_logical_and_transfer_bytes():
    from xdsl.dialects.builtin import FunctionType, TensorType, i16, i32

    from merlin.contracts.hardware.images import ImageLayout, TileFrame

    frame = TileFrame(base=0, size=1024, guard=16, window=256, register_bytes=64, result_registers=2,
                      mapping_fields={}, shaped_ports={
                          ("i16", (8,)): ImageLayout("short", "row", 2),
                          ("i32", (1,)): ImageLayout("word", "linear", 4, transfer_bytes=16),
                      })
    image = SimpleNamespace(namespace="plain", layouts={"i16": ImageLayout("short", "columns", 2)})
    layout = frame.bind(image, 4096, 8)
    abi = {"namespace": image.namespace, "tile": 8, "abi": layout}
    signature = FunctionType.from_lists([TensorType(i16, (8,))], [TensorType(i32, (1,))])
    row = dict(address=0, index=0, dtype="short", layout="row", bytes=16)
    value = dict(address=128, index=0, dtype="word", layout="linear", bytes=16, logical_bytes=4)
    ports = dict(schema=layout["schema"], inputs=[row], outputs=[value])
    assert atlas._ports(ports, signature, abi)["outputs[0]"]["bytes"] == 16
    for wrong in ({"logical_bytes": 16}, {"bytes": 4}, {"address": 8}):
        with pytest.raises(ValueError, match="placed ABI|disjoint"):
            atlas._ports({**ports, "outputs": [value | wrong]}, signature, abi)
    with pytest.raises(ValueError, match="no image layout"):
        atlas._ports(ports, FunctionType.from_lists([TensorType(i16, (2, 4))], []), abi)
    with pytest.raises(ValueError, match="large enough"):
        replace(frame, register_bytes=4).bind(image, 4096, 8)


def test_only_executed_compute_commands_witness_a_selected_mapping():
    def stages(engine):
        return {"stages": [{"role": role, "instruction": engine + role}
                           for role in ("load_weights", "first_product", "next_product", "readout")]}

    software = {"mappings": {name: stages(name) for name in ("left", "right")},
                "elementwise_mappings": {"clip": {"instruction": {"id": "clamp"}}}}
    selected = ("left", "clip")
    issued = {"leftload_weights", "leftnext_product", "clamp"}
    atlas._check_mappings(software, selected, issued)
    with pytest.raises(ValueError, match="unselected products"):
        atlas._check_mappings(software, selected, issued | {"rightfirst_product"})
    with pytest.raises(ValueError, match="no executed instruction.*left"):
        atlas._check_mappings(software, selected, issued - {"leftnext_product"})
    with pytest.raises(ValueError, match="no executed instruction.*clip"):
        atlas._check_mappings(software, selected, issued - {"clamp"})


def test_only_reaching_writes_can_justify_each_live_output():
    schedule = {"steps": [
        {"inputs": [0, 1], "outputs": [2], "mapping": "product"},
        {"inputs": [2], "outputs": [3], "mapping": "clamp"},
    ], "returns": [3, 2]}
    assert atlas._required_mappings(schedule) == [{"product", "clamp"}, {"product"}]
    abi = {"weight_reads": {"mul": 0}, "weight_writes": {"set": 0}, "slot": "slot", "local": "store"}
    outputs = [{"address": 4, "bytes": 4}, {"address": 8, "bytes": 4}]
    transfers = [{"event": i, "bytes": [address, address + 4], "local_rows": [row, row + 1], "direction": "write"}
                 for i, row, address in ((3, 1, 4), (4, 0, 8), (5, 0, 4))]

    def event(index, name, reads=(), writes=()):
        def rows(indices):
            return [{"memory": "store", "rows": [i, i + 1]} for i in indices]
        return {"name": name, "seq": index, "fields": {"slot": 0},
                "effects": {"local_reads": rows(reads), "local_writes": rows(writes)}}

    events = [event(0, "set"), event(1, "mul", writes=[0]), event(2, "limit", reads=[0], writes=[1]),
              event(3, "write"), event(4, "write")]
    product = {"set", "mul"}
    assert dict(atlas._output_commands(events, transfers, abi, outputs)) == {0: product | {"limit"}, 1: product}
    with pytest.raises(ValueError, match="unwritten"):
        list(atlas._output_commands(events[:-1], transfers, abi, outputs))
    with pytest.raises(ValueError, match="weight write"):
        list(atlas._output_commands(events[1:], transfers, abi, outputs))
    events.append(event(5, "write"))
    assert dict(atlas._output_commands(events, transfers, abi, outputs)) == {0: product, 1: product}
    events[-1]["host_writes_since_previous"] = [{"range": [8, 9]}]
    with pytest.raises(ValueError, match="scalar store"):
        list(atlas._output_commands(events, transfers, abi, outputs))

    # A neighboring live row cannot justify a missing consumer on a block copy.
    move = event(3, "copy", reads=[0, 1], writes=[1, 2])
    dma = [dict(event=4, bytes=[4, 12], local_rows=[1, 3], direction="write")]
    reaches = atlas._output_commands([*events[:3], move, events[4]], dma, abi, outputs, row_copies={"copy"})
    assert dict(reaches) == {0: product | {"copy"}, 1: product | {"limit", "copy"}}


def test_local_copy_uses_the_loaded_bytes_and_the_value_that_reached_the_store():
    from dataclasses import asdict

    from merlin.contracts.hardware.bank_ports import BankPort, Occupancy
    from merlin.contracts.isa.command_binding import Layout, Pattern, Target
    from merlin.tools.cca.lifting import Program, lift

    port = BankPort("scratch", 2, 3, 4, {"read": Occupancy(1), "write": Occupancy(1)}, wrap_scalar=True)
    patterns = [Pattern("get", 0x7f, 3, "", None), Pattern("put", 0x7f, 0x23, "", None)]
    target = Target("tiny", HostMachine(32, "word", 0, ""), patterns,
                    {"get": Layout(spec="read"), "put": Layout(spec="write")}, {}, {}, (), (), {}, "", "",
                    spec={"semantics": {"bank_port": asdict(port)}}, timing_isa={"instructions": []})
    abi = dict(local="scratch", weight_reads={}, weight_writes={})
    transfer = dict(event=2, direction="write", bytes=[64, 68], local_rows=[1, 2])
    outputs = [dict(address=64, bytes=4)]
    row = dict(memory="scratch", rows=[0, 1])

    def copy(update, *extra):
        # Load x1 at wrapped address 32, overwrite the source, store x2 at byte 4.
        words = [0x0000000f, 0x02002083, 0x0000000f, update, 0x00202223, *extra, 0x0000000f, 0x73]
        events = lift(Program("copy", "", "words", [], {}, words), target)["events"]
        for event, name in zip(events, ("compute", "clobber", "send"), strict=True):
            event.update(name=name, effects={"local_reads": [], "local_writes": [row]})
        return dict(atlas._output_commands(events, [transfer], abi, outputs))[0]

    assert copy(0x00008113) == {"compute", "get", "put"}  # mv x2, x1
    assert not copy(0x00108113)  # addi x2, x1, 1
    assert not copy(0x00008113, 0x00000223)  # sb x0, 4(x0) overwrites one byte
    with pytest.raises(ValueError, match="invalid row"):
        port.scalar_location(24)


def test_transfer_completion_protects_local_rows_and_cyclic_command_slots():
    abi = dict(load="in", store="out", wait="sync", local="scratch")
    controller = dict(channel="tag", ring_slots=2)

    def check(*commands, before_wait=()):
        events = []
        for pc, (name, channel, row) in enumerate(commands):
            access = dict(memory="scratch", rows=[row, row + 1], columns=4)
            effects = {"local_writes" if name == "in" else "local_reads": [access]}
            events.append(dict(seq=pc, pc=pc, name=name, fields={"tag": channel}, effects=effects,
                               reads={"ranges": [[0, 4]]}))
            if name == "sync":
                events[-1]["scalar_accesses_since_previous"] = before_wait
        return atlas._dma_schedule(events, None, abi, controller)[0]

    load = "in", 0, 2
    wait = "sync", 0, 0
    reader = "read", 0, 2
    assert check(wait, load, ("read", 0, 3), wait, reader)[0]["wait"] == 3
    with pytest.raises(ValueError, match="before DMA wait"):
        check(load, ("sync", 1, 0), reader, wait)
    access = dict(pc=7, memory="scratch", row=2, kind="load")
    with pytest.raises(ValueError, match="word 7 .*before DMA wait"):
        check(load, wait, before_wait=[access])
    with pytest.raises(ValueError, match="unresolved"):
        check(load, wait, before_wait=[{"pc": 7, "unknown": "unresolved address"}])
    with pytest.raises(ValueError, match="pending DMA"):
        check(load)
    with pytest.raises(ValueError, match="command slot"):
        check(load, ("in", 1, 3), ("sync", 1, 0), ("in", 1, 3), wait)


def test_branch_slot_and_stalls_are_checked_against_words():
    design = load_design(DESIGN)
    # BEQ x0, x0, +2 words. One ADDI delay slot, seven explicit cycles, ECALL.
    words = [0x00000263, 0x00000013, 0x00701067, 0x00000073]
    machine = HostMachine(xlen=32, pc_unit="word", delay_slots=1, extensions="")
    catalog = design.isa["instructions"]
    names = [isa.decode(catalog, w)[0] for w in words]
    from merlin.contracts.isa.command_binding import binding_document
    target = SimpleNamespace(spec=binding_document(DESIGN), machine=machine, layouts={n: SimpleNamespace(spec=n) for n in names},
                             classify=lambda w: SimpleNamespace(name=isa.decode(catalog, w)[0]))
    ops, entries = [], []
    for pc, kind in enumerate(["branch", "alu_imm", "delay", "trap"]):
        common = dict(word_index=pc, operation=f"atlas.{kind}", word_hex=f"{words[pc]:08x}")
        entries.append(dict(common, byte_offset=4 * pc))
        ops.append(dict(common, fields={}, word_u32=words[pc], control={"kind": "sequential"}))
    ops[0]["control"] = {"kind": "conditional_direct", "target_word_index": 2, "fallthrough_word_index": 2,
                         "delay_slot_word_index": 1}
    entries[0]["direct_target_word_index"] = 2
    entries[1]["delay_slot_for_word_index"] = ops[1]["delay_slot_for_word_index"] = 0
    entries[2]["explicit_stall_cycles"] = ops[2]["explicit_delay_cycles"] = 7
    ops[3]["control"] = {"kind": "trap"}
    physical = {"schema": "atlas.physical_program.v1", "instructions": ops,
                "entry_word_index": 0, "word_count": 4, "pc_unit": "instruction_word", "word_endianness": "little",
                "timing_state": "timed", "timing_provider": "test",
                "selected_rtl_revision": design.configuration["constants"]["REVISION"]}
    word_map = {"schema": "atlas.machine_word_map.v1", "word_count": 4, "operations": entries}
    rows = atlas._verify_map(word_map, physical, words, target, design)
    assert rows[1]["delay_slot_for"] == 0 and rows[2]["explicit_delay_cycles"] == 7
    for row, key in ((0, "direct_target_word_index"), (1, "delay_slot_for_word_index"),
                     (2, "explicit_stall_cycles"), (3, "byte_offset")):
        entries[row][key] += 1
        with pytest.raises(ValueError, match=f"word {row}"):
            atlas._verify_map(word_map, physical, words, target, design)
        entries[row][key] -= 1

    # A word can be encodable but impossible to issue even with interlocks.
    words[2] = isa.encode(catalog, "VADD_BF16", {"destination": 0, "lhs": 12, "rhs": 44})
    with pytest.raises(ValueError, match="VADD_BF16 at word 2: .*read bank 12"):
        atlas._verify_map(word_map, physical, words, target, design)
    physical["timing_state"] = "untimed"
    with pytest.raises(ValueError, match="timed"):
        atlas._verify_map(word_map, physical, words, target, design)


def test_mxu_pair_wrap_is_derived_from_the_selected_register_file():
    design = load_design(DESIGN)
    name = "VMATPOP_BF16_MXU0"
    mode = next(m for m in design.isa["instructions"] if m["id"] == name)
    layout = _spec_layout(mode, "scalar_register", design.isa["state"])
    storage = LocalMemory("mreg", 2048, 32, 64, 32, 8, "array")
    effects = command_effects(
        {name: {"scope": "operand_only", "register_files": {"mreg": {"memory": "mreg", "rows": "32"}}}},
        None, {name: layout}, set(), {}, {}, {"mreg": storage},
        operand_slices={(7, 6): "operand.io_instr.12_7"}, spec_constants={},
    )
    access, = effects[name].writes
    assert [r["rows"] for r in access.evaluate({"destination": 63}, ())] == [[2016, 2048], [0, 32]]
    with pytest.raises(EffectError, match="crosses"):
        replace(access, wraps=False).evaluate({"destination": 63}, ())


def test_raw_register_edges_do_not_prove_completion_or_cross_a_clobber():
    def event(seq, read=(), write=()):
        return {"seq": seq, "effects": {"scope": "operand_only", "local_reads": read, "local_writes": write}}

    first = {"memory": "mxu0_weights", "rows": [0, 32]}
    other = {"memory": "mxu1_weights", "rows": [0, 32]}
    tile = {"memory": "mreg", "rows": [32, 64]}
    events = [event(0, write=[first]), event(1, read=[other]), event(2, read=[first], write=[tile]),
              event(3, read=[tile]), event(4, write=[dict(tile, wait_for_readers=False, operand_fact="rtl")]),
              {"seq": 5, "effects": {"unknown": "opaque"}}, event(6, read=[first])]
    result = register_dependencies({"events": events})
    assert result["resolved_reads"] == {"mxu0_weights": 1, "mreg": 1}
    assert result["timing"] == "unverified" and result["limitations"]["unresolved_register_reads"] == 2
    hazard, = result["reader_bypasses"]
    assert (hazard["readers"], hazard["writer"]) == ([3], 4)


def test_completion_obligations_distinguish_issue_from_observed_writes():
    from merlin.testgen.qualification.resources import describe

    resources = describe(load_design(DESIGN))
    spec = {"names": {"column": "VREDSUM_BF16"}, "semantics": resources}
    events = [{"seq": i, "name": name, "effects": {"local_reads": [], "local_writes": []}}
              for i, name in enumerate(("column", "VEXP", "VEXP2", "VADD_BF16"))]
    r = register_dependencies({"target": {"spec": spec}, "events": events})["completion"]
    col = r["instructions"]["VREDSUM_BF16"]
    assert col["responses"] == [128] and col["writes"] == [64] and col["first"] == 0
    assert r["observed_writebacks"] is None and r["row_ports"]["banks"] == 32
    assert r["required_releases_between_adjacent_pool_issues"] == {"shared_logic": 1, "insufficient_slots": 1}
    assert [(row["prior"], row["issue"]) for row in r["examples"]] == [(1, 2), (2, 3)]


def test_load_projection_uses_encoded_gaps_and_abstains_at_branches():
    design = load_design(DESIGN)
    rows = [{"control": {"kind": "sequential"}} for _ in range(3)]

    def timing(gap):
        commands = [("SELD", dict(scale_register=1, rs1=0, immediate=0)), ("DELAY", dict(cycles=gap)),
                    ("ADDI", dict(rd=3, rs1=0, immediate=1))]
        words = [isa.encode(design.isa["instructions"], *item) for item in commands]
        return atlas._load_timing(design, words, rows)["load_timing"]

    assert timing(0)["status"] == timing(2)["status"] == "no_conflict"
    assert timing(1)["checks"] == [
        dict(pc=0, instruction="SELD", port="scalar", issue=0, response=3, stalls=0),
        dict(pc=2, instruction="ADDI", issue=4, stalls=1),
    ]
    rows[1]["control"]["kind"] = "conditional_direct"
    assert timing(1)["status"] == "unresolved"
