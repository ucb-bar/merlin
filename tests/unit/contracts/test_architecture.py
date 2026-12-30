"""Examples of typed hardware sections, state and issue constraints."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts.structure import component_specs
from merlin.contracts.architecture import Halt, Storage, Transfers
from merlin.contracts.authored import _call_bundled
from merlin.contracts.dataflow import (
    Engine,
    check_issue,
    dataflow,
    exclusive,
    handoffs,
    parallel,
)
from merlin.contracts.formulas import Formula, Symbols
from merlin.contracts.isa.block_stream import Retained
from merlin.contracts.isa.effects import action
from merlin.contracts.isa.equations import Address, Bytes, Equations
from merlin.contracts.isa.rocc import SourceRegisters, bits
from merlin.contracts.isa.rv32 import RV32I, Commands
from merlin.contracts.isa.traffic import Traffic
from merlin.contracts.isa.traversal import Bursts, TileGrid
from merlin.contracts.isa.word_stream import ordered_commands
from merlin.contracts.iteration import MATMUL
from merlin.contracts.programming import Memory

DESIGNS = Path(__file__).parents[3] / "examples/designs"


def test_issue_permissions_are_independent_of_permitted_handoffs():
    dot = Engine("dot", ("contract",))
    reduce = Engine("reduce", ("sum",))
    scale = Engine("scale", ("shift",))
    route = (dot | reduce).feeds(scale)
    flow = dataflow(route, parallel(dot, scale), exclusive(dot, reduce), scale.requires(reduce)).record()
    assert handoffs(flow, {"sum"}, {"shift"}) == [["reduce", "scale"]]
    check_issue(flow, {"dot", "scale"}, {"reduce"})
    with pytest.raises(ValueError, match="completion"):
        check_issue(flow, {"scale"}, set())
    with pytest.raises(ValueError, match="exclusive"):
        check_issue(flow, {"dot", "reduce"}, set())
    with pytest.raises(ValueError, match="no declared"):
        check_issue(route.record(), {"reduce", "scale"}, set())
    with pytest.raises(ValueError, match="contradictory"):
        dataflow(exclusive(scale, dot), parallel(dot, scale)).record()
    with pytest.raises(ValueError, match="cyclic"):
        dataflow(reduce.requires(dot), dot.requires(reduce)).record()


def test_ports_share_the_same_verified_layout():
    ram = Memory("ram", 128, 8, 8, "byte", banks=2)
    assert Storage((ram,))["ram"] is ram
    with pytest.raises(ValueError, match="unique"):
        Storage((ram, ram))
    with pytest.raises(ValueError, match="positive cycle"):
        Transfers((), cycles={"copy": 0})
    with pytest.raises(ValueError, match="halt"):
        Halt(0, 0, "read")


def test_retained_bits_and_protocol_fields_are_checked_against_encoding():
    registers = SourceRegisters(rs1=(bits("keep", 1), bits("format", 5, 2)))
    state = Retained("WRITE", "mode", registers, preserve_when="keep")
    assert str(state.fields.format) == "WRITE.mode.keep0.format"
    with pytest.raises(ValueError, match="Boolean"):
        replace(state, preserve_when="format")
    with pytest.raises(ValueError, match="no such"):
        _ = state.fields.typo
    form = {"name": "mode", "registers": registers.records()}
    port = Traffic([{"id": "WRITE", "payloads": [form]}], {})
    port.add("config", "WRITE", operation=action("configure", output="mode.typo"))
    with pytest.raises(ValueError, match="protocol field"):
        port.check_operations()


def test_decode_families_are_joined_by_selector():
    word = RV32I.custom(0x5B, function=(31, 28))
    left = Commands.by(word, "function", FILL=5, SEND=1)
    right = Commands.by(word, "function", RESET=3)
    assert ordered_commands(left, right) == ("SEND", "RESET", "FILL")
    with pytest.raises(ValueError, match="unambiguous"):
        ordered_commands(left, left)


def test_tile_ports_have_one_source_for_burst_counts_and_ranges():
    v = Symbols()
    grid = TileGrid(MATMUL.bind(v.m, v.n, v.k), (v.dm, v.dn, v.dk), Formula.constant(8), Formula.constant(1 << 16))
    source = grid.port(
        "lhs", "panel", Address(v.src), stride=v.pitch, pitch=Bytes(v.pitch), element=Bytes(1), when=v.enabled
    )
    ports = Bursts({"READ": (source, 3)})
    assert str(ports.equations["panel_blocks"]) == str(source.burst(3))
    assert str(ports.counts["READ"]) == str(source.requests(v.panel_blocks))
    assert list(ports.regions())
    with pytest.raises(ValueError, match="distinct"):
        Bursts({"READ": (source, 3), "OTHER": (source, 1)})
    with pytest.raises(ValueError, match="repeated"):
        Equations(Equations(n=v.count), n=1)
    with pytest.raises(TypeError, match="symbolic"):
        Equations(n=True)


@pytest.mark.parametrize("spec", component_specs(DESIGNS), ids=lambda p: p.parent.name)
def test_derived_architecture_has_one_identity_for_every_role_and_effect(spec):
    report, sources = _call_bundled(spec, "architecture")
    assert set(sources) == {p.name for p in spec.glob("*.py")}
    assert report["commands"].keys() == report["effects"].keys()
    assert report["commands"] and report["paths"]
    if "indexed" in report["commands"].values():
        for key, role in report["commands"].items():
            effect = report["effects"][key]
            if role == "indexed":
                assert effect["local"] == "indexed_ports"
            elif role in {"load", "store"}:
                assert effect["read_footprint" if role == "load" else "write_footprint"]
        if set(report["commands"].values()) == {"indexed"}:
            assert not report["state_consumers"]
    else:
        assert report["state_consumers"]
    assert all(set(path["instructions"]) <= report["commands"].keys() for path in report["paths"])


def test_block_state_consumers_and_conversion_paths():
    report, _ = _call_bundled(DESIGNS / "mx_gemmini/spec", "architecture")
    reads = report["state_consumers"]
    assert reads["CONFIG.execute.strides_only0.out_format"] == ["LOOP_CONV_WS", "LOOP_WS", "MVOUT", "STORE_SPAD"]
    assert reads["CONFIG_SCALE_MEM.dram"] == reads["CONFIG.execute.strides_only0.out_format"]
    assert report["banks"]["CONFIG.load"] == "stream"
    assert "CONFIG.load.0.byte_stride" not in reads
    assert {"MVIN", "LOOP_WS"} <= set(reads["CONFIG.load.stream0.byte_stride"])
    assert report["controllers"]["LOOP_WS"]["slots"] == 2
    assert report["effects"]["MVIN2"]["local"] == "unresolved"
    assert report["effects"]["CONFIG"]["local"] == "no_local_access"
    assert {
        (row["operation"], row["destination"]) for row in report["paths"] if "SPAD_REQUANT" in row["instructions"]
    } == {("block_codes", "scratchpad"), ("block_scales", "host")}


def test_load_guard_counts_bytes_and_allows_exact_end():
    from merlin.contracts.isa.effect_expression import Expr

    doc, _ = _call_bundled(DESIGNS / "mx_gemmini/spec", "command_binding")
    guard = doc["memory_reads"]["LOAD_CMD"]["requires"]
    env = {
        "destination_is_accumulator": 0,
        "destination_accumulate": 0,
        "destination_garbage": 0,
        "CONFIG_CMD.load.stream0.pixel_repeats": 1,
        "CONFIG_CMD.load.stream0.byte_stride": 16,
        "destination_rows": 2,
        "destination_columns": 8,
        "sw.mesh_dim": 16,
        "host_address": (1 << 40) - 24,
        "bytes.operand": 1,
    }
    check = Expr(guard, set(env))
    assert check(env)
    assert not check(env | {"host_address": env["host_address"] + 1})
    assert not check(env | {"bytes.operand": 2})


def test_gate_carries_condition_and_bound_separately():
    from merlin.contracts.isa.effects import footprint
    from merlin.contracts.isa.equations import Transfer

    v = Symbols()
    transfer = Transfer("window", Address(v.address), Bytes(v.length))
    (region,) = footprint(transfer.when(v.enabled, requires=v.length <= 8))["regions"]
    assert str(region["when"]) == "enabled"
    assert str(region["requires"]) == "length <= 8"
    with pytest.raises(TypeError, match="symbolic"):
        transfer.when(True)
