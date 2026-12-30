"""Exercise the bound MX loop protocol from RV64 instructions and independent RTL geometry."""

import json
import struct
from pathlib import Path

import pytest

from merlin.common.digest import sha256_bytes
from merlin.contracts import load_design
from merlin.tools.cca import analysis
from merlin.tools.cca.lifting import Program, lift, load_target
from merlin.tools.cca.block_scaled import analyze as analyze_mx
from merlin.tools.cca.block_object import _ports, _project
from merlin.tools.circt.facts import Fact, FactSet
from tests.unit.tools.cca.test_mx_hardware_loops import RTL_NAMES, storage

MX = Path(__file__).resolve().parents[4] / "examples/designs/mx_gemmini"


def _facts(scale_depth=128):
    instructions = load_design(MX / "spec").isa["instructions"]
    entries = [{"compare": "==", "pattern": f"b{op['match'] >> 25:07b}", "value": op["match"] >> 25,
                "name": RTL_NAMES.get(op["match"] >> 25, op["id"]), "defined_at": None, "decoded_in": ["Decoder"]}
               for op in instructions if op["id"] != "MX_READ_SMEM"]
    return FactSet("gemmini-mx", "Gemmini", {}, [
        Fact("command.io_cmd_bits_inst_funct", "command", "", {"entries": entries, "field_width": 7}),
        Fact("storage.ScratchpadBank.mem", "storage", "", storage(4, 4096, 128)),
        Fact("storage.AsymmetricTwoPortSyncMem.banks", "storage", "", storage(2, 256, 1024, slices=2)),
        Fact("storage.ScalingFactorMem.subs", "storage", "",
             storage(1, scale_depth, 128) | {"banks": 8, "total_bytes": 128 * scale_depth}),
    ])


def test_named_commands_still_need_matching_rtl():
    facts = _facts()
    facts.top = "Other"
    with pytest.raises(ValueError, match="matching design"):
        load_target(MX / "spec", facts)
    facts.top = "Gemmini"
    catalog = facts.facts[0].value
    catalog["field_width"] = 6
    with pytest.raises(ValueError, match="selector pattern"):
        load_target(MX / "spec", facts)
    catalog["field_width"] = 7
    catalog["entries"][0]["value"] ^= 1
    with pytest.raises(ValueError, match="selector value"):
        load_target(MX / "spec", facts)
    facts.facts.append(facts.facts[0])
    with pytest.raises(ValueError, match="one RTL command catalog"):
        load_target(MX / "spec", facts)


@pytest.fixture(scope="module")
def target():
    return load_target(MX / "spec", _facts())


def _pair(target, *, reload=False, fence=True, dst=128, half=0, seed=False, b_end=256, max_events=200, late=False):
    """Issue two 32x32 products using four A and four B tiles. Reuse B in the second."""
    code, data = bytearray(), bytearray()

    def issue(funct, a, b):
        # ld t0,offset(a0); ld t1,offset+8(a0); RoCC(t0,t1)
        for rd, value in ((5, a), (6, b)):
            code.extend(struct.pack("<I", len(data) << 20 | 10 << 15 | 3 << 12 | rd << 7 | 3))
            data.extend(struct.pack("<Q", value))
        code.extend(struct.pack("<I", funct << 25 | 6 << 20 | 5 << 15 | 3 << 12 | 0x7b))

    def wait():
        code.extend(struct.pack("<I", 0x0ff0000f))

    def loop(a, b, c, scale_flags, acc):
        issue(0, 2, 2)
        issue(26, 0x9000 | 2 << 33 | 2 << 42 | 2 << 51 | scale_flags, 1)
        issue(9, 0, 2 << 32 | 2 << 16 | 2)
        issue(24, a, b)
        issue(8, int(acc), c << 32 | 0x238)
        wait()

    if not late:
        issue(0, 0x1c004, 1 << 48)
    issue(27, 0x4000, 32)
    issue(27, 0x5000, 1 << 32 | 32)
    if late:
        issue(0, 0x1c004, 1 << 48)
    wait()
    issue(0, 0x100101, 32)
    for start in (0, 192):
        for row in range(start, start + 64, 16):
            issue(2, 0x10000 + row * 16, 16 << 48 | 16 << 32 | row)
    loop(0, 256, 512, 0, False)
    issue(33, 512 | 512 << 28 | 128 << 42, 0x40000024)
    wait()
    issue(34, 512 | dst << 14 | 1 << 28 | int(not reload) << 29 | 0x9000 << 30, 32 | 32 << 16)
    if fence:
        wait()
    if reload:
        issue(27, 0x9000, 32)
        wait()
    loop(128, b_end, 768, half << 60, seed)
    code.extend(struct.pack("<I", 0x8067))
    program = Program("pair", sha256_bytes(code + data), "elf", [(0x1000, code, "code"), (0x2000, data, "data")],
                      {"main": 0x1000})
    return lift(program, target, entry="main", registers={"a0": 0x2000}, max_events=max_events)


def test_mx_resident_edge_and_exact_reload_control(target):
    reports = [analysis.analyze(_pair(target, reload=reload))["block_scaled"] for reload in (False, True)]
    for report in reports:
        assert report["coverage"] == "declared_path", report["barriers"]
        assert report["capacity"]["accumulator_rows"] == 512
        assert report["capacity"]["disagreeing_models"] == []
        assert report["launches"][1]["scratchpad_rows"] == {"A": [128, 192], "B": [192, 256], "C": [768, 896]}
        witness, = report["witnesses"]
        assert (witness["scale_half"], witness["scale_bytes"], witness["shape"]) == (0, 32, [32, 32])
        dependencies = {e["operand"]: e for e in report["dependencies"] if e["consumer"] == witness["consumer"]}
        assert dependencies["A_codes"]["producers"] == [witness["producer"]]
        assert dependencies["A_scales"]["producers"] == [witness.get("reload", witness["producer"])]
    resident, reload = (r["witnesses"][0] for r in reports)
    assert resident["kind"] == "resident_requantization"
    assert reload["kind"] == "requant_scale_reload" and reload["host_bytes"] == [0x9000, 0x9020]
    assert reload["consumer"] == resident["consumer"] + 2


def test_accumulator_seed_from_prior_launch(target):
    result = analyze_mx(_pair(target, seed=True))
    assert [r["kind"] for r in result["witnesses"]] == ["resident_requantization", "split_k_accumulation"]
    assert result["witnesses"][1]["accumulator_rows"] == [0, 16]


@pytest.mark.parametrize("change,reason", [
    ({"fence": False}, "missing full fence"), ({"half": 1}, "missing A_scales"),
    ({"dst": 112}, "missing A_codes producer"), ({"b_end": 192}, "overlapping"),
    ({"max_events": 11}, "incomplete command path"),
])
def test_no_witness_after_incomplete_or_inconsistent_evidence(target, change, reason):
    result = analyze_mx(_pair(target, **change))
    assert result["coverage"] == "prefix_only" and not result["witnesses"]
    assert reason in result["barriers"][0]["reason"]


def test_reject_rtl_scale_depth_drift_and_check_model_pin(target):
    with pytest.raises(ValueError, match="scale_memory"):
        load_target(MX / "spec", _facts(64))
    model = target.spec["dataflow"]["model_limits"]["spike-mx"]
    for mode in ("functional", "cycle-approx"):
        option, = json.loads((MX / f"sims/{mode}.json").read_text())["options"]
        binaries = option["binaries"]
        assert model["spike_sha256"] == binaries["spike"]["sha256"]
        assert model["extension_sha256"] == binaries["extension"]["sha256"]
        assert model["params_sha256"] == binaries["gemmini-params"]["sha256"]
    # libgemmini 0b6b8300, spike/gemmini.cc:159. MX entries occupy eight bytes.
    assert model["accumulator_rows"] == 64 * 1024 // (16 * 8)


def test_model_capacity_drift_does_not_expand_rtl_storage(target):
    from copy import deepcopy

    lifted = deepcopy(_pair(target))
    lifted["target"]["spec"]["dataflow"]["model_limits"]["spike-mx"]["accumulator_rows"] *= 2
    capacity = analyze_mx(lifted)["capacity"]
    assert capacity["disagreeing_models"] == ["spike-mx"]
    assert capacity["accumulator_rows"] == 512


def test_port_projection_checks_all_three_address_sets_and_retirement(target):
    lifted = _pair(target)
    witness, = analyze_mx(lifted)["witnesses"]
    event = lifted["events"][witness["producer"]]
    tx = {"issued": 1, "reservation_retired": 80,
          "operands": {"src": 512, "dst": 128, "m": 32, "n": 32, "scale_addr": 0x9000},
          "ports": {"codes": [[2 + i, 128 + i] for i in range(64)], "host_scales": [[65, 0x9000]],
                    "resident_scales": [[66 + i, i * 8] for i in range(4)]}}
    doc = {"complete": True, "transactions": [tx]}
    assert _ports(doc, event, witness, target.spec["block_object"])["ports"]["resident_scales"]["writes"] == 4
    tx["ports"]["codes"][5][1] -= 1
    with pytest.raises(ValueError, match="codes port"):
        _ports(doc, event, witness, target.spec["block_object"])
    tx["ports"]["codes"][5][1] += 1
    tx["reservation_retired"] = 68
    with pytest.raises(ValueError, match="resident_scales port"):
        _ports(doc, event, witness, target.spec["block_object"])


def test_physical_projection_checks_words_and_shifted_operands(target):
    lifted = _pair(target)
    event = lifted["events"][1]
    event["seq"] = 0
    lifted["events"] = [event]
    word = next(int(s["word"], 16) for s in lifted["sites"] if s["pc"] == event["pc"])
    invocation = [{"pc": event["pc"], "word": word, "rs1": 0x4000, "rs2": 32}]
    buf = {"a": {"address": 0x2000, "bytes": 32}}
    arg = {"buffer": "a", "address_mask": 0xffff, "address_shift": 1, "byte_offset": 0, "or_bits": 0,
           "immediate": None}
    phys = [{"kind": "command", "funct": 27, "rs1": arg,
             "rs2": arg | {"buffer": None, "immediate": 32, "address_mask": None, "address_shift": 0}}]
    assert _project(lifted, phys, invocation, buf)[0]["tensors"] == ["a"]
    arg["byte_offset"] = 8
    with pytest.raises(ValueError, match="rs1"):
        _project(lifted, phys, invocation, buf)


def test_dma_trace_checks_directions_addresses_and_data():
    from merlin.tools.cca.block_object import _transfers

    event = {"seq": 1, "reads": {"ranges": [[0, 1]]}, "memory": {"ranges": [[4, 6]]}}
    writes = {}
    fields = ["mem", "0x0", "mem", "0x5", "0xff", "mem", "0x4", "0xab"]
    _transfers(event, fields, writes)
    assert writes == {4: 0xab, 5: 0xff}
    with pytest.raises(ValueError, match="duplicate"):
        _transfers(event, fields, writes)
    for effects in (fields[:-3], ["mem", "0x1", *fields[2:]], fields[:-1], [*fields[:-1], "0xf123"]):
        with pytest.raises(ValueError):
            _transfers(event, effects, {})


def test_block_graph_follows_the_protocol_under_arbitrary_instruction_names(target):
    from copy import deepcopy

    lifted = deepcopy(_pair(target))
    expected = analyze_mx(lifted)["witnesses"]
    spec = lifted["target"]["spec"]
    spec["target"] = "independent_device"
    spec["dataflow"]["profile"] = "other_protocol"
    protocol = spec["dataflow"]["protocol"]
    names = {name: f"operation_{index}" for index, name in enumerate(protocol["commands"])}
    protocol["commands"] = {names[key]: value for key, value in protocol["commands"].items()}
    for event in lifted["events"]:
        if event["name"] != "fence":
            event["name"] = names[event["name"]]
    for loop in lifted["hardware_loops"]:
        loop["command"] = names[loop["command"]]
    assert expected and analyze_mx(lifted)["witnesses"] == expected
    del protocol["commands"][lifted["hardware_loops"][0]["command"]]
    assert not analyze_mx(lifted)["witnesses"]


def test_unknown_output_format_cannot_inherit_a_tiled_footprint(target):
    from copy import deepcopy

    lifted = deepcopy(_pair(target))
    protocol = lifted["target"]["spec"]["dataflow"]["protocol"]
    protocol["outputs"] = {key: "opaque" for key in protocol["outputs"]}
    result = analyze_mx(lifted)
    assert result["coverage"] == "prefix_only" and not result["witnesses"]
    assert result["barriers"][0]["reason"] == "unsupported output encoding"


def test_entry_state_is_a_condition_on_reuse(target):
    from merlin.tools.cca.block_scaled import compare

    early = analyze_mx(_pair(target, reload=True))
    late = analyze_mx(_pair(target, late=True))
    assert late["coverage"] == "conditional_on_reset"
    assert early["coverage"] == "declared_path"
    assert late["conditions"][0]["reads"][0]["producers"][0]["reset_layout"] == 0
    assert late["witnesses"][0]["kind"] == "resident_requantization"
    hints = []
    compare({"block_scaled": early}, {"block_scaled": late}, hints)
    assert not hints


def test_graph_checks_reaching_scale_owner(target):
    lifted = _pair(target)
    reads = lifted["hardware_loops"][-1]["planes"]["reads"]
    reads[0]["producers"][0]["step"] -= 1
    graph = analyze_mx(lifted)
    assert graph["coverage"] == "prefix_only" and not graph["witnesses"]
    assert "scale producer disagrees" in graph["barriers"][0]["reason"]
