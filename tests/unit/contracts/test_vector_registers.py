"""One vector instruction stream can use several lengths, widths, aliases and policies."""

from dataclasses import replace
from fractions import Fraction

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import encode
from merlin.verification.vector_registers import VectorRegisters


@pytest.fixture
def cpu():
    return VectorRegisters(load_design("examples/designs/rvv/spec"), register_bits=256)


def issue(cpu, name, **fields):
    return cpu.step(encode(cpu.modes, name, fields))


def configure(cpu, length, bits=8, group=1, **policies):
    cpu.scalars[1] = length
    raw = cpu.control.encode(bits, group, **policies)
    return issue(cpu, "VSETVLI", rd=2, rs1=1, vtype=raw)


def test_configuration_transitions_and_observed_lengths(cpu):
    cpu.start = 3
    first = issue(cpu, "VSETIVLI", rd=1, avl=13, vtype=192)
    assert (first.length, cpu.start, first.tails, first.masked) == (13, 0, True, True)
    keep = issue(cpu, "VSETVLI", rd=0, rs1=0, vtype=9)
    assert keep.mode.element_bits == 16 and keep.mode.group == 2
    assert keep.length == 13 and keep.destination is None and 0 not in cpu.scalars
    with pytest.raises(ValueError, match="unchanged capacity"):
        issue(cpu, "VSETVLI", rd=0, rs1=0, vtype=24)
    assert cpu.setting is keep
    with pytest.raises(ValueError, match="alternate format"):
        issue(cpu, "VSETIVLI", rd=1, avl=5, vtype=0x100)
    assert cpu.setting is keep and cpu.scalars[1] == 13
    maximum = issue(cpu, "VSETVLI", rd=1, rs1=0, vtype=7)
    assert maximum.length == cpu.scalars[1] == 16
    assert configure(cpu, 0, 16, Fraction(1, 2)).length == 0
    assert configure(cpu, 256, 8, 8).length == 256
    cpu.scalars.update({1: 37, 2: 146})
    word = encode(cpu.modes, "VSETVL", {"rd": 3, "rs1": 1, "rs2": 2})
    for choice in (None, 0, 18, 33, True):
        with pytest.raises(ValueError, match="19, 32"):
            cpu.step(word, length=choice)
        assert 3 not in cpu.scalars
    for choice in range(19, 33):
        current = VectorRegisters(load_design("examples/designs/rvv/spec"), register_bits=256, scalars=cpu.scalars)
        first = current.step(word, length=choice)
        assert first.length == current.scalars[3] == choice
        assert current.step(word).length == choice
        with pytest.raises(ValueError, match="inconsistent length"):
            current.step(word, length=32 if choice == 19 else 19)
        assert current.setting == first and current.scalars[3] == choice

    # Read both old registers before changing either, including on illegal settings.
    cpu.scalars[2] = 4
    bad = issue(cpu, "VSETVL", rd=2, rs1=1, rs2=2)
    assert (bad.mode, bad.encoded, bad.length, cpu.scalars[2]) == (None, 1 << 63, 0, 0)
    with pytest.raises(ValueError, match="illegal vector configuration"):
        issue(cpu, "VADD_VV", vd=8, vs2=4, vs1=2, vm=1)
    assert issue(cpu, "VSETIVLI", rd=0, avl=0, vtype=0).length == 0


def test_zero_length_preserves_partially_known_registers(cpu):
    small = cpu.mode(8)
    data = tuple(None if i % 2 == 0 else i for i in range(32))
    cpu.vectors.write(4, small, data)
    configure(cpu, 0, 32, tails=True, masked=True)
    row = issue(cpu, "VMUL_VV", vd=4, vs2=1, vs1=2, vm=0)
    assert row.activity.preserved == 255 and row.activity.agnostic == 0
    assert cpu.vectors.read(4, small) == data


def test_alias_and_cross_register_masked_product(cpu):
    mode = configure(cpu, 38, group=2).mode
    byte = cpu.mode(8)
    cpu.vectors.write(0, byte, [0x55] * 32)
    cpu.vectors.write(2, mode, list(range(64)))
    cpu.vectors.write(4, mode, [253] * 64)
    row = issue(cpu, "VMUL_VV", vd=2, vs2=2, vs1=4, vm=0)
    assert row.sources == (range(2, 4), range(4, 6))
    assert row.destination == range(2, 4) and row.mask_register == 0
    expected = tuple((-3 * i) & 255 if i < 38 and i % 2 == 0 else i for i in range(64))
    assert row.accepts(expected)
    assert cpu.vectors.read(3, byte) == expected[32:]
    assert not row.accepts(expected[:-1])
    assert not row.accepts([*expected[:-1], 255])
    assert not row.accepts([False, *expected[1:]])


@pytest.mark.parametrize("word", [0x082203D7, 0x08320357, 0x08228357, 0x08220057])
def test_reserved_groups_and_overlapping_mask_are_inadmissible(cpu, word):
    configure(cpu, 6, group=2)
    with pytest.raises(ValueError, match="misaligned|predicate register"):
        cpu.step(word)


def test_fractional_tail_ambiguity_cannot_leak_into_a_consumer(cpu):
    mode = configure(cpu, 3, group=Fraction(1, 8), tails=True, masked=True).mode
    cpu.vectors.write(0, mode, [5] * 32)
    cpu.vectors.write(1, mode, [4] * 32)
    cpu.vectors.write(2, mode, [5] * 32)
    cpu.vectors.write(3, mode, [7] * 32)
    word = encode(cpu.modes, "VSUB_VV", {"vd": 3, "vs2": 2, "vs1": 1, "vm": 0})
    with pytest.raises(ValueError, match="observed"):
        cpu.step(word, observed=[1, 3, 1] + [255] * 29)
    assert cpu.vectors.read(3, mode) == (7,) * 32
    row = cpu.step(word)
    assert row.activity.active == 5 and row.activity.preserved == 0
    assert row.values == (1, None, 1) + (None,) * 29
    assert row.accepts([1, 7, 1] + [7, 255] * 14 + [255])
    assert not row.accepts([1, 2, 1] + [255] * 29)
    configure(cpu, 32)
    with pytest.raises(ValueError, match="agnostic input at active lane 1"):
        issue(cpu, "VADD_VV", vd=2, vs2=3, vs1=1, vm=1)
    assert cpu.vectors.read(2, mode) == (5,) * 32


def test_widen_overlap_only_at_high_end_and_whole_source(cpu):
    wide = configure(cpu, 32, 32, 4).mode
    cpu.vectors.write(11, cpu.mode(8), list(range(224, 256)))
    with pytest.raises(ValueError, match="high end"):
        issue(cpu, "VSEXT_VF4", vd=8, vs2=8, vm=1)
    row = issue(cpu, "VSEXT_VF4", vd=8, vs2=11, vm=1)
    assert row.destination == range(8, 12)
    assert row.values == tuple(i % (1 << 32) for i in range(-32, 0))
    assert cpu.vectors.read(8, wide) == row.values
    configure(cpu, 4, 32)
    with pytest.raises(ValueError, match="whole source"):
        issue(cpu, "VZEXT_VF4", vd=8, vs2=8, vm=1)
    with pytest.raises(ValueError, match="width"):
        issue(cpu, "VZEXT_VF8", vd=8, vs2=7, vm=1)


def test_masked_saturation_is_sticky_and_restart_is_a_capability(cpu):
    mode = configure(cpu, 4).mode
    cpu.vectors.write(0, mode, [0b1101] * 32)
    cpu.vectors.write(1, mode, [0, 127, 3, 4] * 8)
    cpu.vectors.write(2, mode, [1] * 32)
    fields = {"vd": 3, "vs1": 2, "vs2": 1, "vm": 0}
    row = issue(cpu, "VSADD_VV", **fields)
    assert not row.clipped and not cpu.saturated
    row = issue(cpu, "VSADD_VV", **{**fields, "vm": 1})
    assert row.clipped == 2 and cpu.saturated
    with pytest.raises(ValueError, match="pending"):
        cpu.clear_saturation(completed=False)
    assert row.values[:4] == (1, 127, 4, 5)
    cpu.start = 1
    with pytest.raises(ValueError, match="restart"):
        issue(cpu, "VSUB_VV", **fields)
    assert cpu.start == 1
    configure(cpu, 4)
    assert cpu.start == 0
    assert not issue(cpu, "VSUB_VV", **fields).clipped and cpu.saturated
    with pytest.raises(ValueError, match="pending"):
        cpu.read_saturation(completed=False)
    assert cpu.read_saturation(completed=True)
    assert cpu.read_saturation(completed=False)
    cpu.clear_saturation(completed=True)
    assert not cpu.read_saturation(completed=False)


def test_partial_restart_for_an_engine_that_supports_it():
    design = load_design("examples/designs/rvv/spec")
    design.software["dataflow"]["families"]["vector"]["control"]["restart"] = True
    design.validate()
    cpu = VectorRegisters(design, register_bits=128)
    mode = configure(cpu, 7).mode
    cpu.vectors.write(1, mode, [None, None] + [4] * 14)
    cpu.vectors.write(2, mode, [8] * 16)
    cpu.start = 2
    row = issue(cpu, "VADD_VV", vs2=1, vs1=2, vd=2, vm=1)
    assert row.values == (8, 8) + (12,) * 5 + (8,) * 9
    assert cpu.start == 0
    with pytest.raises(ValueError, match="incompatible"):
        cpu.vectors.read(1, replace(mode, register_bits=512))


def test_obligations_separate_vector_interpretation_from_execution():
    from merlin.testgen.qualification import guards, obligations, protocols, suite
    from merlin.testgen.qualification.operations import catalog
    from merlin.testgen.qualification.vectors import qualify_vectors

    design = load_design("examples/designs/rvv/spec")
    words = dict(suite.encodings(design.isa))
    protocols.padding(design.isa, words)
    report = obligations.evaluate(design, catalog(design)["forms"], words, protocols.controllers(design.isa, words),
                                  guards.generate(design.isa))
    explicit = qualify_vectors(design, register_bits=256)
    for key, entry in report["forms"].items():
        assert entry["status"]["execution"] == "unmeasured"
        assert entry["status"]["dataflow"] == "interpreted"
        evidence = entry["vector_evidence"]
        assert evidence["synthetic_width"] and not evidence["device_executed"]
        assert not explicit[key]["synthetic_width"] and explicit[key]["register_bits"] == 256
        if "accesses" in evidence:
            assert evidence["cases"] == 16
            assert evidence["accesses"] > 0 and entry["status"]["numerics"] == "not_applicable"
        elif key.startswith("VSET"):
            assert evidence["reserved"]["illegal"]
            assert evidence["cases"] == 89
        else:
            assert evidence["cases_sha256"] != explicit[key]["cases_sha256"]
            if key in ("VFADD_VV", "VFSUB_VV", "VFMUL_VV"):
                assert evidence["scalar_cases"] == evidence["cases"]
            else:
                assert 0 <= evidence["scalar_cases"] < evidence["cases"]


def test_reduction_reads_one_seed_and_observes_zero_length(cpu):
    configure(cpu, 6, group=2)
    cpu.vectors.write(0, cpu.mode(8), [0b101101] + [0] * 31)
    cpu.vectors.write(4, cpu.mode(8, 2), list(range(64)))
    cpu.vectors.write(3, cpu.mode(8), [250] + [11] * 31)
    result = issue(cpu, "VREDSUM_VS", vd=3, vs2=4, vs1=3, vm=0)
    assert result.values == (4,) + (11,) * 31
    assert result.sources == (range(4, 6), range(3, 4)) and result.destination == range(3, 4)
    configure(cpu, 0, group=2, tails=True)
    assert issue(cpu, "VREDSUM_VS", vd=3, vs2=4, vs1=9, vm=1).values == result.values


def test_floating_mode_must_be_live(cpu):
    configure(cpu, 1, bits=32)
    cpu.vectors.write(2, cpu.mode(32), [0x3F800000] * 8)
    cpu.vectors.write(3, cpu.mode(32), [0x33800000] * 8)
    fields = {"vd": 1, "vs2": 2, "vs1": 3, "vm": 1}
    with pytest.raises(ValueError, match="rounding"):
        issue(cpu, "VFADD_VV", **fields)
    for cpu.rounding, delta in enumerate([0, 0, 0, 1, 1]):
        assert issue(cpu, "VFADD_VV", **fields).values[0] == 0x3F800000 + delta
    configure(cpu, 1, bits=16)
    with pytest.raises(ValueError, match="binary32"):
        issue(cpu, "VFADD_VV", **fields)


def test_ordered_indices_are_byte_offsets_with_independent_grouping(cpu):
    from merlin.verification.vector_memory import MemoryWindow

    configure(cpu, 4, bits=16)
    cpu.scalars[1] = 0x2000
    memory = MemoryWindow(0x2000, bytearray(range(16)))
    cpu.vectors.write(2, cpu.mode(32, 2), [6, 4, 2, 6] + [None] * 12)
    fields = {"rs1": 1, "vs2": 2, "vm": 1, "nf": 0}
    load = encode(cpu.modes, "VLOXEI32", {**fields, "vd": 4})
    result = cpu.step(load, memory=memory)
    assert [a.address for a in result.accesses] == [0x2006, 0x2004, 0x2002, 0x2006]
    assert cpu.vectors.read(4, cpu.mode(16))[:4] == (0x706, 0x504, 0x302, 0x706)
    with pytest.raises(ValueError, match="overlaps"):
        cpu.step(encode(cpu.modes, "VLOXEI32", {**fields, "vd": 3}), memory=memory)
    cpu.vectors.write(4, cpu.mode(16), list(range(16)))
    cpu.step(encode(cpu.modes, "VSOXEI32", {**fields, "vs3": 4}), memory=memory)
    assert memory.data[6:8] == b"\x03\x00"


def test_floating_exceptions_only_accrue_on_retired_active_lanes(cpu):
    mode = configure(cpu, 2, bits=32).mode
    cpu.rounding = 0
    cpu.vectors.write(0, mode, [1] * 8)
    cpu.vectors.write(2, mode, [0x3F800000, 0x7F800001] * 4)
    cpu.vectors.write(3, mode, [0x3F800000] * 8)
    args = {"vd": 1, "vs2": 2, "vs1": 3}
    assert issue(cpu, "VFADD_VV", vm=0, **args).exceptions == 0
    word = encode(cpu.modes, "VFADD_VV", {**args, "vm": 1})
    with pytest.raises(ValueError, match="observed result"):
        cpu.step(word, observed=[0] * 8)
    assert cpu.exceptions == 0
    assert cpu.step(word).exceptions == 16
    assert issue(cpu, "VFADD_VV", vm=0, **args).exceptions == 0 and cpu.exceptions == 16
