from merlin.tools.circt.facts import SourceRef
from merlin.tools.circt.ir import _drop_hw_parameters, type_bits


def test_ports_carry_names_widths_and_locations(design):
    top = design.modules["Top"]
    assert [(p.name, p.direction, p.width) for p in top.ports] == [
        ("clock", "input", None), ("io_cmd_funct", "input", 7), ("io_cmd_rs1", "input", 16), ("io_rows", "output", 4)]
    assert top.ports[1].rtl == (SourceRef("src/acc/Top.scala", 4, 14),)
    assert top.rtl == (SourceRef("src/acc/Top.scala", 3, 7),)


def test_instance_paths_cover_every_instance(design):
    assert design.paths["PE"] == ["Top/mesh/pe_0_0", "Top/mesh/pe_0_1", "Top/mesh/pe_1_0", "Top/mesh/pe_1_1"]
    assert design.module_at["Top/ctrl"] == "Ctrl"


def test_fused_locations_keep_source_and_firrtl_lines(design):
    from merlin.tools.circt.ir import source_refs
    op = next(o for o in design.modules["Ctrl"].ops("comb.icmp"))
    refs = source_refs(op.location)
    assert refs == (SourceRef("src/acc/Ctrl.scala", 8, 26), SourceRef("Accel.fir", 120, 5))
    assert refs[1].generated and not refs[0].generated


def test_parameter_attributes_are_dropped_before_parsing():
    text = 'parameters = [#hw.param.decl<"W": ui32> : ui32, #hw.param.decl<"F": none>], x = [1], parameters = []'
    assert _drop_hw_parameters(text) == "parameters = [], x = [1], parameters = []"


def test_array_types_have_bit_widths():
    assert type_bits("!hw.array<4xi8>") == 32
    assert type_bits("!hw.array<2x!hw.array<3xi2>>") == 12
