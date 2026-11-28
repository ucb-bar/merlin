from merlin.tools.circt import decode, operands


def test_slices_name_their_field_and_link_decoding(design, flow, sources):
    decoded = decode.extract(design, flow, sources)
    facts = {f.id: f for f in operands.extract(design, flow, sources, decoded)}
    rows = facts["operand.io_cmd_rs1.7_4"].value
    assert (rows["low"], rows["width"], rows["names"]) == (4, 4, ["rows"])
    use = rows["uses"][0]
    assert use["module"] == "Ctrl" and use["rtl"] == "src/acc/Ctrl.scala:14:22"
    assert "LOAD_CMD" in use["decoded_in_module"]
    assert "operand.io_cmd_rs1.15_0" not in facts  # whole-field copies are transport, not operands
