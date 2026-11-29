from merlin.tools.circt import compute, storage
from merlin.tools.circt.compute import _shape


def test_banks_group_by_stem_and_count_capacity(design, sources):
    facts = {f.id: f.value for f in storage.extract(design, sources)}
    spad = facts["storage.Spad.banks"]
    assert (spad["banks"], spad["depth"], spad["width"], spad["mask_bits"], spad["total_bytes"]) == (2, 1024, 64, 8, 16384)
    assert spad["authored"] and not facts["storage.Queue.ram"]["authored"]


def test_memories_written_together_at_one_address_are_one_word(design, sources):
    facts = {f.id: f for f in storage.extract(design, sources)}
    # one address and one write enable for both: a 64-bit word in two 32-bit memories, read in halves
    sliced = facts["storage.Acc.slices"]
    assert (sliced.value["banks"], sliced.value["slices"], sliced.value["depth"], sliced.value["width"],
            sliced.value["mask_bits"], sliced.value["total_bytes"]) == (1, 2, 256, 64, 4, 2048)
    assert "x 1 bank(s) x 256 x 64 bits (each word 2 memories of 32 bits at one address)" in sliced.summary
    assert [str(ref) for e in sliced.evidence for ref in e.rtl] == [
        "src/acc/Acc.scala:6:27", "src/acc/Acc.scala:6:27", "src/acc/Acc.scala:9:51", "src/acc/Acc.scala:9:51"]
    # one address but a write enable each: two banks selected by the enable
    rows = facts["storage.Acc.rows"].value
    assert (rows["banks"], rows["slices"], rows["depth"], rows["width"], rows["total_bytes"]) == (2, 1, 128, 32, 1024)
    # memories without ports are never taken for slices
    assert facts["storage.Spad.banks"].value["slices"] == 1


def test_repeated_multipliers_form_an_array(design):
    (fact,) = compute.extract(design)
    assert (fact.value["unit"], fact.value["count"], fact.value["shape"], fact.value["container"]) == ("PE", 4, [2, 2], "Top/mesh")
    assert fact.value["multipliers"] == [{"operand_bits": [16, 16], "result_bits": 16, "per_unit": 1}]


def test_unsuffixed_first_instance_is_index_zero():
    assert _shape(["a/lane/mul", "a/lane_1/mul", "a/lane/mul_1", "a/lane_1/mul_1"]) == [2, 2]


def test_stem_drops_every_trailing_index():
    assert [storage.stem(n) for n in ("subs_0", "subs_0_1", "banks_12", "mem")] == ["subs", "subs", "banks", "mem"]
