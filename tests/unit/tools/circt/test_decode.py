from merlin.tools.circt import decode


def test_names_come_from_lines_cases_bounds_and_bitpats(design, flow, sources):
    facts = {f.id: f for f in decode.extract(design, flow, sources)}
    table = facts["decode.Ctrl.io_cmd_funct.7f"].value
    names = {(e["compare"], e["value"]): (e["name"], e["basis"]) for e in table["entries"]}
    assert names[("==", 2)] == ("LOAD_CMD", "named on the compare line")
    assert names[("==", 3)] == ("STORE_CMD", "case at src/acc/Ctrl.scala:10:9")
    assert names[(">", 9)][0] == ">= LOOP_FIRST"
    odd = facts["decode.Ctrl.io_cmd_funct.67"].value["entries"][0]
    assert (odd["pattern"], odd["name"], odd["basis"]) == ("b10??011", "ODD", "BitPat with the same pattern")


def test_every_entry_cites_its_compare(design, flow, sources):
    fact = next(f for f in decode.extract(design, flow, sources) if f.id == "decode.Ctrl.io_cmd_funct.7f")
    assert len(fact.evidence) == len(fact.value["entries"])
    assert str(fact.evidence[0].rtl[0]) == "src/acc/Ctrl.scala:8:26"
    assert fact.evidence[0].instance == "Top/ctrl" and '"comb.icmp"' in fact.evidence[0].ir


def test_catalog_collects_patterns_per_field(design, flow, sources):
    catalog = next(f for f in decode.extract(design, flow, sources) if f.kind == "command")
    assert catalog.id == "command.io_cmd_funct"
    assert [e["name"] for e in catalog.value["entries"]] == ["LOAD_CMD", "STORE_CMD", "ODD", ">= LOOP_FIRST"]
    assert catalog.value["entries"][0]["defined_at"] == "src/acc/ISA.scala:4:7"
