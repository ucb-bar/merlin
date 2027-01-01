"""Generated single-command programs: what they contain and what they predict, without a simulator."""

import random
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode, decode_payload
from merlin.contracts.isa.operands import is_setting
from merlin.oot import spec_test
from merlin.verification.command_cases import Draft, Generator, altered
from merlin.verification.command_stream import Abstained, Machine, Refuted
from merlin.verification.tile_numerics import ConversionDisagreement

ROOT = Path(__file__).resolve().parents[3]
DESIGNS = {name: load_design(ROOT / "examples/designs" / name / "spec") for name in ("gemmini", "atlas", "mx_gemmini")}
INPUTS = random.Random(0).randbytes(16384)


def generator(target, seed=0, *, driver=None):
    return Generator(DESIGNS[target], seed=seed, inputs=INPUTS, driver=driver, input_at=0x88000000, output_at=0x88100000, output_size=65536)


# These forms now describe physical dependencies. The raw instruction probe
# still lacks an independent accumulator input and numerical readback path.
UNOBSERVED = {
    ("mx_gemmini", "COMPUTE_PRELOADED.compute_preloaded"),
    ("mx_gemmini", "COMPUTE_ACCUMULATE.compute_accumulate"),
    ("mx_gemmini", "STORE_SPAD.store_spad"),
    ("mx_gemmini", "LOOP_WS.loop_ws"),
}


def described(target):
    return [key for key, form in generator(target).isa.forms.items() if not is_setting(form)]


@pytest.mark.parametrize("target, key", [(t, k) for t in DESIGNS for k in described(t)])
def test_command_witness_or_explicit_missing_accumulator_path(target, key):
    if (target, key) in UNOBSERVED:
        with pytest.raises(Abstained, match="no described command moves accumulator from the host|simultaneous host"):
            generator(target).case(key)
        return
    for seed in range(5):
        try:
            case = generator(target, seed).case(key)
        except ConversionDisagreement as error:
            drivers = DESIGNS[target].numerics["policy"]["block_conversion"]
            assert error.report["first"]["values"].keys() == drivers.keys()
            variants = [generator(target, seed, driver=d).case(key) for d in drivers]
            assert all(v.steps == variants[0].steps and v.expected for v in variants)
            assert any(v.expected != variants[0].expected for v in variants)
            continue
        except ValueError as error:
            if "missing unary reference" not in str(error):
                raise
            rule = generator(target).isa.forms[key]["cases"][0]["numerical"]["rule"]
            table = DESIGNS[target].numerics["elementwise"][rule]
            assert table["rounding"] == "table" and table["sha256"] in str(error)
            return
        assert case.expected and key in [command for step in case.steps for command, _ in step]
        if key.startswith("VMATPUSH_W_"):
            assert any(op == "VMATMUL_" + key.rsplit("_", 1)[1]
                       for step in case.steps[case.target_step + 1:] for op, _ in step)
            assert None not in case.expected.values()


@pytest.mark.parametrize("target", ["gemmini"])
def test_every_byte_of_an_integer_design_is_predicted_or_marked(target):
    for key in described(target):
        values = generator(target).case(key).expected.values()
        assert any(v is not None for v in values) and all(v is None or 0 <= v < 256 for v in values)


def test_issued_words_decode_to_the_case():
    isa = DESIGNS["gemmini"].isa
    for command, fields in (issued for step in generator("gemmini").case("COMPUTE_ACCUMULATE.compute_accumulate").steps for issued in step):
        word, registers = spec_test.words(isa, command, fields)
        name, _ = decode(isa["instructions"], word)
        row = next(r for r in isa["instructions"] if r["id"] == name)
        form, found = decode_payload(row, dict(zip(("rs1", "rs2"), registers, strict=True)))
        assert (f"{name}.{form}", {k: v for r in found.values() for k, v in r.items()}) == (command, fields)


def test_fields_the_spec_does_not_mention_are_tried():
    cases = list(generator("gemmini").cases(each=1))
    names = [case.name for case in cases]
    assert any(name.startswith("MVOUT.mvout") and "with CONFIG.store out_rows=" in name for name in names)
    for rounded in ("MVOUT.mvout (rescale)", "MVIN.move_in (rescale)"):  # and predicted to the byte
        assert all(None not in case.expected.values() for case in cases if case.name == rounded) and rounded in names
    assert not any("pool_size" in name for name in names)  # the spec restricts it


def test_an_operand_that_the_spec_forgets_gets_a_size_and_data():
    """The hardware adds the second operand of a product. Without a size it adds nothing, and no test would show that."""
    forgets = next(design for what, design in altered(DESIGNS["gemmini"]) if what.startswith("COMPUTE_PRELOADED.compute case 0: without b_row"))
    operands = [fields for case in spec_test.generator(forgets, 0).cases(each=1) for step in case.steps for command, fields in step if command == "COMPUTE_PRELOADED.compute"]
    assert any(b["b_rows"] and b["b_columns"] and b["b_row"] < 16 and not b["b_is_accumulator"] for b in operands)


def test_a_result_window_taller_than_the_activation_is_unknown():
    case = generator("gemmini").case("COMPUTE_ACCUMULATE.compute_accumulate")
    activation_rows, tall = 3, 9
    settings = {command: fields for step in case.steps for command, fields in step}
    machine = Machine(DESIGNS["gemmini"], output=None)
    settings["PRELOAD.preload"] |= {"destination_rows": tall, "destination_accumulate": 0, "destination_row": 100}
    settings["COMPUTE_ACCUMULATE.compute_accumulate"]["a_rows"] = activation_rows
    for step in case.steps:
        for at, (command, fields) in enumerate(step):
            machine.issue(at, command, fields)
    stride = settings["CONFIG.execute"]["c_stride"]
    rows = [machine.memory["accumulator", 100 + r * stride, 0] for r in range(tall)]
    assert ("unknown",) not in rows[:activation_rows] and set(rows[activation_rows:]) == {("unknown",)}


def test_loading_no_weights_is_undecided():
    """COMPUTE_PRELOADED switches to the weights PRELOAD named, even when it named none."""
    case = generator("gemmini").case("COMPUTE_ACCUMULATE.compute_accumulate")
    machine = Machine(DESIGNS["gemmini"], output=None)
    with pytest.raises(Abstained, match="not described"):
        for step in case.steps:
            for at, (command, fields) in enumerate(step):
                machine.issue(at, command.replace("COMPUTE_ACCUMULATE.compute_accumulate", "COMPUTE_PRELOADED.compute"), fields)


@pytest.mark.parametrize("name, lhs, rhs", [("VADD_BF16", 12, 44), ("VMIN_BF16", 62, 30)])
def test_read_port_conflicts_cannot_be_interlocked(name, lhs, rhs):
    from merlin.contracts.isa.setting_effects import schedule

    design = DESIGNS["atlas"]
    operands = {"destination": 0, "lhs": lhs, "rhs": rhs}
    with pytest.raises(Refuted, match="contend for read bank"):
        Machine(design).issue(0, name, operands)
    with pytest.raises(ValueError, match="contend for read bank"):
        list(schedule(design.isa, [(name, operands)], interlocked=True))
    operands["rhs"] = lhs
    assert list(schedule(design.isa, [(name, operands)]))[0]["stalls"] == 0


@pytest.mark.parametrize("target, seed", [("gemmini", 1), ("mx_gemmini", 48)])
def test_probes_match_input_extents_before_storage_allocation(tmp_path, target, seed):
    from merlin.testgen.qualification.streams import generate

    report = generate(DESIGNS[target], tmp_path / "commands", seed=seed, attempts=1)
    missing = {key for design, key in UNOBSERVED if design == target}
    blocked = [row for row in report["cases"] if row["prediction"] == "blocked"]
    disputed = [row for row in blocked if "conversion_disagreement" in row["attempts"][0]]
    assert {row["form"] for row in blocked if row not in disputed} == missing
    expected = {"complete": len(report["cases"]) - len(blocked)}
    if blocked:
        expected["blocked"] = len(blocked)
    assert report["cases"] and report["predictions"] == expected
    for row in report["cases"]:
        if row in disputed:
            case = generator(target).isa.forms[row["form"]]["cases"][row["case"]]
            assert any(result["op"] == "block_codes" for result in case["results"])
            delta = row["attempts"][0]["conversion_disagreement"]
            assert delta["different_bytes"] > 0 and len(set(delta["first"]["values"].values())) > 1
            assert "selected" not in row and row["device"] == "unmeasured"
            continue
        if row in blocked:
            assert row["attempts"] == [
                {"refusal": f"{row['operation']}: dependencies declared without a standalone numerical evaluator"}
            ]
            continue
        attempt, = row["attempts"]
        assert attempt["unknown_bytes"] == 0 and attempt["distinguishing_bytes"] > 0


def test_product_witness_links_axes_across_configuration_and_issue():
    shapes = set()
    for seed in range(5):
        case = generator("gemmini", seed).case("COMPUTE_PRELOADED.compute", witness=True)
        step = dict(case.steps[case.target_step])
        left, other = step["COMPUTE_PRELOADED.compute"], step["PRELOAD.preload"]
        assert left["a_rows"] == other["destination_rows"]
        assert left["a_columns"] == other["preload_rows"]
        assert other["preload_columns"] == other["destination_columns"]
        shapes.add((left["a_rows"], left["a_columns"], other["destination_columns"]))
    assert len(shapes) > 1 and any(m != k != n for m, k, n in shapes)


def test_shape_fields_use_the_resolved_bank_and_preserve_other_slots():
    from types import SimpleNamespace

    isa = SimpleNamespace(forms={"EXEC": {"cases": []}}, settings={"cfg": "SET"}, limits={"SET": {"count": 15}})
    draft = Draft(isa, "EXEC", {"when": []})
    draft.assign(["this", "select"], 1)
    assert draft.extent(["last", "cfg", "select", "count"], 7) == 7
    assert draft.extent(["last", "cfg", 1, "count"], 12) == 7
    assert draft.extent(["last", "cfg", 0, "count"], 3) == 3
