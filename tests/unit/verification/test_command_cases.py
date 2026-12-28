"""Generated single-command programs: what they contain and what they predict, without a simulator."""

import random
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode, decode_payload
from merlin.contracts.isa.operands import is_setting
from merlin.oot import spec_test
from merlin.verification.command_cases import Generator, altered
from merlin.verification.command_stream import Abstained, Machine

ROOT = Path(__file__).resolve().parents[3]
DESIGNS = {name: load_design(ROOT / "examples/designs" / name / "spec") for name in ("gemmini", "atlas", "mx_gemmini")}
INPUTS = random.Random(0).randbytes(16384)


def generator(target, seed=0):
    return Generator(DESIGNS[target], seed=seed, inputs=INPUTS, input_at=0x88000000, output_at=0x88100000, output_size=65536)


def described(target):
    return [key for key, form in generator(target).isa.forms.items() if not is_setting(form)]


@pytest.mark.parametrize("target, key", [(t, k) for t in DESIGNS for k in described(t)])
def test_every_described_command_gets_a_case_that_ends_in_its_effect(target, key):
    """Except for an operation that the spec only names, when it describes no way out for the result."""
    for seed in range(8):
        try:
            case = generator(target, seed).case(key)
        except Abstained:
            assert not any(case["op"] for case in generator(target).isa.forms[key]["cases"])
            return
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
