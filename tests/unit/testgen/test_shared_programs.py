import json

import numpy as np
import pytest

from merlin.testgen.support.programs import share_programs

PROGRAM = """"builtin.module"() ({{
  "func.func"() <{{sym_name = "forward", function_type = (tensor<2xi8>) -> tensor<2xi8>, arg_attrs = [{{prov.arg_name = "{name}"}}]}}> ({{
  ^bb0(%0: tensor<2xi8>):
    %1 = "arith.{op}"(%0, %0) {{prov.aten = "aten.{name}.default"{extra}}} : (tensor<2xi8>, tensor<2xi8>) -> tensor<2xi8>
    "func.return"(%1) : (tensor<2xi8>) -> ()
  }}) : () -> ()
}}) : () -> ()
"""


@pytest.fixture
def suite(tmp_path):
    rows = []

    def add(name, op="andi", values=(1, 2), extra="", **fields):
        folder = tmp_path / "tests" / f"case-{len(rows):03d}"
        folder.mkdir(parents=True)
        (folder / "program.mlir").write_text(PROGRAM.format(name=name, op=op, extra=extra))
        np.savez(folder / "tensors.npz", arg0=np.array(values, np.int8), out0=np.array(values, np.int8))
        rows.append({"overload": name, "call": name, "source": "region", "mlir_sha256": name,
                     "directory": str(folder.relative_to(tmp_path)), **fields})
        return rows[-1]

    return tmp_path, rows, add


def test_calls_that_import_to_one_program_share_it_and_keep_their_rows(suite):
    root, rows, add = suite
    first, second = add("alias"), add("detach")
    share_programs(root, rows)
    assert [row["overload"] for row in rows] == ["alias", "detach"]
    assert first["directory"] == second["directory"] and first["mlir_sha256"] == second["mlir_sha256"]
    assert [path.name for path in (root / "tests").iterdir()] == ["case-000"]


def test_a_different_operation_value_or_anchor_keeps_its_own_program(suite):
    root, rows, add = suite
    add("a"), add("a", op="ori"), add("a", values=(1, 3)), add("a", extra=", prov.int8_conversion = 1 : i64")
    share_programs(root, rows)
    assert len({row["directory"] for row in rows}) == 4


def test_the_shared_program_is_one_that_pytorch_can_replay(suite):
    root, rows, add = suite
    add("emitted", source="emitted"), add("alias")
    share_programs(root, rows)
    assert {row["directory"] for row in rows} == {"tests/case-001"}


def test_a_case_with_its_own_device_commands_keeps_them(suite):
    root, rows, add = suite
    add("a", register_probe={"directory": "image"}), add("a", register_probe={"directory": "image"})
    share_programs(root, rows)
    assert len({row["directory"] for row in rows}) == 2


def test_a_case_without_a_program_is_left_alone(suite):
    root, rows, add = suite
    add("alias")
    rows.append({"overload": "exp", "source": "region", "status": "export_refused"})
    before = json.dumps(rows[-1])
    share_programs(root, rows)
    assert json.dumps(rows[-1]) == before
