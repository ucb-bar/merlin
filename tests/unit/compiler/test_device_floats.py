"""A float computation goes to a mapping that computes it and declares an error limit, and only then."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.device_float import mapping as require
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_float_product, evaluate_virtual_tile, virtual_tile_signatures

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
MAPPINGS = {"gemmini": [], "atlas": ["mxu0_matmul", "mxu1_matmul"], "mx_gemmini": ["projection"]}

MAP = "affine_map<(d0, d1) -> (d0, d1)>"
PARALLEL = 'iterator_types = ["parallel", "parallel"]'
WIDE = """
    %{out}e = tensor.empty() : tensor<{shape}xf32>
    %{out} = linalg.generic {{indexing_maps = [{map}, {map}], {parallel}}} ins(%{source} : tensor<{shape}xf8E4M3FN>)
        outs(%{out}e : tensor<{shape}xf32>) {{
    ^bb0(%x : f8E4M3FN, %y : f32):
      %half = arith.extf %x : f8E4M3FN to bf16
      %w = arith.extf %half : bf16 to f32
      linalg.yield %w : f32
    }} -> tensor<{shape}xf32>"""


def program(bias=False):
    """What PyTorch computes for an FP8 matmul with a BF16 result: the sums are f32 numbers, rounded once at the end."""
    left, right = (WIDE.format(out=out, source=source, shape=shape, map=MAP, parallel=PARALLEL)
                   for out, source, shape in (("l", "a", "5x40"), ("r", "b", "40x7")))
    added = "%biased = arith.addf %x, %one : f32\n      %n = arith.truncf %biased" if bias else "%n = arith.truncf %x"
    return f"""module {{
  func.func @forward(%a : tensor<5x40xf8E4M3FN>, %b : tensor<40x7xf8E4M3FN>) -> tensor<5x7xbf16> {{{left}{right}
    %zero = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %e = tensor.empty() : tensor<5x7xf32>
    %seed = linalg.fill ins(%zero : f32) outs(%e : tensor<5x7xf32>) -> tensor<5x7xf32>
    %sums = linalg.matmul ins(%l, %r : tensor<5x40xf32>, tensor<40x7xf32>) outs(%seed : tensor<5x7xf32>) -> tensor<5x7xf32>
    %o = tensor.empty() : tensor<5x7xbf16>
    %rounded = linalg.generic {{indexing_maps = [{MAP}, {MAP}], {PARALLEL}}} ins(%sums : tensor<5x7xf32>)
        outs(%o : tensor<5x7xbf16>) {{
    ^bb0(%x : f32, %y : bf16):
      {added} : f32 to bf16
      linalg.yield %n : bf16
    }} -> tensor<5x7xbf16>
    func.return %rounded : tensor<5x7xbf16>
  }}
}}"""


def found(design, text):
    report = discover(design, text)
    return ([row["mapping"] for row in report.get("device_floats", ())],
            [row["code"] for row in report["refusals"]])


@pytest.mark.parametrize("name", MAPPINGS)
def test_a_product_is_found_by_its_formats_and_not_by_the_name_of_the_design(name):
    design = deepcopy(load_design(DESIGNS / name / "spec"))
    for view in (design.software, design.numerics, design.configuration, design.isa, design.application):
        view["target"] = "laboratory"
    mappings, refusals = found(design, program())
    assert mappings == MAPPINGS[name]
    assert refusals == ([] if mappings else ["unsupported_float_contraction"])


@pytest.mark.parametrize("name", ["atlas", "mx_gemmini"])
def test_a_product_stays_on_the_host_without_a_limit_or_a_rounding_of_its_own(name):
    design = deepcopy(load_design(DESIGNS / name / "spec"))
    assert found(design, program(bias=True)) == ([], ["float_product_not_rounded"])
    del design.application["acceptance"]["device_errors"]
    assert found(design, program()) == ([], ["float_product_without_error_limit"])


@pytest.mark.parametrize(("name", "mapping"), [(name, one) for name in MAPPINGS for one in MAPPINGS[name]])
def test_a_product_of_one_tile_is_the_tile_of_the_device(name, mapping):
    design = load_design(DESIGNS / name / "spec")
    signature = virtual_tile_signatures(design)[mapping]
    m, n, k = signature.mnk
    rng = np.random.default_rng(3)
    left, right = ((rng.choice([0, 128], (rows, columns)) | rng.integers(48, 72, (rows, columns))).astype(np.uint8)
                   for rows, columns in ((m, k), (k, n)))
    unscaled = np.full((max(m, n), 1), design.numerics["policy"]["operand_scale"]["bias"], np.uint8) if (
        signature.lane_precision) else None
    tile = [np.hstack([left, unscaled[:m]]), np.vstack([right, unscaled[:n].T])] if signature.lane_precision else [
        left, right.T if signature.transposed else right]
    seed = [bytes(2 * m * n)] if signature.seeded else []
    expected = evaluate_virtual_tile(design, mapping, *(part.tobytes() for part in tile), *seed)
    weights = right.T if signature.transposed else right
    assert evaluate_float_product(design, mapping, left.tobytes(), weights.tobytes(), m=m, k=k, n=n) == expected


BODIES = {
    "sum": "%r = arith.addf %x, %y : bf16",
    "difference": "%r = arith.subf %x, %y : bf16",
    "product": "%r = arith.mulf %x, %y : bf16",
    "larger": "%r = arith.maximumf %x, %y : bf16",
    "rectified": "%c = arith.constant 0.0 : bf16\n%p = arith.cmpf ule, %x, %c : bf16\n"
                 "%r = arith.select %p, %c, %x : bf16",
    "shifted": "%c = arith.constant 0.75 : bf16\n%r = arith.subf %c, %x : bf16",
    "exponential": "%r = math.exp %x : bf16",
    "inverse": "%c = arith.constant 1.0 : bf16\n%r = arith.divf %c, %x : bf16",
    "inverse_root": "%r = math.rsqrt %x : bf16",
    "logarithm": "%r = math.log %x : bf16",
}


def loop(body, rows, columns):
    kind, two = f"tensor<{rows}x{columns}xbf16>", "%y" in BODIES[body]
    names, block = (("%a", "%b"), ("%x", "%y")) if two else (("%a",), ("%x",))
    maps = ", ".join([MAP] * (len(names) + 1))
    return f"""module {{
  func.func @forward({", ".join(f"{name}: {kind}" for name in names)}) -> {kind} {{
    %e = tensor.empty() : {kind}
    %0 = linalg.generic {{indexing_maps = [{maps}], {PARALLEL}}} ins({", ".join(names)} : {", ".join([kind] * len(names))})
        outs(%e : {kind}) {{
    ^bb0({", ".join(f"{name}: bf16" for name in (*block, "%o"))}):
      {BODIES[body]}
      linalg.yield %r : bf16
    }} -> {kind}
    func.return %0 : {kind}
  }}
}}"""


@pytest.mark.parametrize(("name", "body", "mapping"), [
    ("atlas", "sum", "bias"), ("atlas", "difference", "subtract"), ("atlas", "rectified", "relu"),
    ("atlas", "exponential", "exp"), ("atlas", "logarithm", None),
    ("mx_gemmini", "sum", "add"), ("mx_gemmini", "shifted", "subtract"), ("mx_gemmini", "product", "multiply"),
    ("mx_gemmini", "larger", "maximum"), ("mx_gemmini", "rectified", "maximum"), ("mx_gemmini", "exponential", "exp"),
    ("mx_gemmini", "inverse", "reciprocal"), ("mx_gemmini", "inverse_root", "rsqrt"), ("mx_gemmini", "logarithm", None),
    ("gemmini", "sum", None)])
def test_lanes_are_found_by_their_numbers_and_not_by_the_name_of_the_operation(name, body, mapping):
    design = deepcopy(load_design(DESIGNS / name / "spec"))
    columns = design.software["elementwise_mappings"][mapping]["columns"] if mapping else 8
    if mapping:
        for table in (design.software["elementwise_mappings"], design.application["acceptance"]["device_errors"]["maximum"]):
            table["unit_7"] = table.pop(mapping)
        for names in design.software.get("dataflow", {}).get("engines", {}).values():
            names[:] = ["unit_7" if one == mapping else one for one in names]
    assert found(design, loop(body, 5, columns))[0][:1] == (["unit_7"] if mapping else [])


def test_lanes_need_a_limit_and_one_tile_of_the_operation_that_computes_them():
    design = deepcopy(load_design(DESIGNS / "mx_gemmini/spec"))
    row = design.software["elementwise_mappings"]["add"]
    fitting = loop("sum", row["max_rows"], row["columns"])
    assert found(design, fitting)[0] == ["add"]
    assert found(design, loop("sum", row["max_rows"] + 1, row["columns"]))[0] == []
    assert found(design, loop("sum", 5, row["columns"] + 1))[0] == []
    body = ir.entry_function(ir.parse(fitting)).body.block
    assert require(design, "add", body).shape == (row["max_rows"], row["columns"])
    with pytest.raises(InterfaceError, match="that computes them"):
        require(design, "subtract", body)
    del design.application["acceptance"]["device_errors"]["maximum"]["add"]
    assert found(design, fitting)[0] == []
