"""Construct bounded-exact integer tests without a backend or an agent."""

from __future__ import annotations

import hashlib
import random

from merlin.verification.design_reference import matmul


def generate_matmul(design, case_name: str, *, max_elements: int = 1_000_000) -> dict:
    design.validate()
    case = next((row for row in design.application["matmuls"] if row["name"] == case_name), None)
    if case is None:
        raise ValueError(f"unknown matrix-product case {case_name!r}")
    mapping = design.software["mappings"][case["mapping"]]
    arithmetic = design.numerics["reductions"][mapping["reduction"]]
    if arithmetic["unsupported"] is not None:
        if design.numerics["formats"][arithmetic["operand"]]["kind"] != "floating":
            raise NotImplementedError(arithmetic["unsupported"])
        # The integer reference does not apply; a declared block-scaled rule may.
        from .block_scaled import generate_block_scaled

        try:
            return generate_block_scaled(design, case, max_elements=max_elements)
        except NotImplementedError as error:
            raise NotImplementedError(f"{arithmetic['unsupported']} {error}") from error
    if design.application["acceptance"]["kind"] != "exact_integer":
        raise ValueError("this generator requires an explicit exact-integer policy")
    formats = design.numerics["formats"]
    operand = formats[arithmetic["operand"]]
    partial = formats[arithmetic["partial_sum"]]
    accumulator = formats[arithmetic["accumulator"]]
    if any(fmt["kind"] != "signed_integer" for fmt in (operand, partial, accumulator)):
        raise NotImplementedError("bounded-exact generation currently supports signed integers")
    result_format = formats[arithmetic["result"]]
    if (result_format["kind"] != "signed_integer" or result_format["bits"] != accumulator["bits"]
            or operand["bits"] >= result_format["bits"]):
        raise NotImplementedError("this generator requires widening integer products with raw accumulator readout")
    m, k, n, bound = case["m"], case["k"], case["n"], case["input_bound"]
    if bound is None:
        raise ValueError("test generation needs an explicit integer input bound")
    if bound >= 1 << (operand["bits"] - 1):
        raise ValueError("input bound does not fit the operand type")
    if min(k, mapping["tile"][2]) * bound**2 >= 1 << (partial["bits"] - 1) or k * bound**2 >= 1 << (accumulator["bits"] - 1):
        raise ValueError("input bound does not prove every partial sum fits")
    if type(max_elements) is not int or max_elements < 1 or m * k + k * n + m * n > max_elements:
        raise ValueError("test exceeds the selected element budget")
    storage = design.tile_storage(case["mapping"])
    if not storage["fits"]:
        raise ValueError("the declared minimum tile allocation exceeds on-chip capacity")
    generator = design.application.get("reference_kernels", {}).get(case_name)
    if generator is not None:
        if bound < 2:
            raise ValueError("authored input generator requires a bound of at least two")
        lhs, rhs = (
            _authored_matrix(generator["algorithm"], case["seed"], name, rows, columns)
            for name, (rows, columns) in zip(generator["inputs"], ((m, k), (k, n)), strict=True)
        )
    else:
        rng = random.Random(case["seed"])
        lhs = [[rng.randint(-bound, bound) for _ in range(k)] for _ in range(m)]
        rhs = [[rng.randint(-bound, bound) for _ in range(n)] for _ in range(k)]
    expected = matmul(design, case["mapping"], lhs, rhs)
    mathematical = [[sum(lhs[row][inner] * rhs[inner][column] for inner in range(k))
                     for column in range(n)] for row in range(m)]
    if expected != mathematical:
        raise ValueError("declared arithmetic does not match the bounded mathematical matrix product for this test")
    bits = operand["bits"]
    result_bits = formats[arithmetic["result"]]["bits"]
    a, b, c = f"tensor<{m}x{k}xi{bits}>", f"tensor<{k}x{n}xi{bits}>", f"tensor<{m}x{n}xi{result_bits}>"
    program = f'''module {{
  func.func @forward(%lhs: {a}, %rhs: {b}) -> {c} {{
    %zero = arith.constant 0 : i{result_bits}
    %empty = tensor.empty() : {c}
    %initial = linalg.fill ins(%zero : i{result_bits}) outs(%empty : {c}) -> {c}
    %result = linalg.generic {{
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    }} ins(%lhs, %rhs : {a}, {b}) outs(%initial : {c}) {{
    ^bb0(%a: i{bits}, %b: i{bits}, %sum: i{result_bits}):
      %wide_a = arith.extsi %a : i{bits} to i{result_bits}
      %wide_b = arith.extsi %b : i{bits} to i{result_bits}
      %product = arith.muli %wide_a, %wide_b : i{result_bits}
      %next = arith.addi %sum, %product : i{result_bits}
      linalg.yield %next : i{result_bits}
    }} -> {c}
    func.return %result : {c}
  }}
}}
'''
    return {"schema": "merlin.design_test", "design_sha256": design.sha256, "case": dict(case),
            "inputs": {"lhs": lhs, "rhs": rhs}, "expected": expected, "program": program,
            "checks": {"numerical": "exact_integer", "reference_matches_mathematical_product": True,
                       "device_execution": "not_checked"},
            "minimum_tile_storage": storage, "source_hashes": dict(design.source_hashes),
            **({"generator": dict(generator)} if generator else {})}


def _authored_matrix(algorithm, seed, name, rows, columns):
    key = f"{algorithm}/{seed}/{name}/{rows}/{columns}".encode("utf-8")
    values = hashlib.shake_256(key).digest(rows * columns)
    return [[byte % 5 - 2 for byte in values[start:start + columns]]
            for start in range(0, len(values), columns)]
