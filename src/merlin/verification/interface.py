"""Semantics of ``merlin_iface`` dispatches for the reference interpreter.

Written from the dialect's definition (``docs/lowering.md``), independently of the compiler
code that emits it: a dispatch runs its body on its operands; ``matmul`` is the exact
``i8 x i8`` sum in ``i32`` plus an optional per-column bias with two's-complement wrap;
``commit`` applies its epilogue in order (``relu`` in ``i32``; ``scale`` multiplies in
``f32``, rounds half to even, clamps to ``[-128, 127]`` and narrows to ``i8``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

PREFIX = "merlin_iface."


def _wrap_i32(values: np.ndarray) -> np.ndarray:
    return values.astype(np.int64).astype(np.uint32).view(np.int32)


def matmul(lhs: np.ndarray, rhs: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    total = np.matmul(lhs.astype(np.int64), rhs.astype(np.int64))
    if bias is not None:
        total = total + bias.astype(np.int64)
    return np.ascontiguousarray(_wrap_i32(total))


def commit(accumulator: np.ndarray, epilogue: list[str], scale: float | None) -> np.ndarray:
    value = accumulator
    for step in epilogue:
        if step == "relu":
            value = np.maximum(value, np.int32(0))
        elif step == "scale":
            scaled = value.astype(np.float32) * np.float32(scale)
            value = np.clip(np.round(scaled), np.float32(-128), np.float32(127)).astype(np.int8)
        else:
            raise ValueError(f"unknown epilogue step {step!r}")
    return np.ascontiguousarray(value)


def _name(op: Any) -> str:
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def evaluate_dispatch(op: Any, env: dict[int, Any], observe=None) -> list[np.ndarray]:
    """The dispatch's results; ``observe(body_op, value)`` sees every commit."""
    ordered = "contract_sha256" in op.attributes
    if ordered:
        import ml_dtypes

        from merlin.verification.design_reference import (
            bf16_bias,
            bf16_relu,
            ordered_fp8,
        )

    block = op.regions[0].blocks[0]
    local = {id(arg): env[id(value)] for arg, value in zip(block.args, op.operands, strict=True)}
    for inner in block.ops:
        name = _name(inner)
        args = [local[id(v)] for v in inner.operands]
        if name == PREFIX + "yield":
            return args
        if name == PREFIX + "matmul":
            if ordered:
                result = ordered_fp8(args[0].view(np.uint8), args[1].T.view(np.uint8)).astype(ml_dtypes.bfloat16)
            else:
                result = matmul(*args)
        elif name == PREFIX + "commit":
            epilogue = [a.data for a in inner.attributes["epilogue"].data]
            scale = inner.attributes["scale"].value.data if "scale" in inner.attributes else None
            if ordered:
                result = args[0]
                for stage in epilogue:
                    if stage not in ("bias", "relu"):
                        raise ValueError(f"unsupported ordered exit {stage}")
                    result = bf16_bias(result, args[1]) if stage == "bias" else bf16_relu(result)
                result = result.astype(ml_dtypes.bfloat16)
            else:
                result = commit(args[0], epilogue, scale)
            if observe is not None:
                observe(inner, result)
        else:
            raise ValueError(f"{name} is not a merlin_iface body operation")
        local[id(inner.results[0])] = result
    raise ValueError("a dispatch body ends with merlin_iface.yield")


__all__ = ["commit", "evaluate_dispatch", "matmul"]
