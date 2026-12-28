"""Derive the mapping, dependency and scalar selector of a row-immediate port together."""

from __future__ import annotations

from dataclasses import dataclass

from ..numerics.declarations import ScalarArithmetic
from ..programming import ImmediateRows
from ..views import Record
from .controller import immediate_rows
from .effects import action
from .projections import cases


@dataclass(frozen=True)
class ScalarPort:
    binding: ImmediateRows
    effect: Record
    operation: Record

    @classmethod
    def derive(
        cls,
        instructions: list[Record],
        command: str,
        *,
        selector: str,
        disabled: str,
        memory: str,
        storage: str,
        row_bytes: str,
        format: str,
        arithmetic: ScalarArithmetic,
        live_buffers: int,
    ) -> ScalarPort:
        variants = cases(instructions, command)
        (form,) = (p for item in instructions if item["id"] == command for p in item["payloads"])
        meanings = []
        for variant in variants:
            numerical = variant.get("numerical", {})
            if len(numerical.get("operations", ())) != 1 or numerical.get("rounding") != arithmetic.rounding:
                raise ValueError(f"{command} needs one numerical operation with the declared rounding")
            meanings.append(numerical["operations"][0])
        if len(set(meanings)) != len(meanings) or set(meanings) != set(arithmetic.operations):
            raise ValueError(f"{command} does not match the declared row arithmetic")
        effects, guards, immediate = immediate_rows(
            variants,
            selector=selector,
            disabled=disabled,
            memories={memory: storage},
            row_width=row_bytes,
            formats={format},
            operations={v["op"] for v in variants},
        )

        def register(name: str) -> str:
            owners = [reg["register"] for reg in form["registers"] for f in reg["fields"] if f["name"] == name]
            if len(owners) != 1:
                raise ValueError(f"{command} needs one register for {name}")
            return str(owners[0])

        source, dest = effects["reads"][0], effects["writes"][0]
        rows = source["rows"]
        addresses = (source["row"], dest["row"])
        if register(selector) != register(immediate) or any(register(a) != register(rows) for a in addresses):
            raise ValueError("expected one register for row addressing and one for the scalar operation")
        binding = ImmediateRows(
            command=command,
            payload=form["name"],
            register=register(selector),
            selector=selector,
            immediate=immediate,
            row_count=(register(rows), rows),
            addresses=addresses,
            opcodes=dict(zip(meanings, guards[selector], strict=True)),
            live_buffers=live_buffers,
        )
        return cls(binding, effects, action("pointwise", when=guards, op=selector, immediate=immediate))
