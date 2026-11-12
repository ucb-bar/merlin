#!/usr/bin/env python3
"""Emit two distinct pretrained gate N32 tiles sharing each virtual K panel pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from atlas_bringup_gate import digest, mxu0_target_oracle

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

PANELS = 23
BASE_WORD = 0x84000 // 4


def source_request(fixture: Path, capture: dict, tile_order: tuple[int, int] = (0, 1)) -> KernelRequest:
    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    fp8 = TensorType((32, 32), "fp8_e4m3fn", "atlas_e8m0")
    acc = TensorType((32, 32), "atlas_mxu0_acc", "atlas_ordered_bf16_fma")
    nodes: list[SemanticNode] = []
    boundaries: list[tuple[str, str]] = []
    previous: list[str | None] = [None, None]
    for panel in range(PANELS):
        activation = f"activation_{panel}"
        packed = f"packed_{panel}"
        nodes.extend(
            (
                SemanticNode(activation, "input", (), bf16, effect="input"),
                SemanticNode(packed, "atlas_bf16_to_fp8_e8m0", (activation,), fp8, attrs=(("scale_code", 122),)),
            )
        )
        boundaries.append((activation, "vmem_bf16_tile"))
        for tile in tile_order:
            weight = f"weight_{tile}_{panel}"
            product = f"acc_{tile}_{panel}"
            prior = previous[tile]
            nodes.extend(
                (
                    SemanticNode(weight, "input", (), fp8, effect="input"),
                    SemanticNode(
                        product,
                        "atlas_mxu0_reset" if prior is None else "atlas_mxu0_accumulate",
                        (packed, weight) if prior is None else (packed, weight, prior),
                        acc,
                    ),
                )
            )
            boundaries.append((weight, "vmem_fp8_tile"))
            previous[tile] = product
    for tile in range(2):
        assert previous[tile] is not None
        nodes.extend(
            (
                SemanticNode(f"raw_result_{tile}", "atlas_mxu0_readout_bf16", (previous[tile],), bf16),
                SemanticNode(
                    f"gate_output_{tile}",
                    "atlas_vpu_scale_bf16",
                    (f"raw_result_{tile}",),
                    bf16,
                    attrs=(("bits", 14208),),
                ),
            )
        )
    return KernelRequest(
        nodes=tuple(nodes),
        outputs=("gate_output_0", "gate_output_1"),
        output_storages=("vmem_bf16_tile", "vmem_bf16_tile"),
        input_storages=tuple(boundaries),
        target_identity="atlas-npu-0079c0541111197741a231c002e3843fa6f545b2",
        lowering_policy="strict-native",
        source_identity=f"{capture['checkpoint']}:{capture['module']}:{digest(fixture.read_bytes())}:N64K720",
    )


def emit_virtual(request: KernelRequest, tile_order: tuple[int, int] = (0, 1)) -> tuple[str, dict[str, int]]:
    if len(request.nodes) != PANELS * 6 + 4 or request.outputs != ("gate_output_0", "gate_output_1"):
        raise ValueError("request is not the admitted two-tile gate graph")
    lines = [
        "// Two distinct pretrained N32 tiles share each BF16-to-FP8 activation pack.",
        "module {",
        "  func.func @smolvla_gate_n64() -> !atlas.virtual_state attributes {atlas.resident_vmem} {",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    slots: dict[str, int] = {}
    word = BASE_WORD
    for panel in range(PANELS):
        for name, kind, words in (
            (f"activation_{panel}", "bf16", 512),
            *((f"weight_{tile}_{panel}", "fp8", 256) for tile in tile_order),
        ):
            if request.node(name).op != "input" or (name, f"vmem_{kind}_tile") not in request.input_storages:
                raise ValueError("source input boundary changed")
            slots[name] = word
            lines.append(
                f'    %{name}_slot = "atlas.virtual_slot"() '
                f'{{kind = "{kind}", words = {words} : i32, slot_word = {word} : i32, '
                'purpose = "input", pinned = true} : () -> !atlas.virtual_spill'
            )
            word += words
    for tile in range(2):
        name = f"gate_output_{tile}"
        slots[name] = word
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "bf16", words = 512 : i32, slot_word = {word} : i32, '
            'purpose = "output", pinned = true} : () -> !atlas.virtual_spill'
        )
        word += 512
    if word > 196608:
        raise ValueError("two-tile request exceeds resident bank2 frame")
    state = 0
    for panel in range(PANELS):
        a, packed = f"activation_{panel}", f"packed_{panel}"
        if request.node(packed).inputs != (a,) or dict(request.node(packed).attrs) != {"scale_code": 122}:
            raise ValueError("source activation pack changed")
        state += 1
        lines.append(
            f'    %s{state}, %{a} = "atlas.virtual_restore"(%s{state - 1}, %{a}_slot) '
            ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
        )
        lines.append(
            f'    %{packed} = "atlas.virtual_pack_fp8"(%{a}) {{scale_code = 122 : i32}} '
            ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
        )
        for tile in tile_order:
            w = f"weight_{tile}_{panel}"
            product = f"acc_{tile}_{panel}"
            state += 1
            lines.append(
                f'    %s{state}, %{w} = "atlas.virtual_restore"(%s{state - 1}, %{w}_slot) '
                ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)"
            )
            state += 1
            lines.append(
                f'    %s{state}, %weight_handle_{tile}_{panel} = "atlas.virtual_mxu_load_weight"(%s{state - 1}, %{w}) '
                "{unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) "
                "-> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)"
            )
            prior = f"acc_{tile}_{panel - 1}"
            node = request.node(product)
            if panel == 0:
                if node.op != "atlas_mxu0_reset" or node.inputs != (packed, w):
                    raise ValueError("source reset changed")
                operands = f"%s{state}, %{packed}, %weight_handle_{tile}_{panel}"
                types = "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>"
                opname = "atlas.virtual_mxu_reset"
            else:
                if node.op != "atlas_mxu0_accumulate" or node.inputs != (packed, w, prior):
                    raise ValueError("source accumulation changed")
                operands = f"%s{state}, %{packed}, %weight_handle_{tile}_{panel}, %{prior}"
                types = (
                    "!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>"
                )
                opname = "atlas.virtual_mxu_accumulate"
            state += 1
            lines.append(
                f'    %s{state}, %{product} = "{opname}"({operands}) : ({types}) '
                "-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)"
            )
    lines.append('    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16')
    for tile in range(2):
        prior = f"acc_{tile}_{PANELS - 1}"
        if request.node(f"raw_result_{tile}").inputs != (prior,):
            raise ValueError("source readout changed")
        state += 1
        lines.append(
            f'    %s{state}, %raw_result_{tile} = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %{prior}) '
            ": (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
        )
        lines.append(
            f'    %gate_output_{tile} = "atlas.virtual_vpu_binary"(%raw_result_{tile}, %scale) {{kind = "mul"}} '
            ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16"
        )
        state += 1
        lines.append(
            f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %gate_output_{tile}_slot, %gate_output_{tile}) '
            ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
        )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
    return "\n".join(lines) + "\n", slots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tile-order", choices=("01", "10"), default="01")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    capture = json.loads(args.fixture_receipt.read_text())
    if (
        capture["schema"] != "smolvla.atlas_gate64_full_k_tile.v1"
        or capture["tile_mnk"] != [32, 64, 720]
        or capture["bias_present"]
        or digest(args.fixture_npz.read_bytes()) != capture["fixture_sha256"]
    ):
        raise ValueError("not the pinned pretrained N64 gate fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        arrays = {}
        for name, record in capture["arrays"].items():
            value = fixture[name]
            if list(value.shape) != record["shape"] or str(value.dtype) != record["dtype"]:
                raise ValueError(f"source array shape or dtype changed: {name}")
            if digest(value.tobytes()) != record["sha256"]:
                raise ValueError(f"source array bytes changed: {name}")
            arrays[name] = value.copy()
    if arrays["source_activation_bf16_words"].shape != (23, 32, 32) or arrays["weight_fp8"].shape != (
        2,
        23,
        32,
        32,
    ):
        raise ValueError("wrong N64 panel geometry")
    if np.array_equal(arrays["weight_fp8"][0], arrays["weight_fp8"][1]):
        raise ValueError("two output tiles have identical weights")
    order = tuple(int(tile) for tile in args.tile_order)
    request = KernelRequest.from_record(source_request(args.fixture_npz, capture, order).record())
    virtual, slots = emit_virtual(request, order)
    a_staged = arrays["source_activation_bf16_words"].reshape(PANELS, 32, 2, 16).transpose(0, 2, 1, 3)
    oracles = [mxu0_target_oracle(arrays["activation_fp8"], arrays["weight_fp8"][tile]) for tile in range(2)]
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (args.out_dir / "virtual.mlir").write_text(virtual)
    (args.out_dir / "receipt.json").write_text(
        json.dumps(
            {
                "schema": "merlin.smolvla_gate64_virtual_source.v1",
                "fixture_sha256": capture["fixture_sha256"],
                "request_digest": request.digest(),
                "virtual_sha256": digest(virtual.encode()),
                "k_panels": PANELS,
                "n_tiles": 2,
                **({"tile_order": args.tile_order} if args.tile_order != "01" else {}),
                "slots_word": slots,
                "bf16_input_staging_sha256": digest(a_staged.astype("<u2").tobytes()),
                "fp8_weight_staging_sha256": [digest(arrays["weight_fp8"][tile].tobytes()) for tile in range(2)],
                "target_oracle_vmem_bytes_sha256": [
                    digest(oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()) for oracle in oracles
                ],
                "compiler_validated": False,
                "board_runs": 0,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"request_digest": request.digest(), "virtual_sha256": digest(virtual.encode())}))


if __name__ == "__main__":
    main()
