#!/usr/bin/env python3
"""Emit one resident virtual gate for both M32 blocks and N64/N128 slices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from atlas_bringup_gate import digest, mxu0_target_oracle
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16

from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

M_BLOCKS = 2
N_TILES = 2
K_PANELS = 23
BASE_WORD = 0x84000 // 4
FRAME_END_WORD = 196608


def _output_scale(capture: dict) -> tuple[int, int]:
    activation_code = capture["activation_e8m0_code"]
    weight_code = capture["weight_e8m0_code"]
    if type(activation_code) is not int or type(weight_code) is not int:
        raise ValueError("source E8M0 scale codes must be integers")
    power = activation_code + weight_code - 254
    exponent = 127 + power
    if not 1 <= exponent <= 254:
        raise ValueError("source output power-of-two scale is outside finite BF16")
    return power, exponent << 7


def source_request(
    fixture: Path,
    capture: dict,
    n_tiles: int = N_TILES,
    *,
    mixed_units: bool = False,
    n_group_tiles: int | None = None,
    prepacked_activation: bool = False,
    weight_reuse_across_m: bool = False,
    resident_pack_cache: bool = False,
    pack_lookahead: bool = False,
) -> KernelRequest:
    if n_tiles not in (2, 4):
        raise ValueError("only bounded N64/N128 slices are admitted")
    if n_group_tiles is None:
        n_group_tiles = n_tiles
    if n_group_tiles not in (1, 2, 4) or n_tiles % n_group_tiles:
        raise ValueError("N groups must contain one, two or four complete tiles")
    if resident_pack_cache and (prepacked_activation or weight_reuse_across_m or n_group_tiles == n_tiles):
        raise ValueError("resident pack cache requires BF16 inputs, separate M blocks, and multiple N groups")
    if pack_lookahead and (prepacked_activation or weight_reuse_across_m or resident_pack_cache or n_group_tiles != 2):
        raise ValueError("pack lookahead requires BF16 inputs and two-tile N groups")
    _power, output_scale_bits = _output_scale(capture)
    bf16 = TensorType((32, 32), "bf16", "atlas_rtl_bf16")
    fp8 = TensorType((32, 32), "fp8_e4m3fn", "atlas_e8m0")
    nodes: list[SemanticNode] = []
    boundaries: list[tuple[str, str]] = []
    for m in range(M_BLOCKS):
        for panel in range(K_PANELS):
            name = f"activation_{m}_{panel}"
            nodes.append(SemanticNode(name, "input", (), fp8 if prepacked_activation else bf16, effect="input"))
            boundaries.append((name, "vmem_fp8_tile" if prepacked_activation else "vmem_bf16_tile"))
    for n in range(n_tiles):
        for panel in range(K_PANELS):
            name = f"weight_{n}_{panel}"
            nodes.append(SemanticNode(name, "input", (), fp8, effect="input"))
            boundaries.append((name, "vmem_fp8_tile"))
    outputs: list[str] = []
    for m in range(M_BLOCKS):
        previous: list[str | None] = [None] * n_tiles
        for group_start in range(0, n_tiles, n_group_tiles):
            for panel in range(K_PANELS):
                activation = f"activation_{m}_{panel}"
                packed = (
                    activation
                    if prepacked_activation
                    else f"packed_{m}_{panel}" + (f"_group{group_start}" if group_start else "")
                )
                if not prepacked_activation:
                    nodes.append(
                        SemanticNode(
                            packed,
                            "atlas_bf16_to_fp8_e8m0",
                            (activation,),
                            fp8,
                            attrs=(("scale_code", capture["activation_e8m0_code"]),),
                        )
                    )
                for n in range(group_start, group_start + n_group_tiles):
                    unit = n % 2 if mixed_units else 0
                    acc = TensorType(
                        (32, 32),
                        f"atlas_mxu{unit}_acc",
                        "atlas_ordered_bf16_fma" if unit == 0 else "atlas_rtl_ipt_cap448",
                    )
                    weight = f"weight_{n}_{panel}"
                    product = f"acc_{m}_{n}_{panel}"
                    prior = previous[n]
                    nodes.append(
                        SemanticNode(
                            product,
                            f"atlas_mxu{unit}_reset" if prior is None else f"atlas_mxu{unit}_accumulate",
                            (packed, weight) if prior is None else (packed, weight, prior),
                            acc,
                        )
                    )
                    previous[n] = product
            for n in range(group_start, group_start + n_group_tiles):
                unit = n % 2 if mixed_units else 0
                assert previous[n] is not None
                raw = f"raw_result_{m}_{n}"
                output = f"gate_output_{m}_{n}"
                nodes.extend(
                    (
                        SemanticNode(raw, f"atlas_mxu{unit}_readout_bf16", (previous[n],), bf16),
                        SemanticNode(
                            output, "atlas_vpu_scale_bf16", (raw,), bf16, attrs=(("bits", output_scale_bits),)
                        ),
                    )
                )
                outputs.append(output)
    return KernelRequest(
        nodes=tuple(nodes),
        outputs=tuple(outputs),
        output_storages=("vmem_bf16_tile",) * len(outputs),
        input_storages=tuple(boundaries),
        target_identity="atlas-npu-0079c0541111197741a231c002e3843fa6f545b2",
        lowering_policy="strict-native",
        source_identity=(
            f"{capture['checkpoint']}:{capture.get('module', capture.get('source_module'))}:"
            f"{digest(fixture.read_bytes())}:M50N{n_tiles * 32}K720"
            + (":mixed-mxu0-mxu1" if mixed_units else "")
            + (f":n-group{n_group_tiles}" if n_group_tiles < n_tiles else "")
            + (":prepacked-fp8-diagnostic" if prepacked_activation else "")
            + (":weight-reuse-across-m" if weight_reuse_across_m else "")
            + (":resident-pack-cache" if resident_pack_cache else "")
            + (":pack-lookahead" if pack_lookahead else "")
        ),
    )


def emit_virtual(
    request: KernelRequest,
    n_tiles: int = N_TILES,
    *,
    mixed_units: bool = False,
    n_group_tiles: int | None = None,
    prepacked_activation: bool = False,
    weight_reuse_across_m: bool = False,
    resident_pack_cache: bool = False,
    pack_lookahead: bool = False,
) -> tuple[str, dict[str, int]]:
    if n_tiles not in (2, 4):
        raise ValueError("only bounded N64/N128 slices are admitted")
    if n_group_tiles is None:
        n_group_tiles = n_tiles
    if n_group_tiles not in (1, 2, 4) or n_tiles % n_group_tiles:
        raise ValueError("N groups must contain one, two or four complete tiles")
    if resident_pack_cache and (prepacked_activation or weight_reuse_across_m or n_group_tiles == n_tiles):
        raise ValueError("resident pack cache requires BF16 inputs, separate M blocks, and multiple N groups")
    if pack_lookahead and (prepacked_activation or weight_reuse_across_m or resident_pack_cache or n_group_tiles != 2):
        raise ValueError("pack lookahead requires BF16 inputs and two-tile N groups")
    if request.outputs != tuple(f"gate_output_{m}_{n}" for m in range(M_BLOCKS) for n in range(n_tiles)):
        raise ValueError("request does not expose every M/N output tile")
    output_scale_bits = dict(request.node("gate_output_0_0").attrs)["bits"]
    activation_scale_code = dict(request.node("packed_0_0").attrs)["scale_code"] if not prepacked_activation else None
    lines = [
        f"// Pretrained M50 gate, M64 padded, N{n_tiles * 32}, K720; both M blocks and distinct N tiles.",
        "module {",
        f"  func.func @smolvla_gate_m64n{n_tiles * 32}() -> !atlas.virtual_state attributes {{atlas.resident_vmem}} {{",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    slots: dict[str, int] = {}
    word = BASE_WORD

    def slot(name: str, kind: str, words: int, purpose: str) -> None:
        nonlocal word
        if purpose == "input" and (
            request.node(name).op != "input" or (name, f"vmem_{kind}_tile") not in request.input_storages
        ):
            raise ValueError("semantic input boundary changed")
        slots[name] = word
        lines.append(
            f'    %{name}_slot = "atlas.virtual_slot"() '
            f'{{kind = "{kind}", words = {words} : i32, slot_word = {word} : i32, '
            f'purpose = "{purpose}", pinned = true}} : () -> !atlas.virtual_spill'
        )
        word += words

    for m in range(M_BLOCKS):
        for panel in range(K_PANELS):
            slot(
                f"activation_{m}_{panel}",
                "fp8" if prepacked_activation else "bf16",
                256 if prepacked_activation else 512,
                "input",
            )
    for n in range(n_tiles):
        for panel in range(K_PANELS):
            slot(f"weight_{n}_{panel}", "fp8", 256, "input")
    for m in range(M_BLOCKS):
        for n in range(n_tiles):
            slot(f"gate_output_{m}_{n}", "bf16", 512, "output")
    if resident_pack_cache:
        for panel in range(K_PANELS):
            slot(f"packed_cache_{panel}", "fp8", 256, "scratch")
    if word > FRAME_END_WORD:
        raise ValueError("M64 gate slice exceeds resident bank2 compiler frame")

    state = 0
    if weight_reuse_across_m:
        for group_start in range(0, n_tiles, n_group_tiles):
            suffix = f"_group{group_start}" if group_start else ""
            for panel in range(K_PANELS):
                packed_values: dict[int, str] = {}
                for m in range(M_BLOCKS):
                    activation = f"activation_{m}_{panel}"
                    packed_node = activation if prepacked_activation else f"packed_{m}_{panel}{suffix}"
                    if not prepacked_activation and (
                        request.node(packed_node).inputs != (activation,)
                        or dict(request.node(packed_node).attrs) != {"scale_code": activation_scale_code}
                    ):
                        raise ValueError("semantic activation pack changed")
                    state += 1
                    restored_type = "!atlas.virtual_fp8" if prepacked_activation else "!atlas.virtual_bf16"
                    restored = f"{activation}{suffix}"
                    lines.append(
                        f'    %s{state}, %{restored} = "atlas.virtual_restore"(%s{state - 1}, %{activation}_slot) '
                        f": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, {restored_type})"
                    )
                    if prepacked_activation:
                        packed_values[m] = restored
                    else:
                        lines.append(
                            f'    %{packed_node} = "atlas.virtual_pack_fp8"(%{restored}) '
                            f"{{scale_code = {activation_scale_code} : i32}} "
                            ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
                        )
                        packed_values[m] = packed_node
                for n in range(group_start, group_start + n_group_tiles):
                    unit = n % 2 if mixed_units else 0
                    weight = f"weight_{n}_{panel}"
                    state += 1
                    lines.append(
                        f'    %s{state}, %{weight}_group{group_start} = "atlas.virtual_restore"'
                        f"(%s{state - 1}, %{weight}_slot) : (!atlas.virtual_state, !atlas.virtual_spill) "
                        "-> (!atlas.virtual_state, !atlas.virtual_fp8)"
                    )
                    state += 1
                    handle = f"weight_handle_group{group_start}_{n}_{panel}"
                    lines.append(
                        f'    %s{state}, %{handle} = "atlas.virtual_mxu_load_weight"'
                        f"(%s{state - 1}, %{weight}_group{group_start}) {{unit = {unit} : i32}} "
                        ": (!atlas.virtual_state, !atlas.virtual_fp8) -> "
                        f"(!atlas.virtual_state, !atlas.virtual_mxu_weight<{unit}>)"
                    )
                    for m in range(M_BLOCKS):
                        product = f"acc_{m}_{n}_{panel}"
                        prior = f"acc_{m}_{n}_{panel - 1}"
                        node = request.node(product)
                        if panel == 0:
                            if node.op != f"atlas_mxu{unit}_reset" or node.inputs != (
                                f"activation_{m}_{panel}" if prepacked_activation else f"packed_{m}_{panel}{suffix}",
                                weight,
                            ):
                                raise ValueError("semantic MXU reset changed")
                            operands = f"%s{state}, %{packed_values[m]}, %{handle}"
                            types = f"!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<{unit}>"
                            opname = "atlas.virtual_mxu_reset"
                        else:
                            if node.op != f"atlas_mxu{unit}_accumulate" or node.inputs != (
                                f"activation_{m}_{panel}" if prepacked_activation else f"packed_{m}_{panel}{suffix}",
                                weight,
                                prior,
                            ):
                                raise ValueError("semantic MXU accumulation changed")
                            operands = f"%s{state}, %{packed_values[m]}, %{handle}, %{prior}"
                            types = (
                                f"!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<{unit}>, "
                                f"!atlas.virtual_mxu_acc<{unit}>"
                            )
                            opname = "atlas.virtual_mxu_accumulate"
                        state += 1
                        lines.append(
                            f'    %s{state}, %{product} = "{opname}"({operands}) : ({types}) '
                            f"-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>)"
                        )
            for m in range(M_BLOCKS):
                scale = f"scale_{m}{suffix}"
                lines.append(
                    f'    %{scale} = "atlas.virtual_vpu_splat"() '
                    f"{{bits = {output_scale_bits} : i32}} : () -> !atlas.virtual_bf16"
                )
                for n in range(group_start, group_start + n_group_tiles):
                    unit = n % 2 if mixed_units else 0
                    prior = f"acc_{m}_{n}_{K_PANELS - 1}"
                    raw = f"raw_result_{m}_{n}"
                    output = f"gate_output_{m}_{n}"
                    if (
                        request.node(raw).inputs != (prior,)
                        or request.node(output).inputs != (raw,)
                        or dict(request.node(output).attrs) != {"bits": output_scale_bits}
                    ):
                        raise ValueError("semantic readout or output scale changed")
                    state += 1
                    lines.append(
                        f'    %s{state}, %{raw} = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %{prior}) '
                        f": (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>) "
                        "-> (!atlas.virtual_state, !atlas.virtual_bf16)"
                    )
                    lines.append(
                        f'    %{output} = "atlas.virtual_vpu_binary"(%{raw}, %{scale}) {{kind = "mul"}} '
                        ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16"
                    )
                    state += 1
                    lines.append(
                        f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %{output}_slot, %{output}) '
                        ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
                    )
        lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
        return "\n".join(lines) + "\n", slots
    for m in range(M_BLOCKS):
        if resident_pack_cache:
            for panel in range(K_PANELS):
                activation = f"activation_{m}_{panel}"
                cache_name = f"packed_cache_{panel}"
                state += 1
                lines.append(
                    f'    %s{state}, %{activation}_cache = "atlas.virtual_restore"'
                    f"(%s{state - 1}, %{activation}_slot) "
                    ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
                )
                lines.append(
                    f'    %{cache_name}_m{m}_value = "atlas.virtual_pack_fp8"(%{activation}_cache) '
                    f"{{scale_code = {activation_scale_code} : i32}} "
                    ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
                )
                state += 1
                lines.append(
                    f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %{cache_name}_slot, '
                    f"%{cache_name}_m{m}_value) "
                    ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state"
                )
        for group_start in range(0, n_tiles, n_group_tiles):
            suffix = f"_group{group_start}" if group_start else ""
            for panel in range(K_PANELS):
                activation = f"activation_{m}_{panel}"
                packed = activation if prepacked_activation else f"packed_{m}_{panel}{suffix}"
                if not prepacked_activation and (
                    request.node(packed).inputs != (activation,)
                    or dict(request.node(packed).attrs) != {"scale_code": activation_scale_code}
                ):
                    raise ValueError("semantic activation pack changed")
                if not pack_lookahead or panel == 0:
                    state += 1
                    restored_type = (
                        "!atlas.virtual_fp8" if prepacked_activation or resident_pack_cache else "!atlas.virtual_bf16"
                    )
                    restored_slot = f"packed_cache_{panel}" if resident_pack_cache else activation
                    restored_name = packed if resident_pack_cache else f"{activation}{suffix}"
                    lines.append(
                        f'    %s{state}, %{restored_name} = "atlas.virtual_restore"'
                        f"(%s{state - 1}, %{restored_slot}_slot) "
                        f": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, {restored_type})"
                    )
                    packed_value = restored_name if resident_pack_cache or prepacked_activation else packed
                    if not prepacked_activation and not resident_pack_cache:
                        lines.append(
                            f'    %{packed} = "atlas.virtual_pack_fp8"(%{activation}{suffix}) '
                            f"{{scale_code = {activation_scale_code} : i32}} "
                            ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
                        )
                else:
                    packed_value = packed
                for n in range(group_start, group_start + n_group_tiles):
                    unit = n % 2 if mixed_units else 0
                    weight = f"weight_{n}_{panel}"
                    product = f"acc_{m}_{n}_{panel}"
                    state += 1
                    lines.append(
                        f'    %s{state}, %{weight}_m{m} = "atlas.virtual_restore"(%s{state - 1}, %{weight}_slot) '
                        ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)"
                    )
                    state += 1
                    lines.append(
                        f'    %s{state}, %weight_handle_{m}_{n}_{panel} = "atlas.virtual_mxu_load_weight"'
                        f"(%s{state - 1}, %{weight}_m{m}) {{unit = {unit} : i32}} "
                        ": (!atlas.virtual_state, !atlas.virtual_fp8) -> "
                        f"(!atlas.virtual_state, !atlas.virtual_mxu_weight<{unit}>)"
                    )
                    prior = f"acc_{m}_{n}_{panel - 1}"
                    node = request.node(product)
                    if panel == 0:
                        if node.op != f"atlas_mxu{unit}_reset" or node.inputs != (packed, weight):
                            raise ValueError("semantic MXU reset changed")
                        operands = f"%s{state}, %{packed_value}, %weight_handle_{m}_{n}_{panel}"
                        types = f"!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<{unit}>"
                        opname = "atlas.virtual_mxu_reset"
                    else:
                        if node.op != f"atlas_mxu{unit}_accumulate" or node.inputs != (packed, weight, prior):
                            raise ValueError("semantic MXU accumulation changed")
                        operands = f"%s{state}, %{packed_value}, %weight_handle_{m}_{n}_{panel}, %{prior}"
                        types = (
                            f"!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<{unit}>, "
                            f"!atlas.virtual_mxu_acc<{unit}>"
                        )
                        opname = "atlas.virtual_mxu_accumulate"
                    state += 1
                    lines.append(
                        f'    %s{state}, %{product} = "{opname}"({operands}) : ({types}) '
                        f"-> (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>)"
                    )
                    if pack_lookahead and n == group_start and panel + 1 < K_PANELS:
                        next_activation = f"activation_{m}_{panel + 1}"
                        next_packed = f"packed_{m}_{panel + 1}{suffix}"
                        state += 1
                        lines.append(
                            f'    %s{state}, %{next_activation}{suffix} = "atlas.virtual_restore"'
                            f"(%s{state - 1}, %{next_activation}_slot) "
                            ": (!atlas.virtual_state, !atlas.virtual_spill) -> "
                            "(!atlas.virtual_state, !atlas.virtual_bf16)"
                        )
                        lines.append(
                            f'    %{next_packed} = "atlas.virtual_pack_fp8"(%{next_activation}{suffix}) '
                            f"{{scale_code = {activation_scale_code} : i32}} "
                            ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
                        )
            scale = f"scale_{m}{suffix}"
            lines.append(
                f'    %{scale} = "atlas.virtual_vpu_splat"() '
                f"{{bits = {output_scale_bits} : i32}} : () -> !atlas.virtual_bf16"
            )
            for n in range(group_start, group_start + n_group_tiles):
                unit = n % 2 if mixed_units else 0
                prior = f"acc_{m}_{n}_{K_PANELS - 1}"
                raw = f"raw_result_{m}_{n}"
                output = f"gate_output_{m}_{n}"
                if (
                    request.node(raw).inputs != (prior,)
                    or request.node(output).inputs != (raw,)
                    or dict(request.node(output).attrs) != {"bits": output_scale_bits}
                ):
                    raise ValueError("semantic readout or output scale changed")
                state += 1
                lines.append(
                    f'    %s{state}, %{raw} = "atlas.virtual_mxu_readout_bf16"(%s{state - 1}, %{prior}) '
                    f": (!atlas.virtual_state, !atlas.virtual_mxu_acc<{unit}>) "
                    "-> (!atlas.virtual_state, !atlas.virtual_bf16)"
                )
                lines.append(
                    f'    %{output} = "atlas.virtual_vpu_binary"(%{raw}, %{scale}) {{kind = "mul"}} '
                    ": (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16"
                )
                state += 1
                lines.append(
                    f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %{output}_slot, %{output}) '
                    ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state"
                )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}"))
    return "\n".join(lines) + "\n", slots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--n-tiles", type=int, choices=(2, 4), default=2)
    parser.add_argument("--mixed-units", action="store_true")
    parser.add_argument("--prepacked-activation", action="store_true", help="diagnostic: stage captured FP8 activation")
    parser.add_argument(
        "--resident-pack-cache", action="store_true", help="pack BF16 once into resident FP8 scratch per M block"
    )
    parser.add_argument(
        "--pack-lookahead", action="store_true", help="schedule next BF16 pack after current first MXU update"
    )
    parser.add_argument(
        "--weight-reuse-across-m", action="store_true", help="reuse one source weight tile across both M blocks"
    )
    parser.add_argument("--n-group-tiles", type=int, choices=(1, 2, 4), help="Finish each N group before the next one")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    capture = json.loads(args.fixture_receipt.read_text())
    source_site_fixture = capture.get("schema") == "smolvla.atlas_full_session_gate_fixture.v1"
    chain_fixture = capture.get("schema") == "smolvla.atlas_quantized_chain_gate_fixture.v1"
    session_fixture = source_site_fixture or chain_fixture
    if (
        digest(args.fixture_npz.read_bytes()) != capture.get("fixture_sha256")
        or (
            session_fixture
            and (
                args.n_tiles != 4
                or capture.get("quantization_id") != "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
                or capture.get("source_module") != "vlm_with_expert.lm_expert.layers.0.mlp.gate_proj"
                or capture.get("fixture_mnk") != [50, 128, 720]
                or (source_site_fixture and capture.get("full_mnk") != [50, 2048, 720])
                or (
                    chain_fixture
                    and (
                        capture.get("prefix_cache_sha256")
                        != "7c72e5714aa05933793c03d2d1393906ac79fed172c9fec0d8017afe8c852fbf"
                        or capture.get("matches_exported_quantized_flow_input") is not True
                        or capture.get("source_site_fixture_sha256")
                        != "9074f1e2f7a63077a5d98b419e4d87ca6c95ecc859be54ba9b9436386a396a43"
                    )
                )
                or (capture.get("activation_e8m0_code"), capture.get("weight_e8m0_code")) != (121, 115)
            )
        )
        or (
            not session_fixture
            and (
                capture.get("schema") != "smolvla.atlas_gate_full_layer.v1"
                or capture.get("tile_mnk") != [50, 2048, 720]
                or capture.get("bias_present")
            )
        )
    ):
        raise ValueError("not the pinned full pretrained gate fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        arrays = {}
        for name, recorded in capture["arrays"].items():
            value = fixture[name]
            if list(value.shape) != recorded["shape"] or str(value.dtype) != recorded["dtype"]:
                raise ValueError(f"source array shape or dtype changed: {name}")
            if digest(value.tobytes()) != recorded["sha256"]:
                raise ValueError(f"source array bytes changed: {name}")
            arrays[name] = value.copy()
    if session_fixture:
        a_words = np.zeros((64, 736), dtype=np.uint16)
        a_words[:50, :720] = arrays["activation_bf16_words" if chain_fixture else "source_activation_bf16_words"]
        a_words = a_words.reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
        a_fp8 = np.zeros((64, 736), dtype=np.uint8)
        a_fp8[:50, :720] = arrays["activation_fp8"]
        a_fp8 = a_fp8.reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
        w_fp8 = np.zeros((128, 736), dtype=np.uint8)
        w_fp8[:, :720] = arrays["weight_fp8"]
        w_fp8 = w_fp8.reshape(4, 32, 23, 32).transpose(0, 2, 1, 3).copy()
    else:
        a_words = arrays["source_activation_bf16_words"]
        a_fp8 = arrays["activation_fp8"]
        w_fp8 = arrays["weight_fp8"][: args.n_tiles]
    if a_words.shape != (2, 23, 32, 32) or w_fp8.shape != (args.n_tiles, 23, 32, 32):
        raise ValueError("wrong M64/N panelization")
    if np.any(a_words[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 padded rows are not zero")
    if np.any(a_fp8[:, -1, :, 16:]) or np.any(w_fp8[:, -1, :, 16:]):
        raise ValueError("K720 padded tail is not zero")
    if any(
        np.array_equal(w_fp8[left], w_fp8[right])
        for left in range(args.n_tiles)
        for right in range(left + 1, args.n_tiles)
    ):
        raise ValueError("N tiles have identical weights")
    n_group_tiles = args.n_group_tiles or args.n_tiles
    request = KernelRequest.from_record(
        source_request(
            args.fixture_npz,
            capture,
            args.n_tiles,
            mixed_units=args.mixed_units,
            n_group_tiles=n_group_tiles,
            prepacked_activation=args.prepacked_activation,
            weight_reuse_across_m=args.weight_reuse_across_m,
            resident_pack_cache=args.resident_pack_cache,
            pack_lookahead=args.pack_lookahead,
        ).record()
    )
    virtual, slots = emit_virtual(
        request,
        args.n_tiles,
        mixed_units=args.mixed_units,
        n_group_tiles=n_group_tiles,
        prepacked_activation=args.prepacked_activation,
        weight_reuse_across_m=args.weight_reuse_across_m,
        resident_pack_cache=args.resident_pack_cache,
        pack_lookahead=args.pack_lookahead,
    )
    staged_a = (
        a_fp8.astype("u1")
        if args.prepacked_activation
        else a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2")
    )
    output_scale_power, _output_scale_bits = _output_scale(capture)
    oracle_hashes = []
    for m in range(M_BLOCKS):
        for n in range(args.n_tiles):
            oracle = (
                scale_to_bf16(mxu1_accumulate(a_fp8[m], w_fp8[n], K_PANELS), output_scale_power)
                if args.mixed_units and n % 2
                else mxu0_target_oracle(a_fp8[m], w_fp8[n], output_scale_power)
            )
            if m == 1 and np.any(oracle[18:]):
                raise ValueError("M50 padded output rows are not zero")
            oracle_hashes.append(digest(oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()))
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (args.out_dir / "virtual.mlir").write_text(virtual)
    (args.out_dir / "receipt.json").write_text(
        json.dumps(
            {
                "schema": (
                    f"merlin.smolvla_gate_m64n{args.n_tiles * 32}_mixed_virtual_source.v1"
                    if args.mixed_units
                    else f"merlin.smolvla_gate_m64n{args.n_tiles * 32}_virtual_source.v1"
                ),
                **(
                    {"output_units": [n % 2 for _m in range(M_BLOCKS) for n in range(args.n_tiles)]}
                    if args.mixed_units
                    else {}
                ),
                "fixture_sha256": capture["fixture_sha256"],
                **(
                    {
                        "source_fixture_schema": capture["schema"],
                        "source_capture_receipt_sha256": digest(args.fixture_receipt.read_bytes()),
                        "quantization_id": capture["quantization_id"],
                        "activation_e8m0_code": capture["activation_e8m0_code"],
                        "weight_e8m0_code": capture["weight_e8m0_code"],
                        "output_scale_power": output_scale_power,
                        **(
                            {"prefix_cache_sha256": capture["prefix_cache_sha256"], "quantized_chain_activation": True}
                            if chain_fixture
                            else {"quantized_chain_activation": False}
                        ),
                    }
                    if session_fixture
                    else {}
                ),
                "request_digest": request.digest(),
                "virtual_sha256": digest(virtual.encode()),
                "logical_m": 50,
                "padded_m": 64,
                "n": args.n_tiles * 32,
                "valid_useful_mac_count": 50 * args.n_tiles * 32 * 720,
                "issued_mac_count": 64 * args.n_tiles * 32 * 736,
                "vpu_output_scale_valid_lane_ops": 50 * args.n_tiles * 32,
                "vpu_output_scale_issued_lane_ops": 64 * args.n_tiles * 32,
                "n_group_tiles": n_group_tiles,
                "prepacked_activation": args.prepacked_activation,
                "weight_reuse_across_m": args.weight_reuse_across_m,
                "resident_pack_cache": args.resident_pack_cache,
                "pack_lookahead": args.pack_lookahead,
                "k": 720,
                "slots_word": slots,
                "input_staging_sha256": digest(staged_a.tobytes()),
                "weight_staging_sha256": [digest(w_fp8[n].tobytes()) for n in range(args.n_tiles)],
                "target_oracle_vmem_bytes_sha256": oracle_hashes,
                "resident_staging_bytes": (max(slots.values()) + 512 - BASE_WORD) * 4,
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
