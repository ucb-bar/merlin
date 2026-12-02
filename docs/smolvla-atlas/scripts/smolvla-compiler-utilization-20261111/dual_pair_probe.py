"""Generate a bounded source-derived two-hidden-tile MXU0/MXU1 probe."""

import argparse
import json
from pathlib import Path

from generate_expert_connected_k32 import A_BASE, G_BASE, S_OUT_BASE, U_BASE, sha
from generate_expert_mlp_phases import slot

STATE = "!atlas.virtual_state"
SLOT = "!atlas.virtual_spill"
FP8 = "!atlas.virtual_fp8"
BF16 = "!atlas.virtual_bf16"
CACHE_WORD = 0xC0800 // 4
G1_WORD = 0xC6400 // 4
U1_WORD = G1_WORD + 23 * 256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("fresh directory required")
    receipt = json.loads(args.fixture_receipt.read_text())
    assert receipt["quantization_id"] == "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
    assert (U1_WORD + 23 * 256) * 4 < 0xF9000
    projections = (("g0", 0, G_BASE), ("u0", 0, U_BASE), ("g1", 1, G1_WORD), ("u1", 1, U1_WORD))
    lines = [
        f"// True-chain fixture {receipt['fixture_sha256']}; dual hidden-tile activation reuse probe.",
        "module {",
        f"  func.func @expert_hidden_pair_0_1() -> {STATE} attributes {{atlas.resident_vmem, atlas.resident_full_vmem}} {{",
        f'    %s0 = "atlas.virtual_start"() : () -> {STATE}',
    ]
    for panel in range(23):
        lines.append(slot(f"a_slot_{panel}", "fp8", 256, CACHE_WORD + panel * 256, "input"))
        for name, _, base in projections:
            lines.append(slot(f"{name}_slot_{panel}", "fp8", 256, base + panel * 256, "input"))
    lines.extend(
        [
            slot("product_slot_0", "bf16", 512, S_OUT_BASE, "output"),
            slot("product_slot_1", "bf16", 512, S_OUT_BASE + 512, "output"),
            f'    %scale = "atlas.virtual_vpu_splat"() {{bits = 13952 : i32}} : () -> {BF16}',
            f'    %half = "atlas.virtual_vpu_splat"() {{bits = 16128 : i32}} : () -> {BF16}',
            f'    %one = "atlas.virtual_vpu_splat"() {{bits = 16256 : i32}} : () -> {BF16}',
        ]
    )
    state = "%s0"
    seq = 0
    accs = {}

    def next_state():
        nonlocal seq
        seq += 1
        return f"%s{seq}"

    for panel in range(23):
        a = f"%a{panel}"
        next_s = next_state()
        lines.append(
            f'    {next_s}, {a} = "atlas.virtual_restore"({state}, %a_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
        )
        state = next_s
        for name, unit, _ in projections:
            w = f"%{name}_w{panel}"
            next_s = next_state()
            lines.append(
                f'    {next_s}, {w} = "atlas.virtual_restore"({state}, %{name}_slot_{panel}) : ({STATE}, {SLOT}) -> ({STATE}, {FP8})'
            )
            state = next_s
            weight = f"%{name}_weight{panel}"
            next_s = next_state()
            lines.append(
                f'    {next_s}, {weight} = "atlas.virtual_mxu_load_weight"({state}, {w}) {{unit = {unit} : i32}} : ({STATE}, {FP8}) -> ({STATE}, !atlas.virtual_mxu_weight<{unit}>)'
            )
            state = next_s
            new_acc = f"%{name}_acc{panel}"
            next_s = next_state()
            if panel == 0:
                lines.append(
                    f'    {next_s}, {new_acc} = "atlas.virtual_mxu_reset"({state}, {a}, {weight}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<{unit}>) -> ({STATE}, !atlas.virtual_mxu_acc<{unit}>)'
                )
            else:
                lines.append(
                    f'    {next_s}, {new_acc} = "atlas.virtual_mxu_accumulate"({state}, {a}, {weight}, {accs[name]}) : ({STATE}, {FP8}, !atlas.virtual_mxu_weight<{unit}>, !atlas.virtual_mxu_acc<{unit}>) -> ({STATE}, !atlas.virtual_mxu_acc<{unit}>)'
                )
            state, accs[name] = next_s, new_acc
    values = {}
    for name, unit, _ in projections:
        next_s = next_state()
        dot = f"%{name}_dot"
        lines.append(
            f'    {next_s}, {dot} = "atlas.virtual_mxu_readout_bf16"({state}, {accs[name]}) : ({STATE}, !atlas.virtual_mxu_acc<{unit}>) -> ({STATE}, {BF16})'
        )
        state = next_s
        result = f"%{name}_result"
        lines.append(
            f'    {result} = "atlas.virtual_vpu_binary"({dot}, %scale) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}'
        )
        values[name] = result
    for tile in (0, 1):
        gate, up = values[f"g{tile}"], values[f"u{tile}"]
        lines.extend(
            [
                f'    %gate_half_{tile} = "atlas.virtual_vpu_binary"({gate}, %half) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
                f'    %tanh_{tile} = "atlas.virtual_vpu_unary"(%gate_half_{tile}) {{kind = "tanh"}} : ({BF16}) -> {BF16}',
                f'    %one_plus_{tile} = "atlas.virtual_vpu_binary"(%one, %tanh_{tile}) {{kind = "add"}} : ({BF16}, {BF16}) -> {BF16}',
                f'    %silu_{tile} = "atlas.virtual_vpu_binary"(%gate_half_{tile}, %one_plus_{tile}) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
                f'    %product_{tile} = "atlas.virtual_vpu_binary"(%silu_{tile}, {up}) {{kind = "mul"}} : ({BF16}, {BF16}) -> {BF16}',
            ]
        )
        next_s = next_state()
        lines.append(
            f'    {next_s} = "atlas.virtual_save"({state}, %product_slot_{tile}, %product_{tile}) : ({STATE}, {SLOT}, {BF16}) -> {STATE}'
        )
        state = next_s
    lines.extend((f"    return {state} : {STATE}", "  }", "}", ""))
    source = "\n".join(lines)
    args.out_dir.mkdir()
    (args.out_dir / "pair.mlir").write_text(source)
    source_receipt = {
        "schema": "merlin.smolvla_quantized_chain_mlp_phase_source.v1",
        "phase": "dual_hidden_pair_0_1",
        "kind": "gate_up_silu_product_dual_mxu_probe",
        "virtual_sha256": sha(source.encode()),
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(args.fixture_receipt.read_bytes()),
        "quantization_id": receipt["quantization_id"],
        "activation_e8m0_code": 121,
        "weight_e8m0_code": 115,
        "output_scale_bits": 13952,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    (args.out_dir / "pair.source-receipt.json").write_text(json.dumps(source_receipt, indent=2) + "\n")
    print(
        json.dumps({"virtual_sha256": source_receipt["virtual_sha256"], "extra_weight_end": (U1_WORD + 23 * 256) * 4})
    )


if __name__ == "__main__":
    main()
