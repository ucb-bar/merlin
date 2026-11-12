#!/usr/bin/env python3
"""Generate SmolVLA's SigLIP patch embedding as banked no-DRAM Atlas phases.

Source: ``vlm_with_expert.vlm.model.vision_model.embeddings``: Conv2d(3, 768,
k16, s16) over the 512x512 image (GEMM M1024 x N768 x K768) plus the BF16
position embedding (identity position ids). The pinned TorchAO plan does not
quantize the Conv2d; this lowering uses the precision of the existing K768
patch compiler tile (``PATCH768_RAW_STRIP_COMPILER.md``): E8M0 codes 120/116,
FP8 weight from the Atlas E8M0 linear pack, ordered MXU0 accumulation,
2^-18 restoration, then BF16 bias and position adds. It is labelled as an
Atlas diagnostic precision, not a TorchAO-chain operator.

Each pair of phases covers two M32 blocks, i.e. two 16-pixel image row
bands, and one half (12 N32 tiles) of the output columns. In each band
every K32 panel is one channel's two adjacent kernel rows, and the raw BF16 band (3 x 16 x 512, 48 KiB) is already the 24 physical BF16
panel tiles in order (zero-copy alias, checked by the oracle). The full FP8
weight (576 KiB) and the BF16 bias tiles stay resident; between phases the host
writes the next two raw image bands (the BF16-cast source input,
``activation_in``) and their position-embedding tiles (``weights_in``).
Activations pack to FP8 on the VPU at every use. No numerical intermediate
leaves VMEM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from generate_quantized_chain_vision_layer_phases import (
    EXTERNAL,
    KIB,
    QUANTIZATION_ID,
    SCHEMA,
    Emitter,
    scale_bits,
    sha,
)

FIXTURE_SCHEMA = "smolvla.atlas_vision_patch_embedding_fixture.v1"
LAYER_TYPE = "smolvla_vision_patch_embedding"
SOURCE_MODULE = "vlm_with_expert.vlm.model.vision_model.embeddings"
TOKENS, HIDDEN, PANELS = 1024, 768, 24
M_BLOCKS, PHASE_BLOCKS, PHASE_TILES = 32, 2, 12
ACTIVATION_CODE, WEIGHT_CODE = 120, 116


class Layout:
    W = EXTERNAL[0]  # [24 n][24 p] FP8 weight tiles ([N32][K32])
    BIAS = W + PANELS * PANELS * KIB  # [24 n] BF16 bias tiles
    STRIP = BIAS + PANELS * 2 * KIB  # [2 b][24 p] raw BF16 image band = physical panel tiles
    POS = STRIP + PHASE_BLOCKS * PANELS * 2 * KIB  # [2 b][24 n] BF16 position-embedding tiles
    OUT = POS + PHASE_BLOCKS * PANELS * 2 * KIB  # [2 b][24 n] BF16 embeddings
    END = OUT + PHASE_BLOCKS * PANELS * 2 * KIB

    @staticmethod
    def w(n: int, p: int) -> int:
        return Layout.W + (n * PANELS + p) * KIB

    @staticmethod
    def bias(n: int) -> int:
        return Layout.BIAS + n * 2 * KIB

    @staticmethod
    def strip(b: int, p: int) -> int:
        return Layout.STRIP + (b * PANELS + p) * 2 * KIB

    @staticmethod
    def pos(b: int, n: int) -> int:
        return Layout.POS + (b * PANELS + n) * 2 * KIB

    @staticmethod
    def out(b: int, n: int) -> int:
        return Layout.OUT + (b * PANELS + n) * 2 * KIB

    @classmethod
    def regions(cls) -> dict:
        return {
            "weight_fp8": {"byte": cls.W, "bytes": cls.BIAS - cls.W},
            "bias_bf16": {"byte": cls.BIAS, "bytes": cls.STRIP - cls.BIAS},
            "image_bands_bf16": {"byte": cls.STRIP, "bytes": cls.POS - cls.STRIP},
            "position_embedding_bf16": {"byte": cls.POS, "bytes": cls.OUT - cls.POS},
            "embeddings_bf16": {"byte": cls.OUT, "bytes": cls.END - cls.OUT},
        }


def phase_names() -> list[str]:
    return [f"patch_m{m:02d}_n{n:02d}" for m in range(0, M_BLOCKS, PHASE_BLOCKS) for n in range(0, PANELS, PHASE_TILES)]


def patch_phase(m0: int, n0: int) -> str:
    n_tiles = list(range(n0, n0 + PHASE_TILES))
    e = Emitter(
        f"siglip_patch_m{m0:02d}_n{n0:02d}",
        (
            f"SigLIP patch embedding rows {32 * m0}:{32 * (m0 + PHASE_BLOCKS)} (image row bands {m0}..{m0 + 1}) "
            f"columns {32 * n0}:{32 * (n0 + PHASE_TILES)}: Conv2d k16 s16 as M64 x N384 x K768 on MXU0, "
            f"K768 patch-tile codes {ACTIVATION_CODE}/{WEIGHT_CODE}.",
            "Raw BF16 bands are the physical K32 panel tiles; adds the BF16 bias and position embedding.",
        ),
    )
    for n in n_tiles:
        for p in range(PANELS):
            e.slot(f"w{n}_{p}", "fp8", Layout.w(n, p), "input")
        e.slot(f"bias{n}", "bf16", Layout.bias(n), "input")
    for b in range(PHASE_BLOCKS):
        for p in range(PANELS):
            e.slot(f"a{b}_{p}", "bf16", Layout.strip(b, p), "input")
        for n in n_tiles:
            e.slot(f"pos{b}_{n}", "bf16", Layout.pos(b, n), "input")
            e.slot(f"out{b}_{n}", "bf16", Layout.out(b, n), "output")
    scale = e.const(scale_bits(ACTIVATION_CODE + WEIGHT_CODE - 254))

    def epilogue(b: int, n: int, raw: str) -> None:
        conv = e.binary(e.binary(raw, scale, "mul"), e.load(f"bias{n}", "bf16"), "add")
        e.save(f"out{b}_{n}", e.binary(conv, e.load(f"pos{b}_{n}", "bf16"), "add"), "bf16")

    e.gemm(
        list(range(PHASE_BLOCKS)),
        n_tiles,
        PANELS,
        lambda b, k: f"a{b}_{k}",
        lambda n, k: f"w{n}_{k}",
        epilogue,
        pack=ACTIVATION_CODE,
    )
    return e.finish()


def load_fixture(fixture: Path, receipt_path: Path) -> tuple[bytes, dict, dict[str, np.ndarray]]:
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    quant = receipt.get("conv_quantization", {})
    if (
        receipt.get("schema") != FIXTURE_SCHEMA
        or receipt.get("quantization_id") != QUANTIZATION_ID
        or receipt.get("source_module") != SOURCE_MODULE
        or quant.get("in_torchao_plan") is not False
        or [quant.get("activation_e8m0_code"), quant.get("weight_e8m0_code")] != [ACTIVATION_CODE, WEIGHT_CODE]
        or sha(fixture.read_bytes()) != receipt["fixture_sha256"]
        or not receipt["cross_checks"]["position_ids_are_identity"]
        or not receipt["cross_checks"]["embeddings_equal_conv_plus_position"]
    ):
        raise ValueError("not the pinned SigLIP patch-embedding fixture")
    with np.load(fixture, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        row = receipt["arrays"][name]
        if (
            list(value.shape) != row["shape"]
            or str(value.dtype) != row["dtype"]
            or sha(value.tobytes()) != row["sha256"]
        ):
            raise ValueError(f"patch source array changed: {name}")
    return receipt_raw, receipt, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    if Layout.END > EXTERNAL[1]:
        raise ValueError("patch embedding VMEM admission failed")
    receipt_raw, receipt, _ = load_fixture(args.fixture, args.receipt)
    names = phase_names()
    args.out_dir.mkdir(parents=True)
    common = {
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "quantization_id": QUANTIZATION_ID,
        "conv_precision": "atlas_k768_patch_compiler_tile_precision_diagnostic (Conv2d not in the TorchAO plan)",
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    sources, source_receipts = {}, {}
    for name in names:
        m0, n0 = (int(part[1:]) for part in name.split("_")[1:])
        content = patch_phase(m0, n0)
        path = args.out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        record = {
            "schema": "merlin.smolvla_vision_patch_phase_source.v1",
            "phase": name,
            "kind": "patch_conv_bias_position",
            "m_block": m0,
            "n_tile": n0,
            "virtual_sha256": sources[path.name],
            **common,
        }
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        source_receipts[name] = sha(record_path.read_bytes())
    abi = {
        "schema": SCHEMA,
        "layer_type": LAYER_TYPE,
        "source_module": SOURCE_MODULE,
        "source_invocation": "prefix_encode",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(receipt_raw),
        "phase_names": names,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "source_shape": {"conv_as_gemm_mnk": [TOKENS, HIDDEN, HIDDEN], "kernel": 16, "stride": 16, "image": 512},
        "conv_precision": {
            "in_torchao_plan": False,
            "policy": "atlas_k768_patch_compiler_tile_precision_diagnostic",
            "activation_e8m0_code": ACTIVATION_CODE,
            "weight_e8m0_code": WEIGHT_CODE,
            "restoration_scale_bits": scale_bits(ACTIVATION_CODE + WEIGHT_CODE - 254),
        },
        "vmem_regions": Layout.regions(),
        "vmem_capacity_bytes": 1048576,
        "vmem_external_window_bytes": list(EXTERNAL),
        "practical_imem_limit_bytes": 65536,
        "phase_order": "per two M32 blocks (image row bands) two phases of 12 N32 output tiles each",
        "upload_policy": "initial image: full FP8 weight, BF16 bias tiles, bands 0..1 and their position tiles; "
        "before the first phase of each later band pair only its two BF16-cast raw image bands (activation_in) "
        "and BF16 position-embedding tiles (weights_in) upload; no numerical intermediate leaves VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"phase_count": len(names), "vmem_end": hex(Layout.END)}))


if __name__ == "__main__":
    main()
