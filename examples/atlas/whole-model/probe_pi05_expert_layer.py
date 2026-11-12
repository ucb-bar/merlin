#!/usr/bin/env python3
"""Probe one complete pi0.5 expert decoder layer at observed denoise geometry.

The prefix KV and layer inputs are Meta tensors with no values. This isolates
one source layer, including AdaRMS, RoPE, attention, residuals, and MLP, from
the full π₀.₅ graph's cumsum and vision-prefix frontend blockers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import export_pi05_shapes
import probe_full_frontend


def build_export(model2mlir: Path, openpi: Path, spec: dict):
    import torch
    from torch import nn

    export_pi05_shapes._sources(model2mlir, openpi, spec)
    loader = model2mlir / "workloads/pi05/loader.py"
    module_spec = importlib.util.spec_from_file_location("pinned_pi05_loader", loader)
    if module_spec is None or module_spec.loader is None:
        raise ValueError("cannot load pinned pi0.5 loader")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    with torch.device("meta"):
        full, _ = module.get_model_and_inputs()
    model = full.model.paligemma_with_expert.gemma_expert.model
    expert = spec["pi05"]["expert"]
    prefix_len = spec["pi05"]["images"] * spec["pi05"]["patches_per_image"] + spec["pi05"]["text_tokens"]
    action_len = spec["pi05"]["action_horizon"]

    class ExpertLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = model.layers[0]
            self.rotary = model.rotary_emb

        def forward(self, hidden, mask, positions, prefix_key, prefix_value, condition):
            position_embeddings = self.rotary(hidden, positions)
            return self.layer(
                hidden,
                attention_mask=mask,
                position_ids=positions,
                past_key_value=[(prefix_key, prefix_value)],
                use_cache=False,
                position_embeddings=position_embeddings,
                adarms_cond=condition,
            )[0]

    with torch.device("meta"):
        wrapper = ExpertLayer().eval()
        inputs = (
            torch.empty((1, action_len, expert["width"]), device="meta"),
            torch.empty((1, 1, action_len, prefix_len + action_len), device="meta"),
            torch.empty((1, action_len), dtype=torch.long, device="meta"),
            torch.empty((1, expert["kv_heads"], prefix_len, expert["head_dim"]), device="meta"),
            torch.empty((1, expert["kv_heads"], prefix_len, expert["head_dim"]), device="meta"),
            torch.empty((1, expert["width"]), device="meta"),
        )
    original_autocast = torch.autocast

    def metadata_autocast(*args, **kwargs):
        if kwargs.get("device_type") == "meta" and kwargs.get("enabled") is False:
            return nullcontext()
        return original_autocast(*args, **kwargs)

    with patch.object(torch, "autocast", new=metadata_autocast):
        exported = torch.export.export(wrapper, inputs)
    return exported, inputs, loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model2mlir", required=True, type=Path)
    parser.add_argument("--openpi-source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    mlir = args.out.with_suffix(".mlir")
    if args.out.exists() or mlir.exists():
        parser.error("fresh output paths required")
    spec_path = export_pi05_shapes.SPEC
    spec = json.loads(spec_path.read_text())
    exported, inputs, loader = build_export(args.model2mlir.resolve(), args.openpi_source.resolve(), spec)
    result = probe_full_frontend.probe(exported, mlir=mlir)
    report = {
        "schema": "merlin.atlas_pi05_expert_layer_frontend_probe.v1",
        "scope": "one_source_expert_decoder_layer_with_meta_prefix_kv_no_model_values",
        "source_contract_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "loader_sha256": hashlib.sha256(loader.read_bytes()).hexdigest(),
        "input_shapes": [list(t.shape) for t in inputs],
        "exported_call_count": sum(node.op == "call_function" for node in exported.graph.nodes),
        "model_execution": False,
        "numerical_qualification": False,
        **result,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": report["status"], "exported_call_count": report["exported_call_count"]}))


if __name__ == "__main__":
    main()
