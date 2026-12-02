"""Calibrate prefix attention and patch-Conv2d E8M0 policies on the pinned source run.

Source of values: the original TorchAO prefix ExportedProgram (302-site plan,
before any Atlas native view) on the pinned prefix input archive. Codes use
the selected plan rule ``scale_code(max_abs(BF16 operand))``. Node IDs are
bound to the native-view target graph produced exactly as the prefix loader
v4 produces it (native Linear view + patch view, static-mask reexport).
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from loader import get_model_and_inputs as load_smolvla
from m2m.capture.atlas_native_e8m0 import native_patch_conv_view, native_view, patch_scale_codes, patchify
from m2m.capture.atlas_torchao import scale_code
from m2m.capture.constant_masks import reexport_static_mask_view
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from m2m.capture.trace import snapshot_exported_program

TASK = Path("/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111")
PLAN = Path(
    "/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/model2mlir/workloads/smolvla/fixtures/full_session_seed0/plan.json"
)
ARCHIVE = Path(
    "/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp/quant-capture-v2/session/stages/prefix_encode/inputs.npz"
)
PATCH_SITE = "vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding"
VISION = "model.vlm_with_expert.vlm.model.vision_model.encoder.layers."
TEXT = "model.vlm_with_expert.vlm.model.text_model.layers."
SDPA = torch.ops.aten.scaled_dot_product_attention.default
CONVS = (torch.ops.aten.conv2d.padding, torch.ops.aten.conv2d.default, torch.ops.aten.convolution.default)


def sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def bf16_max(value):
    bf16 = value.detach().to(torch.bfloat16).float()
    if not torch.isfinite(bf16).all():
        raise ValueError("nonfinite calibration operand")
    return float(bf16.abs().max())


class Operands(torch.fx.Interpreter):
    def __init__(self, module):
        super().__init__(module)
        self.matmuls, self.convs = [], []

    def run_node(self, node):
        if node.op == "call_function" and node.target in (torch.ops.aten.matmul.default, SDPA, *CONVS):
            args, kwargs = self.fetch_args_kwargs_from_env(node)
            if node.target in CONVS:
                self.convs.append(args[0].detach().clone())
            elif node.target == SDPA:
                q, k, v = args[:3]
                options = {
                    name: value for name, value in zip(("attn_mask", "dropout_p", "is_causal"), args[3:])
                } | kwargs
                mask = options.get("attn_mask")
                if mask is not None and (mask.dtype != torch.bool or not bool(mask.all())):
                    raise ValueError("prefix calibration admits only all-true SDPA masks")
                if (
                    options.get("dropout_p", 0.0) != 0.0
                    or options.get("is_causal", False)
                    or options.get("enable_gqa", False)
                ):
                    raise ValueError(f"prefix calibration admits only unmasked SDPA: {sorted(options)}")
                scale = options.get("scale")
                scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
                probs = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, -1)
                self.matmuls.append(
                    {
                        "kind": "sdpa",
                        "scale": scale,
                        "attn_mask": "none" if mask is None else "constant_all_true",
                        "shapes": [list(q.shape), list(k.shape), list(v.shape)],
                        **{
                            f"{role}_max_abs_bf16": bf16_max(value)
                            for role, value in (("q", q), ("k", k), ("p", probs), ("v", v))
                        },
                        **{f"{role}_sha256": sha(value) for role, value in (("q", q), ("k", k), ("v", v))},
                    }
                )
            else:
                self.matmuls.append(
                    {
                        "lhs_shape": list(args[0].shape),
                        "rhs_shape": list(args[1].shape),
                        "lhs_max_abs_bf16": bf16_max(args[0]),
                        "rhs_max_abs_bf16": bf16_max(args[1]),
                        "lhs_sha256": sha(args[0]),
                        "rhs_sha256": sha(args[1]),
                    }
                )
        return super().run_node(node)


def pinned_session():
    torch.manual_seed(0)
    torch.set_num_threads(8)
    plan_bytes = PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    capture, _ = load_smolvla()
    if not capture.full_checkpoint:
        raise ValueError("pinned complete checkpoint is required")
    capture.model = apply_quantization(
        capture.model,
        QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={
                "scale_codes_by_module": plan["selected_scale_codes"],
                "unselected_modules": plan["unselected_linear_sites"],
            },
        ),
    )
    return capture, plan, plan_bytes


def prefix_stage(capture):
    session = capture.external_runtime_session()
    stage = session.programs[0]
    if stage.name != "prefix_encode":
        raise ValueError("SmolVLA prefix stage order changed")
    inputs = tuple(stage.inputs)
    with np.load(ARCHIVE, allow_pickle=False) as saved:
        if len(saved.files) != len(inputs) or any(
            not np.array_equal(np.ascontiguousarray(t.detach().cpu().numpy()), saved[f"in{i}"])
            for i, t in enumerate(inputs)
        ):
            raise ValueError("prefix inputs differ from pinned source session")
    return stage, inputs


def vision_site(node):
    paths = [str(entry[0]) for entry in (node.meta.get("nn_module_stack") or {}).values()]
    found = [
        p
        for p in paths
        if p.removeprefix("model.").startswith(VISION.removeprefix("model.")) and p.endswith(".self_attn")
    ]
    if len(found) != 1:
        raise ValueError(f"SDPA has no unique vision attention module: {paths}")
    return found[0] if found[0].startswith("model.") else "model." + found[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-attention", required=True)
    parser.add_argument("--out-patch", required=True)
    options = parser.parse_args()
    capture, plan, plan_bytes = pinned_session()
    stage, inputs = prefix_stage(capture)
    original = torch.export.export(stage.module.eval(), inputs)
    original_sha = snapshot_exported_program(original, stage="original")["sha256"]
    with torch.no_grad():
        replay = Operands(original.module())
        source_output = replay.run(*inputs)
    outputs = source_output if isinstance(source_output, (tuple, list)) else (source_output,)
    output_hashes = [sha(value) for value in outputs]
    print(
        "original torchao prefix graph",
        original_sha,
        "matmuls",
        len(replay.matmuls),
        "convs",
        len(replay.convs),
        "outputs",
        output_hashes,
        flush=True,
    )
    if len(replay.convs) != 1:
        raise ValueError("prefix source convolution census differs")

    patch_module = capture.model.get_submodule(PATCH_SITE)
    patch_codes = list(patch_scale_codes(patch_module, patchify(replay.convs[0], tuple(patch_module.kernel_size))))
    # Target: the exact loader v4 graph construction.
    native_view(capture.model, plan["selected_scale_codes"], split_bias=True)
    patch_receipt = native_patch_conv_view(capture.model, {PATCH_SITE: patch_codes}, split_bias=True)
    stage, inputs = prefix_stage(capture)
    exported = torch.export.export(stage.module.eval(), inputs)
    native_sha = snapshot_exported_program(exported, stage="original")["sha256"]
    exported, mask_rewrite = reexport_static_mask_view(exported, inputs, expected_rewrites=1)
    target_sha = mask_rewrite["target_export_sha256"]
    snapshot_exported_program(exported, stage="original")
    nodes = [
        node
        for node in exported.graph.nodes
        if node.op == "call_function" and node.target in (torch.ops.aten.matmul.default, SDPA)
    ]
    if len(nodes) != len(replay.matmuls):
        raise ValueError(f"target attention census {len(nodes)} differs from source {len(replay.matmuls)}")
    rows, pending, text_layer = [], [], 0
    for index, (node, source) in enumerate(zip(nodes, replay.matmuls, strict=True)):
        if node.target == SDPA:
            if source.get("kind") != "sdpa" or pending:
                raise ValueError(f"target SDPA order differs from source at {index}")
            shapes = [list(arg.meta["val"].shape) for arg in node.args[:3]]
            if shapes != source["shapes"]:
                raise ValueError(f"target SDPA operand shape differs at {index}")
            rows.append(
                {
                    "node_id": node.meta["_m2m_node_id"],
                    "site": vision_site(node),
                    "kind": "sdpa",
                    "codes": {role: scale_code(source[f"{role}_max_abs_bf16"]) for role in "qkpv"},
                    "q_shape": shapes[0],
                    "k_shape": shapes[1],
                    "v_shape": shapes[2],
                    "output_shape": list(node.meta["val"].shape),
                    "scale": source["scale"],
                    "attn_mask": source["attn_mask"],
                    **{key: value for key, value in source.items() if key.endswith(("_max_abs_bf16", "_sha256"))},
                }
            )
            continue
        lhs, rhs = node.args
        shapes = [list(lhs.meta["val"].shape), list(rhs.meta["val"].shape)]
        if source.get("kind") == "sdpa" or shapes != [source["lhs_shape"], source["rhs_shape"]]:
            raise ValueError(f"target attention operand shape differs at matmul {index}")
        kind = "pv" if pending else "qk"
        pending = [] if pending else [node]
        site = f"{TEXT}{text_layer}.self_attn"
        if kind == "pv":
            text_layer += 1
        rows.append(
            {
                "node_id": node.meta["_m2m_node_id"],
                "site": site,
                "kind": kind,
                "lhs_code": scale_code(source["lhs_max_abs_bf16"]),
                "rhs_code": scale_code(source["rhs_max_abs_bf16"]),
                "lhs_shape": shapes[0],
                "rhs_shape": shapes[1],
                "output_shape": list(node.meta["val"].shape),
                "lhs_max_abs_bf16": source["lhs_max_abs_bf16"],
                "rhs_max_abs_bf16": source["rhs_max_abs_bf16"],
                "lhs_source_sha256": source["lhs_sha256"],
                "rhs_source_sha256": source["rhs_sha256"],
            }
        )
    if pending:
        raise ValueError("text attention QK has no PV partner")
    sites = [row["site"] for row in rows]
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    common = {
        "quantization_id": plan["quantization_id"],
        "quantization_plan_sha256": plan_sha,
        "stage": "prefix_encode",
        "source_input_archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "calibration_graph_sha256": original_sha,
        "calibration_output_sha256": output_hashes,
        "static_code_rule": "scale_code(max_abs(BF16 operand)) = ceil(127+log2(max/448)) in [95,159], range checked",
        "source_value_binding": "calibrated_from_original_torchao_prefix_run; target arithmetic is a new FP8 decision",
    }
    attention = {
        "schema": "atlas.preapplied_source_attention_policy.v1",
        "source_export_sha256": target_sha,
        "native_view_export_sha256": native_sha,
        **common,
        "source_matmuls": rows,
    }
    patch = {
        "schema": "atlas.preapplied_patch_conv_policy.v1",
        "site": "model." + PATCH_SITE,
        "codes": patch_codes,
        "activation_max_abs_bf16": bf16_max(replay.convs[0]),
        "activation_sha256": sha(replay.convs[0]),
        **common,
        "receipt": patch_receipt[PATCH_SITE],
    }
    for path, value in ((options.out_attention, attention), (options.out_patch, patch)):
        Path(path).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        print(path, hashlib.sha256(Path(path).read_bytes()).hexdigest(), flush=True)
    print(
        json.dumps(
            {
                "sites": sorted(set(sites)),
                "patch_codes": patch_codes,
                "target_sha": target_sha,
                "native_sha": native_sha,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
