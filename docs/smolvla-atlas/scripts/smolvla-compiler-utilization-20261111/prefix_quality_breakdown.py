"""Diagnostic: KV-cache deviation contributed by each prefix native view vs original TorchAO."""

import json
import sys

import derive_prefix_native_policies as d
import torch
from m2m.capture.atlas_native_e8m0 import native_attention_view, native_patch_conv_view, native_view
from m2m.capture.constant_masks import reexport_static_mask_view

policy = json.load(open(d.TASK / ".tmp/prefix-attention-policy-v1.json"))
patch = json.load(open(d.TASK / ".tmp/prefix-patch-conv-policy-v1.json"))
capture, plan, _ = d.pinned_session()
stage, inputs = d.prefix_stage(capture)
with torch.no_grad():
    ref = stage.module(*inputs)[1].clone()


def stats(name, out):
    diff = out - ref
    print(
        json.dumps({"stage": name, "relative_l2": float(diff.norm() / ref.norm()), "max_abs": float(diff.abs().max())}),
        flush=True,
    )


native_view(capture.model, plan["selected_scale_codes"], split_bias=True)
stage, inputs = d.prefix_stage(capture)
with torch.no_grad():
    stats("native_linear_split_bias", stage.module(*inputs)[1])
native_patch_conv_view(capture.model, {patch["site"].removeprefix("model."): patch["codes"]}, split_bias=True)
stage, inputs = d.prefix_stage(capture)
with torch.no_grad():
    stats("plus_patch_conv_fp8", stage.module(*inputs)[1])
ep = torch.export.export(stage.module.eval(), inputs)
ep, _ = reexport_static_mask_view(ep, inputs, expected_rewrites=1)
native_attention_view(ep, source_export_sha256=policy["source_export_sha256"], policy=policy["source_matmuls"])
with torch.no_grad():
    stats("plus_attention_fp8", ep.module()(*inputs)[1])
