"""Task-local full vision q_proj semantic compiler probe; no device tile schedule."""

import hashlib
import json
import os
from pathlib import Path

from atlas_mlir_native.already_quantized import POLICY as QUANT_POLICY
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.application_precision import CONTRACTION_POLICY
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.quantized_loop import _execution_geometry
from atlas_mlir_native.row_softmax import SOFTMAX_POLICY

from merlin.compile.application_plan import application_plan
from merlin.compile.semantic_application import compile_semantic_application
from merlin.compile.semantic_regions import outline_semantic_regions
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.search import SearchLimits
from merlin.semantic_compiler.snapshot import open_native_snapshot

ROOT = Path("/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111")
SNAPSHOT = ROOT / ".tmp/native-snapshot-vision"
ATLAS = ROOT / "atlas-mlir"
OUTPUT = Path(os.environ.get("ATLAS_VISION_OUTPUT", ROOT / ".tmp/vision-full-native-application"))
RECEIPT = json.loads(
    (ROOT / "model2mlir/workloads/smolvla/fixtures/full_session_seed0/vision_layer0_quantized_receipt.json").read_text()
)
site = RECEIPT["sites"]["q_proj"]
assert site["mnk"] == [1024, 768, 768]
assert (site["activation_e8m0_code"], site["weight_e8m0_code"]) == (122, 117)
M, N, K = site["mnk"]
AE = site["activation_e8m0_code"] - 127
source = f"""module {{
  func.func @forward(%w: tensor<{N}x{K}xi8>, %sw: tensor<i32>, %x: tensor<{M}x{K}xbf16>) -> tensor<{M}x{N}xbf16> {{
    %codes, %sx = "atlas.quantize_act"(%x) {{code_dtype = "uint8", exponent_dtype = "int32", weight_format = "atlas_e4m3", dequantization = "e4m3(code)*2^exponent", mode = "static", reduce = "tensor", rule = "ref", rows = 32 : i32, tag = "", static_exp = {AE} : i32}} : (tensor<{M}x{K}xbf16>) -> (tensor<{M}x{K}xi8>, tensor<i32>)
    %y = "atlas.qlinear"(%codes, %sx, %w, %sw) {{code_dtype = "uint8", exponent_dtype = "int32", weight_format = "atlas_e4m3", dequantization = "e4m3(code)*2^exponent", rhs_transposed = "true", output_rescale = "2^(lhs_exp+rhs_exp)", output_dtype = "bfloat16", bias_order = "after_output_cast"}} : (tensor<{M}x{K}xi8>, tensor<i32>, tensor<{N}x{K}xi8>, tensor<i32>) -> tensor<{M}x{N}xbf16>
    return %y : tensor<{M}x{N}xbf16>
  }}
}}
"""
source_hash = hashlib.sha256(source.encode()).hexdigest()
policy = dict(
    schema="atlas.diagnostic_application_precision.v1",
    source_sha256=source_hash,
    target_identity=TARGET_IDENTITY,
    contraction=CONTRACTION_POLICY,
    row_softmax=SOFTMAX_POLICY,
    host_support=["transpose", "reshape", "copy"],
    already_quantized=QUANT_POLICY,
    activation_quantizer="device",
)
adapter = AtlasApplicationAdapter(policy, original_source_sha256=source_hash)
request = translate_linalg_text(
    source,
    entry="forward",
    target_identity=TARGET_IDENTITY,
    lowering_policy="diagnostic",
    source_operation_translators=adapter.source_operation_translators,
).request

with codegen_options(CodegenOptions(program_size_limit_bytes=65536, io_memory_bytes=1 << 26)):
    plan = application_plan(request, adapter)
    outlined = outline_semantic_regions(request, entry="vision_qproj_full", plan=plan)
    rows = []
    for key, region in outlined.regions:
        selected = next(item for item in plan.selected if item.id == key)
        kind = dict(selected.metadata)["kind"]
        row = dict(
            kind=kind,
            placement=selected.placement,
            request_digest=region.digest(),
            nodes=len(region.nodes),
            outputs=list(region.outputs),
        )
        if kind == "already_quantized":
            from atlas_mlir_native.already_quantized import prepare_source

            qplan = prepare_source(region)
            geometry, end = _execution_geometry(qplan)
            row.update(
                mnk=[qplan.m, qplan.n, qplan.k],
                counted_frame_bytes=end - 0x90000000,
                input_buffer_bytes=geometry["input_buffer_bytes"],
                output_bytes=geometry["output_bytes"],
            )
        rows.append(row)
    probe = dict(
        schema="atlas.vision_full_native_probe.v1",
        source_fixture_sha256=RECEIPT["fixture_sha256"],
        source_quantization_id=RECEIPT["quantization_id"],
        source_sha256=source_hash,
        source_request_digest=request.digest(),
        shape=[M, N, K],
        selected_regions=rows,
        compiler_owns_tiling=True,
        modeled_dram_window_bytes=1 << 26,
        target_source=str(ATLAS),
        snapshot=str(SNAPSHOT),
    )
    (ROOT / ".tmp/vision-full-native-probe-plan.json").write_text(json.dumps(probe, indent=2) + "\n")
    print(json.dumps(probe, indent=2))
    if os.environ.get("ATLAS_FULL_VISION_COMPILE") == "1":
        manifest = compile_semantic_application(
            request,
            adapter=adapter,
            snapshot=open_native_snapshot(SNAPSHOT),
            target_source=ATLAS,
            destination=OUTPUT,
            limits=SearchLimits(),
            name="vision_qproj_full",
            capacity=1 << 29,
        )
        print("COMPILED", manifest.get("schema"), len(manifest.get("regions", [])))
