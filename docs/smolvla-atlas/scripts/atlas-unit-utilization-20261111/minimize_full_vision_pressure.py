import hashlib
import json
import os
import subprocess
from pathlib import Path

from atlas_mlir_native.already_quantized import POLICY as Q
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.application_precision import CONTRACTION_POLICY
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.row_softmax import SOFTMAX_POLICY

from merlin.compile.semantic_application import compile_semantic_application
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.search import SearchLimits
from merlin.semantic_compiler.snapshot import open_native_snapshot

R = Path("/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111")
os.environ["ATLAS_OOT_BIN_DIR"] = str(R / ".tmp/atlas-build/bin")
for M, N, K in [(64, 64, 64), (64, 64, 768), (256, 256, 256), (256, 256, 768)]:
    source = f"""module {{ func.func @forward(%w: tensor<{N}x{K}xi8>, %sw: tensor<i32>, %x: tensor<{M}x{K}xbf16>) -> tensor<{M}x{N}xbf16> {{
 %codes, %sx = "atlas.quantize_act"(%x) {{code_dtype = "uint8", exponent_dtype = "int32", weight_format = "atlas_e4m3", dequantization = "e4m3(code)*2^exponent", mode = "static", reduce = "tensor", rule = "ref", rows = 32 : i32, tag = "", static_exp = -5 : i32}} : (tensor<{M}x{K}xbf16>) -> (tensor<{M}x{K}xi8>, tensor<i32>)
 %y = "atlas.qlinear"(%codes, %sx, %w, %sw) {{code_dtype = "uint8", exponent_dtype = "int32", weight_format = "atlas_e4m3", dequantization = "e4m3(code)*2^exponent", rhs_transposed = "true", output_rescale = "2^(lhs_exp+rhs_exp)", output_dtype = "bfloat16", bias_order = "after_output_cast"}} : (tensor<{M}x{K}xi8>, tensor<i32>, tensor<{N}x{K}xi8>, tensor<i32>) -> tensor<{M}x{N}xbf16>
 return %y : tensor<{M}x{N}xbf16>
}} }}"""
    h = hashlib.sha256(source.encode()).hexdigest()
    p = dict(
        schema="atlas.diagnostic_application_precision.v1",
        source_sha256=h,
        target_identity=TARGET_IDENTITY,
        contraction=CONTRACTION_POLICY,
        row_softmax=SOFTMAX_POLICY,
        host_support=["transpose", "reshape", "copy"],
        already_quantized=Q,
        activation_quantizer="device",
    )
    adapter = AtlasApplicationAdapter(p, original_source_sha256=h)
    req = translate_linalg_text(
        source,
        entry="forward",
        target_identity=TARGET_IDENTITY,
        lowering_policy="diagnostic",
        source_operation_translators=adapter.source_operation_translators,
    ).request
    out = R / f".tmp/minprobe-{M}-{N}-{K}"
    with codegen_options(CodegenOptions(program_size_limit_bytes=65536, io_memory_bytes=1 << 26)):
        try:
            if not out.exists():
                compile_semantic_application(
                    req,
                    adapter=adapter,
                    snapshot=open_native_snapshot(R / ".tmp/native-snapshot-vision"),
                    target_source=R / "atlas-mlir",
                    destination=out,
                    limits=SearchLimits(),
                    name="minprobe",
                    capacity=1 << 29,
                )
            virt = out / "segments/region_001/atlas-virtual.mlir"
            p = subprocess.run(
                [str(R / ".tmp/atlas-build/bin/atlas-opt"), "--atlas-compile", str(virt), "-o", str(out / "full.mlir")],
                capture_output=True,
                text=True,
            )
            print(
                M,
                N,
                K,
                "virtual_bytes",
                virt.stat().st_size,
                "full_pass_exit",
                p.returncode,
                "error",
                p.stderr.splitlines()[:1],
                flush=True,
            )
        except Exception as e:
            print(M, N, K, "compile_error", type(e).__name__, str(e)[:500], flush=True)
