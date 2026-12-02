import torch
from torch import nn

from m2m.api import convert
from m2m.capture.trace import snapshot_exported_program
from m2m.capture.atlas_native_e8m0 import native_view
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from atlas_m2m_adapter.preapplied_e8m0 import build_manifest, manifest_digest
from atlas_mlir_native.source_normalize import normalize

torch.manual_seed(0)
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(32, 32, bias=False)

    def forward(self, x):
        return self.linear(x)

model = M().eval()
selection = {"linear": [121, 117]}
apply_quantization(model, QuantizationConfig(scheme="atlas_e8m0_fp8_linear",
                                             extra_args={"scale_codes_by_module": selection}))
source = native_view(model, selection)
x = torch.randn(1, 32).to(torch.bfloat16).float()
program = torch.export.export(model, (x,))
source_sha = snapshot_exported_program(program, stage="original")["sha256"]
manifest = build_manifest(program, selected_scale_codes=selection,
                          source_weight_sha256={"linear": source["linear"]["weight_fp8_sha256"]},
                          source_export_sha256=source_sha,
                          quantization_id="a"*64, quantization_plan_sha256="b"*64)
result = convert(program, (x,), backend="fx_importer", capture_trace=True,
                 normalize=lambda module, _: normalize(module, manifest),
                 weights_path="/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/probe-e8m0-weights.safetensors")
print("source", source_sha, "manifest", manifest_digest(manifest))
print("ok", result.ok, "diagnostics", result.diagnostics)
print("ops", result.mlir_text.count('"atlas.quantize_act"'), result.mlir_text.count('"atlas.qlinear"'),
      "opaque", result.mlir_text.count('"func.call"'))
print(result.mlir_text[:5000])
