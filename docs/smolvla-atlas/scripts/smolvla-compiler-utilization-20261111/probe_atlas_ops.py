import torch
import m2m


@torch.library.custom_op("atlas::quantize_act", mutates_args=())
def quantize_act(x: torch.Tensor, mode: str, reduce: str, rule: str,
                 static_exp: int, code_dtype: str, tag: str, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    return x.to(torch.uint8), torch.tensor(static_exp, dtype=torch.int32)


@quantize_act.register_fake
def _(x, mode, reduce, rule, static_exp, code_dtype, tag, rows):
    return torch.empty_like(x, dtype=torch.uint8), torch.empty((), dtype=torch.int32, device=x.device)


@torch.library.custom_op("atlas::qlinear", mutates_args=())
def qlinear(x_codes: torch.Tensor, x_exp: torch.Tensor, w_codes: torch.Tensor,
            w_exp: torch.Tensor, bias: torch.Tensor | None, out_dtype: str,
            weight_format: str) -> torch.Tensor:
    return torch.nn.functional.linear(x_codes.float(), w_codes.float(), bias)


@qlinear.register_fake
def _(x_codes, x_exp, w_codes, w_exp, bias, out_dtype, weight_format):
    return torch.empty((*x_codes.shape[:-1], w_codes.shape[0]), dtype=torch.float32, device=x_codes.device)


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight_codes", torch.ones(32, 32, dtype=torch.uint8))
        self.register_buffer("weight_scale_exp", torch.zeros((), dtype=torch.int32))

    def forward(self, x):
        codes, exp = torch.ops.atlas.quantize_act(x, "static", "tensor", "ref", -6, "uint8", "", 1)
        return torch.ops.atlas.qlinear(codes, exp, self.weight_codes, self.weight_scale_exp,
                                        None, "float32", "atlas_e4m3")


x = torch.ones(1, 32)
ep = torch.export.export(M().eval(), (x,))
print("graph", str(ep.graph)[:3000])
r = m2m.convert(ep, (x,), backend="fx_importer", capture_trace=True,
                normalize=lambda module, manifest: module,
                weights_path="/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/probe-weights.safetensors")
print("ok", r.ok, "path", r.path_taken, "call_count", r.mlir_text.count('"func.call"'))
print(r.mlir_text[:5000])
