import sys, numpy as np, torch
sys.path.insert(0, "/tmp/claude-201494/s/775591242494/scratchpad")
sys.path.insert(0, "/scratch/grammy/blast/model2MLIR-mx-formats")
from mkbundle import make
from m2m.formats import decode
from tests.test_mx_formats import CodebookProjection, Fn, _e8m0
root = sys.argv[1]
rng = np.random.default_rng(0)
m, k, n = 4, 64, 8
x = torch.from_numpy(rng.integers(0, 256, size=(m, k // 2)).astype(np.uint8)).view(torch.float4_e2m1fn_x2)
s = _e8m0(rng, (m, k // 32))
w = torch.from_numpy(rng.standard_normal((k, n)).astype(np.float32))
def fp4(x, s, w):
    a = decode(x, "f4E2M1FN").reshape(m, k // 32, 32) * s.to(torch.float32).unsqueeze(-1)
    return a.reshape(m, k) @ w
ir = make(f"{root}/mx_fp4_e8m0_matmul", Fn(fp4), (x, s, w))
open(f"{root}/mx_fp4_e8m0_matmul.mlir", "w").write(ir.mlir_text)
codes = torch.from_numpy(rng.integers(0, 64, size=(m, k)).astype(np.uint8))
def fp6(c, s, w):
    a = decode(c, "f6E3M2FN").reshape(m, k // 32, 32) * s.to(torch.float32).unsqueeze(-1)
    return a.reshape(m, k) @ w
make(f"{root}/mx_fp6_e3m2_e8m0_matmul", Fn(fp6), (codes, s, w))
def fp6b(c, s, w):
    a = decode(c, "f6E2M3FN", torch.bfloat16).reshape(m, k // 32, 32) * s.to(torch.bfloat16).unsqueeze(-1)
    return a.reshape(m, k)
make(f"{root}/mx_fp6_e2m3_bf16", Fn(fp6b), (codes % 64, s, w))
M = 32
book = torch.from_numpy(np.stack([rng.permutation(64)[:16] for _ in range(M // 16)]).astype(np.uint8))
index = torch.from_numpy(rng.integers(0, 16, size=(M, k)).astype(np.uint8))
scale = _e8m0(rng, (M, k // 32))
make(f"{root}/mx_fp6_codebook_matmul", CodebookProjection(book, torch.from_numpy(rng.standard_normal((k, n)).astype(np.float32))), (index, scale))
xs = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(4, 64)
make(f"{root}/fp4_view_bytes", Fn(lambda v: v.view(torch.uint8)), (xs.view(torch.float4_e2m1fn_x2),))
make(f"{root}/e5m2_e8m0_identity", Fn(lambda a, b: (a.to(torch.float32), b.to(torch.float32))), (xs.reshape(-1).view(torch.float8_e5m2), xs.reshape(-1).view(torch.float8_e8m0fnu)))
print("ok")
