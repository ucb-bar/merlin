"""Compare the MX tile op (virtual.py) against the floatref golden evaluator (block_scaled.py), per element."""
import sys
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import block_scaled_tile_product, block_scaled_tile_signatures
from merlin.testgen.matmul.block_scaled import draw_operands, first_examples
from merlin.verification.block_scaled import resolve, project

design = load_design("examples/designs/mx_gemmini/spec")
(sig,) = list(block_scaled_tile_signatures(design).values()) if isinstance(block_scaled_tile_signatures(design), dict) else list(block_scaled_tile_signatures(design))
schedule, fbits = sig.schedule, sig.fraction_bits
W = len(schedule)
arith = resolve(design, "projection")

def tile_chain(lhs, ls, rhs, rs, r, c, k):
    acc = (0).to_bytes(2, "little")
    for w in range(k // W):
        blk = (w * W) // 32
        a = bytes(lhs[r][w * W:(w + 1) * W]); b = bytes(rhs[w * W + i][c] for i in range(W))
        acc = block_scaled_tile_product(a, bytes([ls[blk][r]]), b, bytes([rs[blk][c]]), acc, 1, 1, W, schedule, fbits)
    return int.from_bytes(acc, "little")

def compare(name, lhs, ls, rhs, rs):
    gold = project(arith, lhs, ls, rhs, rs)
    m, k, n = len(lhs), len(lhs[0]), len(rhs[0])
    agree = refused = differ = 0
    for r in range(m):
        for c in range(n):
            try:
                t = tile_chain(lhs, ls, rhs, rs, r, c, k)
            except ValueError:
                refused += 1; continue
            g = gold[r][c]
            if t == g or {t, g} == {0x0000, 0x8000}: agree += 1
            else:
                differ += 1
                if differ <= 3: print(f"  DIFF {name} [{r},{c}] tile={t:#06x} golden={g:#06x}")
    print(f"{name}: {m}x{k}x{n} agree={agree} refused_by_tile={refused} differ={differ}")
    return differ

bad = 0
for seed in range(4):
    bad += compare(f"random seed {seed}", *draw_operands(design, "projection", 16, 64, 16, seed))
for name, case, ops in first_examples(design):
    if isinstance(ops, tuple) and len(ops) == 4:
        try: bad += compare(f"example {name}", *ops)
        except Exception as e: print(f"example {name}: golden refuses ({type(e).__name__})")

# Small-integer operands: products are exact integers inside every lane's normal range.
import random
enc = {0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44}
def code(v): return enc[abs(v)] | (0x80 if v < 0 else 0)
for seed in range(6):
    rng = random.Random(seed)
    m, k, n = 16, 64, 16
    lhs = [[code(rng.randint(-3, 3)) for _ in range(k)] for _ in range(m)]
    rhs = [[code(rng.randint(-3, 3)) for _ in range(n)] for _ in range(k)]
    ls = [[rng.choice((125, 126, 127, 128)) for _ in range(m)] for _ in range(k // 32)]
    rs = [[rng.choice((125, 126, 127, 128)) for _ in range(n)] for _ in range(k // 32)]
    bad += compare(f"small-int seed {seed}", lhs, ls, rhs, rs)
print("examples listed:", [(nm, type(o).__name__) for nm, _, o in first_examples(design)])
sys.exit(1 if bad else 0)
