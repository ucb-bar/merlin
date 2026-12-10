"""Discriminating inputs for Q3 (product saturation) and Q4 (product floor) in the BF16 lane (k%16==15).
RTL expectation is source-derived (mxgen MxFPMul.scala:60-65,209-211,389-403), NOT executed."""
import sys
from merlin.contracts import load_design
from merlin.verification.block_scaled import resolve, project, OutsideDomain
design = load_design(sys.argv[1])
arith = resolve(design, "projection")
print("lanes:", arith.lanes)
def run(label, a_code, b_code, pos, rtl_expect):
    k = 32
    lhs = [[0] * k]; rhs = [[0] for _ in range(k)]
    lhs[0][pos] = a_code; rhs[pos][0] = b_code
    try:
        out = project(arith, lhs, [[127]], rhs, [[127]])[0][0]
        print(f"{label}: golden=0x{out:04x}  rtl(source-read)={rtl_expect}")
    except OutsideDomain as e:
        print(f"{label}: golden refuses ({e}); rtl(source-read)={rtl_expect}")
# 16.0 x 16.0 = 256 (e_p=8): RTL MxPEOutToRaw saturates to 448 -> BF16 0x43e0 in lane 15
run("Q3 256 in lane15", 0x58, 0x58, 15, "0x43e0 (448)")
run("Q3 256 in lane0 ", 0x58, 0x58, 0, "inf in E4M4 lane -> BF16 0x7f80")
# 256 x 256 = 2^16 (e_p=16): RTL exponent wraps (5-bit) -> sExp 0 -> ~2^-16 in lane 15
run("Q3 2^16 lane15  ", 0x78, 0x78, 15, "~2^-16 (exponent wrap): 0x3780")
# 2^-9 x 2^-8 = 2^-17 < 2^-16: RTL flushes (PROD_FLOOR) in BF16 lane -> +0 or -0? sign=xor -> +0
run("Q4 2^-17 lane15 ", 0x01, 0x02, 15, "0x0000 (flushed)")
run("Q4 2^-16 lane15 ", 0x01, 0x04, 15, "0x3780 (2^-16 kept)")
