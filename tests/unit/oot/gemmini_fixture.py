"""The fixture compiler of :mod:`oot_fixtures`, generating code that drives Gemmini with RoCC commands.

Its ``emit`` writes C that computes the matmul on Gemmini's systolic array (weight
stationary, int8 operands, int32 results read out as full accumulator rows) and
finishes any bias on the host after a fence. A chain (``matmul_chain``) runs the first
product, saturates its result to int8 on the host after the fence, and runs the second
product on that. It is correct on the GemminiRocketConfig RTL. ``fault`` breaks one
hardware rule the advisory RTL checks look for:

- ``funct``: issues a command with a funct the RTL decoder does not accept;
- ``bounds``: moves the weights to the last scratchpad rows, so a 16-row tile runs past the end;
- ``fence``: returns without fencing the accelerator;
- ``config``: stores results without configuring the store path first.
"""

from pathlib import Path

from oot_fixtures import BODIES, CONVERSION, PASSES, make_compiler

GEMMINI_EMIT = '''

C_SOURCE = r"""#include <stdint.h>
#define M @M@
#define K @K@
#define N @N@
#define DIM 16
#define A_SP 0ull
#define B_SP @B_SP@ull
#define ONE 0x3F800000ull /* scale 1.0 */
#define GARBAGE 0xFFFFFFFFull
#define ROCC(funct, a, b) __asm__ volatile(".insn r 0x7b, 3, " #funct ", x0, %0, %1" \\
                                           :: "r"((uint64_t)(a)), "r"((uint64_t)(b)) : "memory")
#define SIZE(rows, cols) (((uint64_t)(rows) << 48) | ((uint64_t)(cols) << 32))

/* out[m][n] = lhs[m][k] * rhs[k][n], fenced before it returns. */
static void product(const int8_t *lhs, const int8_t *rhs, int32_t *out, int m, int k, int n) {
@BAD_FUNCT@  ROCC(0, (ONE << 32) | (1ull << 16) | (1ull << 2), 1ull << 48);       /* config_ex: weight stationary */
  ROCC(0, (ONE << 32) | (16ull << 16) | (1ull << 8) | (0ull << 3) | 1, k);  /* config_ld state 0: lhs rows */
  ROCC(0, (ONE << 32) | (16ull << 16) | (1ull << 8) | (1ull << 3) | 1, n);  /* config_ld state 1: rhs rows */
@CONFIG_ST@  for (int i0 = 0; i0 < m; i0 += DIM)
    for (int j0 = 0; j0 < n; j0 += DIM) {
      int mi = m - i0 < DIM ? m - i0 : DIM, nj = n - j0 < DIM ? n - j0 : DIM;
      for (int k0 = 0; k0 < k; k0 += DIM) {
        int kk = k - k0 < DIM ? k - k0 : DIM;
        ROCC(2, lhs + i0 * k + k0, SIZE(mi, kk) | A_SP);
        ROCC(1, rhs + k0 * n + j0, SIZE(kk, nj) | B_SP);
        ROCC(6, SIZE(kk, nj) | B_SP, SIZE(mi, nj) | (1ull << 31) | (k0 ? 1ull << 30 : 0));
        ROCC(4, SIZE(mi, kk) | A_SP, SIZE(DIM, DIM) | GARBAGE);
      }
      ROCC(3, out + i0 * n + j0, SIZE(mi, nj) | (1ull << 31) | (1ull << 29));
    }
@FENCE@}

@FORWARD@"""

MATMUL = """void forward(const int8_t *lhs, const int8_t *rhs, @BIAS@int32_t *out) {
  product(lhs, rhs, out, M, K, N);
@BIAS_ADD@}
"""

CHAIN = """static int8_t narrow[M * N] __attribute__((aligned(64)));

void forward(const int8_t *lhs, const int8_t *rhs, const int8_t *weights, int32_t *out0, int32_t *out1) {
  product(lhs, rhs, out0, M, K, N);
  for (int i = 0; i < M * N; i++)
    narrow[i] = out0[i] < -128 ? -128 : out0[i] > 127 ? 127 : (int8_t)out0[i];
  product(narrow, weights, out1, M, N, K);
}
"""


def emit(text, out):
    import shutil
    import subprocess

    gcc = shutil.which("riscv64-unknown-elf-gcc")
    if gcc is None:
        return None
    types = re.search(r'shape = "([^"]*)"', text).group(1)
    dims = [[int(d) for d in t.split("x")[:-1]] for t in types.split(",")]
    (m, k), n, bias, chain = dims[0], dims[1][1], len(dims) == 4, len(dims) == 5
    fault = FAULT
    source = (
        C_SOURCE.replace("@FORWARD@", CHAIN if chain else MATMUL)
        .replace("@M@", str(m)).replace("@K@", str(k)).replace("@N@", str(n))
        .replace("@BIAS@", "const int32_t *bias, " if bias else "")
        .replace("@B_SP@", "16380" if fault == "bounds" else "16")
        .replace("@BAD_FUNCT@", "  ROCC(30, 0, 0);\\n" if fault == "funct" else "")
        .replace("@CONFIG_ST@", "" if fault == "config" else "  ROCC(0, 2, (ONE << 32) | (uint32_t)(n * 4));\\n")
        .replace("@FENCE@", "" if fault == "fence" else '  __asm__ volatile("fence" ::: "memory");\\n')
        .replace("@BIAS_ADD@", "  for (int i = 0; i < M * N; i++) out[i] += bias[i % N];\\n" if bias else "")
    )
    (out / "forward.c").write_text(source)
    flags = ["-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-O2", "-ffreestanding"]
    subprocess.run([gcc, *flags, "-c", str(out / "forward.c"), "-o", str(out / "forward.o")], check=True)
    return "forward.o"
'''

FAULTS = ("funct", "bounds", "fence", "config")


def make_gemmini_compiler(repo: Path, *, fault: str | None = None) -> Path:
    """The fixture compiler, with code generation for Gemmini (``fault`` breaks one hardware rule)."""
    if fault is not None and fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}; known: {', '.join(FAULTS)}")
    make_compiler(repo)
    pass_name, target, op = PASSES["isa_to_llvm"]
    text = CONVERSION.format(pass_name=pass_name, produces=f"gemmini_{target}", body=BODIES["normal"].format(op=op))
    text += GEMMINI_EMIT.replace("FAULT", repr(fault))
    (repo / "conversion" / "isa_to_llvm" / "__init__.py").write_text(text)
    return repo
