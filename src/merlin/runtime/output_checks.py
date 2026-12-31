"""Generate the same bare-metal output checks for individual phases and linked sessions."""

import math

import numpy as np

from merlin.oot.engines import MARKER
from merlin.verification.numerical import REWRITTEN, FloatPolicy


def word_prepare(name, size):
    """Complement aligned bytes through alias-safe RV64 words, then handle the byte tail."""
    # Both arrays have 64-byte alignment: one from the generated C declaration,
    # the other from embed() below. memcpy preserves each byte on either endianness.
    return (
        f"  {{\n"
        f"    const unsigned char *expected = {name}_expected;\n"
        f"    unsigned char *output = {name};\n"
        f"    size_t i = 0;\n"
        f"    for (; i + sizeof(uint64_t) <= {size}; i += sizeof(uint64_t)) {{\n"
        f"      uint64_t word;\n"
        f"      __builtin_memcpy(&word, __builtin_assume_aligned(expected + i, 8), sizeof(word));\n"
        f"      word = ~word;\n"
        f"      __builtin_memcpy(__builtin_assume_aligned(output + i, 8), &word, sizeof(word));\n"
        f"    }}\n"
        f"    for (; i < {size}; ++i) output[i] = (unsigned char)~expected[i];\n"
        f"  }}\n"
    )


def word_check(name, output, elements, element_bytes):
    """Scan aligned words, then recover exact element counts and the first differing byte on failure."""
    size = elements * element_bytes
    return (
        f"  {{\n"
        f"    const unsigned char *actual = {name}, *expected = {name}_expected;\n"
        f"    uint64_t difference = 0;\n"
        f"    size_t i = 0;\n"
        f"    for (; i + sizeof(uint64_t) <= {size}; i += sizeof(uint64_t)) {{\n"
        f"      uint64_t a, e;\n"
        f"      __builtin_memcpy(&a, __builtin_assume_aligned(actual + i, 8), sizeof(a));\n"
        f"      __builtin_memcpy(&e, __builtin_assume_aligned(expected + i, 8), sizeof(e));\n"
        f"      difference |= a ^ e;\n"
        f"    }}\n"
        f"    for (; i < {size}; ++i) difference |= actual[i] ^ expected[i];\n"
        f"    if (difference) {{\n"
        f"      for (size_t element = 0; element < {elements}; ++element) {{\n"
        f"        for (size_t byte = 0; byte < {element_bytes}; ++byte) {{\n"
        f"          size_t offset = element * {element_bytes} + byte;\n"
        f"          if (actual[offset] == expected[offset]) continue;\n"
        f"          if (!reported_exact_mismatch) {{\n"
        f'            printf("{MARKER} first mismatch: output {output} element %lu byte %lu '
        f'expected=%02x observed=%02x\\n",\n'
        f"                   (unsigned long)element, (unsigned long)byte,\n"
        f"                   (unsigned int)expected[offset], (unsigned int)actual[offset]);\n"
        f"            reported_exact_mismatch = 1;\n"
        f"          }}\n"
        f"          ++bad;\n"
        f"          break;\n"
        f"        }}\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
    )


FLOAT_CTYPES = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}


def float_limits(dtype, policy=FloatPolicy()):
    """The limits for outputs of ``dtype``, or None if they have to be equal. A device rounds short floats in other places."""
    dtype = np.dtype(dtype)
    return policy if dtype in FLOAT_CTYPES else REWRITTEN if dtype.name in ("bfloat16", "float8_e4m3fn", "float8_e5m2") else None


def float_literal(value: float, ctype: str) -> str:
    suffix = "f" if ctype == "float" else ""
    if math.isnan(value):
        return f"__builtin_nan{suffix}(\"\")"
    if math.isinf(value):
        return f"{'-' if value < 0 else ''}__builtin_inf{suffix}()"
    return value.hex() + suffix


def c_number(dtype):
    """The C type that stores a float of ``dtype``, the declarations that reading one needs, and element ``i`` as a number."""
    if dtype in FLOAT_CTYPES:
        return FLOAT_CTYPES[dtype], "", "{}[i]"
    if dtype.name == "bfloat16":
        return "unsigned short", "    union { unsigned bits; float number; } wide;\n", "(wide.bits = (unsigned){}[i] << 16, wide.number)"
    numbers = ", ".join(float_literal(float(x), "float") for x in np.arange(256, dtype=np.uint8).view(dtype))
    return "unsigned char", f"    static const float numbers[256] = {{{numbers}}};\n", "numbers[{}[i]]"


def float_check(name: str, value: np.ndarray, policy: FloatPolicy) -> str:
    """C that adds one mismatch when a float output fails ``policy`` (``numerical.compare``).

    Agreement is exact bits, or: the same non-finite values at the same places, and over the
    finite pairs a cosine of at least ``policy.min_cosine`` and a relative L2 error of at most
    ``policy.max_rel_l2``. Both are compared squared, in double.
    An element that still holds the complement of its golden, which the harness writes first, was never computed.
    The stored outputs come from the framework's own kernels: a compiler that follows the IR
    exactly can still differ from them in the last bits (summation order, ``exp``), which
    ``merlin.verification`` accepts under the same policy.
    """
    (ctype, declared, read), c2, r2 = c_number(value.dtype), policy.min_cosine**2, policy.max_rel_l2**2
    return (
        f"  {{\n    const {ctype} *a = (const {ctype} *){name}, *e = (const {ctype} *){name}_expected;\n"
        f"{declared}    double ae = 0, aa = 0, ee = 0, dd = 0; int exact = 1, nonfinite = 0;\n"
        f"    unsigned long different = 0, missing = 0;\n"
        f"    for (size_t i = 0; i < {value.size}; ++i) {{\n"
        f"      int differs = 0, unwritten = 1;\n"
        f"      for (size_t j = 0; j < sizeof({ctype}); ++j) {{\n"
        f"        unsigned char change = ((const unsigned char *)(a + i))[j] ^ ((const unsigned char *)(e + i))[j];\n"
        f"        differs |= change != 0; unwritten &= change == 0xff;\n      }}\n"
        f"      if (differs) {{ exact = 0; ++different; }}\n"
        f"      missing += unwritten;\n"
        f"      double x = {read.format('a')}, y = {read.format('e')};\n"
        f"      int fx = x - x == 0, fy = y - y == 0;  /* finite: inf - inf and NaN are NaN */\n"
        f"      if (!fx || !fy) {{\n"
        f"        int same = (x != x && y != y) || x == y;\n"
        f"        if (!same) nonfinite = 1;\n"
        f"        continue;\n      }}\n"
        f"      ae += x * y; aa += x * x; ee += y * y; dd += (x - y) * (x - y);\n    }}\n"
        f"    int cosine = aa * ee == 0 ? dd == 0 : ae >= 0 && ae * ae >= {c2!r} * aa * ee;\n"
        f"    int rel = dd <= {r2!r} * (ee == 0 ? 1.0 : ee);\n"
        f"    if (!exact && (missing || nonfinite || !cosine || !rel)) {{\n"
        f'      printf("{MARKER} first mismatch: float tensor {name}, %lu/{value.size} bitwise differences, %lu never written, '
        f'nonfinite=%d cosine_ok=%d rel_l2_ok=%d\\n", different, missing, nonfinite, cosine, rel);\n'
        f"      ++bad;\n    }}\n  }}\n"
    )
