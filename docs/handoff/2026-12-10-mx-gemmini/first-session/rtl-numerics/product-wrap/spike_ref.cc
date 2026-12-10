// Expected values for the MxFp8TopWrapSweep cases, computed with gemmini's own Spike MX math
// (software/libgemmini/spike/mx_fp_math.h at gemmini 28009625). Mirrors the per-product step of
// the Spike tile loop (gemmini.cc:2061-2064) for a single MAC with accumulator input c:
//   p  = mx_product_quantize_trunc(a*b, prod_e, prod_m)
//   out = fp_add_exact(fp_quantize_rne(c, ae, am), fp_quantize_rne(p, ae, am), ae, am)
// with prod = e4m3 for every row and acc = e8m7 (row 15) or e4m4 (rows 0-7), per
// params/mx_d16_fp4_e3m2_e4m3_asym_vpu.yaml:10-13.
// Build: g++ -O1 -std=c++17 -I<gemmini>/software/libgemmini/spike spike_ref.cc -o spike_ref
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "mx_fp_math.h"
using namespace mx;

static uint16_t bits16(float x) {  // exact for every value printed here (BF16 / E4M4 grid or inf)
  uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t)(u >> 16);
}

struct Case { const char* label; const char* row; int fmt; uint8_t a0, a1, w0, w1; uint16_t c; };
// fmt 0 = E4M3 single (one product, lane 0); fmt 1 = E3M2 dual, fmt 2 = E5M2 dual (lanes a0w0, a0w1, a1w0, a1w1)

int main() {
  const Case cases[] = {
    {"1 x 1 (control)",            "15", 0, 0x38, 0, 0x38, 0, 0x0000},
    {"15 x 15 = 225 (control)",    "15", 0, 0x57, 0, 0x57, 0, 0x0000},
    {"16 x 16 = 256",              "15", 0, 0x58, 0, 0x58, 0, 0x0000},
    {"256 x 1 = 256",              "15", 0, 0x78, 0, 0x38, 0, 0x0000},
    {"448 x 1 = 448",              "15", 0, 0x7E, 0, 0x38, 0, 0x0000},
    {"256 x 2 = 512",              "15", 0, 0x78, 0, 0x40, 0, 0x0000},
    {"240 x 240 = 57600",          "15", 0, 0x77, 0, 0x77, 0, 0x0000},
    {"256 x 256 = 65536",          "15", 0, 0x78, 0, 0x78, 0, 0x0000},
    {"448 x 448 = 200704",         "15", 0, 0x7E, 0, 0x7E, 0, 0x0000},
    {"-256 x 256 = -65536",        "15", 0, 0xF8, 0, 0x78, 0, 0x0000},
    {"256 x 256 + c=1.0",          "15", 0, 0x78, 0, 0x78, 0, 0x3F80},
    {"16 x 16 = 256",              "0",  0, 0x58, 0, 0x58, 0, 0x0000},
    {"256 x 256 = 65536",          "0",  0, 0x78, 0, 0x78, 0, 0x0000},
    {"256 x 256 + c=1.0",          "0",  0, 0x78, 0, 0x78, 0, 0x3F80},
    {"E3M2 (16,1)x(16,1)",         "15", 1, 0x1C, 0x0C, 0x1C, 0x0C, 0x0000},
    {"E3M2 (20,28)x(16,28)",       "15", 1, 0x1D, 0x1F, 0x1C, 0x1F, 0x0000},
    {"E5M2 (1,16)x(1,16)",         "15", 2, 0x3C, 0x4C, 0x3C, 0x4C, 0x0000},
    {"E5M2 (256,4096)^2",          "15", 2, 0x5C, 0x6C, 0x5C, 0x6C, 0x0000},
    {"E5M2 (57344,1)^2",           "15", 2, 0x7B, 0x3C, 0x7B, 0x3C, 0x0000},
    {"E5M2 (1,16)x(1,16)",         "0",  2, 0x3C, 0x4C, 0x3C, 0x4C, 0x0000},
    {"E5M2 (256,4096)^2",          "0",  2, 0x5C, 0x6C, 0x5C, 0x6C, 0x0000},
    {"E5M2 (57344,1)^2",           "0",  2, 0x7B, 0x3C, 0x7B, 0x3C, 0x0000},
  };
  for (const Case& k : cases) {
    const bool r15 = k.row[0] == '1';
    const int ae = r15 ? 8 : 4, am = r15 ? 7 : 4;
    float a[2], w[2]; int n;
    if (k.fmt == 0) { a[0] = fp8_e4m3_decode(k.a0); w[0] = fp8_e4m3_decode(k.w0); n = 1; }
    else if (k.fmt == 1) { a[0] = fp6_e3m2_decode(k.a0); a[1] = fp6_e3m2_decode(k.a1);
                           w[0] = fp6_e3m2_decode(k.w0); w[1] = fp6_e3m2_decode(k.w1); n = 4; }
    else { a[0] = fp8_e5m2_decode(k.a0); a[1] = fp8_e5m2_decode(k.a1);
           w[0] = fp8_e5m2_decode(k.w0); w[1] = fp8_e5m2_decode(k.w1); n = 4; }
    const float c = bf16_to_f32(k.c);
    std::printf("[SPIKE] row=%-2s %-22s", k.row, k.label);
    for (int lane = 0; lane < n; lane++) {
      const float av = a[n == 1 ? 0 : lane / 2], wv = w[n == 1 ? 0 : lane % 2];
      const float p = mx_product_quantize_trunc(av * wv, 4, 3);
      const float out = fp_add_exact(fp_quantize_rne(c, ae, am), fp_quantize_rne(p, ae, am), ae, am);
      std::printf(" lane%d=0x%04X (%g)", lane, bits16(out), out);
    }
    std::printf("\n");
  }
  return 0;
}
