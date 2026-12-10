// Compare an MxFpMulProductDump log (RTL lane-0 BF16 bits for every code pair, c = 0) against gemmini's
// Spike MX model (software/libgemmini/spike/mx_fp_math.h). Mismatches are bucketed by the exact product
// magnitude |a*b|. NaN-input pairs (E4M3 0x7F/0xFF) are counted separately and not compared.
// Build: g++ -O1 -std=c++17 -I<gemmini>/software/libgemmini/spike spike_compare.cc -o spike_compare
// Use:   grep -o '\[DUMP\].*' mill.log | ./spike_compare
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include "mx_fp_math.h"
using namespace mx;

static uint16_t bits16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }

static const char* bucket(float ap) {
  if (ap == 0.0f) return "a) p = 0";
  if (ap < ldexpf(1.0f, -16)) return "b) 0 < |p| < 2^-16";
  if (ap < 256.0f) return "c) 2^-16 <= |p| < 256";
  if (ap <= 448.0f) return "d) 256 <= |p| <= 448";
  if (ap < 65536.0f) return "e) 448 < |p| < 2^16";
  return "f) |p| >= 2^16";
}

struct Stat { long total = 0, mism = 0; std::vector<std::string> ex; };

int main() {
  char fmt[8], row[4]; unsigned a, w, rtl;
  std::map<std::string, Stat> st;
  long nan_pairs = 0, lines = 0;
  while (std::scanf(" [DUMP] %7s %3s %x %x %x", fmt, row, &a, &w, &rtl) == 5) {
    lines++;
    const bool e4 = std::strcmp(fmt, "e4m3") == 0;
    const bool r15 = std::strcmp(row, "15") == 0;
    const int ae = r15 ? 8 : 4, am = r15 ? 7 : 4;
    const float av = e4 ? fp8_e4m3_decode((uint8_t)a) : fp6_e3m2_decode((uint8_t)a);
    const float wv = e4 ? fp8_e4m3_decode((uint8_t)w) : fp6_e3m2_decode((uint8_t)w);
    if (std::isnan(av) || std::isnan(wv)) { nan_pairs++; continue; }
    const float p = av * wv;  // exact: <= 8 significant bits
    const float q = mx_product_quantize_trunc(p, 4, 3);
    const float out = fp_add_exact(fp_quantize_rne(0.0f, ae, am), fp_quantize_rne(q, ae, am), ae, am);
    const uint16_t exp_bits = bits16(out);
    Stat& s = st[std::string(fmt) + " row " + row + "  " + bucket(std::fabs(p))];
    s.total++;
    if (exp_bits != (uint16_t)rtl) {
      s.mism++;
      if (s.ex.size() < 4) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "a=0x%02X b=0x%02X p=%g  RTL=0x%04X  Spike=0x%04X (%g)", a, w, p, rtl, exp_bits, out);
        s.ex.push_back(buf);
      }
    }
  }
  std::printf("lines=%ld  nan-input pairs skipped=%ld\n", lines, nan_pairs);
  std::printf("%-40s %8s %10s\n", "format / row / exact product bucket", "pairs", "mismatch");
  for (auto& kv : st) {
    std::printf("%-40s %8ld %10ld\n", kv.first.c_str(), kv.second.total, kv.second.mism);
    for (auto& e : kv.second.ex) std::printf("      e.g. %s\n", e.c_str());
  }
  return 0;
}
