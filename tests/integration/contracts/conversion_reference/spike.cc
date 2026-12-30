#include "mx_fp_math.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>
// One logical row at a time; conversion and lookup functions are from pinned
// Spike.
int main(int argc, char **argv) {
  using namespace std;
  if (argc < 7)
    return 1;
  int m = atoi(argv[1]), n = atoi(argv[2]), g = atoi(argv[6]), groups = n / 32;
  string mode(argv[3]);
  uint8_t books[2][16];
  for (int i = 0; i < 2; i++) {
    uint32_t words[3];
    cin.read(reinterpret_cast<char *>(words), 12);
    mx::unpack_lut_96bit(words, books[i]);
  }
  vector<uint8_t> y(m * n / (mode == "e4m3" ? 1 : 2)), s(m * groups);
  for (int r = 0; r < m; r++)
    for (int b = 0; b < groups; b++) {
      float values[32], peak = FLT_EPSILON;
      bool nan = false, inf = false;
      for (int i = 0; i < 32; i++) {
        uint16_t word;
        cin.read(reinterpret_cast<char *>(&word), 2);
        float x = values[i] = mx::bf16_to_f32(word);
        if (isnan(x))
          nan = true;
        else if (isinf(x))
          inf = true;
        else
          peak = max(peak, fabsf(x));
      }
      int exp =
          nan || inf ? 255 : min(254, max(0, int(floorf(log2f(peak))) + 127));
      float scale = nan   ? float(NAN)
                    : inf ? float(INFINITY)
                          : ldexpf(1.0f, exp - 127);
      s[b * m + r] = exp;
      for (int i = 0; i < 32; i++) {
        float f = values[i] / scale;
        if (mode == "e4m3")
          y[r * n + b * 32 + i] =
              f == 0.f && signbit(f) ? 128 : mx::fp8_e4m3_to_code(f);
        else {
          uint16_t sb = mx::f32_to_bf16_rne(f);
          int k = mode == "fp4" ? mx::bf16_bits_to_fp4_e2m1_code(sb)
                                : mx::fp6e3m2_nearest_finder(
                                      mx::bf16_bits_to_fp6_e3m2_code(sb),
                                      books[(r >> g) & 1]);
          y[(r / 2) * n + b * 32 + i] |= k << ((r & 1) * 4);
        }
      }
    }
  cout.write(reinterpret_cast<char *>(y.data()), y.size());
  cout.write(reinterpret_cast<char *>(s.data()), s.size());
}
