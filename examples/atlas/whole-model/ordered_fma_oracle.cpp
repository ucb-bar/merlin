// Bit-exact native accelerator for the pinned npu_model RTL MXU0 fma_bits.
// Every result is differential-checked against the Python reference before use.
#include <algorithm>
#include <cstdint>

extern "C" std::uint16_t atlas_ordered_fma(std::uint8_t a, std::uint8_t b,
                                            std::uint16_t addend) {
  int ps = (a ^ b) >> 7;
  int ae0 = (a >> 3) & 15;
  int be0 = (b >> 3) & 15;
  if (!ae0 || !be0) return addend;
  int product_sig = (8 | (a & 7)) * (8 | (b & 7));
  int carry = product_sig >> 7;
  int pe = ae0 + be0 - 1 + carry + 114;
  int pm = (carry ? product_sig : product_sig << 1) & 127;
  int ae = (addend >> 7) & 255;
  int am = addend & 127;
  int az = addend >> 15;
  if (!ae) return static_cast<std::uint16_t>((ps << 15) | (pe << 7) | pm);
  int p = (128 | pm) << 3;
  int q = (128 | am) << 3;
  int e, diff, sign, other, big, small;
  if (pe > ae || (pe == ae && p >= q)) {
    e = pe; diff = pe - ae; sign = ps; other = az; big = p; small = q;
  } else {
    e = ae; diff = ae - pe; sign = az; other = ps; big = q; small = p;
  }
  int shift = std::min(diff, 11);
  int sticky = !!(small & ((1 << shift) - 1));
  small = (small >> shift) | sticky;
  int sig = sign == other ? big + small : big - small;
  if (!sig) return 0;
  if (sig & 2048) {
    sticky |= sig & 1;
    sig >>= 1;
    e = (e + 1) & 255;
  } else if (!(sig & 1024)) {
    int bit_length = 32 - __builtin_clz(static_cast<unsigned int>(sig));
    shift = std::min(11 - bit_length, e);
    sig = (sig << shift) & 2047;
    e -= shift;
  }
  int frac = (sig >> 3) & 127;
  frac += !!((sig & 4) && ((sig & 3) || sticky || (sig & 8)));
  if (frac == 128) { frac = 0; e = (e + 1) & 255; }
  if (e > 254) { e = 254; frac = 127; }
  return static_cast<std::uint16_t>((sign << 15) | (e << 7) | frac);
}

extern "C" void atlas_ordered_dot(const std::uint8_t* a, const std::uint8_t* w,
                                   int panels, std::uint16_t* output) {
  for (int row = 0; row < 32; ++row)
    for (int col = 0; col < 32; ++col) {
      std::uint16_t value = 0;
      for (int panel = 0; panel < panels; ++panel)
        for (int k = 0; k < 32; ++k)
          value = atlas_ordered_fma(a[panel*1024 + row*32 + k],
                                    w[panel*1024 + col*32 + k], value);
      output[row*32 + col] = value;
    }
}
