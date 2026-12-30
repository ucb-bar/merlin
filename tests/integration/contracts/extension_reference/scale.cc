#include "gemmini_params.h"
#include <cstring>
extern "C" int scale(int v, unsigned b, bool relu) {
  float gain;
  memcpy(&gain, &b, sizeof(b));
  int y = ACC_SCALE(v, gain);
  return relu && y < 0 ? 0 : y;
}
