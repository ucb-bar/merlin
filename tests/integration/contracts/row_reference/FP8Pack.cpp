// Exercise one generated FP8Pack with and without a bubble between each pair of
// requests.
#include "VFP8Pack.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
  VerilatedContext context;
  context.threads(1);
  VFP8Pack dut(&context);
#define LANE(j) &dut.io_req_bits_xVec_##j
  SData *input[] = {LANE(0),  LANE(1),  LANE(2),  LANE(3), LANE(4),  LANE(5),
                    LANE(6),  LANE(7),  LANE(8),  LANE(9), LANE(10), LANE(11),
                    LANE(12), LANE(13), LANE(14), LANE(15)};
#undef LANE
#define LANE(j) &dut.io_resp_bits_result_##j
  SData *output[] = {LANE(0),  LANE(1),  LANE(2),  LANE(3), LANE(4),  LANE(5),
                     LANE(6),  LANE(7),  LANE(8),  LANE(9), LANE(10), LANE(11),
                     LANE(12), LANE(13), LANE(14), LANE(15)};
#undef LANE
  auto tick = [&](bool valid, bool expected) {
    dut.io_req_valid = valid;
    dut.clock = 0;
    dut.eval();
    dut.clock = 1;
    dut.eval();
    if (dut.io_resp_valid != expected)
      std::abort();
  };
  dut.reset = 1;
  tick(false, false);
  dut.reset = 0;
  for (int i = 1; i < argc; ++i) {
    int shift = std::atoi(argv[i]);
    if (shift < -127 || shift > 127)
      std::abort();
    dut.io_req_bits_expShift = shift & 255;
    for (int word = 0; word < 65536; word += 32) {
      for (int j = 0; j < 16; j++)
        *input[j] = word + j;
      tick(true, false);
      if (word & 32)
        tick(false, false);
      for (int j = 0; j < 16; j++)
        *input[j] = word + 16 + j;
      tick(true, true);
      for (int j = 0; j < 16; j++) {
        std::putchar(*output[j] & 255);
        std::putchar(*output[j] >> 8);
      }
    }
  }
  tick(false, false);
  dut.final();
}
