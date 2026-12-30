#include "VVmem.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <sys/resource.h>
VVmem d;
void tick() {
  d.clock = 0;
  d.eval();
  d.clock = 1;
  d.eval();
  d.clock = 0;
  d.eval();
}
void idle() {
  d.io_dmaWrite_valid = d.io_dmaRead_valid = 0;
  d.io_lsuScalarRead_valid = d.io_lsuScalarWrite_valid = 0;
  d.io_lsuVecRead_valid = d.io_lsuVecWrite_valid = 0;
  d.io_tl_a_valid = 0;
}
void write(int bank, int line, int word) {
  idle();
  d.io_dmaWrite_valid = 1;
  d.io_dmaWrite_bits_bankIdx = bank;
  d.io_dmaWrite_bits_bankAddr = line;
  d.io_dmaWrite_bits_data[0] = word;
  d.eval();
  assert(d.io_dmaWriteGrant);
  tick();
}
int read(int bank, int line) {
  idle();
  d.io_dmaRead_valid = 1;
  d.io_dmaRead_bits_bankIdx = bank;
  d.io_dmaRead_bits_bankAddr = line;
  d.eval();
  assert(d.io_dmaReadGrant);
  tick();
  assert(d.io_dmaReadData_valid);
  return d.io_dmaReadData_bits[0];
}
int main(int argc, char **argv) {
  // The negative test deliberately reaches an RTL assertion.
  rlimit limit{0, 0};
  setrlimit(RLIMIT_CORE, &limit);
  idle();
  d.reset = 1;
  tick();
  tick();
  d.reset = 0;
  tick();
  if (argc > 1) {
    d.io_lsuScalarRead_valid = d.io_lsuVecRead_valid = 1;
    d.io_lsuScalarRead_bits_bankIdx = d.io_lsuVecRead_bits_bankIdx = 0;
    tick();
    return 1;
  }
  int denied = 0, granted = 0;
  for (int a = 0; a < 6; a++)
    for (int b = 0; b < 6; b++)
      for (int l = 0; l < 4; l++)
        for (int r = 0; r < 2; r++) {
          idle();
          d.io_lsuScalarRead_bits_bankIdx = d.io_lsuVecRead_bits_bankIdx = a;
          d.io_lsuScalarWrite_bits_bankIdx = d.io_lsuVecWrite_bits_bankIdx = a;
          d.io_dmaRead_bits_bankIdx = d.io_dmaWrite_bits_bankIdx = b;
          d.io_lsuScalarRead_valid = l == 0;
          d.io_lsuVecRead_valid = l == 1;
          d.io_lsuScalarWrite_valid = l == 2;
          d.io_lsuVecWrite_valid = l == 3;
          d.io_dmaWrite_valid = r;
          d.io_dmaRead_valid = !r;
          d.eval();
          int grant = r ? d.io_dmaWriteGrant : d.io_dmaReadGrant;
          assert(grant == (a != b));
          if (grant)
            granted++;
          else
            denied++;
          tick();
        }
  printf("PASS 288 LSU/DMA pairings, %d same-bank denials, %d different-bank "
         "grants\n",
         denied, granted);
  for (int bank = 0; bank < 6; bank++) {
    for (int row = 0; row < 32; row++)
      write(bank, row, 0x5000 + row);
    write(bank, 64, 0xc0de);
    idle();
    int blocked = 0;
    for (int cycle = 0; cycle <= 32; cycle++) {
      d.io_lsuVecRead_valid = cycle < 32;
      d.io_lsuVecRead_bits_bankIdx = bank;
      d.io_lsuVecRead_bits_bankAddr = cycle;
      d.io_dmaWrite_valid = cycle >= 4;
      d.io_dmaWrite_bits_bankIdx = bank;
      d.io_dmaWrite_bits_bankAddr = 64;
      d.io_dmaWrite_bits_data[0] = 0x1234;
      d.eval();
      assert(d.io_dmaWriteGrant == (cycle == 32));
      blocked += d.io_dmaWrite_valid && !d.io_dmaWriteGrant;
      tick();
      if (cycle < 32)
        assert(d.io_lsuVecReadData_valid &&
               d.io_lsuVecReadData_bits[0] == 0x5000 + cycle);
    }
    assert(blocked == 28 && read(bank, 64) == 0x1234);
    for (int row = 0; row < 32; row++)
      assert(read(bank, row) == 0x5000 + row);
  }
  puts("PASS 6 banks 32-row read with DMA on other line from cycle 4, 28 "
       "blocked cycles then grant, exact readback");
  for (int a = 0; a < 6; a++)
    for (int b = 0; b < 6; b++) {
      idle();
      d.io_dmaWrite_valid = d.io_dmaRead_valid = 1;
      d.io_dmaWrite_bits_bankIdx = a;
      d.io_dmaRead_bits_bankIdx = b;
      d.eval();
      assert(d.io_dmaWriteGrant && d.io_dmaReadGrant == (a != b));
      tick();
    }
  puts("PASS 36 DMA pairs write wins if same bank, otherwise both granted");
  d.final();
}
