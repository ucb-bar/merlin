// Clock the scalar issue logic with one-cycle instruction and load memory
// returns. The core registers pending loads and the returned data internally.
#include "VScalarCore.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sys/resource.h>

int main(int argc, char **argv) {
  rlimit noCore{0, 0};
  if (argc != 2 || setrlimit(RLIMIT_CORE, &noCore) != 0)
    return 1;
  uint32_t imem[512] = {};
  std::ifstream input(argv[1], std::ios::binary);
  input.read(reinterpret_cast<char *>(imem), sizeof(imem));
  if (!input.gcount() || input.gcount() % 4)
    return 6;
  VScalarCore d;
  auto tick = [&]() {
    d.clock = 0;
    d.eval();
    d.clock = 1;
    d.eval();
    d.clock = 0;
    d.eval();
  };
  d.reset = 1;
  d.io_execRunWrite = 0;
  d.io_execRun = 0;
  d.io_imemFetch_rdata = 0x13;
  d.io_scalarMemResp_valid = 0;
  d.io_scalarMemResp_bits = 0x7f;
  d.io_csrPort_rdata = 0;
  d.io_mregReadBusy = d.io_mregWriteBusy = 0;
  d.io_lsu_scalar_busy = d.io_lsu_vload_busy = d.io_lsu_vstore_busy =
      d.io_vpu_status_issueBusy = 0;
  tick();
  tick();
  d.reset = 0;
  d.io_execRunWrite = d.io_execRun = 1;
  tick();
  d.io_execRunWrite = 0;
  bool response = false;
  for (int t = 0; t < 64; ++t) {
    d.io_scalarMemResp_valid = response;
    d.io_lsu_scalar_busy = response;
    d.eval();
    unsigned addr = d.io_imemFetch_addr;
    if (addr >= 512)
      return 5;
    response = d.io_scalarMemCmd_valid && !d.io_scalarMemCmd_bits_isStore;
    if (d.io_vpuCmd_valid)
      std::printf("scale %u\n", unsigned(d.io_vpuCmd_bits_scaleE8M0));
    if (d.io_csrPort_set_illegal)
      return 3;
    if (d.io_csrPort_set_ecall)
      return 0;
    tick();
    d.io_imemFetch_rdata = imem[addr];
  }
  return 4;
}
