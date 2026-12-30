// Issue raw move commands and return one modeled DMA credit per accepted
// request.
#include "Vload.h"
#include <iostream>
#include <vector>
struct Cmd {
  uint64_t code, a, b;
};
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::ios::sync_with_stdio(false);
  std::vector<Cmd> q;
  Cmd x;
  while (std::cin >> x.code >> x.a >> x.b)
    q.push_back(x);
  Vload d;
  d.io_completed_ready = 1;
  d.io_dma_resp_valid = 0;
  size_t n = 0;
  int idle = 0;
  for (int t = 0; t < 300000; t++) {
    d.clock = 0;
    d.reset = t < 3;
    d.io_cmd_valid = t >= 3 && n < q.size();
    d.io_dma_req_ready = t % 5 != 1;
    if (d.io_cmd_valid) {
      d.io_cmd_bits_cmd_inst_funct = q[n].code;
      d.io_cmd_bits_cmd_rs1 = q[n].a;
      d.io_cmd_bits_cmd_rs2 = q[n].b;
      d.io_cmd_bits_rob_id_bits = n % 64;
    }
    d.eval();
    bool fire = d.io_dma_req_valid && d.io_dma_req_ready;
    int id = d.io_dma_req_bits_cmd_id;
    int bytes = d.io_dma_req_bits_cols;
    if (fire) {
      std::cout << d.io_dma_req_bits_vaddr << ' '
                << d.io_dma_req_bits_laddr_data << ' ' << bytes << ' '
                << int(d.io_dma_req_bits_all_zeros) << ' '
                << int(d.io_dma_req_bits_pixel_repeats) << ' '
                << d.io_dma_req_bits_block_stride << ' '
                << d.io_dma_req_bits_repeats << ' ' << d.io_dma_req_bits_scale
                << ' ' << id << '\n';
    }
    if (d.io_cmd_valid && d.io_cmd_ready)
      n++;
    idle = (n == q.size() && !d.io_busy) ? idle + 1 : 0;
    if (idle >= 20) {
      d.final();
      return 0;
    }
    d.clock = 1;
    d.eval();
    d.io_dma_resp_valid = fire;
    d.io_dma_resp_bits_bytesRead = bytes;
    d.io_dma_resp_bits_cmd_id = id;
  }
  return 3;
}
