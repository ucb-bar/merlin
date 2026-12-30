// Exclusive conversion path. Drive backpressure independently on both scale
// outputs. Return raw handshakes and payloads, without predicting addresses.
#include "VChain.h"
#include "verilated.h"
#include <array>
#include <deque>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
constexpr unsigned src = 4065, dst = 12288;
constexpr uint64_t base = 0x100023000ull;
void tick(VChain &d) {
  d.clock = 1;
  d.eval();
  d.clock = 0;
  d.eval();
}
struct Response {
  unsigned row;
  int due;
};
} // namespace

int main(int argc, char **argv) {
  if (argc != 8)
    return 1;
  int m = std::stoi(argv[1]), n = std::stoi(argv[2]);
  std::string mode(argv[3]);
  int hold = std::stoi(argv[7]);
  Verilated::threadContextp()->threads(1);
  VChain d;
  std::cin.read(reinterpret_cast<char *>(&d.book0[0]), 12);
  std::cin.read(reinterpret_cast<char *>(&d.book1[0]), 12);
  std::vector<std::array<uint32_t, 4>> memory(m * n / 8);
  std::cin.read(reinterpret_cast<char *>(memory.data()), 2 * m * n);
  if (!std::cin)
    return 2;
  std::ofstream data("values", std::ios::binary);
  d.clock = 0;
  d.reset = 1;
  d.io_cmd_valid = d.io_lut2_write_valid = d.mx_lut_enabled = 0;
  d.io_rd_resp_0_valid = d.io_rd_resp_1_valid = d.io_rd_resp_2_valid =
      d.io_rd_resp_3_valid = 0;
  d.sfout_outstanding = 0;
  d.io_scaleMem_write_ready = d.io_scaleMem_write_act_resident_ready = 1;
  tick(d);
  tick(d);
  d.reset = 0;
  if (mode == "lut") {
    d.io_lut2_write_valid = 1;
    d.eval();
    for (int t = 0; !d.io_lut2_write_ready; ++t) {
      if (t >= 500)
        return 3;
      tick(d);
    }
    tick(d);
    d.io_lut2_write_valid = 0;
    tick(d);
  }
  d.io_cmd_valid = 1;
  d.io_cmd_bits_src = src;
  d.io_cmd_bits_dst = dst;
  d.io_cmd_bits_m = m;
  d.io_cmd_bits_n = n;
  d.io_cmd_bits_scale_addr = base;
  d.io_cmd_bits_fp4 = mode == "fp4";
  d.io_cmd_bits_lut = d.io_cmd_bits_lut_fp6 = mode == "lut";
  d.io_cmd_bits_lut_alt = 0;
  d.io_cmd_bits_tiled = std::stoi(argv[4]);
  d.io_cmd_bits_resident = std::stoi(argv[5]);
  d.io_cmd_bits_lut_g = std::stoi(argv[6]);
  d.eval();
  if (!d.io_cmd_ready)
    return 4;
  tick(d);
  d.io_cmd_valid = 0;
  std::deque<Response> banks[4];
  int ack = 0;
  for (int t = 1; t <= 200000; ++t) {
    d.io_rd_req_ready = t % 9 != 3;
    d.io_wr_ready = t % 7 > 1;
    d.io_scaleMem_write_ready = t % 11 > 4;
    d.io_scaleMem_write_act_resident_ready = t % 5 > 1;
    d.sfout_outstanding = t <= ack;
#define FILL(B)                                                                \
  {                                                                            \
    auto &q = banks[B];                                                        \
    d.io_rd_resp_##B##_valid = !q.empty() && q.front().due <= t;               \
    if (!q.empty())                                                            \
      for (int w = 0; w < 4; w++)                                              \
        d.io_rd_resp_##B##_bits[w] = memory.at(q.front().row - src)[w];        \
  }
    FILL(0) FILL(1) FILL(2) FILL(3) d.eval();
    if (d.io_busy != d.io_active || d.io_cmd_ready == d.io_busy)
      return 5;
    int rd = -1, reply = -1, out = -1, wr = -1, put = -1, mirror = -1;
    uint32_t mask = 0;
    if (d.io_rd_req_ready && d.io_rd_req_valid) {
      unsigned row = d.io_rd_req_bits;
      banks[row >> 12].push_back({row, t + 1 + int(row % 4)});
      rd = row;
    }
#define TAKE(B)                                                                \
  if (d.io_rd_resp_##B##_ready && d.io_rd_resp_##B##_valid) {                  \
    if (reply >= 0)                                                            \
      return 6;                                                                \
    reply = banks[B].front().row;                                              \
    banks[B].pop_front();                                                      \
  }
    TAKE(0)
    TAKE(1) TAKE(2) TAKE(3) if (d.io_rq_out_valid && d.io_rq_out_ready) {
      if (!d.io_sr_tag_out)
        return 7;
      out = d.io_rq_out_garbage;
    }
    if (d.io_wr_valid && d.io_wr_ready) {
      wr = d.io_wr_bits_addr;
      data.write(reinterpret_cast<char *>(&d.io_wr_bits_data[0]), 16);
    }
    if (d.io_scaleMem_write_valid && d.io_scaleMem_write_ready) {
      auto addr = d.io_scaleMem_write_bits_addr;
      if (addr < base || addr >= base + 2048)
        return 8;
      put = addr - base;
      mask = d.io_scaleMem_write_bits_mask;
      data.write(reinterpret_cast<char *>(&d.io_scaleMem_write_bits_data[0]),
                 32);
      ack = t + hold;
    }
    if (d.io_scaleMem_write_act_resident_valid &&
        d.io_scaleMem_write_act_resident_ready) {
      mirror = d.io_scaleMem_write_act_resident_bits_addr;
      data.write(
          reinterpret_cast<char *>(&d.io_scaleMem_write_act_resident_bits_data),
          8);
    }
    std::cout << rd << ' ' << reply << ' '
              << (d.io_rq_in_valid && d.io_rq_in_ready) << ' ' << out << ' '
              << wr << ' ' << put << ' ' << mask << ' ' << mirror << ' '
              << int(d.io_scale_flush_busy) << ' ' << int(d.sfout_outstanding)
              << ' ' << !d.io_busy << '\n';
    if (!d.io_busy)
      return data.good() ? 0 : 9;
    tick(d);
  }
  return 10;
}
