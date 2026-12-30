// Inject decoded inputs and external load responses. Emit raw observations.
// The independent Python side derives all expected masks from the design.
#include "VHazard.h"
#include "verilated.h"

#include <cinttypes>
#include <cstdio>
#include <stdexcept>

static void tick(VHazard &d) {
  d.clock = 1;
  d.eval();
  d.clock = 0;
  d.eval();
}

static void check(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected sequencer state");
}

static void trial(VHazard &d, int a, int b, int dest, int beat, bool wrap,
                  bool present, bool blocked, bool pending) {
  d.clock = 0;
  d.io_srcA = a;
  d.io_srcB = b;
  d.io_dest = dest;
  d.io_vatMac = wrap ? 15 : 3;
  d.io_vatLoad = wrap ? 0 : 4;
  d.io_vat_tail = wrap ? 1 : 5;
  d.io_init = d.io_dis = 0;
  d.io_second = beat / 2;
  d.io_readyB = 1;
  d.io_pending = pending && blocked ? uint64_t(1) << (2 * b + 1) : 0;
  d.io_vmu_lresp_valid = d.io_vmu_lresp_bits = 0;
  d.reset = 1;
  d.eval();
  tick(d);
  d.reset = 0;

  d.io_init = 1;
  for (int group : {0, 1}) {
    d.io_init_eg = 2 * a + group;
    tick(d);
  }
  d.io_init = 0;
  d.io_dis = 1;
  tick(d);
  d.io_dis = 0;
  for (int j = 0; j < beat; ++j) {
    d.eval();
    check(d.io_macFire);
    tick(d);
  }

  d.io_readyB = pending || !blocked;
  d.io_vmu_lresp_valid = present;
  d.eval();
  check(d.io_lhs == 0x11 && d.io_macFire == !blocked);
  const bool accepted = d.io_loadFire;
  const auto intent = d.io_mask;
  const auto war = d.io_war;
  if (blocked) {
    tick(d);
    d.io_readyB = 1;
    d.io_pending = 0;
    d.io_vmu_lresp_valid = present && !accepted;
    d.eval();
    check(d.io_macFire && intent == d.io_mask);
  }
  std::printf("%" PRIu64 " %d %d %d %d %d %d\n", uint64_t(intent), d.io_readEg,
              d.io_rightEg, d.io_writeEg, war, accepted, d.io_lhs);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  VHazard d;
  int a, b, dest, beat, wrap, present, blocked, pending;
  while (std::scanf("%d %d %d %d %d %d %d %d", &a, &b, &dest, &beat, &wrap,
                    &present, &blocked, &pending) == 8)
    trial(d, a, b, dest, beat, wrap, present, blocked, pending);
  d.final();
}
