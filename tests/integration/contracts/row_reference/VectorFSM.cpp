#include "VVectorFSM.h"
#include <cstdint>
#include <iostream>
int main() {
  VVectorFSM d;
  auto tick = [&]() {
    d.clock = 0;
    d.eval();
    d.clock = 1;
    d.eval();
    d.clock = 0;
    d.eval();
  };
  auto ready = [&](int op) {
    d.io_in_instType = op;
    d.eval();
    return (int)d.io_out_VEReady;
  };
  d.io_in_instReadBank1 = 2;
  d.io_in_instReadBank2 = 4;
  d.io_in_instWriteBank = 8;
  for (int op = 0; op < 30; ++op) {
    if (op == 15)
      continue;
    d.reset = 1;
    d.io_in_instFire = d.io_in_dataOutFire1 = d.io_in_dataOutFire2 =
        d.io_in_dataInFire1 = d.io_in_dataInFire2 = 0;
    tick();
    tick();
    d.reset = 0;
    if (!ready(op))
      return 1;
    d.io_in_instFire = 1;
    d.io_in_dataInFire1 = d.io_in_dataInFire2 = 1;
    tick();
    d.io_in_instFire = 0;
    uint32_t mask = 0;
    for (int other = 0; other < 30; ++other)
      if (other != 15)
        mask |= ready(other) << other;
    if (ready(op))
      return 2;
    int state = d.io_out_state;
    for (int i = 0; i < 155; i++)
      tick();
    d.io_in_dataInFire1 = d.io_in_dataInFire2 = 0;
    if (ready(op))
      return 3;
    bool dual = op == 13 || op == 19 || op == 20;
    int resp1 = 0, resp2 = 0, wr1 = 0, wr2 = 0, cycle = 0, first = 0;
    for (; cycle < 400; ++cycle) {
      bool en1 = (cycle % 5 != 1) && (!dual || resp1 < 32);
      bool en2 = dual && (cycle % 3 == 1) && resp2 < 32;
      d.io_in_dataOutFire1 = en1;
      d.io_in_dataOutFire2 = en2;
      bool available = ready(op);
      resp1 += en1;
      resp2 += en2;
      wr1 += d.io_out_writeValid1;
      wr2 += d.io_out_writeValid2;
      if (!first && wr1 > 0)
        first = resp1;
      tick();
      if (available)
        break;
    }
    if (cycle == 400 || d.io_out_state != 0)
      return 4;
    std::cout << op << ' ' << state << ' ' << mask << ' ' << resp1 << ' '
              << resp2 << ' ' << wr1 << ' ' << wr2 << ' ' << first << ' '
              << cycle + 1 << '\n';
  }
}
