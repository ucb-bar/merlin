// Drive the cache metadata and external acknowledgements. Addresses denote
// metadata indices and never stand in for observed data transfers.
#include "VSweepProbe.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>

static VSweepProbe d;
static void tick() {
  d.clock = 1;
  d.eval();
  d.clock = 0;
  d.eval();
}

static int initial(int pattern, int index) {
  switch (pattern) {
  case 0:
    return 0;
  case 1:
    return 1 + index % 2;
  case 2:
    return 3;
  case 3:
    return index == 63 ? 3 : 0;
  default:
    return index % 4;
  }
}

static void run(int pattern, int pressure, int sweeps) {
  std::array<int, 64> states{};
  std::array<int, 4> due{};
  for (int i = 0; i < 64; ++i)
    states[i] = initial(pattern, i);
  d.reset = 1;
  d.start = d.ready = d.ack = d.drain = d.quiescent = d.state = 0;
  for (int i = 0; i < 4; ++i)
    tick();
  d.reset = 0;
  int reads = 0, clears = 0, writes = 0, acks = 0, peak = 0, last = 0;
  for (int t = 0; t < 2000; ++t) {
    d.start = t == 0 || (sweeps == 2 && t == 48);
    d.quiescent = t >= 7;
    // Hold each independent start constraint in turn.
    d.drain = t < 9 ? 31 : t < 19 ? 1 << ((t - 9) / 2) : 0;
    d.ready = !pressure
                  ? 7
                  : (t % 5 != 1) | ((t % 7 != 0) << 1) | ((t % 3 != 2) << 2);
    d.ack = 0;
    for (int id = 3; id >= 0; --id) {
      if (due[id] && t >= due[id]) {
        d.ack = 1;
        d.id = id;
        due[id] = 0;
        ++acks;
        last = t;
        break;
      }
    }
    d.eval();
    d.state = states[d.index];
    d.eval();
    if (d.read) {
      assert(d.busy && t > 19 && d.index == reads % 64);
      ++reads;
    }
    if (d.write) {
      assert(d.busy && d.next == 0 && states[d.cleared] != 0);
      assert((states[d.cleared] == 3) == bool(d.sent));
      states[d.cleared] = 0;
      ++clears;
    }
    if (d.sent) {
      assert(d.write && d.source < 4 && !due[d.source]);
      assert(!d.ack || d.id != d.source);
      due[d.source] = t + (pressure == 2 ? 47 - 6 * d.source : 2);
      ++writes;
      if (writes - acks > peak)
        peak = writes - acks;
    }
    if (d.done) {
      assert(!d.busy && t > last && writes == acks && reads == 64 * sweeps);
      for (int state : states)
        assert(!state);
      printf("sweep %d %d %d %d %d %d %d %d\n", pattern, pressure, sweeps,
             reads, clears, writes, acks, peak);
      tick();
      assert(!d.done);
      return;
    }
    tick();
  }
  abort();
}

int main() {
  for (int pattern = 0; pattern < 5; ++pattern)
    for (int pressure = 0; pressure < 3; ++pressure)
      for (int sweeps : {1, 2})
        run(pattern, pressure, sweeps);
  d.final();
}
