// Two decoded SFU inputs. All queue states, responses, and ready signals are
// driven here.
#include "VSyncProbe.h"
#include <cstdio>
#include <cstdlib>

VSyncProbe d;
int cyc;
void tick() {
  d.clock = 0;
  d.eval();
  d.clock = 1;
  d.eval();
  d.clock = 0;
  d.eval();
  cyc++;
}
void require(bool ok, const char *property) {
  if (!ok) {
    fprintf(stderr,
            "FAIL cycle=%d %s count=%d response=%d accepted=%d wb=%d,%d "
            "fence_pending=%d covered=%d completed=%d\n",
            cyc, property, d.count, d.response, d.accepted, d.cores_0_wb,
            d.cores_1_wb, d.cores_0_pendingD, d.cores_0_covered,
            d.cores_0_completed);
    std::exit(1);
  }
}
void reset(int slot = 0) {
  d.cores_0_issue = d.cores_1_issue = 0;
  d.cores_0_globalQueuesEmpty = d.cores_0_sharedQueuesEmpty = 0;
  d.cores_1_globalQueuesEmpty = d.cores_1_sharedQueuesEmpty = 0;
  d.cores_0_ready = d.cores_1_ready = 1;
  d.cores_0_d_done = d.cores_0_i_done = d.cores_1_d_done = d.cores_1_i_done = 0;
  d.which = slot;
  d.reset = 1;
  tick();
  tick();
  d.reset = 0;
  tick();
  cyc = 0;
}
void send(int core, int warp, int id, int want) {
  if (core == 0) {
    d.cores_0_issue = 1;
    d.cores_0_warp = warp;
    d.cores_0_rs1 = id;
    d.cores_0_rs2 = want;
  } else {
    d.cores_1_issue = 1;
    d.cores_1_warp = warp;
    d.cores_1_rs1 = id;
    d.cores_1_rs2 = want;
  }
  tick();
  d.cores_0_issue = d.cores_1_issue = 0;
  d.eval();
  require(d.accepted == (1 << core), "one accepted per request");
  require((core == 0 ? d.cores_0_req : d.cores_1_req) == (want & 15),
          "raw count truncated");
  tick();
}
void drain(int mask0, int mask1, int id = -1, int n = 0, int phase = 0) {
  int out0 = 0, out1 = 0;
  for (int i = 0; i < 10; i++) {
    require(!(d.cores_0_wb & out0) && !(d.cores_1_wb & out1),
            "no double writeback");
    out0 |= d.cores_0_wb;
    out1 |= d.cores_1_wb;
    tick();
  }
  require(out0 == mask0 && out1 == mask1, "all expected participants released");
  if (id >= 0)
    printf("release %d %d %d %d %d\n", id, n, phase, out0, out1);
}
void collective(int slot, int raw, int n, int rounds) {
  reset(slot);
  for (int pass = 0; pass < rounds; pass++) {
    int a = 0, b = 0;
    for (int k = 0; k < n; k++) {
      int i = pass ? n - 1 - k : k;
      int c = i % 2;
      (c == 0 ? a : b) |= 1 << (i / 2);
      send(c, i / 2, slot, raw);
      require(d.count == n - k - 1, "counter after accepted request");
      require(d.response == (k + 1 == n ? 3 : 0),
              "single broadcast after final arrival");
      if (d.response)
        require(d.ackID == slot, "correct broadcast slot");
      require(d.cores_0_wb == 0 && d.cores_1_wb == 0, "no early writeback");
    }
    drain(a, b, raw == n ? slot : -1, n, pass);
  }
}
void fence(int op = 0, int warp = 0, int doneD = 0, int doneI = 0) {
  d.cores_0_issue = op;
  d.cores_0_warp = warp;
  d.cores_0_pc = 0x8000 + 4 * warp;
  d.cores_0_d_done = doneD;
  d.cores_0_i_done = doneI;
  tick();
  d.cores_0_issue = d.cores_0_d_done = d.cores_0_i_done = 0;
  d.eval();
}
int main() {
  for (int id = 0; id < 16; id++)
    for (int n = 1; n <= 16; n++)
      collective(id, n, n, 2);

  collective(3, 0, 16, 1);
  collective(3, 32, 16, 1);
  collective(4, 17, 1, 1);
  puts("PASS raw count aliases 0/16/32 -> 16, 17 -> 1");
  reset(4);
  send(0, 0, 4, 2);
  require(!d.response, "wait first");
  send(1, 0, 4, 2);
  require(d.response == 3, "premature per-core release");
  drain(1, 1);
  puts("PASS slot collision both cores released with 1/2 local arrivals on "
       "each core");
  reset(4);
  send(0, 0, 4, 2);
  send(1, 0, 4, 8);
  require(d.response == 3, "second count ignored");
  drain(1, 1);
  puts("PASS mismatched counts first=2 second=8 releases after two");
  reset(4);
  send(0, 0, 4, 2);
  send(1, 0, 20, 2);
  require(d.response == 3 && d.ackID == 4, "noncanonical slot alias");
  drain(1, 1);
  puts("PASS slot alias 20 -> 4");
  reset(4);
  send(0, 0, 4, 2);
  send(1, 0, 5, 2);
  require(!d.response && d.count == 1, "different slots block");
  send(0, 1, 4, 2);
  require(d.response == 3 && d.ackID == 4, "only slot 4");
  drain(3, 0);
  require(d.cores_1_stall == 1, "slot 5 held");
  send(1, 1, 5, 2);
  require(d.response == 3 && d.ackID == 5, "slot 5 now");
  drain(0, 3);
  puts("PASS disjoint slots complete independently");
  reset(3);
  d.cores_0_issue = d.cores_1_issue = 1;
  d.cores_0_rs1 = d.cores_1_rs1 = 3;
  d.cores_0_warp = d.cores_1_warp = 7;
  d.cores_0_rs2 = d.cores_1_rs2 = 2;
  tick();
  d.cores_0_issue = d.cores_1_issue = 0;
  int first = d.accepted;
  tick();
  require((first == 1 || first == 2) && d.accepted == (3 - first) &&
              !d.response,
          "arbitrated one per cycle");
  tick();
  require(d.response == 3 && d.ackID == 3, "simultaneous release");
  drain(128, 128);
  puts("PASS simultaneous arrivals serialized and released both warps");
  // Two D fences before queues drain, then accept another at start, middle and
  // end.
  reset();
  d.cores_0_ready = 0;
  fence(2, 0);
  require(!d.cores_0_d_start, "both nonempty");
  d.cores_0_globalQueuesEmpty = 1;
  fence(2, 1);
  require(!d.cores_0_d_start, "shared nonempty");
  d.cores_0_globalQueuesEmpty = 0;
  d.cores_0_sharedQueuesEmpty = 1;
  fence();
  require(!d.cores_0_d_start, "global nonempty");
  d.cores_0_globalQueuesEmpty = 1;
  d.eval();
  require(d.cores_0_d_start, "both empty");
  fence(2, 2);
  printf("batch %d\n", d.cores_0_covered);
  require(d.cores_0_covered == 3 && d.cores_0_pendingD == 7,
          "no same-start coverage");
  fence(2, 3);
  require(d.cores_0_covered == 3 && d.cores_0_completed == 0,
          "active coverage stable");
  fence(2, 4, 1);
  require(d.cores_0_completed == 3 && d.cores_0_pendingD == 28,
          "first completion only");
  require(d.cores_0_d_start, "second flush starts");
  fence();
  printf("batch %d\n", d.cores_0_covered);
  require(d.cores_0_covered == 28, "second coverage");
  fence(0, 0, 1);
  require(d.cores_0_completed == 31 && !d.cores_0_pendingD,
          "second completion");
  d.cores_0_ready = 1;
  d.eval();
  drain(31, 0);

  reset();
  d.cores_0_globalQueuesEmpty = d.cores_0_sharedQueuesEmpty = 1;
  fence(3, 6);
  require(d.cores_0_d_start && !d.cores_0_i_start, "I also needs D first");
  fence();
  fence(0, 0, 0, 1);
  require(!d.cores_0_i_start && d.cores_0_pendingI == 64 && !d.cores_0_wb,
          "early I ignored");
  fence(0, 0, 1);
  require(d.cores_0_i_start && d.cores_0_pendingI == 64 && !d.cores_0_wb,
          "D before I");
  fence();
  fence(0, 0, 0, 1);
  require(d.cores_0_wb == 64 && d.cores_0_pcOut == 0x8018, "I flush completes");
  puts("PASS I fence requires D then I flush, original warp PC restored");
  reset();
  fence(4, 5);
  fence();
  require(!d.cores_0_wb, "shared fence blocked");
  d.cores_0_sharedQueuesEmpty = 1;
  fence();
  require(d.cores_0_wb == 32 && !d.cores_0_d_start && !d.cores_0_i_start,
          "shared only");
  puts("PASS shared fence completes while global queue nonempty, no flush "
       "requested");
  // Distinct simultaneous requests, forced to alias slot and count against the
  // same broadcast.
  reset(3);
  d.cores_0_issue = d.cores_1_issue = 1;
  d.cores_0_rs1 = d.cores_1_rs1 = 3;
  d.cores_0_warp = d.cores_1_warp = 6;
  d.cores_0_rs2 = 1;
  d.cores_1_rs2 = 2;
  tick();
  d.cores_0_issue = d.cores_1_issue = 0;
  int priority = d.accepted;
  if (priority == 2) {
    // Reissue with the count on the core that wins this reset condition.
    reset(3);
    d.cores_0_issue = d.cores_1_issue = 1;
    d.cores_0_rs2 = 2;
    d.cores_1_rs2 = 1;
    tick();
    d.cores_0_issue = d.cores_1_issue = 0;
  }
  require(d.accepted == priority, "consistent arbitration priority");
  tick();
  require(d.response == 3 && d.accepted == 3 - priority,
          "first response coincides with second request");
  tick();
  require(d.count == 1 && !d.response && d.cores_0_wb == 64 &&
              d.cores_1_wb == 64,
          "second waiter consumed unrelated response");
  tick();
  require(d.count == 1 && !d.cores_0_stall && !d.cores_1_stall,
          "count remains without waiters");
  puts("PASS one- and two-party groups on same ID, first broadcast released "
       "both, counter left at 1 without waiters");
  d.final();
}
