// Wire the isolated pinned Verilator combinational paths to the matching SimX
// instruction callbacks. No memory allocator or scheduler is inferred here.
#include "Vtb.h"
#include "glue.h"
#include <sys/resource.h>
using namespace std;
static void check(bool ok) {
  if (!ok) {
    cerr << "SimX/RTL mismatch" << endl;
    abort();
  }
}
int main() {
  const struct rlimit no_core = {0, 0};
  check(setrlimit(RLIMIT_CORE, &no_core) == 0);
  Vtb hw;
  Decoder decoder;
  LsuUnit lsu;
  BarrierUnit sim;
  string type;
  while (cin >> type) {
    if (type == "memory") {
      uint32_t instr, mask, data[4];
      cin >> instr >> mask;
      hw.instr = instr;
      hw.eval();
      Instruction op;
      bool legal = decoder.decode(instr, &op);
      check(legal == bool(hw.legal));
      instr_trace_t tr{};
      tr.tmask = mask;
      for (unsigned i = 0; i < 4; ++i) {
        uint32_t x1, x2;
        cin >> x1 >> x2 >> data[i];
        tr.src_data[0][i].u = x1;
        tr.src_data[1][i].u = x2;
      }
      if (!legal) {
        cout << "illegal" << endl;
        continue;
      }
      tr.op_type = op.tag;
      tr.instr_ptr = &op;
      lsu.compute_addrs(0, &tr);
      auto &emitted = lsu.states_[0].addr_list;
      bool store = op.tag == LsuType::STORE;
      unsigned width = get<IntrLsuArgs>(op.get_args()).width;
      cout << (store ? "write" : "read");
      for (unsigned t = 0; t < 4; ++t) {
        if (!(mask & (1 << t))) {
          check(t >= emitted.size() || emitted[t].size == 0);
          continue;
        }
        auto a = emitted.at(t);
        hw.base = tr.src_data[0][t].u;
        hw.input_word = data[t];
        hw.store_word = tr.src_data[1][t].u;
        hw.eval();
        check(hw.addr == a.addr && a.tid == t && a.size == (1u << (width & 3)));
        auto kind = get_addr_type(a.addr);
        check((kind == AddrType::Shared) == bool(hw.is_local));
        check((kind == AddrType::IO) == bool(hw.is_io));
        unsigned shift = a.addr & 3;
        uint32_t field = (1ull << (8 * a.size)) - 1;
        uint32_t enable = ((1u << a.size) - 1) << shift;
        uint32_t value;
        if (store) {
          check(enable == hw.store_mask);
          value = (hw.store_bus >> (shift * 8)) & field;
          check(value == (a.data & field));
        } else {
          value = hw.load_word;
          check(value == load_response(data[t], width, shift));
        }
        cout << " " << t << " " << hw.lin << " " << a.addr << " "
          << (hw.is_local ? "shared" : hw.is_io ? "io" : "global")
          << " " << unsigned(a.size) << " " << enable << " " << value;
      }
      cout << endl;
    } else {
      check(type == "bar");
      unsigned raw, count, wid, ready;
      cin >> raw >> count >> wid >> ready;
      hw.pending_alm_empty = ready & 1;
      hw.sched_empty = (ready >> 1) & 1;
      hw.store_empty = (ready >> 2) & 1;
      hw.mmu_empty = (ready >> 3) & 3;
      hw.req_wid = wid;
      hw.rs1_data = raw;
      hw.rs2_data = count;
      hw.is_arrive = 0;
      hw.is_sync = 1;
      hw.event_done = 0;
      hw.eval();
      auto index = bar_decode_id(raw, 8);
      if (index != hw.bar_index) {
        cout << "noncanonical " << unsigned(hw.bar_index) << " " << index << endl;
        continue;
      }
      auto &s = sim.barriers_.at(index);
      hw.current_mask = s.wait_mask.to_ulong();
      hw.current_count = s.count;
      hw.current_events = s.events;
      hw.current_arrived = s.arrived;
      hw.current_phase = s.phase;
      hw.eval();
      sim.released = 0;
      if (!hw.issue_blocked)
        sim.arrive(index, count, wid, true);
      check(hw.next_m == s.wait_mask.to_ulong() && hw.next_c == s.count &&
        hw.next_e == s.events && hw.next_p == s.phase &&
        hw.next_a == s.arrived && hw.release_bits == sim.released);
      cout << "bar " << index << " " << unsigned(hw.issue_blocked) << " "
        << s.count << " " << s.phase << " " << s.wait_mask.to_ulong()
        << " " << sim.released << endl;
      hw.clk = 1;
      hw.eval();
      hw.clk = 0;
      hw.eval();
    }
  }
}
