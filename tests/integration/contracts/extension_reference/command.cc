// Test driver for the two pinned releases of the functional extension
// interface.
#include "gemmini.cc"
#include <iostream>

#ifdef BLOCK_SCALED
// Link only the functional implementation. Performance hooks are deliberately
// inert.
namespace gperf {
class model_t {};
} // namespace gperf
gemmini_perf_t::gemmini_perf_t() = default;
gemmini_perf_t::~gemmini_perf_t() = default;
void gemmini_perf_t::reset() {}
bool gemmini_perf_t::on_cmd(processor_t *, unsigned, uint64_t, uint64_t) {
  return false;
}
void gemmini_perf_t::on_register(const processor_t &,
                                 std::vector<insn_desc_t> &) {}
void gemmini_perf_t::attach(processor_t *) {}
static gemmini_t<int8_types> device;
#else
static gemmini_t device;
#endif
static processor_t host;

int main() {
  device.set_processor(&host);
  device.reset();
  uint64_t code, a, b;
  while (std::cin >> std::hex >> code >> a >> b) {
    // Test-only memory operations outside the hardware function selector.
    if (code == 0x100) {
      host.mem[a] = b;
      continue;
    }
    if (code == 0x101) {
      std::cout << "bytes ";
      for (size_t i = 0; i < b; i++)
        printf("%02x", unsigned(host.mem[a + i]));
      std::cout << std::endl;
      continue;
    }
    if (code > 127)
      return 3;
    host.rd.clear();
    host.written = 0;
    device.custom3({unsigned(code), true, true, false}, a, b);
    int total = 0;
    for (auto const &v : host.rd)
      total += v.second;
    std::cout << "request " << std::dec << code << " " << total << " "
              << host.written << std::endl;
  }
}
