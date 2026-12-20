// Standalone AtlasCore replay for the placed grader. TileLink timing follows
// atlas-mlir@9aa17af235, test/rtl/CompiledProgramAtlasCoreDiagnosticTest.scala.
#include "VAtlasCore.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned Beat = 32;
constexpr uint64_t Frame = 0x90000000 - Beat;  // Include the leading guard.

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<uint8_t> readFile(const char *path) {
  std::ifstream file(path, std::ios::binary);
  require(file.good(), path);
  return {std::istreambuf_iterator<char>(file), {}};
}

struct Response {
  unsigned due, source, opcode;
  std::array<uint32_t, Beat / 4> data{};
};

class Core {
  VAtlasCore dut;

  void tick() {
    dut.clock = 1;
    dut.eval();
    dut.clock = 0;
    dut.eval();
    require(!Verilated::gotFinish(), "RTL terminated early");
  }

  // The host issues one 32-bit Get or PutFullData and consumes its reply.
  uint32_t host(bool csr, unsigned address, uint32_t value, bool read = false) {
    auto &valid = csr ? dut.io_csrTL_a_valid : dut.io_imemTL_a_valid;
    auto &ready = csr ? dut.io_csrTL_a_ready : dut.io_imemTL_a_ready;
    auto &reply = csr ? dut.io_csrTL_d_valid : dut.io_imemTL_d_valid;
    auto &opcode = csr ? dut.io_csrTL_d_bits_opcode : dut.io_imemTL_d_bits_opcode;
    if (csr) {
      dut.io_csrTL_a_bits_address = address;
      dut.io_csrTL_a_bits_opcode = read ? 4 : 0;
      dut.io_csrTL_a_bits_data = value;
    } else {
      dut.io_imemTL_a_bits_address = address;
      dut.io_imemTL_a_bits_opcode = 0;
      dut.io_imemTL_a_bits_data = value;
    }
    valid = 1;
    dut.eval();
    for (unsigned i = 0; !ready && i < 100; ++i)
      tick();
    require(ready, "host request timeout");
    tick();
    valid = 0;
    dut.eval();
    for (unsigned i = 0; !reply && i < 100; ++i)
      tick();
    require(reply && opcode == unsigned(read), "missing or invalid host response");
    uint32_t data = dut.io_csrTL_d_bits_data;
    tick();
    return data;
  }

  bool dmaBusy() const {
    return dut.io_dbg_dmaBusy_0 || dut.io_dbg_dmaBusy_1 || dut.io_dbg_dmaBusy_2 ||
           dut.io_dbg_dmaBusy_3 || dut.io_dbg_dmaBusy_4 || dut.io_dbg_dmaBusy_5 ||
           dut.io_dbg_dmaBusy_6 || dut.io_dbg_dmaBusy_7;
  }

public:
  Core() {
    dut.io_vmemTL_a_valid = dut.io_imemTL_a_valid = dut.io_csrTL_a_valid = 0;
    dut.io_vmemTL_d_ready = dut.io_imemTL_d_ready = dut.io_csrTL_d_ready = 1;
    dut.io_imemTL_a_bits_size = dut.io_csrTL_a_bits_size = 2;
    dut.io_imemTL_a_bits_mask = dut.io_csrTL_a_bits_mask = 15;
    dut.io_dmaTL_a_ready = 1;
    dut.io_dmaTL_d_valid = 0;
    dut.reset = 1;
    dut.clock = 0;
    dut.eval();
    for (int i = 0; i < 3; ++i)
      tick();
    dut.reset = 0;
    tick();
  }

  unsigned run(const std::vector<uint8_t> &code, std::vector<uint8_t> &memory) {
    require(!code.empty() && code.size() % 4 == 0 && code.size() <= 131072, "invalid IMEM image");
    for (unsigned i = 0; i < code.size(); i += 4) {
      uint32_t word;
      std::memcpy(&word, &code[i], 4);
      host(false, 0x20000 + i, word);
    }

    std::deque<Response> queue;
    unsigned beats = 0;
    bool running = false;
    host(true, 0x40018, 1);
    for (unsigned cycle = 0; cycle < 1500000; ++cycle) {
      // Accept requests four cycles out of seven. Reply in order after at least 3–6 cycles.
      dut.io_dmaTL_a_ready = cycle % 7 < 4;
      dut.io_dmaTL_d_valid = !queue.empty() && queue.front().due <= cycle;
      if (dut.io_dmaTL_d_valid) {
        const auto &r = queue.front();
        dut.io_dmaTL_d_bits_opcode = r.opcode;
        dut.io_dmaTL_d_bits_size = 5;
        dut.io_dmaTL_d_bits_source = r.source;
        std::memcpy(dut.io_dmaTL_d_bits_data.data(), r.data.data(), Beat);
      }
      dut.eval();
      bool accepted = dut.io_dmaTL_d_valid && dut.io_dmaTL_d_ready;
      if (dut.io_dmaTL_a_valid && dut.io_dmaTL_a_ready) {
        unsigned op = dut.io_dmaTL_a_bits_opcode;
        uint64_t offset = dut.io_dmaTL_a_bits_address - Frame;
        require((op == 0 || op == 4) && dut.io_dmaTL_a_bits_size == 5 &&
                    !dut.io_dmaTL_a_bits_corrupt && dut.io_dmaTL_a_bits_mask == UINT32_MAX,
                "invalid DMA request");
        require(offset % Beat == 0 && offset <= memory.size() - Beat, "DMA outside guarded frame");
        Response reply{cycle + 3 + beats++ % 4, dut.io_dmaTL_a_bits_source, unsigned(op == 4)};
        if (op == 4)
          std::memcpy(reply.data.data(), &memory[offset], Beat);
        else
          std::memcpy(&memory[offset], dut.io_dmaTL_a_bits_data.data(), Beat);
        queue.push_back(reply);
      }
      running |= !dut.io_halted;
      tick();
      if (accepted)
        queue.pop_front();
      if (running && dut.io_halted && queue.empty() && !dmaBusy()) {
        dut.io_dmaTL_d_valid = 0;
        tick();  // Latch the halt reason in the status CSR.
        require((host(true, 0x40008, 0, true) & 7) == 5, "expected ECALL");
        return cycle + 1;
      }
    }
    throw std::runtime_error("AtlasCore failed to drain and halt");
  }
};
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "expected a program image");
  auto memory = readFile("initial.bin");
  auto expected = readFile("expected.bin");
  require(memory.size() >= 2 * Beat && memory.size() == expected.size(), "invalid DRAM frame");
  unsigned cycles = Core().run(readFile(argv[1]), memory);
  size_t errors = 0;
  for (size_t i = 0; i < memory.size(); ++i)
    errors += memory[i] != expected[i];
  std::cout << "merlin-oot-run cycles=" << cycles << " mismatches=" << errors << '\n';
  return errors != 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
