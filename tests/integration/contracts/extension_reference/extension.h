// Byte-addressed memory adapter for invoking pinned extension callbacks
// directly. No CPU execution, address translation or performance model.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>
using reg_t = uint64_t;
struct insn_t {
  int rs1() { return 1; }
  int rs2() { return 2; }
  int rd() { return 0; }
};
struct rocc_insn_t {
  unsigned funct;
  bool xs1, xs2, xd;
};
struct rocc_insn_union_t {
  insn_t i;
  rocc_insn_t r;
};
struct insn_desc_t {};
struct disasm_insn_t {};
struct processor_t;
struct extension_t {
  virtual void reset(processor_t &) {}
  virtual const char *name() const = 0;
  virtual std::vector<insn_desc_t> get_instructions(const processor_t &p) = 0;
  virtual std::vector<disasm_insn_t *> get_disasms(const processor_t *p) = 0;
};
struct state_t {
  struct {
    reg_t operator[](int) { return 0; }
    void write(int, reg_t) {}
  } XPR;
  std::map<unsigned, std::pair<reg_t, reg_t>> log_reg_write;
};
struct processor_t {
  std::map<reg_t, uint8_t> mem;
  std::map<reg_t, int> rd;
  unsigned written;
  processor_t *get_mmu() { return this; }
  template <typename T> T load(reg_t a) {
    rd[a >> 24]++;
    return mem[a];
  }
  template <typename T> void store(reg_t a, T v) {
    written++;
    mem[a] = v;
  }
  bool get_log_commits_enabled() { return false; }
  state_t *get_state() { return nullptr; }
  extension_t *get_extension(const char *) { return nullptr; }
};
#define REGISTER_EXTENSION(...)
#define push_custom_insn(...)
#define illegal_instruction(...) throw std::logic_error("illegal command")
