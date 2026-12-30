#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>
using reg_t = uint64_t;
using insn_bits_t = uint32_t;
struct insn_t {
  unsigned d, a, b;
  unsigned rd() const { return d; }
  unsigned rs1() const { return a; }
  unsigned rs2() const { return b; }
  unsigned bits() const { return d << 7 | a << 15 | b << 20; }
};
struct processor_t;
using insn_func_t = reg_t (*)(processor_t *, insn_t, reg_t);
struct insn_desc_t {
  unsigned m, k;
  insn_func_t f[8];
};
struct arg_t {
  virtual std::string to_string(insn_t) const = 0;
};
struct disasm_insn_t {
  disasm_insn_t(const char *, unsigned, unsigned,
                std::initializer_list<const arg_t *>) {}
};
struct extension_t {
  virtual const char *name() const = 0;
  virtual std::vector<insn_desc_t> get_instructions(const processor_t &) = 0;
  virtual std::vector<disasm_insn_t *> get_disasms(const processor_t *) = 0;
  virtual void reset(processor_t &) = 0;
};
#define REGISTER_EXTENSION(...)
