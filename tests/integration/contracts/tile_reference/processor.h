#pragma once
#include "extension.h"
constexpr int SSTATUS_VS = 1;
struct state_t {
  std::array<uint64_t, 32> XPR{};
  bool vs = true;
  state_t *sstatus = this;
  bool enabled(int) const { return vs; }
  void dirty(int) {}
};
struct csr_t {
  unsigned val;
  unsigned read() const { return val; }
};
struct processor_t {
  extension_t *ext;
  state_t state;
  bool active = true;
  struct vector_t {
    unsigned VLEN = 512, vsew = 32;
    float vflmul = 4;
    bool vill = false;
    csr_t length{64}, start{0};
    csr_t *vl = &length, *vstart = &start;
    std::array<std::array<uint32_t, 16>, 32> words{};
    template <typename T> T &elt(unsigned r, unsigned i, bool = false) {
      assert(r < 32 && i * sizeof(T) < 64);
      if constexpr (sizeof(T) == 4)
        return words[r][i];
      else
        return reinterpret_cast<uint8_t *>(words[r].data())[i];
    }
  } VU;
  state_t *get_state() { return &state; }
  bool any_vector_extensions() const { return active; }
  extension_t *get_extension(const char *) { return ext; }
};
