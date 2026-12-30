// Exercise the pinned model's complete execute() function using decoded fields.
// No Spike command line, generated instruction matches or silicon are involved.
#include "opu_ext.cc"

extern "C" void decoded(uint32_t *out, const int8_t *a, const int8_t *b,
                        const uint32_t *seed, unsigned k, bool rows) {
  constexpr unsigned tile = 1;
  opu_t unit;
  processor_t p{};
  p.ext = &unit;
  auto &v = p.VU;
  auto run = [&](Op op, unsigned rd, unsigned rs1, unsigned rs2) {
    auto next = execute(&p, insn_t{rd, rs1, rs2}, 0x4000, op);
    assert(next == 0x4004);
  };
  for (unsigned j = 0; j < EDGE; ++j)
    v.elt<uint32_t>(8 + j / 16, j % 16) = seed[j];
  if (rows) {
    for (unsigned r = 0; r < EDGE; ++r) {
      p.state.XPR[7] = r;
      run(Op::mvin, tile, 7, 8);
    }
  } else {
    run(Op::bcast, tile, 7, 8);
  }

  v.vsew = 8;
  v.vflmul = 1;
  for (unsigned i = 0; i < k; ++i) {
    for (unsigned j = 0; j < EDGE; ++j) {
      v.elt<uint8_t>(5, j) = a[i * EDGE + j];
      v.elt<uint8_t>(4, j) = b[i * EDGE + j];
    }
    run(Op::macc, tile, 5, 4);
  }
  v.vsew = 32;
  v.vflmul = 4;
  for (unsigned r = 0; r < EDGE; ++r) {
    p.state.XPR[7] = r;
    for (unsigned d : {0u, 16u}) {
      run(Op::mvout, d, 7, tile);
      for (unsigned j = 0; j < EDGE; ++j)
        *out++ = v.elt<uint32_t>(d + j / 16, j % 16);
    }
  }
}

// Return a bottom-right sample, or -1 for a rejected issue. The template
// processor supplies only the fields and state consumed by execute().
extern "C" int gated(unsigned length, unsigned start, bool illegal_type,
                     bool enabled, unsigned width) {
  opu_t unit;
  processor_t p{};
  p.ext = &unit;
  auto &v = p.VU;
  for (unsigned j = 0; j < EDGE; ++j)
    v.elt<uint32_t>(8 + j / 16, j % 16) = 5;
  execute(&p, insn_t{1, 7, 8}, 0x4000, Op::bcast);
  v.vsew = 8;
  v.vflmul = 1;
  v.length.val = length;
  v.start.val = start;
  v.vill = illegal_type;
  p.state.vs = enabled;
  v.VLEN = width;
  for (unsigned j = 0; j < EDGE; ++j) {
    v.elt<uint8_t>(5, j) = 2;
    v.elt<uint8_t>(4, j) = 3;
  }
  try {
    execute(&p, insn_t{1, 5, 4}, 0x4000, Op::macc);
  } catch (const trap_illegal_instruction &) {
    return -1;
  }
  v.length.val = EDGE;
  v.vsew = 32;
  v.vflmul = 4;
  p.state.XPR[7] = EDGE - 1;
  execute(&p, insn_t{0, 7, 1}, 0x4000, Op::mvout);
  return v.elt<uint32_t>(3, 15);
}
