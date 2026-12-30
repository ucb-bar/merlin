#pragma once
#include <bitset>
#include <cassert>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <variant>
#include <vector>
#define VX_CFG_NUM_THREADS 4
#define VX_CFG_NUM_WARPS 4
#define VX_CFG_NUM_CLUSTERS 1
#define VX_CFG_NUM_CORES 1
#define VX_CFG_SOCKET_SIZE 1
#define VX_CFG_NUM_SFU_BLOCKS 1
#define VX_CFG_TCU_UMMA_ENABLED 0
#define VX_CFG_XLEN 32
#define VX_CFG_FLEN 32
#define VX_CFG_EXT_ZFHMIN_ENABLED 0
#define VX_CFG_DCACHE_LINE_SIZE 64
#define VX_CFG_LMEM_ENABLED 1
#define VX_CFG_LMEM_SIZE 16384
#define VX_CFG_LSU_STACK_INTERLEAVE_ENABLE
#define VX_MEM_STACK_LOG2_SIZE 14
#define VX_MEM_STACK_BASE_ADDR 0xdff80000u
#define VX_MEM_LMEM_BASE_ADDR 0xdff80000u
#define VX_MEM_OM_BASE_ADDR 0xe0000000u
#define VX_MEM_PAGE_TABLE_BASE_ADDR 0xf0000000u
#define VX_VM_PT_SIZE_LIMIT (1 << 23)
#define VX_MEM_IO_BASE_ADDR 0x40u
#define VX_MEM_IO_END_ADDR 0x10000u
#define NUM_SOCKETS 1
#define __unused(x) (void)(x)
#define DP(...)
using Word = uint32_t;
using WordI = int32_t;
using WarpMask = std::bitset<64>;
constexpr bool ispow2(uint64_t n) { return n && !(n & (n - 1)); }
#include "imports.inc"
enum class AmoType { AMOCAS };
struct IntrAmoArgs {
  uint32_t width;
};
struct pair_state_t {
  std::vector<uint64_t> cmp;
};
enum class FUType { LSU };
enum class RegType { Integer, Float };
static int32_t sext(uint32_t imm, uint32_t bits) {
  return int32_t(imm << (32 - bits)) >> (32 - bits);
}
struct Instruction {
  std::variant<IntrLsuArgs, IntrAmoArgs> args;
  LsuType tag;
  void set_op_type(LsuType t) { tag = t; }
  void set_fu_type(FUType) {}
  void set_args(IntrLsuArgs a) { args = a; }
  void set_src_reg(int, int, RegType) {}
  void set_dest_reg(int, RegType) {}
  const auto &get_args() const { return args; }
};
struct Decoder {
  bool illegal(int, bool) { return false; }
  bool decode(uint32_t code, Instruction *instr) {
    int uuid = 0;
    bool is_rvc = false;
#include "decode.inc"
    switch (op) {
#include "int_mem.inc"
    default:
      return false;
    }
    return true;
  }
};
struct instr_trace_t {
  std::bitset<4> tmask{};
  reg_data_t src_data[3][4]{};
  std::variant<LsuType, AmoType> op_type{};
  Instruction *instr_ptr = nullptr;
};
struct LsuUnit {
  struct State {
    std::vector<mem_addr_size_t> addr_list;
    pair_state_t *head_pair = nullptr;
    unsigned remain_addrs = 0;
  };
  std::vector<State> states_ = std::vector<State>(1);
  bool is_pair_amo(instr_trace_t *) { return false; }
  pair_state_t *claim_pair(uint32_t, instr_trace_t *) { abort(); }
  void compute_addrs(uint32_t, instr_trace_t *);
};
#include "lsu.inc"
struct BarrierUnit {
  BarrierUnit *scheduler_ = this;
  BarrierUnit *core_ = this;
  int id() { return 0; }
  WarpMask active_warps() { return 3; }
  uint32_t released = 0;
  void release(uint32_t wid, uint32_t) { released |= 1u << wid; }
  void gbar_send(uint32_t, uint32_t, uint32_t) { abort(); }
  std::vector<warp_barrier_t> barriers_ = std::vector<warp_barrier_t>(32);
  void gbar_complete(uint32_t, uint32_t, uint32_t);
  void arrive(uint32_t, uint32_t, uint32_t, bool);
};
#include "barrier.inc"
static uint32_t load_response(uint32_t data, uint32_t width, uint32_t offset) {
  uint32_t data_width = (1u << (width & 3)) * 8;
  uint64_t read_data = (data >> (offset * 8)) & ((1ull << data_width) - 1);
  bool half_float = false, dst_float = false;
  struct {
    IntrLsuArgs lsu_args;
  } entry{};
  entry.lsu_args.width = width;
#include "load.inc"
  return uint32_t(formatted);
}
