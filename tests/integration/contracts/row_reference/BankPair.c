// Bare-metal scalar products in two 16x16 hardware-loop tiles.
// Force A and B into the first scratchpad partition. Read both accumulator
// partitions after each launch, including the one not selected for readout.
#include <stdint.h>
#include <stdio.h>

#define ROCC(f, a, b)                                                          \
  __asm__ volatile(".insn r 0x7b, 3, " #f ", x0, %0, %1" ::"r"((uint64_t)(a)), \
                   "r"((uint64_t)(b))                                          \
                   : "memory")
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")
#define BUFFER __attribute__((aligned(64)))
static int8_t a[256] BUFFER = {5}, b[256] BUFFER = {7},
                     resident_a[256] BUFFER = {2}, resident_b[256] BUFFER = {3};
static int32_t seed[256] BUFFER = {11}, resident_d[256] BUFFER = {13},
                         alternate[256] BUFFER = {17};
static int32_t seed2[256] BUFFER = {23};
static volatile int32_t first[256] BUFFER = {99}, next[256] BUFFER = {98};
static volatile int32_t bank0[256] BUFFER = {97}, bank1[256] BUFFER = {96},
                                   final0[256] BUFFER = {95},
                                   final1[256] BUFFER = {94};

static inline void launch(uint64_t lhs, uint64_t bias, uint64_t out, int mask) {
  ROCC(9, 0x000f000f000fULL, 0x000100010001ULL);
  ROCC(10, lhs, b);
  ROCC(11, bias, out);
  ROCC(12, 16, 16);
  ROCC(13, 16, 16);
  ROCC(8, (1ULL << 18) | (1ULL << 16) | 3, mask);
  FENCE();
}

__attribute__((noinline, noipa)) void forward(void) {
  uint64_t one = 0x3f800000ULL << 32;
  uint64_t l = one | (16ULL << 16) | 1;
  uint64_t tile = (1ULL << 48) | (1ULL << 32);
  ROCC(7, 0, 0);
  FENCE();
  ROCC(0, 65540, 1ULL << 48);
  ROCC(0, l, 16);
  ROCC(0, l | 8, 16);
  ROCC(0, l | 16, 64);
  ROCC(0, 2, one | 64);
  ROCC(2, resident_a, tile | 0);
  ROCC(1, resident_b, tile | 8176);
  ROCC(14, resident_d, tile | 0x80000000);
  ROCC(14, alternate, tile | 0x80000200);
  FENCE();
  launch(NULL_A ? 0 : (uint64_t)a, (uint64_t)seed, (uint64_t)first, SKIP);
  ROCC(3, bank0, tile | 0xA0000000);
  ROCC(3, bank1, tile | 0xA0000200);
  FENCE();
  launch((uint64_t)a, (uint64_t)seed2, (uint64_t)next, 0);
  ROCC(3, final0, tile | 0xA0000000);
  ROCC(3, final1, tile | 0xA0000200);
  FENCE();
}
int main() {
  forward();
  printf("slots %d %d %d %d %d %d\n", first[0], bank0[0], bank1[0], next[0],
         final0[0], final1[0]);
  return 0;
}
