// Check every word returned by the archived five-buffer ABI before adding it.
#include <stdint.h>
#include <stdio.h>
extern void forward(const void *, const void *, const void *, void *, void *);
static uint8_t a[2][576] __attribute__((aligned(128)));
static uint8_t b[576] __attribute__((aligned(128)));
static uint16_t dst[512] __attribute__((aligned(128)));
extern uint8_t A16[], A32[], B16[], B32[];
extern uint16_t Y16[], Y32[], RED16[], RED32[], target[];
static uint16_t add(uint16_t x, uint16_t y) {
  union {
    uint32_t bits;
    float value;
  } a = {.bits = (uint32_t)x << 16}, b = {.bits = (uint32_t)y << 16}, z;
  z.value = a.value + b.value;
  return (uint16_t)((z.bits + 0x7fff + ((z.bits >> 16) & 1)) >> 16);
}
static int test(int step, const uint8_t *lhs, const uint8_t *rhs,
                const uint16_t *oracle, const uint16_t *sum) {
  uint16_t value[512] = {0};
  unsigned mismatch = 0, add_err = 0, projection = 0;
  const int calls = 2048 / step;
  for (int i = 0; i < calls; ++i) {
    for (int j = 0; j < 528; ++j) {
      a[0][j] = lhs[i * 1056 + j];
      a[1][j] = lhs[i * 1056 + 528 + j];
      b[j] = rhs[i * 528 + j];
    }
    for (int j = 0; j < 512; ++j)
      dst[j] = ~oracle[512 * i + j];
    __asm__ volatile("fence" ::: "memory");
    forward(a[0], a[1], b, dst, dst + 256);
    __asm__ volatile("fence" ::: "memory");
    for (int j = 0; j < 512; ++j) {
      if (dst[j] != oracle[512 * i + j]) {
        if (mismatch == 0)
          printf("partial mismatch at %d %d got=%x ref=%x\n", i, j, dst[j],
                 oracle[512 * i + j]);
        ++mismatch;
      }
      value[j] = add(value[j], dst[j]);
    }
  }
  for (int j = 0; j < 512; ++j) {
    add_err += value[j] != sum[j];
    if (value[j] != target[j]) {
      if (!projection)
        printf("first drift row=%d col=%d got=%x gold=%x\n", j / 16,
               2032 + j % 16, value[j], target[j]);
      projection++;
    }
  }
  printf("step=%d forward_calls=%d partial_words=%d partial_wrong=%d "
         "host_sum_wrong=%d reduction_wrong=%d\n",
         step, calls, 512 * calls, mismatch, add_err, projection);
  return mismatch || add_err || ((projection > 0) != (step == 32));
}
int main(void) {
  if (test(32, A32, B32, Y32, RED32))
    return 1;
  return test(16, A16, B16, Y16, RED16);
}
