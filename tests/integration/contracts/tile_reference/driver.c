#include "htif.h"
#include "saturn_opu.h"
OPU_KERNEL(opu_tile_loop_gemm);
#define BUF 16000
static int8_t A[BUF] __attribute__((aligned(64))),
    B[BUF] __attribute__((aligned(64)));
static int32_t Bias[128] __attribute__((aligned(64))),
    C[BUF] __attribute__((aligned(64)));
static int run(int m, int n, int k, int use) {
  for (int i = 0; i < m * k; ++i)
    A[i] = (int8_t)(i * 23 - 81);
  for (int i = 0; i < n * k; ++i)
    B[i] = (int8_t)(-i * 3 + 91);
  for (int i = 0; i < n; ++i)
    Bias[i] =
        i % 3 == 0 ? 2147483647 : (i % 3 == 1 ? -2147483647 : i + i * 200);
  for (int i = 0; i < BUF; ++i)
    C[i] = 0x13579ace;
  asm volatile("fence rw,rw" ::: "memory");
  opu_tile_loop_gemm(C, A, B, use ? Bias : 0, m, n, k);
  asm volatile("fence rw,rw" ::: "memory");
  int bad = 0, guard = 0;
  unsigned long h = 0xcbf29ce484222325ull;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      uint32_t acc = use ? (uint32_t)Bias[j] : 0;
      for (int q = 0; q < k; ++q)
        acc += (uint32_t)((int)A[q * m + i] * (int)B[q * n + j]);
      bad += (acc != (uint32_t)C[i * n + j]);
      for (int s = 0; s < 32; s += 8)
        h = (h ^ (((uint32_t)C[i * n + j] >> s) & 255)) * 0x100000001b3ull;
    }
  for (int i = m * n; i < BUF; ++i)
    guard += C[i] != 0x13579ace;
  htif_puts("RESULT ");
  htif_putd(m);
  htif_putc(' ');
  htif_putd(n);
  htif_putc(' ');
  htif_putd(k);
  htif_putc(' ');
  htif_putd(use);
  htif_putc(' ');
  htif_putd(bad);
  htif_putc(' ');
  htif_putd(guard);
  htif_putc(' ');
  htif_puthex(h);
  htif_putc('\n');
  return bad + guard;
}
int main(long hart) {
  console_init();
  int bad = 0;
  bad += run(64, 64, 1, 0);
  bad += run(64, 64, 17, 1);
  bad += run(35, 63, 33, 1);
  bad += run(65, 65, 5, 0);
  bad += run(96, 80, 19, 1);
  htif_exit(bad != 0);
}
