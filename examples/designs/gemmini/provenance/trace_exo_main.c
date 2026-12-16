#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

extern void gemm_init_mem(void);
extern void gemm_acc_init_mem(void);

typedef struct { void *unused; } gemmini_lib_Context;

#ifdef EXO_TRACE_CONV
extern void conv_3(gemmini_lib_Context *, int8_t *, const int32_t *, const int8_t *, const int8_t *, bool,
                   const float *);
static int8_t input[4 * 58 * 58 * 64], weights[3 * 3 * 64 * 64], output[4 * 56 * 56 * 64];
static int32_t bias[64];
static const float scale = 1.0f;

int main(void) {
    gemm_init_mem();
    gemm_acc_init_mem();
    for (int i = 0; i < (int) sizeof(input); ++i)
        input[i] = i / (58 * 64) + i / 64 % 58 + 3 * (i % 64);
    for (int i = 0; i < (int) sizeof(weights); ++i)
        weights[i] = i / (9 * 64) + 3 * (i / 64 % 3) + i % 64;
    for (int i = 0; i < 64; ++i)
        bias[i] = -i;
    conv_3(NULL, output, bias, input, weights, false, &scale);
    asm volatile ("fence");
    exit(0);
}
#else
extern void matmul_512x512x512(gemmini_lib_Context *, const float *, bool, const int8_t *, const int8_t *, int8_t *);
static int8_t lhs[512 * 512], rhs[512 * 512], output[512 * 512];
static const float scale = 2.0f;

int main(void) {
    gemm_init_mem();
    gemm_acc_init_mem();
    for (int i = 0; i < 512 * 512; ++i) {
        lhs[i] = i / 512 + 2 * (i % 512);
        rhs[i] = i / 512 + 3 * (i % 512);
    }
    matmul_512x512x512(NULL, &scale, false, lhs, rhs, output);
    asm volatile ("fence");
    exit(0);
}
#endif
