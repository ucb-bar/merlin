/* EE290SimConfig host interface from atlas-npu@0079c054, baremetal/assembler.py.
 * The grader supplies the checked device image and the ABI buffers in case.h. */
#include <stdint.h>
#include <stdio.h>
#include "case.h"

static void fence(void) {
    asm volatile ("fence iorw, iorw" ::: "memory");
}

static uint64_t host_cycles(void) {
    uint64_t value;
    asm volatile ("rdcycle %0" : "=r"(value) :: "memory");
    return value;
}

static void write_words(volatile uint32_t *dest, const uint32_t *src, unsigned count) {
    for (unsigned i = 0; i < count; ++i) dest[i] = src[i];
}

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

int main(void) {
    volatile uint32_t *const imem = (volatile uint32_t *)0x20000;
    volatile uint32_t *const status = (volatile uint32_t *)0x40008;
    volatile uint32_t *const run = (volatile uint32_t *)0x40018;
    volatile uint32_t *const output = (volatile uint32_t *)OUTPUT_START;
    *run = 0;
    fence();
    /* Initialize the ABI's padding too; both compilers get the same scratch and cache setup. */
    for (uintptr_t addr = A_START; addr < OUTPUT_START; addr += sizeof(uint32_t))
        *(volatile uint32_t *)addr = 0;
    write_words((volatile uint32_t *)A_START, a_words, COUNT(a_words));
    write_words((volatile uint32_t *)W_START, w_words, COUNT(w_words));
    write_words(output, initial, COUNT(initial));
    write_words(imem, program, COUNT(program));
    fence();
    for (unsigned i = 0; i < COUNT(program); ++i)
        if (imem[i] != program[i]) return 1;
    fence();
    uint64_t start = host_cycles();
    fence();
    *run = 1;
    fence();
    uint32_t stopped;
    do {
        stopped = *status;
    } while (!(stopped & 1) || !(stopped & 6));
    fence();
    uint64_t elapsed = host_cycles() - start;
    /* Status bits 2:1 distinguish an illegal instruction from ECALL/EBREAK. */
    if (stopped != 5 && stopped != 7) return 1;
    unsigned mismatches = 0;
    for (unsigned i = 0; i < COUNT(expected); ++i)
        mismatches += output[i] != expected[i];
    printf("merlin-oot-run cycles=%lu mismatches=%u\n", (unsigned long)elapsed, mismatches);
    return mismatches != 0;
}
