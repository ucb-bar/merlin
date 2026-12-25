/* EE290SimConfig host interface from atlas-npu@0079c054, baremetal/assembler.py.
 * case.h comes from the trusted grader. All offsets and sizes count 32-bit words. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct span { unsigned offset, words, source; };
struct image {
    const volatile unsigned *length;
    const uint32_t *program, *initial, *live, *expected;
    const struct span *refresh;
    unsigned spans, words, offset;
};
#include "case.h"

static volatile uint32_t *const imem = (volatile uint32_t *)0x20000;
static volatile uint32_t *const status = (volatile uint32_t *)0x40008;
static volatile uint32_t *const run = (volatile uint32_t *)0x40018;
/* The frame is shared DRAM. The fences in checkpoint order CPU copies and device DMA. */
static uint32_t *const frame = (uint32_t *)FRAME_START;
static uint32_t output[OUTPUT_WORDS] __attribute__((aligned(64)));
static unsigned mismatches;

static uint64_t checkpoint(void) {
    uint64_t value;
    asm volatile ("fence iorw, iorw\nrdcycle %0" : "=r"(value) :: "memory");
    return value;
}

#ifdef ATTENTION
#include "attention.h"
#endif

static void refresh_inputs(const struct image *job, int poison) {
    for (unsigned i = 0; i < job->spans; ++i) {
        const struct span *s = job->refresh + i;
        const uint32_t *src = poison ? job->initial + s->offset : job->live + s->source;
        memcpy(frame + s->offset, src, s->words * sizeof(*frame));
    }
}

static uint64_t call(const struct image *job) {
    unsigned words = *job->length;
    uint64_t begin = checkpoint();
    *run = 0;
    refresh_inputs(job, 0);
    uint64_t staged = checkpoint();
    for (unsigned i = 0; i < words; ++i) imem[i] = job->program[i];
    uint64_t ready = checkpoint();
    *run = 1;
    asm volatile ("fence iorw, iorw" ::: "memory");
    uint32_t stopped;
    do {
        stopped = *status;
    } while (!(stopped & 1) || !(stopped & 6));
    uint64_t halt = checkpoint();
    /* Status bits 2:1 distinguish an illegal instruction from ECALL/EBREAK. */
    if (stopped != 5 && stopped != 7) return 0;
#ifdef ATTENTION
    if (job == &first) unpack(frame + job->offset);
    else
#endif
        memcpy(output, frame + job->offset, sizeof(output));
    uint64_t end = checkpoint();

    for (unsigned i = 0; i < job->words; ++i) mismatches += frame[i] != job->expected[i];
#ifdef ATTENTION
    if (job == &second)
#endif
        for (unsigned i = 0; i < OUTPUT_WORDS; ++i) mismatches += output[i] != job->expected[job->offset + i];
    for (unsigned i = 0; i < words; ++i) mismatches += imem[i] != job->program[i];
    printf("atlas-call stage=%lu upload=%lu launch_wait=%lu readback=%lu\n",
           staged - begin, ready - staged, halt - ready, end - halt);
#ifdef ATTENTION
    return end - begin;
#else
    return CALLS == 1 ? halt - ready : end - begin;
#endif
}

static uint64_t setup(const struct image *job) {
    uint64_t start = checkpoint();
    *run = 0;
    memcpy(frame, job->initial, job->words * sizeof(*frame));
    return checkpoint() - start;
}

int main(void) {
    uint64_t init = setup(&first);
    uint64_t elapsed = call(&first);
    if (!elapsed) return 1;
#ifdef ATTENTION
    init += setup(&second);
    uint64_t begin = checkpoint();
    forward_head(scores, probabilities, scratch);
    uint64_t computed = checkpoint();
    if (!pack()) return 1;
    uint64_t packed = checkpoint();
    uint64_t last = call(&second);
    if (!last) return 1;
    printf("atlas-host forward=%lu pack=%lu\n", computed - begin, packed - computed);
    elapsed += packed - begin + last;
#else
    if (CALLS == 2) {
        /* Re-poison live inputs and outputs outside the measured interval. */
        refresh_inputs(&first, 1);
        memcpy(frame + first.offset, first.initial + first.offset, sizeof(output));
        elapsed = call(&first);
        if (!elapsed) return 1;
    }
#endif
    printf("atlas-setup cycles=%lu\n", init);
    printf("merlin-oot-run cycles=%lu mismatches=%u\n", elapsed, mismatches);
    return mismatches != 0;
}
