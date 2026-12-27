/* EE290SimConfig host interface from atlas-npu@0079c054, baremetal/assembler.py.
 * case.h comes from the trusted grader. All offsets and sizes count 32-bit words. */
#include <stdint.h>
#include <stdio.h>
#include "case.h"

static volatile uint32_t *const imem = (volatile uint32_t *)0x20000;
static volatile uint32_t *const status = (volatile uint32_t *)0x40008;
static volatile uint32_t *const run = (volatile uint32_t *)0x40018;
static volatile uint32_t *const frame = (volatile uint32_t *)FRAME_START;
static volatile uint32_t output[OUTPUT_WORDS];

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static uint64_t checkpoint(void) {
    uint64_t value;
    asm volatile ("fence iorw, iorw\nrdcycle %0" : "=r"(value) :: "memory");
    return value;
}

static void write_words(volatile uint32_t *dest, const uint32_t *src, unsigned count) {
    for (unsigned i = 0; i < count; ++i) dest[i] = src[i];
}

int main(void) {
    unsigned mismatches = 0;
    uint64_t start = checkpoint();
    *run = 0;
    write_words(frame, initial, COUNT(initial));
    uint64_t setup = checkpoint() - start;
    uint64_t elapsed = 0;
    for (unsigned pass = 0; pass < CALLS; ++pass) {
        /* Re-poison live inputs and outputs outside the measured interval. */
        if (pass) {
            for (unsigned i = 0; i < COUNT(refresh); ++i)
                write_words(frame + refresh[i].offset, initial + refresh[i].offset, refresh[i].words);
            for (unsigned i = 0; i < COUNT(images); ++i)
                write_words(frame + images[i].offset, initial + images[i].offset, images[i].size);
        }
        uint64_t stage = 0, upload = 0, wait = 0, readback = 0;
        unsigned result = 0;
        uint64_t begin = checkpoint(), end = begin;
        for (unsigned i = 0; i < COUNT(images); ++i) {
            *run = 0;
            for (unsigned j = images[i].first; j < images[i].limit; ++j)
                write_words(frame + refresh[j].offset, live + refresh[j].source, refresh[j].words);
            uint64_t staged = checkpoint();
            write_words(imem, images[i].code, program_words[i]);
            uint64_t ready = checkpoint();
            *run = 1;
            asm volatile ("fence iorw, iorw" ::: "memory");
            uint32_t stopped;
            do {
                stopped = *status;
            } while (!(stopped & 1) || !(stopped & 6));
            uint64_t halt = checkpoint();
            /* Status bits 2:1 distinguish an illegal instruction from ECALL/EBREAK. */
            if (stopped != 5 && stopped != 7) return 1;
            for (unsigned j = 0; j < images[i].size; ++j)
                output[result++] = frame[images[i].offset + j];
            stage += staged - end;
            upload += ready - staged;
            wait += halt - ready;
            end = checkpoint();
            readback += end - halt;
        }

        for (unsigned i = 0; i < COUNT(expected); ++i) mismatches += frame[i] != expected[i];
        for (unsigned i = 0; i < OUTPUT_WORDS; ++i) mismatches += output[i] != golden[i];
        unsigned last = COUNT(images) - 1;
        for (unsigned i = 0; i < program_words[last]; ++i) mismatches += imem[i] != images[last].code[i];
        printf("atlas-call stage=%lu upload=%lu launch_wait=%lu readback=%lu\n", stage, upload, wait, readback);
        elapsed = CALLS == 1 ? wait : end - begin;
    }
    printf("atlas-setup cycles=%lu\n", setup);
    printf("merlin-oot-run cycles=%lu mismatches=%u\n", elapsed, mismatches);
    return mismatches != 0;
}
