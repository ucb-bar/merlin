// EE290SimConfig's bare-metal DMA loopback protocol. Check every instruction,
// operand, output, padding word and guard, including after successful halt.
#include <stdint.h>
#include <stdio.h>

extern const uint32_t program[], initial[], expected[], alternate[];
static volatile uint32_t *const imem = (volatile uint32_t *)0x20000UL;
static volatile uint32_t *const csr = (volatile uint32_t *)0x40000UL;
static volatile uint32_t *const data = (volatile uint32_t *)BASE;

static inline void fence(void) {
  __asm__ volatile("fence iorw, iorw" ::: "memory");
}

static inline uint64_t cycles(void) {
  uint64_t t;
  __asm__ volatile("rdcycle %0" : "=r"(t) :: "memory");
  return t;
}

int main(void) {
  csr[6] = 0;
  csr[4] = 0;
  csr[5] = 0;
  fence();
  for (unsigned i = 0; i < FRAME; ++i) data[i] = initial[i];
  fence();
  for (unsigned i = 0; i < WORDS; ++i) imem[i] = program[i];
  fence();
  for (unsigned i = 0; i < WORDS; ++i) {
    if (imem[i] != program[i]) return 2;
  }

  uint64_t start = cycles();
  csr[6] = 1;
  fence();
  unsigned status, done, polls;
  for (polls = 0; polls < 3000; ++polls) {
    done = csr[4];
    status = csr[2];
    if ((status & 1) && done) break;
  }
  fence();
  uint64_t elapsed = cycles() - start;
  unsigned errors = 0, other = 0;
  for (unsigned i = 0; i < FRAME; ++i) {
    uint32_t value = data[i];
    errors += value != expected[i];
    other += value != alternate[i];
  }
  printf("status=%u done=%u polls=%u instructions=%u frame=%u errors=%u alternate=%u\n",
         status, done, polls, WORDS, FRAME, errors, other);
  int bad = status != 5 || done != 1 || polls == 3000 || errors != 0;
  printf("merlin-oot-run cycles=%lu mismatches=%ld\n", (unsigned long)elapsed, (long)bad);
  return bad;
}
