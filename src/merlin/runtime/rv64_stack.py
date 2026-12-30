"""Stack contract of the built-in riscv-tests startup (STKSHIFT = 17)."""

from pathlib import Path

STACK_BYTES = 1 << 17

# TLS shares this reservation. Static frames cannot prove safety for a call
# chain or a dynamic alloca. Check the word immediately above TLS at return.
GUARD = """
extern char _tdata_begin[] __attribute__((weak)), _tbss_end[] __attribute__((weak));
static inline volatile uint64_t *stack_guard(void) {
  static uint64_t unused;
  uintptr_t base;
  __asm__ volatile("mv %0, tp" : "=r"(base));
  return _tbss_end ? (volatile uint64_t *)((base + (_tbss_end - _tdata_begin) + 7) & -8) : &unused;
}
"""
INITIALIZE = "  *stack_guard() = 0x5a5a5a5a5a5a5a5a;\n"
CHECK = "  if (*stack_guard() != 0x5a5a5a5a5a5a5a5a) return {overrun};\n"


def fields(overrun: int) -> dict[str, str]:
    return dict(stack_guard=GUARD, initialize_stack=INITIALIZE, check_stack=CHECK.format(overrun=overrun))


def check_frames(report: Path, entries: set[str]) -> None:
    """Check llc's post-allocation sizes for the entry points the caller may invoke.

    The static part of any single frame must fit even before callers, dynamic
    allocations and TLS. Unused definitions in an object are irrelevant.
    """
    for line in report.read_text().splitlines():
        location, size, _kind = line.rsplit("\t", 2)
        symbol = location.rsplit(":", 1)[-1]
        if symbol in entries and int(size) >= STACK_BYTES:
            raise ValueError(
                f"{symbol}: compiled stack frame needs at least {size} bytes. "
                f"The startup reserves {STACK_BYTES} bytes including TLS and callers. "
                "Use bounded local tiles or caller-owned scratch storage."
            )
