/* Supplement the built-in riscv-tests test.ld, ahead of that script on the link line. */
SECTIONS
{
  .rodata : { *(.rodata .rodata.* .gnu.linkonce.r.*) }
}
INSERT AFTER .text;

SECTIONS
{
  /* The riscv-tests CRT starts one hart with a 64-byte-aligned base at _end.
     Its 128 KiB allocation (STKSHIFT 17) contains both TLS and the stack. */
  .merlin_session_stack _end (NOLOAD) : { . = ALIGN(64); . += 128K; }
  .merlin_session (READONLY) : ALIGN(CONSTANT(MAXPAGESIZE)) { KEEP(*(.merlin_session_payload)) }
  ASSERT(_tbss_end - _tdata_begin < 128K, "riscv-tests TLS exceeds its stack reservation")
  ASSERT(SIZEOF(.merlin_session) > 0, "missing far session arguments")
  ASSERT(ADDR(.merlin_session) >= _end + SIZEOF(.merlin_session_stack), "session payload overlaps the CRT stack")
}
INSERT AFTER .tbss;
