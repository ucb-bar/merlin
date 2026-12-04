.section .text.start,"ax",@progbits
.globl _start
_start:
    lla sp, stack_top
    li t0, 0x6000
    csrs mstatus, t0
    csrw fcsr, zero
    call main
    slli a0, a0, 1
    ori a0, a0, 1
    lla t0, tohost
    sd a0, (t0)
1:  j 1b

.section .tohost,"aw",@progbits
.balign 8
.globl tohost, fromhost
tohost:
    .dword 0
fromhost:
    .dword 0

.section .bss
.balign 16
.space 16384
stack_top:
