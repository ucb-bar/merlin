/* RV64, one hart. Relocate control before the first guest overwrites _start. */
.option norelax
.section .boot,"ax"
.globl _start
_start:
  csrr a0, mhartid
  bnez a0, _start
  li t0, (3 << 13) | (3 << 15)
  csrs mstatus, t0
  la t0, sequence
  jr t0

.text
zero_guest:
  sd zero, 0(a0)
  addi a0, a0, 8
  bltu a0, a1, zero_guest
  ret

restore:
  li t0, 8
  bltu a2, t0, 2f
1:
  ld t1, 0(a0)
  sd t1, 0(a1)
  addi a0, a0, 8
  addi a1, a1, 8
  addi a2, a2, -8
  bgeu a2, t0, 1b
2:
  beqz a2, 4f
3:
  lbu t1, 0(a0)
  sb t1, 0(a1)
  addi a0, a0, 1
  addi a1, a1, 1
  addi a2, a2, -1
  bnez a2, 3b
4:
  ret

sequence:
