/* One product, 32 reduction tiles. The controller requires downstream credits. */
.text
.globl kernel
kernel:
.macro issue f,x,y
 li a0,\x
 li a1,\y
 .insn r 123,3,\f,x0,a0,a1
.endm
 issue 0,0x3f80000000010004,0x1000000000000
 issue 0,0x3f80000000100101,16
 issue 0,0x3f80000000100109,16
 issue 0,0x2,0x3f80000000000010
 issue 9,0,0x2000010001
 issue 10,0x90000000,0x91000000
 issue 11,0,0x92000000
 issue 12,512,16
 issue 13,16,16
 issue 8,0,0
 ret
