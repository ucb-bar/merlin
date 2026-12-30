/* One pixel, 1x1 kernel, 16 channels and 16 filters. No bias or pooling. */
.text
.globl kernel
kernel:
.macro issue f,x,y
 li a0,\x
 li a1,\y
 .insn r 123,3,\f,x0,a0,a1
.endm
 issue 0,0x3f80000000010004,0x1000000000000
 issue 0,0x2,0x3f80000000000010
 issue 16,0x10001000010001,0x1000100010001
 issue 17,0x1000100010100,0x1000100010010
 issue 18,0x1000100100000,1
 issue 19,0x1000000000001,0x10001000100001
 issue 20,0x91000000,0x92000000
 issue 21,0,0x90000000
 issue 15,0x101,1
 ret
