/* One pixel, 1x1 kernel, 16 channels and 16 filters. No bias or pooling. */
.text
.globl kernel
kernel:
.macro issue f,x,y
 li a0,\x
 li a1,\y
 .insn r 123,3,\f,x0,a0,a1
.endm
.macro launch input,weights,bias,output
 issue 16,0x10001000010001,0x1000100010001
 issue 17,0x1000100010100,0x1000100010010
 issue 18,0x1000100100000,1
 issue 19,0x1000000000001,0x10001000100001
 issue 20,\weights,\output
 issue 21,\bias,\input
 issue 15,0x101,1
.endm
 issue 0,0x3f80000000010004,0x1000000000000
 issue 0,0x2,0x3f80000000000010
 /* LoopConv skips initialization for a null bias pointer. With no_bias
    set, a non-null sentinel instead issues a local zero fill. */
#if defined(SPLIT_REDUCTION)
 /* A null output keeps the first product in the current accumulator. */
 launch 0x90000000,0x91000000,1,0
 launch 0x90000010,0x91000100,0,0x92000000
#elif defined(CONTINUE_REDUCTION)
 launch 0x90000000,0x91000000,0,0x92000000
#else
 launch 0x90000000,0x91000000,1,0x92000000
#endif
 ret
