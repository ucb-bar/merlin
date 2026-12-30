# Where Spike differs from the RTL

A result on Spike does not qualify code for the RTL. Two differences matter:

- Spike executes the integer commands of Gemmini even when the MX RTL does not implement the computation.
- When a `LOOP_WS` loads codebooks for its operands, the RTL leaves the codebook flag alone and `libgemmini` turns it on. A later product with E4M3 operands then stops with `dual_throughput e4m3 ... is not enabled`, and E4M3 output comes out as codebook indices.

A program that runs on both issues `MX_LUT_DISABLE` after every loop with codebooks, before the next E4M3 operand or output. After a loop with BF16 output the command changes nothing on the RTL.
