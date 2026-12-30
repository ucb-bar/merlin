# Controller effects

These rules follow Gemmini revision `8c3f9923` in Chipyard 1.14.0,
`GemminiRocketConfig`. [The ISA](spec/isa.py) describes the computation.
[The encoding](spec/isa_encoding.py) describes the words sent by the host.
CIRCT supplies the decoder patterns, operand slices and physical storage.
Merlin joins instructions by encoding. For example, the RTL calls MVIN
`LOAD_CMD`. Rocket decodes the custom-3 opcode outside the accelerator.

## Transfers issued by the compiler

[Controller declarations](spec/isa.py) bind ports and storage to the
RTL. [Merlin](../../../src/merlin/contracts/isa/controller.py) follows the
ISA's operand references to derive each transfer's address, local rows,
stride, configuration bank and element width.

| Hardware source | Rule to check |
|---|---|
| LoadController.scala, lines 72–116 | A zero address fills locally. A zero stride reads one host row. An unshrunk accumulator load reads accumulator elements. |
| ExecuteController.scala, lines 245–251, 367–370 and 424–444 | The execute configuration sets the row stride when reading A. |
| StoreController.scala, Util.scala and DMA.scala | A zero 5-bit row count means 32 rows. Full accumulator readout widens the last column block. |
| StoreController.scala, lines 73–74, 131–136 and 185, Scratchpad.scala, line 312 | Pooling writes full words only for windows whose last position lies inside the grid. A zero 8-bit pooled extent means 256. |

For a counter of width `b`, the effective count is
`((count - 1) mod 2ᵇ) + 1`. Both pooled axes use this rule. A plain store
of zero columns can wrap through 128 blocks. A flat store wider than a block
or larger than 4096 pixels can leave live counters. Merlin reports an
unknown footprint in these cases.

## Loops inside expert binaries

A [study](../../experiments/README.md#hardware-control) with `compiler.hardware_control: forbidden` excludes both loop families and their setup commands. The decoder keeps the instructions visible. It records a barrier wherever controller effects cannot be proved. The [hardware loop tests](../../../tests/unit/tools/cca/test_hardware_loops.py) compare the declared footprints and command counts with a transcription of the RTL's loop counters. That transcription lives in the test only. No design or study loads it.
