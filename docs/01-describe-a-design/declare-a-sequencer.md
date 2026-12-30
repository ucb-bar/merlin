# Declare a sequencer

Gemmini’s `LOOP_WS` launches a matrix product with a single instruction. Earlier commands set the tile counts, addresses and strides. The hardware sequencer reads those settings and issues the loads, products and stores.

## The launch, in `isa.py`

Which base address will the next load use? These arguments to [Gemmini’s `sequencer`](../../examples/designs/gemmini/spec/isa.py) name the settings the launch samples.

```python
bounds=Matrix.LOOP_WS_CONFIG_BOUNDS,
operands=Matrix.LOOP_WS_CONFIG_ADDRS_AB, results=Matrix.LOOP_WS_CONFIG_ADDRS_DC,
input_strides=Matrix.LOOP_WS_CONFIG_STRIDES_AB, output_strides=Matrix.LOOP_WS_CONFIG_STRIDES_DC,
```

With `slots=2` the sequencer alternates between two configurations. The addresses, strides and bounds survive slot reuse. Whether launches can overlap depends on issue and completion rules. A launch that skips all five stages cannot make progress.

The `full_c` bit selects which result leaves the accumulator.

```python
self.issue.reductions(
    "LOOP_WS", select=(own.full_c,),
    cases={(0,): ProductMode(MATRIX, "scaled"), (1,): ProductMode(MATRIX, "raw")},
)
```

## The work, in `sw.py`

[Gemmini’s matrix loop](../../examples/designs/gemmini/spec/sw.py) reads each setting by the name above.

```python
loop = self.isa.registers("LOOP_WS")
bounds, ab, dc = loop.bounds, loop.operands, loop.results
inputs, outputs = loop.input_strides, loop.output_strides
```

For example, `ab.b_address` locates the first weight and `inputs.b_stride` gives the distance between rows of B. Moving B to another address leaves the product count unchanged. To work out which bytes the loop reads, the `TiledProduct` also needs the transfer geometry of each `Panel`. On B, `trim=False` means the port fetches complete row groups even when the final reduction tile has padding.

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/sw.py) also fetches scale planes. Its [ISA](../../examples/designs/mx_gemmini/spec/isa.py) names the scale setup port `bind_scales`. The sequencer reads that setting through `self.registers`. Each `Stage` groups related equations, command counts and transfers. A skipped product can still have input traffic, so each transfer needs its own condition.

For other patterns, see Gemmini’s `Stencil` for convolution, a [staged sequencer](../../tests/unit/contracts/test_staged_sequence.py) and a [finite state machine](../../tests/unit/contracts/test_behavior.py).

## Hardware control

To compare hardware loops with software loops, a study can exclude the instructions tagged `hw_ctrl` through `compiler.hardware_control` in its [recipe](../../examples/experiments/README.md#hardware-control). Preview the excluded commands for Gemmini.

```sh
$ SPEC=examples/designs/gemmini/spec
$ MERLIN_EXCLUDE_HW_CTRL=1 merlin design inspect "$SPEC" --control | jq -c '.control.excluded_by_policy | keys[:3]'
["LOOP_CONV_WS","LOOP_CONV_WS_CONFIG_1","LOOP_CONV_WS_CONFIG_2"]
```

Both studies use the same design and digest. An instruction that the design itself excludes through `compiler_use` stays unavailable in either study, as do reserved and disabled forms.

Next → [Declare arithmetic](declare-arithmetic.md)
