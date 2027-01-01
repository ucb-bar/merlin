# Declare a sequencer

Setup commands write the **loop registers**. A launch tells the hardware to
issue loads, products and stores using those registers.

## From setup to launch

In [Gemmini’s encoding](../../examples/designs/gemmini/spec/isa_encoding.py),
function 9 fills the `bounds` port. Each halfword of `rs1` holds the
padding for the corresponding tile count in `rs2`.

```python
LOOP_WS_CONFIG_BOUNDS = Command(
    9, port="bounds", description="Set matrix tile counts and padding.",
    rs1=layout.prefixed("pad", counts), rs2=layout.prefixed("max", counts),
)
```

The [launch](../../examples/designs/gemmini/spec/isa.py) samples the ports
of `matrix` and rotates between two configuration slots.

```python
matrix, conv = op.MatrixLoop, op.ConvolutionLoop
self.sequencer(
    matrix, launch=matrix.LOOP_WS, slots=2, fields_only=True, progress=~all_skipped, rotation=accumulators,
)
self.sequencer(conv, launch=conv.LOOP_CONV_WS, slots=2, fields_only=True)
```

Here `fields_only=True` describes the setup fields without asserting that
every bit becomes retained state. A launch that skips every stage cannot advance. The seed, product
and store each have a separate condition for advancing their accumulator
base. See `accumulators` just above the launch.

## When a setting takes effect

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa.py) latches the scale
addresses and their pitches on two ports named in the encoding. The loop can program its
lookup tables before or after those settings.

```python
loop = self.matrix
scales = loop.latch(op.LOOP_WS_CONFIG_SCALES)
loop.latch(op.LOOP_WS_CONFIG_SCALE_STRIDES)
tables = loop.latch(op.LOOP_WS_CONFIG_LUTS)
```

At launch the selected slot must supply a consistent set of addresses.

```python
managed = scales.a != 0
uses_lut = (tables.a != 0) | (tables.b != 0)
if cfg.codebook_tables:
    loop.require(uses_lut, managed)
else:
    loop.require(~uses_lut)
```

A profile without tables rejects both addresses unless they are zero.
On the default mesh either nonzero table address requires the A scale address. Supplying
only B scales fails the check. The word layouts already set the address
and pitch granularity with `step=SCALE_WORD_BYTES`. Keep that rule in
the encoding. `require` applies to controller replay, command counts,
DMA footprints and local rows. A refused replay retains the slot and
its settings. The hardware asserts on a bad configuration. This check
makes no claim about hardware recovery.

A launch can also constrain a setting only when a stage runs. This is
the mixed A load on the 16-lane mesh. Its loader sees the low bits of
the padding field.

```python
whole_rows = bounds.pad_i % cfg.dim == 0
loop.require(mixed_a, managed)
loop.require(mixed_a & ~SKIP["A"], whole_rows & ~launch.transpose_a)
```

Skipping all five stages prevents entry to the running state.
`progress` describes that independent condition. A running launch
still needs legal inputs and separate evidence of completion.

## Hardware control

The ISA tags the setup and launch instructions with `hw_ctrl`. Whether a compiler may use them is a choice of the study, `compiler.hardware_control` in the [experiment recipe](../../examples/experiments/README.md#hardware-control). Set the study variable to preview the restriction.

```sh
$ MERLIN_EXCLUDE_HW_CTRL=1 merlin design inspect "$SPEC" --control | jq -c '.control.excluded_by_policy | keys[:3]'
["LOOP_CONV_WS","LOOP_CONV_WS_CONFIG_1","LOOP_CONV_WS_CONFIG_2"]
```

The design and its digest are the same under both settings. A study passes the variable on to its broker and grading processes. It cannot lift a prohibition the design itself carries (`compiler_use` on an instruction), and reserved or disabled forms stay unavailable either way.

Next → [Follow matrix panels through a launch](follow-matrix-panels.md)
