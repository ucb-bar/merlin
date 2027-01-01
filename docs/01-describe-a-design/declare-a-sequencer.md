# Declare a sequencer

Setup commands write the **loop registers**. A launch tells the hardware to
issue loads, products and stores using those registers.

## The launch in `isa.py`

[Gemmini](../../examples/designs/gemmini/spec/isa.py) names the setup
registers by role. Its two configuration slots rotate on launch. A loop
that skips every stage cannot make progress.

```python
matrix_loop = sequencer(
    Matrix, launch=Matrix.LOOP_WS, slots=2,
    progress=negate(all_skipped), rotation=accumulators,
    bounds=Matrix.LOOP_WS_CONFIG_BOUNDS,
    operands=Matrix.LOOP_WS_CONFIG_ADDRS_AB,
    result=Matrix.LOOP_WS_CONFIG_ADDRS_DC,
    operand_strides=Matrix.LOOP_WS_CONFIG_STRIDES_AB,
    result_stride=Matrix.LOOP_WS_CONFIG_STRIDES_DC,
)
```

The accumulator base advances separately for the seed, product and store.
The `accumulators` declaration above the launch gives the three conditions.

A plain setting latches its payload. A returned field refers to the
value in the selected slot at launch. [MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa.py)
can program the tables before the scales or after them.

```python
loop = self.matrix
scales = loop.setting(op.LOOP_WS_CONFIG_SCALES, port="bind_scales")
loop.setting(op.LOOP_WS_CONFIG_SCALE_STRIDES, port="bind_scale_strides")
luts = loop.setting(op.LOOP_WS_CONFIG_LUTS, port="bind_weight_codebooks")
self.scales = loop.settings("bind_scales", "bind_scale_strides")
self.luts = loop.settings("bind_weight_codebooks")

managed = LoopWS.managed(scales.a)
tables = any_of(luts.a != 0, luts.b != 0)
loop.require(implies(tables, managed) if cfg.codebook_tables else negate(tables))

loop.setting(op.LOOP_WS_CONFIG_KMIX, "Alternate B address, stride and FP6 mode.")
mask = loop.setting(op.LOOP_WS_CONFIG_KMASK, f"One low-precision bit per {SCALE_BLOCK} K elements.")
self.command(op.MX_SCALE_FMT, "Select scale codecs.", availability="disabled", requirement="Scales use fixed E8M0.")
loop.setting(op.LOOP_WS_CONFIG_KMIX_A, "Alternate A shares the A stride.")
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
loop.require(implies(mixed_a, managed))
loop.require(implies(all_of(mixed_a, negate(LoopWS.skip["A"])), all_of(whole_rows, negate(launch.transpose_a))))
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
