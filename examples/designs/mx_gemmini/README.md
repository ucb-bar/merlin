# MX-Gemmini

MX-Gemmini is Gemmini with a floating-point mesh for the MX formats: FP8, FP6 and FP4 values that share one scale per block of 32. The [design](spec/) keeps all 27 Gemmini commands and adds 15: scale memory, codebooks, loop controls for mixed precision, queue status, BF16 vector execution and requantization in the **scratchpad**. The selected mesh has 16 lanes and uses FP8 projections. The reference query projection comes from the `tiny` decoder layer in [app.py](spec/app.py).

```sh
merlin design inspect examples/designs/mx_gemmini/spec
merlin design quant-formats examples/designs/mx_gemmini/spec
python tests/integration/contracts/check_shared.py examples/designs/mx_gemmini/spec
```

`inspect` prints the instructions and memories. `quant-formats` prints the number formats Merlin infers from the ports. The third command checks that the shared commands keep Gemmini's selectors.

## What each file holds

| File | Holds |
|---|---|
| [isa.py](spec/isa.py) | Command bodies, setup registers and launch conditions. A recognized command can still be disabled. The ISA also states which commands a compiler may emit |
| [isa_encoding.py](spec/isa_encoding.py) | The bit layouts. Some shared commands carry MX fields, such as the operand formats in `CONFIG.execute` |
| [nums.py](spec/nums.py) | Block scales, FP8, FP6 and FP4 arithmetic and BF16 readout |
| [sw.py](spec/sw.py) | The [shared matrix loop](../../../docs/01-describe-a-design/follow-matrix-panels.md) and the [scale transfers](../../../docs/01-describe-a-design/bind-scale-transfers.md) that extend it |
| [config.py](spec/config.py) | The mesh, the memory geometry and the inputs of RTL fact extraction |
| [app.py](spec/app.py) | Six decoder layers, the GPT-OSS router and experts, and the formats and scale shifts used to evaluate them |

For `LOOP_CONV_WS`, keep the output raster within one accumulator slot.
When it spans several rows, use a multiple of the mesh width for the
column count. The controller advances by the unpadded width, but the
mesh uses the low address bits to select lanes. On a 16×16 mesh, two
successive rows of two pixels can collide in the same accumulator word.
Merlin still reports the requested DMA traffic for these shapes.

Fence after a **convolution** before changing operand formats or loading
or disabling a LUT. The unroller can attach the next command's format
to an earlier product. Repeating the format or updating strides alone
leaves the tag unchanged.

Before starting a new stream of output scales, set `counter_reset` in
`CONFIG_SCALE_MEM` and supply positive tile counts. The scale writer
keeps its row and column between launches. With zero rows, it can write
past the window. Merlin reports a bound on possible writes, including
partially filled beats. BF16 output bypasses this writer.

A kernel comparison needs the BF16 reference the design selects. Scoring a whole model also needs a checkpoint, a corpus, a token policy and a perplexity bound, which the design leaves open.

The [Rocket profile](provenance/rocket-vpu.json) selects two eight-lane vector units for the 16×16 mesh. To expose BF16 scalar add and multiply in a portable snapshot, run

```sh
merlin design export examples/designs/mx_gemmini/spec \
  --profile examples/designs/mx_gemmini/provenance/rocket-vpu.json --out out/scratch/mx-vpu
```

Merlin checks the build name, source pins and resource counts. This structural profile describes the hardware. A backend still needs to demonstrate that it can lower and execute the operations.

The [arithmetic](spec/nums.py) covers all 14 selectors. The
[command effects](spec/isa.py) cover 12 without broadcast. The three
reductions require `row_length = 1`. Multirow reductions, broadcast
and the fused `EXPSUB` and `EXPSUM` paths can be evaluated numerically
but have no command replay. Only `ADDS` and `MULS` have compiler
mappings through the Rocket profile.

`VPU_EXEC` streams rows in increasing order. In-place updates work. A destination inside the source but above its first row can overwrite unread inputs. Two independent commands can also fill a write queue when they target the same scratchpad bank. Use separate destination banks or a fence between commands in that case.

The [BF16 tables](provenance/tables/) give EXP, RCP and RSQRT for all
65,536 input words. To reproduce them from the pinned C reference, use the
`software` directory of the MX checkout with its submodules initialized.

```sh
python -m tests.integration.contracts.vpu_tables "$MX/software" out/scratch/vpu-tables
```

The command verifies the header and each result against the design's
digests. RSUM adds adjacent lanes in FP32, folds the row totals in order
and rounds once per complete group. EXPSUM also returns every exponential
before reducing those BF16 results. These arithmetic checks leave command
ordering and scratchpad hazards to the hardware profile.

## Generate the dialects

```sh
merlin oot new out/scratch/mx-compiler --target mx_gemmini --flavor xdsl \
  --levels auto --design examples/designs/mx_gemmini/spec --input merlin.placed
```

The command writes the machine dialect and three virtual tiles, one per format. The backend repository [mx-gemmini-mlir](https://github.com/ucb-bar/mx-gemmini-mlir) holds the lowering for the Rocket host in its `mx_gemmini_support` package.

## Extract RTL facts

The [CIRCT declaration](spec/config.py) selects the RoCC decoder and the write inputs of the packed codebook. Elaborate `MxGemminiRocketConfig` from the [pinned sources](provenance/sources.json) and run:

```sh
merlin circt extract --design examples/designs/mx_gemmini --fir path/to/MxGemminiRocketConfig.fir \
  --source-root "$CHIPYARD" --out out/tools/circt/gemmini-mx
```

## Expert kernels

[kernels/micro-mx.json](kernels/micro-mx.json) pins a Git revision, the source files and what the build needs. For the [CCA notebook](../../tutorials/07-cca.ipynb), set `MERLIN_CCA_MX_SOURCE` to a checkout of the pinned kernel sources and `MERLIN_CCA_MX_ROCC_TESTS` to the header repository the manifest pins. The generator of the kernels imports the Python reference from that repository. [The design boundary](../../../docs/09-common-compute-abstraction/README.md#the-design-boundary) gives the command that checks a checkout against the pins.

## Simulators

Run `merlin oot sims --target mx_gemmini --check` with [your host paths](.env.example).
[Spike](sims/) checks results with `spike-mx` and estimates cycles with
`spike-mx-timed`. Spike also accepts integer commands missing from the MX **RTL**.
After a `LOOP_WS` that loads codebooks, issue `MX_LUT_DISABLE` before using
E4M3 operands or outputs. Otherwise Spike keeps the lookup table enabled and
can return indices instead of E4M3 values.

`verilator-mx` has no pinned build. With the [pinned sources](provenance/build-sources.json)
in Chipyard 1.14.0, build it with
`make -C sims/verilator CONFIG=MxGemminiRocketConfig`.
