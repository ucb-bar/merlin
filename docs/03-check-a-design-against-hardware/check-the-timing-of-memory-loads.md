# Check the timing of memory loads

A compiler author needs three separate answers for a load. When can it
issue? When can another instruction use its data? Which write supplied the
operand that the **compute instruction** actually consumed?

## From a spec to a schedule check

[Atlas software](../../examples/designs/atlas/spec/sw.py) declares a single port
per contiguous bank. The memory supplies its size, row width and bank count.
`Occupancy(after=1, cycles=cfg.tile)` reserves 32 cycles starting one cycle
after issue. A scalar load uses its pre-issue byte address. A vector access
or movement command uses the row interval lifted from its operand equations.

```text
                         bank 0, disjoint rows
word 6   VLOAD  rows   0..31    [1,33) relative to its issue
word 10  DMA    rows  64..95        [5,6) conflicts
                                                   [33,34) first free
                                   +28 issue cycles
```

A later command can also reach a port *before* an older command.
[The calendar](../../src/merlin/contracts/isa/bank_schedule.py) checks interval
intersection and rechecks the response port when a stall changes the issue
cycle. A truncated, nonsequential or unresolved access yields an unresolved
projection. CCA reports the assumed issue model in `bank_timing.scope`.
Issue stamps omit unknown external delays. They cannot predict absolute
wall time or establish physical concurrency.

The [transfer history](../../src/merlin/tools/cca/analysis.py) tracks pending
source reads and destination writes until their respective completions.
`overwritten_before_bound_read` identifies a completed copy whose local
rows were reused before a consumer was bound to it. This is evidence to
investigate. An intentionally unused input is possible.

## Reproduce the comparison

The [source pins](../../examples/designs/atlas/provenance/sources.json) cover
the model archive, the evaluator executable, the memory **RTL** and the
full-chip executable separately. Run from the checkout with the matching
inputs available.

```sh
export MERLIN_TEST_WORD_ARCHIVE=/path/to/merlin-full-model
export MERLIN_CIRCT_FACTS=/path/to/checked-facts
export MERLIN_IMAGE_RUNNER=/path/to/npu-model-rs
export MERLIN_TEST_ROW_RTL=/path/to/EE290SimConfig/gen-collateral
export MERLIN_ATLAS_VERILATOR=/path/to/simulator-chipyard.harness-EE290SimConfig
python -m merlin.verification.application_images "$MERLIN_TEST_WORD_ARCHIVE" \
  ecb930eeeabb34ab3aad31b138a46118fea2deb2da581e2a34b63a21bc6b2b0f
python -m pytest -q tests/unit/contracts/test_bank_ports.py tests/unit/verification/test_image_inventory.py
python -m pytest -q -rs tests/integration/contracts/test_word_{banks,chip}.py
python -m pytest -q -rs tests/integration/contracts/test_native_resources.py -k local_bank
```

The inventory authenticates each ordered program and ABI pair before
deduplicating programs. The launch counts below come from archived
receipts. Fresh checks use a signed ternary input panel and a separate
integer reference. The integer sums fit exactly in BF16.

| Application | Recorded contractions | Device launches | Distinct images |
|---|---:|---:|---:|
| ResNet-50 | 54 | 11,916 | 12 |
| TinyLlama | 3,124 | 35,904 | 4 |
| SmolVLA | 6,880 | 383,410 | 15 |

Across 23 unique programs and 10,162 words, the strict issue model rejected
every unedited image at word 10. All 23 interlocked images produced exact
guarded DRAM frames. CCA predicted 521 bank conflicts and matched each
waiting PC and stall duration in the Kanata traces. Inserting an encoded
delay before each conflict kept every channel wait in place. All edited
images passed strict issue with identical numerical results. Both sets
took 926,051 modeled cycles in aggregate. Explicit spacing alone saved
zero cycles.

## Why strict rejection and hardware success coexist

The pinned issue model books the DMA bank port for one cycle. The
physical SRAM interface grants or retries each beat. Isolated RTL denied
all 48 same-bank DMA requests and granted all 240 different-bank requests
in the tested pairings. A write held from cycle 4 of a 32-row read waited
28 cycles before grant on all six banks. Readback matched. The offset is
a test stimulus. DRAM need not deliver that beat at cycle 4.

Full-chip EE290SimConfig separately accepted both original one- and
two-product images and the explicitly spaced two-product image. It used the
pinned simulator build with the accelerator checkout at `eee27e2`. The
original design pin is `0079c054`. Retain the build identity when
comparing results.

The negative image waits for both inputs, then reads the second tile
twice. It passes the port check, both evaluator modes and full-chip
halt checks. The result differs from the intended product in **510 of
512 words**. Every word matches the alternate product of the second input
with its own transpose. CCA identifies the first load with no bound read
and the two reads of the second one. A numerical oracle is necessary even
when both ordering checks pass.

For live operands and the complete host graph, see [application replay](check-a-design-with-whole-models.md).

Next: [Check a design with whole models](check-a-design-with-whole-models.md)
