# One Atlas MXU0 product

This experiment asks a compiler agent to lower one captured 32×32 FP8 matmul to a device image. Both xDSL conversions start empty. The single-round `run.json` grades correctness in Penguin. Preparation also emits an optional `staged.json` for optimization on the Atlas SoC RTL. The arithmetic, DRAM layout and compiler interface are in the [compiler task](task.md).

## Prepare without running an agent

From the Merlin root, use the [AtlasCore extraction](../../README.md#rtl-facts) for the revision in `spec/public/config.py`. Set `MERLIN_EXT_PENGUIN` and `MERLIN_PENGUIN_MODEL` to the pinned [Penguin checkout and release binary](../../sims/README.md). Use a fresh directory.

```sh
src=examples/designs/atlas/experiments/compiler
kit="$TMPDIR/atlas-mxu0"
merlin oot sims --target atlas --check
python "$src/prepare.py" --facts out/tools/circt/atlas --out "$kit"
python -m pytest -q "$kit/starter/tests"
```

Preparation exports the design, checks it against RTL facts and generates a starter for inspection. The compiler loop creates its own workspace from the same configuration. The ordered FP8 support probe publishes the capture, physical candidates, virtual dispatch search, pinned virtual plan and public operands in `public/`. Both the agent and the OOT driver can read these files alongside the public source. The independent golden stays with the evaluator.

## Check privately

Keep saved images, simulator checkouts, reference repositories and prior runs outside the experiment. Set `MERLIN_AGENT_DENY` to their colon-separated absolute paths. The kit's private `.env` records the pinned Penguin locations for the public-check broker. For the optional regression controls, set `MERLIN_RTL_FACTS` to the extracted facts directory and point the fixture variable at a private validated capture containing `program.bin` and `stages/isa.mlir`.

```sh
MERLIN_ATLAS_MXU0_FIXTURE=/private/control python -m pytest -q "$src/grader/test_grade.py"
python -m merlin.agent doctor "$kit/run.json"
```

Require both sandbox checks to pass before launching. A missing sandbox is a setup error (exit 2). During the round the agent can call `oot_check_public` for a Penguin verdict on the public operands. The submission grader compiles once, independently re-encodes the ISA and chooses fresh operands after compilation. Each execution must use MXU0, write all 1,024 BF16 words exactly and preserve both guard lines. The golden comes from Merlin's independent numerical reference. Both checks follow the issued instructions to verify channel and command-slot ownership through halt.

## Launch separately

```sh
python -m merlin.agent run "$kit/run.json" --run-dir "$TMPDIR/runs/first"
```

## Staged optimization

The functional stage retains the format and Penguin gates. Its winning image must also pass on the pinned `verilator-atlas` with private inputs before the performance stage can begin. Merlin uses this compiler as the fixed baseline for stage selection and confirmation. The three arms explore data movement and tiling, scheduling and synchronization, and fusion and residency. Each keeps both correctness gates. Merlin can integrate changes across arms, repair a failed confirmation and fall back to the functional compiler.

The public objective is baseline cycles divided by candidate cycles for the same captured program and operands. Both images go through trusted re-encoding, fresh Penguin checks and the same RTL host harness. Confirmation reruns both images on public inputs and on a separate private operand pair fixed when the kit was prepared. Both pairs must reach 1.02× on the unrounded cycle counts. The engine build, source, image, operands and guarded golden have content hashes in the verdict.

| Feedback | Interpretation |
| --- | --- |
| Penguin cycles, retired instructions and per-unit utilization | Functional-model diagnostics. The utilization values describe Penguin's MXU, vector and DMA models. |
| Requested DMA bytes per direction, wait and vector load/store counts, encoded delay cycles | Merlin CCA follows the image's resolved control flow. A wait count describes synchronization instructions. Actual stall duration, DMA overlap and bytes attributable to spilled intermediates require additional RTL signals. |
| Host `rdcycle` on EE290SimConfig with `mm_magic` | The scored window includes launch, synchronization and polling until normal halt. Input initialization, IMEM load/readback and guarded output comparison are outside it. The host owns the timer. |

Timing admission currently requires resolved, whole-beat DMA within the ABI aperture and evidence that every active channel was waited on before halt. An image with unresolved control flow or outstanding DMA cannot establish this measurement boundary. The host checks both guard lines and all 1,024 BF16 output words after the timer stops.

Use the RISC-V toolchain and riscv-tests from `MERLIN_EXT_CHIPYARD` together with the pinned simulator from `MERLIN_EXT_ATLAS_CHIPYARD` or `MERLIN_ATLAS_VERILATOR`. Check the engine pin and both sandbox probes before starting stages. Keep the same prepared kit and run directory when resuming. [Atlas simulator setup](../../sims/README.md)

```sh
merlin oot sims --target atlas --check
python -m merlin.agent doctor "$kit/staged.json"
python -m merlin.agent run "$kit/staged.json" --stage functional --run-dir "$TMPDIR/runs/atlas-staged"
python -m merlin.agent run "$kit/staged.json" --stage performance --run-dir "$TMPDIR/runs/atlas-staged" --resume
```

## Workloads for subsequent stages

Use the standard capsule index and its sibling `candidates.json` or `dispatch-search.json` files to inspect the existing opportunities. From a generated Atlas OOT, this lists the MXU0 source captures and shared-weight tile fixture.

```sh
jq -r '.programs[] | select(.origin.mapping == "mxu0_matmul") |
  [.directory, (.origin.form // .origin.kind), (.origin.geometry // ""), .program_sha256] |
  @tsv' tests/capsules/index.json
```

| Existing workload | Opportunity | Evidence required for scoring |
| --- | --- | --- |
| Declared 64×128 by 128×64 product and combined M/N/K tail | Alternative blocking, DMA overlap, weight reuse and accumulator continuation | A baseline image that assembles every logical output and preserves guards and tail padding |
| Two tiled products sharing one weight argument | Compare separate products with a packed product and retain weights | Physical operands and checked assembly of the selected rows. The distinct-weight rejection is a discovery regression. The inventory has no separate paired distinct-weight execution capsule. |
| Ordered matmul with bias and ReLU, one tile or two K panels | Retain BF16 intermediates and delay the epilogue until reduction completes | A checked physical bias layout and baseline writeback for the full result |

Only the single product has the physical grader ABI in this kit. Admit each larger workload after its baseline passes both functional and RTL output checks on the same contract. Keep optimization inputs public and reserve separate inputs for confirmation.

For an eventual atlas-mlir comparison, compile the identical ordered recurrence with `atlas-opt` and `atlas-emit`. Check the emitted binary and layout manifest against the same A, transposed W, two-plane BF16 output and guard addresses, then pass its image through the same numerical checks and RTL harness. Record both compiler revisions and use the same kit, SoC binary, memory model, initialization and timing window.

For the 21-capsule backend, the [dispatch experiments](../dispatches/README.md) include the published OOT, measured fusion and weight reuse, and the TinyLlama layer replay.
