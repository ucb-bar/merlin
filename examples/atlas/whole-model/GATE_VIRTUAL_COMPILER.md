# Compiler-generated resident SmolVLA gate tiles

The `--atlas-bringup-no-dram` Merlin compile flag selects the pinned Sophia
Lake Atlas target, its 1 MiB VMEM and 64 KiB IMEM limits, and the registered
Atlas `--atlas-compile` pipeline. It accepts an Atlas **virtual** program with
`atlas.resident_vmem`, verifies the selected RTL revision, and refuses DRAM
boundary operations and any emitted DMA instruction. The flag accepts virtual
programs from other Atlas emitters; it does not make the gate emitter a general
SmolVLA model compiler.

The gate-specific `emit_gate_virtual.py` reads the source tensor capture of
the real pretrained `nn.Linear` gate, verifies all captured array hashes, and
constructs a Merlin `KernelRequest` graph with BF16 input, E8M0 pack code 122,
distinct FP8 weight panels from TorchAO code 116, ordered MXU0 BF16-FMA
accumulation, and final BF16 VPU multiply by 2^-16. It lowers that graph to
logical Atlas virtual SSA with pinned VMEM input/output slots. This is a
**checked source-tensor-to-semantic mapping**. It does not consume a
Model2MLIR-emitted gate `.mlir` graph, and it does not compile the complete
SmolVLA model. `GATE_FULL_REFERENCE.md` remains a separate hand-scheduled
full-layer oracle.

## Reproduce

From the Merlin worktree, set `ATLAS_BIN` to the directory containing the
`atlas-opt` and `atlas-emit` build from Atlas-MLIR revision
`7985b8b6f4396222735c13f55473f03d1efbedc9`, and `ATLAS_SRC` to that
source checkout. For the admitted gate K720 workload, one mode flag selects
the source emitter, resident virtual ABI, target configuration and optimized
Atlas pipeline. Use a fresh task-local `.tmp` destination:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-gate32-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" --bringup-compiler-source "$ATLAS_SRC" \
  --output ../.tmp/gate-virtual-compiled --run none --json
```

The resulting `source/request.json`, `source/virtual.mlir` and
`source/receipt.json` show every source-to-virtual step. For the K32 gate,
use `smolvla-gate32-k32`. These two source mappings are the only automatic
workloads currently admitted; any other workload needs an explicit virtual
IR. To inspect or alter the gate source emission as a separate step:

```sh
PYTHONPATH=src python examples/atlas/whole-model/emit_gate_virtual.py \
  --fixture-npz examples/atlas/whole-model/fixtures/gate32_full_k720/tile.npz \
  --fixture-receipt examples/atlas/whole-model/fixtures/gate32_full_k720/receipt.json \
  --k-panels 23 --out-dir ../.tmp/gate-virtual-source

PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-gate32-k720 \
  --bringup-virtual-ir ../.tmp/gate-virtual-source/virtual.mlir \
  --bringup-source-receipt ../.tmp/gate-virtual-source/receipt.json \
  --bringup-compiler-bin "$ATLAS_BIN" --bringup-compiler-source "$ATLAS_SRC" \
  --output ../.tmp/gate-virtual-compiled --run none --json
```

The source receipt binds the virtual IR hash and independent target oracle.
For K32, replace `--k-panels 23` with `1` and change the workload suffix to
`k32`. The `--bringup-compiler-source` option requires a clean committed
compiler checkout and records its exact revision; the receipt also pins the
`atlas-opt` executable SHA-256.
For another virtual program, use the same mode flag and supply its virtual IR.
An optional source receipt must bind that IR's SHA-256. The compiler path
never falls back to DRAM. Tool and verifier failures return a non-success
status.

`profile_gate_virtual_compiled.py` takes the compiled directory, pinned
source fixture, Atlas inventory and pinned `npu_model` paths. It loads the
BF16 input in the resident ABI's two consecutive 32×16 MREG halves, retains
raw packed FP8 weights, compares the output with an independent MXU0 oracle,
checks all 1,048,576 VMEM bytes including input, output, scratch and guards,
and repeats the model run twice.
The source arrays are logical 32×32 rows; directly copying their BF16 bytes
into the resident slot gives the wrong physical layout. The profiler checks
the staging hashes before execution.

## Offline results

| Workload | Image | Device cycles / cycle CSR | instret CSR | MXU0 busy | VPU busy | Valid MAC/cycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate M32×N32×K32 | 164 B | 475 | 40 | 165 / 475 = 34.74% | 264 / 475 = 55.58% | 68.99 |
| Gate M32×N32×K720 | 2,336 B | 3,576 | 583 | 3,057 / 3,576 = 85.49% | 3,125 / 3,576 = 87.39% | 206.17 |

The K720 image performs 737,280 valid MACs from 23 distinct K32 panels,
with 16 zero-padded columns in its last panel. Both images have zero DMA,
pass exact two-run pinned `npu_model` output and full-VMEM checks, and
match the selected RTL `0079c0541111197741a231c002e3843fa6f545b2`.
MXU0 busy includes weight, accumulator, PACK-relayout and readout work;
it is engine duty, not pure useful systolic occupancy. The K720 compiled
image SHA-256 is
`cb377d8e3d7a73ea560cad3040b9c7afdf61862449ebc49b3eb6d9b777faf0f3`.
All data and receipts are in `fixtures/gate_virtual_k32` and
`fixtures/gate_virtual_k720`. No physical board ran.

The K720 hand-scheduled N32 tile was 7,396 cycles and 99.69 valid MAC/cycle.
The compiled virtual path takes 3,576 cycles and 206.17 valid MAC/cycle for
the same source tile, a 2.07× modeled throughput improvement. This comparison
excludes immutable input/weight upload and is not a board latency result.
