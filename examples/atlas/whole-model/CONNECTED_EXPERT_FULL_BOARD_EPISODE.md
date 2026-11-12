# Guarded expert M50×N720 board episode

This package prepares one source-derived SmolVLA expert MLP layer for Sophia
Lake without DRAM. The activation is a seeded synthetic model-ready capture;
it is **not** the activation after an entirely TorchAO-transformed SmolVLA
session. The 174 images cover two M32 blocks: 64 gate/up producers and 23
complete-K2048 down reducers per block. Merlin's single
`--atlas-bringup-no-dram` flag and `--bringup-profile-kernel-cycles` compiled
each image through the registered Atlas-MLIR pipeline. All images use VMEM
only, have zero DMA instructions, and are at most 6,200 bytes in IMEM.

The committed [profiled model receipt](evidence/smolvla-expert-full-m50n720-profiled-model-v1.json),
[board manifest](programs/expert_full_m50n720/profiled-board-manifest.json),
and [diagnostic workload](programs/expert_full_m50n720/profiled-diagnostic-workload.json)
bind the exact image, staged full-VMEM, output, source fixture, and counter
window for every phase. The model receipt is a portable copy of the raw
profiler result: only its local state-export directory was replaced with
`null`, and the raw receipt SHA is retained in `state_export`.

Both model seeds (317 and 719) produced identical 174 phase receipts. Every
byte of the admitted 1 MiB VMEM was checked after each immutable upload and
program. All 174 output and post-phase full-VMEM hashes match the earlier
unprofiled model; the final full-VMEM SHA is
`bcae796aea2047f6726612e29389ee4eb5da85a00639f3dc31a96556e1860bea`.
The profile sums to 1,351,484 in-program DBG1 cycles and 218,624 retired
instructions. Full-program model cycles are 1,352,702. The model's full
program MXU0 and VPU busy duties are 86.29% and 92.27%; MXU1 is idle. These
are model estimates, not measured board utilization.

## Package and runner

The task's `TASK.md` records the exact pinned Python, model, and Atlas tool
paths. Rebuild the 174 profiled virtual programs and two-seed model state
export with [`generate_expert_full_layer_phases.py`](generate_expert_full_layer_phases.py)
and [`profile_expert_full_layer_phases.py`](profile_expert_full_layer_phases.py).
The model replay's `--export-state-dir` must be fresh and yields one exact
1 MiB prelaunch and postlaunch image per phase. Given those artifacts:

```sh
python3 examples/atlas/whole-model/package_expert_full_board_episode.py \
  --phase-dir "$PHASE_DIR" --state-dir "$STATE_DIR" \
  --compile-dir "$COMPILE_DIR" \
  --source-manifest examples/atlas/whole-model/programs/expert_full_m50n720/phase-manifest.json \
  --model-receipt "$MODEL_RECEIPT" --out-dir "$TMPDIR/expert-full-board-package"
python3 examples/atlas/whole-model/generate_connected_board_episode_tcl.py \
  "$TMPDIR/expert-full-board-package" --phases 1 \
  --out "$TMPDIR/expert-full-board-package/run-001.openocd.tcl"
python3 examples/atlas/whole-model/generate_connected_board_episode_tcl.py \
  "$TMPDIR/expert-full-board-package" --phases 2 \
  --out "$TMPDIR/expert-full-board-package/run-002.openocd.tcl"
python3 examples/atlas/whole-model/generate_connected_board_episode_tcl.py \
  "$TMPDIR/expert-full-board-package" \
  --out "$TMPDIR/expert-full-board-package/run-174.openocd.tcl"
```

The package is about 196 MB because it includes every expected 1 MiB
post-phase state. The first phase stages a deterministic full-VMEM image;
later host uploads contain only immutable source FP8 weight tiles, totaling
8,996,864 bytes. Numerical intermediates remain in VMEM between phases.
Program uploads total 875,192 bytes. The full-VMEM setup is debug
`initial_state`, not a logical inference activation transfer; measured
runtime transfer time remains unqualified until a physical runtime path is
measured.

The Tcl validates every package asset before `init`, checks SoC host identity,
backs up and verifies full VMEM plus the maximum overwritten IMEM, stops
Atlas, clears DBG0/DBG1/C01, uploads and verifies each exact input and image,
and polls for ECALL with a fixed bound. After every phase it verifies the
complete expected VMEM and reads in-program DBG1 cycles and C01 instructions.
It restores and verifies both backups before host resume. A failed stop or
restoration holds the host halted with the backup directory retained for
manual recovery. It never flashes, resets, uses DRAM/DMA, or programs FPGA.

The byte-level OpenOCD stub passed prefix-1, prefix-2, and full-174 runs,
plus wrong MISA, timeout, output corruption, partial staging, and failed
VMEM/IMEM restoration cases. Stub logs are synthetic and cannot be counted as
physical evidence.

## Physical run order

The laptop SoC USB reverse SSH tunnel must first be healthy, with the FT2232H
enumerated and no competing OpenOCD process. Then run the known passing
guarded K720 control and the connected 17-image head0 prefixes. For this MLP,
run prefix 1, then prefix 2, and only then the full 174-phase episode. Inspect
each phase result, backup/restore hashes, and host resume; stop after any
failure. The full episode can take substantial JTAG time because it verifies
1 MiB after every phase. A prefix is a diagnostic, not a full MLP result.

After a physical log exists, use
[`collect_connected_board_episode.py`](collect_connected_board_episode.py)
with the diagnostic workload, stage ID
`diagnostic.expert.0.mlp.m50n720`, and invocation zero. Its per-phase receipts
use the `atlas.dbg1_c00_delta32.v1` interval and retain VMEM intermediates.
They classify 1 MiB of debug initialization as `initial_state` and the
8,996,864 immutable weight bytes as `weights_in`, with IMEM, output
verification, control, and restore separate; positive-byte categories
require measured positive wall time. This diagnostic workload must not be
substituted for complete SmolVLA chunk coverage.
