# Connected SmolVLA head-0 board episode

This episode runs all 50 expert query rows against all 163 source K/V keys for
head 0 in **17 connected Merlin/Atlas-MLIR images**. Q, K, and V producers run
on Atlas; the host stages only the initial state and later immutable captured
inputs, FP8 weights, masks, and RoPE constants. Numerical intermediate values
remain in VMEM between phases. The two attention output blocks are retained in
VMEM. Each image fits the safe 64 KiB IMEM limit; the episode stays within the
safe 1 MiB VMEM limit and uses no target DRAM or DMA.

The board package is built by
[`run_head0_all_queries.sh`](run_head0_all_queries.sh) with
`BOARD_PACKAGE_DIR` set to a **fresh** task-local `.tmp` directory. That mode
recompiles every virtual source through Merlin's single
`--atlas-bringup-no-dram --bringup-profile-kernel-cycles` route and the
registered Atlas-MLIR pipeline. It then runs two seeded full-VMEM model chains,
freezes each profiled program, initial state, immutable phase upload, expected
post-phase 1 MiB VMEM image, and model receipt, and hashes them into
`manifest.json`. The generated package's source-model revision and compiler
hashes are in `model_receipt.json`. The BF16 softmax still lacks an independent
bit-exact oracle; its pack, mask, padded lanes, PV arithmetic, and FP32 drift
are checked as described in the [offline head-0 receipt](fixtures/attention_head0_all_queries/README.md).

At the 2026-11-11 offline checkpoint, all 17 profiled one-flag images passed
two seeded model replays. Their summed DBG1 intervals are **151,417 target
cycles**, summed C01 instructions **23,550**, and largest image **11,184
bytes**. Every post-phase full-VMEM SHA and the final target SHA match the
earlier unprofiled connected chain. The package has **94,268 program upload
bytes**, **1,144,152 later immutable-input bytes**, and a 1 MiB deterministic
initialization image. Prefix-1, prefix-2, and full-17 Tcl runners passed nine
offline stub cases total, including timeout, output corruption, partial
staging, and failed VMEM/IMEM restoration. **No connected physical board run
has occurred.**

Set `MODEL_ROOT` to the pinned npu-model checkout, `PYTHON_BIN` to the
environment containing Merlin and Atlas dependencies, and `ATLAS_BIN` to the
pinned Atlas-MLIR build. The task's `TASK.md` records the exact local paths.
Then reproduce with:

```sh
export PRIMARY_TASK="$TASK_DIR"
: "${MODEL_ROOT:?set the pinned npu-model checkout}"
: "${PYTHON_BIN:?set the pinned Python executable}"
: "${ATLAS_BIN:?set the pinned Atlas-MLIR bin directory}"
export ATLAS_SOURCE="$TASK_DIR/atlas-mlir"
export PYTHONPATH="$TASK_DIR/merlin/src"
export OUT_DIR="$TMPDIR/head0-profiled"
export BOARD_PACKAGE_DIR="$TMPDIR/head0-board-package"
bash examples/atlas/whole-model/run_head0_all_queries.sh
python3 examples/atlas/whole-model/generate_connected_board_episode_tcl.py \
  "$BOARD_PACKAGE_DIR" --phases 1 --out "$BOARD_PACKAGE_DIR/run-01.openocd.tcl"
python3 examples/atlas/whole-model/generate_connected_board_episode_tcl.py \
  "$BOARD_PACKAGE_DIR" --phases 2 --out "$BOARD_PACKAGE_DIR/run-02.openocd.tcl"
python3 examples/atlas/whole-model/generate_connected_board_episode_tcl.py \
  "$BOARD_PACKAGE_DIR" --out "$BOARD_PACKAGE_DIR/run-17.openocd.tcl"
```

The runner generator reconstructs each staged full-VMEM hash from the previous
phase's expected output plus exact word-aligned host uploads. A prefix runner
is a **diagnostic**, not a complete head result. The full runner must execute
every phase in order. The Tcl backs up and verifies the entire admitted VMEM
and the maximum overwritten IMEM extent before the first write; it clears
DBG0/DBG1/C01, uploads and verifies each declared asset, launches at PC 0,
polls ECALL with a fixed limit, verifies the full post-phase VMEM, and records
DBG1 cycles and C01 instructions. It restores and verifies both backups before
resuming the host. If stopping Atlas or restoration fails, it holds the host
halted and leaves backup files on the laptop. Do not auto-retry that state.

## Physical order

1. Check that `ssh laptop` works, Windows lists the SoC FT2232H (`0403:6010`),
   WSL `lsusb` sees it, and no other OpenOCD process is active. Stop before
   JTAG if any check fails.
2. Re-run a known passing guarded single-image control, such as the
   [profiled K720 gate](COMPILER_GATE32_K720_PROFILED_BOARD_RUNNER.md).
3. Run the one-image Q prefix, then the two-image Q→K transition, then all
   17 images. Inspect `RUN_RESULT=PASS`, `HOST_RESUME_RC=0`, restoration, and
   the expected phase count after each; stop on the first failure.

Transfer a fresh package to a **new** WSL directory through the laptop SSH
alias. `run-01`, `run-02`, and `run-17` refer to files inside that directory:

```sh
ssh laptop 'test ! -e atlas-jtag/head0-connected-20261111 && mkdir -p atlas-jtag/head0-connected-20261111'
tar -C "$BOARD_PACKAGE_DIR" --exclude=.tmp-dryrun -cf - . | \
  ssh laptop 'tar -xf - -C atlas-jtag/head0-connected-20261111'
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec sh -c \
  "openocd -f /home/*/atlas-jtag/sophialake-soc-jtag.cfg \
  -f /home/*/atlas-jtag/head0-connected-20261111/run-01.openocd.tcl"' \
  | tee "$TMPDIR/head0-prefix-01-board.log"
```

Repeat the last command for `run-02` and `run-17` only after the preceding
receipt passes. OpenOCD can exit with status zero after a Tcl error, so the
`RUN_RESULT` line and restoration evidence decide success. No flash, reset
signal, FPGA programming, or remote power action is used.

The first phase intentionally initializes the full 1 MiB VMEM to permit exact
full-state checks. Its measured time is **debug setup**, not a necessary
inference activation transfer. The later host uploads currently contain a
mix of weights, captured activations, masks, and constants; they are reported
as `unclassified_input` with `inference_transfer_qualified: false`. Program,
output verification, control, backup, and restoration times are recorded
separately. This debug episode cannot by itself establish whole-model latency.

Once a physical `run-17` log exists, use
[`collect_connected_board_episode.py`](collect_connected_board_episode.py)
with the shared SmolVLA workload manifest, stage ID, and configuration ID. It
requires the OpenOCD banner, JTAG/MISA evidence, every phase's PASS/output
hash/counter lines, verified restoration, and host resume before producing
`atlas.smolvla.measurement.v1` receipts. Its `input_sha256` is the staged full
VMEM immediately before each phase; `window_id` is
`atlas.dbg1_c00_delta32.v1`, the interval between the compiler's two C00
snapshots.
