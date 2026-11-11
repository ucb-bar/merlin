# Compiler K720 bulk board result

This Sophia Lake SoC test **passed on 2026-11-11** for the
source-derived pretrained SmolVLA gate M32×N32×K720 tile. Merlin's
`--atlas-bringup-no-dram` mode and the registered optimized Atlas pipeline
emit a 2,336-byte image, SHA-256
`cb377d8e3d7a73ea560cad3040b9c7afdf61862449ebc49b3eb6d9b777faf0f3`.
It uses 23 distinct source panels (the final K16 is padded), no DMA or DRAM,
and fits the practical 64 KiB IMEM cap and 1 MiB VMEM. The
[pinned model receipt](fixtures/gate_virtual_k720/model_receipt.json) reports
two exact independent ordered arithmetic and full-VMEM runs, 3,576 compute
cycles, 583 retired instructions, and MXU0/VPU engine busy fractions of
85.49%/87.39%. These are modeled engine busy fractions, not measured board
occupancy or physical upload latency.

The [preparer](prepare_compiled_gate32_k720_bulk_board.py) checks source
array hashes, the registered one-flag compiler output, selected RTL revision,
zero DMA, exact model image, source layout, and independent expected output.
It emits three hashed binary assets alongside the
[bulk runner](board_runners/compiler_gate32_k720_bulk/run.openocd.tcl):
72,704 staged VMEM bytes, 72,704 expected post-run VMEM bytes, and 2,336 IMEM
bytes. Each asset is rehashed by OpenOCD before JTAG initialization.

The runner first stops Atlas, checks the host MISA and halted status, clears
the retired-instruction counter, and saves **72,712 VMEM bytes including both
guards** and all **2,336 overwritten IMEM bytes** with OpenOCD `dump_image`.
It verifies each backup against live memory *before* staging. It then uses
`load_image` and `verify_image` for the source payload and program. After a
bounded 60-read ECALL poll it requires 583 hardware retired instructions,
verifies the entire source-derived post-run VMEM window and both guards, stops
Atlas, restores both backups, verifies the restores, and resumes the host.
Every backup remains in a uniquely named `.tmp/gate-k720-<time>-<pid>`
directory on the OpenOCD host for recovery. A failed stop or restore leaves
the host halted and prints `HOST_HELD_HALTED_FOR_RECOVERY=1`; do not retry in
that state. Always require the `RUN_RESULT=PASS` line, since OpenOCD can exit
with status zero after a test failure. No flash, reset signal, FPGA path, or
remote power action is used. The runner initializes the used memory window
before each run; it does not perform a full-chip reset.
The model checks all 1 MiB of VMEM for out-of-window writes, but the physical
runner saves and checks only the admitted 72,712-byte window; it does not
physically verify the other VMEM bytes.

The [32-byte bulk probe](board_runners/compiler_gate32_k720_bulk/probe_bulk.openocd.tcl)
is the first physical step. It saves and verifies eight VMEM words, writes
their saved bytes back through `load_image`, verifies them, restores them,
then resumes the host. If its bulk restore fails, it attempts an eight-word
`mww` fallback and verifies each word. The probe also retains its backup.
This establishes the SoC VMEM transport behavior on the present FT2232H/WSL
path before committing to the larger save and restore.

Offline verification regenerated each asset from the source fixture and a
fresh one-flag compile, compared it byte for byte with the committed asset,
passed **11** K720 runner fault scenarios and **6** bulk-probe scenarios,
and confirmed that real OpenOCD rejects a tampered program image before
opening JTAG. The [verification receipt](board_runners/compiler_gate32_k720_bulk/verification.json)
contains the scenario log hashes. The offline checks alone did not establish
bulk transport behavior on the physical SoC.

The 32-byte bulk probe printed `RUN_RESULT=PASS`, verified its backup and
bulk transport, restored the eight saved words without fallback, and resumed
the host. The subsequent K720 run printed `RUN_RESULT=PASS`: **583 hardware
retired instructions** matching the pinned model, all **72,704 expected VMEM
payload bytes** and two guards matched, all **72,712 VMEM and 2,336 IMEM
backup bytes** were restored and verified, and the host resumed. The logs
are in the task's `.tmp/atlas-bulk-transport-probe-2026-11-11.log` (SHA-256
`0065d29751ae6d2c25d53080cea2f7599ceec12bb09514d2729c323c7ea9daca`)
and `.tmp/compiler-gate32-k720-bulk-board-2026-11-11.log` (SHA-256
`644902f36b7131b4d00d2fdef1b375b10117aa34cbc90fb4a2f61e0fccca80e6`).
OpenOCD printed working-area warnings but completed each verification and
restore. The unprofiled image has no in-program kernel-cycle measurement;
the 3,576 cycles above remain a model figure.

With the FT2232H attached to laptop WSL and no other OpenOCD process active,
stage the exact four K720 files and the probe from garden:

```sh
scp examples/atlas/whole-model/board_runners/compiler_gate32_k720_bulk/{run.openocd.tcl,vmem-input.bin,vmem-expected.bin,imem-program.bin,probe_bulk.openocd.tcl} laptop:atlas-jtag/
```

Run the probe first and require `RUN_RESULT=PASS` with `HOST_RESUME_RC=0`:

```sh
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/probe_bulk.openocd.tcl'
```

Only after that result, run K720 and require `RUN_RESULT=PASS`, both
`VMEM_RESTORED` and `IMEM_RESTORED`, and `HOST_RESUME_RC=0`:

```sh
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/run.openocd.tcl'
```

The unprofiled compiler image has no in-program cycle snapshots. Atlas's
cycle counter runs even while stopped, so a JTAG bracket would include USB
and debugger delay. The runner reports hardware retired instructions but
labels board kernel cycles unavailable. A compiler-generated profiled image
can later set `profile_cycles=1` and publish an in-program cycle delta to
DBG1; that is a distinct image requiring its own model and board receipt.

OpenOCD documents the semantics of
[`dump_image`, `load_image`, and `verify_image`](https://openocd.org/doc/html/General-Commands.html#Image-loading-commands).
