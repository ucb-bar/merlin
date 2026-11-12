# Profiled patch Conv K768 bulk board candidate

This is an **offline-prepared, unexecuted** Sophia Lake SoC test. The
source-derived first32 patches × first32 filters × full K768 Conv image was
compiled by Merlin `--atlas-bringup-no-dram --bringup-profile-kernel-cycles`
through the registered optimized Atlas pipeline. It is 2,504 bytes, SHA-256
`72efc46ed94e0770e779d81bc3102554789f47bb4a5e044f2be1e2b2671ba1e2`,
with zero DMA/DRAM and under the 64 KiB IMEM limit. The [profiled fixture](fixtures/patch_virtual_k768_raw_strip_profiled/README.md)
records two exact full-VMEM model runs and an independent ordered target
oracle: 3,713 DBG1 interval cycles, 625 instret, and modeled MXU0/VPU busy
85.43%/91.10% of the complete interval.

The [preparer](prepare_compiled_patch_k768_raw_strip_profiled_bulk_board.py)
rechecks every captured source array, all 24 raw-strip/panel alias hashes,
TorchAO weight and BF16 bias staging, the independent ordered RTL output,
fresh compiler image/hash and profiling contract, selected RTL, model receipt,
and zero DMA. It emits source-bound `vmem-input.bin` and exact
`vmem-expected.bin` (77,824 bytes each), the 2,504-byte program, and a
[guarded bulk runner](board_runners/compiler_patch_k768_raw_strip_profiled/run.openocd.tcl).
OpenOCD hashes every asset before JTAG initialization.

The runner stops Atlas, verifies the host MISA and halted state, clears
DBG0/DBG1/C01, saves **77,832 VMEM bytes including two guards** and all
**2,504 overwritten IMEM bytes**, and verifies both backups against live
memory before writing. It stages and verifies the inputs and image, starts
at PC 0, polls at most 60 status reads for ECALL, checks 625 retired
instructions, DBG0 completion, a bounded in-program DBG1 cycle delta, every
byte of the expected VMEM payload, and both guards. It stops Atlas, restores
and verifies both backups, then resumes the host. A stop or restore failure
holds the host halted and leaves the uniquely named backup directory for
recovery; **do not automatically retry**. Require `RUN_RESULT=PASS` plus both
restore lines and `HOST_RESUME_RC=0`; OpenOCD's exit status alone is not a
test result. No flash, reset signal, FPGA path, or remote power action is used.

The [verification receipt](board_runners/compiler_patch_k768_raw_strip_profiled/verification.json)
records **13** offline fault scenarios and a real OpenOCD/Jim check that a
tampered program is rejected before JTAG initialization. These tests do not
establish a physical Conv result. The model checks all 1 MiB VMEM; the
physical runner saves/checks the admitted 77,832-byte window, so physical
out-of-window VMEM state remains unverified.

The present Sophia Lake FT2232H/WSL path has already passed a separate
32-byte bulk transport probe and a 72,712-byte K720 guarded restore. With
the SoC FT2232H attached, stage only this candidate's four assets to a
dedicated laptop WSL directory and compare their SHA-256 hashes:

```sh
ssh laptop 'mkdir -p atlas-jtag/conv-k768-profiled'
scp examples/atlas/whole-model/board_runners/compiler_patch_k768_raw_strip_profiled/{run.openocd.tcl,vmem-input.bin,vmem-expected.bin,imem-program.bin} \
  laptop:atlas-jtag/conv-k768-profiled/
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/conv-k768-profiled/run.openocd.tcl'
```

The DBG1 interval excludes JTAG upload/restore and final DBG1 write/ECALL.
It supports physical useful-MAC throughput; the MXU0/VPU busy fractions
remain model estimates because the current JTAG/USB path has not exposed
per-unit busy counters.

## Physical result, 2026-11-11

The profiled K768 image passed on Sophia Lake: DBG1 reported **3,713**
in-program cycles, C01 **625** retired instructions, all **77,824** expected
VMEM bytes and two guards matched, all **77,832 VMEM / 2,504 IMEM** backup
bytes were restored and verified, and the host resumed (`HOST_RESUME_RC=0`).
The task log is `.tmp/compiler-patch-k768-profiled-board-2026-11-11.log`,
SHA-256 `b8adb525ba26e8d23388b3957f67e8e01aa80c69113678073b91757a9071d56c`.
See [board profiling and TACIT results](BOARD_PROFILE_AND_TACIT_2026-11-11.md).
