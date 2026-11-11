# Guarded profiled head-0 attention slice

This is an **offline-prepared, unexecuted** Sophia Lake SoC test for the first
32 queries of pretrained SmolVLA head 0. It uses all 163 masked keys and both
32-column PV halves. The Q BF16, K FP8, V FP8, and mask tensors are captured
from the source model and staged as test inputs. This runner does **not**
execute the upstream Q/K/V projections or the second 18-query attention call.
The separate retained-Core [full head-0 model chain](../../fixtures/attention_head0_all_queries/README.md)
covers those producer connections offline.

Merlin's `--atlas-bringup-no-dram --bringup-profile-kernel-cycles` route
compiles the source-bound resident virtual program with the registered Atlas
pipeline. The 2,112-byte profiled image has SHA-256
`fd4dd8452f5d846e16d842765eb41679ed804eeeba8e107227be58311be4f725`.
It fits the 64 KiB practical IMEM cap and 1 MiB VMEM, and contains no DMA or
DRAM boundary. The admitted resident input/output window is VMEM byte offsets
`0x84000..0x93800`: 63,488 contiguous bytes. The runner saves 63,496 bytes
including both adjacent guard words and all 2,112 overwritten IMEM bytes.

Two pinned RTL-numerics model seeds ran both the unprofiled and profiled
compiler images on the same source staging. The two images produced identical
full 1 MiB VMEM states, and the resident window matched the frozen independent
P/PV target. The profiled model reported DBG1/C11 **6,305** in-program cycles,
C01 **527** retired instructions, and DBG0 completion 1. The unprofiled
registered image took 6,306 total model cycles and 521 instructions. The
[model receipt](model_receipt.json) and [preparation receipt](preparation.json)
bind these results to source, program, target, memory bounds, and selected RTL.

The target's mask and padded probabilities are zero. FP8 probability pack and
both MXU1 PV halves are checked against independent target arithmetic; BF16
softmax probabilities have bounded FP32 drift and mask checks, but **no
independent bit-exact RTL softmax oracle**. The physical runner compares the
entire 63,488-byte resident output window to this frozen target, not just the
final PV tile. It cannot physically prove that no byte outside its backed-up
window changed; the pinned model checks all 1 MiB.

The [runner](run.openocd.tcl) hashes all input/expected/program assets before
JTAG initialization. It checks host MISA and Atlas halt status, stops Atlas,
clears DBG0/DBG1/C01, backs up and verifies VMEM/IMEM, stages and verifies the
inputs/program, starts at PC 0, and polls ECALL for at most 60 status reads.
It checks C01, DBG0, the DBG1 in-program cycle delta, the full expected VMEM
window, and guards. After stopping Atlas, it restores and verifies both
backups before resuming the host. Backups remain in a unique `.tmp` directory
on the OpenOCD host for recovery. A stop or restore failure holds the host
halted and prints `HOST_HELD_HALTED_FOR_RECOVERY=1`; do not retry in that
state. The physical result is `RUN_RESULT=PASS`, not OpenOCD's process status.
No flash, reset signal, FPGA path, or remote power action is used.

The [offline verification receipt](verification.json) confirms a fresh
one-flag compilation and model replay reproduced every committed asset, and
12 Tcl scenarios passed: success, wrong MISA/status, zero instruction/cycle
counter, output corruption, bounded timeout, partial stage, backup failure,
stop failure, and independent VMEM/IMEM restore failures.

From a garden task's Merlin root, after checking the SoC FT2232H is attached
to laptop WSL and no other OpenOCD process is active:

```sh
ssh laptop 'mkdir -p atlas-jtag/attention-q0-n64-profiled'
scp examples/atlas/whole-model/board_runners/attention_q0_n64_profiled/{run.openocd.tcl,vmem-input.bin,vmem-expected.bin,imem-program.bin} \
  laptop:atlas-jtag/attention-q0-n64-profiled/
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/attention-q0-n64-profiled/run.openocd.tcl'
```

The bulk transport probe already passed physically in the primary task. A
physical run of this attention image passed on 2026-11-11: DBG1 reported
**6,305** in-program cycles, C01 **527** retired instructions, all **63,488**
expected VMEM bytes and two guards matched, **63,496 VMEM / 2,112 IMEM**
backup bytes were restored and verified, and the host resumed
(`HOST_RESUME_RC=0`). The primary task log is
`.tmp/attention-q0-n64-profiled-board-2026-11-11.log`, SHA-256
`b8ece8ae2d28353a2a8e87de064489a80f67df8a0fa6ec17f6d296d51bc5200b`.
See [board profiling and TACIT results](../../BOARD_PROFILE_AND_TACIT_2026-11-11.md).
