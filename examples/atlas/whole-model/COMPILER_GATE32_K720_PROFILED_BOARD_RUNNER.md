# Profiled compiler K720 board candidate

This is a **separate offline-prepared, unexecuted** Sophia Lake SoC runner for
the source-derived SmolVLA gate M32×N32×K720 tile. It compiles through
Merlin's `--atlas-bringup-no-dram --bringup-profile-kernel-cycles` and the
registered Atlas `--atlas-compile=program-size-limit-bytes=65536
profile-kernel-cycles=true` pipeline. The 2,360-byte image has SHA-256
`179c2211dc2782edfa8e6ed28cadf342aa62e5bb0ac3e0de47c3bea0c481f023`,
zero DMA, no DRAM boundary, and the same source-derived VMEM input/output as
the [unprofiled K720 case](COMPILER_GATE32_K720_BULK_BOARD_RUNNER.md).

The unprofiled bulk probe and K720 runner **passed on the board** on
2026-11-11: exact 72,704-byte staged/expected window, 583 hardware retired
instructions, 72,712 VMEM and 2,336 IMEM bytes restored, host resumed. The
unprofiled physical log SHA-256 is
`644902f36b7131b4d00d2fdef1b375b10117aa34cbc90fb4a2f61e0fccca80e6`.
The profiled image below is distinct and has not yet been physically run.

The [pinned profiled model receipt](fixtures/gate_virtual_k720_profiled/model_receipt.json)
contains two identical full 1 MiB VMEM runs with the independent ordered
MXU0/VPU output oracle: **3,575 in-program cycles** published to DBG1/C11,
589 retired instructions in C01, 3,582 total simulation cycles, DBG0
completion `1`, and zero DMA. The output and full-VMEM hashes equal the
unprofiled case. The compiler starts its C00 interval in the program and
publishes the modulo-2^32 delta after scheduled work completes. That
interval ends before the DBG1 write and ECALL; compare physical DBG1 to the
model's 3,575-cycle interval, not to total simulation cycles. The runner
checks that DBG1 is in `(0, 1,000,000]` and prints the measured value; it
does not require exact cycle equality because physical stalls may differ.

The [profiled preparer](prepare_compiled_gate32_k720_profiled_board.py)
recompiles the source and checks the instrumented image, receipt contract,
RTL, source layout, model result, and program hash. The
[profiled runner](board_runners/compiler_gate32_k720_profiled_bulk/run.openocd.tcl)
hashes its three assets before JTAG init. It uses the same previously
qualified bulk VMEM transport: stop Atlas; save and verify 72,712 VMEM bytes
including guards and 2,360 IMEM bytes; stage and verify the source-derived
inputs/image; bound ECALL polling; require DBG0 completion `1`, 589 C01
retirements, a nonzero DBG1 cycle delta, the exact entire 72,704-byte
post-run VMEM window and guards; stop, restore, and verify both backups;
resume the host. Backups remain in a fresh
`.tmp/gate-k720-profiled-<time>-<pid>` directory on laptop WSL. A failed
stop or restore leaves the host halted with
`HOST_HELD_HALTED_FOR_RECOVERY=1`. Do not retry then. No flash, reset
signal, FPGA path, DRAM, DMA, or remote power action is used.

The [offline verification receipt](board_runners/compiler_gate32_k720_profiled_bulk/verification.json)
records a fresh compiler/model replay, 13 runner fault scenarios, and a real
OpenOCD/Jim preflight that rejected a tampered profiled image before JTAG
initialization. The model checks all 1 MiB VMEM bytes, while the physical
runner only saves and checks its admitted 72,712-byte window. Physical
out-of-window VMEM remains unmeasured.

Keep these assets in their **own laptop directory** so the 2,360-byte
profiled image cannot overwrite the 2,336-byte unprofiled package:

```sh
ssh laptop 'mkdir -p atlas-jtag/profiled-k720'
scp examples/atlas/whole-model/board_runners/compiler_gate32_k720_profiled_bulk/{run.openocd.tcl,vmem-input.bin,vmem-expected.bin,imem-program.bin} laptop:atlas-jtag/profiled-k720/
```

With the SoC FT2232H attached to WSL and no other OpenOCD process active,
run the exact staged script:

```sh
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/profiled-k720/run.openocd.tcl'
```

Require `RUN_RESULT=PASS`, `PROFILE_COMPLETION_DBG0`, `ATLAS_KERNEL_CYCLES`,
`ATLAS_INSTRET_RAW=589`, both restore lines, and `HOST_RESUME_RC=0` in the
log. OpenOCD's process exit code alone is insufficient.

## Physical result, 2026-11-11

The distinct profiled image passed on Sophia Lake: DBG1 reported **3,575**
in-program cycles, C01 **589** retired instructions, all **72,704** expected
VMEM bytes and two guards matched, all **72,712 VMEM / 2,360 IMEM** backup
bytes were restored and verified, and the host resumed (`HOST_RESUME_RC=0`).
The task log is `.tmp/compiler-gate32-k720-profiled-board-2026-11-11.log`,
SHA-256 `ab224741a196d88bfe62f7f7dfe57751adcabbb4e2234eea49f1c59871962093`.
See [board profiling and TACIT results](BOARD_PROFILE_AND_TACIT_2026-11-11.md)
for the distinction between measured useful throughput and modeled busy duty.
