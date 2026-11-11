# Profiled compiler gate K32 board runner

This guarded runner **passed on Sophia Lake on 2026-11-11**. It tests the same pretrained SmolVLA gate K32 tile as the
unprofiled [board PASS](../../COMPILER_GATE32_K32_BOARD_RUNNER.md), using the
Merlin `--atlas-bringup-no-dram --bringup-profile-kernel-cycles` route. The
registered Atlas pipeline generates a 188-byte image with an in-program C00
cycle snapshot. The image SHA-256 is
`ed63e3e00061fb15e27f9ccbf2c3fcdf61b9979dbd24db7f1b07538d466bfaf6`.
The pinned model ran it twice with exact 1 MiB VMEM results and zero DMA or
DRAM: DBG1/C11 interval 474 cycles, C01 retired count 46, DBG0 completion 1.

The runner saves and readback-restores 1,282 VMEM words, including two guards,
and all 47 overwritten IMEM words. It preflights the host MISA and Atlas halt
state, verifies staged operands and image, polls ECALL for at most 60 reads,
checks DBG0 completion, the DBG1 cycle interval, retired instructions, all
512 BF16 output words, and both guards. It stops Atlas before restoration and
resumes the host only after verified VMEM and IMEM restoration. A stop or
restore failure holds the host halted for recovery. It does not reset or flash
the board.

The [preparation](preparation.json) and [verification](verification.json)
receipts bind the source, binary, compiler, model, memory bounds, and ten
offline Tcl scenarios, including zero cycle and zero instruction counters.
The physical run reported **474 in-program cycles**, **46 retired
instructions**, exact 512 BF16 output words and both guards, verified
restoration of 1,282 VMEM and 47 IMEM words, host resume, and
`RUN_RESULT=PASS`. Both counter values match the pinned model. The log is in
the task's `.tmp/compiler-gate32-k32-profiled-board-2026-11-11.log` (SHA-256
`1576e1e42ca7882d0a450c21d91f195e65c3b322b5c2f8fb1fdb408f0a8b402b`).
The 474-cycle interval starts at the compiler-inserted C00 read and ends
before the final DBG1 write and ECALL. It excludes JTAG upload, readback,
and restore time. The actual physical result comes from `RUN_RESULT=PASS`,
not OpenOCD's process exit status alone.

With the SoC FT2232H attached to laptop WSL, stage and run from garden:

```sh
scp examples/atlas/whole-model/board_runners/compiler_gate32_k32_profiled/run.openocd.tcl \
  laptop:atlas-jtag/run-compiler-gate32-k32-profiled.openocd.tcl
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/run-compiler-gate32-k32-profiled.openocd.tcl'
```
