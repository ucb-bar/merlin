# Profiled source gate K720 image

Merlin compiled the same source-derived M32×N32×K720 gate virtual IR as
`fixtures/gate_virtual_k720`, adding
`--bringup-profile-kernel-cycles` under `--atlas-bringup-no-dram`.
The registered Atlas pipeline includes
`profile-kernel-cycles=true` after its 64 KiB program size limit.

The [program](program.bin) is 2,360 bytes, SHA-256
`179c2211dc2782edfa8e6ed28cadf342aa62e5bb0ac3e0de47c3bea0c481f023`.
The [compiler receipt](compile_receipt.json) pins the selected RTL,
instrumentation contract, and zero DMA/DRAM. The
[pinned model receipt](model_receipt.json) covers two identical seeded full
1 MiB VMEM runs, independent ordered MXU0/VPU output, and zero DMA. Each run
produced 3,582 total model cycles, **3,575 in-program cycles in DBG1/C11**,
589 retired instructions in C01, and DBG0 completion `1`. The full VMEM and
output hashes exactly match the unprofiled 2,336-byte K720 image. The six
extra instructions measure and publish cycles; the DBG1 interval ends before
the final DBG1 write and ECALL, so it differs from total model cycles.

To reproduce the compile with a pinned Atlas build, run from Merlin's root:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --bringup-profile-kernel-cycles \
  --workload smolvla-gate32-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output "$TMPDIR/profiled-gate-k720" --json
```

The [profiled bulk board runner](../../COMPILER_GATE32_K720_PROFILED_BOARD_RUNNER.md)
is prepared separately. This fixture has **not** been run on the physical
board.
