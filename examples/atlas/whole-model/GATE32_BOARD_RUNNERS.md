# Prepared gate tile board runners

Three bounded [OpenOCD runners](board_runners/) are prepared **offline** from
the pinned TorchAO pretrained gate32 fixture and two-run `npu_model` receipts.
The cases are the MXU0 eight-panel stream, MXU1 eight-panel stream, and one
simultaneous MXU0/MXU1 pair. `board_executed=false` in each preparation
receipt; there are no board measurements for these three images.

| Case | Image | VMEM output | Saved VMEM including guards | Saved IMEM | Runner SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| `mxu0_8` | 464 B | 4,096 words | 4,610 words | 116 words | `1174bbcc44c45c4b567d803acb50b0ca20da34b80dbd5b33c7dbbd510a386360` |
| `mxu1_8` | 464 B | 4,096 words | 4,610 words | 116 words | `bcc44a87f7671d25382de30ec0653e618e544f225cb8aae988aea7e8ed315163` |
| `mixed_pair` | 192 B | 1,024 words | 1,538 words | 48 words | `e89ac9d07e2d4b2693d73ee4c440f3985ca73703ddc7317dbf249ba599e10def` |

`prepare_gate32_reversible_runner.py` checks the fixture and its receipt,
source, emitted image, selected RTL revision, model receipt and two identical
model samples against pinned SHA-256 values. It checks exact independent
output oracles, the 64 KiB practical image cap, conservative 1 MiB VMEM cap,
zero DMA, and final ECALL before emitting a `board_ready=true` script into a
fresh task-local `.tmp` directory.

Each runner checks the host MISA and prior Atlas halt status, stops Atlas,
clears debug counters, then saves the full VMEM fixture window plus two guards
and every IMEM word it will overwrite. It stages and reads back both FP8
inputs and all image words, polls completion at most 60 times, checks all BF16
output words and guards, stops Atlas, restores and checks every saved VMEM and
IMEM word, and resumes the host. The failure path attempts stop, restoration,
and resume as well. OpenOCD can exit successfully after a Tcl failure, so the
`RUN_RESULT` line is the result to inspect when physical tests resume.

`dry_run_gate32_runner.tcl` stubs OpenOCD completely in memory. The committed
[verification receipt](board_runners/verification.json) records all **nine**
dry-runs: each runner's pass case, a corrupted first output, and an ECALL
timeout. All scenarios restored every saved VMEM and IMEM word and resumed the
stub host; corrupted output and timeout produced `RUN_RESULT=FAIL` after
cleanup. The dry-runs exercise Tcl control flow and cleanup, not board timing.

Reproduce the preparation and dry-runs with
`verify_gate32_runner_dryrun.py`, passing the pinned `panel.npz` and
`receipt.json`, matching `--atlas-source`/`--atlas-bin`, and a fresh task-local
`--out-dir`. The script regenerates and byte-compares all committed preparation
receipts, binaries, and runners before running the nine Tcl scenarios. It
never opens USB or JTAG.
