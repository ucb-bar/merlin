# Prepared gate tile board runners

Three bounded [OpenOCD runners](board_runners/) are prepared **offline** from
the pinned TorchAO pretrained gate32 fixture and two-run `npu_model` receipts.
The cases are the MXU0 eight-panel stream, MXU1 eight-panel stream, and one
simultaneous MXU0/MXU1 pair. `board_executed=false` in each preparation
receipt; there are no board measurements for these three images.

| Case | Image | VMEM output | Saved VMEM including guards | Saved IMEM | Runner SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| `mxu0_8` | 464 B | 4,096 words | 4,610 words | 116 words | `aa7ebf4b4e83465a520df91026cd696538b3c8d8ddb39bb31ff685eca0416d3d` |
| `mxu1_8` | 464 B | 4,096 words | 4,610 words | 116 words | `2411564f96120c6d6bc87fc6e62d2a9d2d47b59a3ef886a7367c8291f7cde51a` |
| `mixed_pair` | 192 B | 1,024 words | 1,538 words | 48 words | `7dd0da968b100de49d6bb36f875940886072608482969e82c519057e48117f71` |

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
and resume if Atlas has stopped and both memories have been restored. If stop
or either restoration fails, the runner reports
`HOST_HELD_HALTED_FOR_RECOVERY=1` and leaves the host halted. OpenOCD can exit
successfully after a Tcl failure, so the
`RUN_RESULT` line is the result to inspect when physical tests resume.

`dry_run_gate32_runner.tcl` stubs OpenOCD completely in memory. The committed
[verification receipt](board_runners/verification.json) records all **18**
dry-runs: each runner's pass case, a corrupted first output, an ECALL timeout,
an Atlas stop failure, a VMEM restore failure, and an IMEM restore failure.
The first three scenarios restored every saved memory word and resumed the
stub host. The unsafe cleanup scenarios kept the host halted and reported
`RUN_RESULT=FAIL`. The dry-runs exercise Tcl control flow and cleanup, not
board timing.

Reproduce the preparation and dry-runs with
`verify_gate32_runner_dryrun.py`, passing the pinned `panel.npz` and
`receipt.json`, matching `--atlas-source`/`--atlas-bin`, and a fresh task-local
`--out-dir`. The script regenerates and byte-compares all committed preparation
receipts, binaries, and runners before running the 18 Tcl scenarios. It
never opens USB or JTAG.
