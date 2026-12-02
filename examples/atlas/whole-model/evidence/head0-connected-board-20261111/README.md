# Physical connected head0 diagnostic

The Sophia Lake SoC passed a guarded, compiler-generated 17-image connected
head0 episode. Each phase retained numerical intermediates in the 1 MiB VMEM,
reported its in-program `DBG1/C00` cycle interval and `C01` retired
instructions, and matched the exact expected full-VMEM image. All 17 board
cycle and instruction counts equaled the pinned model. The sums are **151,417
DBG1 cycles** and **23,550 instructions**. The final full-VMEM SHA256 is
`c7acfc82c7d183dec3afa35ded74a5fc5dafcfe956fe5732880d474992854aaa`.

The one-image and two-image prefixes also passed. All three episodes verified
the original full 1 MiB VMEM and overwritten IMEM backup, restored both with
matching SHA256, and resumed the host. The exact backup and restore hashes,
log SHA256s, and byte counts are in
[restore-evidence.json](restore-evidence.json). Raw OpenOCD logs remain in the
managed board task's `.tmp` folder under the basenames in that file. The
previously passing profiled K720 control was rerun; its
[machine-readable receipt](k720-control.json) records the program, input,
output, counters, and restore evidence.

[receipts.json](receipts.json) contains the 17 physical per-phase receipts.
The [workload manifest](workload.json) intentionally names only this
diagnostic head and sets `source_paper_ready:false` and
`source_input_kind:synthetic_diagnostic`. Its quantization ID is the earlier
Atlas TorchAO E4M3/E8M0-116/122 diagnostic policy, **not** the separate fully
TorchAO-quantized SmolVLA chain ID. The [aggregate](aggregate.json) covers all
17 diagnostic phases. It records `complete_workload_target_cycles=151417`
for the diagnostic manifest and leaves `full_chunk_target_cycles=null`; it is
not a whole SmolVLA chunk latency or utilization claim.

The physical runner measured JTAG/debug episode time: 1 MiB deterministic
initial-state upload 33.250 s, later immutable inputs 1,144,152 B / 68.953
s, program uploads 94,268 B / 5.436 s, 17 full-VMEM output verifications
17,825,792 B / 324.920 s, control 3.165 s, and final VMEM/IMEM restoration
37.420 s. Full-VMEM backup took 44.160 s. These are debug transport times;
`inference_transfer_qualified` is false. The clock estimate near 50 MHz was
measured in an earlier read-only probe, not this episode, so the receipts do
not set `measured_atlas_hz` or infer physical kernel seconds. The SoC exposes
no physical MXU/VPU busy counters through this path; per-unit utilization
remains a model or FireSim measurement.
