# Atlas SmolVLA cross-system measurement contract

Use this contract to combine **compiler-generated** phase measurements from
the Sophia Lake board, FireSim U250, and `npu_model`. The aggregator is
[`aggregate_measurements.py`](aggregate_measurements.py). The source capture,
quantization, binary, input, and output hashes identify comparable work.

The workload manifest declares every stage, invocation, and phase in one
50-action SmolVLA chunk. Its stage list must come from the pinned complete
model graph, including vision and text prefix, all ten flow steps, cache
banking, and action decode. A diagnostic with one attention head or one MLP
cannot be used as the complete workload manifest.

```json
{
  "schema": "atlas.smolvla.workload.v1",
  "model_revision": "lerobot/smolvla_base@<pinned-commit>",
  "quantization_id": "<hash-or-version-of-supported-Atlas-quantization>",
  "workload_scope": "diagnostic",
  "stages": [
    {"id": "expert.0.mlp", "invocations": 10, "phases": ["gate.0", "down.0"]}
  ]
}
```

The example phase list is illustrative. The actual 174-image MLP needs all
174 phase IDs in their execution order. `invocations` counts actual source
calls, not an assumed repetition of one measurement. A diagnostic can report
`complete_workload_target_cycles` when every declared slot is measured, but
its `full_chunk_*` fields stay `null`. The `action_chunk` scope requires the
pinned source contract hash and complete 1/10/1 prefix, flow, and action
schedule. A complete-chunk total is produced only when every declared
`(stage, invocation, phase)` has an independently validated receipt in the
same backend, memory scenario, and configuration. Missing slots remain
explicit and the total stays `null`.

[`derive_workload.py`](derive_workload.py) reads a captured SmolVLA
`session_contract.yaml` and creates the three complete-stage entries with
source counts 1/10/1. It requires an explicit Atlas quantization ID. By
default each stage has one `complete` phase, which may be filled only by a
source-equivalent entire stage run. A JSON `--phase-map` can replace those
with a proven, ordered compiler phase schedule. A standalone head or MLP
diagnostic is never a substitute for `flow_denoise.complete`. The derived
manifest retains the source contract hash, input kind, and `paper_ready`
status. The summary repeats these fields, so a synthetic source session
remains marked as synthetic even if every declared phase eventually runs.
The derived workload has `workload_scope: "action_chunk"`; standalone head,
gate, and MLP manifests use `workload_scope: "diagnostic"`.

Each receipt uses `atlas.smolvla.measurement.v1` and includes:

- `stage_id`, zero-based `invocation`, `phase_id`, `backend`,
  `memory_scenario`, and `configuration_id` (which identifies the board and
  transfer method, FireSim bitstream and DDR3 parameters, or model revision),
  `memory_path_id` naming the actual target-to-memory route, and `window_id`
  naming the exact cycle-counter boundaries;
- matching `model_revision` and `quantization_id`, plus lowercase SHA-256
  `program_sha256`, `input_sha256`, and `output_sha256`;
- `output_validated: true`, `target_cycles`, `instret`,
  `vmem_high_water_bytes`, `imem_bytes`, `dram_bytes`, and `dma_bytes`;
- optional `transfers` categories `initial_state`, `unclassified_input`,
  `activation_in`, `weights_in`, `imem_in`, `output_out`, `control`, and
  `restore`, each with `bytes` and `seconds`;
- for FireSim or model profiling, optional `occupancy.bins` of eight
  nonnegative target-cycle counts;
- optional `work.mxu0` and `work.mxu1` with `useful_macs` and
  `peak_macs_per_cycle`, and `work.vpu` with `valid_lane_ops` and
  `peak_lane_ops_per_cycle`. Every declared peak must also say
  `peak_basis: "structural_nominal"` or `"measured_calibrated"`; the latter
  requires `peak_evidence_sha256`. An unknown peak stays absent rather than
  being guessed. An omitted work count is unknown, not zero; report an
  explicit zero only when the phase has been counted and the unit did no
  useful work.

For full graphs, prefer `vpu_operation_classes` over a mixed VPU lane total.
Each class (for example `bf16_mul`, `bf16_tanh`, `fp8_pack`, `row_sum`) has
`useful_operations`, a stable `counting_basis`, optional `issued_operations`,
and an optional qualified `peak_operations_per_cycle` with the same
`peak_basis`/`peak_evidence_sha256` rules. A reduction's scalar tree work,
converted elements and elementwise lanes are different counting bases.
Incompatible bases under one class name are rejected. Unknown throughput
stays null. A missing class in a phase is unknown, not an inferred zero;
explicit zeros are needed to qualify a complete-interval fraction.

The summary reports each VPU class separately, dividing summed work by
the summed target cycles and its qualified peak. It does not average phase
percentages or collapse unlike operations into one VPU percentage. Its
`mac_utilization` exposes MXU0, MXU1 and aggregate installed-MXU capacity
explicitly; aggregate capacity is unknown unless both units' counts and
compatible peak bases are qualified. Work absent from runtime receipts
cannot be filled by assuming a static source census was executed.

The histogram index is
`(MXU0 computeBusy ? 1 : 0) + (MXU1 computeBusy ? 2 : 0) +
(VPU busy ? 4 : 0)`. All bins must be measured over the same Atlas execution
window and sum exactly to `target_cycles`. The summary reports each unit,
pairwise overlap, triple overlap, and any-unit duty. The busy fractions describe engine
duty, including stalls. Report **useful MACs per target cycle** and valid VPU
lane work separately, with peaks taken from the elaborated unit geometry.
The aggregator computes productive utilization as work divided by
`peak_per_cycle × target_cycles` and rejects work that exceeds a declared
peak. It reports the basis alongside the fraction, so a structural MXU rate
is never presented as a calibrated sustained rate. A complete-scenario
fraction uses the same denominator over every
observed phase, including phases where a unit is idle.
Read counters only after the timed window. A FireSim TracerV sample trigger
alone does not gate AutoCounter accumulation; the event or counter must be
gated by the execution window.
The current physical profiler uses `atlas.dbg1_c00_delta32.v1`: the two
in-program C00 snapshots bracket kernel work and exclude the profile
epilogue and ECALL. An `execRun`-wide FireSim count must use a different
`window_id`; the aggregator will not calculate a cross-system cycle delta
between unequal windows. It also groups phase receipts by both `window_id`
and `memory_path_id`, so a whole-chunk sum cannot silently combine unlike
counter boundaries or memory routes under one configuration label.

The four allowed memory scenarios are `board_no_dram`, `firesim_ddr3`,
`npu_model_no_dram`, and `npu_model_ddr3`. A `firesim_ddr3` receipt requires
a connected, timed DDR3 model on the actual memory path; selecting a DDR3
platform class while traffic goes to untimed SerialRAM does not qualify. The
receipt therefore includes `memory_path_proof` with `model: "FASED_DDR3"`,
`fased_bridge_present: true`, `traffic_reaches_bridge: true`, and the
SHA-256 of the bridge/traffic evidence. Board and no-DRAM model receipts
must remain within the safe 1 MiB VMEM and 64 KiB IMEM limits and use zero
target DRAM and DMA bytes. `measured_atlas_hz` may
convert physical board cycles to kernel seconds. FireSim's 50/25/15 MHz FPGA
clocks affect simulation throughput and must not be used as Atlas clock rates.

For physical board time, transfers are measured by category. `restore` is
experimental recovery overhead; a deterministic full-VMEM debug fill belongs
to `initial_state`. Neither is charged to inference. Captured activation,
weight, mask, and RoPE uploads can be reported as `unclassified_input` during
debug until their purposes are tagged. Every board receipt must state
`inference_transfer_qualified`. It may be `true` only when the measured
logical activation, weight, IMEM, output, and control transfer times represent
the intended runtime path; all five categories must then be present and
`unclassified_input.bytes` must be zero. Any category with bytes transferred
must have positive measured wall time. Otherwise the aggregator reports
measured debug transfer seconds separately, even without a measured Atlas
clock, and leaves inference seconds `null`.

JTAG or UART transfer measurements are not a proxy for future DRAM latency.
The existing model DDR3 curve was calibrated on a direct AXI path; it does
not automatically describe ChipTop0 SerialTL through the bringup host and
FASED DDR3. Give those paths different `memory_path_id` values until their
timing equivalence is demonstrated.
The aggregator reports observed subset totals for each backend and
configuration, but never silently combines board no-DRAM with FireSim DDR3
cycles. It reports target-cycle deltas only when validated input and output
state hashes, memory class, memory path, and execution window match. A
compiler-variant comparison may have different program hashes;
`same_program` makes that distinction explicit. `right_vs_left_speedup`
is a target-cycle ratio and is `null` when the comparison is not qualified.

Run the validator with one workload manifest and one or more receipt files:

```sh
python examples/atlas/whole-model/aggregate_measurements.py \
  --workload /absolute/path/workload.json \
  --receipt /absolute/path/phase0.json \
  --receipt /absolute/path/phase1.json \
  --out /absolute/path/summary.json
```

For a multi-image board episode, pass the collector's JSON array with
`--receipts-file /absolute/path/receipts.json`; this can be combined with
individual `--receipt` files from the model or FireSim.

## FireSim system optimization objective

The primary system benchmark boundary is warm inference:
`inputs_and_weights_ready_in_dram_to_outputs_ready_in_dram`. FESVR may
initialize target DRAM before the timed interval. Required per-invocation
Atlas DMA, program loads, Rocket dispatch, intermediate staging and output
publication belong inside the interval. One-time setup/bind and experimental
validation belong outside it. Cold host-to-host loading is a different
benchmark and must not be silently inferred from this one.

A receipt may provide `system_window` with absolute `start_cycle` and
`end_cycle`, `session_id`, `clock_id`, `clock_hz`, `clock_basis`, `boundary`
and `evidence_sha256`. The booleans `includes_required_transfers`,
`includes_required_host_execution`, `includes_validation` and
`inference_qualified` make its coverage explicit. Qualification requires
all runtime costs within the declared boundary and excludes validation.
For FireSim, `clock_basis` is `simulated_target`; FPGA host frequency and
Python wall time are not the target clock. Optional `atlas_clock_hz` permits
conversion from the system interval to nominal MXU capacity; without it,
MAC/s can be reported but system MAC utilization stays unknown.

`system_timing` combines only one session, boundary and clock, verifies
nonoverlapping windows in source invocation order, and includes gaps between
the first start and final end. Complete inference latency/utilization stays
null if coverage or timing qualification is missing. With an explicit clock
ratio, a qualified system interval cannot be shorter than its Atlas kernel
interval. Report this system latency and useful throughput alongside kernel
ROI results when comparing compiler optimizations; do not rank a resident
speedup as a full-system win before the streamed benchmark is measured.
