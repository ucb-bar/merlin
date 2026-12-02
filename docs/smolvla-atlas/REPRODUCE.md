# Reproducing the SmolVLA-on-Atlas results

Each section names the platform, the program, the inputs, the command, the expected
numbers, and where the original receipt lives. "Exact" always means byte-identical output
(and, on silicon, the same 1 MiB VMEM hash and cycle count) against npu_model.

Paths: `merlin/`, `atlas-mlir/`, `model2mlir/`, `chipyard/` are `feat/smolvla-atlas`
checkouts. `scripts/<task>/...` means `merlin/docs/smolvla-atlas/scripts/<task>/...`; those
scripts keep their original absolute paths (see README, "Environment"). Restore large
inputs first with `restore_bulk.py`.

Platforms:
- **npu_model**: cycle model of the Atlas RTL. Default memory curve
  `ee290sim_vcs_probe.json` = DDR3 behind a 64-bit AXI port (~46-cycle latency,
  ~1.4 B/cycle). It matches RTL exactly when no DRAM is involved.
- **FireSim, taped-out SoC config** (`FireSimEE290TetheredConfig`, package "DMA25"): the
  taped-out chip, DRAM over the 32-bit serial TL link to the bringup host, FASED DDR3.
  Atlas DMA 0.51-0.53 B/cycle. This is the config the slides report.
- **FireSim, direct-port config** (`FireSimEE290SimConfig`): same Atlas tile, 64-bit AXI4
  memory port. Atlas DMA 1.86 B/cycle. Used for calibration; not in the slides.
- **Silicon**: the taped-out chip on the Sophia Lake board, no DRAM, JTAG.

Useful MXU = valid MACs of the layer shape / (1024 x measured cycles), one MXU.

## 1. Vision q_proj kernel ladder (1024x768x768, FP8, MXU1)

| Step (plain name) | npu_model cycles | npu_model useful | FireSim tapeout cycles | useful |
|---|---|---|---|---|
| Naive loop ("ordered") | 32,752,450 | 1.80% | 83,896,293 | 0.70% |
| Reuse inputs ("A-resident", atlas-mlir `583a0d1`) | 19,167,997 | 3.08% | 48,902,022 | 1.21% |
| Scales set once ("exponent hoist", `89cd2e2`) | 16,616,930 | 3.55% | 42,500,456 | 1.39% |
| Weight reuse x16 ("blocked 16") | 4,310,369 | 13.7% | 8,541,285 | 6.91% |
| + store as produced, scales hoisted ("inline") | 3,081,561 | 19.1% | 6,938,672 | 8.5% |
| + prefetch weights ("weight streaming", `770d2c0`) | 2,611,409 | 22.6% | 6,824,976 (kernel ROI) | 8.64% |

Note: the ordered npu_model number is a profiled build; A-resident is unprofiled.

- Packets (program + inputs + oracle): `merlin/examples/atlas/whole-model/fixtures/vision_qproj_profiled_*`
  (restore with `--only .../vision_qproj_profiled`), originally built by
  `scripts/atlas-unit-utilization-20261111/build_*packet*.py` and `finalize_vision_profiled_packet.py`.
- npu_model: `scripts/atlas-unit-utilization-20261111/run_qloop_overlap.py <program.bin> <layout.json> 1024 768 768 --a-npy vision-a.npy --w-npy vision-w.npy --ea -5 --ew -10 --seed 317 --expect-sha e64b0662f3badcb36372e75f76b13e64a9e9a1d824e77cf54806e79aa35a10a2 --receipt out.json`
  (env from `env.sh` in the same folder). Add `--dma-fixed 167,16` for the model calibrated to
  the direct-port FireSim image.
- FireSim: build the host with `chipyard/scripts/atlas-firesim-build-vision-qproj-host.py`,
  submit with `chipyard/scripts/atlas-firesim-submit-vision-qproj-dma25-u250.py --package-manifest <dma25 package> --elf <host.riscv> --elf-receipt <host-elf.json> --priority 5 --submit`
  (keep the default `+max-cycles`), copy results with `scripts/atlas-firesim-u250/cap.sh <job>`,
  then `chipyard/scripts/atlas-firesim-u250-vision-qproj-receipt.py` (see `scripts/atlas-firesim-u250/vrec.sh`).
- Receipts: `chipyard/docs/atlas-firesim-u250-evidence/u250-physical-vision-qproj-dma25/`
  (tapeout ladder), `u250-physical-tethered-qproj-p11/` (job 4217).
- Analytical floor on the tapeout config: 3.55 MB / 0.53 B/cycle = 6.70M cycles; the streamed
  kernel runs at 98% of it.

## 2. Highest compute-only utilization: expert MLP tile, 45.6% useful MXU0

- FireSim tapeout config, job 4059: 66 compiler phases, weights and inputs preloaded into VMEM
  between phases (no Atlas DMA in the window). 206,572 cycles, 96,468,992 valid MACs,
  MXU0 busy 79.2%, VPU busy 25.6%. Exact output and full-VMEM state after every phase.
- Packet: `chipyard/docs/atlas-firesim-u250-evidence/connected-mlp-prefetch/host-packet.tar.gz`
  (restore from the chipyard archive; sha256 `3d482936659488ff929d38973d658fa2cfbb3ce9dd0d6904360f1e3dea0b2396`).
- Generators: `merlin/examples/atlas/whole-model/generate_quantized_chain_mlp_phases.py`,
  `compile_quantized_chain_mlp_phases.py`, `profile_expert_full_layer_phases.py`.
- Breakdown (useful / padding 50 of 64 rows / fill-drain-push / idle): 45.6 / 17.3 / 16.3 / 20.8 %.
- Related: VPU SiLU x up 50x2048 68.2% useful (busy 69.7%); expert gate 32 tiles 19.7%
  useful (busy 69.5%); MXU1 K720 tile busy 31.2%. Receipts under `unit-isolates/` and the
  FireSim task notes.

## 3. Silicon board (cycle-exact with npu_model)

| Run | Phases | Cycles (silicon = npu_model) | Commit |
|---|---|---|---|
| Matmul tile, K=720 | 1 | 3,575 | see `notes/tasks/atlas-board-episode-20261111.md` |
| Attention head 0 | 17 | 151,417 | `1510d9ec5` |
| Expert gate tile | 1 | 20,116 | `c7d4ed829` |
| Gate tile + earlier FP8 packing | 1 | 18,948 | `c7d4ed829` |
| Expert MLP tile | 65 | 476,370 | `fdfda5cfc` |

Packages and the episode runner are described in `notes/tasks/atlas-board-episode-20261111.md`
(JTAG through the bringup laptop; each phase: back up VMEM/IMEM, upload, run, read cycles and
instructions, hash 1 MiB VMEM).

## 4. SigLIP layer-0 phases (npu_model, operands in VMEM)

`merlin/examples/atlas/whole-model/profile_quantized_chain_vision_layer.py ... --workers 4 --oracle-workers 8 --probe q_h00_n0,attn_h00_m04,ln1_m00`
(fixture `fixtures/quantized_chain_vision_layer0/layer.npz`, restore first).

| Phase | Cycles | Instructions | Useful |
|---|---|---|---|
| q projection slice (1024x768 -> 32 cols) | 63,617 | 6,626 | MXU 38.6% |
| attention, 128 queries x 1024 keys, QK + PV | 114,101 | 9,677 | MXU 14.4% |
| LayerNorm, 64 rows x 768 | 42,507 | 3,348 | 1.16 elements/cycle |

## 5. Compiling the full model

All three stages compile with zero host fallbacks (prefix 2,136 regions, flow step 1,284,
decode 1).
- Prefix v12: `scripts/smolvla-compiler-utilization-20261111/build-g12.sh <out> <stage>`
  (header lists the frozen Merlin/Atlas commits and snapshot it used).
- Flow v14 and decode v1: the `build-*.sh` / `stage-*` scripts in the same folder, inputs
  from `model2mlir/workloads/smolvla` capture (`export_*`, `plan_atlas_quantization.py`).
- Native compile entry point: `python -m merlin.targetgen.cli native-compile --engine merlin_native --support atlas --application ...`.
- Compile time: 16-row streamed vision kernel compiles in about 24 s (atlas-mlir `e2bfdc8`).

## 6. One flow step on FireSim

| Build | Image | Warm window | Job |
|---|---|---|---|
| first exact build (v7) | taped-out SoC | 18.18G cycles (Atlas 20.7%, host conversion 53.2%, I/O 22.4%) | see FireSim notes |
| first exact build (v7) | direct port | 11.03G | 4153 |
| all ops on Atlas (v11) | direct port | 10.12G | 4161 |
| + byte views | direct port | 9.70G | 4163 |
| + byte views + FP8 weights bound once | direct port | 7.83G | 4162 |

Runner: `chipyard/scripts/atlas-firesim-app-whole-runner.py --package <compiled> --inputs step0-inputs.npz --input-keys arg808,arg809,op264r0,op4075r0 --expected step0/actual.npz --bind-parameters --ide-source <baremetal-ide> --build-dir <dir> --out-dir <dir>`,
submit as in section 1 (on the tapeout image pass `--max-cycles 4294967295` for long runs),
receipt `chipyard/scripts/atlas-firesim-u250-app-whole-receipt.py`. Steps 1-9 use
`execute-flow-v11-session/stepN-inputs.npz` and `stepN/actual.npz` (same interface).

## 7. Decode on FireSim

Same runner without `--bind-parameters` (decode has no weights):
`--package compile-decode-v1 --inputs worker-action-decode-v1/inputs.npz --input-keys in0 --expected execute-decode-v1/actual.npz`.
Direct port job 4215: 93,054 cycles; tapeout job 4216: 132,010 cycles; both exact.
Receipts: `u250-physical-{ee290sim,tethered}-decode-v1/`.

## 8. npu_model whole flow step and accuracy

- Timed profile per region kind (kernel cycles 1,888M -> 756M -> 632M across builds):
  `scripts/smolvla-compiler-utilization-20261111/execute_native_application*.py` with
  profiling enabled; summary in `notes/optimization-ledger.md`.
- 10-step accuracy (rel. RMS of the action state, Atlas vs TorchAO FP8 model, 0.57% at step 0
  -> 9.76% at step 9): `execute_flow_session_v2.py` + `compare_flow_session.py`.
  Use the like-for-like KV reference; the earlier 0.61% -> 11.5% used a mismatched one.

## 9. Analytical numbers on the slides

- MACs per weight byte: flow step 5.2 GMAC / 98 MB = ~50; language prefix ~115; vision ~1,250.
- One MXU needs 1024 / (B/cycle) MACs per byte: 1,932 at 0.53 B/cycle (tapeout), 550 at 1.86.
- Max useful MXU = min(100%, intensity / needed): vision 65%, language 6.0%, flow 2.7% at
  0.53 B/cycle. Floors: flow step 98 MB / 0.53 = 185M cycles; full inference ~2.3G cycles.
- VMEM fit: per-layer FP8 weights 7.1 / 9.8 / 6.1 MB (vision / language / expert) vs 1 MiB.
  There is no receipt for this table; it is derived from the model shapes in the ledger.

## 10. Slides

`slides/build4.py` fills the team template (not in git; `11_13 Team Updates.pptx`) with the
10 model-mapping slides. It needs python-pptx and a staged copy of the template with 10 blank
slots (`stage10.pptx`, made by duplicating the template's blank slide):

```bash
RESULTS_JSON=slides/results.json python slides/build4.py stage10.pptx out.pptx 10
```
