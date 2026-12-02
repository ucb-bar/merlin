# SmolVLA on Atlas: resume guide

Everything needed to continue the SmolVLA-on-Atlas work (Merlin + Atlas-MLIR compiler,
npu_model, FireSim U250, silicon board) on another machine.

Start here, then read [`REPRODUCE.md`](REPRODUCE.md) for how each result was produced and
[`PROVENANCE.md`](PROVENANCE.md) for who did what, when, and in which session.

## Repositories and branches

One branch, `feat/smolvla-atlas`, in each repository. merlin is the entry point.

| Repo | Remote | Branch | Base it sits on |
|---|---|---|---|
| merlin | `git@github.com:ucb-bar/merlin.git` | `feat/smolvla-atlas` | `main` @ `d56133b16` |
| atlas-mlir | `git@github.com:ucb-bar/atlas-mlir.git` | `feat/smolvla-atlas` | `handwritten-implementation` @ `8ee175c8` |
| model2mlir | `https://github.com/ucb-bar/model2MLIR.git` | `feat/smolvla-atlas` | `main` @ `7859da0` |
| chipyard | `git@github.com:copparihollmann/chipyard.git` (fork) | `feat/smolvla-atlas` | EE194/290 lab chipyard @ `245f2a9d` (Nicolas, "adding vcu118 configs") |

Tips at the time of writing: atlas-mlir `95b2e68a`, model2mlir `16a1e89`, chipyard `38576069`.
merlin's tip is the commit that adds this folder.

The original work-in-progress branches are kept unchanged on the same remotes:

| Archive branch | Original task | Repos |
|---|---|---|
| `archive/smolvla-atlas/cross-system` | root coordination task (Codex, then Claude) | merlin, atlas-mlir, model2mlir |
| `archive/smolvla-atlas/compiler-utilization` | full-model compiler | merlin, atlas-mlir, model2mlir |
| `archive/smolvla-atlas/unit-utilization` | kernel/unit utilization | merlin, atlas-mlir, model2mlir |
| `archive/smolvla-atlas/board-episode` | silicon board packages | merlin, atlas-mlir, model2mlir |
| `archive/smolvla-atlas/firesim-u250` | FireSim U250 | chipyard (fork) |

`feat/smolvla-atlas` is those branches merged, conflicts resolved, and re-split into a few
logical commits (see `scripts/clean_commits.py`). The resolution choices are listed below.

### Other pinned sources

| What | Version | Where |
|---|---|---|
| npu_model | `74982e7` (Oct 27). Upstream main `b97b2f5` adds one numerics fix (`19caa5c`, IPT sums that cancel below 8 bits); move to it and re-check one flow step | `git@github.com:ucb-ee194-tapeout/npu_model.git` |
| Atlas RTL in the FireSim images | atlas-npu `0079c05` (RTL identical to upstream main `eee27e2`) | chipyard submodule `generators/atlas-npu` |
| FireSim images | tethered (taped-out SoC) DMA25 package and EE290Sim direct-AXI package | built by the chipyard scripts; package manifests listed in `notes/tasks/atlas-firesim-u250.md` |

## Large generated files

To keep the branches small, 982 generated files (about 157 MB: compiled phase programs,
`.npz` fixtures, packet tarballs, large receipts) are not committed. `bulk-manifest.json`
lists each one with its sha256 and the archive branch that holds the exact bytes.
Restore them with:

```bash
python docs/smolvla-atlas/restore_bulk.py --repo merlin=. \
    --repo model2mlir=../model2mlir --repo chipyard=../chipyard
# or only what you need:
python docs/smolvla-atlas/restore_bulk.py --repo merlin=. --only examples/atlas/whole-model/fixtures/quantized_chain_mlp_layer0
```

## Environment

| Purpose | Python | Key packages | Notes |
|---|---|---|---|
| npu_model, Atlas native compile, tests | 3.13+ (npu_model uses PEP 695/696 generics) | torch, numpy, xdsl, pytest | was `atlas-smolvla-ablations/.tmp/model-venv` (3.14) |
| SmolVLA capture, TorchAO | 3.12 | torch 2.10, torchao 0.15, safetensors, lerobot | was `smolvla-atlas-layers/.tmp/smolvla-venv` |
| merlin repo hooks | merlin `.venv` (uv) | pyyaml, ruff | `build_tools/git-hooks/pre-commit` |

Atlas C++ tools (`ATLAS_OOT_BIN_DIR`) are built from atlas-mlir with CMake; the scripts
expect `ATLAS_OOT_BIN_DIR`, `ATLAS_NPU_MODEL_ROOT` and `PYTHONPATH` set as in
`scripts/atlas-unit-utilization-20261111/env.sh`.

The scripts under `scripts/<task>/` are copied verbatim from each task's `.tmp/` and still
contain the original absolute paths (`/scratch/agustin/merlin/tasks/<task>/...`). Replace
that prefix with your checkout locations, or recreate the same layout with the `task` tool.

## Machines and access rules

- FireSim: only the garden U250 (PCI `42:00.0`) through `firesim-queue`, one Atlas job at a
  time. Never touch Firestation or the other boards, and never kill another operator's job.
- The tethered (taped-out SoC) image never exits on HTIF: results print first, then the run
  only stops at `+max-cycles`. Always pass a cap (the driver reads it as 32 bit and this
  image counts it in a 5x slower clock, so the largest cap is about 21.5G target cycles).
  Without a cap the run hits the wall-clock timeout and the queue keeps no UART log.
- Silicon board: JTAG through the bringup laptop (`usbipd attach --wsl --busid 1-6`, user in
  `plugdev`). Packages for full expert and language layers are built but were never run.

## State when this branch was cut (2026-11-13)

Done and bit-exact:
- npu_model: all 10 flow steps, decode, kernels.
- FireSim: flow step 0 on both images, decode on both images, vision q_proj ladder, MLP tile,
  DMA probes.
- Silicon: K720 tile, attention head 0, gate tiles, expert MLP tile.

Not finished:
- **Full inference end to end on npu_model.** `scripts/smolvla-compiler-utilization-20261111/run-e2e-baseline-v2.sh`
  (prefix v12 -> flow v14 x10 -> decode v1) was still in the prefix stage when the machine
  session ended; no result exists.
- **FireSim flow steps 1-9 and the prefix.** The flow-step 0 rerun on the tapeout config
  (job 4221) has no recorded result. Runners for steps 1-9 were built from
  `execute-flow-v11-session` inputs.
- **npu_model DMA model for the tapeout config.** The default npu_model memory curve
  (`ee290sim_vcs_probe.json`) is DDR3 behind a 64-bit AXI port; a serial-link fit
  (`scripts/atlas-smolvla-cross-system-20261111/sercal-run.sh`) was started but not finished.
- **Biggest remaining inefficiency:** host-side f32/bf16 conversion and packing around every
  call (about half of a flow step). Design: `notes/DEVICE_RESIDENT_APPLICATION_DESIGN.md`.

## Merge resolutions in feat/smolvla-atlas

- merlin: the MLP phase generators took the board branch's parameterized versions (their
  defaults reproduce the earlier expert layout) and kept the compiler branch's
  `cycle_csr_delta32` field; the UART result parser no longer uses a regex.
- atlas-mlir: took the compiler branch in `application.py`, `quantized_loop_c.py` and
  `tile_io_c.py` (byte-sized ports, parameter binding, residency packer with the PV swap).
- model2mlir: union of both sides (residency and module census in the quantization plan;
  both TorchAO test sets).

## Contents of this folder

| Path | What |
|---|---|
| `REPRODUCE.md` | how each result in the slides was produced, with expected numbers |
| `PROVENANCE.md` | timeline, who produced each result, contradictions between sources |
| `notes/optimization-ledger.md` | every optimization with before/after numbers |
| `notes/tasks/*.md` | the task notes (TASK.md) of each original task |
| `notes/DEVICE_RESIDENT_*.md` | design for removing host conversion |
| `handoffs/` | Codex -> Claude and earlier session handoffs |
| `scripts/<task>/` | task-local scripts (runners, packet builders, queue helpers) |
| `scripts/clean_commits.py` | how the logical commits were built |
| `slides/` | slide builder (`build4.py`, `helpers.py`, `graphpass.py`, `results.json`) |
| `bulk-manifest.json`, `restore_bulk.py` | large files and how to restore them |
