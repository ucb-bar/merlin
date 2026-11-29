# Atlas simulators

One file per fidelity level. Each file lists every simulator for that level in preference order (`merlin.oot.sims.v1`; see `../../gemmini/sims/README.md` for how a level is chosen). Every Atlas option is declared with `"driver": null`. Merlin lists it with its pin state but never chooses it, because no driver can yet turn what an Atlas compiler emits into input for the simulator. A run that asks for an Atlas level therefore stops with a grader error, and the error says "no driver yet".

| level | file | options, in order | status on this host |
|---|---|---|---|
| functional | `functional.json` | `npu-model-functional`: npu_model's functional interpreter for functional assembly (`.fs`) | declared, no driver yet; the checkout matches its pin |
| cycle-approx | `cycle-approx.json` | `npu-model`: npu_model's tick-based performance model (`scripts/run.py --hardware_config DefaultHardwareConfig`) | declared, no driver yet; the checkout matches its pin |
| cycle-accurate | `cycle-accurate.json` | `atlas-arc`: a circt-arc (arcilator) model of AtlasCore | declared, no driver yet; `libatlas_model.so` and its header match their pins |
| fpga-sim | none | none known | none |

The `atlas-arc` model is a fresh elaboration (`5a0e200a`). It was built from atlas-npu `0079c054`, sp26-fp-units `9a0cc09c` and fpEX `ab0cf6f5` with Chisel 6.7.0, firtool 1.75 and CIRCT `267e183e0`. It is not the pinned gold AtlasCore dialect (`d0b4135a`). Record its results as "fresh elaboration 5a0e200a".

Both npu_model options pin upstream `main` at `b97b2f5`. The atlas-npu RTL used here has npu_model at `11598ec` as a submodule, 41 commits earlier, so the model may be ahead of this RTL.

## What a host sets

| variable | used by | points to |
|---|---|---|
| `MERLIN_EXT_NPU_MODEL` | `npu-model-functional`, `npu-model` | an npu_model checkout at the pinned commit |
| `MERLIN_EXT_ATLAS_ARC` | `atlas-arc` | the arc build directory (`mlc-overlay/runs/circt-arc/atlas/native_run/` holds the model) |

Run `merlin oot sims --target atlas` to see each option and its pin state.
